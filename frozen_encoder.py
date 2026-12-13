"""Reusable contextual RuBERT representations and a cross-validated readout."""

import os
from time import perf_counter

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

from experiments import CACHE, corpus_key, run_cv
from pipeline import NONE, SEED, VERTICALS, dialogues_with_exact_candidate, labels
from pretrained import MODEL_ID, MODEL_REVISION, NEIGHBOR_TAG, ROLE_TEXT, SIDE_FEATURES, batches


EXTRA_FEATURES = [
    "span_chars", "span_words", "n_digits", "n_zeros", "span_has_comma", "ends_period",
    "amount_count", "seller_amount_count", "n_spans_in_message", "n_span_versions",
    "has_question", "rule_hit", "cue_budget", "cue_take", "cue_offer", "cue_give",
    "cue_shipping", "cue_discount", "cue_trade", "cue_rejection",
]


def embedding_file(data, split):
    key = corpus_key(data, ("price_spans.py", "pretrained.py", "frozen_encoder.py"))
    return CACHE / f"embedding-{key}-{split}.npy"


def encode_candidates(candidates, tokenizer, model, device):
    # Variants sharing the start of a mention use the longest span to mark its context.
    key = ["row_id", "message_index", "start"]
    anchors = candidates.sort_values("end", ascending=False).drop_duplicates(key)
    inverse = anchors.set_index(key).index.get_indexer(candidates.set_index(key).index)
    assert (inverse >= 0).all()
    focal = [
        f"{left[-80:]} {tokenizer.mask_token} {right[:80]}"
        for left, right in (text.split(" @price@ ", maxsplit=1) for text in anchors["local_text"])
    ]
    neighbors = [
        NEIGHBOR_TAG.sub(lambda match: ROLE_TEXT[match[1]] + ":", text)
        for text in anchors["neighbor_text"]
    ]
    encoded = tokenizer(focal, neighbors, truncation=True, max_length=60, verbose=False)
    lengths = np.array([len(ids) for ids in encoded["input_ids"]])
    hidden = model.config.hidden_size
    result = np.empty((len(anchors), 2 * hidden), dtype=np.float16)
    mask_id = tokenizer.mask_token_id
    with torch.inference_mode():
        for indices in batches(lengths, 160):
            batch = tokenizer.pad(
                [{key: value[i] for key, value in encoded.items()} for i in indices], return_tensors="pt",
            ).to(device)
            tokens = model(**batch).last_hidden_state
            masked = batch["input_ids"].eq(mask_id) & batch["token_type_ids"].eq(0)
            marker_index = masked.to(torch.int32).argmax(dim=1)
            marker = tokens[torch.arange(len(indices), device=device), marker_index]
            result[indices] = torch.cat((tokens[:, 0], marker), dim=1).cpu().numpy()
    return result[inverse]


def frozen_embeddings(data, candidates):
    files = {split: embedding_file(data, split) for split in candidates}
    if not all(file.is_file() for file in files.values()):
        CACHE.mkdir(parents=True, exist_ok=True)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type == "cpu":
            torch.set_num_threads(int(os.environ.get("AVITO_TORCH_THREADS", "4")))
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
        tokenizer.deprecation_warnings["Asking-to-pad-a-fast-tokenizer"] = True
        encoder = AutoModel.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION, add_pooling_layer=False, use_safetensors=True,
        ).to(device).eval()
        for split, file in files.items():
            if not file.is_file():
                start = perf_counter()
                embeddings = encode_candidates(candidates[split], tokenizer, encoder, device)
                temporary = file.with_suffix(".tmp.npy")
                np.save(temporary, embeddings, allow_pickle=False)
                temporary.replace(file)
                print(f"RuBERT · представления {split} · {perf_counter() - start:.1f} с", flush=True)
    return {split: np.load(file, mmap_mode="r") for split, file in files.items()}


def readout_features(frame, embedding):
    categorical = frame["vertical"].to_numpy()[:, None] == np.array(VERTICALS)[None, :]
    return np.column_stack((
        embedding[frame.index].astype(np.float32),
        frame[SIDE_FEATURES + EXTRA_FEATURES].to_numpy(dtype=np.float32),
        categorical.astype(np.float32),
    ))


def train_readout(candidates, dialogues, evaluation, fold, embeddings):
    rng = np.random.default_rng(SEED + fold)
    torch.manual_seed(SEED + fold)
    torch.set_num_threads(int(os.environ.get("AVITO_TORCH_THREADS", "4")))
    known = dialogues.index[dialogues["target"].eq(NONE) | dialogues_with_exact_candidate(candidates, dialogues)]
    candidates = candidates[candidates["row_id"].isin(known)]
    scaler = StandardScaler()
    x = torch.from_numpy(scaler.fit_transform(readout_features(candidates, embeddings["train"])))
    target = torch.as_tensor(labels(candidates, dialogues).to_numpy(dtype=np.float32))
    weights = 1 / np.sqrt(candidates.groupby("row_id")["row_id"].transform("size").to_numpy())
    weights = torch.as_tensor((weights / weights.mean()).astype(np.float32))
    model = nn.Sequential(
        nn.Dropout(0.10), nn.Linear(x.shape[1], 192), nn.LayerNorm(192), nn.GELU(),
        nn.Dropout(0.22), nn.Linear(192, 64), nn.GELU(), nn.Linear(64, 1),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0012, weight_decay=0.02)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10, eta_min=0.00015)
    result = {split: np.zeros(len(frame), dtype=np.float32) for split, frame in evaluation.items()}
    eval_features = {
        split: torch.from_numpy(scaler.transform(readout_features(frame, embeddings["train" if split == "oof" else split])))
        for split, frame in evaluation.items()
    }

    for epoch in range(10):
        order = rng.permutation(len(x))
        model.train()
        for start in range(0, len(x), 256):
            rows = order[start:start + 256]
            optimizer.zero_grad(set_to_none=True)
            F.binary_cross_entropy_with_logits(
                model(x[rows]).squeeze(1), target[rows], weights[rows],
            ).backward()
            optimizer.step()
        scheduler.step()
        if epoch in (5, 7, 9):
            model.eval()
            with torch.inference_mode():
                for split, features in eval_features.items():
                    result[split] += model(features).squeeze(1).sigmoid().numpy() / 3
    return result


def run_frozen(data, candidates):
    embeddings = frozen_embeddings(data, candidates)

    def fit_and_score(train, dialogues, evaluation, fold):
        return train_readout(train, dialogues, evaluation, fold, embeddings)

    return run_cv(
        data, candidates, "rubert-frozen-v1", fit_and_score,
        modules=("pretrained.py", "frozen_encoder.py"),
    )
