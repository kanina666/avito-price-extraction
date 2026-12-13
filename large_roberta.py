"""Fit the top ruRoBERTa-large layers while reusing frozen token representations."""

import os
from copy import deepcopy
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from experiments import CACHE, corpus_key, run_cv
from pipeline import NONE, SEED, dialogues_with_exact_candidate, labels
from pretrained import NEIGHBOR_TAG, ROLE_TEXT, SIDE_FEATURES, VERTICAL_TEXT, batches


MODEL_ID = "ai-forever/ruRoberta-large"
MODEL_REVISION = "a7f24b7854adc71f08e3b976b6dd5f7223485323"
FROZEN_LAYERS = 16
MAX_LENGTH = 80
BATCH_SIZE = 64
EPOCHS = 2
ANCHOR_COLUMNS = ["row_id", "message_index", "start"]
FEATURES = SIDE_FEATURES + [
    "span_chars", "span_words", "n_digits", "n_zeros", "ends_period", "n_spans_in_message",
    "n_span_versions", "amount_count", "seller_amount_count", "right_measure",
    "has_question", "rule_hit", "cue_budget", "cue_discount", "cue_trade", "cue_shipping",
]


@dataclass(frozen=True)
class FrozenStates:
    hidden: np.ndarray
    offsets: np.ndarray
    marker: np.ndarray
    anchors: np.ndarray

    @property
    def lengths(self):
        return np.diff(self.offsets)

    def collate(self, indices, device):
        starts = self.offsets[indices]
        lengths = self.offsets[indices + 1] - starts
        length = int((lengths.max() + 7) // 8 * 8)
        positions = np.arange(length)[None, :]
        # Reuse the last valid token at padding positions, which attention subsequently masks.
        gather = starts[:, None] + np.minimum(positions, lengths[:, None] - 1)
        return (
            torch.as_tensor(self.hidden[gather], device=device),
            torch.as_tensor(positions < lengths[:, None], device=device),
            torch.as_tensor(self.marker[indices], device=device),
        )


def encode_anchors(candidates, tokenizer):
    anchors = candidates.sort_values("end", ascending=False, kind="stable").drop_duplicates(ANCHOR_COLUMNS)
    inverse = anchors.set_index(ANCHOR_COLUMNS).index.get_indexer(candidates.set_index(ANCHOR_COLUMNS).index)
    assert (inverse >= 0).all()
    focal = []
    neighbors = []
    short_focal = []
    for row in anchors.itertuples(index=False):
        left, right = row.local_text.split(" @price@ ", maxsplit=1)
        focal.append(
            f"{VERTICAL_TEXT[row.vertical]} | {left[-68:]} {tokenizer.mask_token} {row.shape_text} {right[:68]}"
        )
        short_focal.append(f"{tokenizer.mask_token} {row.shape_text} {right[:68]}")
        neighbors.append(NEIGHBOR_TAG.sub(lambda match: ROLE_TEXT[match[1]] + ":", row.neighbor_text))
    encoded = tokenizer(focal, neighbors, truncation=True, max_length=MAX_LENGTH, verbose=False)
    for index, ids in enumerate(encoded["input_ids"]):
        if tokenizer.mask_token_id not in ids:
            short = tokenizer(short_focal[index], neighbors[index], truncation=True, max_length=MAX_LENGTH)
            for key, value in encoded.items():
                value[index] = short[key]
    marker = np.array([tokens.index(tokenizer.mask_token_id) for tokens in encoded["input_ids"]])
    return encoded, marker, inverse


def cache_hidden(model, tokenizer, candidates, stem, device):
    hidden_path = stem.with_suffix(".npy")
    meta_path = stem.with_suffix(".npz")
    if not (hidden_path.is_file() and meta_path.is_file()):
        start = perf_counter()
        encoded, marker, inverse = encode_anchors(candidates, tokenizer)
        lengths = np.array([len(ids) for ids in encoded["input_ids"]])
        offsets = np.r_[0, lengths.cumsum()]
        temporary = stem.with_name(f"{stem.name}.{os.getpid()}.tmp")
        temp_hidden = temporary.with_suffix(".tmp.npy")
        temp_meta = temporary.with_suffix(".tmp.npz")
        hidden = np.lib.format.open_memmap(
            temp_hidden, mode="w+", dtype=np.float16,
            shape=(int(offsets[-1]), model.config.hidden_size),
        )
        with torch.inference_mode():
            encoding_batches = batches(lengths, 112)
            for step, indices in enumerate(encoding_batches, start=1):
                tokens = tokenizer.pad(
                    [{key: value[i] for key, value in encoded.items()} for i in indices],
                    pad_to_multiple_of=8, return_tensors="pt",
                ).to(device)
                state = model(**tokens).last_hidden_state.to(torch.float16).cpu().numpy()
                for row, anchor in enumerate(indices):
                    hidden[offsets[anchor]:offsets[anchor + 1]] = state[row, :lengths[anchor]]
                if step % 80 == 0:
                    print(f"Замороженные слои · {step}/{len(encoding_batches)}", flush=True)
        hidden.flush()
        del hidden
        np.savez(temp_meta, offsets=offsets, marker=marker, anchors=inverse)
        temp_hidden.replace(hidden_path)
        temp_meta.replace(meta_path)
        print(f"Замороженные слои · {len(lengths):,} контекстов · {perf_counter() - start:.1f} с", flush=True)

    with np.load(meta_path) as metadata:
        return FrozenStates(
            np.load(hidden_path, mmap_mode="r"),
            metadata["offsets"], metadata["marker"], metadata["anchors"],
        )


def load_backbone():
    if not torch.cuda.is_available():
        raise RuntimeError("ruRoBERTa-large требует доступной CUDA для обучения")
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModel.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, add_pooling_layer=False, use_safetensors=True,
        attn_implementation="sdpa",
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    tokenizer.deprecation_warnings["Asking-to-pad-a-fast-tokenizer"] = True
    trainable = model.encoder.layer[FROZEN_LAYERS:]
    model.encoder.layer = model.encoder.layer[:FROZEN_LAYERS]
    return model, tokenizer, trainable, device, dtype


def prepare_backbone(data, candidates):
    model, tokenizer, trainable, device, dtype = load_backbone()
    hidden_size = model.config.hidden_size
    key = f"{MODEL_REVISION[:8]}-{FROZEN_LAYERS}-{MAX_LENGTH}-v1-" + corpus_key(data, ("price_spans.py", "pretrained.py"))
    CACHE.mkdir(parents=True, exist_ok=True)
    model.to(device=device, dtype=dtype).eval()
    states = {
        split: cache_hidden(model, tokenizer, frame, CACHE / f"roberta-hidden-{split}-{key}", device)
        for split, frame in candidates.items()
    }
    del model
    return trainable, hidden_size, device, dtype, states


class LargePriceEncoder(nn.Module):
    def __init__(self, blocks, hidden_size):
        super().__init__()
        self.blocks = deepcopy(blocks)
        self.classifier = nn.Sequential(
            nn.Linear(2 * hidden_size + len(FEATURES), 256),
            nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.15), nn.Linear(256, 1),
        )

    def forward(self, hidden, mask, marker, owners, features):
        hidden = hidden.to(torch.get_autocast_dtype("cuda"))
        # RobertaLayer expects an additive attention mask broadcast over heads and queries.
        attention = (~mask[:, None, None, :]).to(hidden.dtype) * torch.finfo(hidden.dtype).min
        for block in self.blocks:
            hidden = block(hidden, attention_mask=attention)[0]
        span = hidden[torch.arange(len(marker), device=hidden.device), marker]
        summary = torch.cat((hidden[:, 0], span), dim=1)
        return self.classifier(torch.cat((summary[owners], features), dim=1)).squeeze(1)


class CandidateBatches:
    def __init__(self, candidates, states, scaler, device, *, fit=False):
        owners = states.anchors[candidates.index.to_numpy()]
        self.anchors, multiplicity = np.unique(owners, return_counts=True)
        self.starts = np.r_[0, multiplicity.cumsum()]
        self.order = np.argsort(owners, kind="stable")
        self.lengths = states.lengths[self.anchors]
        numeric = candidates[FEATURES].to_numpy(dtype=np.float32)
        self.features = torch.as_tensor(
            scaler.fit_transform(numeric) if fit else scaler.transform(numeric), device=device,
        )
        self.states = states
        self.device = device

    def __iter__(self):
        return self.minibatches()

    def minibatches(self, rng=None, batch_size=BATCH_SIZE):
        for group in batches(self.lengths, batch_size, rng):
            starts, ends = self.starts[group], self.starts[group + 1]
            row_positions = self.order[np.concatenate([np.arange(start, end) for start, end in zip(starts, ends)])]
            owners = torch.as_tensor(np.repeat(np.arange(len(group)), ends - starts), device=self.device)
            inputs = self.states.collate(self.anchors[group], self.device)
            rows = torch.as_tensor(row_positions, device=self.device)
            yield rows, (*inputs, owners, self.features[rows])


def train_fold(candidates, dialogues, evaluation, fold, prepared):
    blocks, hidden_size, device, dtype, states = prepared
    torch.manual_seed(SEED + fold)
    rng = np.random.default_rng(SEED + fold)
    usable = dialogues.index[dialogues["target"].eq(NONE) | dialogues_with_exact_candidate(candidates, dialogues)]
    candidates = candidates[candidates["row_id"].isin(usable)]
    target = torch.as_tensor(labels(candidates, dialogues).to_numpy(dtype=np.float32), device=device)
    weight = 1 / np.sqrt(candidates.groupby("row_id")["row_id"].transform("size").to_numpy())
    weight = torch.as_tensor((weight / weight.mean()).astype(np.float32), device=device)
    scaler = StandardScaler()
    train = CandidateBatches(candidates, states["train"], scaler, device, fit=True)
    model = LargePriceEncoder(blocks, hidden_size).to(device)
    optimizer = torch.optim.AdamW([
        {"params": model.blocks.parameters(), "lr": 2.5e-5},
        {"params": model.classifier.parameters(), "lr": 4e-4},
    ], weight_decay=0.01, fused=True)
    steps = EPOCHS * ((len(train.anchors) + BATCH_SIZE - 1) // BATCH_SIZE)
    scheduler = get_linear_schedule_with_warmup(optimizer, max(1, steps // 12), steps)
    grad_scale = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    print(f"ruRoBERTa-large · CUDA · фолд {fold + 1} · {len(train.anchors):,} контекстов", flush=True)

    for epoch in range(EPOCHS):
        start = perf_counter()
        model.train()
        losses = []
        for batch, (rows, inputs) in enumerate(train.minibatches(rng), start=1):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=dtype):
                logits = model(*inputs)
                loss = F.binary_cross_entropy_with_logits(logits, target[rows], weight[rows])
            grad_scale.scale(loss).backward()
            grad_scale.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            grad_scale.step(optimizer)
            grad_scale.update()
            scheduler.step()
            losses.append(loss.detach())
            if batch % 100 == 0:
                print(f"Эпоха {epoch + 1}/{EPOCHS} · батч {batch} · {perf_counter() - start:.0f} с", flush=True)
        average = torch.stack(losses).mean().item()
        if not np.isfinite(average):
            raise RuntimeError("Получена нечисловая функция потерь при обучении ruRoBERTa-large")
        print(f"Эпоха {epoch + 1}/{EPOCHS} · loss {average:.4f} · {perf_counter() - start:.0f} с", flush=True)

    model.eval()
    result = {}
    with torch.inference_mode(), torch.autocast("cuda", dtype=dtype):
        for split, frame in evaluation.items():
            dataset = CandidateBatches(frame, states["train" if split == "oof" else split], scaler, device)
            scores = torch.empty(len(frame), dtype=torch.float32, device=device)
            for rows, inputs in dataset.minibatches(batch_size=112):
                scores[rows] = model(*inputs).float().sigmoid()
            result[split] = scores.cpu().numpy()
    return result


def run_large(data, candidates):
    prepared = None

    def fit_and_score(train, dialogues, evaluation, fold):
        nonlocal prepared
        if prepared is None:
            prepared = prepare_backbone(data, candidates)
        return train_fold(train, dialogues, evaluation, fold, prepared)

    return run_cv(data, candidates, "ruroberta-large", fit_and_score, modules=("large_roberta.py", "pretrained.py"))


if __name__ == "__main__":
    from experiments import input_path, prepare_data

    data, candidates = prepare_data(input_path())
    run_large(data, candidates)
