"""Fine-tune a small Russian BERT to score verbatim price candidates."""

import os
import re
from dataclasses import dataclass
from functools import partial
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from experiments import run_cv
from pipeline import NONE, SEED, dialogues_with_exact_candidate, labels


MODEL_ID = "cointegrated/rubert-tiny2"
MODEL_REVISION = "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae"
VERTICAL_TEXT = {"Goods": "товары", "Transport": "транспорт", "Realty": "недвижимость", "Services": "услуги"}
NEIGHBOR_TAG = re.compile(r"@(seller|buyer)(before|after)@")
ROLE_TEXT = {"seller": "продавец", "buyer": "покупатель"}
SIDE_FEATURES = [
    "amount_log", "amount_rank_fraction", "amount_to_max_log", "scale_log", "range_role",
    "n_amounts", "relative_turn", "span_has_dot", "has_unit", "right_unit",
    "previous_is_seller", "following_is_seller", "relative_start", "right_letter",
]


@dataclass(frozen=True)
class EncoderConfig:
    model: str
    revision: str
    frozen_layers: int
    batch_size: int
    epochs: int
    encoder_lr: float
    max_length: int


ENCODERS = {
    "tiny": EncoderConfig(MODEL_ID, MODEL_REVISION, 0, 96, 3, 5e-5, 72),
    "base": EncoderConfig("ai-forever/ruBert-base", "e786b3f8134dc7cfd6c616193f55a9cb9fe055e1",
                          7, 64, 2, 4e-5, 84),
}


def neural_input(candidates, tokenizer, max_length):
    mention = []
    neighbors = []
    for row in candidates.itertuples(index=False):
        left, right = row.local_text.split(" @price@ ", maxsplit=1)
        mention.append(
            f"{VERTICAL_TEXT[row.vertical]} | {left[-72:]} «{row.shape_text}» {right[:72]}"
        )
        neighbors.append(NEIGHBOR_TAG.sub(lambda match: ROLE_TEXT[match[1]] + ":", row.neighbor_text))
    encoded = tokenizer(mention, neighbors, truncation=True, max_length=max_length, verbose=False)
    side = candidates[SIDE_FEATURES].to_numpy(dtype=np.float32, copy=True)
    side[:, 0] /= 6
    side[:, 2] /= 6
    side[:, 3] /= 6
    side[:, 5] = np.log1p(side[:, 5])
    return encoded, side, np.array([len(ids) for ids in encoded["input_ids"]])


def batches(lengths, size, rng=None):
    order = np.argsort(lengths, kind="stable") if rng is None else rng.permutation(len(lengths))
    if rng is not None:
        # Mix dialogues every epoch while letting each batch have similar sequence lengths.
        block = 20 * size
        order = np.concatenate([
            chunk[np.argsort(lengths[chunk], kind="stable")]
            for start in range(0, len(order), block) for chunk in [order[start:start + block]]
        ])
    minibatches = [order[start:start + size] for start in range(0, len(order), size)]
    if rng is not None:
        rng.shuffle(minibatches)
    return minibatches


def collate(encoded, side, indices, tokenizer, device):
    tokens = tokenizer.pad(
        [{key: value[i] for key, value in encoded.items()} for i in indices], return_tensors="pt",
    )
    return {key: value.to(device) for key, value in tokens.items()}, torch.as_tensor(side[indices], device=device)


class CandidateEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(
            config.model, revision=config.revision, add_pooling_layer=False, use_safetensors=True,
        )
        self.encoder.embeddings.requires_grad_(False)
        self.encoder.encoder.layer[:config.frozen_layers].requires_grad_(False)
        self.classifier = nn.Sequential(
            nn.Linear(self.encoder.config.hidden_size + len(SIDE_FEATURES), 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, 1),
        )

    def forward(self, tokens, side):
        embedding = self.encoder(**tokens).last_hidden_state[:, 0]
        return self.classifier(torch.cat((embedding, side), dim=1)).squeeze(1)


def fit_pretrained(candidates, dialogues, evaluation, fold, *, config):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(int(os.environ.get("AVITO_TORCH_THREADS", "4")))
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    torch.manual_seed(SEED + fold)
    rng = np.random.default_rng(SEED + fold)
    tokenizer = AutoTokenizer.from_pretrained(config.model, revision=config.revision)
    tokenizer.deprecation_warnings["Asking-to-pad-a-fast-tokenizer"] = True
    known = dialogues.index[dialogues["target"].eq(NONE) | dialogues_with_exact_candidate(candidates, dialogues)]
    candidates = candidates[candidates["row_id"].isin(known)]
    target = labels(candidates, dialogues).to_numpy(dtype=np.float32)
    weights = 1 / np.sqrt(candidates.groupby("row_id")["row_id"].transform("size").to_numpy())
    weights = (weights / weights.mean()).astype(np.float32)
    encoded, side, lengths = neural_input(candidates, tokenizer, config.max_length)
    model = CandidateEncoder(config).to(device)
    parameters = [
        {"params": [p for p in model.encoder.parameters() if p.requires_grad], "lr": config.encoder_lr},
        {"params": model.classifier.parameters(), "lr": 4e-4},
    ]
    optimizer = torch.optim.AdamW(parameters, weight_decay=0.01, fused=device.type == "cuda")
    steps = config.epochs * ((len(candidates) + config.batch_size - 1) // config.batch_size)
    schedule = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=max(1, steps // 12), num_training_steps=steps)
    print(f"{config.model} · {device} · {len(candidates):,} кандидатов", flush=True)

    for epoch in range(config.epochs):
        start = perf_counter()
        model.train()
        model.encoder.embeddings.eval()
        model.encoder.encoder.layer[:config.frozen_layers].eval()
        for batch, indices in enumerate(batches(lengths, config.batch_size, rng), start=1):
            tokens, features = collate(encoded, side, indices, tokenizer, device)
            weight = torch.as_tensor(weights[indices], device=device)
            feedback = torch.as_tensor(target[indices], device=device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                loss = F.binary_cross_entropy_with_logits(model(tokens, features), feedback, weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
            schedule.step()
            if batch % 100 == 0:
                print(f"RuBERT · эпоха {epoch + 1}/{config.epochs} · батч {batch} · {perf_counter() - start:.0f} с", flush=True)
        print(f"RuBERT · эпоха {epoch + 1}/{config.epochs} · {perf_counter() - start:.0f} с", flush=True)

    model.eval()
    result = {}
    with torch.inference_mode():
        for split, frame in evaluation.items():
            encoded, side, lengths = neural_input(frame, tokenizer, config.max_length)
            scores = np.empty(len(frame), dtype=np.float32)
            for indices in batches(lengths, 2 * config.batch_size):
                tokens, features = collate(encoded, side, indices, tokenizer, device)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                    logits = model(tokens, features)
                scores[indices] = logits.float().sigmoid().cpu().numpy()
            result[split] = scores
    return result


def run_pretrained(data, candidates, variant="tiny"):
    scorer = partial(fit_pretrained, config=ENCODERS[variant])
    return run_cv(data, candidates, f"rubert-{variant}", scorer, modules=("pretrained.py",))
