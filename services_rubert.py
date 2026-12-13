"""Fit a RuBERT selector with one class per candidate and a NONE class."""

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from experiments import CACHE
from pipeline import NONE
from services_nli import MODEL, REVISION, build_pair
from services_qwen import build_choices, changes, tune_margin


SERVICES_RUBERT = "Services · дообученный RuBERT"
MAX_TOKENS = 256
BATCH_SIZE = 16
EPOCHS = 3
SEED = 912
SLOTS = 4


def prepare(frame, spans, mixture, qa, tokenizer):
    mask = spans["vertical"].eq("Services")
    prior = spans.loc[mask, ["row_id", "surface"]].assign(score=mixture[mask.to_numpy()])
    prior = prior.groupby(["row_id", "surface"])["score"].max()
    ids, choices, pairs, targets, starts, priors = [], [], [], [], [0], []
    for row_id, messages, prices in build_choices(frame, spans, mixture, qa):
        labels = (NONE, *prices)
        ids.append(row_id)
        choices.append(labels)
        target = frame.at[row_id, "target"] if "target" in frame else None
        targets.append(labels.index(target) if target in labels else -1)
        context = "\n".join(
            ("Продавец: " if message["side"] else "Покупатель: ") + message["text"]
            for message in messages
        )
        pairs.append((context[-1250:], "Покупатель не назвал подходящую цену услуги."))
        priors.append(0.0)
        for price in prices:
            pairs.append(build_pair(messages, price))
            score = float(np.clip(prior.get((row_id, price), 0.12), 1e-4, 1 - 1e-4))
            priors.append(np.log(score / (1 - score)))
        starts.append(len(pairs))
    encoded = tokenizer(
        [p[0] for p in pairs], [p[1] for p in pairs],
        truncation="longest_first", max_length=MAX_TOKENS,
    )
    signature = hashlib.sha256(json.dumps(
        [ids, choices, pairs, targets, priors], ensure_ascii=False,
    ).encode()).hexdigest()
    return {
        "ids": pd.Index(ids), "choices": choices, "target": np.asarray(targets),
        "features": [dict(zip(encoded, values)) for values in zip(*encoded.values())],
        "prior": np.asarray(priors, dtype=np.float32), "offsets": np.asarray(starts),
        "signature": signature,
    }


class PriceSelector(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(MODEL, revision=REVISION, use_safetensors=True)
        self.encoder.embeddings.requires_grad_(False)
        self.encoder.encoder.layer[:-4].requires_grad_(False)
        self.head = nn.Linear(self.encoder.config.hidden_size, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, inputs, prior, row, column, size):
        state = self.encoder(**inputs).last_hidden_state[:, 0]
        score = self.head(state).squeeze(-1).float() + prior
        logits = score.new_full((size, SLOTS), -torch.inf)
        logits[row, column] = score
        return logits


def batches(data, indices, tokenizer, device):
    for start in range(0, len(indices), BATCH_SIZE):
        chats = indices[start:start + BATCH_SIZE]
        offsets = data["offsets"]
        counts = offsets[chats + 1] - offsets[chats]
        rows = np.repeat(np.arange(len(chats)), counts)
        pairs = np.concatenate([np.arange(offsets[i], offsets[i + 1]) for i in chats])
        cols = pairs - np.repeat(offsets[chats], counts)
        inputs = tokenizer.pad([data["features"][i] for i in pairs], return_tensors="pt").to(device)
        yield chats, inputs, torch.as_tensor(data["prior"][pairs], device=device), rows, cols


def predict(model, data, indices, tokenizer, device):
    model.eval()
    output = np.empty((len(indices), SLOTS), dtype=np.float32)
    with torch.inference_mode():
        offset = 0
        for chats, inputs, prior, rows, cols in batches(data, indices, tokenizer, device):
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(inputs, prior, rows, cols, len(chats))
            output[offset:offset + len(chats)] = logits.cpu().numpy()
            offset += len(chats)
    return output


def train_fold(train, datasets, fit, calibration, held, tokenizer, number):
    CACHE.mkdir(exist_ok=True)
    fingerprint = hashlib.sha256(Path(__file__).read_bytes())
    fingerprint.update(f"{MODEL}:{REVISION}:{number}".encode())
    for data in datasets.values():
        fingerprint.update(data["signature"].encode())
    for selection in (fit, calibration, held):
        fingerprint.update(selection.tobytes())
    path = CACHE / f"services-rubert-{fingerprint.hexdigest()[:20]}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as archive:
            return {key: archive[key] for key in archive.files}
    print(f"RuBERT Services fold {number + 1}: fit={len(fit)}, calibration={len(calibration)}, held={len(held)}", flush=True)
    torch.manual_seed(SEED + number)
    rng = np.random.default_rng(SEED + number)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PriceSelector().to(device)
    optimizer = torch.optim.AdamW([
        {"params": [p for p in model.encoder.parameters() if p.requires_grad], "lr": 2e-5},
        {"params": model.head.parameters(), "lr": 8e-5},
    ])
    steps = EPOCHS * ((len(fit) + BATCH_SIZE - 1) // BATCH_SIZE)
    scheduler = get_linear_schedule_with_warmup(optimizer, max(1, steps // 10), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    targets = train["target"]
    for epoch in range(EPOCHS):
        model.train()
        model.encoder.embeddings.eval()
        model.encoder.encoder.layer[:-4].eval()
        for chats, inputs, prior, rows, cols in batches(train, rng.permutation(fit), tokenizer, device):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(inputs, prior, rows, cols, len(chats))
                loss = nn.functional.cross_entropy(logits, torch.as_tensor(targets[chats], device=device))
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
        print(f"RuBERT Services fold {number + 1} epoch {epoch + 1}/{EPOCHS}", flush=True)
    outputs = {
        "calibration": predict(model, train, calibration, tokenizer, device),
        "held": predict(model, train, held, tokenizer, device),
    }
    for split in ("val", "test"):
        data = datasets[split]
        outputs[split] = predict(model, data, np.arange(len(data["ids"])), tokenizer, device)
    with NamedTemporaryFile(dir=CACHE, suffix=".npz", delete=False) as staged:
        np.savez_compressed(staged, **outputs)
    Path(staged.name).replace(path)
    return outputs


def top_choices(data, positions, scores):
    rows = []
    for position, row in zip(positions, scores, strict=True):
        labels = data["choices"][position]
        # A dialogue with no price candidates can only return NONE.
        if len(labels) == 1:
            rows.append((NONE, -np.inf))
            continue
        winner = 1 + row[1:len(labels)].argmax()
        rows.append((labels[winner], row[winner] - row[0]))
    return pd.DataFrame(rows, index=data["ids"][positions], columns=["surface", "margin"])


def evaluate_rubert(dialogues, frames, scores, qa, baseline, folds):
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    local = {split: frame.loc[frame["vertical"].eq("Services")] for split, frame in dialogues.items()}
    datasets = {split: prepare(frame, frames[split], scores[split], qa[split], tokenizer)
                for split, frame in local.items()}
    result = {split: values.copy() for split, values in baseline.items()}
    train = datasets["oof"]
    groups = folds.loc[train["ids"]].to_numpy()
    gold = local["oof"]["target"]
    out = []
    fold_settings = {}
    for fold in sorted(np.unique(groups)):
        held = np.flatnonzero(groups == fold)
        allowed = np.flatnonzero(groups != fold)
        fit, calibration = train_test_split(
            allowed, test_size=0.25, random_state=SEED + int(fold),
            stratify=gold.iloc[allowed].ne(NONE),
        )
        fit = fit[(train["target"][fit] >= 0) & (np.diff(train["offsets"])[fit] > 1)]
        logits = train_fold(train, datasets, fit, calibration, held, tokenizer, int(fold))
        top = top_choices(train, calibration, logits["calibration"])
        cutoff = tune_margin(top, gold)
        selected = top_choices(train, held, logits["held"])
        result["oof"].loc[selected.index] = selected.surface.where(selected.margin.ge(cutoff), NONE)
        fold_settings[int(fold) + 1] = {
            "cutoff": cutoff,
            **changes(local["oof"].loc[selected.index], baseline["oof"], result["oof"]),
        }
        out.append((selected, logits["val"], logits["test"]))
    cutoff = tune_margin(pd.concat([item[0] for item in out]), gold)
    for position, split in enumerate(("val", "test"), 1):
        data = datasets[split]
        selected = top_choices(data, np.arange(len(data["ids"])), np.mean([item[position] for item in out], axis=0))
        result[split].loc[selected.index] = selected.surface.where(selected.margin.ge(cutoff), NONE)
    audit = {split: changes(local[split], baseline[split], result[split]) for split in ("oof", "val")}
    return result, audit | {"folds": fold_settings, "cutoff": cutoff}
