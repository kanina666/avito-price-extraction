"""Use pretrained Russian NLI scores to select a price in Services."""

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from experiments import CACHE
from pipeline import NONE
from services_qwen import build_choices, evaluate_price_selector


SERVICES_NLI = "Services · проверка цены RuBERT NLI"
MODEL = "cointegrated/rubert-base-cased-nli-threeway"
REVISION = "920cbb52ef830e94461bf141ec2119979b6049e2"
MAX_TOKENS = 384
BATCH_SIZE = 48


def build_pair(messages, price):
    lines = []
    marker = f"«{price}»"
    focus = None
    for message in messages:
        role = "Продавец" if message["side"] else "Покупатель"
        text = message["text"]
        if not message["side"]:
            start = text.find(price)
            if start != -1:
                focus = sum(len(line) + 1 for line in lines) + len(role) + 2 + start
                text = text[:start] + marker + text[start + len(price):]
        lines.append(f"{role}: {text}")
    premise = "\n".join(lines)
    if len(premise) > 1250:
        center = focus if focus is not None else len(premise) - 625
        start = min(max(0, center - 625), len(premise) - 1250)
        premise = premise[start:start + 1250]
    return premise, f"Покупатель готов заплатить {price} за эту услугу."


def score_pairs(pairs):
    if not pairs:
        return np.empty(0)
    CACHE.mkdir(exist_ok=True)
    key = hashlib.sha256(json.dumps(
        [MODEL, REVISION, MAX_TOKENS, pairs], ensure_ascii=False,
    ).encode()).hexdigest()
    path = CACHE / f"services-nli-{key}.npy"
    if path.exists():
        return np.load(path, allow_pickle=False)

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, revision=REVISION, use_safetensors=True)
    model = model.to(device).eval()
    label_ids = {name.casefold(): index for name, index in model.config.label2id.items()}
    entailment = label_ids["entailment"]
    alternatives = [label_ids["contradiction"], label_ids["neutral"]]
    order = sorted(range(len(pairs)), key=lambda index: len(pairs[index][0]))
    scores = np.empty(len(pairs), dtype=np.float32)
    with torch.inference_mode():
        for offset in range(0, len(order), BATCH_SIZE):
            batch = order[offset:offset + BATCH_SIZE]
            premises, hypotheses = zip(*(pairs[index] for index in batch))
            inputs = tokenizer(
                list(premises), list(hypotheses), padding=True, truncation="only_first",
                max_length=MAX_TOKENS, return_tensors="pt",
            ).to(device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(**inputs).logits.float()
            scores[batch] = (logits[:, entailment] - logits[:, alternatives].logsumexp(dim=-1)).cpu().numpy()
    with NamedTemporaryFile(dir=CACHE, suffix=".npy", delete=False) as staged:
        np.save(staged, scores)
    Path(staged.name).replace(path)
    return scores


def infer(frame, spans, mixture, qa):
    choices_by_chat = list(build_choices(frame, spans, mixture, qa))
    pairs = [build_pair(messages, price)
             for _, messages, choices in choices_by_chat for price in choices]
    scores = score_pairs(pairs)
    rows = []
    start = 0
    for row_id, _, choices in choices_by_chat:
        end = start + len(choices)
        if choices:
            best = int(scores[start:end].argmax())
            rows.append((row_id, choices[best], scores[start + best]))
        else:
            rows.append((row_id, NONE, -np.inf))
        start = end
    return pd.DataFrame(rows, columns=["row_id", "surface", "margin"]).set_index("row_id").reindex(frame.index)


def evaluate_nli(dialogues, frames, scores, qa, baseline, folds, update_floor):
    return evaluate_price_selector(dialogues, frames, scores, qa, baseline, folds, update_floor, infer)
