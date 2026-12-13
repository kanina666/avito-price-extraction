"""Fit NF4 QLoRA adapters to predict a price ID or NONE in Services."""

import hashlib
import json
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

from experiments import CACHE
from pipeline import NONE
from services_qwen import build_choices, changes, tune_margin
from services_rubert import top_choices


SERVICES_QLORA = "Services · Qwen3-4B QLoRA"
MODEL = "unsloth/Qwen3-4B-Instruct-2507-bnb-4bit"
REVISION = "f12db89cd5156e090618dded9b4367f23f8f3b33"
MAX_TOKENS = 256
MICROBATCH = 4
ACCUMULATE = 4
ADAPTER_LAYERS = 8
SEED = 1207
LEARNING_RATE = 2e-4
SYSTEM = (
    "Выбери максимальную подходящую цену услуги, которую покупатель сам предложил, "
    "принял или указал как бюджет. Вопрос о чужой цене, отказ, размеры и время не считаются. "
    "Если подходящей цены среди вариантов нет, ответь 0. Ответ — одна цифра."
)


def prepare(frame, spans, mixture, qa, tokenizer):
    row_ids, choices, targets, prompts = [], [], [], []
    for row_id, messages, prices in build_choices(frame, spans, mixture, qa):
        labels = (NONE, *prices)
        target = frame.at[row_id, "target"] if "target" in frame else None
        dialog = "\n".join(
            ("Продавец: " if m["side"] else "Покупатель: ") + m["text"].replace("<|", "‹|")
            for m in messages
        )
        options = "\n".join(f"{i} = {value.replace('<|', '‹|')}" for i, value in enumerate(labels))
        prompts.append(
            f"<|im_start|>system\n{SYSTEM}<|im_end|>\n"
            f"<|im_start|>user\nДиалог:\n{dialog}\nВарианты:\n{options}<|im_end|>\n"
            "<|im_start|>assistant\nОтвет: "
        )
        row_ids.append(row_id)
        choices.append(labels)
        targets.append(labels.index(target) if target in labels else -1)
    sequences = tokenizer(prompts, add_special_tokens=False, verbose=False).input_ids
    sequences = [ids if len(ids) <= MAX_TOKENS else ids[:70] + ids[-(MAX_TOKENS - 70):] for ids in sequences]
    key = hashlib.sha256(json.dumps(
        [row_ids, choices, targets, sequences], ensure_ascii=False,
    ).encode()).hexdigest()
    return {
        "ids": pd.Index(row_ids), "choices": choices, "target": np.asarray(targets),
        "tokens": sequences, "lengths": np.array([len(ids) for ids in sequences]), "signature": key,
    }


def load_qlora():
    from peft import LoraConfig, get_peft_model

    if not torch.cuda.is_available():
        raise RuntimeError("The QLoRA experiment requires CUDA")
    base = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, device_map={"": 0}, dtype=torch.bfloat16,
        use_safetensors=True, attn_implementation="sdpa",
    )
    if not base.is_loaded_in_4bit:
        raise RuntimeError("Expected NF4 4-bit checkpoint for QLoRA")
    base.config.use_cache = False
    base.requires_grad_(False)
    layers = base.config.num_hidden_layers
    return get_peft_model(base, LoraConfig(
        task_type="CAUSAL_LM", r=8, lora_alpha=16, lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        layers_to_transform=list(range(layers - ADAPTER_LAYERS, layers)), layers_pattern="layers",
    ))


def batch_logits(model, data, batch, tokenizer, digit_ids):
    inputs = tokenizer.pad({"input_ids": [data["tokens"][i] for i in batch]},
                           return_tensors="pt", pad_to_multiple_of=8).to("cuda")
    base = model.get_base_model()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        hidden = base.model(**inputs, use_cache=False).last_hidden_state
        last = inputs.attention_mask.sum(dim=1) - 1
        state = hidden[torch.arange(len(batch), device="cuda"), last]
        # Only the four answer tokens are needed instead of the full language-model head.
        digits = base.get_output_embeddings().weight[digit_ids]
        logits = nn.functional.linear(state, digits).float()
    counts = torch.as_tensor([len(data["choices"][i]) for i in batch], device="cuda")
    return logits.masked_fill(torch.arange(4, device="cuda") >= counts[:, None], -torch.inf)


def batches(data, positions, rng=None):
    if rng is not None:
        positions = rng.permutation(positions)
    result = []
    for start in range(0, len(positions), 128):
        block = positions[start:start + 128]
        block = block[np.argsort(data["lengths"][block], kind="stable")]
        result.extend(block[i:i + MICROBATCH] for i in range(0, len(block), MICROBATCH))
    if rng is not None:
        rng.shuffle(result)
    return result


def predict(model, data, positions, tokenizer, digits):
    model.eval()
    output = np.empty((len(data["ids"]), 4), dtype=np.float32)
    with torch.inference_mode():
        for batch in batches(data, positions):
            output[batch] = batch_logits(model, data, batch, tokenizer, digits).cpu().numpy()
    return output[positions]


def log_progress(message):
    print(message, flush=True)
    with (CACHE / "services-qlora-progress.log").open("a", encoding="utf-8") as log:
        log.write(message + "\n")


def train_fold(datasets, fit, calibration, held, tokenizer, fold):
    CACHE.mkdir(exist_ok=True)
    key = hashlib.sha256(Path(__file__).read_bytes())
    key.update(f"{MODEL}:{REVISION}:{fold}".encode())
    for data in datasets.values():
        key.update(data["signature"].encode())
    for indices in (fit, calibration, held):
        key.update(indices.tobytes())
    cache = CACHE / f"services-qlora-{key.hexdigest()[:20]}.npz"
    if cache.exists():
        with np.load(cache, allow_pickle=False) as archive:
            return {name: archive[name] for name in archive.files}

    torch.manual_seed(SEED + fold)
    model = load_qlora()
    started = time.monotonic()
    train = datasets["oof"]
    digits = torch.as_tensor([tokenizer.encode(str(i), add_special_tokens=False)[0] for i in range(4)],
                             device="cuda")
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=LEARNING_RATE, fused=True)
    chunks = batches(train, fit, np.random.default_rng(SEED + fold))
    steps = (len(chunks) + ACCUMULATE - 1) // ACCUMULATE
    scheduler = get_linear_schedule_with_warmup(optimizer, max(1, steps // 12), steps)
    model.train()
    log_progress(f"QLoRA fold {fold + 1}: {len(fit)} train, {len(calibration)} calibration, {len(chunks)} microbatches")
    for start in range(0, len(chunks), ACCUMULATE):
        block = chunks[start:start + ACCUMULATE]
        optimizer.zero_grad(set_to_none=True)
        for batch in block:
            logits = batch_logits(model, train, batch, tokenizer, digits)
            targets = torch.as_tensor(train["target"][batch], device="cuda")
            loss = nn.functional.cross_entropy(logits, targets)
            (loss / len(block)).backward()
        nn.utils.clip_grad_norm_(parameters, 1)
        optimizer.step()
        scheduler.step()
        if (start // ACCUMULATE + 1) % 10 == 0:
            log_progress(f"Fold {fold + 1} step {start // ACCUMULATE + 1}/{steps}, loss {loss.item():.4f}, {time.monotonic() - started:.0f}s")
    outputs = {
        "calibration": predict(model, train, calibration, tokenizer, digits),
        "held": predict(model, train, held, tokenizer, digits),
    }
    for split in ("val", "test"):
        data = datasets[split]
        outputs[split] = predict(model, data, np.arange(len(data["ids"])), tokenizer, digits)
    model.save_pretrained(cache.with_suffix(""), save_embedding_layers=False)
    with NamedTemporaryFile(dir=CACHE, suffix=".npz", delete=False) as staged:
        np.savez_compressed(staged, **outputs)
    Path(staged.name).replace(cache)
    log_progress(f"QLoRA fold {fold + 1} finished in {time.monotonic() - started:.0f}s")
    return outputs


def evaluate_qlora(dialogues, frames, scores, qa, baseline, folds):
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    tokenizer.padding_side = "right"
    assert all(len(tokenizer.encode(str(i), add_special_tokens=False)) == 1 for i in range(4))
    local = {split: frame.loc[frame["vertical"].eq("Services")] for split, frame in dialogues.items()}
    datasets = {split: prepare(frame, frames[split], scores[split], qa[split], tokenizer)
                for split, frame in local.items()}
    train = datasets["oof"]
    groups = folds.loc[train["ids"]].to_numpy()
    gold = local["oof"]["target"]
    out = []
    result = {split: values.copy() for split, values in baseline.items()}
    fold_settings = {}
    for fold in sorted(np.unique(groups)):
        held = np.flatnonzero(groups == fold)
        allowed = np.flatnonzero(groups != fold)
        fit, calibration = train_test_split(
            allowed, test_size=0.25, random_state=SEED + int(fold),
            stratify=gold.iloc[allowed].ne(NONE),
        )
        fit = fit[(train["target"][fit] >= 0) & np.array([len(train["choices"][i]) > 1 for i in fit])]
        logits = train_fold(datasets, fit, calibration, held, tokenizer, int(fold))
        calibration_top = top_choices(train, calibration, logits["calibration"])
        cutoff = tune_margin(calibration_top, gold)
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
