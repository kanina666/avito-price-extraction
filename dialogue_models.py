"""GPU experiments for candidate selection within a dialogue."""

from functools import partial
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from experiments import run_cv
from pipeline import NONE, SEED, dialogues_with_exact_candidate, labels
from pretrained import ENCODERS, CandidateEncoder, batches, collate, neural_input


N_FOLDS = 5


def dialogue_loss(logits, groups, exact, null, n_groups):
    """Negative log marginal probability of every occurrence of the correct answer."""
    logits = logits.float()
    peak = null.expand(n_groups).scatter_reduce(0, groups, logits.detach(), reduce="amax")
    candidate_mass = (logits - peak[groups]).exp()
    null_mass = (null - peak).exp()
    total = null_mass.scatter_add(0, groups, candidate_mass)
    correct = torch.zeros_like(null_mass).scatter_add(0, groups, candidate_mass * exact)
    has_price = torch.zeros_like(null_mass).scatter_add(0, groups, exact).ne(0)
    correct = torch.where(has_price, correct, null_mass)
    return (total.log() - correct.clamp_min(torch.finfo(torch.float32).tiny).log()).mean()


def dialogue_batches(rows, lengths, size, rng):
    groups = list(rows.groupby(rows.to_numpy(), sort=False).indices.values())
    costs = np.array([lengths[indices].max() * np.sqrt(len(indices)) for indices in groups])
    minibatches = []
    for cluster in batches(costs, size, rng):
        gathered, count = [], 0
        for group in cluster:
            indices = groups[group]
            if gathered and count + len(indices) > size:
                minibatches.append(gathered)
                gathered, count = [], 0
            gathered.append(indices)
            count += len(indices)
        if gathered:
            minibatches.append(gathered)
    rng.shuffle(minibatches)
    return minibatches


def fine_tuning(model, encoder, frozen_layers, encoder_lr, epochs, steps, device, head_lr=4e-4):
    encoder.embeddings.requires_grad_(False)
    encoder.encoder.layer[:frozen_layers].requires_grad_(False)
    encoder_params = {id(p) for p in encoder.parameters()}
    optimizer = torch.optim.AdamW([
        {"params": [p for p in encoder.parameters() if p.requires_grad], "lr": encoder_lr},
        {"params": [p for p in model.parameters() if id(p) not in encoder_params], "lr": head_lr},
    ], weight_decay=0.01, fused=device.type == "cuda")
    total = epochs * steps
    schedule = get_linear_schedule_with_warmup(optimizer, max(1, total // 12), total)
    return optimizer, schedule


def train_mode(model, encoder, frozen_layers):
    model.train()
    encoder.embeddings.eval()
    encoder.encoder.layer[:frozen_layers].eval()


def backpropagate(loss, model, optimizer, schedule):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1)
    optimizer.step()
    schedule.step()


def fit_local(candidates, dialogues, evaluation, fold, *, hard_negatives=False):
    config = ENCODERS["base"]
    device = torch.device("cuda")
    torch.manual_seed(SEED + fold)
    rng = np.random.default_rng(SEED + fold)
    tokenizer = AutoTokenizer.from_pretrained(config.model, revision=config.revision)
    tokenizer.deprecation_warnings["Asking-to-pad-a-fast-tokenizer"] = True
    known = dialogues.index[dialogues["target"].eq(NONE) | dialogues_with_exact_candidate(candidates, dialogues)]
    candidates = candidates[candidates["row_id"].isin(known)]
    exact = labels(candidates, dialogues).to_numpy(np.float32)
    encoded, side, lengths = neural_input(candidates, tokenizer, config.max_length)
    model = CandidateEncoder(config).to(device)
    if not hard_negatives:
        model.null = nn.Parameter(torch.zeros((), device=device))
    epochs = [
        batches(lengths, config.batch_size, rng) if hard_negatives else
        dialogue_batches(candidates["row_id"], lengths, config.batch_size, rng)
        for _ in range(config.epochs)
    ]
    optimizer, schedule = fine_tuning(
        model, model.encoder, config.frozen_layers, config.encoder_lr, 1, sum(map(len, epochs)), device,
    )
    weight = 1 / np.sqrt(candidates.groupby("row_id")["row_id"].transform("size").to_numpy())
    weight = (weight / weight.mean()).astype(np.float32)
    for epoch, minibatches in enumerate(epochs):
        start = perf_counter()
        train_mode(model, model.encoder, config.frozen_layers)
        for group in minibatches:
            indices = group if hard_negatives else np.concatenate(group)
            tokens, features = collate(encoded, side, indices, tokenizer, device)
            gold = torch.as_tensor(exact[indices], device=device)
            with torch.autocast(device.type, dtype=torch.bfloat16):
                logits = model(tokens, features).float()
                if hard_negatives:
                    weights = torch.as_tensor(weight[indices], device=device)
                    if epoch:
                        # Reweight the negative candidates the model currently confuses with a price.
                        weights = weights * (1 + 3 * (1 - gold) * logits.detach().sigmoid().square())
                    loss = F.binary_cross_entropy_with_logits(logits, gold, weights)
                else:
                    owners = np.repeat(np.arange(len(group)), list(map(len, group)))
                    owners = torch.as_tensor(owners, device=device)
                    loss = dialogue_loss(logits, owners, gold, model.null, len(group))
            backpropagate(loss, model, optimizer, schedule)
        print(f"local · fold {fold + 1} · epoch {epoch + 1} · {perf_counter() - start:.0f}s", flush=True)

    model.eval()
    result = {}
    with torch.inference_mode():
        for split, frame in evaluation.items():
            encoded, side, lengths = neural_input(frame, tokenizer, config.max_length)
            scores = np.empty(len(frame), dtype=np.float32)
            for indices in batches(lengths, 2 * config.batch_size):
                tokens, features = collate(encoded, side, indices, tokenizer, device)
                with torch.autocast(device.type, dtype=torch.bfloat16):
                    logits = model(tokens, features).float()
                    scores[indices] = (logits - getattr(model, "null", 0)).sigmoid().cpu().numpy()
            result[split] = scores
    return result


def run_local(data, candidates, *, hard_negatives=False):
    name = "hard-negatives" if hard_negatives else "group-local"
    return run_cv(
        data, candidates, name, partial(fit_local, hard_negatives=hard_negatives),
        n_folds=N_FOLDS, modules=("dialogue_models.py", "pretrained.py"),
    )
