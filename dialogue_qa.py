"""Role-aware dialogue windows for candidate ranking and extractive QA."""

from dataclasses import dataclass
from functools import partial
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

from dialogue_models import N_FOLDS, backpropagate, dialogue_batches, dialogue_loss, fine_tuning, train_mode
from experiments import run_cv
from pipeline import NONE, SEED
from pretrained import ENCODERS, VERTICAL_TEXT, batches


QA = "MilyaShams/rubert-russian-qa-sberquad", "e91859a0f4e34ce2208074dd14b94d7c932614cf"
MAX_TOKENS = 160
OVERLAP = 40
MAX_SPAN = 12
BATCH_SIZE = 32
EPOCHS = 2
QUESTION = "Какую максимальную цену покупатель предложил или считает приемлемой?"


@dataclass
class Window:
    row: int
    tokens: list
    locations: np.ndarray
    gold: list
    candidates: list


def build_windows(dialogues, spans, tokenizer, qa):
    """Keep offsets into the original buyer message and retain seller context."""
    messages = [m["text"] for items in dialogues["messages"] for m in items]
    encoded = tokenizer(messages, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
    prefixes = {
        side: tokenizer.encode("Продавец:" if side else "Покупатель:", add_special_tokens=False)
        for side in (False, True)
    }
    prompt = {}
    for vertical, category in VERTICAL_TEXT.items():
        text = f"{category}. {QUESTION}" if qa else category
        prompt[vertical] = [tokenizer.cls_token_id, *tokenizer.encode(text, add_special_tokens=False),
                            tokenizer.sep_token_id]
    span_by_row = spans.groupby("row_id", sort=False).indices
    span_values = [] if qa else list(spans[["message_index", "start", "end", "surface"]].itertuples(index=False))
    windows, message_offset = [], 0
    for row in dialogues.itertuples():
        ids, locations = [], []
        for index, message in enumerate(row.messages):
            side = message["side"]
            ids.extend(prefixes[side])
            locations.extend([(-1, -1, -1)] * len(prefixes[side]))
            offset = message_offset + index
            ids.extend(encoded["input_ids"][offset])
            locations.extend(
                (index, lo, hi) if not side and hi > lo else (-1, -1, -1)
                for lo, hi in encoded["offset_mapping"][offset]
            )
        message_offset += len(row.messages)
        if not ids:
            continue
        prefix = prompt[row.vertical]
        width = MAX_TOKENS - len(prefix) - 1
        row_windows = []
        located = {}
        target = getattr(row, "target", NONE)
        for lower in range(0, len(ids), width - OVERLAP):
            upper = min(lower + width, len(ids))
            window_locations = np.array(
                [(-1, -1, -1)] * len(prefix) + locations[lower:upper] + [(-1, -1, -1)],
                dtype=np.int32,
            )
            window = Window(
                row.Index, prefix + ids[lower:upper] + [tokenizer.sep_token_id], window_locations, [], [],
            )
            row_windows.append(window)
            buyers = np.flatnonzero(window_locations[:, 0] >= 0)
            starts = {(int(m), int(lo)): i for i in buyers for m, lo, _ in [window_locations[i]]}
            ends = {(int(m), int(hi)): i for i in buyers for m, _, hi in [window_locations[i]]}
            if qa and target != NONE:
                for (m, lo), i in starts.items():
                    j = ends.get((m, lo + len(target)), -1)
                    if i <= j < i + MAX_SPAN and row.messages[m]["text"].startswith(target, lo):
                        window.gold.append((i, j))
            if not qa:
                for position in span_by_row.get(row.Index, ()):
                    idx, left, right, _ = span_values[position]
                    i = starts.get((idx, left))
                    j = ends.get((idx, right))
                    if i is None or j is None:
                        choices = buyers[window_locations[buyers, 0] == idx]
                        if i is None:
                            hit = choices[(window_locations[choices, 1] <= left) & (window_locations[choices, 2] > left)]
                            i = int(hit[0]) if len(hit) else None
                        if j is None:
                            hit = choices[(window_locations[choices, 1] < right) & (window_locations[choices, 2] >= right)]
                            j = int(hit[-1]) if len(hit) else None
                    if i is not None and j is not None and i <= j:
                        margin = min(i - len(prefix), len(window.tokens) - 2 - j)
                        if position not in located or margin > located[position][0]:
                            located[position] = (margin, window, i, j)
            if upper == len(ids):
                break
        for position, (_, window, i, j) in located.items():
            window.candidates.append((position, i, j))
            if span_values[position].surface == target:
                window.gold.append((i, j))
        windows.extend(row_windows if qa else [w for w in row_windows if w.candidates])
    return windows


def collate_windows(windows, tokenizer, device):
    tokens = tokenizer.pad({"input_ids": [w.tokens for w in windows]}, return_tensors="pt")
    return {key: value.to(device) for key, value in tokens.items()}


def qa_loss(start, end, windows, device):
    valid = np.zeros(start.shape, bool)
    good = []
    for index, window in enumerate(windows):
        valid[index, :len(window.locations)] = window.locations[:, 0] >= 0
        valid[index, 0] = True
        good.extend((index, left, right) for left, right in (window.gold or [(0, 0)]))
    gold = np.array(good)
    mask = torch.as_tensor(valid, device=device)
    start = start.float().masked_fill(~mask, -torch.inf).log_softmax(dim=1)
    end = end.float().masked_fill(~mask, -torch.inf).log_softmax(dim=1)
    owner, left, right = torch.as_tensor(gold.T.copy(), device=device)
    mass = (start[owner, left] + end[owner, right]).exp()
    return -torch.zeros(len(start), device=device).scatter_add(0, owner, mass).clamp_min(1e-30).log().mean()


def group_coordinates(windows):
    return np.array([
        (index, position, left, right)
        for index, window in enumerate(windows) for position, left, right in window.candidates
    ], dtype=np.int64).T


def qa_top(start, end, window):
    locations = window.locations
    n = len(locations)
    first = np.arange(n)[:, None]
    last = first + np.arange(MAX_SPAN)[None, :]
    safe_last = last.clip(max=n - 1)
    scores = (start[first] - start[0]) + (end[safe_last] - end[0])
    allowed = (last < n) & (locations[first, 0] >= 0) & (locations[first, 0] == locations[safe_last, 0])
    if not allowed.any():
        return -np.inf, -1, -1, -1
    scores[~allowed] = -np.inf
    i, width = np.unravel_index(scores.argmax(), scores.shape)
    m, lo, _ = locations[i]
    return scores[i, width], m, lo, locations[i + width, 2]


def fit_windows(candidates, dialogues, evaluation, fold, *, data, original, qa, prepared):
    config = ENCODERS["base"]
    checkpoint = QA if qa else (config.model, config.revision)
    device = torch.device("cuda")
    torch.manual_seed(SEED + fold)
    rng = np.random.default_rng(SEED + fold)
    if not prepared:
        tokenizer = AutoTokenizer.from_pretrained(checkpoint[0], revision=checkpoint[1])
        tokenizer.deprecation_warnings["Asking-to-pad-a-fast-tokenizer"] = True
        prepared["tokenizer"] = tokenizer
        prepared["eval"] = {
            split: build_windows(data[split].drop(columns="target", errors="ignore"), original[split], tokenizer, qa)
            for split in ("val", "test")
        }
    tokenizer = prepared["tokenizer"]
    model = AutoModelForQuestionAnswering.from_pretrained(
        checkpoint[0], revision=checkpoint[1], use_safetensors=True,
    ).to(device)
    if not qa:
        model.null = torch.nn.Parameter(torch.zeros((), device=device))
    train = build_windows(dialogues, candidates, tokenizer, qa)
    available = {w.row for w in train if w.gold}
    known = available | set(dialogues.index[dialogues["target"].eq(NONE)])
    train = [w for w in train if w.row in known]
    print(f"windows · fold {fold + 1} · {len(train):,} windows · {len(available):,} positives", flush=True)
    if not qa:
        candidate_gold = candidates["surface"].eq(candidates["row_id"].map(dialogues["target"])).to_numpy(np.float32)
    lengths = np.array([len(w.tokens) for w in train])
    rows = pd.Series([w.row for w in train])
    epochs = [
        batches(lengths, BATCH_SIZE, rng) if qa else dialogue_batches(rows, lengths, BATCH_SIZE, rng)
        for _ in range(EPOCHS)
    ]
    optimizer, schedule = fine_tuning(
        model, model.bert, config.frozen_layers, 3e-5, 1, sum(map(len, epochs)), device,
        head_lr=8e-5 if qa else 4e-4,
    )
    for epoch, minibatches in enumerate(epochs):
        start_time = perf_counter()
        train_mode(model, model.bert, config.frozen_layers)
        for group in minibatches:
            indices = group if qa else np.concatenate(group)
            windows = [train[i] for i in indices]
            tokens = collate_windows(windows, tokenizer, device)
            with torch.autocast(device.type, dtype=torch.bfloat16):
                output = model(**tokens)
                start, end = output.start_logits, output.end_logits
                if qa:
                    loss = qa_loss(start, end, windows, device)
                else:
                    win, position, left, right = group_coordinates(windows)
                    owners = np.repeat(np.arange(len(group)), list(map(len, group)))[win]
                    loss = dialogue_loss(
                        start[win, left].float() + end[win, right].float(),
                        torch.as_tensor(owners, device=device),
                        torch.as_tensor(candidate_gold[position], device=device),
                        model.null, len(group),
                    )
            backpropagate(loss, model, optimizer, schedule)
        print(f"windows · fold {fold + 1} · epoch {epoch + 1} · {perf_counter() - start_time:.0f}s", flush=True)

    model.eval()
    result = {}
    with torch.inference_mode():
        for split, frame in evaluation.items():
            if split == "oof":
                held = data["train"].loc[~data["train"].index.isin(dialogues.index)].drop(columns="target")
                spans = original["train"][original["train"]["row_id"].isin(held.index)]
                windows = build_windows(held, spans, tokenizer, qa)
            else:
                windows = prepared["eval"][split]
            lengths = np.array([len(w.tokens) for w in windows])
            if qa:
                scores = np.full((len(frame), 4), -np.inf, dtype=np.float32)
                positions = {row: i for i, row in enumerate(frame["row_id"])}
            else:
                scores = np.zeros(len(frame), dtype=np.float32)
            for indices in batches(lengths, 2 * BATCH_SIZE):
                batch = [windows[i] for i in indices]
                tokens = collate_windows(batch, tokenizer, device)
                with torch.autocast(device.type, dtype=torch.bfloat16):
                    output = model(**tokens)
                start, end = output.start_logits.float(), output.end_logits.float()
                if qa:
                    for left, right, window in zip(start.cpu().numpy(), end.cpu().numpy(), batch):
                        answer = qa_top(left, right, window)
                        i = positions[window.row]
                        if answer[0] > scores[i, 0]:
                            scores[i] = answer
                else:
                    win, position, left, right = group_coordinates(batch)
                    scores[position] = (start[win, left] + end[win, right] - model.null).sigmoid().cpu().numpy()
            result[split] = scores
    return result


def run_windows(data, candidates, *, qa=False):
    if qa:
        cases = {split: frame.index.to_frame(index=False) for split, frame in data.items()}
    else:
        cases = candidates
    scorer = partial(fit_windows, data=data, original=candidates, qa=qa, prepared={})
    return run_cv(
        data, cases, "extractive-qa" if qa else "group-dialogue", scorer,
        n_folds=N_FOLDS, modules=("dialogue_qa.py", "dialogue_models.py", "pretrained.py"),
    )
