"""Use a local Qwen3-4B-Instruct model to choose an existing price or NONE."""

import hashlib
import json
import re
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from urllib.request import ProxyHandler, Request, build_opener

import numpy as np
import pandas as pd

from experiments import CACHE
from pipeline import NONE, compute_metric


SERVICES_QWEN = "Services · выбор цены Qwen3-4B"
SERVER = "http://127.0.0.1:18763"
MODEL = "Qwen3-4B-Instruct-2507-Q4_K_M"
INSTRUCTION = """Выбери цену услуги, которую клиент предложил, принял или назвал своим бюджетом для этой сделки. Если таких цен несколько, выбери наибольшую из подходящих сопоставимых цен. Отдельно учитывай ставку за единицу, если клиент её предложил или принял.
Цена продавца, которую клиент только уточняет или отвергает, и цена другой сделки сами по себе не подходят. Время, размеры, суммы скидки и доплаты сами по себе не цена услуги. При отсутствии подходящей цены выбери 0.
Ответ — одна цифра из списка. Анализируй только содержание диалога.
Примеры:
Клиент: «Вы просите 2000 в час? Могу предложить 1700». 1 = 2000, 2 = 1700. Ответ 2.
Клиент: «Вы берёте 1500 за выезд?» Продавец: «Да». 1 = 1500. Ответ 0.
Продавец: «За час 2500». Клиент: «2500 в час меня устроит». 1 = 2500. Ответ 1.
Клиент: «Бюджет от 3000 до 4000». 1 = 3000, 2 = 4000. Ответ 2."""


def build_choices(frame, spans, scores, qa):
    ranked = spans.loc[spans["vertical"].eq("Services")].assign(
        score=scores[spans["vertical"].eq("Services").to_numpy()],
    ).sort_values(["score", "amount_log"], ascending=False, kind="stable")
    ranked = ranked.drop_duplicates(["row_id", "surface"]).groupby("row_id", sort=False).head(2)
    top = ranked.groupby("row_id", sort=False)["surface"].agg(list)
    for row in frame.itertuples():
        values = [*top.get(row.Index, []), qa.at[row.Index, "surface"]]
        choices = tuple(dict.fromkeys(value for value in values if isinstance(value, str) and value != NONE))
        yield row.Index, row.messages, choices


def render_prompt(messages, choices, budget):
    mentions = [
        re.compile(
            (r"(?<!\d)" if value[0].isdigit() else "")
            + re.escape(value)
            + (r"(?!\d)" if value[-1].isdigit() else "")
        )
        for value in choices
    ]
    lines = []
    for message in messages:
        role = "Продавец" if message["side"] else "Клиент"
        content = message["text"].replace("<|", "‹|")
        # Keep the locations of each option visible even in a long message.
        markers = "" if message["side"] else " ".join(
            f"[вариант {i}]" for i, mention in enumerate(mentions, 1) if mention.search(message["text"])
        )
        lines.append(f"{role} {markers}: {content}")
    chat = "\n".join(lines)
    if len(chat) > budget:
        marked = "\n".join(line[:160] for line in lines if "[вариант " in line)[:budget // 4]
        chat = chat[:budget // 4] + "\n[…]\n" + marked + "\n[…]\n" + chat[-budget // 2:]
    options = "\n".join(f"{i} = {value.replace('<|', '‹|')}" for i, value in enumerate(choices, 1))
    return (
        f"<|im_start|>system\n{INSTRUCTION}<|im_end|>\n"
        f"<|im_start|>user\nДиалог:\n{chat}\nВарианты:\n{options}\n0 = NONE<|im_end|>\n"
        "<|im_start|>assistant\nОтвет: "
    )


def score_choice(messages, choices):
    grammar = "root ::= " + " | ".join(f'"{digit}"' for digit in range(len(choices) + 1))
    for budget in (3000, 1500):
        body = {
            "prompt": render_prompt(messages, choices, budget),
            "grammar": grammar, "n_predict": 1, "temperature": 1,
            "samplers": ["temperature"], "repeat_penalty": 1, "n_probs": len(choices) + 1,
            "post_sampling_probs": True, "cache_prompt": True,
            # Qwen tokenizer IDs 15–18 are the single tokens "0"–"3".
            "logit_bias": [[15 + digit, 100] for digit in range(len(choices) + 1)],
        }
        req = Request(SERVER + "/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with build_opener(ProxyHandler({})).open(req, timeout=180) as response:
            answer = json.load(response)
        if not answer.get("truncated"):
            break
    else:
        raise ValueError("Qwen input exceeded the local model context")
    predictions = answer["completion_probabilities"][0]["top_probs"]
    probabilities = {row["token"]: row["prob"] for row in predictions if row["token"].isdigit()}
    if set(probabilities) != set(map(str, range(len(choices) + 1))):
        raise ValueError(f"Unexpected constrained Qwen probabilities: {probabilities}")
    if not np.isclose(sum(probabilities.values()), 1, atol=1e-5):
        raise ValueError("Qwen probabilities must be normalized over the candidate IDs and NONE")
    best = max(range(1, len(choices) + 1), key=lambda i: probabilities[str(i)])
    margin = np.log(max(probabilities[str(best)], 1e-30)) - np.log(max(probabilities["0"], 1e-30))
    return choices[best - 1], float(margin)


def infer(frame, spans, scores, qa):
    CACHE.mkdir(exist_ok=True)
    with sqlite3.connect(CACHE / "services-qwen-v1.sqlite") as db:
        db.execute("CREATE TABLE IF NOT EXISTS replies (key TEXT PRIMARY KEY, surface TEXT, margin REAL)")
        saved = {key: (surface, margin) for key, surface, margin in db.execute("SELECT * FROM replies")}
        results, pending = {}, []
        for row_id, messages, choices in build_choices(frame, spans, scores, qa):
            if not choices:
                results[row_id] = (NONE, -np.inf)
                continue
            fingerprint = MODEL + render_prompt(messages, choices, 3000)
            key = hashlib.sha256(fingerprint.encode()).hexdigest()
            if key in saved:
                results[row_id] = saved[key]
            else:
                pending.append((row_id, key, messages, choices))
        if pending:
            with ThreadPoolExecutor(max_workers=6) as pool:
                scored = pool.map(lambda row: score_choice(row[2], row[3]), pending)
                for (row_id, key, _, _), (surface, margin) in zip(pending, scored, strict=True):
                    db.execute("INSERT OR REPLACE INTO replies VALUES (?, ?, ?)", (key, surface, margin))
                    db.commit()
                    results[row_id] = surface, margin
    return pd.DataFrame.from_dict(results, orient="index", columns=["surface", "margin"]).reindex(frame.index)


def tune_margin(top, expected):
    ordered = top.loc[top.surface.ne(NONE)].sort_values("margin")
    grid = np.r_[ordered["margin"].unique(), np.inf]
    exact = ordered.surface.eq(expected.loc[ordered.index])
    below = np.searchsorted(ordered.margin.to_numpy(), grid)
    hits = exact.sum() - np.r_[0, exact.cumsum()][below]
    f1 = 2 * hits / np.maximum(1, len(ordered) - below + expected.ne(NONE).sum())
    return float(grid[np.flatnonzero(f1 == f1.max())[-1]])


def evaluate_qwen(dialogues, frames, scores, qa, baseline, folds, update_floor):
    return evaluate_price_selector(dialogues, frames, scores, qa, baseline, folds, update_floor, infer)


def evaluate_price_selector(dialogues, frames, scores, qa, baseline, folds, update_floor, predict_top):
    local = {split: data.loc[data["vertical"].eq("Services")] for split, data in dialogues.items()}
    train = predict_top(local["oof"], frames["oof"], scores["oof"], qa["oof"])
    val = predict_top(local["val"], frames["val"], scores["val"], qa["val"])
    result = {split: values.copy() for split, values in baseline.items()}
    fold_settings = {}
    for fold in sorted(folds.unique()):
        held = folds.loc[train.index].eq(fold)
        cutoff = tune_margin(train.loc[~held], local["oof"].loc[~held, "target"])
        top = train.loc[held]
        result["oof"].loc[top.index] = top.surface.where(top.margin.ge(cutoff), NONE)
        fold_settings[int(fold) + 1] = {
            "cutoff": cutoff,
            **changes(local["oof"].loc[held], baseline["oof"], result["oof"]),
        }
    cutoff = tune_margin(train, local["oof"]["target"])
    result["val"].loc[val.index] = val.surface.where(val.margin.ge(cutoff), NONE)
    previous_f1 = compute_metric(dialogues["val"], baseline["val"])["F1"].mean()
    current_f1 = compute_metric(dialogues["val"], result["val"])["F1"].mean()
    if current_f1 > max(update_floor, previous_f1):
        test = predict_top(local["test"], frames["test"], scores["test"], qa["test"])
        result["test"].loc[test.index] = test.surface.where(test.margin.ge(cutoff), NONE)
    audit = {split: changes(local[split], baseline[split], result[split]) for split in ("oof", "val")}
    return result, audit | {"folds": fold_settings, "cutoff": cutoff}


def changes(frame, before, after):
    target = frame["target"]
    old, new = before.loc[target.index], after.loc[target.index]
    changed = old.ne(new)
    return {
        "f1": float(compute_metric(frame, new).at["Services", "F1"]),
        "exact": int((new.ne(NONE) & new.eq(target)).sum()),
        "recovered": int((changed & new.ne(NONE) & new.eq(target)).sum()),
        "added_wrong": int((changed & new.ne(NONE) & new.ne(target)).sum()),
        "added_at_none": int((changed & new.ne(NONE) & target.eq(NONE)).sum()),
        "lost_exact": int((changed & old.ne(NONE) & old.eq(target)).sum()),
    }
