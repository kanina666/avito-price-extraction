"""Compare ruRoBERTa-large with the locked 0.8520 submission configuration."""

import os

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from decisions import (
    cached_stack, evaluate_policies, evaluate_vertical_models, paired_bootstrap,
)
from pipeline import VERTICALS, best_candidate, compute_metric, decode, write_submission


REFERENCE = "Текущая модель"
REFERENCE_CUTOFFS = dict(zip(VERTICALS, (0.380, 0.470, 0.470, 0.295)))
WEIGHTS = (0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.65, 0.80, 0.90)
SPLITS = ("oof", "val", "test")


def mean_predictions(classic, base, large):
    a = classic["scores"]
    b = base["scores"]
    c = large["scores"]
    reference = {"oof": 0.5 * (a["oof"].mean(axis=1) + b["oof"])}
    for split in ("val", "test"):
        reference[split] = 0.5 * (a[split].mean(axis=(0, 2)) + b[split].mean(axis=0))
    challenger = {"oof": c["oof"]} | {split: c[split].mean(axis=0) for split in ("val", "test")}
    return reference, challenger


def tune_scores(scores, folds):
    dialogues = folds["dialogues"]
    top = best_candidate(folds["candidates"], scores["oof"], dialogues)
    policies, thresholds, _ = evaluate_policies(top, folds)
    policy = max(policies, key=policies.get)
    return {"scores": scores, "oof_f1": policies[policy], "thresholds": thresholds[policy], "policy": policy}


def blend_scores(reference, large, weight, *, in_logits):
    if in_logits:
        return {
            split: expit((1 - weight) * logit(reference[split].clip(1e-5, 1 - 1e-5))
                         + weight * logit(large[split].clip(1e-5, 1 - 1e-5)))
            for split in SPLITS
        }
    return {split: (1 - weight) * reference[split] + weight * large[split] for split in SPLITS}


def tune_blend(reference, large, folds, *, in_logits):
    versions = {
        weight: tune_scores(blend_scores(reference, large, weight, in_logits=in_logits), folds)
        for weight in WEIGHTS
    }
    selected = max(versions, key=lambda weight: versions[weight]["oof_f1"])
    return versions[selected] | {"weight": selected}, pd.Series({
        weight: item["oof_f1"] for weight, item in versions.items()
    })


def tune_vertical_blend(reference, large, folds, candidates):
    blends = {weight: blend_scores(reference, large, weight, in_logits=False) for weight in WEIGHTS}
    top = {
        weight: best_candidate(folds["candidates"], scores["oof"], folds["dialogues"])
        for weight, scores in blends.items()
    }
    oof_f1, route = evaluate_vertical_models(top, folds)
    scores = {}
    for split in SPLITS:
        frame = folds["candidates"] if split == "oof" else candidates[split]
        scores[split] = np.select(
            [frame["vertical"].eq(vertical) for vertical in VERTICALS],
            [blends[route[vertical][0]][split] for vertical in VERTICALS],
        )
    return {
        "scores": scores, "oof_f1": oof_f1, "policy": "По вертикали",
        "weight": {vertical: weight for vertical, (weight, _) in route.items()},
        "thresholds": {vertical: cutoff for vertical, (_, cutoff) in route.items()},
    }


def compare_large(data, candidates, classic, base, roberta):
    for folds in (base, roberta):
        assert folds["fold"].equals(classic["fold"])
        assert folds["candidates"].index.equals(classic["candidates"].index)
    reference, large = mean_predictions(classic, base, roberta)
    probability, probability_grid = tune_blend(reference, large, classic, in_logits=False)
    logits, logit_grid = tune_blend(reference, large, classic, in_logits=True)
    stack = cached_stack(data, candidates, classic, {"rubert_base": base, "ruroberta_large": roberta})
    configurations = {
        REFERENCE: {"scores": reference, "thresholds": REFERENCE_CUTOFFS,
                    "oof_f1": np.nan, "policy": "Зафиксирован", "weight": 0.0},
        "ruRoBERTa-large": tune_scores(large, classic) | {"weight": 1.0},
        "Смесь вероятностей": probability,
        "Смесь логитов": logits,
        "Смесь по вертикалям": tune_vertical_blend(reference, large, classic, candidates),
        "Стекинг с ruRoBERTa-large": tune_scores(stack, classic) | {"weight": None},
    }
    val = data["val"]
    predictions = {
        name: decode(best_candidate(candidates["val"], config["scores"]["val"], val), config["thresholds"])
        for name, config in configurations.items()
    }
    scores = pd.DataFrame({
        name: compute_metric(val, prediction)["F1"] for name, prediction in predictions.items()
    }).T
    scores["Макро-F1"] = scores.mean(axis=1)
    scores["Δ к текущей модели"] = scores["Макро-F1"] - scores.at[REFERENCE, "Макро-F1"]
    best_challenger = scores.drop(index=REFERENCE)["Макро-F1"].idxmax()
    # Treat differences within floating-point precision as a tie.
    winner = best_challenger if scores.at[best_challenger, "Δ к текущей модели"] > 1e-12 else REFERENCE
    interval = paired_bootstrap(val, predictions[REFERENCE], predictions[best_challenger])
    return {
        "metrics": scores, "models": configurations, "winner": winner, "best_challenger": best_challenger,
        "interval": interval, "sweep": pd.DataFrame({"Вероятности": probability_grid, "Логиты": logit_grid}),
    }


def export_if_improved(path, data, candidates, result):
    name = result["winner"]
    if name == REFERENCE:
        return False
    chosen = result["models"][name]
    predicted = decode(best_candidate(candidates["test"], chosen["scores"]["test"], data["test"]), chosen["thresholds"])
    temporary = path.with_name(f".{path.stem}.{os.getpid()}.pending.csv")
    write_submission(temporary, data["test"], predicted)
    temporary.replace(path)
    return True
