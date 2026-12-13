"""Specialize the 160-token dialogue ranker for Services on the shared folds."""

import numpy as np
import pandas as pd

from decisions import GRID
from dialogue_qa import fit_windows
from experiments import run_cv
from pipeline import NONE, best_candidate, decode
from services_qwen import changes


SERVICES_LONG_CONTEXT = "Services · длинный контекст специалиста"
WEIGHTS = (0.10, 0.25, 0.40, 0.60)


def train_services_long_context(data, candidates):
    local_data = {split: frame.loc[frame["vertical"].eq("Services")] for split, frame in data.items()}
    local_spans = {split: frame.loc[frame["vertical"].eq("Services")] for split, frame in candidates.items()}
    prepared = {}

    def fit_and_score(train_spans, train, evaluation, fold):
        masks = {split: frame["vertical"].eq("Services").to_numpy() for split, frame in evaluation.items()}
        held = {split: frame.loc[masks[split]] for split, frame in evaluation.items()}
        local_scores = fit_windows(
            train_spans.loc[train_spans["vertical"].eq("Services")],
            train.loc[train["vertical"].eq("Services")], held, fold,
            data=local_data, original=local_spans, qa=False, prepared=prepared,
        )
        scores = {}
        for split, frame in evaluation.items():
            values = np.full(len(frame), np.nan, dtype=np.float32)
            values[masks[split]] = local_scores[split]
            scores[split] = values
        return scores

    return run_cv(
        data, candidates, "rubert-long-services", fit_and_score,
        modules=("dialogue_qa.py", "dialogue_models.py", "pretrained.py", "services_long_context.py"),
    )


def agreed_prices(qlora, rubert):
    return qlora.where(qlora.eq(rubert), NONE)


def tune_ensemble(options, target, fallback):
    """Choose weight and cutoff on train, including the effect of the existing recovery pass."""
    best_f1 = -1.0
    for weight, predictions in options.items():
        top = predictions["oof"].loc[target.index].dropna(subset=["score"]).sort_values("score")
        prior = fallback.loc[top.index]
        gold = target.loc[top.index]
        hits = top["surface"].eq(gold).astype(int) - (prior.ne(NONE) & prior.eq(gold)).astype(int)
        prices = prior.eq(NONE).astype(int)
        below = np.searchsorted(top["score"].to_numpy(), GRID)
        correct = (fallback.ne(NONE) & fallback.eq(target)).sum() + hits.sum() - np.r_[0, hits.cumsum()][below]
        denominator = target.ne(NONE).sum() + fallback.ne(NONE).sum() + prices.sum() - np.r_[0, prices.cumsum()][below]
        f1 = 2 * correct / np.maximum(1, denominator)
        best_indices = np.flatnonzero(f1 == f1.max())
        index = best_indices[-1]
        if f1[index] > best_f1:
            best_f1 = f1[index]
            chosen = (weight, float(GRID[index]))
    return chosen


def evaluate_services_long_context(data, candidates, dialogues, frames, folds, base_scores, incumbent, qlora, rubert):
    model = train_services_long_context(data, candidates)
    assert model["fold"].equals(folds)
    assert model["candidates"].index.equals(frames["oof"].index)
    local = {split: frame[frame["vertical"].eq("Services")] for split, frame in dialogues.items()}
    masks = {split: frame["vertical"].eq("Services").to_numpy() for split, frame in frames.items()}
    local_scores = {split: base_scores[split][masks[split]] for split in frames}
    specialist = {
        split: (scores if split == "oof" else scores.mean(axis=0))[masks[split]]
        for split, scores in model["scores"].items()
    }
    fallback = {split: agreed_prices(qlora[split].loc[frame.index], rubert[split].loc[frame.index])
                for split, frame in local.items()}
    options = {
        weight: {
            split: best_candidate(frames[split].loc[masks[split]],
                                  (1 - weight) * local_scores[split] + weight * specialist[split], local[split])
            for split in local
        }
        for weight in WEIGHTS
    }
    out = {split: values.copy() for split, values in incumbent.items()}
    audit = {}
    settings = {}

    def apply(split, ids, weight, cutoff):
        top = options[weight][split].loc[ids]
        prediction = decode(top, {"Services": cutoff})
        out[split].loc[ids] = prediction.where(prediction.ne(NONE), fallback[split].loc[ids])

    train = local["oof"]
    services_folds = folds.loc[train.index]
    for fold in sorted(folds.unique()):
        fit = train.loc[services_folds.ne(fold)]
        held = train.loc[services_folds.eq(fold)]
        weight, cutoff = tune_ensemble(options, fit["target"], fallback["oof"].loc[fit.index])
        apply("oof", held.index, weight, cutoff)
        settings[int(fold) + 1] = {
            "weight": weight, "cutoff": cutoff,
            **changes(held, incumbent["oof"], out["oof"]),
        }
    weight, cutoff = tune_ensemble(options, train["target"], fallback["oof"])
    for split in ("val", "test"):
        apply(split, local[split].index, weight, cutoff)
    for split in ("oof", "val"):
        audit[split] = changes(local[split], incumbent[split], out[split])
    return out, audit | {"folds": settings, "weight": weight, "cutoff": cutoff}
