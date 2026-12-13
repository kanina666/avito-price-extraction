"""Out-of-fold candidate scores and dialogue-level model comparison."""

import argparse
import hashlib
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from pipeline import (
    build_candidates, clean_training_data, fit_models, load_data, model_scores, training_folds,
)


ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".price_cache"
N_FOLDS = 3


def input_path():
    archive = ROOT / "Данные_для_кандидатов.zip"
    return Path(os.environ.get("AVITO_PRICE_DATA", archive if archive.is_file() else ROOT / "data"))


def prepare_data(path):
    data = load_data(path)
    data["train"], _ = clean_training_data(data)
    candidates = {split: build_candidates(dialogues) for split, dialogues in data.items()}
    return data, candidates


def corpus_key(data, modules):
    digest = hashlib.sha256()
    for frame in data.values():
        columns = ["chat_id", "signature", "vertical"] + (["target"] if "target" in frame else [])
        digest.update(pd.util.hash_pandas_object(frame[columns], index=True).to_numpy().tobytes())
    for name in modules:
        digest.update((ROOT / name).read_bytes())
    return digest.hexdigest()[:16]


def run_cv(data, candidates, model, fit_and_score, *, n_folds=N_FOLDS, modules=()):
    """Every OOF row is predicted by a model fitted without that row's dialogue."""
    cache_dir = CACHE / f"{model}-{corpus_key(data, ('price_spans.py', 'pipeline.py') + modules)}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    fold_ids, fold_scores = [], []
    train_candidates = candidates["train"]
    for fold, (fit, held) in enumerate(training_folds(data["train"])):
        if fold == n_folds:
            break
        start = perf_counter()
        fit_candidates = train_candidates[train_candidates["row_id"].isin(fit.index)]
        held_candidates = train_candidates[train_candidates["row_id"].isin(held.index)]
        evaluation = {
            "oof": held_candidates, "val": candidates["val"], "test": candidates["test"],
        }
        file = cache_dir / f"fold-{fold}.npz"
        if file.is_file():
            with np.load(file) as saved:
                scores = {name: saved[name] for name in evaluation}
        else:
            scores = fit_and_score(fit_candidates, fit, evaluation, fold)
            temporary = file.with_name(f"{file.stem}.{os.getpid()}.tmp.npz")
            np.savez_compressed(temporary, **scores)
            temporary.replace(file)
        assert all(len(scores[name]) == len(frame) for name, frame in evaluation.items())
        fold_ids.append(held.index)
        fold_scores.append(scores)
        print(f"{model} · фолд {fold + 1}/{n_folds} · {perf_counter() - start:.1f} с", flush=True)

    dialogues = data["train"].loc[np.concatenate(fold_ids)]
    oof_candidates = pd.concat([
        train_candidates[train_candidates["row_id"].isin(held)] for held in fold_ids
    ])
    fold_number = np.concatenate([np.full(len(ids), fold) for fold, ids in enumerate(fold_ids)])
    return {
        "dialogues": dialogues,
        "candidates": oof_candidates,
        "fold": pd.Series(fold_number, index=dialogues.index),
        "scores": {"oof": np.concatenate([x["oof"] for x in fold_scores])} | {
            split: np.stack([x[split] for x in fold_scores])
            for split in ("val", "test")
        },
    }


def fit_classic(train_candidates, train, evaluation, fold):
    fitted = fit_models(train_candidates, train)
    return {
        split: np.column_stack(list(model_scores(fitted, frame).values()))
        for split, frame in evaluation.items()
    }


def run_classic(data, candidates):
    return run_cv(data, candidates, "classic-v1", fit_classic)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("classic", "pretrained", "base", "frozen"))
    args = parser.parse_args()
    data, candidates = prepare_data(input_path())
    if args.stage == "classic":
        run_classic(data, candidates)
    elif args.stage in {"pretrained", "base"}:
        from pretrained import run_pretrained

        run_pretrained(data, candidates, variant="base" if args.stage == "base" else "tiny")
    else:
        from frozen_encoder import run_frozen

        run_frozen(data, candidates)
