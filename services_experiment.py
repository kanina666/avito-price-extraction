"""Choose one Services model and threshold on train folds and keep other predictions fixed."""

import os

import numpy as np
import pandas as pd

from decisions import GRID, cached_stack, paired_bootstrap
from experiments import run_classic, run_cv
from frozen_encoder import frozen_embeddings, train_readout
from large_experiment import mean_predictions, tune_scores
from large_roberta import run_large
from pipeline import NONE, best_candidate, compute_metric, decode, fit_models, model_scores, write_submission
from pretrained import run_pretrained


SERVICES = "Services"
BASELINE = "Текущий стекинг"
SPLITS = ("oof", "val", "test")
NEGATIVE_WEIGHTS = {"Точный F1": 1.0, "F1 с весом NONE ×1,5": 1.5}


def run_specialists(data, candidates):
    embeddings = None

    def fit_and_score(train_candidates, train, evaluation, fold):
        nonlocal embeddings
        if embeddings is None:
            embeddings = frozen_embeddings(data, candidates)
        local_train = train[train["vertical"].eq(SERVICES)]
        local_candidates = train_candidates[train_candidates["vertical"].eq(SERVICES)]
        masks = {split: frame["vertical"].eq(SERVICES).to_numpy() for split, frame in evaluation.items()}
        local_evaluation = {split: frame[masks[split]] for split, frame in evaluation.items()}
        fitted = fit_models(local_candidates, local_train)
        readout = train_readout(local_candidates, local_train, local_evaluation, fold, embeddings)
        scores = {}
        for split, frame in evaluation.items():
            classical = model_scores(fitted, local_evaluation[split])
            result = np.full((len(frame), 3), np.nan)
            result[masks[split]] = np.column_stack((*classical.values(), readout[split]))
            scores[split] = result
        return scores

    return run_cv(
        data, candidates, "services-specialists-v1", fit_and_score,
        modules=("frozen_encoder.py", "pretrained.py"),
    )


def services_curve(best, dialogues, negative_weight):
    """F1 with the stated weight on dialogues labelled NONE, for every cutoff."""
    target = dialogues["target"]
    rows = best.dropna(subset=["score"]).sort_values("score")
    positives = target.loc[rows.index].ne(NONE)
    correct = rows["surface"].eq(target.loc[rows.index]) & positives
    predicted_weight = np.where(positives, 1.0, negative_weight)
    below = np.searchsorted(rows["score"].to_numpy(), GRID, side="left")
    kept_correct = correct.sum() - np.r_[0, correct.cumsum().to_numpy()][below]
    kept_predicted = predicted_weight.sum() - np.r_[0, predicted_weight.cumsum()][below]
    f1 = 2 * kept_correct / np.maximum(kept_predicted + target.ne(NONE).sum(), 1)
    return pd.Series(f1, index=pd.Index(GRID, name="Порог"))


def best_cutoff(curve):
    maxima = curve.index[np.isclose(curve.to_numpy(), curve.max(), atol=1e-12, rtol=0)]
    return float(maxima[len(maxima) // 2])


def evaluate_cutoffs(top, dialogues, folds, negative_weight):
    prediction = pd.Series(NONE, index=dialogues.index)
    by_fold = {}
    for fold in sorted(folds.unique()):
        fit = dialogues.index[folds.ne(fold)]
        held = dialogues.index[folds.eq(fold)]
        cutoff = best_cutoff(services_curve(top.loc[fit], dialogues.loc[fit], negative_weight))
        prediction.loc[held] = decode(top.loc[held], {SERVICES: cutoff})
        by_fold[fold] = compute_metric(dialogues.loc[held], prediction)["F1"].at[SERVICES]
    f1 = compute_metric(dialogues, prediction)["F1"].at[SERVICES]
    cutoff = best_cutoff(services_curve(top, dialogues, negative_weight))
    return f1, cutoff, by_fold


def mean_specialists(specialists):
    scores = specialists["scores"]
    return {"oof": scores["oof"]} | {split: scores[split].mean(axis=0) for split in ("val", "test")}


def blend(old, new, weight):
    return {split: (1 - weight) * old[split] + weight * new[split] for split in SPLITS}


def model_grid(classic, base, roberta, stack, specialist, masks):
    reference, large = mean_predictions(classic, base, roberta)
    baseline = {split: stack[split][masks[split]] for split in SPLITS}
    old_mixture = {split: reference[split][masks[split]] for split in SPLITS}
    large = {split: large[split][masks[split]] for split in SPLITS}
    base = {split: base["scores"]["oof"][masks["oof"]] if split == "oof" else
            base["scores"][split][:, masks[split]].mean(axis=0) for split in SPLITS}
    special = mean_specialists(specialist)
    local_linear = {split: special[split][masks[split], 0] for split in SPLITS}
    local_tree = {split: special[split][masks[split], 1] for split in SPLITS}
    local_bert = {split: special[split][masks[split], 2] for split in SPLITS}
    local_mixture = {split: (local_linear[split] + local_tree[split] + local_bert[split]) / 3 for split in SPLITS}

    grid = {
        "Текущий стекинг с новым порогом": baseline,
        "Классический ансамбль и RuBERT-base": old_mixture,
        "RuBERT-base": base,
        "ruRoBERTa-large": large,
        "TF-IDF на Services": local_linear,
        "CatBoost на Services": local_tree,
        "RuBERT-tiny2 на Services": local_bert,
        "Ансамбль моделей на Services": local_mixture,
    }
    for weight in (0.25, 0.50, 0.75):
        grid[f"Стекинг и ruRoBERTa-large ({weight:.0%})"] = blend(baseline, large, weight)
        grid[f"Классический ансамбль с RuBERT-base и ruRoBERTa-large ({weight:.0%})"] = blend(old_mixture, large, weight)
        grid[f"Стекинг и ансамбль на Services ({weight:.0%})"] = blend(baseline, local_mixture, weight)
    return grid


def decide_services(data, candidates, classic, base, roberta, specialists):
    for rates in (base, roberta, specialists):
        assert rates["fold"].equals(classic["fold"])
        assert rates["candidates"].index.equals(classic["candidates"].index)
    stack = cached_stack(data, candidates, classic, {"rubert_base": base, "ruroberta_large": roberta})
    reference_thresholds = tune_scores(stack, classic)["thresholds"]
    services = {
        split: frame[frame["vertical"].eq(SERVICES)]
        for split, frame in {"oof": classic["dialogues"], "val": data["val"], "test": data["test"]}.items()
    }
    frames = {"oof": classic["candidates"], "val": candidates["val"], "test": candidates["test"]}
    masks = {split: frame["vertical"].eq(SERVICES).to_numpy() for split, frame in frames.items()}
    local = {split: frame[masks[split]] for split, frame in frames.items()}
    folds = classic["fold"].loc[services["oof"].index]
    grid = model_grid(classic, base, roberta, stack, specialists, masks)
    results = []
    curves = {}
    for model, scores in grid.items():
        top = best_candidate(local["oof"], scores["oof"], services["oof"])
        assert np.isfinite(scores["oof"]).all()
        curves[model] = services_curve(top, services["oof"], 1.0)
        for strategy, weight in NEGATIVE_WEIGHTS.items():
            f1, cutoff, by_fold = evaluate_cutoffs(top, services["oof"], folds, weight)
            results.append({
                "Модель": model, "Подбор порога": strategy, "OOF F1": f1, "Порог": cutoff,
                **{f"F1 фолда {fold + 1}": value for fold, value in by_fold.items()},
            })
    table = pd.DataFrame(results).sort_values("OOF F1", ascending=False, kind="stable").reset_index(drop=True)
    selected = table.iloc[0]
    reference = {
        split: decode(best_candidate(candidates[split], stack[split], data[split]), reference_thresholds)
        for split in ("val", "test")
    }
    proposed = {}
    for split in ("val", "test"):
        top = best_candidate(local[split], grid[selected["Модель"]][split], services[split])
        proposed[split] = reference[split].copy()
        proposed[split].loc[top.index] = decode(top, {SERVICES: selected["Порог"]})
        assert proposed[split].drop(top.index).equals(reference[split].drop(top.index))
    previous_metric = compute_metric(data["val"], reference["val"])
    proposed_metric = compute_metric(data["val"], proposed["val"])
    previous_macro = previous_metric["F1"].mean()
    proposed_macro = proposed_metric["F1"].mean()
    current_train_top = best_candidate(
        local["oof"], stack["oof"][masks["oof"]], services["oof"],
    )
    return {
        "selected": selected, "table": table, "curves": curves, "reference_cutoff": reference_thresholds[SERVICES],
        "reference_oof": compute_metric(services["oof"], decode(current_train_top, reference_thresholds))["F1"].at[SERVICES],
        "reference": reference, "proposed": proposed, "previous_metric": previous_metric,
        "proposed_metric": proposed_metric, "previous_macro": previous_macro, "proposed_macro": proposed_macro,
        "improved": proposed_macro - previous_macro > 1e-12,
        "interval": paired_bootstrap(data["val"], reference["val"], proposed["val"]),
        "n_train": len(services["oof"]), "n_positive": services["oof"]["target"].ne(NONE).sum(),
    }


def export_services(path, test, result):
    if path.exists() and not result["improved"]:
        return False
    prediction = result["proposed" if result["improved"] else "reference"]["test"].copy()
    if path.exists():
        existing = pd.read_csv(path, dtype=str, keep_default_na=False)
        if (list(existing.columns) != ["chat_id", "target_price"]
                or not existing["chat_id"].is_unique or set(existing["chat_id"]) != set(test["chat_id"])):
            raise ValueError("answer.csv не соответствует тестовой выборке")
        previous = test["chat_id"].map(existing.set_index("chat_id")["target_price"])
        keep = test["vertical"].ne(SERVICES)
        prediction.loc[keep] = previous.loc[keep]
    temporary = path.with_name(f".{path.stem}.{os.getpid()}.pending.csv")
    write_submission(temporary, test, prediction)
    temporary.replace(path)
    return result["improved"]


def load_experiment(data, candidates):
    return (
        run_classic(data, candidates),
        run_pretrained(data, candidates, variant="base"),
        run_large(data, candidates),
        run_specialists(data, candidates),
    )


if __name__ == "__main__":
    from experiments import input_path, prepare_data

    data, candidates = prepare_data(input_path())
    run_specialists(data, candidates)
