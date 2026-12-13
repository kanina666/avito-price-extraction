"""Audit Services errors and compare the specialist with the locked 0.8628 submission."""

import numpy as np
import pandas as pd

from decisions import cached_stack, paired_bootstrap
from large_experiment import mean_predictions, tune_scores
from pipeline import NONE, best_candidate, compute_metric, decode, error_breakdown
from services_experiment import NEGATIVE_WEIGHTS, SERVICES, blend, evaluate_cutoffs


REFERENCE = "Текущая конфигурация"
REFERENCE_CUTOFF = 0.300
ERROR_ORDER = [
    "Лишняя цена", "Эталона нет у покупателя", "Эталон вне кандидатов",
    "Точный кандидат первый, ниже порога", "Другая сумма первая, ответ NONE",
    "Другие границы фрагмента", "Выбрана другая сумма",
]


def services_errors(dialogues, candidates, top, prediction):
    errors = error_breakdown(dialogues, candidates, prediction, top)
    rejected = errors.eq("Кандидат ниже порога")
    gold_first = top["surface"].eq(dialogues["target"])
    errors.loc[rejected & gold_first] = "Точный кандидат первый, ниже порога"
    errors.loc[rejected & ~gold_first] = "Другая сумма первая, ответ NONE"
    return errors


def services_baseline(data, candidates, classic, base, roberta):
    mixture, large = mean_predictions(classic, base, roberta)
    service_scores = blend(mixture, large, 0.50)
    global_stack = cached_stack(data, candidates, classic, {"rubert_base": base, "ruroberta_large": roberta})
    stack_cutoffs = tune_scores(global_stack, classic)["thresholds"]
    dialogues = {"oof": classic["dialogues"], "val": data["val"], "test": data["test"]}
    frames = {"oof": classic["candidates"], "val": candidates["val"], "test": candidates["test"]}
    masks = {split: frame["vertical"].eq(SERVICES).to_numpy() for split, frame in frames.items()}
    local_frames = {split: frame[masks[split]] for split, frame in frames.items()}
    local_dialogues = {split: frame.loc[frame["vertical"].eq(SERVICES)] for split, frame in dialogues.items()}
    scores = {split: score[masks[split]] for split, score in service_scores.items()}
    top = {
        split: best_candidate(local_frames[split], score, local_dialogues[split])
        for split, score in scores.items()
    }
    predictions = {
        split: decode(best_candidate(candidates[split], global_stack[split], data[split]), stack_cutoffs)
        for split in ("val", "test")
    }
    for split, prediction in predictions.items():
        prediction.loc[top[split].index] = decode(top[split], {SERVICES: REFERENCE_CUTOFF})
    return {
        "dialogues": local_dialogues, "candidates": local_frames, "masks": masks,
        "scores": scores, "top": top, "predictions": predictions,
    }


def compare_services_roberta(data, candidates, classic, base, roberta, specialist):
    assert specialist["fold"].equals(classic["fold"])
    assert specialist["candidates"].index.equals(classic["candidates"].index)
    baseline = services_baseline(data, candidates, classic, base, roberta)
    local = baseline["dialogues"]
    spans = baseline["candidates"]
    masks = baseline["masks"]
    folds = classic["fold"].loc[local["oof"].index]
    distributions = specialist["scores"]
    scores = {"oof": distributions["oof"][masks["oof"]]} | {
        split: distributions[split][:, masks[split]].mean(axis=0) for split in ("val", "test")
    }
    assert all(np.isfinite(values).all() for values in scores.values())
    options = {1.0: scores} | {
        weight: blend(baseline["scores"], scores, weight) for weight in (0.05, 0.10, 0.20, 0.35, 0.50, 0.75)
    }
    variants = []
    for weight, predictions in options.items():
        top = best_candidate(spans["oof"], predictions["oof"], local["oof"])
        for policy, negative_weight in NEGATIVE_WEIGHTS.items():
            f1, cutoff, fold_scores = evaluate_cutoffs(top, local["oof"], folds, negative_weight)
            variants.append({
                "Вес специалиста": weight, "Подбор порога": policy, "OOF F1": f1, "Порог": cutoff,
                **{f"F1 фолда {fold + 1}": value for fold, value in fold_scores.items()},
            })
    comparison = pd.DataFrame(variants).sort_values("OOF F1", ascending=False, kind="stable").reset_index(drop=True)
    selected = comparison.iloc[0]
    selected_scores = options[selected["Вес специалиста"]]
    cutoff = {SERVICES: selected["Порог"]}
    proposed = {}
    chosen_top = {}
    reference = baseline["predictions"]
    for split in ("val", "test"):
        chosen_top[split] = best_candidate(spans[split], selected_scores[split], local[split])
        updated = decode(chosen_top[split], cutoff)
        proposed[split] = reference[split].copy()
        proposed[split].loc[updated.index] = updated
        assert proposed[split].drop(updated.index).equals(reference[split].drop(updated.index))

    reference_oof = decode(baseline["top"]["oof"], {SERVICES: REFERENCE_CUTOFF})
    errors = {
        "Текущая · OOF": services_errors(local["oof"], spans["oof"], baseline["top"]["oof"], reference_oof),
        "Текущая · val": services_errors(local["val"], spans["val"], baseline["top"]["val"], reference["val"].loc[local["val"].index]),
        "Новая · val": services_errors(local["val"], spans["val"], chosen_top["val"], proposed["val"].loc[local["val"].index]),
    }
    error_table = pd.DataFrame({
        label: reason.value_counts().reindex(ERROR_ORDER, fill_value=0) for label, reason in errors.items()
    })
    before = compute_metric(data["val"], reference["val"])
    after = compute_metric(data["val"], proposed["val"])
    reference_macro, proposed_macro = before["F1"].mean(), after["F1"].mean()
    return {
        "selected": selected, "comparison": comparison,
        "reference": reference, "proposed": proposed, "before": before, "after": after,
        "reference_macro": reference_macro, "proposed_macro": proposed_macro,
        "improved": proposed_macro > max(0.8628, reference_macro) + 1e-12,
        "interval": paired_bootstrap(data["val"], reference["val"], proposed["val"]),
        "error_table": error_table,
        "reference_oof": compute_metric(local["oof"], reference_oof)["F1"].at[SERVICES],
        "n_train": len(local["oof"]), "n_positive": local["oof"]["target"].ne(NONE).sum(),
    }
