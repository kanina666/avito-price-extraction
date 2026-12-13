"""Threshold sweeps, score stacking and error diagnosis on held-out dialogues."""

import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from experiments import CACHE, corpus_key
from pipeline import (
    CATEGORIES, NONE, SEED, VERTICALS, best_candidate, compute_metric, decode, labels,
)


OLD_THRESHOLDS = dict(zip(VERTICALS, (0.46, 0.62, 0.46, 0.34)))
OLD_NAME = "Исходный ансамбль"
CUTOFF_NAME = "Только новые пороги"
ROUTED_NAME = "Выбор модели по вертикали"
GRID = np.linspace(0.025, 0.975, 191).round(3)
POLICIES = ("Общий", "По вертикали", "Со сглаживанием")
RANK_FEATURES = [
    "amount_log", "amount_rank_fraction", "amount_to_max_log", "amount_count",
    "seller_amount_count", "n_spans_in_message", "n_span_versions", "n_amounts",
    "relative_turn", "range_role", "left_chars", "right_chars", "scale_log", "has_unit",
    "right_unit", "right_measure", "has_question", "rule_hit", "cue_budget",
    "cue_shipping", "cue_discount", "cue_trade", "cue_rejection",
]


def threshold_curve(best, dialogues):
    results = {}
    for vertical in VERTICALS:
        mask = dialogues["vertical"].eq(vertical)
        actual = dialogues.loc[mask, "target"]
        rows = best.loc[mask].dropna(subset=["score"]).sort_values("score")
        hit = rows["surface"].eq(actual.loc[rows.index]) & actual.loc[rows.index].ne(NONE)
        below = np.searchsorted(rows["score"].to_numpy(), GRID, side="left")
        correct = hit.sum() - np.r_[0, hit.cumsum().to_numpy()][below]
        predicted = len(rows) - below
        total = int(actual.ne(NONE).sum())
        results[vertical] = 2 * correct / np.maximum(predicted + total, 1)
    return pd.DataFrame(results, index=pd.Index(GRID, name="Порог"))


def tune_thresholds(curve, positives, policy):
    common = float(curve.mean(axis=1).idxmax())
    if policy == "Общий":
        return dict.fromkeys(VERTICALS, common)
    thresholds = {}
    for vertical in VERTICALS:
        objective = curve[vertical].to_numpy().copy()
        distance = np.abs(GRID - common)
        if policy == "Со сглаживанием":
            objective -= 0.20 * np.sqrt(120 / (120 + positives[vertical])) * distance
        thresholds[vertical] = float(GRID[np.lexsort((distance, -objective))[0]])
    return thresholds


def evaluate_policies(best, oof):
    """Choose thresholds on the other OOF folds and apply them to the held fold."""
    data, folds = oof["dialogues"], oof["fold"]
    curves = {}
    positive_counts = {}
    for fold in sorted(folds.unique()):
        train = data.loc[folds.ne(fold)]
        curves[fold] = threshold_curve(best.loc[train.index], train)
        positive_counts[fold] = positives_by_vertical(train)

    scores = {}
    for policy in POLICIES:
        out = pd.Series(NONE, index=data.index)
        for fold, curve in curves.items():
            thresholds = tune_thresholds(curve, positive_counts[fold], policy)
            held = data.index[folds.eq(fold)]
            out.loc[held] = decode(best.loc[held], thresholds)
        scores[policy] = compute_metric(data, out)["F1"].mean()
    pooled_curve = threshold_curve(best, data)
    final = {
        policy: tune_thresholds(pooled_curve, positives_by_vertical(data), policy)
        for policy in POLICIES
    }
    return scores, final, pooled_curve


def positives_by_vertical(data):
    return data.loc[data["target"].ne(NONE), "vertical"].value_counts().reindex(VERTICALS, fill_value=0)


def stack_features(candidates, scores, names):
    x = candidates[CATEGORIES + RANK_FEATURES].copy()
    group = candidates["row_id"]
    for model, p in zip(names, scores.T):
        x[model] = p
        x[f"gap_{model}"] = x.groupby(group)[model].transform("max") - x[model]
        x[f"rank_{model}"] = x.groupby(group)[model].rank(ascending=False, method="min")
    x["classic_mean"] = scores[:, :2].mean(axis=1)
    x["disagreement"] = scores.max(axis=1) - scores.min(axis=1)
    x["candidate_count"] = group.groupby(group).transform("size")
    return x


def fit_stacker(x, candidates, y, indices):
    fit = candidates["row_id"].isin(indices)
    weight = 1 / np.sqrt(candidates.loc[fit].groupby("row_id")["row_id"].transform("size").to_numpy())
    clf = CatBoostClassifier(
        iterations=270, depth=4, learning_rate=0.045, l2_leaf_reg=5, thread_count=4,
        random_seed=SEED, cat_features=CATEGORIES, verbose=False, allow_writing_files=False,
    )
    clf.fit(x.loc[fit], y.loc[fit], sample_weight=weight / weight.mean())
    return clf


def stack_predictions(classic, neural, candidates):
    oof_candidates = classic["candidates"]
    dialogues = classic["dialogues"]
    folds = classic["fold"]
    assert all(oof_candidates.index.equals(model["candidates"].index) for model in neural.values())
    names = ("linear", "tree") + tuple(neural)
    m = np.column_stack([classic["scores"]["oof"]] + [item["scores"]["oof"] for item in neural.values()])
    x = stack_features(oof_candidates, m, names)
    y = labels(oof_candidates, dialogues)
    result = {"oof": np.empty(len(x))}
    for fold in folds.unique():
        train = dialogues.index[folds.ne(fold)]
        test = oof_candidates["row_id"].isin(folds.index[folds.eq(fold)])
        fitted = fit_stacker(x, oof_candidates, y, train)
        result["oof"][test] = fitted.predict_proba(x.loc[test])[:, 1]

    fitted = fit_stacker(x, oof_candidates, y, dialogues.index)
    for split in ("val", "test"):
        scores_by_fold = zip(classic["scores"][split], *(model["scores"][split] for model in neural.values()))
        result[split] = np.mean([
            fitted.predict_proba(stack_features(candidates[split], np.column_stack(scores), names))[:, 1]
            for scores in scores_by_fold
        ], axis=0)
    return result


def cached_stack(data, candidates, classic, neural):
    digest = hashlib.sha256(corpus_key(data, ("price_spans.py", "pipeline.py", "decisions.py")).encode())
    for model in (classic, *neural.values()):
        for split in ("oof", "val", "test"):
            digest.update(model["scores"][split].tobytes())
    file = CACHE / f"stack-{digest.hexdigest()[:16]}.npz"
    if file.exists():
        with np.load(file) as saved:
            return {split: saved[split] for split in ("oof", "val", "test")}
    start = perf_counter()
    scores = stack_predictions(classic, neural, candidates)
    temporary = file.with_name(f"{file.stem}.{os.getpid()}.tmp.npz")
    np.savez_compressed(temporary, **scores)
    temporary.replace(file)
    print(f"Стекинг · {len(neural)} варианта RuBERT · {perf_counter() - start:.1f} с", flush=True)
    return scores


def investigate_abstentions(dialogues, candidates, scores, thresholds):
    """Separate threshold-only misses from missed ranking when a gold span exists."""
    best = best_candidate(candidates, scores, dialogues)
    exact = labels(candidates, dialogues)
    gold_score = candidates.loc[exact, ["row_id"]].assign(
        gold_score=scores[exact.to_numpy()],
    ).groupby("row_id")["gold_score"].max()
    cutoff = best["vertical"].map(thresholds)
    dropped = best["score"].lt(cutoff) & best.index.isin(gold_score.index)
    ranked_first = best["surface"].eq(dialogues["target"])
    info = best.loc[dropped, ["vertical", "score"]].assign(
        gold_score=gold_score,
        cutoff=cutoff,
        gold_first=ranked_first,
    )
    info["distance"] = info["cutoff"] - info["score"]
    donor = candidates.loc[exact].assign(gold_score=scores[exact.to_numpy()])
    donor = donor.sort_values("gold_score", ascending=False).drop_duplicates("row_id").set_index("row_id")
    info = info.join(donor[[
        "has_unit", "rule_hit", "cue_shipping", "cue_discount", "cue_trade",
    ]])
    return info


def choose_vertical_models(best_by_model, dialogues):
    results = {}
    positives = positives_by_vertical(dialogues)
    for model, best in best_by_model.items():
        curve = threshold_curve(best.loc[dialogues.index], dialogues)
        thresholds = tune_thresholds(curve, positives, "Со сглаживанием")
        f1 = {vertical: curve.at[thresholds[vertical], vertical] for vertical in VERTICALS}
        results[model] = (f1, np.mean(list(f1.values())), thresholds)
    routing = {}
    for vertical in VERTICALS:
        # A small pooled term stabilizes the choice when positives are scarce.
        penalty = 120 / (120 + positives[vertical])
        winner = max(results, key=lambda model: (1 - penalty) * results[model][0][vertical]
                     + penalty * results[model][1])
        routing[vertical] = (winner, results[winner][2][vertical])
    return routing


def evaluate_vertical_models(best_by_model, classic):
    data, folds = classic["dialogues"], classic["fold"]
    out = pd.Series(NONE, index=data.index)
    for fold in sorted(folds.unique()):
        router = choose_vertical_models(best_by_model, data.loc[folds.ne(fold)])
        for vertical, (name, threshold) in router.items():
            held = data.index[folds.eq(fold) & data["vertical"].eq(vertical)]
            out.loc[held] = decode(best_by_model[name].loc[held], {vertical: threshold})
    return compute_metric(data, out)["F1"].mean(), choose_vertical_models(best_by_model, data)


def compare_models(data, candidates, classic, neural):
    linear_tree = classic["scores"]
    classic_mean = {"oof": linear_tree["oof"].mean(axis=1)} | {
        split: linear_tree[split].mean(axis=(0, 2)) for split in ("val", "test")
    }
    bert_predictions = {
        name: {"oof": model["scores"]["oof"]} | {
            split: model["scores"][split].mean(axis=0) for split in ("val", "test")
        }
        for name, model in neural.items()
    }
    if len(bert_predictions) > 1:
        bert_predictions["Ансамбль RuBERT"] = {
            split: np.mean([model[split] for model in bert_predictions.values()], axis=0)
            for split in ("oof", "val", "test")
        }
    configurations = {"Перекалиброванный ансамбль": classic_mean} | bert_predictions
    stack_variants = {"Стекинг": neural}
    small_models = {name: model for name, model in neural.items() if "tiny2" in name}
    if 0 < len(small_models) < len(neural):
        stack_variants["Стекинг с RuBERT-tiny2"] = small_models
    with ThreadPoolExecutor(max_workers=len(stack_variants)) as pool:
        jobs = {name: pool.submit(cached_stack, data, candidates, classic, model)
                for name, model in stack_variants.items()}
        configurations.update({name: job.result() for name, job in jobs.items()})
    for name, bert in bert_predictions.items():
        for weight in (0.25, 0.50, 0.75):
            configurations[f"Классика + {name} ({weight:.0%})"] = {
                split: (1 - weight) * classic_mean[split] + weight * bert[split]
                for split in classic_mean
            }

    oof = classic["dialogues"]
    configurations_detail = {}
    policy_rows = []
    oof_top = {}
    for name, config in configurations.items():
        best = best_candidate(classic["candidates"], config["oof"], oof)
        oof_top[name] = best
        policies, thresholds, curve = evaluate_policies(best, classic)
        selected_policy = max(policies, key=policies.get)
        configurations_detail[name] = {
            "score": policies[selected_policy],
            "policy": selected_policy,
            "thresholds": thresholds[selected_policy],
            "curve": curve,
        }
        policy_rows.append(pd.Series(policies, name=name))

    route_score, router = evaluate_vertical_models(oof_top, classic)
    configurations[ROUTED_NAME] = {}
    for split in ("oof", "val", "test"):
        frame = classic["candidates"] if split == "oof" else candidates[split]
        configurations[ROUTED_NAME][split] = np.select(
            [frame["vertical"].eq(vertical) for vertical in VERTICALS],
            [configurations[router[vertical][0]][split] for vertical in VERTICALS],
        )
    configurations_detail[ROUTED_NAME] = {
        "score": route_score,
        "policy": "Со сглаживанием",
        "thresholds": {vertical: threshold for vertical, (_, threshold) in router.items()},
    }
    policy_rows.append(pd.Series({"Со сглаживанием": route_score}, name=ROUTED_NAME))

    selected = max(configurations_detail, key=lambda name: configurations_detail[name]["score"])
    classic_cutoffs = configurations_detail["Перекалиброванный ансамбль"]["thresholds"]
    val = data["val"]
    original_scores = {split: linear_tree[split][0].mean(axis=1) for split in ("val", "test")}
    original = {
        split: decode(best_candidate(candidates[split], original_scores[split], data[split]), OLD_THRESHOLDS)
        for split in original_scores
    }
    only_cutoffs = {
        split: decode(best_candidate(candidates[split], scores, data[split]), classic_cutoffs)
        for split, scores in original_scores.items()
    }
    metrics = {
        OLD_NAME: compute_metric(val, original["val"]),
        CUTOFF_NAME: compute_metric(val, only_cutoffs["val"]),
    }
    predictions = {OLD_NAME: original, CUTOFF_NAME: only_cutoffs}
    for name, scores in configurations.items():
        cutoffs = configurations_detail[name]["thresholds"]
        predictions[name] = {
            split: decode(best_candidate(candidates[split], scores[split], data[split]), cutoffs)
            for split in ("val", "test")
        }
        metrics[name] = compute_metric(val, predictions[name]["val"])

    finalists = [OLD_NAME, CUTOFF_NAME, *bert_predictions, "Перекалиброванный ансамбль", *stack_variants, ROUTED_NAME]
    for model in bert_predictions:
        blends = [f"Классика + {model} ({weight:.0%})" for weight in (0.25, 0.50, 0.75)]
        finalists.append(max(blends, key=lambda name: configurations_detail[name]["score"]))
    final = max(finalists, key=lambda name: metrics[name]["F1"].mean())
    if final in (OLD_NAME, CUTOFF_NAME):
        final_scores = original_scores["val"]
        final_thresholds = OLD_THRESHOLDS if final == OLD_NAME else classic_cutoffs
    else:
        final_scores = configurations[final]["val"]
        final_thresholds = configurations_detail[final]["thresholds"]
    return {
        "metrics": metrics,
        "selected": selected,
        "final": final,
        "finalists": finalists,
        "threshold_details": configurations_detail,
        "policies": pd.DataFrame(policy_rows),
        "predictions": predictions,
        "original_scores": original_scores,
        "classic_mean": classic_mean,
        "final_val_scores": final_scores,
        "final_thresholds": final_thresholds,
        "router": router,
    }


def paired_bootstrap(dialogues, baseline, challenger, n=1500):
    rng = np.random.default_rng(SEED)
    differences = np.zeros(n)
    for vertical in VERTICALS:
        actual = dialogues.loc[dialogues["vertical"].eq(vertical), "target"]
        positive = actual.ne(NONE).to_numpy()
        indices = rng.integers(len(actual), size=(n, len(actual)))
        totals = positive[indices].sum(axis=1)
        for sign, prediction in ((-1, baseline), (1, challenger)):
            predicted = prediction.loc[actual.index]
            p = predicted.ne(NONE).to_numpy()[indices].sum(axis=1)
            correct = (predicted.eq(actual).to_numpy() & positive)[indices].sum(axis=1)
            differences += sign * 2 * correct / np.maximum(p + totals, 1) / len(VERTICALS)
    return tuple(np.quantile(differences, [0.025, 0.975]))
