"""Recover below-threshold Services candidates using policies selected on train folds."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from decisions import GRID, paired_bootstrap
from pipeline import NONE, SEED, best_candidate, compute_metric, decode, labels
from services_experiment import SERVICES, blend
from services_roberta_experiment import services_baseline


CUTOFF = 0.325
GATE = "Классификатор пропущенных кандидатов"
METHODS = (
    "Единый пониженный порог",
    "Согласие хотя бы 3 из 5",
    "Согласие хотя бы 4 из 5",
    "Контекст предложения",
    "Оценка специалиста",
    GATE,
)
LOCATOR = ["row_id", "message_index", "start", "end"]
RISK = ["cue_shipping", "cue_discount", "cue_trade", "cue_rejection", "right_measure"]
CONTEXT = ["rule_hit", "cue_budget", "has_unit", "has_question", "n_amounts"] + RISK
GATE_FEATURES = [
    "score", "gap", "agreement", "mean_component", "max_component", "specialist",
    "rule_hit", "cue_budget", "has_unit", "has_question", "n_amounts", "risk",
]


def mean_components(classic, base, roberta, specialist, split, mask):
    matrices = []
    for model in (classic, base, roberta, specialist):
        scores = model["scores"][split]
        matrices.append((scores if split == "oof" else scores.mean(axis=0))[mask])
    return np.column_stack(matrices)


def candidate_evidence(frame, dialogues, top, score, components):
    """Features of the current highest-ranked exact substring in each dialogue."""
    pool = frame[LOCATOR + CONTEXT].assign(
        mean_component=components.mean(axis=1),
        max_component=components.max(axis=1),
        specialist=components[:, -1],
    )
    chosen = (
        top[LOCATOR[1:]].rename_axis("row_id").reset_index()
        .merge(pool, on=LOCATOR, how="left", validate="one_to_one").set_index("row_id")
    )
    votes = pd.Series(0, index=dialogues.index)
    for component in components.T:
        component_top = best_candidate(frame, component, dialogues)
        votes += component_top["surface"].eq(top["surface"]).astype(int)
    other_surface = frame["surface"].ne(frame["row_id"].map(top["surface"]))
    runner_up = frame.loc[other_surface, ["row_id"]].assign(
        value=score[other_surface.to_numpy()],
    ).groupby("row_id")["value"].max().reindex(top.index, fill_value=0)
    chosen["score"] = top["score"]
    chosen["gap"] = top["score"] - runner_up
    chosen["agreement"] = votes
    chosen["risk"] = chosen[RISK].fillna(0).any(axis=1).astype(int)
    return chosen[GATE_FEATURES]


def predict_gate(evidence, target, fit, held_evidence):
    result = pd.Series(np.nan, index=held_evidence.index)
    known = evidence.loc[fit, "score"].notna()
    usable = fit[known]
    predictable = held_evidence.index[held_evidence["score"].notna()]
    if target.loc[usable].nunique() < 2 or not len(predictable):
        return result
    gate = make_pipeline(StandardScaler(), LogisticRegression(C=0.25, max_iter=500, random_state=SEED))
    gate.fit(evidence.loc[usable], target.loc[usable])
    result.loc[predictable] = gate.predict_proba(held_evidence.loc[predictable])[:, 1]
    return result


def rescue_threshold(original, target, highest, rescue_score, min_recovered=0):
    """Choose a cutoff for additional answers using the exact F1 denominator."""
    accepting = original.ne(NONE)
    correct = target.ne(NONE) & highest.eq(target)
    matches = int((accepting & correct).sum())
    denominator = int(accepting.sum() + target.ne(NONE).sum())
    available = ~accepting & rescue_score.notna()
    frame = pd.DataFrame({"score": rescue_score[available], "correct": correct[available]}).sort_values("score")
    thresholds = np.r_[GRID, np.inf]
    lower = np.searchsorted(frame["score"].to_numpy(), thresholds, side="left")
    recovered = frame["correct"].sum() - np.r_[0, frame["correct"].cumsum().to_numpy(dtype=int)][lower]
    extra = len(frame) - lower
    f1 = 2 * (matches + recovered) / np.maximum(denominator + extra, 1)
    if recovered.max() < min_recovered:
        return np.inf
    f1[recovered < min_recovered] = -1
    best = np.lexsort((thresholds, -recovered, -f1))[0]
    if extra[best] == 0:
        return np.inf
    ties = np.flatnonzero((extra == extra[best]) & (recovered == recovered[best]))
    return float(thresholds[ties[len(ties) // 2]])


def apply_rescue(original, highest, rescue_score, threshold):
    recover = original.eq(NONE) & highest.notna() & rescue_score.ge(threshold)
    return original.where(~recover, highest)


def rule_scores(evidence):
    value = evidence["score"]
    intent = evidence["rule_hit"].eq(1) | evidence["cue_budget"].eq(1)
    return {
        METHODS[0]: value,
        METHODS[1]: value.where(evidence["agreement"].ge(3)),
        METHODS[2]: value.where(evidence["agreement"].ge(4)),
        METHODS[3]: value.where(intent & evidence["risk"].eq(0)),
        METHODS[4]: evidence["specialist"],
    }


def assess_recovery(original, top, evidence, dialogues, folds, min_recovered=0):
    target = dialogues["target"]
    correct = top["surface"].eq(target) & target.ne(NONE)
    rejected = original.eq(NONE) & top["surface"].notna()
    rules = rule_scores(evidence)
    predictions = {name: original.copy() for name in METHODS}
    outer_gate = pd.Series(np.nan, index=dialogues.index)
    for fold in sorted(folds.unique()):
        fit = dialogues.index[folds.ne(fold)]
        held = dialogues.index[folds.eq(fold)]
        fit_gate_ids = fit[rejected.loc[fit]]
        held_gate_ids = held[rejected.loc[held]]
        for name, rule in rules.items():
            cutoff = rescue_threshold(
                original.loc[fit], target.loc[fit], top.loc[fit, "surface"], rule.loc[fit], min_recovered,
            )
            predictions[name].loc[held] = apply_rescue(
                original.loc[held], top.loc[held, "surface"], rule.loc[held], cutoff,
            )

        # The gate's threshold sees predictions from an inner held-out fold.
        inner_gate = pd.Series(np.nan, index=fit)
        for inner in sorted(folds.loc[fit].unique()):
            inner_fit = fit_gate_ids[folds.loc[fit_gate_ids].ne(inner)]
            inner_held = fit_gate_ids[folds.loc[fit_gate_ids].eq(inner)]
            inner_gate.loc[inner_held] = predict_gate(evidence, correct, inner_fit, evidence.loc[inner_held])
        cutoff = rescue_threshold(original.loc[fit], target.loc[fit], top.loc[fit, "surface"], inner_gate, min_recovered)
        outer_gate.loc[held_gate_ids] = predict_gate(evidence, correct, fit_gate_ids, evidence.loc[held_gate_ids])
        predictions[GATE].loc[held] = apply_rescue(
            original.loc[held], top.loc[held, "surface"], outer_gate.loc[held], cutoff,
        )

    all_rules = rules | {GATE: outer_gate}
    before = compute_metric(dialogues, original).loc[SERVICES]
    rows = []
    for name in METHODS:
        metric = compute_metric(dialogues, predictions[name]).loc[SERVICES]
        rows.append({
            "Метод": name,
            "F1 OOF": metric["F1"],
            "Полнота OOF": metric["recall"],
            "Добавлено цен": int(metric["P"] - before["P"]),
            "Из них точных": int(metric["C"] - before["C"]),
            "Порог": rescue_threshold(original, target, top["surface"], all_rules[name], min_recovered),
        })
    table = pd.DataFrame(rows).set_index("Метод").sort_values(
        ["F1 OOF", "Из них точных"], ascending=False, kind="stable",
    )
    recalled = table[table["Из них точных"] > 0]
    selected = (recalled if len(recalled) else table).index[0]
    return {
        "table": table, "selected": selected, "cutoff": table.at[selected, "Порог"],
        "reference_oof": before, "gate_fit": dialogues.index[rejected], "correct": correct,
    }


def rejected_diagnostics(dialogues, frame, top, original, evidence):
    target = dialogues["target"]
    positive = target.ne(NONE)
    rejected = original.eq(NONE)
    at_top = top["surface"].eq(target) & positive
    present = dialogues.index.isin(frame.loc[labels(frame, dialogues), "row_id"])
    reasons = pd.Series({
        "Точный кандидат на первом месте": int((positive & rejected & at_top).sum()),
        "Точный кандидат ниже первого": int((positive & rejected & present & ~at_top).sum()),
        "Точного кандидата нет": int((positive & rejected & ~present).sum()),
    })
    available = rejected & top["surface"].notna()
    missed = evidence.loc[rejected & at_top]
    bands = pd.cut(top.loc[available, "score"], [0, 0.10, 0.20, 0.25, 0.30, CUTOFF],
                   right=False, include_lowest=True)
    bins = pd.DataFrame({"Интервал": bands, "Точный": at_top.loc[available]})
    histogram = bins.groupby("Интервал", observed=False)["Точный"].agg(["size", "sum"])
    detail = pd.Series({
        "До порога не больше 0,025": missed["score"].ge(CUTOFF - 0.025).sum(),
        "Согласны хотя бы 4 из 5": missed["agreement"].ge(4).sum(),
        "Есть сигнал предложения или бюджета": (missed["rule_hit"].eq(1) | missed["cue_budget"].eq(1)).sum(),
    }, dtype=int)
    return reasons, histogram, detail


def compare_recall(data, candidates, classic, base, roberta, specialist):
    assert specialist["fold"].equals(classic["fold"])
    assert specialist["candidates"].index.equals(classic["candidates"].index)
    baseline = services_baseline(data, candidates, classic, base, roberta)
    local = baseline["dialogues"]
    spans = baseline["candidates"]
    specialist_scores = specialist["scores"]
    specialist_local = {"oof": specialist_scores["oof"][baseline["masks"]["oof"]]} | {
        split: specialist_scores[split][:, baseline["masks"][split]].mean(axis=0) for split in ("val", "test")
    }
    scores = blend(baseline["scores"], specialist_local, 0.10)
    top, evidence, original = {}, {}, {}
    for split in local:
        components = mean_components(classic, base, roberta, specialist, split, baseline["masks"][split])
        top[split] = best_candidate(spans[split], scores[split], local[split])
        original[split] = decode(top[split], {SERVICES: CUTOFF})
        evidence[split] = candidate_evidence(spans[split], local[split], top[split], scores[split], components)
    folds = classic["fold"].loc[local["oof"].index]
    oof = (original["oof"], top["oof"], evidence["oof"], local["oof"], folds)
    conservative = assess_recovery(*oof)
    choice = conservative
    if not np.isfinite(choice["cutoff"]):
        choice = assess_recovery(*oof, min_recovered=1)

    reference = {split: prediction.copy() for split, prediction in baseline["predictions"].items()}
    for split, prediction in reference.items():
        prediction.loc[original[split].index] = original[split]
    before = compute_metric(data["val"], reference["val"])
    feasible = choice["table"].loc[np.isfinite(choice["table"]["Порог"])]
    by_recall = feasible.sort_values(["Полнота OOF", "F1 OOF"], ascending=False, kind="stable")
    recall_leader = by_recall.index[0] if len(by_recall) else choice["selected"]
    finalists = {}
    for name in dict.fromkeys([choice["selected"], recall_leader]):
        cutoff = choice["table"].at[name, "Порог"]
        proposed = {}
        for split, prediction in reference.items():
            score = rule_scores(evidence[split]).get(name)
            if score is None:
                score = predict_gate(evidence["oof"], choice["correct"], choice["gate_fit"], evidence[split])
            updated = apply_rescue(original[split], top[split]["surface"], score, cutoff)
            accepted = original[split].ne(NONE)
            assert updated.loc[accepted].equals(original[split].loc[accepted])
            proposed[split] = prediction.copy()
            proposed[split].loc[updated.index] = updated
        metric = compute_metric(data["val"], proposed["val"])
        finalists[name] = {"predictions": proposed, "metric": metric, "macro": metric["F1"].mean()}
    winner = max(finalists, key=lambda name: finalists[name]["macro"])
    proposed = finalists[winner]["predictions"]
    reference_macro, proposed_macro = before["F1"].mean(), finalists[winner]["macro"]
    diagnostic = {
        split: rejected_diagnostics(local[split], spans[split], top[split], original[split], evidence[split])
        for split in ("oof", "val")
    }
    return {
        "table": choice["table"], "selected": choice["selected"], "cutoff": choice["cutoff"],
        "reference_oof": choice["reference_oof"], "recall_leader": recall_leader, "winner": winner,
        "reference": reference, "proposed": proposed, "before": before, "finalists": finalists,
        "reference_macro": reference_macro, "proposed_macro": proposed_macro,
        "improved": proposed_macro > max(0.8687, reference_macro) + 1e-12,
        "interval": paired_bootstrap(data["val"], reference["val"], proposed["val"]),
        "conservative_table": conservative["table"],
        "diagnostic": diagnostic,
    }
