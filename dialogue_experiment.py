"""Compare dialogue ranking, exact QA and hard negatives on the same splits."""

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from decisions import (
    cached_stack, paired_bootstrap, positives_by_vertical, threshold_curve, tune_thresholds,
)
from dialogue_models import run_local
from dialogue_qa import run_windows
from large_experiment import tune_scores
from pipeline import NONE, VERTICALS, best_candidate, compute_metric, decode, error_breakdown, labels
from realty_expansion import REALTY_EXPANSION, evaluate_expansion
from services_roles import SERVICES_QUOTE_FILTER, SERVICES_ROLES, evaluate_roles
from services_qwen import SERVICES_QWEN, changes as services_changes, evaluate_qwen
from services_nli import SERVICES_NLI, evaluate_nli
from services_rubert import SERVICES_RUBERT, evaluate_rubert
from services_qlora import SERVICES_QLORA, evaluate_qlora
from services_long_context import SERVICES_LONG_CONTEXT, evaluate_services_long_context
from services_recall import CUTOFF, apply_rescue, candidate_evidence, mean_components, rescue_threshold
from services_roberta_experiment import SERVICES, services_baseline


REFERENCE = "Текущий ансамбль"
LONG_CONTEXT = "Совместный выбор · история диалога"
VERTICAL_ENSEMBLE = "Ансамбль по вертикалям"
UPDATE_FLOOR = 0.8750
SERVICES_UPDATE_FLOOR = 0.8781
SERVICES_LONG_CONTEXT_FLOOR = 0.8786
SERVICES_AGREEMENT = "Services · согласие QLoRA и RuBERT при NONE"
POLICY = "Со сглаживанием"
MIX_WEIGHTS = (0.15, 0.35, 0.60, 1.0)
SPLITS = ("oof", "val", "test")


def baseline_candidate_scores(data, candidates, classic, base, roberta, specialist):
    stack = cached_stack(data, candidates, classic, {"rubert_base": base, "ruroberta_large": roberta})
    local = services_baseline(data, candidates, classic, base, roberta)
    mixed = {split: score.copy() for split, score in stack.items()}
    for split in SPLITS:
        mask = local["masks"][split]
        components = mean_components(classic, base, roberta, specialist, split, mask)
        mixed[split][mask] = 0.90 * local["scores"][split] + 0.10 * components[:, -1]
    return stack, local, mixed


def baseline_predictions(data, candidates, classic, base, roberta, specialist, current):
    stack, local, mixed = baseline_candidate_scores(data, candidates, classic, base, roberta, specialist)

    calib = classic["dialogues"]
    top = best_candidate(classic["candidates"], stack["oof"], calib)
    out = decode(top, tune_scores(stack, classic)["thresholds"])
    services = local["dialogues"]["oof"]
    spans = local["candidates"]["oof"]
    mask = local["masks"]["oof"]
    score = mixed["oof"][mask]
    top = best_candidate(spans, score, services)
    service_pred = decode(top, {SERVICES: CUTOFF})
    if current["improved"]:
        # The published configuration uses the rule agreeing with four out of five models.
        assert current["winner"] == "Согласие хотя бы 4 из 5"
        evidence = candidate_evidence(spans, services, top, score,
                                      mean_components(classic, base, roberta, specialist, "oof", mask))
        cutoff = current["table"].at[current["winner"], "Порог"]
        eligible = evidence["score"].where(evidence["agreement"].ge(4))
        service_pred = apply_rescue(service_pred, top["surface"], eligible, cutoff)
    out.loc[service_pred.index] = service_pred
    return mixed, {"oof": out} | current["proposed" if current["improved"] else "reference"]


def positional_scores(model, classic):
    held = model["candidates"]["row_id"].isin(classic["dialogues"].index)
    assert model["candidates"].index[held].equals(classic["candidates"].index)
    arrays = model["scores"]
    return {"oof": arrays["oof"][held]} | {
        split: arrays[split].mean(axis=0) for split in ("val", "test")
    }


def qa_surfaces(matrix, frame):
    surfaces = []
    for pred, messages in zip(matrix, frame["messages"], strict=True):
        if not np.isfinite(pred[0]):
            surfaces.append(NONE)
            continue
        message, start, end = pred[1:].astype(int)
        assert not messages[message]["side"]
        surfaces.append(messages[message]["text"][start:end].strip().rstrip("?").rstrip() or NONE)
    return np.asarray(surfaces, dtype=str)


def qa_tops(model, dialogues):
    oof = model["dialogues"]
    arrays = model["scores"]
    forecast = {}
    for split, frame in dialogues.items():
        if split == "oof":
            matrix = arrays[split][oof.index.get_indexer(frame.index)]
            surface = qa_surfaces(matrix, frame)
            confidence = expit(matrix[:, 0] / 3)
        else:
            votes = np.stack([qa_surfaces(fold, frame) for fold in arrays[split]])
            scores = expit(arrays[split][:, :, 0] / 3)
            agreement = (votes[:, None, :] == votes[None, :, :])
            totals = (agreement * scores[None, :, :]).mean(axis=1)
            winners = totals.argmax(axis=0)
            indices = np.arange(len(frame))
            confidence, surface = totals[winners, indices], votes[winners, indices]
        forecast[split] = pd.DataFrame({
            "surface": surface, "score": confidence, "vertical": frame["vertical"],
        }, index=frame.index)
        forecast[split].loc[surface == NONE, "score"] = np.nan
    return forecast


def use_fallback(original, top, cutoffs):
    accept = top["score"].ge(top["vertical"].map(cutoffs))
    return original.where(original.ne(NONE) | ~accept, top["surface"])


def fallback_cutoffs(original, top, dialogues):
    return {
        vertical: rescue_threshold(original.loc[part.index], part["target"],
                                   top.loc[part.index, "surface"], top.loc[part.index, "score"])
        for vertical, part in dialogues.groupby("vertical")
    }


def qa_features(top, candidates, baseline):
    features = pd.DataFrame(index=top.index)
    scores = candidates.assign(score=baseline)
    grouped = scores.groupby("row_id")["score"]
    matches = scores.loc[scores["surface"].eq(scores["row_id"].map(top["surface"]))]
    match_score = matches.groupby("row_id")["score"].max().reindex(top.index)
    features["qa_logit"] = logit(top["score"].fillna(0).clip(1e-4, 1 - 1e-4))
    features["incumbent_best"] = grouped.max()
    features["incumbent_qa_score"] = match_score
    features["qa_in_pool"] = match_score.notna().astype(float)
    features["score_gap"] = features["incumbent_best"] - match_score
    features["log_pool_size"] = np.log1p(grouped.size())
    features["has_digits"] = top["surface"].str.contains(r"\d").astype(float)
    features["length"] = np.log1p(top["surface"].str.len())
    for vertical in VERTICALS:
        features[vertical] = top["vertical"].eq(vertical).astype(float)
    return features.fillna(0)


def train_qa_gate(qa, candidates, baseline, reference, dialogues, folds):
    """Calibrate the QA rescue with candidate agreement and nested OOF gate scores."""
    features = {split: qa_features(qa[split], candidates[split], baseline[split]) for split in SPLITS}
    eligible = {split: reference[split].eq(NONE) & qa[split]["surface"].ne(NONE) for split in SPLITS}
    target = qa["oof"]["surface"].eq(dialogues["oof"]["target"])
    train = dialogues["oof"]
    predictions = reference["oof"].copy()
    oof = qa["oof"].copy()
    oof["score"] = np.nan

    def gate(fit, split, apply):
        x, y = features["oof"].loc[fit], target.loc[fit]
        top = qa[split].loc[apply].copy()
        top["score"] = np.nan
        eligible_rows = apply[eligible[split].loc[apply]]
        if y.nunique() == 2 and len(eligible_rows):
            model = make_pipeline(StandardScaler(), LogisticRegression(C=0.25, max_iter=500))
            model.fit(x, y)
            top.loc[eligible_rows, "score"] = model.predict_proba(features[split].loc[eligible_rows])[:, 1]
        return top

    for fold in sorted(folds.unique()):
        held = folds.index[folds.eq(fold)]
        fit = folds.ne(fold)
        parts = [
            gate(folds.index[fit & folds.ne(inner) & eligible["oof"]], "oof", folds.index[folds.eq(inner)])
            for inner in sorted(folds.loc[fit].unique())
        ]
        calibration = pd.concat(parts)
        threshold = fallback_cutoffs(reference["oof"], calibration, train.loc[calibration.index])
        held_top = gate(folds.index[fit & eligible["oof"]], "oof", held)
        oof.loc[held, "score"] = held_top["score"]
        predictions.loc[held] = use_fallback(reference["oof"].loc[held], held_top, threshold)

    final_cutoffs = fallback_cutoffs(reference["oof"], oof, train)
    fit = train.index[eligible["oof"]]
    return {"oof": predictions} | {
        split: use_fallback(reference[split], gate(fit, split, dialogues[split].index), final_cutoffs)
        for split in ("val", "test")
    }, final_cutoffs


def compare_options(options, dialogues, folds, *, fallback=None):
    """Pick each blend and its cutoffs without labels from the evaluated OOF fold."""
    train = dialogues["oof"]

    def select(index):
        subset = train.loc[index]
        best = None
        for weight, predictions in options.items():
            top = predictions["oof"].loc[index]
            if fallback is None:
                cutoffs = tune_thresholds(threshold_curve(top, subset), positives_by_vertical(subset), POLICY)
                chosen = decode(top, cutoffs)
            else:
                original = fallback["oof"].loc[index]
                cutoffs = fallback_cutoffs(original, top, subset)
                chosen = use_fallback(original, top, cutoffs)
            score = compute_metric(subset, chosen)["F1"].mean()
            if best is None or score > best[0]:
                best = score, weight, cutoffs
        return best[1:]

    def predict(split, top, cutoffs):
        if fallback is None:
            return decode(top, cutoffs)
        return use_fallback(fallback[split].loc[top.index], top, cutoffs)

    out = pd.Series(NONE, index=train.index)
    for fold in sorted(folds.unique()):
        weight, cutoffs = select(folds.index[folds.ne(fold)])
        held = folds.index[folds.eq(fold)]
        out.loc[held] = predict("oof", options[weight]["oof"].loc[held], cutoffs)
    weight, cutoffs = select(train.index)
    return {"oof": out} | {
        split: predict(split, options[weight][split], cutoffs) for split in ("val", "test")
    }, weight, cutoffs


def blend_tops(frames, dialogues, baseline, scores):
    return {
        weight: {
            split: best_candidate(
                frames[split], (1 - weight) * baseline[split] + weight * scores[split], dialogues[split],
            )
            for split in SPLITS
        }
        for weight in MIX_WEIGHTS
    }


def route_verticals(reference, long_top, dialogues, folds):
    """Choose between the reference and the 60% long-context blend per vertical."""
    train = dialogues["oof"]

    def calibrate(index):
        subset = train.loc[index]
        top = long_top["oof"].loc[index]
        cutoffs = tune_thresholds(threshold_curve(top, subset), positives_by_vertical(subset), POLICY)
        old = compute_metric(subset, reference["oof"].loc[index])["F1"]
        long = compute_metric(subset, decode(top, cutoffs))["F1"]
        return long.gt(old).to_dict(), cutoffs

    def predict(split, index, use_long, cutoffs):
        top = long_top[split].loc[index]
        route = top["vertical"].map(use_long)
        return reference[split].loc[index].where(~route, decode(top, cutoffs))

    out = reference["oof"].copy()
    routes = {}
    for fold in sorted(folds.unique()):
        route, cutoffs = calibrate(folds.index[folds.ne(fold)])
        held = folds.index[folds.eq(fold)]
        out.loc[held] = predict("oof", held, route, cutoffs)
        routes[int(fold) + 1] = route
    route, cutoffs = calibrate(train.index)
    return {"oof": out} | {
        split: predict(split, dialogues[split].index, route, cutoffs) for split in ("val", "test")
    }, route, routes


def audit_realty(data, spans, reference, long_prediction, long_top):
    realty = data.loc[data["vertical"].eq("Realty")]
    previous, current = reference.loc[realty.index], long_prediction.loc[realty.index]
    target = realty["target"]
    errors = error_breakdown(realty, spans, current, long_top.loc[realty.index])
    lost = previous.eq(target) & current.ne(target)
    fixed = previous.ne(target) & current.eq(target)
    return {
        "before": compute_metric(realty, previous).loc["Realty"].to_dict(),
        "after": compute_metric(realty, current).loc["Realty"].to_dict(),
        "new_errors": errors[lost].value_counts().to_dict(),
        "fixed": int(fixed.sum()),
    }


def recover_agreed_services_prices(dialogues, incumbent, qlora, rubert, folds):
    results = {}
    audit = {}
    for split, frame in dialogues.items():
        original = incumbent[split]
        price = qlora[split]
        agree = price.ne(NONE) & price.eq(rubert[split])
        recover = frame["vertical"].eq("Services") & original.eq(NONE) & agree
        results[split] = original.where(~recover, price)
        if split != "test":
            services = frame.loc[frame["vertical"].eq("Services")]
            audit[split] = services_changes(services, original, results[split])
            if split == "oof":
                audit["folds"] = {
                    int(fold) + 1: services_changes(services.loc[rows.index], original, results[split])
                    for fold, rows in services.groupby(folds)
                }
    return results, audit


def run_dialogue_experiment(data, candidates, classic, base, roberta, specialist, current):
    baseline, reference = baseline_predictions(data, candidates, classic, base, roberta, specialist, current)
    models = {
        "Совместный выбор · соседние реплики": run_local(data, candidates),
        LONG_CONTEXT: run_windows(data, candidates),
        "Трудные отрицательные примеры": run_local(data, candidates, hard_negatives=True),
    }
    extraction = run_windows(data, candidates, qa=True)
    scores = {name: positional_scores(model, classic) for name, model in models.items()}
    scores["Смесь трёх ранжировщиков"] = {
        split: np.mean([score[split] for score in scores.values()], axis=0) for split in SPLITS
    }
    frames = {"oof": classic["candidates"]} | {split: candidates[split] for split in ("val", "test")}
    dialogues = {"oof": classic["dialogues"]} | {split: data[split] for split in ("val", "test")}
    folds = classic["fold"]
    qa = qa_tops(extraction, dialogues)
    results = {REFERENCE: reference}
    settings = {}
    for name, score in scores.items():
        options = blend_tops(frames, dialogues, baseline, score)
        results[name], weight, cutoffs = compare_options(options, dialogues, folds)
        settings[name] = (weight, cutoffs)
        if name == LONG_CONTEXT:
            long_top = options[0.60]
    name = "Извлечение границ цены · QA"
    results[name], weight, cutoffs = compare_options({1.0: qa}, dialogues, folds)
    settings[name] = (weight, cutoffs)
    name = "Текущий ансамбль + QA при NONE"
    results[name], weight, cutoffs = compare_options({1.0: qa}, dialogues, folds, fallback=reference)
    settings[name] = (weight, cutoffs)
    name = "Текущий ансамбль + QA с проверкой согласия"
    results[name], cutoffs = train_qa_gate(qa, frames, baseline, reference, dialogues, folds)
    settings[name] = (1.0, cutoffs)
    results[VERTICAL_ENSEMBLE], route, fold_routes = route_verticals(reference, long_top, dialogues, folds)
    long_scores = {split: 0.40 * baseline[split] + 0.60 * scores[LONG_CONTEXT][split] for split in SPLITS}
    results[REALTY_EXPANSION], expansion_audit, expansion_cutoffs = evaluate_expansion(
        dialogues, frames, long_scores, results[LONG_CONTEXT], folds,
    )
    results[SERVICES_ROLES], role_audit, results[SERVICES_QUOTE_FILTER], filter_audit = evaluate_roles(
        dialogues, frames, candidates["train"], long_scores, results[REALTY_EXPANSION], folds,
    )
    results[SERVICES_QWEN], qwen_audit = evaluate_qwen(
        dialogues, frames, long_scores, qa, results[REALTY_EXPANSION], folds, SERVICES_UPDATE_FLOOR,
    )
    results[SERVICES_NLI], nli_audit = evaluate_nli(
        dialogues, frames, long_scores, qa, results[REALTY_EXPANSION], folds, SERVICES_UPDATE_FLOOR,
    )
    results[SERVICES_RUBERT], rubert_audit = evaluate_rubert(
        dialogues, frames, long_scores, qa, results[REALTY_EXPANSION], folds,
    )
    results[SERVICES_QLORA], qlora_audit = evaluate_qlora(
        dialogues, frames, long_scores, qa, results[REALTY_EXPANSION], folds,
    )
    results[SERVICES_AGREEMENT], agreement_audit = recover_agreed_services_prices(
        dialogues, results[REALTY_EXPANSION], results[SERVICES_QLORA], results[SERVICES_RUBERT], folds,
    )
    results[SERVICES_LONG_CONTEXT], long_services_audit = evaluate_services_long_context(
        data, candidates, dialogues, frames, folds, long_scores, results[SERVICES_AGREEMENT],
        results[SERVICES_QLORA], results[SERVICES_RUBERT],
    )

    # Also evaluate the four standalone models on all five out-of-fold partitions.
    full_oof = {}
    for name, model in models.items():
        train = model["dialogues"]
        top = best_candidate(model["candidates"], model["scores"]["oof"], train)
        full_oof[name] = standalone_oof(top, train, model["fold"])
    qa_full = qa_tops(extraction, {"oof": extraction["dialogues"]})["oof"]
    full_oof["Извлечение границ цены · QA"] = standalone_oof(qa_full, extraction["dialogues"], extraction["fold"])

    baseline_val = reference["val"]
    target = data["val"]["target"]
    base_correct = baseline_val.eq(target)
    rows = []
    for name, prediction in results.items():
        oof_metric = compute_metric(dialogues["oof"], prediction["oof"])
        val_metric = compute_metric(data["val"], prediction["val"])
        val_correct = prediction["val"].eq(target)
        rows.append({
            "Модель": name,
            "Вес новой модели": settings[name][0] if name in scores else np.nan,
            "OOF F1 (общие 3)": oof_metric["F1"].mean(),
            "OOF F1 (5, отдельно)": full_oof.get(name, np.nan),
            "Макро-F1 val": val_metric["F1"].mean(),
            "Services val": val_metric.at["Services", "F1"],
            "Realty val": val_metric.at["Realty", "F1"],
            "Исправлено": int((~base_correct & val_correct).sum()),
            "Новых ошибок": int((base_correct & ~val_correct).sum()),
        })
    table = pd.DataFrame(rows).set_index("Модель")
    oof_selected = table["OOF F1 (общие 3)"].idxmax()
    new_options = [VERTICAL_ENSEMBLE, REALTY_EXPANSION]
    services_models = [
        SERVICES_ROLES, SERVICES_QUOTE_FILTER, SERVICES_QWEN, SERVICES_NLI,
        SERVICES_RUBERT, SERVICES_QLORA, SERVICES_AGREEMENT,
    ]
    previous_rows = table.drop(index=[*new_options, *services_models, SERVICES_LONG_CONTEXT])
    previous = previous_rows["Макро-F1 val"].idxmax()
    challenger = table.loc[new_options, "Макро-F1 val"].idxmax()
    if table.at[challenger, "Макро-F1 val"] > max(
        UPDATE_FLOOR, table.at[previous, "Макро-F1 val"],
    ):
        previous = challenger
    if table.at[SERVICES_ROLES, "Макро-F1 val"] > max(
        SERVICES_UPDATE_FLOOR, table.at[previous, "Макро-F1 val"],
    ):
        previous = SERVICES_ROLES
    if table.at[SERVICES_QUOTE_FILTER, "Макро-F1 val"] > max(
        SERVICES_UPDATE_FLOOR, table.at[previous, "Макро-F1 val"],
    ):
        previous = SERVICES_QUOTE_FILTER
    challenger = table.loc[services_models[2:], "Макро-F1 val"].idxmax()
    if table.at[challenger, "Макро-F1 val"] > max(
        SERVICES_UPDATE_FLOOR, table.at[previous, "Макро-F1 val"],
    ):
        previous = challenger
    export_update = bool(table.at[SERVICES_LONG_CONTEXT, "Макро-F1 val"] > max(
        SERVICES_LONG_CONTEXT_FLOOR, table.at[previous, "Макро-F1 val"],
    ))
    selected = SERVICES_LONG_CONTEXT if export_update else previous
    gain = table.at[selected, "Макро-F1 val"] - table.at[REFERENCE, "Макро-F1 val"]
    improved = bool(gain > 1e-12)
    winners = candidates["val"].loc[labels(candidates["val"], data["val"]), "row_id"]
    novel = qa["val"]["surface"].eq(target) & target.ne(NONE) & ~target.index.isin(winners)
    different = candidates["val"].groupby("row_id")["amount_log"].nunique().gt(1)
    multi = data["val"].loc[different.index[different]]
    multi_scores = pd.Series({name: compute_metric(multi, p["val"])["F1"].mean() for name, p in results.items()})
    standalone = {
        name: standalone_oof(best_candidate(frames["oof"], score["oof"], dialogues["oof"]), dialogues["oof"], folds)
        for name, score in ({"RuBERT-base": base["scores"]} | scores).items()
    }
    oof_top = best_candidate(frames["oof"], baseline["oof"], dialogues["oof"])
    hard = reference["oof"].ne(NONE) & reference["oof"].ne(dialogues["oof"]["target"])
    flags = ["cue_shipping", "cue_discount", "cue_trade", "right_measure"]
    locator = ["row_id", "message_index", "start", "end"]
    selected_spans = oof_top.loc[hard, locator[1:]].rename_axis("row_id").reset_index()
    audit = selected_spans.merge(frames["oof"][locator + flags], on=locator, validate="one_to_one")
    proposed = results[selected]
    return {
        "table": table, "selected": selected, "oof_selected": oof_selected,
        "predictions": proposed if improved else reference,
        "improved": improved, "settings": settings, "novel": int(novel.sum()),
        "export_update": export_update, "route": route, "fold_routes": fold_routes,
        "realty_expansion": expansion_audit, "realty_cutoffs": expansion_cutoffs,
        "services_roles": role_audit,
        "services_quote_filter": filter_audit,
        "services_qwen": qwen_audit,
        "services_nli": nli_audit,
        "services_rubert": rubert_audit,
        "services_qlora": qlora_audit,
        "services_agreement": agreement_audit,
        "services_long_context": long_services_audit,
        "realty_audit": audit_realty(data["val"], frames["val"], baseline_val,
                                     results[LONG_CONTEXT]["val"], long_top["val"]),
        "multi": multi_scores, "multi_count": len(multi),
        "standalone": standalone, "hard_cues": audit[flags].sum().astype(int).to_dict(), "hard_count": len(audit),
        "interval": paired_bootstrap(data["val"], baseline_val, proposed["val"]),
    }


def standalone_oof(top, dialogues, folds):
    prediction = pd.Series(NONE, index=dialogues.index)
    for fold in sorted(folds.unique()):
        fit = dialogues.loc[folds.ne(fold)]
        held = dialogues.index[folds.eq(fold)]
        cutoffs = tune_thresholds(threshold_curve(top.loc[fit.index], fit), positives_by_vertical(fit), POLICY)
        prediction.loc[held] = decode(top.loc[held], cutoffs)
    return compute_metric(dialogues, prediction)["F1"].mean()
