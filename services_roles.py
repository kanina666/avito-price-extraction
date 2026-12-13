"""Fit a Services amount-role classifier on manually annotated train mentions."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from decisions import GRID
from pipeline import NONE, best_candidate, compute_metric, decode


SERVICES_ROLES = "Services · роли сумм"
SERVICES_QUOTE_FILTER = "Services · отсев чужих цен"
LOCATORS = ["row_id", "message_index", "start", "end"]
ROLES = ["buyer", "quoted", "other"]
WEIGHTS = (0.10, 0.25, 0.40)
LABELS_PATH = Path(__file__).with_name("services_role_labels.json")


def services_candidates(frames, scores):
    features = {}
    for split, frame in frames.items():
        mask = frame["vertical"].eq("Services")
        features[split] = frame.loc[mask].assign(base_score=scores[split][mask.to_numpy()])
    return features


def fit_role_classifier(rows, feature_names):
    features = ColumnTransformer([
        ("local", TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=2), "local_text"),
        ("context", TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=2), "neighbor_text"),
        ("numeric", StandardScaler(), feature_names),
    ], transformer_weights={"context": 0.5, "numeric": 0.25})
    model = make_pipeline(features, LogisticRegression(C=2, class_weight="balanced", max_iter=500))
    return model.fit(rows, rows["role"])


def predict_role(model, rows):
    return pd.DataFrame(model.predict_proba(rows), index=rows.index, columns=model.classes_)


def make_options(frame, role, local):
    signal = role["buyer"] - role["quoted"]
    return {weight: best_candidate(frame, frame["base_score"] + weight * signal, local) for weight in WEIGHTS}


def tune_options(options, dialogues, incumbent):
    result = (0.0, np.inf)
    best_f1 = compute_metric(dialogues, incumbent).at["Services", "F1"]
    target = dialogues["target"]
    total = int(target.ne(NONE).sum())
    for weight, top in options.items():
        ranked = top.loc[dialogues.index].dropna(subset=["score"]).sort_values("score")
        matches = ranked["surface"].eq(target.loc[ranked.index]).to_numpy()
        cutoffs = np.r_[GRID, np.inf]
        below = np.searchsorted(ranked["score"], cutoffs)
        correct = matches.sum() - np.r_[0, matches.cumsum()][below]
        score = 2 * correct / np.maximum(1, len(ranked) - below + total)
        best = int(score.argmax())
        if score[best] > best_f1 + 1e-12:
            best_f1 = score[best]
            result = (weight, float(cutoffs[best]))
    return result


def quote_scores(rows, probabilities, incumbent):
    """Score only the occurrence of the price already chosen by the ensemble."""
    matches = rows["surface"].eq(rows["row_id"].map(incumbent))
    chosen = rows.loc[matches].sort_values(["base_score", "amount_log"], ascending=False, kind="stable")
    chosen = chosen.drop_duplicates("row_id")
    role = probabilities.loc[chosen.index]
    score = role["quoted"].where(role.idxmax(axis=1).eq("quoted"))
    return pd.Series(score.to_numpy(), index=chosen["row_id"]).dropna()


def tune_quote_cutoff(scores, dialogues, incumbent):
    target = dialogues["target"]
    before = incumbent.loc[target.index]
    ranked = scores.reindex(target.index).dropna().sort_values()
    exact = before.eq(target) & before.ne(NONE)
    removed_exact = exact.loc[ranked.index].to_numpy(dtype=int)
    cutoffs = np.r_[np.inf, GRID[::-1]]
    below = np.searchsorted(ranked.to_numpy(), cutoffs)
    correct = exact.sum() - removed_exact.sum() + np.r_[0, removed_exact.cumsum()][below]
    denominator = before.ne(NONE).sum() + target.ne(NONE).sum() - len(ranked) + below
    return float(cutoffs[np.argmax(2 * correct / np.maximum(1, denominator))])


def apply_quote_cutoff(prediction, scores, cutoff):
    prediction.loc[scores.index[scores.ge(cutoff)]] = NONE


def quote_filter_changes(dialogues, before, after):
    target = dialogues["target"]
    old, new = before.loc[target.index], after.loc[target.index]
    removed = old.ne(NONE) & new.eq(NONE)
    assert new.eq(old).where(~removed, True).all()
    return {
        "removed_wrong": int((removed & old.ne(target)).sum()),
        "removed_at_none": int((removed & target.eq(NONE)).sum()),
        "lost_exact": int((removed & old.eq(target)).sum()),
        "f1_before": compute_metric(dialogues, old).at["Services", "F1"],
        "f1_after": compute_metric(dialogues, new).at["Services", "F1"],
    }


def evaluate_roles(dialogues, frames, train_candidates, scores, incumbent, folds):
    features = services_candidates(frames, scores)
    manual = pd.DataFrame(json.loads(LABELS_PATH.read_text(encoding="utf-8")))
    train = manual.merge(train_candidates, on=LOCATORS, how="left", validate="one_to_one")
    if not train["vertical"].eq("Services").all():
        raise ValueError("Services role annotations must match the cleaned training data")
    numeric = [name for name in train if name.startswith("cue_")] + [
        "seller_amount_count", "right_measure", "has_question", "rule_hit", "relative_turn",
        "amount_log", "agreement", "right_question", "relative_start", "has_unit",
    ]
    local = {split: frame[frame["vertical"].eq("Services")] for split, frame in dialogues.items()}
    fold_ids = {int(fold): folds.index[folds.eq(fold)] for fold in sorted(folds.unique())}
    out = {split: prediction.copy() for split, prediction in incumbent.items()}
    filtered = {split: prediction.copy() for split, prediction in incumbent.items()}
    honest_role_scores = []
    classified = []
    fold_settings = {}
    filter_folds = {}

    def fit(excluded):
        return fit_role_classifier(train.loc[~train["row_id"].isin(excluded)], numeric)

    for fold, held in fold_ids.items():
        model = fit(held)
        rows = features["oof"].loc[features["oof"]["row_id"].isin(held)]
        probability = predict_role(model, rows)
        honest_role_scores.append(probability)
        labelled = train.loc[train["row_id"].isin(held)]
        classified.append(labelled.assign(prediction=model.predict(labelled)))

        # Exclude the evaluated fold from both role training and threshold calibration.
        inner = []
        for other, inner_ids in fold_ids.items():
            if other == fold:
                continue
            calibration = features["oof"].loc[features["oof"]["row_id"].isin(inner_ids)]
            inner.append(predict_role(fit(held.union(inner_ids)), calibration))
        fit_dialogues = local["oof"].loc[~local["oof"].index.isin(held)]
        held_dialogues = local["oof"].loc[local["oof"].index.isin(held)]
        fit_rows = features["oof"].loc[features["oof"]["row_id"].isin(fit_dialogues.index)]
        inner_scores = pd.concat(inner)
        options = make_options(fit_rows, inner_scores, fit_dialogues)
        weight, cutoff = tune_options(options, fit_dialogues, incumbent["oof"])
        fold_settings[fold + 1] = (weight, cutoff)
        if weight:
            top = make_options(rows, probability, held_dialogues)[weight]
            out["oof"].loc[top.index] = decode(top, {"Services": cutoff})
        calibration = quote_scores(fit_rows, inner_scores, incumbent["oof"])
        quote_cutoff = tune_quote_cutoff(calibration, fit_dialogues, incumbent["oof"])
        apply_quote_cutoff(filtered["oof"], quote_scores(rows, probability, incumbent["oof"]), quote_cutoff)
        filter_folds[fold + 1] = {
            "cutoff": quote_cutoff,
            **quote_filter_changes(held_dialogues, incumbent["oof"], filtered["oof"]),
        }

    role_oof = pd.concat(honest_role_scores)
    options = make_options(features["oof"], role_oof, local["oof"])
    weight, cutoff = tune_options(options, local["oof"], incumbent["oof"])
    quote_oof = quote_scores(features["oof"], role_oof, incumbent["oof"])
    quote_cutoff = tune_quote_cutoff(quote_oof, local["oof"], incumbent["oof"])
    if weight or np.isfinite(quote_cutoff):
        model = fit(pd.Index([]))
        for split in ("val", "test"):
            role = predict_role(model, features[split])
            if weight:
                top = make_options(features[split], role, local[split])[weight]
                out[split].loc[top.index] = decode(top, {"Services": cutoff})
            apply_quote_cutoff(
                filtered[split], quote_scores(features[split], role, incumbent[split]), quote_cutoff,
            )

    audit = {}
    for split in ("oof", "val"):
        ids = local[split].index
        before, after = incumbent[split].loc[ids], out[split].loc[ids]
        target = local[split]["target"]
        changed = before.ne(after)
        audit[split] = {
            "f1_before": compute_metric(local[split], before).at["Services", "F1"],
            "f1_after": compute_metric(local[split], after).at["Services", "F1"],
            "fixed_price": int((changed & after.eq(target) & after.ne(NONE)).sum()),
            "removed_at_none": int((changed & after.eq(NONE) & target.eq(NONE)).sum()),
            "new_at_none": int((changed & after.ne(NONE) & target.eq(NONE)).sum()),
            "lost_exact": int((changed & before.eq(target) & target.ne(NONE)).sum()),
        }
    checked = pd.concat(classified)
    audit["labels"] = train["role"].value_counts().to_dict()
    audit["role_f1"] = f1_score(checked["role"], checked["prediction"], labels=ROLES, average="macro")
    audit["confusion"] = confusion_matrix(checked["role"], checked["prediction"], labels=ROLES).tolist()
    audit["folds"] = fold_settings
    audit["settings"] = (weight, cutoff)
    filter_audit = {
        split: quote_filter_changes(local[split], incumbent[split], filtered[split])
        for split in ("oof", "val")
    }
    filter_audit.update(folds=filter_folds, cutoff=quote_cutoff)
    return out, audit, filtered, filter_audit
