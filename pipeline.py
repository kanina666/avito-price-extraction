"""Data loading, dialogue-level evaluation and candidate scoring."""

import csv
import hashlib
import json
import os
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from price_spans import candidate_rows


NONE = "NONE"
VERTICALS = ["Goods", "Transport", "Realty", "Services"]
SPLITS = ("train", "val", "test")
SEED = 42
TEXT_COLUMNS = ["local_text", "neighbor_text", "shape_text"]
CATEGORIES = ["vertical", "kind", "variant", "suffix"]
META_COLUMNS = ["row_id", "surface", "message_index", "start", "end"]
THRESHOLDS = np.arange(0.06, 0.81, 0.02).round(2)


def load_data(location):
    """Read the three extracted CSVs or the original zip without rewriting them."""
    location = Path(location)
    if location.is_dir():
        sources = {
            split: pd.read_csv(location / f"{split}.csv", dtype=str, keep_default_na=False,
                               encoding="utf-8-sig")
            for split in SPLITS
        }
    else:
        with ZipFile(location) as archive:
            sources = {}
            for split in SPLITS:
                with archive.open(f"{split}.csv") as member:
                    sources[split] = pd.read_csv(
                        member, dtype=str, keep_default_na=False, encoding="utf-8-sig",
                    )

    next_row = 0
    for split, data in sources.items():
        expected = {"chat_id", "vertical", "payload"} | ({"target"} if split != "test" else set())
        if set(data.columns) != expected or (data == "").any().any():
            raise ValueError(f"{split}: invalid columns or an empty field")
        if set(data["vertical"]) != set(VERTICALS):
            raise ValueError(f"{split}: invalid verticals")
        data["messages"] = data["payload"].map(json.loads)
        if not all(
            isinstance(messages, list) and all(
                type(item["side"]) is bool and isinstance(item["text"], str) for item in messages
            )
            for messages in data["messages"]
        ):
            raise ValueError(f"{split}: invalid dialogue structure")
        data["signature"] = data["messages"].map(dialogue_signature)
        data.index = pd.RangeIndex(next_row, next_row + len(data), name="row_id")
        next_row += len(data)
    return sources


def dialogue_signature(messages):
    text_and_roles = [(m["side"], m["text"]) for m in messages]
    return hashlib.sha256(json.dumps(text_and_roles, ensure_ascii=False).encode("utf-8")).hexdigest()


def overlap_report(sources):
    rows = []
    for a, b in combinations(SPLITS, 2):
        left, right = sources[a], sources[b]
        rows.append({
            "выборки": f"{a} / {b}",
            "общих chat_id": len(set(left["chat_id"]) & set(right["chat_id"])),
            "общих диалогов по тексту и ролям": len(set(left["signature"]) & set(right["signature"])),
        })
    return pd.DataFrame(rows).set_index("выборки")


def clean_training_data(sources):
    train = sources["train"]
    heldout = pd.concat([sources["val"], sources["test"]])
    overlap = train["chat_id"].isin(heldout["chat_id"]) | train["signature"].isin(heldout["signature"])
    clean = train.loc[~overlap]
    conflict = clean.groupby(["signature", "vertical"])["target"].transform("nunique").gt(1)
    consistent = clean.loc[~conflict]
    unique = consistent.drop_duplicates(["signature", "vertical", "target"])
    cleaning = pd.Series({
        "Исходных строк": len(train),
        "Пересечения с val/test": int(overlap.sum()),
        "Строки с конфликтом разметки": int(conflict.sum()),
        "Повторные строки после устранения конфликтов": len(consistent) - len(unique),
    }, name="Строк")
    return unique, cleaning


def training_folds(train, *, n_splits=5):
    strata = train["vertical"] + ":" + train["target"].ne(NONE).astype(str)
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    for fit_pos, calibration_pos in cv.split(train, strata, groups=train["signature"]):
        fit, calibration = train.iloc[fit_pos], train.iloc[calibration_pos]
        assert set(fit["signature"]).isdisjoint(calibration["signature"])
        yield fit, calibration


def training_split(sources):
    unique, cleaning = clean_training_data(sources)
    fit, calibration = next(training_folds(unique))
    cleaning["Обучение"] = len(fit)
    cleaning["Подбор модели и порогов"] = len(calibration)
    return fit, calibration, cleaning


def build_candidates(dialogues):
    rows = [candidate for dialogue in dialogues.itertuples() for candidate in candidate_rows(dialogue)]
    return pd.DataFrame(rows)


def labels(candidates, dialogues):
    expected = candidates["row_id"].map(dialogues["target"])
    return expected.ne(NONE) & candidates["surface"].eq(expected)


def dialogues_with_exact_candidate(candidates, dialogues):
    return dialogues.index.isin(candidates.loc[labels(candidates, dialogues), "row_id"])


def compute_metric(dialogues, predicted):
    """Exact-match precision, recall and F1 using the contest's denominators."""
    predicted = predicted.reindex(dialogues.index, fill_value=NONE)
    expected = dialogues["target"]
    has_prediction = predicted.ne(NONE)
    has_expected = expected.ne(NONE)
    grouped = pd.DataFrame({
        "vertical": dialogues["vertical"],
        "P": has_prediction,
        "T": has_expected,
        "C": has_expected & predicted.eq(expected),
    }).groupby("vertical", sort=False)[["P", "T", "C"]].sum().reindex(VERTICALS, fill_value=0)
    grouped["precision"] = grouped["C"].div(grouped["P"].where(grouped["P"] > 0)).fillna(0)
    grouped["recall"] = grouped["C"].div(grouped["T"].where(grouped["T"] > 0)).fillna(0)
    total = grouped["P"] + grouped["T"]
    grouped["F1"] = (2 * grouped["C"]).div(total.where(total > 0)).fillna(0)
    return grouped


def fit_models(candidates, dialogues):
    target = labels(candidates, dialogues)
    # A positive dialogue with a missing span provides no supervised selection example.
    usable = dialogues.loc[
        dialogues["target"].eq(NONE) | dialogues_with_exact_candidate(candidates, dialogues)
    ]
    include = candidates["row_id"].isin(usable.index)
    x, y = candidates.loc[include], target.loc[include]
    counts = x.groupby("row_id")["row_id"].transform("size").to_numpy()
    weights = 1 / np.sqrt(counts)
    weights /= weights.mean()

    numeric = [col for col in x if col not in META_COLUMNS + TEXT_COLUMNS + CATEGORIES]
    tabular = CATEGORIES + numeric
    feature_transform = ColumnTransformer(
        [
            ("local", TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=4,
                                     max_features=105_000, sublinear_tf=True, dtype=np.float32),
             "local_text"),
            ("neighbor", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=6,
                                        max_features=45_000, sublinear_tf=True, dtype=np.float32),
             "neighbor_text"),
            ("shape", TfidfVectorizer(analyzer="char", ngram_range=(1, 4), min_df=4,
                                     sublinear_tf=True, dtype=np.float32), "shape_text"),
            ("categorical", OneHotEncoder(handle_unknown="ignore", dtype=np.float32), CATEGORIES),
            ("numeric", StandardScaler(), numeric),
        ],
        transformer_weights={"neighbor": 0.55, "shape": 0.8, "numeric": 0.20},
        sparse_threshold=1.0,
    )
    linear = make_pipeline(
        feature_transform, LogisticRegression(solver="liblinear", C=5, random_state=SEED),
    )
    linear.fit(x, y, logisticregression__sample_weight=weights)

    tree = CatBoostClassifier(
        iterations=600, depth=6, learning_rate=0.07, random_seed=SEED,
        thread_count=min(8, os.cpu_count() or 1), cat_features=CATEGORIES,
        verbose=False, allow_writing_files=False,
    )
    tree.fit(x[tabular], y, sample_weight=weights)
    return linear, tree, tabular


def model_scores(models, candidates):
    linear, tree, tabular = models
    return {
        "TF-IDF + логрег": linear.predict_proba(candidates)[:, 1],
        "CatBoost": tree.predict_proba(candidates[tabular])[:, 1],
    }


def best_candidate(candidates, scores, dialogues):
    best = (
        candidates[META_COLUMNS + ["amount_log"]].assign(score=scores)
        .sort_values(["score", "amount_log"], ascending=False, kind="stable")
        .drop_duplicates("row_id").set_index("row_id").reindex(dialogues.index)
    )
    best["vertical"] = dialogues["vertical"]
    return best


def decode(best, thresholds):
    cutoffs = best["vertical"].map(thresholds)
    predicted = best["score"].ge(cutoffs)
    return best["surface"].where(predicted, NONE)


def calibrate(best, dialogues):
    """Optimize exact-match F1 on an internal train fold, shrinking small verticals."""
    curve = pd.DataFrame({
        cutoff: compute_metric(dialogues, decode(best, dict.fromkeys(VERTICALS, cutoff)))["F1"]
        for cutoff in THRESHOLDS
    })
    global_cutoff = float(curve.mean().idxmax())
    counts = dialogues.loc[dialogues["target"].ne(NONE), "vertical"].value_counts()
    # Regularize vertical-specific threshold selection using the pooled threshold.
    thresholds = {}
    for vertical in VERTICALS:
        shrinkage = 60 / (60 + counts.get(vertical, 0))
        objective = curve.loc[vertical] - 0.15 * shrinkage * abs(THRESHOLDS - global_cutoff)
        thresholds[vertical] = float(objective.idxmax())
    return thresholds, global_cutoff


def choose_models(scores, candidates, calibration):
    linear, tree = scores.values()
    mixtures = [
        ("TF-IDF + логрег", 1.0),
        ("CatBoost", 0.0),
        ("Ансамбль", None),
    ]
    configurations = {}
    for name, fixed_weight in mixtures:
        weights = (0.25, 0.50, 0.75) if fixed_weight is None else (fixed_weight,)
        options = []
        for weight in weights:
            best = best_candidate(candidates, weight * linear + (1 - weight) * tree, calibration)
            thresholds, global_cutoff = calibrate(best, calibration)
            score = compute_metric(calibration, decode(best, thresholds))["F1"].mean()
            options.append({
                "linear_weight": weight, "thresholds": thresholds,
                "global_cutoff": global_cutoff, "calibration_f1": score,
            })
        configurations[name] = max(options, key=lambda option: option["calibration_f1"])
    return configurations


def predict_configuration(scores, candidates, dialogues, config):
    linear, tree = scores.values()
    weight = config["linear_weight"]
    best = best_candidate(candidates, weight * linear + (1 - weight) * tree, dialogues)
    return decode(best, config["thresholds"]), best


def write_submission(path, test, prediction):
    if not test["chat_id"].is_unique or not prediction.index.equals(test.index):
        raise ValueError("Submission rows must align one-to-one with the test file")
    for value, messages in zip(prediction, test["messages"]):
        if not isinstance(value, str) or not value or value != value.strip() or value.endswith("?"):
            raise ValueError(f"Invalid price format: {value!r}")
        if value != NONE and not any(
            not message["side"] and value in message["text"] for message in messages
        ):
            raise ValueError("Predicted price is absent from the buyer's messages")
    expected = list(zip(test["chat_id"], prediction))
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["chat_id", "target_price"])
        writer.writerows(expected)
    with open(path, newline="", encoding="utf-8") as file:
        reader = csv.reader(file)
        assert next(reader) == ["chat_id", "target_price"]
        assert list(map(tuple, reader)) == expected


def error_breakdown(dialogues, candidates, predicted, best):
    has_target = dialogues["target"].ne(NONE)
    exact_candidate = dialogues_with_exact_candidate(candidates, dialogues)
    target_in_buyer = np.array([
        price != NONE and any(not m["side"] and price in m["text"] for m in messages)
        for price, messages in zip(dialogues["target"], dialogues["messages"])
    ])
    has_prediction = predicted.ne(NONE)
    wrong = predicted.ne(dialogues["target"])
    same_boundary_area = []
    for row_id, row in best.iterrows():
        target = dialogues.at[row_id, "target"]
        if pd.isna(row["message_index"]) or target == NONE or predicted.at[row_id] == NONE:
            same_boundary_area.append(False)
            continue
        text = dialogues.at[row_id, "messages"][int(row["message_index"])]["text"]
        span_start, span_end = int(row["start"]), int(row["end"])
        nearby = text.find(target, max(0, span_start - len(target) + 1), span_end + len(target) - 1)
        same_boundary_area.append(nearby != -1 and nearby < span_end and nearby + len(target) > span_start)

    reasons = np.select(
        [
            wrong & ~has_target,
            wrong & has_target & ~target_in_buyer,
            wrong & has_target & ~exact_candidate,
            wrong & has_target & ~has_prediction,
            wrong & np.array(same_boundary_area),
            wrong,
        ],
        [
            "Лишняя цена",
            "Эталона нет у покупателя",
            "Эталон вне кандидатов",
            "Кандидат ниже порога",
            "Другие границы фрагмента",
            "Выбрана другая сумма",
        ],
        default="Верно",
    )
    return pd.Series(reasons, index=dialogues.index, name="тип ошибки")
