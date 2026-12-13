"""Extend Realty price boundaries and calibrate acceptance on train folds."""

import re

import numpy as np
import pandas as pd

from decisions import GRID
from pipeline import NONE
from price_spans import H, NUM, extract_spans


REALTY_EXPANSION = "Realty · составные цены и аренда"
MILLION = re.compile(r"(?:миллион(?:ов|а)?|млн\.?|мильон(?:ов|а)?|лям(?:ов|а)?)$", re.I)
REMAINDER = re.compile(rf"{H}+{NUM.pattern}")
PERIOD = rf"(?:{H}*/{H}*|{H}+(?:(?:в|за){H}+)?)(?:месяц(?:а|ев)?|мес\.?|ежемесячно|ежемесячн(?:ый|ая))(?!\w)"
UTILITIES = rf"(?:{H}*\+{H}*|\.?{H}*(?:с|плюс){H}+)(?:к\.?{H}*у\.?|жку|коммунал\w*)(?!\w)"
RENT_TAIL = re.compile(rf"(?:{PERIOD}(?:{UTILITIES})?|{UTILITIES}(?:{PERIOD})?)", re.I)
FORMATS = ("Миллионы", "Аренда")


def new_spans(text, anchors):
    """Yield the original offsets, format and the source candidate starts."""
    endings = {}
    for row in anchors:
        endings.setdefault(row.start, set()).add(row.end)
    for start, ends in endings.items():
        for end in sorted(ends):
            anchor = text[start:end]
            if re.fullmatch(r"тыс\.?", anchor, re.I):
                continue
            rent = RENT_TAIL.match(text, end)
            if rent:
                # Preserve dots in abbreviations and also consider sentence punctuation.
                rent_end = rent.end()
                yield start, rent_end, FORMATS[1], end
                if text[rent_end - 1] == ".":
                    yield start, rent_end - 1, FORMATS[1], end
            if not MILLION.search(anchor):
                continue
            tail = REMAINDER.match(text, end)
            if not tail:
                continue
            number_start = tail.start() + len(tail.group()) - len(tail.group().lstrip())
            for span in extract_spans(text[number_start:]):
                if span.start == 0:
                    yield start, number_start + span.end, FORMATS[0], end


def proposals(dialogues, candidates, scores, incumbent):
    rows = []
    pool = candidates.loc[candidates["vertical"].eq("Realty")].copy()
    pool["score"] = scores[candidates["vertical"].eq("Realty").to_numpy()]
    for (row_id, turn), group in pool.groupby(["row_id", "message_index"], sort=False):
        anchors = list(group.itertuples(index=False))
        existing = {(row.start, row.end): row for row in anchors}
        message = dialogues.at[row_id, "messages"][turn]["text"]
        for start, end, kind, anchor_end in new_spans(message, anchors):
            if (start, end) in existing:
                continue
            source = existing[(start, anchor_end)]
            current = incumbent.at[row_id]
            eligible = current == NONE or any(
                row.surface == current and start <= row.start and row.end <= end for row in anchors
            )
            # Keep all generated strings for coverage. Only local extensions may replace a prediction.
            rows.append((row_id, message[start:end], kind, source.score, eligible))
    return pd.DataFrame(rows, columns=["row_id", "surface", "kind", "score", "eligible"])


def top_proposals(rows):
    ranked = rows.loc[rows["eligible"].astype(bool)].assign(length=lambda x: x["surface"].str.len())
    return {
        kind: ranked.loc[ranked["kind"].eq(kind)]
        .sort_values(["score", "length"], ascending=False, kind="stable")
        .drop_duplicates("row_id").set_index("row_id")
        for kind in FORMATS
    }


def apply_expansion(prediction, tops, cutoffs):
    result = prediction.copy()
    for kind in FORMATS:
        rows = tops[kind].loc[tops[kind].index.intersection(result.index)]
        accepted = rows.loc[rows["score"].ge(cutoffs[kind]), "surface"]
        result.loc[accepted.index] = accepted
    return result


def fit_cutoffs(top, baseline, target):
    prediction = baseline.copy()
    cutoffs = {}
    for kind in FORMATS:
        rows = top[kind].loc[top[kind].index.intersection(prediction.index)].sort_values("score")
        old, gold = prediction.loc[rows.index], target.loc[rows.index]
        delta_correct = rows["surface"].eq(gold).astype(int) - (old.ne(NONE) & old.eq(gold)).astype(int)
        delta_prices = old.eq(NONE).astype(int)
        thresholds = np.r_[np.inf, GRID[::-1], 0]
        pos = np.searchsorted(rows["score"], thresholds)
        correct = (prediction.ne(NONE) & prediction.eq(target)).sum() + delta_correct.sum() - np.r_[0, delta_correct.cumsum()][pos]
        denominator = prediction.ne(NONE).sum() + target.ne(NONE).sum() + delta_prices.sum() - np.r_[0, delta_prices.cumsum()][pos]
        cutoffs[kind] = float(thresholds[np.argmax(2 * correct / np.maximum(1, denominator))])
        accepted = rows.loc[rows["score"].ge(cutoffs[kind]), "surface"]
        prediction.loc[accepted.index] = accepted
    return cutoffs


def measure_changes(dialogues, candidates, proposals, before, after):
    target = dialogues["target"]
    keys = candidates.loc[candidates["surface"].eq(candidates["row_id"].map(target)), "row_id"]
    novel = proposals.loc[proposals["surface"].eq(proposals["row_id"].map(target)), "row_id"]
    changed = before.ne(after)
    return {
        "covered_before": int(keys.nunique()),
        "covered_new": int(novel[~novel.isin(keys)].nunique()),
        "recovered": int((changed & after.eq(target) & after.ne(NONE)).sum()),
        "false": int((changed & after.ne(target) & after.ne(NONE)).sum()),
        "extra_at_none": int((changed & target.eq(NONE) & after.ne(NONE)).sum()),
        "lost_exact": int((changed & before.eq(target) & before.ne(NONE)).sum()),
    }


def evaluate_expansion(dialogues, candidates, scores, incumbent, folds):
    splits = ("oof", "val", "test")
    local = {split: frame.loc[frame["vertical"].eq("Realty")] for split, frame in dialogues.items()}
    generated = {
        split: proposals(local[split], candidates[split], scores[split], incumbent[split])
        for split in splits
    }
    tops = {split: top_proposals(generated[split]) for split in splits}
    out = {split: incumbent[split].copy() for split in splits}
    train = local["oof"]
    for fold in sorted(folds.unique()):
        fit = train.loc[folds.loc[train.index].ne(fold)]
        held = train.index[folds.loc[train.index].eq(fold)]
        cutoff = fit_cutoffs(tops["oof"], incumbent["oof"].loc[fit.index], fit["target"])
        out["oof"].loc[held] = apply_expansion(incumbent["oof"].loc[held], tops["oof"], cutoff)
    cutoff = fit_cutoffs(tops["oof"], incumbent["oof"].loc[train.index], train["target"])
    for split in ("val", "test"):
        ids = local[split].index
        out[split].loc[ids] = apply_expansion(incumbent[split].loc[ids], tops[split], cutoff)
    audit = {
        split: measure_changes(local[split], candidates[split], generated[split],
                               incumbent[split].loc[local[split].index], out[split].loc[local[split].index])
        for split in ("oof", "val")
    }
    return out, audit, cutoff
