"""Reproduce the selected submission using only its constituent models."""

from decisions import threshold_curve
from dialogue_experiment import (
    SPLITS, baseline_candidate_scores, blend_tops, compare_options, positional_scores, qa_tops,
    recover_agreed_services_prices,
)
from dialogue_qa import run_windows
from experiments import run_classic
from large_roberta import run_large
from pretrained import run_pretrained
from realty_expansion import evaluate_expansion
from services_qlora import evaluate_qlora
from services_roberta import run_services_roberta
from services_rubert import evaluate_rubert


def run_final(data, candidates, *, recover_services=True):
    classic = run_classic(data, candidates)
    base = run_pretrained(data, candidates, variant="base")
    large = run_large(data, candidates)
    services = run_services_roberta(data, candidates)
    _, _, baseline = baseline_candidate_scores(data, candidates, classic, base, large, services)
    windows = positional_scores(run_windows(data, candidates), classic)
    frames = {"oof": classic["candidates"], "val": candidates["val"], "test": candidates["test"]}
    dialogues = {"oof": classic["dialogues"], "val": data["val"], "test": data["test"]}
    folds = classic["fold"]

    blends = blend_tops(frames, dialogues, baseline, windows)
    first_pass, weight, thresholds = compare_options(blends, dialogues, folds)
    main_scores = {split: (1 - weight) * baseline[split] + weight * windows[split] for split in SPLITS}
    realty, realty_audit, realty_cutoffs = evaluate_expansion(dialogues, frames, main_scores, first_pass, folds)

    result = {
        "first_pass": first_pass,
        "realty": realty,
        "predictions": realty,
        "weight": weight,
        "thresholds": thresholds,
        "curve": threshold_curve(blends[weight]["oof"], dialogues["oof"]),
        "realty_audit": realty_audit,
        "realty_cutoffs": realty_cutoffs,
    }
    if not recover_services:
        return result

    qa = qa_tops(run_windows(data, candidates, qa=True), dialogues)
    rubert, _ = evaluate_rubert(dialogues, frames, main_scores, qa, realty, folds)
    qlora, _ = evaluate_qlora(dialogues, frames, main_scores, qa, realty, folds)
    final, services_audit = recover_agreed_services_prices(dialogues, realty, qlora, rubert, folds)
    return {
        **result,
        "qa": qa,
        "candidate_scores": main_scores,
        "rubert": rubert,
        "qlora": qlora,
        "predictions": final,
        "services_audit": services_audit,
    }
