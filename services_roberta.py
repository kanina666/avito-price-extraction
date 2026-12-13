"""Fit ruRoBERTa-large using only Services dialogues in each training fold."""

import numpy as np

from experiments import input_path, prepare_data, run_cv
from large_roberta import prepare_backbone, train_fold
from services_experiment import SERVICES


def run_services_roberta(data, candidates):
    prepared = None

    def fit_and_score(train_candidates, train, evaluation, fold):
        nonlocal prepared
        if prepared is None:
            prepared = prepare_backbone(data, candidates)
        local_train = train[train["vertical"].eq(SERVICES)]
        local_candidates = train_candidates[train_candidates["vertical"].eq(SERVICES)]
        masks = {split: frame["vertical"].eq(SERVICES).to_numpy() for split, frame in evaluation.items()}
        local_evaluation = {split: frame[masks[split]] for split, frame in evaluation.items()}
        local_scores = train_fold(local_candidates, local_train, local_evaluation, fold, prepared)
        scores = {}
        for split, frame in evaluation.items():
            result = np.full(len(frame), np.nan, dtype=np.float32)
            result[masks[split]] = local_scores[split]
            scores[split] = result
        return scores

    return run_cv(
        data, candidates, "ruroberta-large-services-v1", fit_and_score,
        modules=("large_roberta.py", "pretrained.py", "services_roberta.py"),
    )


if __name__ == "__main__":
    data, candidates = prepare_data(input_path())
    run_services_roberta(data, candidates)
