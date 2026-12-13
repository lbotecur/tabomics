# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 IODA group (Universidad Rey Juan Carlos)
"""Embeddings, feature importance and row attention of the training rows, comparable with those of test rows."""

from __future__ import annotations

import warnings

import numpy as np
from sklearn.model_selection import KFold, StratifiedKFold

from tabomics.inference.base import TabOmicsEstimator
from tabomics.inference.classifier import Classifier


def _rows(data, index: np.ndarray):
    """Selects rows keeping the container type (.iloc for pandas, so each column keeps its dtype)."""
    return data.iloc[index] if hasattr(data, "iloc") else np.asarray(data)[index]


def _out_of_fold(estimator: TabOmicsEstimator, X_train, y_train, n_folds, shuffle, random_state, score) -> np.ndarray:
    """Runs `score(estimator, X_query)` on every fold of the training rows, fitted on the other folds.

    Classifiers split with stratification. The pieces are put back in the order of X_train, and the estimator is
    fitted on all the training rows at the end.
    """
    if n_folds < 2:
        raise ValueError("n_folds must be at least 2.")
    seed = random_state if shuffle else None
    if isinstance(estimator, Classifier):
        splits = StratifiedKFold(n_folds, shuffle=shuffle, random_state=seed).split(np.zeros(len(y_train)), y_train)
    else:
        splits = KFold(n_folds, shuffle=shuffle, random_state=seed).split(np.zeros(len(y_train)))
    pieces, positions = [], []
    for context, query in splits:
        estimator.fit(_rows(X_train, context), _rows(y_train, context))
        pieces.append(score(estimator, _rows(X_train, query)))
        positions.append(query)
    result = np.concatenate(pieces)[np.argsort(np.concatenate(positions))]
    estimator.fit(X_train, y_train)
    return result


def out_of_fold_embeddings(
    estimator: TabOmicsEstimator,
    X_train,
    y_train,
    n_folds: int = 10,
    shuffle: bool = False,
    random_state: int | None = None,
    reduce: str = "mean",
) -> np.ndarray:
    """Embeds every training row as a test row, out of fold (Ye et al., 2025).

    A training row embedded directly is seen with its own label, unlike a test row. Here the training rows are
    split into folds, and each fold is embedded as test rows with the other folds as context. Classifiers split
    with stratification. The estimator is fitted on all the training rows at the end, ready to use.

    Args:
        estimator: A Classifier or Regressor.
        X_train: Training rows (array or DataFrame).
        y_train: Their targets.
        n_folds: Number of folds, at least 2.
        shuffle: Shuffle the rows before splitting.
        random_state: Seed of the shuffle.
        reduce: With several members, "mean" averages them and "concat" puts them side by side (see embeddings).

    Returns:
        Shape (training rows, embedding size), or (training rows, n_estimators x embedding size) with "concat", in
        the order of X_train.
    """
    if reduce not in ("mean", "concat"):
        raise ValueError(f"reduce must be 'mean' or 'concat', got {reduce!r}")
    return _out_of_fold(
        estimator, X_train, y_train, n_folds, shuffle, random_state, lambda est, X: est.embeddings(X, reduce=reduce)
    )


def out_of_fold_feature_importance(
    estimator: TabOmicsEstimator,
    X_train,
    y_train,
    n_folds: int = 10,
    shuffle: bool = False,
    random_state: int | None = None,
    per_row: bool = False,
) -> np.ndarray:
    """Feature importance of every training row as a test row, out of fold.

    As in out_of_fold_embeddings, the training rows are split into folds, stratified for classifiers, and each fold
    is scored by feature_importance as test rows with the other folds as context. The estimator is fitted on all the
    training rows at the end, ready to use.

    A column constant in the context of a fold is dropped by its preprocessing and scores NaN for the rows of that
    fold. The mean over the rows ignores those values, and a column stays NaN only if it is constant in every fold.

    Args:
        estimator: A Classifier or Regressor.
        X_train: Training rows (array or DataFrame).
        y_train: Their targets.
        n_folds: Number of folds, at least 2.
        shuffle: Shuffle the rows before splitting.
        random_state: Seed of the shuffle.
        per_row: One score per training row instead of their mean.

    Returns:
        One score per original column, shape (n_features_in_,), the mean over the training rows; with per_row,
        shape (training rows, n_features_in_), in the order of X_train.
    """
    scores = _out_of_fold(
        estimator, X_train, y_train, n_folds, shuffle, random_state,
        lambda est, X: est.feature_importance(X, per_row=True),
    )  # fmt: skip
    if per_row:
        return scores
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # "Mean of empty slice": a column constant in every fold
        return np.nanmean(scores, axis=0)


def leave_one_out_row_attention(
    estimator: TabOmicsEstimator,
    X_train,
    y_train,
    column: str = "label",
    per_block: bool = False,
    return_proba: bool = False,
):
    """Attention of every training row to every other one, each row predicted with all the others as context.

    Row i is the test row of a forward pass whose context is every other row; its attention to them (see
    row_attention) is row i of the result, and the diagonal is NaN. A row's weights sum to 1 (per block) over the
    other rows. One forward pass per row; the estimator is fitted on all the rows at the end, ready to use.

    Args:
        estimator: A Classifier or Regressor.
        X_train: Rows (array or DataFrame).
        y_train: Their targets.
        column: "label" or "features" (see row_attention).
        per_block: One matrix per block instead of their mean.
        return_proba: Classifier only: also return each row's predicted probabilities from the same context
            (leave-one-out predictions), shape (rows, classes), columns in the order of the fitted classes_.

    Returns:
        Shape (rows, rows), or (blocks, rows, rows) with per_block, in the order of X_train; with return_proba,
        the pair (attention, probabilities).
    """
    if return_proba and not isinstance(estimator, Classifier):
        raise ValueError("return_proba needs a Classifier")
    n = len(y_train)
    labels = np.unique(np.asarray(y_train))
    attention, proba = None, np.full((n, len(labels)), np.nan)
    for i in range(n):
        context = np.delete(np.arange(n), i)
        estimator.fit(_rows(X_train, context), _rows(y_train, context))
        query = _rows(X_train, np.array([i]))
        weights = estimator.row_attention(query, column=column, per_block=True)[:, 0]  # (blocks, n - 1)
        if attention is None:
            attention = np.full((weights.shape[0], n, n), np.nan)
        attention[:, i, context] = weights
        if return_proba:
            p = estimator.predict_proba(query)[0]
            proba[i, np.searchsorted(labels, estimator.classes_)] = p  # a class absent from the context stays NaN
    estimator.fit(X_train, y_train)
    attention = attention if per_block else attention.mean(axis=0)
    return (attention, proba) if return_proba else attention
