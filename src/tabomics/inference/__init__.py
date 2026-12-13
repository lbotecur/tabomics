# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 IODA group (Universidad Rey Juan Carlos)
"""Using a model on a table: classification, regression, embeddings, feature importance and row attention."""

from tabomics.inference.classifier import Classifier
from tabomics.inference.embeddings import (
    leave_one_out_row_attention,
    out_of_fold_embeddings,
    out_of_fold_feature_importance,
)
from tabomics.inference.preprocessing import FeaturePreprocessor
from tabomics.inference.regressor import Regressor

__all__ = [
    "Classifier",
    "FeaturePreprocessor",
    "Regressor",
    "leave_one_out_row_attention",
    "out_of_fold_embeddings",
    "out_of_fold_feature_importance",
]
