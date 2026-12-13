# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 IODA group (Universidad Rey Juan Carlos)
"""TabOmics: a tabular foundation model for wide omics data.

A small transformer, pretrained on synthetic tables, that classifies a new table in context (one forward pass on
its training and test rows, no gradient steps), and gives sample embeddings, feature importance and row
attention on the way.
"""

__version__ = "0.4.1"

from tabomics.inference import (  # noqa: E402
    Classifier,
    Regressor,
    leave_one_out_row_attention,
    out_of_fold_embeddings,
    out_of_fold_feature_importance,
)

__all__ = [
    "Classifier",
    "Regressor",
    "__version__",
    "leave_one_out_row_attention",
    "out_of_fold_embeddings",
    "out_of_fold_feature_importance",
]
