"""Leakage-safe preprocessing fitted strictly on training data."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.harmonization.schema import assert_no_data_leakage, assert_valid_predictors
from src.utils.constants import (
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
    PREDICTOR_FEATURES,
    PRIMARY_TARGET,
)
from src.utils.logger import get_logger

logger = get_logger("preprocessor")


def _clean_categorical(series: pd.Series) -> pd.Series:
    """Convert a categorical series to strings with a single Unknown token."""
    cleaned = series.astype("object").where(series.notna(), "Unknown")
    cleaned = cleaned.astype(str).str.strip()
    cleaned = cleaned.replace({"": "Unknown", "nan": "Unknown", "None": "Unknown", "NONE": "Unknown"})
    return cleaned


class ENEMPreprocessor(BaseEstimator, TransformerMixin):
    """Fitted on training split only; handles encoding, imputation, scaling.

    Parameters
    ----------
    encode_strategy:
        ``ordinal`` for tree models, ``onehot`` for linear/neural models.
    scale_numeric:
        Standardize numeric columns after median imputation.
    exclude_features:
        Optional columns to drop from the predictor set (e.g. state identifiers
        in a leave-one-region-out protocol).
    """

    def __init__(
        self,
        target_col: str = PRIMARY_TARGET,
        encode_strategy: str = "ordinal",
        scale_numeric: bool = False,
        exclude_features: Optional[List[str]] = None,
    ) -> None:
        self.target_col = target_col
        self.encode_strategy = encode_strategy
        self.scale_numeric = scale_numeric
        self.exclude_features = list(exclude_features or [])

        self.fitted_ = False
        self.num_cols_: List[str] = []
        self.cat_cols_: List[str] = []
        self.feature_columns_: List[str] = []
        self.num_imputer_: Optional[SimpleImputer] = None
        self.scaler_: Optional[StandardScaler] = None
        self.onehot_encoder_: Optional[OneHotEncoder] = None
        self.ordinal_mappings_: Dict[str, Dict[str, int]] = {}
        self.feature_names_out_: List[str] = []

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "ENEMPreprocessor":
        """Fit imputers, encoders, and scalers strictly on training data."""
        available = [column for column in PREDICTOR_FEATURES if column in X.columns]
        self.feature_columns_ = [column for column in available if column not in self.exclude_features]
        if not self.feature_columns_:
            raise ValueError("No predictor columns available after exclusion.")

        assert_no_data_leakage(self.feature_columns_)
        assert_valid_predictors(self.feature_columns_)

        self.num_cols_ = [column for column in NUMERICAL_FEATURES if column in self.feature_columns_]
        self.cat_cols_ = [column for column in CATEGORICAL_FEATURES if column in self.feature_columns_]

        logger.info(
            "Fitting preprocessor (%s): %d numeric, %d categorical, %d excluded.",
            self.encode_strategy, len(self.num_cols_), len(self.cat_cols_), len(self.exclude_features),
        )

        if self.num_cols_:
            self.num_imputer_ = SimpleImputer(strategy="median")
            num_data = self.num_imputer_.fit_transform(X[self.num_cols_])
            if self.scale_numeric:
                self.scaler_ = StandardScaler()
                self.scaler_.fit(num_data)

        if self.cat_cols_:
            if self.encode_strategy == "onehot":
                self.onehot_encoder_ = OneHotEncoder(
                    sparse_output=False,
                    handle_unknown="ignore",
                    drop=None,
                )
                cat_filled = pd.DataFrame(
                    {column: _clean_categorical(X[column]) for column in self.cat_cols_},
                    index=X.index,
                )
                self.onehot_encoder_.fit(cat_filled)
                ohe_cols = self.onehot_encoder_.get_feature_names_out(self.cat_cols_).tolist()
                self.feature_names_out_ = self.num_cols_ + ohe_cols
            else:
                self.ordinal_mappings_ = {}
                for column in self.cat_cols_:
                    values = sorted(_clean_categorical(X[column]).unique())
                    mapping = {value: index + 1 for index, value in enumerate(values)}
                    mapping["Unknown"] = 0
                    self.ordinal_mappings_[column] = mapping
                self.feature_names_out_ = self.num_cols_ + self.cat_cols_
        else:
            self.feature_names_out_ = list(self.num_cols_)

        self.n_features_in_ = len(self.feature_columns_)
        self.fitted_ = True
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Transform features using only training-fitted parameters."""
        if not self.fitted_:
            raise ValueError("ENEMPreprocessor must be fitted before calling transform!")

        missing = [column for column in self.feature_columns_ if column not in X.columns]
        if missing:
            raise ValueError(
                "Input is missing fitted predictor columns: "
                f"{missing}. The schema may be incompatible with the training edition."
            )
        assert_no_data_leakage(self.feature_columns_)

        parts: List[np.ndarray] = []
        if self.num_cols_:
            num_data = self.num_imputer_.transform(X[self.num_cols_])
            if self.scale_numeric and self.scaler_ is not None:
                num_data = self.scaler_.transform(num_data)
            parts.append(np.asarray(num_data, dtype=np.float32))

        if self.cat_cols_:
            if self.encode_strategy == "onehot":
                cat_filled = pd.DataFrame(
                    {column: _clean_categorical(X[column]) for column in self.cat_cols_},
                    index=X.index,
                )
                parts.append(np.asarray(self.onehot_encoder_.transform(cat_filled), dtype=np.float32))
            else:
                cat_arrays = []
                for column in self.cat_cols_:
                    mapping = self.ordinal_mappings_.get(column, {})
                    encoded = _clean_categorical(X[column]).map(mapping).fillna(0).to_numpy()
                    cat_arrays.append(encoded.reshape(-1, 1))
                parts.append(np.hstack(cat_arrays).astype(np.float32))

        if not parts:
            raise ValueError("No features available to transform!")
        return np.hstack(parts).astype(np.float32, copy=False)

    def get_feature_names(self) -> List[str]:
        return list(self.feature_names_out_)
