"""Tree Ensemble Models: Random Forest, HistGradientBoosting, LightGBM, and XGBoost."""

import time
from typing import Dict, Any, Optional
import numpy as np
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
import lightgbm as lgb
import xgboost as xgb
from src.models.base import BaseExamModel


class RandomForestModel(BaseExamModel):
    """Random Forest Regressor."""

    def __init__(self, n_estimators: int = 100, max_depth: int = 12, seed: int = 42):
        super().__init__(name="RandomForest", seed=seed)
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=seed,
            n_jobs=-1
        )
        self.params = {"n_estimators": n_estimators, "max_depth": max_depth}

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RandomForestModel":
        t0 = time.time()
        self.model.fit(X, y)
        self.train_time_sec = time.time() - t0
        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        t0 = time.time()
        preds = self.model.predict(X)
        self.inference_time_sec = time.time() - t0
        return preds


class HistGradientBoostingModel(BaseExamModel):
    """Scikit-learn HistGradientBoostingRegressor (histogram-based GBDT)."""

    def __init__(self, max_iter: int = 150, max_depth: int = 8, learning_rate: float = 0.08, seed: int = 42):
        super().__init__(name="HistGradientBoosting", seed=seed)
        self.max_iter = max_iter
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.model = HistGradientBoostingRegressor(
            max_iter=max_iter,
            max_depth=max_depth,
            learning_rate=learning_rate,
            random_state=seed
        )
        self.params = {
            "max_iter": max_iter,
            "max_depth": max_depth,
            "learning_rate": learning_rate,
        }

    def fit(self, X: np.ndarray, y: np.ndarray) -> "HistGradientBoostingModel":
        t0 = time.time()
        self.model.fit(X, y)
        self.train_time_sec = time.time() - t0
        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        t0 = time.time()
        preds = self.model.predict(X)
        self.inference_time_sec = time.time() - t0
        return preds


class LightGBMModel(BaseExamModel):
    """LightGBM Regressor."""

    def __init__(
        self,
        n_estimators: int = 150,
        learning_rate: float = 0.05,
        num_leaves: int = 31,
        seed: int = 42
    ):
        super().__init__(name="LightGBM", seed=seed)
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.model = lgb.LGBMRegressor(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            num_leaves=num_leaves,
            random_state=seed,
            n_jobs=-1,
            verbosity=-1
        )
        self.params = {
            "n_estimators": n_estimators,
            "learning_rate": learning_rate,
            "num_leaves": num_leaves,
        }

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LightGBMModel":
        t0 = time.time()
        self.model.fit(X, y)
        self.train_time_sec = time.time() - t0
        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        t0 = time.time()
        preds = self.model.predict(X)
        self.inference_time_sec = time.time() - t0
        return preds


class XGBoostModel(BaseExamModel):
    """XGBoost Regressor."""

    def __init__(
        self,
        n_estimators: int = 150,
        learning_rate: float = 0.05,
        max_depth: int = 6,
        seed: int = 42
    ):
        super().__init__(name="XGBoost", seed=seed)
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.model = xgb.XGBRegressor(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            random_state=seed,
            n_jobs=-1,
            verbosity=0
        )
        self.params = {
            "n_estimators": n_estimators,
            "learning_rate": learning_rate,
            "max_depth": max_depth,
        }

    def fit(self, X: np.ndarray, y: np.ndarray) -> "XGBoostModel":
        t0 = time.time()
        self.model.fit(X, y)
        self.train_time_sec = time.time() - t0
        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        t0 = time.time()
        preds = self.model.predict(X)
        self.inference_time_sec = time.time() - t0
        return preds
