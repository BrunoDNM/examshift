"""Statistical Baseline Models: Mean Predictor, Ridge, and Elastic Net."""

import time
from typing import Dict, Any, Optional
import numpy as np
from sklearn.linear_model import Ridge, ElasticNet
from src.models.base import BaseExamModel


class MeanPredictor(BaseExamModel):
    """Trivial baseline predicting the empirical mean of the training target."""

    def __init__(self, seed: int = 42):
        super().__init__(name="MeanPredictor", seed=seed)
        self.mean_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MeanPredictor":
        t0 = time.time()
        self.mean_ = float(np.mean(y))
        self.train_time_sec = time.time() - t0
        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        t0 = time.time()
        preds = np.full(shape=(X.shape[0],), fill_value=self.mean_, dtype=float)
        self.inference_time_sec = time.time() - t0
        return preds


class RidgeModel(BaseExamModel):
    """L2 Regularized Linear Regression."""

    def __init__(self, alpha: float = 1.0, seed: int = 42):
        super().__init__(name="Ridge", seed=seed)
        self.alpha = alpha
        self.model = Ridge(alpha=alpha, random_state=seed)
        self.params = {"alpha": alpha}

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RidgeModel":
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


class ElasticNetModel(BaseExamModel):
    """Elastic Net Regression (L1 + L2 Regularization)."""

    def __init__(self, alpha: float = 0.1, l1_ratio: float = 0.5, seed: int = 42):
        super().__init__(name="ElasticNet", seed=seed)
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.model = ElasticNet(
            alpha=alpha, l1_ratio=l1_ratio, random_state=seed,
            max_iter=5000, tol=1e-3, selection="cyclic",
        )
        self.params = {"alpha": alpha, "l1_ratio": l1_ratio}

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ElasticNetModel":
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
