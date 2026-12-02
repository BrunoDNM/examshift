"""Base model interface for all ExamShift models."""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, Tuple
import time
import numpy as np


class BaseExamModel(ABC):
    """Abstract interface guaranteeing unified fit, predict, and metadata logging."""

    def __init__(self, name: str, seed: int = 42):
        self.name = name
        self.seed = seed
        self.is_fitted: bool = False
        self.train_time_sec: float = 0.0
        self.inference_time_sec: float = 0.0
        self.params: Dict[str, Any] = {}

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> "BaseExamModel":
        """Fits model on training features and target."""
        pass

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Generates point predictions."""
        pass

    def predict_interval(
        self, X: np.ndarray, alpha: float = 0.10
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Default heuristic interval: +/- 1.645 * residual std (subclasses override with Conformal Prediction)."""
        preds = self.predict(X)
        margin = 1.645 * 75.0  # nominal ENEM std heuristic
        return preds - margin, preds + margin

    def get_metadata(self) -> Dict[str, Any]:
        """Returns runtime and configuration metadata."""
        return {
            "name": self.name,
            "seed": self.seed,
            "is_fitted": self.is_fitted,
            "train_time_sec": round(self.train_time_sec, 4),
            "inference_time_sec": round(self.inference_time_sec, 4),
            "params": self.params,
        }
