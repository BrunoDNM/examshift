"""Registry and factory for all ExamShift models."""

from typing import Dict, Any, Type, List
from src.models.base import BaseExamModel
from src.models.statistical import MeanPredictor, RidgeModel, ElasticNetModel
from src.models.tree_models import (
    RandomForestModel,
    HistGradientBoostingModel,
    LightGBMModel,
    XGBoostModel,
)
from src.models.neural import TabularMLPModel

MODEL_REGISTRY: Dict[str, Type[BaseExamModel]] = {
    "mean": MeanPredictor,
    "ridge": RidgeModel,
    "elastic_net": ElasticNetModel,
    "random_forest": RandomForestModel,
    "hist_gb": HistGradientBoostingModel,
    "lightgbm": LightGBMModel,
    "xgboost": XGBoostModel,
    "tabular_mlp": TabularMLPModel,
}


def get_model(name: str, **kwargs) -> BaseExamModel:
    """Instantiates a model from the registry by its identifier."""
    key = name.lower()
    if key not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{name}'. Available models: {list(MODEL_REGISTRY.keys())}"
        )
    return MODEL_REGISTRY[key](**kwargs)


def list_available_models() -> List[str]:
    """Returns list of registered model keys."""
    return list(MODEL_REGISTRY.keys())
