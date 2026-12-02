"""Source-only hyperparameter tuning for ExamShift models.

Model selection uses a held-out split of the training years only. The target
year is never touched. A deterministic grid backend is the default; Optuna is
optional and, when enabled, uses the same source-validation objective.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.metrics import mean_absolute_error

from src.models.registry import get_model
from src.utils.logger import get_logger

logger = get_logger("tuning")

SEARCH_SPACES: Dict[str, List[Dict[str, Any]]] = {
    "mean": [{}],
    "ridge": [{"alpha": value} for value in (0.1, 1.0, 10.0, 100.0)],
    "elastic_net": [
        {"alpha": alpha, "l1_ratio": ratio}
        for alpha in (0.001, 0.01, 0.1)
        for ratio in (0.2, 0.5, 0.8)
    ],
    "random_forest": [
        {"n_estimators": 120, "max_depth": 10},
        {"n_estimators": 200, "max_depth": 14},
        {"n_estimators": 200, "max_depth": None},
    ],
    "hist_gb": [
        {"max_iter": 120, "max_depth": 6, "learning_rate": 0.08},
        {"max_iter": 200, "max_depth": 8, "learning_rate": 0.06},
        {"max_iter": 200, "max_depth": 10, "learning_rate": 0.04},
    ],
    "lightgbm": [
        {"n_estimators": 150, "learning_rate": 0.05, "num_leaves": 31},
        {"n_estimators": 250, "learning_rate": 0.04, "num_leaves": 31},
        {"n_estimators": 250, "learning_rate": 0.05, "num_leaves": 63},
    ],
    "xgboost": [
        {"n_estimators": 150, "learning_rate": 0.05, "max_depth": 4},
        {"n_estimators": 250, "learning_rate": 0.04, "max_depth": 5},
        {"n_estimators": 250, "learning_rate": 0.04, "max_depth": 7},
    ],
    "tabular_mlp": [
        {"hidden_dims": [64, 32], "dropout": 0.1, "lr": 0.001, "epochs": 15},
        {"hidden_dims": [128, 64], "dropout": 0.15, "lr": 0.001, "epochs": 15},
        {"hidden_dims": [128, 64], "dropout": 0.2, "lr": 0.0005, "epochs": 20},
    ],
}


def _fit_score(
    name: str,
    params: Dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    seed: int,
) -> tuple[float, float]:
    model = get_model(name, seed=seed, **params)
    start = time.perf_counter()
    model.fit(X_train, y_train)
    predictions = model.predict(X_val)
    score = float(mean_absolute_error(y_val, predictions))
    return score, time.perf_counter() - start


def tune_model(
    name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    seed: int = 42,
    backend: str = "grid",
    max_trials: int = 4,
    timeout_sec: float = 180.0,
) -> Dict[str, Any]:
    """Tune one model on source validation and return the best parameter set.

    The returned dictionary is JSON-serializable and includes every tried
    candidate, its validation MAE, and its fit time. The caller must refit the
    selected configuration on the full source training set.
    """
    if name not in SEARCH_SPACES:
        raise ValueError(f"No tuning space registered for model '{name}'.")
    space = SEARCH_SPACES[name]
    if backend not in {"grid", "optuna"}:
        raise ValueError("backend must be 'grid' or 'optuna'.")

    started = time.perf_counter()
    trials: List[Dict[str, Any]] = []

    if backend == "optuna":
        try:
            import optuna

            optuna.logging.set_verbosity(optuna.logging.WARNING)

            def objective(trial: "optuna.Trial") -> float:
                params: Dict[str, Any] = {}
                if name == "ridge":
                    params["alpha"] = trial.suggest_float("alpha", 0.01, 200.0, log=True)
                elif name == "elastic_net":
                    params["alpha"] = trial.suggest_float("alpha", 1e-4, 1.0, log=True)
                    params["l1_ratio"] = trial.suggest_float("l1_ratio", 0.05, 0.95)
                elif name == "random_forest":
                    params["n_estimators"] = trial.suggest_int("n_estimators", 80, 250, step=20)
                    params["max_depth"] = trial.suggest_int("max_depth", 6, 20)
                elif name == "hist_gb":
                    params["max_iter"] = trial.suggest_int("max_iter", 80, 250, step=20)
                    params["max_depth"] = trial.suggest_int("max_depth", 4, 12)
                    params["learning_rate"] = trial.suggest_float("learning_rate", 0.02, 0.12, log=True)
                elif name in {"lightgbm", "xgboost"}:
                    params["n_estimators"] = trial.suggest_int("n_estimators", 80, 300, step=20)
                    params["learning_rate"] = trial.suggest_float("learning_rate", 0.02, 0.12, log=True)
                    if name == "lightgbm":
                        params["num_leaves"] = trial.suggest_int("num_leaves", 15, 63, step=8)
                    else:
                        params["max_depth"] = trial.suggest_int("max_depth", 3, 10)
                elif name == "tabular_mlp":
                    width = trial.suggest_categorical("width", ["64x32", "128x64", "256x128"])
                    params["hidden_dims"] = [int(part) for part in width.split("x")]
                    params["dropout"] = trial.suggest_float("dropout", 0.05, 0.3)
                    params["lr"] = trial.suggest_float("lr", 1e-4, 3e-3, log=True)
                    params["epochs"] = trial.suggest_int("epochs", 15, 40, step=5)
                score, elapsed = _fit_score(name, params, X_train, y_train, X_val, y_val, seed)
                trials.append({"params": params, "val_mae": round(score, 4), "fit_sec": round(elapsed, 3)})
                return score

            study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
            study.optimize(objective, n_trials=max_trials, timeout=timeout_sec, show_progress_bar=False)
            best_params = {key: value for key, value in study.best_params.items()}
            if name == "tabular_mlp" and "width" in best_params:
                width = best_params.pop("width")
                best_params["hidden_dims"] = [int(part) for part in width.split("x")]
            best_score = float(study.best_value)
        except ImportError:
            logger.warning("Optuna requested but not installed; falling back to deterministic grid.")
            backend = "grid"

    if backend == "grid":
        # The spaces above are already dictionaries; iterate directly and cap.
        for params in space[: max(1, int(max_trials))]:
            score, elapsed = _fit_score(name, params, X_train, y_train, X_val, y_val, seed)
            trials.append({"params": params, "val_mae": round(score, 4), "fit_sec": round(elapsed, 3)})
            logger.info("Tuning %s: %s -> val MAE %.3f (%.1fs)", name, params, score, elapsed)
        best = min(trials, key=lambda item: item["val_mae"])
        best_params = dict(best["params"])
        best_score = float(best["val_mae"])

    if not trials:
        raise RuntimeError(f"Tuning produced no trials for {name}.")
    return {
        "model": name,
        "backend": backend,
        "best_params": best_params,
        "best_val_mae": round(best_score, 4),
        "n_trials": len(trials),
        "elapsed_sec": round(time.perf_counter() - started, 3),
        "trials": trials,
    }
