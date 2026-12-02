"""ExamShift Adaptive Robustness Framework (EARF).

EARF is an experimental composite of existing ideas: covariate-shift density
weighting, Group-DRO, a subgroup-variance penalty, and group-aware conformal
calibration. The ablation study is designed to determine which components
actually help; the framework is not claimed to be algorithmically novel merely
because it combines them.

Two access protocols are explicit:

* ``target_access="none"``: source-only training. No target covariates.
* ``target_access="unlabeled"``: transductive adaptation using unlabeled target
  covariates to estimate density ratios. Target labels are never used.

Conformal calibration is performed on a held-out source split. Coverage on a
future year is empirical, not a finite-sample guarantee, because temporal
deployment violates exchangeability.
"""

from __future__ import annotations

import copy
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression

from src.models.base import BaseExamModel
from src.robustness.conformal import ConformalPredictor
from src.utils.logger import get_logger

logger = get_logger("earf")


class EARFNeuralCore(nn.Module):
    """Small tabular MLP backbone used by every EARF ablation condition."""

    def __init__(
        self,
        in_features: int,
        hidden_dims: Tuple[int, int] = (128, 64),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        first, second = hidden_dims
        self.net = nn.Sequential(
            nn.Linear(in_features, first),
            nn.BatchNorm1d(first),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(first, second),
            nn.BatchNorm1d(second),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(second, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class EARFRegressor(BaseExamModel):
    """ExamShift Adaptive Robustness Framework regressor."""

    VALID_MODES = {"erm", "weight_only", "dro_only", "full", "full_source_only"}
    VALID_CONFORMAL = {"marginal", "group", "weighted", "group_weighted"}

    def __init__(
        self,
        mode: str = "full",
        target_access: str = "unlabeled",
        conformal_mode: str = "marginal",
        dro_step_size: float = 0.05,
        lambda_group_var: float = 0.5,
        weight_decay: float = 1e-4,
        lr: float = 1e-3,
        epochs: int = 40,
        batch_size: int = 256,
        conformal_alpha: float = 0.10,
        internal_validation_fraction: float = 0.15,
        internal_calibration_fraction: float = 0.15,
        patience: int = 8,
        hidden_dims: Tuple[int, int] = (128, 64),
        dropout: float = 0.1,
        seed: int = 42,
    ) -> None:
        super().__init__(name=f"EARF_{mode}", seed=seed)
        if mode not in self.VALID_MODES:
            raise ValueError(f"Unknown EARF mode '{mode}'. Valid: {sorted(self.VALID_MODES)}")
        if conformal_mode not in self.VALID_CONFORMAL:
            raise ValueError(
                f"Unknown conformal mode '{conformal_mode}'. Valid: {sorted(self.VALID_CONFORMAL)}"
            )
        if target_access not in {"none", "unlabeled"}:
            raise ValueError("target_access must be 'none' or 'unlabeled'.")

        self.mode = mode
        self.target_access = target_access
        self.conformal_mode = conformal_mode
        self.dro_step_size = dro_step_size
        self.lambda_group_var = lambda_group_var
        self.weight_decay = weight_decay
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.conformal_alpha = conformal_alpha
        self.internal_validation_fraction = internal_validation_fraction
        self.internal_calibration_fraction = internal_calibration_fraction
        self.patience = patience
        self.hidden_dims = hidden_dims
        self.dropout = dropout
        self.device = torch.device("cpu")

        self.use_weights = mode in {"weight_only", "full"} and target_access == "unlabeled"
        self.use_dro = mode in {"dro_only", "full", "full_source_only"}
        self.use_group_var = mode in {"full", "full_source_only"}

        self.network: Optional[EARFNeuralCore] = None
        self.density_model: Optional[LogisticRegression] = None
        self.conformal = ConformalPredictor(alpha=conformal_alpha)
        self.group_weights_: Dict[str, float] = {}
        self.unique_groups_: List[str] = []
        self.training_history_: List[Dict[str, float]] = []
        self.best_epoch_: int = 0

        self.params = {
            "mode": mode,
            "target_access": target_access,
            "conformal_mode": conformal_mode,
            "dro_step_size": dro_step_size,
            "lambda_group_var": lambda_group_var,
            "weight_decay": weight_decay,
            "lr": lr,
            "epochs": epochs,
            "batch_size": batch_size,
            "conformal_alpha": conformal_alpha,
            "internal_validation_fraction": internal_validation_fraction,
            "internal_calibration_fraction": internal_calibration_fraction,
            "hidden_dims": list(hidden_dims),
            "dropout": dropout,
        }

    # ------------------------------------------------------------------
    # importance weighting
    # ------------------------------------------------------------------
    def _fit_density_model(self, X_source: np.ndarray, X_target: np.ndarray) -> None:
        X_combined = np.vstack([X_source, X_target]).astype(np.float32)
        y_combined = np.hstack([
            np.zeros(len(X_source), dtype=np.int8),
            np.ones(len(X_target), dtype=np.int8),
        ])
        classifier = LogisticRegression(
            max_iter=400,
            random_state=self.seed,
            class_weight="balanced",
            solver="lbfgs",
        )
        classifier.fit(X_combined, y_combined)
        self.density_model = classifier

    def _density_weights(self, X_source: np.ndarray, n_target: int) -> np.ndarray:
        if self.density_model is None:
            return np.ones(len(X_source), dtype=np.float32)
        probabilities = self.density_model.predict_proba(X_source.astype(np.float32))[:, 1]
        probabilities = np.clip(probabilities, 0.01, 0.99)
        # Bayes odds correction for the sampling ratio of the two domains.
        weights = (probabilities / (1.0 - probabilities)) * (len(X_source) / float(max(n_target, 1)))
        return np.clip(weights, 0.1, 10.0).astype(np.float32)

    def compute_importance_weights(
        self, X_source: np.ndarray, X_target: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Estimate p_target(x)/p_source(x) with a probabilistic discriminator."""
        if X_target is None or len(X_target) < 50 or not self.use_weights:
            return np.ones(len(X_source), dtype=np.float32)
        self._fit_density_model(X_source, X_target)
        return self._density_weights(X_source, len(X_target))

    # ------------------------------------------------------------------
    # fitting
    # ------------------------------------------------------------------
    def _make_group_labels(self, groups: Optional[np.ndarray], n: int) -> np.ndarray:
        if groups is None or self.mode in {"erm", "weight_only"}:
            return np.array(["all"] * n)
        return np.array([str(group) for group in groups])

    def _split_indices(self, n: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        rng = np.random.RandomState(self.seed)
        permutation = rng.permutation(n)
        n_cal = max(30, int(self.internal_calibration_fraction * n))
        n_val = max(30, int(self.internal_validation_fraction * n))
        if n_cal + n_val >= n - 10:
            n_cal = max(10, n // 5)
            n_val = max(10, n // 5)
        n_train = n - n_cal - n_val
        train_idx = permutation[:n_train]
        val_idx = permutation[n_train:n_train + n_val]
        cal_idx = permutation[n_train + n_val:]
        return train_idx, val_idx, cal_idx

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        groups: Optional[np.ndarray] = None,
        X_target_unlabeled: Optional[np.ndarray] = None,
    ) -> "EARFRegressor":
        t0 = time.time()
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        n_samples, in_features = X.shape

        if self.mode == "full_source_only":
            self.target_access = "none"
            self.use_weights = False
        if self.target_access == "none":
            self.use_weights = False

        self.y_mean_ = float(np.mean(y))
        self.y_std_ = float(np.std(y)) if float(np.std(y)) > 0 else 100.0
        y_normalized = (y - self.y_mean_) / self.y_std_

        group_labels = self._make_group_labels(groups, n_samples)
        self.unique_groups_ = sorted(set(group_labels.tolist()))
        group_to_index = {group: index for index, group in enumerate(self.unique_groups_)}
        group_indices = np.array([group_to_index[group] for group in group_labels], dtype=np.int64)
        n_groups = len(self.unique_groups_)

        train_idx, val_idx, cal_idx = self._split_indices(n_samples)
        X_train = X[train_idx]
        y_train = y_normalized[train_idx]
        g_train = group_indices[train_idx]
        X_val = X[val_idx]
        y_val = y_normalized[val_idx]
        X_cal = X[cal_idx]
        y_cal_raw = y[cal_idx]
        g_cal = group_labels[cal_idx]

        sample_weights = self.compute_importance_weights(
            X_train,
            X_target_unlabeled if self.target_access == "unlabeled" else None,
        )

        self.network = EARFNeuralCore(
            in_features=in_features,
            hidden_dims=self.hidden_dims,
            dropout=self.dropout,
        ).to(self.device)
        optimizer = torch.optim.AdamW(
            self.network.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )

        X_tensor = torch.tensor(X_train, dtype=torch.float32)
        y_tensor = torch.tensor(y_train, dtype=torch.float32)
        w_tensor = torch.tensor(sample_weights, dtype=torch.float32)
        g_tensor = torch.tensor(g_train, dtype=torch.long)
        dataset = torch.utils.data.TensorDataset(X_tensor, y_tensor, w_tensor, g_tensor)
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            drop_last=len(dataset) > self.batch_size,
        )

        q_weights = np.full(n_groups, 1.0 / max(n_groups, 1), dtype=np.float64)
        best_state: Optional[Dict[str, torch.Tensor]] = None
        best_val = float("inf")
        patience_counter = 0
        self.training_history_ = []

        for epoch in range(self.epochs):
            self.network.train()
            epoch_group_losses = np.zeros(n_groups, dtype=np.float64)
            epoch_group_counts = np.zeros(n_groups, dtype=np.float64)
            epoch_loss = 0.0
            n_batches = 0

            for batch_x, batch_y, batch_w, batch_g in loader:
                optimizer.zero_grad()
                predictions = self.network(batch_x)
                errors = (predictions - batch_y) ** 2

                group_loss_tensors = []
                present_indices = []
                for group_index in range(n_groups):
                    mask = batch_g == group_index
                    count = int(mask.sum().item())
                    if count == 0:
                        continue
                    group_error = errors[mask]
                    if self.use_weights:
                        group_loss = torch.mean(batch_w[mask] * group_error)
                    else:
                        group_loss = torch.mean(group_error)
                    group_loss_tensors.append(group_loss)
                    present_indices.append(group_index)
                    epoch_group_losses[group_index] += float(group_loss.detach().item()) * count
                    epoch_group_counts[group_index] += count

                if self.use_dro and len(group_loss_tensors) > 1:
                    q_present = q_weights[present_indices]
                    q_present = q_present / max(q_present.sum(), 1e-12)
                    q_present_tensor = torch.tensor(q_present, dtype=torch.float32)
                    stacked = torch.stack(group_loss_tensors)
                    loss = torch.sum(q_present_tensor * stacked)
                    if self.use_group_var:
                        loss = loss + self.lambda_group_var * torch.var(stacked)
                elif group_loss_tensors:
                    loss = group_loss_tensors[0] if len(group_loss_tensors) == 1 else torch.mean(torch.stack(group_loss_tensors))
                else:
                    loss = torch.mean(errors)

                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.detach().item())
                n_batches += 1

            # Epoch-level exponentiated-gradient update of environment weights.
            if self.use_dro and n_groups > 1:
                risks = np.full(n_groups, np.nan)
                for group_index in range(n_groups):
                    if epoch_group_counts[group_index] > 0:
                        risks[group_index] = epoch_group_losses[group_index] / epoch_group_counts[group_index]
                valid = ~np.isnan(risks)
                if valid.any():
                    q_weights[valid] *= np.exp(
                        np.clip(self.dro_step_size * risks[valid], -5.0, 5.0)
                    )
                    q_weights = q_weights / max(q_weights.sum(), 1e-12)

            # Source-validation early stopping.
            self.network.eval()
            with torch.no_grad():
                val_predictions = self.network(torch.tensor(X_val, dtype=torch.float32)).numpy()
            val_mse = float(np.mean((val_predictions - y_val) ** 2))
            val_mae = float(np.mean(np.abs(val_predictions * self.y_std_ + self.y_mean_ - (y_val * self.y_std_ + self.y_mean_))))
            self.training_history_.append(
                {
                    "epoch": epoch + 1,
                    "train_loss": round(epoch_loss / max(n_batches, 1), 6),
                    "val_mse": round(val_mse, 6),
                    "val_mae": round(val_mae, 3),
                }
            )

            if val_mse < best_val - 1e-6:
                best_val = val_mse
                best_state = copy.deepcopy(self.network.state_dict())
                self.best_epoch_ = epoch + 1
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= self.patience:
                    break

        if best_state is not None:
            self.network.load_state_dict(best_state)

        self.group_weights_ = {
            group: float(q_weights[index]) for group, index in group_to_index.items()
        }
        self.is_fitted = True

        # Conformal calibration on a held-out source split.
        calibration_predictions = self.predict(X_cal)
        calibration_weights = None
        if self.conformal_mode in {"weighted", "group_weighted"}:
            if self.target_access == "unlabeled" and X_target_unlabeled is not None:
                if self.density_model is None:
                    self._fit_density_model(X_train, X_target_unlabeled)
                calibration_weights = self._density_weights(X_cal, len(X_target_unlabeled))
        use_groups = (
            np.asarray(g_cal)
            if self.conformal_mode in {"group", "group_weighted"}
            else None
        )
        self.conformal.calibrate(
            y_true_cal=y_cal_raw,
            y_pred_cal=calibration_predictions,
            groups_cal=use_groups,
            sample_weights=calibration_weights,
        )

        self.train_time_sec = time.time() - t0
        logger.info(
            "EARF (%s, access=%s, conformal=%s) fitted in %.2fs; best epoch %d; group weights %s.",
            self.mode, self.target_access, self.conformal_mode,
            self.train_time_sec, self.best_epoch_, self.group_weights_,
        )
        return self

    # ------------------------------------------------------------------
    # inference
    # ------------------------------------------------------------------
    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted or self.network is None:
            raise ValueError("EARFRegressor is not fitted!")
        t0 = time.time()
        self.network.eval()
        with torch.no_grad():
            X_tensor = torch.tensor(np.asarray(X, dtype=np.float32), dtype=torch.float32).to(self.device)
            predictions_normalized = self.network(X_tensor).cpu().numpy()
        self.inference_time_sec = time.time() - t0
        return predictions_normalized * self.y_std_ + self.y_mean_

    def predict_interval(
        self,
        X: np.ndarray,
        groups: Optional[np.ndarray] = None,
        alpha: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        predictions = self.predict(X)
        group_strings = np.array([str(group) for group in groups]) if groups is not None else None
        use_group_conditional = self.conformal_mode in {"group", "group_weighted"}
        return self.conformal.predict_intervals(
            predictions,
            groups=group_strings,
            use_group_conditional=use_group_conditional,
        )

    def get_metadata(self) -> Dict[str, Any]:
        metadata = super().get_metadata()
        metadata.update(
            {
                "mode": self.mode,
                "target_access": self.target_access,
                "conformal_mode": self.conformal_mode,
                "best_epoch": self.best_epoch_,
                "group_weights": self.group_weights_,
                "n_groups": len(self.unique_groups_),
                "training_history": self.training_history_,
            }
        )
        return metadata
