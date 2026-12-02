"""Tabular neural-network regressor with source-validation early stopping."""

from __future__ import annotations

import copy
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from src.models.base import BaseExamModel


class TabularMLP(nn.Module):
    """Small feed-forward network for tabular regression."""

    def __init__(self, in_features: int, hidden_dims: List[int] = [128, 64], dropout: float = 0.1):
        super().__init__()
        layers = []
        previous = in_features
        for hidden in hidden_dims:
            layers.extend(
                [
                    nn.Linear(previous, hidden),
                    nn.BatchNorm1d(hidden),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                ]
            )
            previous = hidden
        layers.append(nn.Linear(previous, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x).squeeze(-1)


class TabularMLPModel(BaseExamModel):
    """Unified wrapper around TabularMLP conforming to BaseExamModel."""

    def __init__(
        self,
        hidden_dims: List[int] = [128, 64],
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 256,
        epochs: int = 25,
        dropout: float = 0.1,
        validation_fraction: float = 0.10,
        patience: int = 5,
        seed: int = 42,
    ) -> None:
        super().__init__(name="TabularMLP", seed=seed)
        self.hidden_dims = hidden_dims
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.epochs = epochs
        self.dropout = dropout
        self.validation_fraction = validation_fraction
        self.patience = patience
        self.device = torch.device("cpu")
        self.network: Optional[TabularMLP] = None
        self.best_epoch_: int = 0
        self.training_history_: List[Dict[str, float]] = []
        self.params = {
            "hidden_dims": hidden_dims,
            "lr": lr,
            "weight_decay": weight_decay,
            "batch_size": batch_size,
            "epochs": epochs,
            "dropout": dropout,
            "validation_fraction": validation_fraction,
            "patience": patience,
        }

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TabularMLPModel":
        started = time.time()
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        if len(X) < 50:
            X_train, y_train = X, y
            X_val, y_val = X, y
        else:
            X_train, X_val, y_train, y_val = train_test_split(
                X, y,
                test_size=self.validation_fraction,
                random_state=self.seed,
                shuffle=True,
            )

        self.y_mean_ = float(np.mean(y_train))
        self.y_std_ = float(np.std(y_train)) if float(np.std(y_train)) > 0 else 100.0
        y_train_normalized = (y_train - self.y_mean_) / self.y_std_
        y_val_normalized = (y_val - self.y_mean_) / self.y_std_

        self.network = TabularMLP(
            in_features=X.shape[1],
            hidden_dims=self.hidden_dims,
            dropout=self.dropout,
        ).to(self.device)
        optimizer = torch.optim.AdamW(
            self.network.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        criterion = nn.MSELoss()

        dataset = TensorDataset(
            torch.tensor(X_train, dtype=torch.float32),
            torch.tensor(y_train_normalized, dtype=torch.float32),
        )
        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            drop_last=len(dataset) > self.batch_size,
        )

        best_state = copy.deepcopy(self.network.state_dict())
        best_val = float("inf")
        patience_counter = 0
        self.training_history_ = []

        for epoch in range(self.epochs):
            self.network.train()
            epoch_loss = 0.0
            n_batches = 0
            for batch_x, batch_y in loader:
                optimizer.zero_grad()
                predictions = self.network(batch_x)
                loss = criterion(predictions, batch_y)
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.detach().item())
                n_batches += 1

            self.network.eval()
            with torch.no_grad():
                val_predictions = self.network(torch.tensor(X_val, dtype=torch.float32)).numpy()
            val_mse = float(np.mean((val_predictions - y_val_normalized) ** 2))
            self.training_history_.append(
                {
                    "epoch": epoch + 1,
                    "train_loss": round(epoch_loss / max(n_batches, 1), 6),
                    "val_mse": round(val_mse, 6),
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

        self.network.load_state_dict(best_state)
        self.train_time_sec = time.time() - started
        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted or self.network is None:
            raise ValueError("TabularMLPModel is not fitted!")
        started = time.time()
        self.network.eval()
        with torch.no_grad():
            tensor = torch.tensor(np.asarray(X, dtype=np.float32), dtype=torch.float32).to(self.device)
            normalized = self.network(tensor).cpu().numpy()
        self.inference_time_sec = time.time() - started
        return normalized * self.y_std_ + self.y_mean_

    def get_metadata(self) -> Dict[str, Any]:
        metadata = super().get_metadata()
        metadata.update(
            {
                "best_epoch": self.best_epoch_,
                "training_history": self.training_history_,
            }
        )
        return metadata
