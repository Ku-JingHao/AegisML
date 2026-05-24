"""
training/adapters/pytorch_adapter.py

PyTorch ModelAdapter for deep learning models.

Supports binary/multiclass classification and regression.
Uses a configurable MLP architecture with dropout regularisation.
Integrates with Ray Train for distributed training.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np
import pandas as pd

from training.adapters.base_adapter import ModelAdapter

logger = logging.getLogger(__name__)


class PyTorchAdapter(ModelAdapter):
    """ModelAdapter for PyTorch MLP models.

    Implements the standard ModelAdapter interface using a configurable
    multi-layer perceptron trained with mini-batch SGD.

    Attributes:
        task: "classification" or "regression".
        hidden_dims: Tuple of hidden layer sizes.
        dropout: Dropout probability.
        device: "cpu" or "cuda".
    """

    def __init__(
        self,
        task: str = "classification",
        hidden_dims: tuple[int, ...] = (128, 64, 32),
        dropout: float = 0.2,
        device: str = "cpu",
    ) -> None:
        """Initialise the adapter.

        Args:
            task: "classification" or "regression".
            hidden_dims: Sizes of hidden layers.
            dropout: Dropout rate (0.0 = no dropout).
            device: PyTorch device string.
        """
        super().__init__()
        self.task = task
        self.hidden_dims = hidden_dims
        self.dropout = dropout
        self.device = device
        self._scaler: Any = None
        self._num_classes: int = 2

    def _build_network(self, input_dim: int, output_dim: int) -> Any:
        """Build the MLP network architecture.

        Args:
            input_dim: Number of input features.
            output_dim: Number of output units.

        Returns:
            torch.nn.Sequential model.
        """
        try:
            import torch
            import torch.nn as nn
        except ImportError as exc:
            raise ImportError("torch is required: pip install torch") from exc

        layers: list[Any] = []
        prev_dim = input_dim

        for hidden_dim in self.hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(self.dropout),
            ])
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, output_dim))

        if self.task == "classification":
            if output_dim == 1:
                layers.append(nn.Sigmoid())
            else:
                layers.append(nn.Softmax(dim=1))

        return nn.Sequential(*layers)

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        params: dict[str, Any],
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
    ) -> Any:
        """Train the PyTorch MLP.

        Args:
            X_train: Training feature matrix.
            y_train: Training labels.
            params: Hyperparameters (learning_rate, epochs, batch_size, etc.).
            X_val: Optional validation features.
            y_val: Optional validation labels.

        Returns:
            Fitted PyTorch model (torch.nn.Sequential).
        """
        try:
            import torch
            import torch.nn as nn
            from torch.utils.data import DataLoader, TensorDataset
            from sklearn.preprocessing import StandardScaler
        except ImportError as exc:
            raise ImportError("torch and scikit-learn are required") from exc

        self.set_feature_names(list(X_train.columns))
        device = torch.device(self.device)

        # Standardize features
        self._scaler = StandardScaler()
        X_train_scaled = self._scaler.fit_transform(X_train.values.astype(np.float32))
        X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32).to(device)

        self._num_classes = len(np.unique(y_train))
        if self.task == "classification":
            if self._num_classes == 2:
                y_tensor = torch.tensor(y_train.values, dtype=torch.float32).unsqueeze(1).to(device)
                output_dim = 1
                criterion = nn.BCELoss()
            else:
                y_tensor = torch.tensor(y_train.values, dtype=torch.long).to(device)
                output_dim = self._num_classes
                criterion = nn.CrossEntropyLoss()
        else:
            y_tensor = torch.tensor(y_train.values, dtype=torch.float32).unsqueeze(1).to(device)
            output_dim = 1
            criterion = nn.MSELoss()

        network = self._build_network(X_train_scaled.shape[1], output_dim).to(device)

        lr = params.get("learning_rate", 1e-3)
        epochs = params.get("epochs", 30)
        batch_size = params.get("batch_size", 256)
        weight_decay = params.get("weight_decay", 1e-4)

        optimizer = torch.optim.Adam(network.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

        dataset = TensorDataset(X_train_tensor, y_tensor)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        network.train()
        for epoch in range(epochs):
            epoch_loss = 0.0
            for X_batch, y_batch in loader:
                optimizer.zero_grad()
                out = network(X_batch)
                loss = criterion(out, y_batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(network.parameters(), max_norm=1.0)
                optimizer.step()
                epoch_loss += loss.item()

            avg_loss = epoch_loss / len(loader)
            scheduler.step(avg_loss)

            if (epoch + 1) % 10 == 0:
                logger.debug("Epoch %d/%d: loss=%.4f", epoch + 1, epochs, avg_loss)

        self.model = network
        logger.info("PyTorch MLP trained: task=%s output_dim=%d", self.task, output_dim)
        return network

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return predicted labels.

        Args:
            X: Feature matrix.

        Returns:
            1-D numpy array.
        """
        proba = self.predict_proba(X)
        if proba.ndim == 1:
            return (proba >= 0.5).astype(int)
        return proba.argmax(axis=1)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return probability estimates.

        Args:
            X: Feature matrix.

        Returns:
            1-D or 2-D probability array.
        """
        import torch

        if self.model is None or self._scaler is None:
            raise RuntimeError("Model not trained.")

        device = torch.device(self.device)
        X_scaled = self._scaler.transform(X.values.astype(np.float32))
        X_tensor = torch.tensor(X_scaled, dtype=torch.float32).to(device)

        self.model.eval()
        with torch.no_grad():
            output = self.model(X_tensor).cpu().numpy()

        if output.shape[1] == 1:
            return output.flatten()
        return output

    def get_feature_importance(self) -> dict[str, float]:
        """Return uniform importances (PyTorch MLP lacks built-in importance).

        Returns:
            Dict of feature_name → 1/n_features (uniform).
        """
        n = len(self._feature_names)
        if n == 0:
            return {}
        return {name: 1.0 / n for name in self._feature_names}

    def get_default_param_space(self) -> dict[str, Any]:
        """Return Ray Tune search space for PyTorch MLP.

        Returns:
            Dict of param_name → ray.tune distribution.
        """
        try:
            from ray import tune
        except ImportError:
            return {}

        return {
            "learning_rate": tune.loguniform(1e-4, 1e-2),
            "epochs": tune.randint(20, 60),
            "batch_size": tune.choice([64, 128, 256, 512]),
            "weight_decay": tune.loguniform(1e-5, 1e-2),
        }

    def supports_early_stopping(self) -> bool:
        return True

    def get_model_type(self) -> str:
        return "pytorch"
