"""
Concrete model implementations using the AnomalyModel interface.
"""

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from typing import Dict, Any

from .base_model import AnomalyModel


class IsolationForestModel(AnomalyModel):
    """Isolation Forest anomaly detector"""

    def fit(self, X: np.ndarray, y: np.ndarray = None) -> "IsolationForestModel":
        """Train Isolation Forest"""
        self.model = IsolationForest(
            n_estimators=self.params.get("n_estimators", 100),
            contamination=self.params.get("contamination", 0.001),
            random_state=self.params.get("random_state", 42),
            n_jobs=-1,
        )
        self.model.fit(X)
        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict anomaly scores (0-1, higher = more anomalous)"""
        if not self.is_fitted:
            raise ValueError("Model not fitted yet")

        # Get raw scores from Isolation Forest (-1 to 1)
        scores = self.model.score_samples(X)
        # Normalize to 0-1 range
        scores = (scores + 1) / 2
        return scores

    def predict_binary(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Predict binary labels"""
        scores = self.predict(X)
        return (scores >= threshold).astype(int)

    def get_params(self) -> Dict[str, Any]:
        """Get parameters"""
        return self.params.copy()

    def set_params(self, **params) -> "IsolationForestModel":
        """Set parameters"""
        self.params.update(params)
        return self


class AutoencoderModel(AnomalyModel):
    """Deep Autoencoder anomaly detector"""

    def __init__(self, name: str, params: Dict[str, Any] = None):
        super().__init__(name, params)
        self.scaler = StandardScaler()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _build_model(self, input_dim: int):
        """Build autoencoder architecture"""
        hidden_dim = self.params.get("hidden_dim", 16)
        latent_dim = self.params.get("latent_dim", 8)

        class Autoencoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = nn.Sequential(
                    nn.Linear(input_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, latent_dim),
                    nn.ReLU(),
                )
                self.decoder = nn.Sequential(
                    nn.Linear(latent_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, input_dim),
                )

            def forward(self, x):
                encoded = self.encoder(x)
                decoded = self.decoder(encoded)
                return decoded

        return Autoencoder().to(self.device)

    def fit(self, X: np.ndarray, y: np.ndarray = None) -> "AutoencoderModel":
        """Train autoencoder"""
        # Normalize data
        X = self.scaler.fit_transform(X)

        # Build model
        self.model = self._build_model(X.shape[1])

        # Training parameters
        epochs = self.params.get("epochs", 100)
        batch_size = self.params.get("batch_size", 32)
        learning_rate = self.params.get("learning_rate", 0.001)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        criterion = nn.MSELoss()

        # Convert to tensor
        X_tensor = torch.FloatTensor(X).to(self.device)

        # Training loop
        self.model.train()
        for epoch in range(epochs):
            for i in range(0, len(X), batch_size):
                batch = X_tensor[i : i + batch_size]

                # Forward pass
                outputs = self.model(batch)
                loss = criterion(outputs, batch)

                # Backward pass
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        self.is_fitted = True
        self.model.eval()
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict reconstruction error (anomaly scores)"""
        if not self.is_fitted:
            raise ValueError("Model not fitted yet")

        # Normalize
        X = self.scaler.transform(X)
        X_tensor = torch.FloatTensor(X).to(self.device)

        with torch.no_grad():
            reconstructions = self.model(X_tensor)
            mse = torch.mean((X_tensor - reconstructions) ** 2, dim=1).cpu().numpy()

        # Normalize MSE to 0-1
        mse_min, mse_max = mse.min(), mse.max()
        scores = (mse - mse_min) / (mse_max - mse_min + 1e-8)
        return scores

    def predict_binary(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Predict binary labels"""
        scores = self.predict(X)
        return (scores >= threshold).astype(int)

    def get_params(self) -> Dict[str, Any]:
        """Get parameters"""
        return self.params.copy()

    def set_params(self, **params) -> "AutoencoderModel":
        """Set parameters"""
        self.params.update(params)
        return self


class ModelFactory:
    """Factory for creating anomaly detection models"""

    _registry = {
        "isolation_forest": IsolationForestModel,
        "autoencoder": AutoencoderModel,
    }

    @classmethod
    def register(cls, name: str, model_class):
        """Register a new model class"""
        cls._registry[name] = model_class

    @classmethod
    def create(
        cls, model_type: str, name: str, params: Dict[str, Any] = None
    ) -> AnomalyModel:
        """Create a model by type"""
        if model_type not in cls._registry:
            raise ValueError(f"Unknown model type: {model_type}")
        return cls._registry[model_type](name, params)

    @classmethod
    def get_registry(cls) -> Dict[str, Any]:
        """Get all registered models"""
        return cls._registry.copy()
