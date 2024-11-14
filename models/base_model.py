"""
Abstract model interface for pluggable anomaly detection models.
Allows easy addition of new model types without changing training code.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Tuple
import numpy as np


class AnomalyModel(ABC):
    """Abstract base class for anomaly detection models"""

    def __init__(self, name: str, params: Dict[str, Any] = None):
        """
        Initialize model

        Args:
            name: Model name/identifier
            params: Model-specific hyperparameters
        """
        self.name = name
        self.params = params or {}
        self.model = None
        self.is_fitted = False

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray = None) -> "AnomalyModel":
        """
        Fit the model on training data

        Args:
            X: Training features (n_samples, n_features)
            y: Training labels (optional, for supervised models)

        Returns:
            self
        """
        pass

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict anomaly scores

        Args:
            X: Features (n_samples, n_features)

        Returns:
            Anomaly scores (n_samples,) - higher = more anomalous
        """
        pass

    @abstractmethod
    def predict_binary(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """
        Predict binary anomaly labels

        Args:
            X: Features (n_samples, n_features)
            threshold: Anomaly score threshold

        Returns:
            Binary predictions (n_samples,) - 1 = anomaly, 0 = normal
        """
        pass

    @abstractmethod
    def get_params(self) -> Dict[str, Any]:
        """Get model parameters"""
        pass

    @abstractmethod
    def set_params(self, **params) -> "AnomalyModel":
        """Set model parameters"""
        pass

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name='{self.name}')"
