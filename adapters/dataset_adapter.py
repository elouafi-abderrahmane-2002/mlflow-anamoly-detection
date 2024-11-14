"""
Dataset adapter interface and implementations for pluggable dataset loading.
"""

from abc import ABC, abstractmethod
from typing import Tuple, Any
import pandas as pd


class DatasetAdapter(ABC):
    """Abstract base class for dataset adapters"""

    @abstractmethod
    def load(self, config: dict) -> Tuple[Any, Any, Any]:
        """
        Load dataset and return (data, target, feature_names)

        Args:
            config: Dataset configuration dictionary

        Returns:
            Tuple of (data, target, feature_names)
        """
        pass

    @abstractmethod
    def validate(self, config: dict) -> bool:
        """Validate that dataset exists and is accessible"""
        pass


class CSVDatasetAdapter(DatasetAdapter):
    """Adapter for CSV files"""

    def load(self, config: dict) -> Tuple[pd.DataFrame, pd.Series, list]:
        """Load CSV dataset"""
        path = config.get("path")
        settings = config.get("settings", {})

        if not self.validate(config):
            raise FileNotFoundError(f"CSV file not found: {path}")

        # Load with Spark if engine is spark, otherwise pandas
        engine = config.get("engine", "pandas")

        if engine == "spark":
            from pyspark.sql import SparkSession

            spark = SparkSession.builder.appName("LoadDataset").getOrCreate()
            df = spark.read.csv(
                path,
                header=settings.get("header", True),
                inferSchema=settings.get("infer_schema", True),
                sep=settings.get("sep", ","),
            ).toPandas()
        else:
            df = pd.read_csv(path, sep=settings.get("sep", ","))

        # Separate target and features
        target_column = config.get("target_column", "Class")
        if target_column in df.columns:
            target = df[target_column]
            data = df.drop(columns=[target_column])
        else:
            target = None
            data = df

        feature_names = data.columns.tolist()

        return data, target, feature_names

    def validate(self, config: dict) -> bool:
        """Check if CSV file exists"""
        import os

        return os.path.exists(config.get("path", ""))


class ParquetDatasetAdapter(DatasetAdapter):
    """Adapter for Parquet files"""

    def load(self, config: dict) -> Tuple[pd.DataFrame, pd.Series, list]:
        """Load Parquet dataset"""
        path = config.get("path")

        if not self.validate(config):
            raise FileNotFoundError(f"Parquet file not found: {path}")

        df = pd.read_parquet(path)

        # Separate target and features
        target_column = config.get("target_column", "Class")
        if target_column in df.columns:
            target = df[target_column]
            data = df.drop(columns=[target_column])
        else:
            target = None
            data = df

        feature_names = data.columns.tolist()

        return data, target, feature_names

    def validate(self, config: dict) -> bool:
        """Check if Parquet file exists"""
        import os

        return os.path.exists(config.get("path", ""))


class SyntheticDatasetAdapter(DatasetAdapter):
    """Adapter for synthetically generated datasets (for demo/testing)"""

    def load(self, config: dict) -> Tuple[pd.DataFrame, pd.Series, list]:
        """Generate synthetic dataset"""
        import numpy as np

        settings = config.get("settings", {})
        n_samples = settings.get("n_samples", 10000)
        n_features = settings.get("n_features", 3)
        anomaly_fraction = settings.get("anomaly_fraction", 0.01)

        np.random.seed(settings.get("random_seed", 42))

        # Generate normal data
        X = np.random.randn(int(n_samples * (1 - anomaly_fraction)), n_features)
        y_normal = np.zeros(X.shape[0])

        # Generate anomalies
        X_anomaly = np.random.randn(int(n_samples * anomaly_fraction), n_features) * 3
        y_anomaly = np.ones(X_anomaly.shape[0])

        # Combine
        X = np.vstack([X, X_anomaly])
        y = np.hstack([y_normal, y_anomaly])

        # Shuffle
        indices = np.random.permutation(len(X))
        X = X[indices]
        y = y[indices]

        feature_names = [f"feature_{i}" for i in range(n_features)]
        data = pd.DataFrame(X, columns=feature_names)
        target = pd.Series(y, name="anomaly")

        return data, target, feature_names

    def validate(self, config: dict) -> bool:
        """Synthetic data is always valid"""
        return True
