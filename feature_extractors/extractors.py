"""
Pluggable feature extractors for modular feature engineering.
Each extractor implements a consistent interface for easy composition.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any
import pandas as pd
from pyspark.sql import DataFrame
from pyspark.sql.functions import col, stddev, mean, lag, window
from pyspark.sql.window import Window


class FeatureExtractor(ABC):
    """Abstract base class for feature extractors"""

    @abstractmethod
    def extract(self, data: Any, params: Dict[str, Any]) -> Any:
        """
        Extract features from data

        Args:
            data: Input DataFrame (pandas or Spark)
            params: Extractor-specific parameters

        Returns:
            DataFrame with extracted features
        """
        pass

    @abstractmethod
    def get_output_columns(self) -> list:
        """Return names of output feature columns"""
        pass


class AmountStandardizer(FeatureExtractor):
    """Standardize transaction amounts (z-score normalization)"""

    def __init__(self):
        self.output_cols = ["amt_z"]

    def extract(self, data: Any, params: Dict[str, Any]) -> Any:
        """Standardize amount column"""
        column = params.get("column", "Amount")

        if isinstance(data, DataFrame):  # Spark DataFrame
            from pyspark.sql.functions import mean, stddev

            mean_val = data.agg(mean(col(column))).collect()[0][0]
            std_val = data.agg(stddev(col(column))).collect()[0][0]
            std_val = std_val if std_val else 1e-6

            return data.withColumn("amt_z", (col(column) - mean_val) / std_val)
        else:  # Pandas DataFrame
            mean_val = data[column].mean()
            std_val = data[column].std()
            std_val = std_val if std_val > 0 else 1e-6

            data = data.copy()
            data["amt_z"] = (data[column] - mean_val) / std_val
            return data

    def get_output_columns(self) -> list:
        return self.output_cols


class VelocityExtractor(FeatureExtractor):
    """Extract velocity features (time since last transaction)"""

    def __init__(self):
        self.output_cols = ["time_since_last"]

    def extract(self, data: Any, params: Dict[str, Any]) -> Any:
        """Extract time-based velocity features"""
        time_col = params.get("time_column", "Time")
        partition_col = params.get("partition_column", "Class")

        if isinstance(data, DataFrame):  # Spark DataFrame
            windowSpec = Window.partitionBy(partition_col).orderBy(time_col)
            return data.withColumn(
                "time_since_last", col(time_col) - lag(time_col, 1, 0).over(windowSpec)
            )
        else:  # Pandas DataFrame
            data = data.copy()
            data["time_since_last"] = (
                data.groupby(partition_col)[time_col].diff().fillna(0)
            )
            return data

    def get_output_columns(self) -> list:
        return self.output_cols


class MovingAverageExtractor(FeatureExtractor):
    """Extract moving average features"""

    def __init__(self):
        self.window_size = None
        self.output_cols = None

    def extract(self, data: Any, params: Dict[str, Any]) -> Any:
        """Extract moving average"""
        column = params.get("column", "Amount")
        window_size = params.get("window_size", 5)
        self.window_size = window_size
        self.output_cols = [f"amt_ma_{window_size}"]

        if isinstance(data, DataFrame):  # Spark DataFrame
            windowAll = (
                Window.partitionBy().orderBy("Time").rangeBetween(-window_size + 1, 0)
            )
            return data.withColumn(
                f"amt_ma_{window_size}", mean(column).over(windowAll)
            )
        else:  # Pandas DataFrame
            data = data.copy()
            data[f"amt_ma_{window_size}"] = (
                data[column].rolling(window=window_size).mean()
            )
            return data

    def get_output_columns(self) -> list:
        return self.output_cols or [f"amt_ma_{self.window_size}"]


class PercentileExtractor(FeatureExtractor):
    """Extract percentile-based features"""

    def __init__(self):
        self.output_cols = ["amt_percentile"]

    def extract(self, data: Any, params: Dict[str, Any]) -> Any:
        """Extract percentile features"""
        column = params.get("column", "Amount")

        if isinstance(data, DataFrame):  # Spark DataFrame
            # Spark percentile calculation
            from pyspark.sql.functions import percent_rank
            from pyspark.sql.window import Window

            windowAll = Window.partitionBy().orderBy(column)
            return data.withColumn(
                "amt_percentile", percent_rank().over(windowAll) * 100
            )
        else:  # Pandas DataFrame
            data = data.copy()
            data["amt_percentile"] = data[column].rank(pct=True) * 100
            return data

    def get_output_columns(self) -> list:
        return self.output_cols


class FeatureExtractorFactory:
    """Factory for creating feature extractors"""

    _registry = {
        "standardization": AmountStandardizer,
        "velocity": VelocityExtractor,
        "moving_average": MovingAverageExtractor,
        "percentile": PercentileExtractor,
    }

    @classmethod
    def register(cls, name: str, extractor_class):
        """Register a new feature extractor"""
        cls._registry[name] = extractor_class

    @classmethod
    def create(cls, name: str) -> FeatureExtractor:
        """Create a feature extractor by name"""
        if name not in cls._registry:
            raise ValueError(f"Unknown feature extractor: {name}")
        return cls._registry[name]()

    @classmethod
    def get_registry(cls) -> Dict[str, Any]:
        """Get all registered extractors"""
        return cls._registry.copy()
