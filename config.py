"""
Configuration loader and validator for the anomaly detection pipeline.
Supports YAML-based configuration for easy dataset adaptation.
"""

import os
import yaml
from typing import Dict, Any, List
from dataclasses import dataclass, asdict
from pathlib import Path


@dataclass
class DatasetConfig:
    """Dataset configuration"""

    type: str
    path: str
    experiment_name: str
    adapter: str
    settings: Dict[str, Any]


@dataclass
class FeatureConfig:
    """Feature engineering configuration"""

    engine: str
    output_path: str
    extractors: List[Dict[str, Any]]
    feature_columns: List[str]
    target_column: str


@dataclass
class ModelConfig:
    """Individual model configuration"""

    name: str
    class_name: str
    enabled: bool
    params: Dict[str, Any]
    validation: Dict[str, Any]


@dataclass
class TrainingConfig:
    """Training configuration"""

    mlflow_tracking_uri: str
    random_seed: int
    models: List[ModelConfig]


@dataclass
class InferenceConfig:
    """Inference service configuration"""

    port: int
    workers: int
    model_selection: str
    model_run_id: str
    default_threshold: float
    cache: Dict[str, Any]
    performance: Dict[str, Any]


@dataclass
class StreamingConfig:
    """Kafka streaming configuration"""

    enabled: bool
    brokers: str
    topics: Dict[str, str]
    group_id: str
    batch_size: int
    batch_timeout_ms: int


@dataclass
class KubernetesConfig:
    """Kubernetes deployment configuration"""

    enabled: bool
    namespace: str
    image: str
    resources: Dict[str, Dict[str, str]]
    replicas: Dict[str, Any]


@dataclass
class PipelineConfig:
    """Main pipeline configuration"""

    project: Dict[str, str]
    dataset: DatasetConfig
    features: FeatureConfig
    training: TrainingConfig
    inference: InferenceConfig
    streaming: StreamingConfig
    kubernetes: KubernetesConfig
    logging: Dict[str, str]
    monitoring: Dict[str, Any]


class ConfigLoader:
    """Loads and validates YAML configuration files"""

    def __init__(self, config_path: str = "config.yaml"):
        self.config_path = config_path
        self.config = self._load_config()

    def _load_config(self) -> PipelineConfig:
        """Load configuration from YAML file"""
        if not os.path.exists(self.config_path):
            raise FileNotFoundError(f"Configuration file not found: {self.config_path}")

        with open(self.config_path, "r") as f:
            config_dict = yaml.safe_load(f)

        return self._build_config_object(config_dict)

    def _build_config_object(self, config_dict: Dict[str, Any]) -> PipelineConfig:
        """Build typed configuration object from dictionary"""
        return PipelineConfig(
            project=config_dict.get("project", {}),
            dataset=DatasetConfig(**config_dict["dataset"]),
            features=FeatureConfig(**config_dict["features"]),
            training=TrainingConfig(
                mlflow_tracking_uri=config_dict["training"]["mlflow_tracking_uri"],
                random_seed=config_dict["training"]["random_seed"],
                models=[
                    ModelConfig(
                        name=m["name"],
                        class_name=m["class"],
                        enabled=m.get("enabled", True),
                        params=m.get("params", {}),
                        validation=m.get("validation", {}),
                    )
                    for m in config_dict["training"]["models"]
                ],
            ),
            inference=InferenceConfig(**config_dict["inference"]),
            streaming=StreamingConfig(**config_dict["streaming"]),
            kubernetes=KubernetesConfig(**config_dict["kubernetes"]),
            logging=config_dict.get("logging", {}),
            monitoring=config_dict.get("monitoring", {}),
        )

    def get_config(self) -> PipelineConfig:
        """Get the loaded configuration"""
        return self.config

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary"""
        return asdict(self.config)


def load_config(config_path: str = None) -> PipelineConfig:
    """
    Convenience function to load configuration

    Args:
        config_path: Path to config file (defaults to config.yaml)

    Returns:
        PipelineConfig object
    """
    if config_path is None:
        config_path = os.getenv("ANOMALY_CONFIG", "config.yaml")

    loader = ConfigLoader(config_path)
    return loader.get_config()


if __name__ == "__main__":
    # Test configuration loading
    config = load_config()
    print(f"Project: {config.project['name']}")
    print(f"Dataset: {config.dataset.path}")
    print(f"Models: {[m.name for m in config.training.models]}")
    print(f"Inference port: {config.inference.port}")
