"""
MLflow model registry utilities.

Functions for:
- Registering models
- Setting production versions
- Loading production models
- Model versioning
"""

import mlflow
import os
from typing import Optional


def setup_mlflow(tracking_uri: str = None, registry_uri: str = None):
    """Initialize MLflow client"""
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    if registry_uri:
        mlflow.set_registry_uri(registry_uri)


def register_model(run_id: str, model_path: str, model_name: str):
    """Register a model in MLflow Model Registry"""
    model_uri = f"runs:/{run_id}/{model_path}"

    try:
        version = mlflow.register_model(model_uri, model_name)
        print(f"✓ Registered {model_name} version {version.version}")
        return version
    except Exception as e:
        print(f"✗ Failed to register model: {e}")
        return None


def set_production_version(model_name: str, version: int):
    """Set a model version as production"""
    client = mlflow.tracking.MlflowClient()

    try:
        client.transition_model_version_stage(
            name=model_name, version=version, stage="Production"
        )
        print(f"✓ Set {model_name} v{version} to Production")
    except Exception as e:
        print(f"✗ Failed to update stage: {e}")


def get_production_model_uri(model_name: str) -> str:
    """Get the production model URI"""
    client = mlflow.tracking.MlflowClient()

    try:
        version = client.get_latest_versions(model_name, stages=["Production"])
        if version:
            return f"models:/{model_name}/Production"
        else:
            return None
    except Exception as e:
        print(f"✗ Failed to get production model: {e}")
        return None


def list_model_versions(model_name: str):
    """List all versions of a model"""
    client = mlflow.tracking.MlflowClient()

    try:
        versions = client.search_model_versions(f"name='{model_name}'")
        print(f"\nModel: {model_name}")
        print(f"{'Version':<10} {'Stage':<15} {'Timestamp':<25}")
        print("-" * 50)

        for v in versions:
            timestamp = v.creation_timestamp / 1000
            import datetime

            ts = datetime.datetime.fromtimestamp(timestamp).isoformat()
            print(f"{v.version:<10} {v.current_stage:<15} {ts:<25}")

    except Exception as e:
        print(f"✗ Failed to list versions: {e}")


def promote_to_staging(model_name: str, version: int):
    """Promote model to staging"""
    client = mlflow.tracking.MlflowClient()

    try:
        client.transition_model_version_stage(
            name=model_name, version=version, stage="Staging"
        )
        print(f"✓ Promoted {model_name} v{version} to Staging")
    except Exception as e:
        print(f"✗ Failed to promote: {e}")


def archive_model(model_name: str, version: int):
    """Archive a model version"""
    client = mlflow.tracking.MlflowClient()

    try:
        client.transition_model_version_stage(
            name=model_name, version=version, stage="Archived"
        )
        print(f"✓ Archived {model_name} v{version}")
    except Exception as e:
        print(f"✗ Failed to archive: {e}")


if __name__ == "__main__":
    # Setup
    setup_mlflow(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5001"))

    # Example: List models
    models = ["isolation-forest-baseline", "autoencoder-anomaly-detector"]
    for model_name in models:
        try:
            list_model_versions(model_name)
        except Exception as e:
            print(f"Note: {model_name} not found: {e}")

    print("\nMLflow Model Registry utilities loaded")
    print('Run: python -c "import model_registry; help(model_registry)"')
