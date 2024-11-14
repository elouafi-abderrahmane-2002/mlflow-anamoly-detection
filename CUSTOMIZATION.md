# Modular Anomaly Detection Framework

This is a production-ready, dataset-agnostic framework for building real-time anomaly detection systems. Designed to be easily extended with custom datasets, features, and models.

## 🎯 Key Features

- **Dataset Agnostic**: Pluggable dataset adapters for CSV, Parquet, Kafka, or custom sources
- **Composable Feature Engineering**: Mix-and-match feature extractors (standardization, velocity, moving averages, etc.)
- **Multiple Models**: Isolation Forest, Autoencoder, easily extendable for more
- **Configuration-Driven**: YAML-based configuration—no code changes needed for new datasets
- **Production-Ready**: MLflow tracking, FastAPI inference, Kubernetes deployment, streaming support
- **<100ms Latency**: Optimized inference with model caching
- **Scalable**: Horizontal scaling with Kubernetes HPA, batch processing, real-time streaming via Kafka

## 🚀 Quick Start

### 1. Setup

```bash
# Clone and install
git clone <repo>
cd anomaly-detection-framework
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Your Dataset

Edit `config.yaml` to specify your dataset:

```yaml
dataset:
  type: "csv"
  path: "data/your-dataset.csv"
  experiment_name: "my-anomaly-detection"
  
features:
  feature_columns: ["col1", "col2", "col3"]
  target_column: "anomaly_label"
```

### 3. Run the Pipeline

```bash
# Start MLflow
mlflow server --backend-store-uri ./mlruns --port 5001 &

# Generate features
python data/features.py

# Train models
python train.py

# Serve inference API
python serve.py

# Test
python test_service.py
```

## 📋 Configuration Guide

### Dataset Configuration

```yaml
dataset:
  type: "csv"              # or "parquet", "synthetic"
  path: "data/data.csv"    # or path to any dataset
  adapter: "adapters.dataset_adapter.CSVDatasetAdapter"
  settings:
    sep: ","
    header: true
    infer_schema: true
    train_test_split: 0.8
    random_seed: 42
```

**Supported Adapters:**
- `CSVDatasetAdapter`: Load from CSV files
- `ParquetDatasetAdapter`: Load from Parquet files
- `SyntheticDatasetAdapter`: Generate synthetic data for testing

### Features Configuration

```yaml
features:
  engine: "spark"          # or "pandas"
  extractors:
    - name: "standardization"
      class: "feature_extractors.extractors.AmountStandardizer"
      params:
        column: "Amount"
    
    - name: "velocity"
      class: "feature_extractors.extractors.VelocityExtractor"
      params:
        time_column: "Time"
        partition_column: "Class"
    
    - name: "moving_average"
      class: "feature_extractors.extractors.MovingAverageExtractor"
      params:
        column: "Amount"
        window_size: 5
  
  feature_columns: ["amt_z", "time_since_last", "amt_ma_5"]
  target_column: "Class"
```

**Built-in Feature Extractors:**
- `AmountStandardizer`: Z-score normalization
- `VelocityExtractor`: Time-based velocity features
- `MovingAverageExtractor`: Rolling averages
- `PercentileExtractor`: Percentile-based features

### Training Configuration

```yaml
training:
  mlflow_tracking_uri: "http://localhost:5001"
  random_seed: 42
  
  models:
    - name: "isolation_forest"
      class: "models.implementations.IsolationForestModel"
      enabled: true
      params:
        n_estimators: 100
        contamination: 0.001
      validation:
        metric: "roc_auc"
        threshold: 0.85
    
    - name: "autoencoder"
      class: "models.implementations.AutoencoderModel"
      enabled: true
      params:
        epochs: 100
        batch_size: 32
        learning_rate: 0.001
        hidden_dim: 16
        latent_dim: 8
      validation:
        metric: "roc_auc"
        threshold: 0.90
```

### Inference Configuration

```yaml
inference:
  port: 8080
  workers: 4
  model_selection: "best"    # or "latest", "specific"
  default_threshold: 0.5
  cache:
    enabled: true
    ttl_seconds: 3600
```

## 🔧 Extending the Framework

### Adding a Custom Dataset Adapter

```python
# adapters/my_dataset_adapter.py
from adapters.dataset_adapter import DatasetAdapter
import pandas as pd

class MyDatasetAdapter(DatasetAdapter):
    def load(self, config):
        # Your custom loading logic
        data = ...  # Load from your source
        target = ...
        features = data.columns.tolist()
        return data, target, features
    
    def validate(self, config):
        # Validate dataset is accessible
        return True
```

Register in `config.yaml`:
```yaml
dataset:
  adapter: "adapters.my_dataset_adapter.MyDatasetAdapter"
```

### Adding a Custom Feature Extractor

```python
# feature_extractors/my_extractor.py
from feature_extractors.extractors import FeatureExtractor

class MyExtractor(FeatureExtractor):
    def extract(self, data, params):
        # Your custom feature engineering logic
        return data
    
    def get_output_columns(self):
        return ["my_feature"]
```

Add to `config.yaml`:
```yaml
features:
  extractors:
    - name: "my_feature"
      class: "feature_extractors.my_extractor.MyExtractor"
      params: {...}
```

### Adding a Custom Anomaly Detection Model

```python
# models/my_model.py
from models.base_model import AnomalyModel
import numpy as np

class MyModel(AnomalyModel):
    def fit(self, X, y=None):
        # Your model training logic
        self.is_fitted = True
        return self
    
    def predict(self, X):
        # Return anomaly scores (0-1)
        return np.random.rand(len(X))
    
    def predict_binary(self, X, threshold=0.5):
        scores = self.predict(X)
        return (scores >= threshold).astype(int)
    
    def get_params(self):
        return self.params.copy()
    
    def set_params(self, **params):
        self.params.update(params)
        return self
```

Register in `config.yaml`:
```yaml
training:
  models:
    - name: "my_model"
      class: "models.my_model.MyModel"
      params: {...}
```

## 📊 Example: Using Different Datasets

### Kaggle Credit Card Fraud (Default)
```yaml
dataset:
  type: "csv"
  path: "data/creditcard.csv"
  experiment_name: "credit-card-fraud"
```

### Network Traffic Anomaly Detection
```yaml
dataset:
  type: "csv"
  path: "data/network-traffic.csv"
  experiment_name: "network-anomaly-detection"

features:
  feature_columns: ["bytes_sent", "bytes_recv", "packets", "duration"]
  target_column: "is_anomaly"
```

### IoT Sensor Data
```yaml
dataset:
  type: "csv"
  path: "data/sensor-data.csv"
  experiment_name: "iot-anomaly-detection"

features:
  extractors:
    - name: "standardization"
      class: "feature_extractors.extractors.AmountStandardizer"
      params:
        column: "temperature"
    - name: "moving_average"
      params:
        column: "temperature"
        window_size: 10
```

### Synthetic Dataset (for Testing)
```yaml
dataset:
  type: "csv"
  path: "synthetic"
  adapter: "adapters.dataset_adapter.SyntheticDatasetAdapter"
  settings:
    n_samples: 10000
    n_features: 3
    anomaly_fraction: 0.01
    random_seed: 42
```

## 🚀 Deployment

### Docker Compose

```bash
docker-compose up -d
# All services running: MLflow, FastAPI, optional Kafka
```

### Kubernetes

```bash
# Update image and deploy
kubectl apply -f k8s/namespace-config.yaml
kubectl apply -f k8s/inference-service.yaml
```

## 📈 API Endpoints

### Single Prediction

```bash
curl -X POST http://localhost:8080/predict \
  -H "Content-Type: application/json" \
  -d '{
    "transaction_id": "tx_001",
    "features": {"amt_z": 0.5, "time_since_last": 10.2, "amt_ma_5": 100.5}
  }'
```

### Batch Prediction

```bash
curl -X POST http://localhost:8080/predict_batch \
  -H "Content-Type: application/json" \
  -d '{
    "transactions": [
      {"transaction_id": "tx_001", "features": {...}},
      {"transaction_id": "tx_002", "features": {...}}
    ]
  }'
```

### Health Check

```bash
curl http://localhost:8080/health
```

## 🔍 Monitoring

### MLflow UI
```
http://localhost:5001
```
View experiments, runs, metrics, and model registry.

### Service Metrics
```bash
curl http://localhost:8080/metrics
```

## 🛠️ Advanced Configuration

### Environment Variables

Override config file settings with environment variables:

```bash
export ANOMALY_CONFIG="config-production.yaml"
export MLFLOW_TRACKING_URI="http://mlflow-server:5001"
export MODEL_URI="runs:/...model_id..."
export ANOMALY_THRESHOLD="0.6"
```

### Multi-Config Deployments

Create separate config files for different environments:

```
config.yaml                 # Default (local development)
config-production.yaml      # Production
config-kaggle.yaml          # Kaggle dataset
config-network.yaml         # Network anomaly detection
config-iot.yaml             # IoT sensor data
```

Run with specific config:
```bash
python train.py --config config-production.yaml
python serve.py --config config-kaggle.yaml
```

## 🤝 Contributing

To add support for a new dataset type or model:

1. Create a new adapter/model class implementing the interface
2. Add a test in `tests/`
3. Update this documentation
4. Submit a PR

## 📚 Project Structure

```
.
├── adapters/                    # Dataset adapters
│   └── dataset_adapter.py
├── feature_extractors/          # Feature engineering modules
│   └── extractors.py
├── models/                      # Model implementations
│   ├── base_model.py
│   └── implementations.py
├── data/                        # Feature engineering script
│   └── features.py
├── config.yaml                  # Main configuration file
├── config.py                    # Configuration loader
├── train.py                     # Training pipeline
├── serve.py                     # Inference API
├── test_service.py              # API tests
├── requirements.txt
├── README.md
└── CUSTOMIZATION.md             # This file
```

## 📝 License

MIT
