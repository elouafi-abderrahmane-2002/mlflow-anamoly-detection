# Anomaly Detection Framework

A modular, production-ready framework for building real-time anomaly detection systems on any dataset. Switch from credit card fraud to network intrusions to IoT sensors with configuration changes only—no code modifications needed.

## What It Does

Train and deploy anomaly detection models on any dataset through simple YAML configuration:

- **Dataset Agnostic**: CSV, Parquet, Kafka, databases, or custom data sources
- **Configuration-Driven**: Switch datasets and models via `config.yaml`—zero code changes
- **Composable Pipeline**: Mix-and-match feature extractors and algorithms
- **Production Ready**: FastAPI inference (<100ms), MLflow tracking, Kubernetes deployment
- **Scalable**: Horizontal pod autoscaling, Kafka streaming, batch processing

## Architecture

```
Your Data Source → Dataset Adapter → Feature Extractors → Models → MLflow → API/Stream
```

Modular layers:
1. **Dataset Adapters** - Pluggable data loading
2. **Feature Extractors** - Composable feature engineering  
3. **Model Factory** - Multi-model training (Isolation Forest, Autoencoder, custom)
4. **MLflow** - Experiment tracking and model registry
5. **Inference** - REST API and Kafka streaming
6. **Deployment** - Docker, Kubernetes with HPA

## Quick Start

```bash
# 1. Setup
git clone <repo> && cd anomaly-detection-framework
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 2. Choose dataset config
cp examples/config-network.yaml config.yaml  # or use default config.yaml

# 3. Train & serve
mlflow server --backend-store-uri ./mlruns --port 5001 &
python data/features.py
python train.py
python serve.py

# 4. Test
curl -X POST http://localhost:8080/predict \
  -d '{"transaction_id": "tx_001", "features": {"amt_z": 0.5, "time_since_last": 10, "amt_ma_5": 100}}'
```

See **[QUICKSTART.md](QUICKSTART.md)** for detailed setup.

## Configuration

Customize via `config.yaml`:

```yaml
dataset:
  type: "csv"
  path: "data/creditcard.csv"

features:
  extractors:
    - {name: "standardization", class: "feature_extractors.extractors.AmountStandardizer"}
    - {name: "velocity", class: "feature_extractors.extractors.VelocityExtractor"}

training:
  models:
    - {name: "isolation_forest", class: "models.implementations.IsolationForestModel"}
    - {name: "autoencoder", class: "models.implementations.AutoencoderModel"}

inference:
  port: 8080
  default_threshold: 0.5
```

**Pre-built configs** in `examples/`:
- `config-network.yaml` — Network intrusion detection
- `config-iot.yaml` — IoT sensor anomalies
- `config-synthetic.yaml` — Testing with generated data

## Features

| Component | Description |
|-----------|-------------|
| **Dataset Adapters** | CSV, Parquet, Kafka, synthetic, custom sources |
| **Feature Extractors** | Standardization, velocity, moving averages, percentiles, custom |
| **Models** | Isolation Forest, Autoencoder, easily extendable |
| **Inference API** | REST endpoints, batch processing, <100ms latency |
| **Experiment Tracking** | MLflow integration, model versioning, artifacts |
| **Deployment** | Docker Compose, Kubernetes with HPA, Kafka streaming |
| **Monitoring** | MLflow UI, health checks, metrics endpoints |

## API Examples

**Single prediction:**
```bash
POST /predict
{
  "transaction_id": "tx_001",
  "features": {"amt_z": 0.5, "time_since_last": 10.2, "amt_ma_5": 100.5}
}
→ {"anomaly_score": 0.72, "is_anomaly": true, "latency_ms": 18}
```

**Batch prediction:**
```bash
POST /predict_batch
{"transactions": [{...}, {...}]}
```

**Health & Metrics:**
```bash
GET /health
GET /metrics
```

## Extending the Framework

Add custom components in 3 steps:

**1. Custom Dataset Adapter:**
```python
from adapters.dataset_adapter import DatasetAdapter

class MyAdapter(DatasetAdapter):
    def load(self, config):
        return data, target, features
```

**2. Custom Feature Extractor:**
```python
from feature_extractors.extractors import FeatureExtractor

class MyFeature(FeatureExtractor):
    def extract(self, data, params):
        return data
```

**3. Custom Model:**
```python
from models.base_model import AnomalyModel

class MyModel(AnomalyModel):
    def fit(self, X, y=None):
        return self
    def predict(self, X):
        return scores  # 0-1 range
```

See **[CUSTOMIZATION.md](CUSTOMIZATION.md)** for detailed extension guide with examples.

## Deployment

**Local:**
```bash
python train.py && python serve.py
```

**Docker Compose:**
```bash
docker-compose up -d  # MLflow + API + optional Kafka
```

**Kubernetes:**
```bash
kubectl apply -f k8s/namespace-config.yaml
kubectl apply -f k8s/inference-service.yaml
```

## Performance

| Metric | Value |
|--------|-------|
| Single Inference | 15-30ms |
| Batch (32 samples) | 50-80ms |
| P99 Latency | <100ms |
| Throughput | 100-200 txn/s/instance |

## Use Cases

Train on different datasets with minimal config:

```bash
# Credit Card Fraud (default)
python train.py

# Network Anomaly
cp examples/config-network.yaml config.yaml && python train.py

# IoT Sensors
cp examples/config-iot.yaml config.yaml && python train.py

# Synthetic (testing)
cp examples/config-synthetic.yaml config.yaml && python train.py
```

## Documentation

- **[CUSTOMIZATION.md](CUSTOMIZATION.md)** — Extend with custom components
- **[IMPLEMENTATION.md](IMPLEMENTATION.md)** — Technical architecture & deployment
- **[QUICKSTART.md](QUICKSTART.md)** — Step-by-step setup guide

## Project Structure

```
├── adapters/              # Pluggable dataset loaders
├── feature_extractors/    # Composable feature engineering
├── models/                # Anomaly detection algorithms
├── config.yaml            # Main configuration
├── train.py               # Training pipeline
├── serve.py               # FastAPI inference API
├── examples/              # Config templates
├── k8s/                   # Kubernetes manifests
└── docker-compose.yml     # Local dev environment
```

## Monitoring

- **MLflow UI**: http://localhost:5001 (experiments, metrics, model registry)
- **API Health**: http://localhost:8080/health
- **Metrics**: http://localhost:8080/metrics

## Contributing

See **[CUSTOMIZATION.md#contributing](CUSTOMIZATION.md)** for guidelines.

## License

MIT
