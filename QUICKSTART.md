# Quick Reference Guide

## Getting Started (5 minutes)

### 1. Local Setup
```bash
cd <workspace>/mlflow-anamoly-detection
source venv/bin/activate
make install
```

### 2. Start Services
```bash
# Terminal 1: MLflow server
make dev

# Terminal 2: Train models
make train

# Terminal 3: Start API
make serve
```

### 3. Test Service
```bash
# Health check
curl http://localhost:8000/health

# Single prediction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"transaction_id":"tx_001","features":{"amt_z":0.5,"time_since_last":10.0,"amt_ma_5":100.0}}'

# Run full test suite
make test
```

---

## Docker Quick Commands

```bash
# Build images
make docker-build

# Start all services
make docker-up

# View logs
docker-compose logs -f inference

# Stop services
make docker-down

# Access services
MLflow:      http://localhost:5000
Inference:   http://localhost:8000
API Docs:    http://localhost:8000/docs
```

---

## Kubernetes Quick Commands

```bash
# Deploy to cluster
make k8s-deploy

# Check status
kubectl get pods -n anomaly-detection
kubectl get svc -n anomaly-detection
kubectl get hpa -n anomaly-detection

# View logs
make k8s-logs
kubectl logs -f deployment/inference -n anomaly-detection

# Port forward to test locally
kubectl port-forward svc/inference-service 8000:80 -n anomaly-detection

# Delete deployment
kubectl delete namespace anomaly-detection
```

---

## Testing Commands

```bash
# Health check only
python test_service.py --test health

# Single predictions (10 samples)
python test_service.py --test single --single-count 10

# Batch testing (32 samples/batch, 3 batches)
python test_service.py --test batch --batch-size 32 --batch-count 3

# Load testing (4 workers, 100 requests)
python test_service.py --test load --load-workers 4 --load-requests 100

# Full test suite
python test_service.py --test all

# Custom URL
python test_service.py --test all --url http://your-service:8000
```

---

## MLflow Commands

```bash
# Start MLflow UI
mlflow server --host 0.0.0.0 --port 5000

# View experiments
mlflow experiments list

# View specific run
mlflow runs list -e anomaly-detection

# Load production model
python -c "
import mlflow
model = mlflow.pyfunc.load_model('models:/isolation-forest-baseline/Production')
print(model)
"
```

---

## Configuration

### Environment Variables

```bash
# Model serving
export MODEL_URI="runs:/699de89f5c4e4e1fb1e9c4f32b41e7e2/isolation_forest_model"
export MLFLOW_TRACKING_URI="http://localhost:5000"
export ANOMALY_THRESHOLD=0.5
export PORT=8000
export WORKERS=4

# Kafka streaming
export KAFKA_BROKERS="localhost:9092"
export KAFKA_INPUT_TOPIC="transactions"
export KAFKA_OUTPUT_TOPIC="anomalies"
export BATCH_SIZE=32

# Feature engineering
export DATA_PATH="/path/to/creditcard.csv"
export OUTPUT_PATH="features.parquet"
```

---

## Performance Expectations

| Metric | Value |
|--------|-------|
| Single inference latency | 15-30ms |
| Batch latency (32 samples) | 50-80ms |
| Per-sample latency (batch) | 2-3ms |
| Throughput (per instance) | 100-200 txn/s |
| P99 latency (single) | <100ms |
| Memory per pod | 1-2GB |
| CPU per pod | 0.5-1 CPU |

---

## Troubleshooting

### Issue: "Model not loaded"
```bash
# Check MLflow is running
curl http://localhost:5000

# Check model exists
mlflow models list

# Verify model URI
python -c "
import mlflow
mlflow.set_tracking_uri('http://localhost:5000')
print(mlflow.search_registered_models())
"
```

### Issue: High latency (>100ms)
```bash
# Check if using GPU
python -c "import torch; print(torch.cuda.is_available())"

# Reduce batch size or increase workers
export WORKERS=8

# Check resource usage
docker stats
# or
kubectl top pod -n anomaly-detection
```

### Issue: Kafka connection error
```bash
# Check Kafka is running
docker-compose ps

# Start Kafka stack
docker-compose --profile streaming up -d

# Check topic exists
kafka-topics --list --bootstrap-server localhost:9092
```

---

## Key Files Reference

| File | Purpose |
|------|---------|
| `train.py` | Model training with MLflow |
| `serve.py` | FastAPI inference service |
| `stream_processor.py` | Real-time Kafka consumer |
| `data/features.py` | Spark feature engineering |
| `test_service.py` | Load and performance testing |
| `model_registry.py` | Model versioning utilities |
| `Dockerfile` | Production inference image |
| `Dockerfile.training` | Training pipeline image |
| `docker-compose.yml` | Local development stack |
| `k8s/*.yaml` | Kubernetes deployment configs |

---

## Useful Links

- **MLflow UI**: http://localhost:5000
- **FastAPI Docs**: http://localhost:8000/docs
- **Prometheus**: http://localhost:9090
- **Kaggle Dataset**: https://www.kaggle.com/mlg-ulb/creditcardfraud

---

## Workflow Examples

### Train and Serve Workflow
```bash
# 1. Generate data
python generate_features.py

# 2. Train models
python train.py

# 3. Check MLflow
# Visit http://localhost:5000 to see runs

# 4. Register best model
python -c "
from model_registry import *
setup_mlflow()
register_model('run-id', 'isolation_forest_model', 'isolation-forest-baseline')
set_production_version('isolation-forest-baseline', 1)
"

# 5. Start service
python serve.py

# 6. Test predictions
python test_service.py
```

### Docker Development Workflow
```bash
# 1. Build images
make docker-build

# 2. Start stack
make docker-up

# 3. Check health
curl http://localhost:8000/health

# 4. Train (run training container)
docker-compose run --rm training

# 5. Test
make test

# 6. Cleanup
make docker-down
```

### Kubernetes Deployment Workflow
```bash
# 1. Build and push images
docker build -t registry/anomaly:v1 .
docker push registry/anomaly:v1

# 2. Update image refs in k8s/inference-service.yaml

# 3. Deploy
make k8s-deploy

# 4. Verify
kubectl get pods -n anomaly-detection

# 5. Port forward for testing
kubectl port-forward svc/inference-service 8000:80 -n anomaly-detection

# 6. Test
curl http://localhost:8000/health
```

---

## Tips & Best Practices

1. **Model Selection**: Use Isolation Forest for baseline, Autoencoder for complex patterns
2. **Batch Processing**: Use `/predict_batch` for throughput over latency
3. **Monitoring**: Check MLflow dashboard regularly for model drift
4. **Scaling**: Let HPA handle scaling; don't manually adjust replicas
5. **Resource Limits**: Monitor `kubectl top` to ensure pods have enough resources
6. **Caching**: Models are cached per pod; no need to reload between requests
7. **Error Handling**: Always check `"error"` field in responses
8. **Latency**: If P99 > 100ms, check resource contention or model size

---

## Kubernetes Support Commands

```bash
# Check all pods
kubectl get pods -A

# Describe pod for errors
kubectl describe pod <pod-name> -n anomaly-detection

# Stream logs
kubectl logs -f <pod-name> -n anomaly-detection

# Execute command in pod
kubectl exec -it <pod-name> -n anomaly-detection -- bash

# Check resource usage
kubectl top nodes
kubectl top pods -n anomaly-detection

# Check HPA status
kubectl get hpa -n anomaly-detection -w
```
