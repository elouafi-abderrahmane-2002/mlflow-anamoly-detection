import os
import time
import logging
from typing import List
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import numpy as np
import mlflow.pyfunc
import joblib
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import uvicorn

# Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ============ Model Cache (for <100ms latency) ============
class ModelCache:
    def __init__(self):
        self.model = None
        self.scaler = None
        self.model_type = None
        self.threshold = None
        self.loaded_at = None

    def load_model(self, model_uri: str, model_name: str = "isolation_forest"):
        """Load model from MLflow with caching"""
        try:
            logger.info(f"Loading model from {model_uri}...")
            self.model = mlflow.pyfunc.load_model(model_uri)
            self.model_type = model_name
            self.loaded_at = time.time()
            logger.info(f"✓ Model loaded successfully (type: {model_name})")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise


model_cache = ModelCache()


# ============ Lifespan Events ============
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5001"))
    model_uri = os.getenv("MODEL_URI", "")

    if model_uri:
        try:
            model_cache.load_model(model_uri)
            logger.info(f"✓ Model loaded from {model_uri}")
        except Exception as e:
            logger.warning(f"Model loading failed: {e}. Starting in demo mode.")
    else:
        logger.info(
            "No MODEL_URI provided. Starting in demo mode with mock predictions."
        )

    yield

    # Cleanup
    logger.info("Shutting down...")


# ============ FastAPI App ============
app = FastAPI(
    title="Anomaly Detection Service",
    description="Real-time fraud detection with <100ms latency",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============ Pydantic Models ============
class TransactionFeatures(BaseModel):
    """Input features for anomaly detection"""

    amt_z: float = Field(..., description="Standardized amount")
    time_since_last: float = Field(..., description="Time since last transaction")
    amt_ma_5: float = Field(..., description="5-period moving average")


class Transaction(BaseModel):
    """Single transaction for prediction"""

    transaction_id: str
    features: TransactionFeatures


class BatchTransactions(BaseModel):
    """Batch of transactions for efficient processing"""

    transactions: List[Transaction]


class PredictionResponse(BaseModel):
    """Prediction response"""

    transaction_id: str
    anomaly_score: float
    is_anomaly: bool
    confidence: float
    latency_ms: float


class BatchPredictionResponse(BaseModel):
    """Batch prediction response"""

    predictions: List[PredictionResponse]
    total_latency_ms: float


# ============ Health Check ============
@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": model_cache.model is not None,
        "model_type": model_cache.model_type,
        "uptime_seconds": (
            time.time() - model_cache.loaded_at if model_cache.loaded_at else None
        ),
    }


# ============ Single Prediction ============
@app.post("/predict", response_model=PredictionResponse)
async def predict(transaction: Transaction):
    """
    Predict anomaly for a single transaction.

    **Target latency: <100ms**
    """
    start_time = time.time()

    if model_cache.model is None:
        # Demo mode: return mock prediction
        latency_ms = (time.time() - start_time) * 1000
        return PredictionResponse(
            transaction_id=transaction.transaction_id,
            anomaly_score=np.random.random() * 0.3,  # Low scores in demo
            is_anomaly=False,
            confidence=0.5,
            latency_ms=latency_ms,
        )

    try:
        # Prepare features
        features = np.array(
            [
                [
                    transaction.features.amt_z,
                    transaction.features.time_since_last,
                    transaction.features.amt_ma_5,
                ]
            ],
            dtype=np.float32,
        )

        # Inference
        if model_cache.model_type == "isolation_forest":
            anomaly_score = float(-model_cache.model.predict(features)[0])
            is_anomaly = anomaly_score > 0.5
            confidence = abs(anomaly_score)
        else:
            # Autoencoder fallback
            anomaly_score = float(model_cache.model.predict(features)[0])
            is_anomaly = anomaly_score > 0.1
            confidence = min(anomaly_score, 1.0)

        latency_ms = (time.time() - start_time) * 1000

        # Warn if exceeding latency target
        if latency_ms > 100:
            logger.warning(f"Latency exceeded 100ms: {latency_ms:.2f}ms")

        return PredictionResponse(
            transaction_id=transaction.transaction_id,
            anomaly_score=anomaly_score,
            is_anomaly=is_anomaly,
            confidence=confidence,
            latency_ms=latency_ms,
        )

    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ============ Batch Prediction ============
@app.post("/predict_batch", response_model=BatchPredictionResponse)
async def predict_batch(batch: BatchTransactions):
    """
    Predict anomalies for multiple transactions.

    **Optimized for throughput with batched processing**
    """
    start_time = time.time()

    if model_cache.model is None:
        # Demo mode: return mock predictions
        predictions = []
        for tx in batch.transactions:
            predictions.append(
                PredictionResponse(
                    transaction_id=tx.transaction_id,
                    anomaly_score=np.random.random() * 0.3,
                    is_anomaly=False,
                    confidence=0.5,
                    latency_ms=0,
                )
            )

        total_latency_ms = (time.time() - start_time) * 1000
        return BatchPredictionResponse(
            predictions=predictions, total_latency_ms=total_latency_ms
        )

    try:
        # Prepare batch features
        features_list = []
        for tx in batch.transactions:
            features_list.append(
                [tx.features.amt_z, tx.features.time_since_last, tx.features.amt_ma_5]
            )

        features = np.array(features_list, dtype=np.float32)

        # Batch inference
        if model_cache.model_type == "isolation_forest":
            scores = -model_cache.model.predict(features)
            anomaly_scores = scores
            is_anomalies = scores > 0.5
            confidences = np.abs(scores)
        else:
            scores = model_cache.model.predict(features)
            anomaly_scores = scores
            is_anomalies = scores > 0.1
            confidences = np.minimum(scores, 1.0)

        # Build responses
        predictions = []
        for i, tx in enumerate(batch.transactions):
            predictions.append(
                PredictionResponse(
                    transaction_id=tx.transaction_id,
                    anomaly_score=float(anomaly_scores[i]),
                    is_anomaly=bool(is_anomalies[i]),
                    confidence=float(confidences[i]),
                    latency_ms=0,  # Per-transaction latency not tracked in batch
                )
            )

        total_latency_ms = (time.time() - start_time) * 1000

        # Throughput stats
        avg_latency = total_latency_ms / len(batch.transactions)
        logger.info(
            f"Batch prediction: {len(batch.transactions)} txns in {total_latency_ms:.2f}ms (avg: {avg_latency:.2f}ms/txn)"
        )

        return BatchPredictionResponse(
            predictions=predictions, total_latency_ms=total_latency_ms
        )

    except Exception as e:
        logger.error(f"Batch prediction failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ============ Metrics ============
@app.get("/metrics")
async def metrics():
    """Model and performance metrics"""
    return {
        "model_type": model_cache.model_type,
        "model_loaded": model_cache.model is not None,
        "service_version": "1.0.0",
        "target_latency_ms": 100,
    }


if __name__ == "__main__":
    port = int(os.getenv("PORT", 8080))
    workers = int(os.getenv("WORKERS", 4))

    logger.info(f"Starting service on port {port} with {workers} workers...")
    uvicorn.run(
        "serve:app",
        host="0.0.0.0",
        port=port,
        workers=workers,
        log_level="info",
        access_log=True,
    )
