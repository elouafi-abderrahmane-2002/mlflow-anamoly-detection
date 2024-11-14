"""
Real-time anomaly detection consumer for Kafka transactions.

Processes incoming transactions from Kafka, detects anomalies using the trained model,
and outputs results to another Kafka topic with <100ms latency.
"""

import os
import json
import time
import logging
from typing import Dict, Any
from datetime import datetime
from dataclasses import dataclass

from kafka import KafkaConsumer, KafkaProducer
from kafka.errors import KafkaError
import mlflow.pyfunc
import numpy as np
from sklearn.preprocessing import StandardScaler

# Logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


# Configuration
@dataclass
class Config:
    kafka_brokers: str = os.getenv("KAFKA_BROKERS", "localhost:9092").split(",")
    input_topic: str = os.getenv("KAFKA_INPUT_TOPIC", "transactions")
    output_topic: str = os.getenv("KAFKA_OUTPUT_TOPIC", "anomalies")
    model_uri: str = os.getenv(
        "MODEL_URI", "runs:/699de89f5c4e4e1fb1e9c4f32b41e7e2/isolation_forest_model"
    )
    mlflow_uri: str = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5001")
    batch_size: int = int(os.getenv("BATCH_SIZE", "32"))
    threshold: float = float(os.getenv("ANOMALY_THRESHOLD", "0.5"))
    group_id: str = os.getenv("CONSUMER_GROUP_ID", "anomaly-detection-group")
    auto_offset_reset: str = "earliest"


# Global model cache
model_cache = None


def load_model(config: Config):
    """Load model from MLflow with error handling"""
    global model_cache
    try:
        logger.info(f"Loading model from {config.model_uri}...")
        mlflow.set_tracking_uri(config.mlflow_uri)
        model_cache = mlflow.pyfunc.load_model(config.model_uri)
        logger.info("✓ Model loaded successfully")
        return True
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        return False


def process_transaction(
    transaction_json: str, model, config: Config, start_time: float
) -> Dict[str, Any]:
    """
    Process a single transaction for anomaly detection.

    Expected input JSON format:
    {
        "transaction_id": "str",
        "timestamp": "ISO8601",
        "amt_z": float,
        "time_since_last": float,
        "amt_ma_5": float
    }
    """
    try:
        # Parse transaction
        tx = json.loads(transaction_json)

        # Extract features
        features = np.array(
            [
                [
                    float(tx.get("amt_z", 0)),
                    float(tx.get("time_since_last", 0)),
                    float(tx.get("amt_ma_5", 0)),
                ]
            ],
            dtype=np.float32,
        )

        # Inference
        anomaly_score = float(-model.predict(features)[0])
        is_anomaly = anomaly_score > config.threshold
        latency_ms = (time.time() - start_time) * 1000

        # Prepare output
        result = {
            "transaction_id": tx.get("transaction_id", "unknown"),
            "timestamp": tx.get("timestamp", datetime.utcnow().isoformat()),
            "anomaly_score": round(anomaly_score, 4),
            "is_anomaly": is_anomaly,
            "latency_ms": round(latency_ms, 2),
            "model_version": "v1.0",
            "detection_time": datetime.utcnow().isoformat(),
        }

        # Warn if exceeding latency target
        if latency_ms > 100:
            logger.warning(
                f"Latency exceeded 100ms: {latency_ms:.2f}ms for {tx.get('transaction_id')}"
            )

        return result

    except Exception as e:
        logger.error(f"Error processing transaction: {e}")
        return {
            "error": str(e),
            "transaction_data": transaction_json,
            "detection_time": datetime.utcnow().isoformat(),
        }


def batch_process_transactions(batch: list, model, config: Config) -> list:
    """Process a batch of transactions for efficiency"""
    results = []

    try:
        # Parse and extract features from all transactions
        features_list = []
        tx_list = []
        times = []

        for message in batch:
            start = time.time()
            try:
                tx = json.loads(message.value.decode("utf-8"))
                tx_list.append(tx)
                times.append(start)

                features_list.append(
                    [
                        float(tx.get("amt_z", 0)),
                        float(tx.get("time_since_last", 0)),
                        float(tx.get("amt_ma_5", 0)),
                    ]
                )
            except Exception as e:
                logger.error(f"Failed to parse message: {e}")
                continue

        if not features_list:
            return []

        # Batch inference
        features = np.array(features_list, dtype=np.float32)
        anomaly_scores = -model.predict(features)

        # Prepare results
        for i, tx in enumerate(tx_list):
            latency_ms = (time.time() - times[i]) * 1000

            result = {
                "transaction_id": tx.get("transaction_id", f"tx_{i}"),
                "timestamp": tx.get("timestamp", datetime.utcnow().isoformat()),
                "anomaly_score": round(float(anomaly_scores[i]), 4),
                "is_anomaly": float(anomaly_scores[i]) > config.threshold,
                "latency_ms": round(latency_ms, 2),
                "model_version": "v1.0",
                "detection_time": datetime.utcnow().isoformat(),
            }
            results.append(result)

        return results

    except Exception as e:
        logger.error(f"Batch processing error: {e}")
        return []


def delivery_report(err, msg):
    """Callback for Kafka producer"""
    if err is not None:
        logger.error(f"Message delivery failed: {err}")
    else:
        logger.debug(f"Message delivered to {msg.topic()} [{msg.partition()}]")


def run_consumer(config: Config):
    """Main consumer loop"""

    # Load model
    if not load_model(config):
        logger.error("Failed to load model. Exiting.")
        return

    # Initialize Kafka consumer
    logger.info(f"Connecting to Kafka brokers: {config.kafka_brokers}")
    consumer = KafkaConsumer(
        config.input_topic,
        bootstrap_servers=config.kafka_brokers,
        group_id=config.group_id,
        auto_offset_reset=config.auto_offset_reset,
        value_deserializer=lambda m: m,
        max_poll_records=config.batch_size,
        session_timeout_ms=30000,
        heartbeat_interval_ms=10000,
    )

    # Initialize Kafka producer for results
    producer = KafkaProducer(
        bootstrap_servers=config.kafka_brokers,
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
        compression_type="gzip",
    )

    logger.info(f"Consumer started. Listening to topic: {config.input_topic}")
    logger.info(f"Results will be published to: {config.output_topic}")

    batch = []
    batch_start_time = time.time()
    processed_count = 0
    anomaly_count = 0
    error_count = 0

    try:
        for message in consumer:
            batch_start = time.time()

            # Process single message
            result = process_transaction(
                message.value.decode("utf-8"), model_cache, config, batch_start
            )

            # Publish result
            try:
                producer.send(
                    config.output_topic, value=result, callback=delivery_report
                )

                processed_count += 1
                if result.get("is_anomaly"):
                    anomaly_count += 1
                    logger.warning(
                        f"🚨 Anomaly detected: {result.get('transaction_id')} (score: {result.get('anomaly_score')})"
                    )

                # Log stats every 1000 transactions
                if processed_count % 1000 == 0:
                    elapsed = time.time() - batch_start_time
                    throughput = processed_count / elapsed
                    logger.info(
                        f"Processed: {processed_count} | "
                        f"Anomalies: {anomaly_count} | "
                        f"Throughput: {throughput:.1f} txn/s"
                    )

            except KafkaError as e:
                logger.error(f"Failed to produce message: {e}")
                error_count += 1

    except KeyboardInterrupt:
        logger.info("Consumer interrupted by user")

    finally:
        # Cleanup
        logger.info(
            f"Shutting down. Processed {processed_count} transactions, {anomaly_count} anomalies detected"
        )
        consumer.close()
        producer.flush()
        producer.close()


if __name__ == "__main__":
    config = Config()
    logger.info(f"Configuration: {config}")
    run_consumer(config)
