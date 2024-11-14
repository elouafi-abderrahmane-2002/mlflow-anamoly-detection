"""
Test client for the anomaly detection service.

Includes functions for:
- Single predictions
- Batch predictions
- Load testing
- Latency measurements
"""

import time
import requests
import json
from typing import List, Dict, Any
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse

BASE_URL = "http://localhost:8080"


def generate_sample_transaction(tx_id: str) -> Dict[str, Any]:
    """Generate a random sample transaction"""
    return {
        "transaction_id": tx_id,
        "features": {
            "amt_z": float(np.random.randn()),
            "time_since_last": float(np.random.exponential(5)),
            "amt_ma_5": float(np.random.gamma(2, 50)),
        },
    }


def test_single_prediction(num_tests: int = 10):
    """Test single prediction endpoint"""
    print(f"\n{'='*60}")
    print("Testing Single Prediction Endpoint")
    print(f"{'='*60}")

    latencies = []
    errors = 0

    for i in range(num_tests):
        tx = generate_sample_transaction(f"tx_{i}")

        try:
            start = time.time()
            response = requests.post(f"{BASE_URL}/predict", json=tx, timeout=5)
            latency = (time.time() - start) * 1000

            if response.status_code == 200:
                result = response.json()
                latencies.append(latency)
                is_anomaly = "🚨" if result.get("is_anomaly") else "✓"
                print(
                    f"  {is_anomaly} tx_{i}: score={result.get('anomaly_score'):.4f}, latency={latency:.2f}ms"
                )
            else:
                print(f"  ✗ tx_{i}: HTTP {response.status_code}")
                errors += 1

        except Exception as e:
            print(f"  ✗ tx_{i}: {str(e)}")
            errors += 1

    # Stats
    print(f"\nResults:")
    print(f"  Total: {num_tests} | Success: {num_tests - errors} | Errors: {errors}")
    if latencies:
        print(
            f"  Latency (ms): Min={min(latencies):.2f}, Max={max(latencies):.2f}, Avg={np.mean(latencies):.2f}, P99={np.percentile(latencies, 99):.2f}"
        )


def test_batch_prediction(batch_size: int = 32, num_batches: int = 3):
    """Test batch prediction endpoint"""
    print(f"\n{'='*60}")
    print(f"Testing Batch Prediction Endpoint ({batch_size} samples/batch)")
    print(f"{'='*60}")

    total_latencies = []
    errors = 0

    for batch_idx in range(num_batches):
        transactions = [
            generate_sample_transaction(f"batch{batch_idx}_tx{i}")
            for i in range(batch_size)
        ]

        payload = {"transactions": transactions}

        try:
            start = time.time()
            response = requests.post(
                f"{BASE_URL}/predict_batch", json=payload, timeout=10
            )
            total_latency = (time.time() - start) * 1000

            if response.status_code == 200:
                result = response.json()
                preds = result.get("predictions", [])
                anomalies = sum(1 for p in preds if p.get("is_anomaly"))

                total_latencies.append(total_latency)
                avg_per_sample = total_latency / batch_size

                print(
                    f"  Batch {batch_idx}: {len(preds)} samples, {anomalies} anomalies, {total_latency:.2f}ms ({avg_per_sample:.2f}ms/sample)"
                )
            else:
                print(f"  Batch {batch_idx}: HTTP {response.status_code}")
                errors += 1

        except Exception as e:
            print(f"  Batch {batch_idx}: {str(e)}")
            errors += 1

    # Stats
    total_samples = batch_size * num_batches
    print(f"\nResults:")
    print(f"  Total samples: {total_samples} | Batches: {num_batches - errors}")
    if total_latencies:
        total_latency_all = sum(total_latencies)
        throughput = total_samples / (total_latency_all / 1000)
        print(f"  Throughput: {throughput:.1f} samples/sec")
        print(
            f"  Batch latency (ms): Min={min(total_latencies):.2f}, Max={max(total_latencies):.2f}, Avg={np.mean(total_latencies):.2f}"
        )


def test_concurrent_load(num_workers: int = 4, total_requests: int = 100):
    """Load test with concurrent requests"""
    print(f"\n{'='*60}")
    print(f"Load Testing ({num_workers} workers, {total_requests} requests)")
    print(f"{'='*60}")

    latencies = []
    errors = 0
    anomalies = 0

    def make_request(tx_id: int):
        try:
            tx = generate_sample_transaction(f"load_test_{tx_id}")
            start = time.time()
            response = requests.post(f"{BASE_URL}/predict", json=tx, timeout=5)
            latency = (time.time() - start) * 1000

            if response.status_code == 200:
                result = response.json()
                if result.get("is_anomaly"):
                    return latency, True
                return latency, False
            else:
                return None, None

        except Exception:
            return None, None

    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = [executor.submit(make_request, i) for i in range(total_requests)]

        for i, future in enumerate(as_completed(futures)):
            latency, is_anomaly = future.result()
            if latency is not None:
                latencies.append(latency)
                if is_anomaly:
                    anomalies += 1
            else:
                errors += 1

            if (i + 1) % 20 == 0:
                print(f"  Completed: {i + 1}/{total_requests}")

    # Stats
    print(f"\nResults:")
    print(f"  Successful: {len(latencies)} | Errors: {errors} | Anomalies: {anomalies}")
    if latencies:
        print(
            f"  Latency (ms): Min={min(latencies):.2f}, Max={max(latencies):.2f}, Avg={np.mean(latencies):.2f}"
        )
        print(
            f"  Percentiles: P50={np.percentile(latencies, 50):.2f}, P95={np.percentile(latencies, 95):.2f}, P99={np.percentile(latencies, 99):.2f}"
        )


def test_health_check():
    """Test health check endpoint"""
    print(f"\n{'='*60}")
    print("Testing Health Check Endpoint")
    print(f"{'='*60}")

    try:
        response = requests.get(f"{BASE_URL}/health", timeout=5)
        if response.status_code == 200:
            health = response.json()
            print(f"  Status: {health.get('status')}")
            print(f"  Model loaded: {health.get('model_loaded')}")
            print(f"  Model type: {health.get('model_type')}")
            print(f"  Uptime: {health.get('uptime_seconds'):.1f}s")
        else:
            print(f"  ✗ HTTP {response.status_code}")

    except Exception as e:
        print(f"  ✗ Connection error: {str(e)}")
        print(f"  Make sure the service is running at {BASE_URL}")


def main():
    parser = argparse.ArgumentParser(description="Test anomaly detection service")
    parser.add_argument("--url", default="http://localhost:8080", help="Service URL")
    parser.add_argument(
        "--test", choices=["health", "single", "batch", "load", "all"], default="all"
    )
    parser.add_argument(
        "--single-count", type=int, default=10, help="Number of single predictions"
    )
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--batch-count", type=int, default=3, help="Number of batches")
    parser.add_argument(
        "--load-workers", type=int, default=4, help="Number of concurrent workers"
    )
    parser.add_argument(
        "--load-requests", type=int, default=100, help="Total load test requests"
    )

    args = parser.parse_args()
    global BASE_URL
    BASE_URL = args.url

    print(f"\n🚀 Testing Anomaly Detection Service")
    print(f"   URL: {BASE_URL}\n")

    tests = {
        "health": test_health_check,
        "single": lambda: test_single_prediction(args.single_count),
        "batch": lambda: test_batch_prediction(args.batch_size, args.batch_count),
        "load": lambda: test_concurrent_load(args.load_workers, args.load_requests),
    }

    if args.test == "all":
        for name, test_func in tests.items():
            test_func()
    else:
        tests[args.test]()

    print(f"\n✓ Testing complete!\n")


if __name__ == "__main__":
    main()
