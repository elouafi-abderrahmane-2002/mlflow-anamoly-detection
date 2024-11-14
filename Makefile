#!/bin/bash
# Makefile for development and deployment

.PHONY: help install dev train serve test docker-build docker-compose-up k8s-deploy clean

help:
	@echo "Anomaly Detection Pipeline - Commands:"
	@echo ""
	@echo "Development:"
	@echo "  make install          - Install dependencies"
	@echo "  make dev              - Start MLflow + generate features"
	@echo "  make train            - Train models"
	@echo "  make serve            - Start inference service"
	@echo "  make test             - Run service tests"
	@echo ""
	@echo "Docker:"
	@echo "  make docker-build     - Build Docker images"
	@echo "  make docker-up        - Start Docker Compose stack"
	@echo "  make docker-down      - Stop Docker Compose stack"
	@echo ""
	@echo "Kubernetes:"
	@echo "  make k8s-deploy       - Deploy to Kubernetes"
	@echo "  make k8s-logs         - View K8s logs"
	@echo ""
	@echo "Cleanup:"
	@echo "  make clean            - Remove generated files"
	@echo "  make clean-mlflow     - Clean MLflow data"

install:
	@echo "Installing dependencies..."
	pip install -r requirements.txt

dev:
	@echo "Starting MLflow server..."
	mlflow server --host 0.0.0.0 --port 6000 &
	sleep 2
	@echo "Generating sample features..."
	python generate_features.py
	@echo "✓ Ready for training! Run: make train"

train:
	@echo "Training models..."
	python train.py

serve:
	@echo "Starting inference service..."
	python serve.py

test:
	@echo "Testing service..."
	python test_service.py --test all

docker-build:
	@echo "Building Docker images..."
	docker build -t mlflow-anomaly-detection:latest .
	docker build -f Dockerfile.training -t mlflow-anomaly-detection-training:latest .
	@echo "✓ Images built"

docker-up:
	@echo "Starting Docker Compose stack..."
	docker-compose up -d
	@echo "✓ Services running"
	@echo "  MLflow: http://localhost:5000"
	@echo "  Inference: http://localhost:8000"
	@echo "  API Docs: http://localhost:8000/docs"

docker-down:
	@echo "Stopping Docker Compose stack..."
	docker-compose down -v

k8s-deploy:
	@echo "Deploying to Kubernetes..."
	kubectl apply -f k8s/namespace-config.yaml
	kubectl apply -f k8s/inference-service.yaml
	kubectl apply -f k8s/training-pipeline.yaml
	@echo "✓ Deployed to anomaly-detection namespace"
	@echo ""
	@echo "Verify deployment:"
	@echo "  kubectl get pods -n anomaly-detection"
	@echo "  kubectl get svc -n anomaly-detection"

k8s-logs:
	@echo "MLflow logs:"
	kubectl logs -f -n anomaly-detection -l app=mlflow
	@echo ""
	@echo "Inference logs:"
	kubectl logs -f -n anomaly-detection -l app=inference

clean:
	@echo "Cleaning up..."
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	rm -rf .pytest_cache build dist *.egg-info
	@echo "✓ Clean"

clean-mlflow:
	@echo "Cleaning MLflow data..."
	rm -rf mlruns mlflow.db
	@echo "✓ MLflow data cleaned"

.DEFAULT_GOAL := help
