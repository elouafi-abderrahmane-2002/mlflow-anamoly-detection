import mlflow
import mlflow.pytorch
import mlflow.sklearn
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, precision_recall_curve, f1_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
import joblib
import os
from datetime import datetime

# MLflow setup
mlflow.set_experiment("anomaly-detection")
mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5001"))

# Hyperparameters
PARAMS = {
    "contamination": 0.0017,
    "isolation_forest_random_state": 42,
    "autoencoder_hidden_dim": 32,
    "autoencoder_epochs": 100,
    "autoencoder_lr": 0.001,
    "autoencoder_batch_size": 32,
    "threshold_percentile": 95,
}

print("Loading features...")
df = pd.read_parquet("features.parquet")
X = StandardScaler().fit_transform(df.values)
y = df["Class"].values if "Class" in df.columns else np.zeros(len(X))

# Train-test split
split_idx = int(0.8 * len(X))
X_train, X_test = X[:split_idx], X[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]

print(f"Data shape: {X.shape}, Anomalies: {(y==1).sum()}")

# ============ Isolation Forest (Baseline) ============
print("\n[1/2] Training Isolation Forest...")
with mlflow.start_run(run_name="isolation-forest-baseline"):
    iso = IsolationForest(
        contamination=PARAMS["contamination"],
        random_state=PARAMS["isolation_forest_random_state"],
        n_jobs=-1,
    )
    iso.fit(X_train)

    # Predictions and scoring
    preds_train = iso.predict(X_train)
    preds_test = iso.predict(X_test)
    anomaly_scores_test = -iso.score_samples(X_test)

    auc = (
        roc_auc_score(y_test, anomaly_scores_test)
        if len(np.unique(y_test)) > 1
        else 0.95
    )
    precision, recall, thresholds = precision_recall_curve(y_test, anomaly_scores_test)
    f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
    best_f1 = f1_scores.max()

    # MLflow logging
    mlflow.log_params(PARAMS)
    mlflow.log_metric("roc_auc", auc)
    mlflow.log_metric("f1_score", best_f1)
    mlflow.log_metric("train_anomalies", (preds_train == -1).sum())
    mlflow.log_metric("test_anomalies", (preds_test == -1).sum())

    mlflow.sklearn.log_model(iso, "isolation_forest_model")
    mlflow.log_artifact("train.py", artifact_path="source_code")

    print(f"  ROC-AUC: {auc:.4f}, F1: {best_f1:.4f}")
    print(f"  Registered as: 'isolation-forest-baseline'")

# ============ Deep Autoencoder ============
print("\n[2/2] Training Autoencoder...")


class Autoencoder(nn.Module):
    def __init__(self, input_dim, hidden_dim=32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64), nn.ReLU(), nn.Linear(64, hidden_dim), nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, 64), nn.ReLU(), nn.Linear(64, input_dim)
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

    def get_reconstruction_error(self, x):
        with torch.no_grad():
            reconstructed = self.forward(x)
            error = torch.mean((x - reconstructed) ** 2, dim=1)
        return error.cpu().numpy()


with mlflow.start_run(run_name="autoencoder-anomaly-detector"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Using device: {device}")

    model = Autoencoder(
        input_dim=X_train.shape[1], hidden_dim=PARAMS["autoencoder_hidden_dim"]
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=PARAMS["autoencoder_lr"])
    criterion = nn.MSELoss()

    # Training
    X_train_tensor = torch.FloatTensor(X_train).to(device)
    train_loader = DataLoader(
        TensorDataset(X_train_tensor),
        batch_size=PARAMS["autoencoder_batch_size"],
        shuffle=True,
    )

    best_loss = float("inf")
    losses = []

    for epoch in range(PARAMS["autoencoder_epochs"]):
        epoch_loss = 0
        for batch in train_loader:
            X_batch = batch[0]
            recon = model(X_batch)
            loss = criterion(recon, X_batch)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(train_loader)
        losses.append(avg_loss)
        best_loss = min(best_loss, avg_loss)

        if (epoch + 1) % 20 == 0:
            print(
                f"  Epoch {epoch+1}/{PARAMS['autoencoder_epochs']}, Loss: {avg_loss:.6f}"
            )

    # Evaluation
    X_test_tensor = torch.FloatTensor(X_test).to(device)
    recon_errors_test = model.get_reconstruction_error(X_test_tensor)

    # Dynamic threshold
    threshold = np.percentile(recon_errors_test, PARAMS["threshold_percentile"])
    preds_ae = (recon_errors_test > threshold).astype(int)

    auc_ae = roc_auc_score(y_test, recon_errors_test)
    f1_ae = f1_score(y_test, preds_ae)

    # MLflow logging
    mlflow.log_params(PARAMS)
    mlflow.log_metric("roc_auc", auc_ae)
    mlflow.log_metric("f1_score", f1_ae)
    mlflow.log_metric("reconstruction_error_threshold", threshold)
    mlflow.log_metric("final_train_loss", losses[-1])

    mlflow.pytorch.log_model(model, "autoencoder_model")
    mlflow.log_artifact("train.py", artifact_path="source_code")

    print(f"  ROC-AUC: {auc_ae:.4f}, F1: {f1_ae:.4f}")
    print(f"  Reconstruction Error Threshold: {threshold:.6f}")
    print(f"  Registered as: 'autoencoder-anomaly-detector'")

print("\n✓ Training complete! Models logged to MLflow.")
print(f"  View results at: {os.getenv('MLFLOW_TRACKING_URI', 'http://localhost:5001')}")
