# 📡 Pipeline Détection d'Anomalies — MLflow + Isolation Forest + FastAPI

Un modèle de détection d'anomalies qui marche en notebook, c'est bien.
Un modèle traçable, versionné, déployé en API avec un historique complet
des expériences et une procédure de promotion Staging → Production, c'est utile.

Ce projet implémente un framework modulaire de détection d'anomalies avec
MLflow pour la traçabilité complète et FastAPI pour le serving en production
avec une latence inférieure à 100ms.

---

## Architecture MLOps

```
  Données brutes
  (CSV, capteurs IoT, logs, signaux auto...)
          │
          │  Preprocessing + Feature Engineering
          ▼
  ┌──────────────────────────────────────────────────┐
  │                  Training Pipeline               │
  │               (train.py + config.yaml)           │
  │                                                  │
  │  ┌──────────────┐    ┌────────────────────────┐  │
  │  │ Dataset      │    │  MLflow Tracking       │  │
  │  │ Adapter      │    │                        │  │
  │  │              │    │  mlflow.log_param()    │  │
  │  │ Feature      │    │  mlflow.log_metric()   │  │
  │  │ Extractors   │    │  mlflow.log_artifact() │  │
  │  │              │    │  mlflow.sklearn.log_   │  │
  │  │ Isolation    │    │    model()             │  │
  │  │ Forest       │    │                        │  │
  │  └──────────────┘    └────────────────────────┘  │
  └──────────────────────────────────────────────────┘
          │
          │  mlflow models promote
          ▼
  ┌──────────────────────────────────────────────────┐
  │                 Model Registry                   │
  │                                                  │
  │  Version 1 → Staging                            │
  │  Version 2 → Production  ← actif                │
  │  Version 3 → Archived                           │
  └──────────────────────────────────────────────────┘
          │
          │  mlflow.pyfunc.load_model()
          ▼
  ┌──────────────────────────────────────────────────┐
  │              FastAPI Inference Server            │
  │                                                  │
  │  POST /predict  → { score: 0.87, anomaly: true } │
  │  GET  /health   → { status: "ok", model: "v2" }  │
  │  GET  /metrics  → { latency_p99: "94ms", ... }  │
  │                                                  │
  │  Latence p99 : < 100ms                          │
  └──────────────────────────────────────────────────┘
```

---

## Training avec traçabilité MLflow complète

```python
import mlflow
import mlflow.sklearn
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
import yaml, json

def train(config_path: str = "config.yaml"):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    # Chargement et preprocessing des données
    X_train, X_test, y_test = load_and_split(cfg)

    mlflow.set_experiment(cfg['experiment_name'])

    with mlflow.start_run(run_name=f"isolation_forest_{cfg['version']}"):

        # Logguer les hyperparamètres
        mlflow.log_params({
            "n_estimators":  cfg['model']['n_estimators'],
            "max_samples":   cfg['model']['max_samples'],
            "contamination": cfg['model']['contamination'],
            "dataset":       cfg['data']['source']
        })

        # Entraînement
        model = IsolationForest(
            n_estimators  = cfg['model']['n_estimators'],   # 100
            max_samples   = cfg['model']['max_samples'],    # 256
            contamination = cfg['model']['contamination'],  # 0.05
            random_state  = 42
        )
        model.fit(X_train)

        # Évaluation
        scores    = model.decision_function(X_test)
        auc_score = roc_auc_score(y_test, scores)

        # Logguer les métriques
        mlflow.log_metrics({
            "roc_auc":   round(auc_score, 4),
            "threshold": float(model.offset_)
        })

        # Enregistrer le modèle dans le registry
        mlflow.sklearn.log_model(
            model,
            "model",
            registered_model_name="anomaly-detector"
        )

        print(f"ROC-AUC: {auc_score:.4f} | Run ID: {mlflow.active_run().info.run_id}")
```

---

## Promotion Staging → Production

```python
from mlflow.tracking import MlflowClient

client = MlflowClient()

# Voir toutes les versions
for mv in client.search_model_versions("name='anomaly-detector'"):
    print(f"v{mv.version} → {mv.current_stage} | ROC-AUC: {mv.tags.get('roc_auc')}")

# Promouvoir la version 3 en production
client.transition_model_version_stage(
    name    = "anomaly-detector",
    version = 3,
    stage   = "Production"
)

# Archiver l'ancienne version
client.transition_model_version_stage(
    name    = "anomaly-detector",
    version = 2,
    stage   = "Archived"
)
```

---

## API FastAPI — serving < 100ms

```python
from fastapi import FastAPI
import mlflow.pyfunc
import pandas as pd
import time

app   = FastAPI()
model = mlflow.pyfunc.load_model("models:/anomaly-detector/Production")

@app.post("/predict")
async def predict(features: dict):
    start = time.time()

    df    = pd.DataFrame([features])
    score = model.predict(df)[0]            # -1 = anomalie, 1 = normal
    raw   = model._model_impl.decision_function(df)[0]

    latency_ms = (time.time() - start) * 1000

    return {
        "anomaly":    bool(score == -1),
        "score":      float(raw),            # score de confiance
        "latency_ms": round(latency_ms, 2)
    }

@app.get("/health")
async def health():
    return {"status": "ok", "model": "anomaly-detector/Production"}
```

---

## Docker + déploiement

```bash
# Démarrer MLflow UI + API
mlflow server --backend-store-uri ./mlruns --port 5001 &
uvicorn serve:app --host 0.0.0.0 --port 8080 &

# Test rapide
curl -X POST http://localhost:8080/predict \
  -H "Content-Type: application/json" \
  -d '{"feature_1": 2.3, "feature_2": -0.8, "feature_3": 5.1}'

# → {"anomaly": true, "score": -0.23, "latency_ms": 47.3}
```

---

## Ce que j'ai appris

Le paramètre `contamination` d'Isolation Forest est le plus critique et le moins
intuitif. Il définit la proportion attendue d'anomalies dans les données d'entraînement.
Trop bas : le modèle ne détecte presque rien. Trop haut : trop de faux positifs.
Sur des données automobiles réelles (fiabilité, cohérence de valeur), cette proportion
est rarement connue à l'avance — ce qui justifie de faire tourner plusieurs runs MLflow
avec différentes valeurs de `contamination` et de comparer les ROC-AUC pour choisir.

C'est exactement le cas d'usage pour lequel MLflow experiment tracking a été conçu.

---

*Projet réalisé dans le cadre de ma formation ingénieur — ENSET Mohammedia*
*Par **Abderrahmane Elouafi** · [LinkedIn](https://www.linkedin.com/in/abderrahmane-elouafi-43226736b/) · [Portfolio](https://my-first-porfolio-six.vercel.app/)*
