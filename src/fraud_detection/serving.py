"""Scoring transactions from a kinesis event"""

import base64
import json
from pathlib import Path

import mlflow
import pandas as pd
from sklearn.pipeline import Pipeline

from fraud_detection.features import build_features


def load(model_uri: str) -> tuple[Pipeline, dict]:
    model_dir = Path(mlflow.artifacts.download_artifacts(artifact_uri=model_uri))
    model = mlflow.sklearn.load_model(str(model_dir))
    serving = json.loads((model_dir / "serving.json").read_text())
    return model, serving


def decode(event: dict) -> list[dict]:
    return [json.loads(base64.b64decode(record["kinesis"]["data"])) for record in event["Records"]]


def score(transactions: list[dict], model: Pipeline, serving: dict) -> list[dict]:
    df = pd.DataFrame(transactions)
    scores = model.predict_proba(build_features(df))[:, 1]
    return [
        {
            "trans_num": trans_num,
            "fraud_score": float(s),
            "flagged": bool(s >= serving["threshold"]),
            "model_version": serving["model_version"],
        }
        for trans_num, s in zip(df["trans_num"], scores)
    ]