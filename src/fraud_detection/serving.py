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


def score(transactions: list[dict], model: Pipeline, serving: dict) -> pd.DataFrame:
    df = pd.DataFrame(transactions)
    features = build_features(df)
    scores = model.predict_proba(features)[:, 1]
    return features.assign(
        trans_num=df["trans_num"],
        trans_date_trans_time=df["trans_date_trans_time"],
        fraud_score=scores,
        flagged=scores >= serving["threshold"],
        model_version=serving["model_version"],
    )