"""Export the champion model with its serving metadata."""

import argparse
import json
import os
from pathlib import Path

import mlflow
from mlflow import MlflowClient

from fraud_detection.promote import ALIAS, MODEL_NAME


def export(dst: str) -> Path:
    version = MlflowClient().get_model_version_by_alias(MODEL_NAME, ALIAS)
    model_dir = Path(mlflow.artifacts.download_artifacts(artifact_uri=f"models:/{MODEL_NAME}/{version.version}", dst_path=dst))
    serving = {"model_version": version.version, "threshold": float(version.tags["threshold"])}
    (model_dir / "serving.json").write_text(json.dumps(serving))
    return model_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Export the champion model for serving.")
    parser.add_argument("--dst", default="models/champion")
    args = parser.parse_args()

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    print(export(args.dst))


if __name__ == "__main__":
    main()