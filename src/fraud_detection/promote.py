"""Register a trained model and promote it to champion if it beats the current one."""

import argparse
import os

import mlflow
from mlflow import MlflowClient
from sklearn.metrics import average_precision_score

from fraud_detection.data import filter_period, load_raw
from fraud_detection.features import TARGET, build_features

MODEL_NAME = "fraud-detection"
ALIAS = "champion"

MIN_IMPROVEMENT = 0.005

def promote(run_id: str) -> bool:
    client = MlflowClient()
    run = client.get_run(run_id)
    challenger_pr_auc = run.data.metrics["pr_auc"]

    version = mlflow.register_model(f"runs:/{run_id}/model", MODEL_NAME)
    client.set_model_version_tag(MODEL_NAME, version.version, "threshold", str(run.data.metrics["best_f1_threshold"]))

    if ALIAS not in client.get_registered_model(MODEL_NAME).aliases:
        client.set_registered_model_alias(MODEL_NAME, ALIAS, version.version)
        print(f"no {ALIAS} yet, version {version.version} promoted")
        return True

    val_df = filter_period(load_raw(), run.data.params["val_start"], run.data.params["val_end"])
    champion = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{ALIAS}")
    champion_pr_auc = average_precision_score(val_df[TARGET], champion.predict_proba(build_features(val_df))[:, 1])

    print(f"challenger PR-AUC {challenger_pr_auc:.4f}, {ALIAS} PR-AUC {champion_pr_auc:.4f}")
    if challenger_pr_auc <= champion_pr_auc + MIN_IMPROVEMENT:
        return False

    client.set_registered_model_alias(MODEL_NAME, ALIAS, version.version)
    print(f"version {version.version} promoted to {ALIAS}")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Register a trained model and promote it if it beats the champion.")
    parser.add_argument("run_id")
    args = parser.parse_args()

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    promote(args.run_id)


if __name__ == "__main__":
    main()