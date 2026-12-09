"""Train the fraud model on a time window and log it to MLflow."""

import argparse
import os

import mlflow
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from fraud_detection.data import SPLITS, filter_period, load_raw
from fraud_detection.features import CATEGORICAL_FEATURES, TARGET, build_features

EXPERIMENT_NAME = "fraud-detection"

# Tuned in notebooks/experiments.ipynb. n_estimators is fixed instead of early stopping,
# so the validation window stays unseen and can be used to compare with the champion.
PARAMS = {
    "n_estimators": 1391,
    "learning_rate": 0.013750934854746143,
    "num_leaves": 15,
    "min_child_samples": 182,
    "reg_lambda": 0.01808483379530341,
    "subsample": 0.7699330023136401,
    "subsample_freq": 1,
    "random_state": 123,
    "verbose": -1,
}

SKOPS_TRUSTED_TYPES = [
    "numpy.dtype",
    "collections.OrderedDict",
    "lightgbm.basic.Booster",
    "lightgbm.sklearn.LGBMClassifier",
]


def build_pipeline() -> Pipeline:
    encoder = ColumnTransformer(
        [("category", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1), CATEGORICAL_FEATURES)],
        remainder="passthrough",
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
    return Pipeline([("prep", encoder), ("model", LGBMClassifier(**PARAMS))])


def evaluate(y_true, y_score) -> dict[str, float]:
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    best = f1[:-1].argmax()  # the last point of the curve has no threshold
    return {
        "pr_auc": average_precision_score(y_true, y_score),
        "roc_auc": roc_auc_score(y_true, y_score),
        "best_f1": f1[best],
        "best_f1_threshold": thresholds[best],
    }


def train(train_start: str, val_start: str, val_end: str) -> str:
    raw = load_raw()
    train_df = filter_period(raw, train_start, val_start)
    val_df = filter_period(raw, val_start, val_end)
    X_train, y_train = build_features(train_df), train_df[TARGET]
    X_val, y_val = build_features(val_df), val_df[TARGET]

    pipeline = build_pipeline()
    with mlflow.start_run(run_name="train") as run:
        pipeline.fit(X_train, y_train, model__categorical_feature=CATEGORICAL_FEATURES)
        metrics = evaluate(y_val, pipeline.predict_proba(X_val)[:, 1])

        mlflow.log_params(PARAMS)
        mlflow.log_params({
            "features": list(X_train.columns),
            "train_start": train_start,
            "val_start": val_start,
            "val_end": val_end,
            "train_rows": len(train_df),
            "val_rows": len(val_df),
        })
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(
            pipeline,
            name="model",
            input_example=X_val.head(5),
            pyfunc_predict_fn="predict_proba",
            skops_trusted_types=SKOPS_TRUSTED_TYPES,
        )
    return run.info.run_id


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the fraud model and log it to MLflow.")
    parser.add_argument("--train-start", default=SPLITS["train"][0])
    parser.add_argument("--val-start", default=SPLITS["val"][0])
    parser.add_argument("--val-end", default=SPLITS["val"][1])
    args = parser.parse_args()

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    mlflow.set_experiment(EXPERIMENT_NAME)
    run_id = train(args.train_start, args.val_start, args.val_end)
    print(f"run_id: {run_id}")


if __name__ == "__main__":
    main()