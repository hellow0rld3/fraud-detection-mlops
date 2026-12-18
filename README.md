# Credit Card Fraud Detection — End-to-End MLOps

Real-time fraud scoring on a stream of card transactions: experiment tracking, a model registry, scheduled retraining with champion/challenger promotion, and serverless streaming inference on AWS provisioned with Terraform.

- **0.907 PR-AUC on a held-out future quarter**: catches 81% of fraud with 0.065% false alarms (~13 alerts/day)
- **Monthly retraining in Airflow**: a challenger replaces the champion only if it beats seed-to-seed noise (2 promotions in 6 runs)
- **Kinesis → Lambda → S3 on AWS**: ~115 ms per batch of 500 transactions; features and scores logged for monitoring

## Architecture

```mermaid
flowchart LR
    subgraph local["Local · Docker Compose"]
        airflow["Airflow<br/>monthly DAG"] --> train["train"] --> mlflow[("MLflow<br/>tracking + registry")]
        airflow --> promote["promote<br/>champion vs challenger"] <--> mlflow
    end
    subgraph aws["AWS · Terraform"]
        kinesis["Kinesis"] -->|"batches ≤ 500"| lambda["Lambda<br/>container"] --> preds[("S3<br/>predictions")]
        model[("S3<br/>champion")] -.->|"cold start"| lambda
    end
    mlflow -->|export| model
    producer["produce.py<br/>replays 2020-H2"] --> kinesis
```

## Key decisions

- **Time-based split and PR-AUC.** Train 2019, validate 2020 Q1, test 2020 Q2, stream 2020 H2. With 0.5% fraud, accuracy is meaningless.
- **Tuned LightGBM** (0.914 validation PR-AUC) over random forest (0.899) and logistic regression (0.251, which cannot model the category × amount interaction).
- **Card-history features not deployed (yet).** They add +0.065 PR-AUC offline but need an online state store and per-card ordering; the deployed model is stateless.
- **Age kept, gender dropped.** Age is a proxy for spending profile (−0.054 PR-AUC without it); a real deployment would need a fairness review.
- **One `build_features` for training and serving**, so there is no training–serving skew.

Details: [EDA](notebooks/eda.ipynb) · [experiments](notebooks/experiments.ipynb)

## Results

**Test set (2020 Q2, never used for any decision):** PR-AUC 0.907, precision 87.6%, recall 81.1% at the threshold chosen on validation (1,051 of 1,296 frauds caught, 149 false alarms out of ~228k).

**Retraining simulation.** Each month the DAG trains a challenger on the last 12 months and compares it with the champion on the next 3 months. It promotes the challenger only for a gain ≥ 0.005 PR-AUC (seed noise std ~0.0013):

| Run | Validation window | Challenger | Champion | Decision |
|---|---|---|---|---|
| 2020-07 | Apr–Jun | 0.9102 | 0.9067 (v1) | kept v1 |
| 2020-08 | May–Jul | 0.9057 | 0.9002 (v1) | **promoted v3** |
| 2020-09 | Jun–Aug | 0.8717 | 0.8725 (v3) | kept v3 |
| 2020-10 | Jul–Sep | 0.8746 | 0.8706 (v3) | kept v3 |
| 2020-11 | Aug–Oct | 0.8790 | 0.8733 (v3) | **promoted v6** |
| 2020-12 | Sep–Nov | 0.8887 | 0.8912 (v6) | kept v6 |

**Streaming on AWS** (one replayed day, ~3,700 transactions): 8 invocations, 0 errors, ~115 ms per warm batch of 500. The Lambda's IAM role can read only the model and write only predictions.

| | |
|---|---|
| ![Kinesis trigger on the Lambda](docs/images/lambda-overview.png) | ![Partitioned predictions in S3](docs/images/s3-predictions.png) |

## Limitations and next steps

- **Stateless model** misses frauds that look normal in isolation → card history via an online feature store (e.g. DynamoDB).
- **Cold start of 40 s**: importing MLflow exceeds Lambda's 10 s init limit → load the skops model directly.
- **No monitoring yet** → drift detection with Evidently on the S3 predictions, a Grafana dashboard, drift-triggered retraining.
- **Simplifications:** synthetic data, labels assumed available immediately (real chargebacks take weeks), manual deployment.

<details>
<summary><b>How to run</b></summary>

Requirements: [uv](https://docs.astral.sh/uv/), Docker. AWS deployment also needs Terraform and AWS credentials.

```bash
uv sync
uv run python scripts/download_data.py
docker compose up -d mlflow                # http://127.0.0.1:5000
uv run train                               # prints the run id
uv run promote <run_id>                    # the first model becomes the champion
docker compose up -d --build airflow       # http://127.0.0.1:8080, unpause fraud_retraining
```

Local Lambda:

```bash
uv run export-model
docker build --platform linux/arm64 --provenance=false -f lambda/Dockerfile -t fraud-lambda .
docker run --rm -p 127.0.0.1:9000:8080 -v "$(pwd)/models/champion:/opt/model:ro" -e MODEL_URI=/opt/model fraud-lambda
uv run python scripts/invoke_lambda_local.py
```

AWS (two-stage apply: the Lambda needs its image in ECR first):

```bash
cd infra && terraform init
terraform apply -target=aws_s3_bucket.main -target=aws_ecr_repository.lambda
aws s3 sync ../models/champion "s3://$(terraform output -raw bucket)/champion"
REPO=$(terraform output -raw ecr_repository_url)
aws ecr get-login-password | docker login --username AWS --password-stdin "${REPO%%/*}"
docker tag fraud-lambda "${REPO}:latest" && docker push "${REPO}:latest"
terraform apply
cd .. && uv run python scripts/produce.py --start 2020-07-01 --end 2020-07-02
terraform -chdir=infra destroy
```

</details>