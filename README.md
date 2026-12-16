# Credit Card Fraud Detection — MLOps

End-to-end MLOps project on the [Sparkov credit card transactions dataset](https://www.kaggle.com/datasets/kartik2112/fraud-detection): experiment tracking, scheduled retraining with champion/challenger promotion, and streaming inference on AWS.

> Work in progress.

## Stack

- **Model:** LightGBM on time-based features, PR-AUC as the main metric, decision threshold tuned on validation
- **Tracking & registry:** MLflow (Docker), model served via the `champion` alias
- **Orchestration:** Airflow (Docker), monthly retraining DAG
- **Serving:** AWS Lambda (container image) consuming a Kinesis stream, predictions written to S3
- **Infrastructure:** Terraform

## Retraining simulation

The DAG replays the second half of 2020 month by month. Each run trains a challenger on the last 12 months, then evaluates it and the current champion on the following 3-month validation window. The challenger is promoted only if it beats the champion by at least 0.005 PR-AUC, which is above the seed-to-seed noise (std ~0.0013).

| Run | Validation window | Challenger PR-AUC | Champion PR-AUC | Decision |
|---|---|---|---|---|
| 2020-07 | Apr–Jun 2020 | 0.9102 | 0.9067 (v1) | kept v1 |
| 2020-08 | May–Jul 2020 | 0.9057 | 0.9002 (v1) | **promoted v3** |
| 2020-09 | Jun–Aug 2020 | 0.8717 | 0.8725 (v3) | kept v3 |
| 2020-10 | Jul–Sep 2020 | 0.8746 | 0.8706 (v3) | kept v3 |
| 2020-11 | Aug–Oct 2020 | 0.8790 | 0.8733 (v3) | **promoted v6** |
| 2020-12 | Sep–Nov 2020 | 0.8887 | 0.8912 (v6) | kept v6 |

Two promotions in six runs, compared with four without the minimum-improvement rule
