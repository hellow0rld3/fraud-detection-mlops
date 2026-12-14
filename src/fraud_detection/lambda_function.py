import os
import json

import boto3

from fraud_detection.serving import decode, load, score

# Loaded once per cold start and reused across invocations
MODEL, SERVING = load(os.environ["MODEL_URI"])

# Unset when testing locally, where there is no S3
PREDICTIONS_BUCKET = os.getenv("PREDICTIONS_BUCKET")
s3 = boto3.client("s3")


def lambda_handler(event, context):
    predictions = score(decode(event), MODEL, SERVING)
    if PREDICTIONS_BUCKET:
        date = predictions["trans_date_trans_time"].min()[:10]
        s3.put_object(
            Bucket=PREDICTIONS_BUCKET,
            Key=f"predictions/date={date}/{context.aws_request_id}.jsonl",
            Body=predictions.to_json(orient="records", lines=True),
        )
    return {"predictions": json.loads(predictions.to_json(orient="records"))}