import os

from fraud_detection.serving import decode, load, score

# Loaded once per cold start and reused across invocations
MODEL, SERVING = load(os.environ["MODEL_URI"])


def lambda_handler(event, context):
    return {"predictions": score(decode(event), MODEL, SERVING)}