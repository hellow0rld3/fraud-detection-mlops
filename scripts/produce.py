"""Replay transactions from a time window into the Kinesis stream."""

import argparse
import json
import time

import boto3

from fraud_detection.data import SPLITS, filter_period, load_raw
from fraud_detection.features import TARGET

BATCH_SIZE = 500


def put(kinesis, stream: str, records: list[dict]) -> None:
    while records:
        response = kinesis.put_records(StreamName=stream, Records=records)
        # Throttled records come back with an ErrorCode and are retried
        records = [r for r, result in zip(records, response["Records"]) if "ErrorCode" in result]
        if records:
            time.sleep(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay transactions into Kinesis.")
    parser.add_argument("--stream", default="fraud-detection-transactions")
    parser.add_argument("--start", default=SPLITS["production"][0])
    parser.add_argument("--end", default=SPLITS["production"][1])
    args = parser.parse_args()

    transactions = filter_period(load_raw(), args.start, args.end).drop(columns=TARGET)
    rows = json.loads(transactions.to_json(orient="records", date_format="iso"))

    kinesis = boto3.client("kinesis")
    for i in range(0, len(rows), BATCH_SIZE):
        batch = rows[i : i + BATCH_SIZE]
        put(kinesis, args.stream, [{"Data": json.dumps(r).encode(), "PartitionKey": str(r["cc_num"])} for r in batch])
        print(f"sent {i + len(batch)}/{len(rows)}")


if __name__ == "__main__":
    main()