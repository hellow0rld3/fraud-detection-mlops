"""Lodaing raw transactions and splitting them according to the time"""

from pathlib import Path

import pandas as pd

RAW_DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "raw" / "transactions.parquet"
TIME_COLUMN = "trans_date_trans_time"

SPLITS = {
    "train" : ("2019-01-01", "2020-01-01"),
    "val" : ("2020-01-01", "2020-04-01"),
    "test" : ("2020-04-01", "2020-07-01"),
    "production" : ("2020-07-01", "2021-01-01") #data stream
}

def load_raw(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    return pd.read_parquet(path)

def split_by_time(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    splits = {}
    for name, (start, end) in SPLITS.items():
        mask = (df[TIME_COLUMN] >= pd.Timestamp(start)) & (df[TIME_COLUMN] < pd.Timestamp(end))
        splits[name] = df[mask].reset_index(drop=True)
    return splits

def filter_period(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    mask = (df[TIME_COLUMN] >= pd.Timestamp(start)) & (df[TIME_COLUMN] < pd.Timestamp(end))
    return df[mask].reset_index(drop=True)

