"""Feature engineering shared by training and inference"""

import pandas as pd
NUMERICAL_FEATURES = ["amt", "hour", "day_of_week", "age"]
CATEGORICAL_FEATURES = ["category"]
FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
TARGET = "is_fraud"

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn raw transactions into model features"""
    ts = pd.to_datetime(df["trans_date_trans_time"])
    dob = pd.to_datetime(df["dob"])

    features = pd.DataFrame(
        {
            "amt" : df["amt"].astype("float64"),
            "hour" : ts.dt.hour,
            "day_of_week" : ts.dt.dayofweek,
            "age" : (ts-dob).dt.days / 365.25,
            "category" : df["category"].astype(str)
        },
        index=df.index
    )

    return features[FEATURES]