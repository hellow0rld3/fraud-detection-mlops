"""Download the credit card fraud dataset and save it as a single parquet file"""

from pathlib import Path

import kagglehub
import pandas as pd

DATASET = "kartik2112/fraud-detection"
OUTPUT_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "transactions.parquet"

def main() -> None:
    dataset_dir = Path(kagglehub.dataset_download(DATASET))
    print(f"Downloaded to: {dataset_dir}")

    frames = [
        pd.read_csv(
            dataset_dir / name,
            index_col=0,
            parse_dates=["trans_date_trans_time", "dob"],
        )
        for name in ("fraudTrain.csv", "fraudTest.csv")
    ]
    df = (pd.concat(frames, ignore_index=True).sort_values("trans_date_trans_time", ignore_index=True))

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUTPUT_PATH, index=False)
    print(f"Saved {len(df):,} rows to {OUTPUT_PATH}")

if __name__ == "__main__":
    main()