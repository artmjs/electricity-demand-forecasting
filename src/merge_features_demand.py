from pathlib import Path
import argparse
import logging

import pandas as pd


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)


def load_weather_features(path: str) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    return df


def load_demand(path: str) -> pd.DataFrame:
    df = pd.read_parquet(path)

    # standardize timestamp column
    if "datetime_utc" in df.columns and "timestamp_utc" not in df.columns:
        df = df.rename(columns={"datetime_utc": "timestamp_utc"})

    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    return df


def merge_demand_weather(
    demand_df: pd.DataFrame,
    weather_df: pd.DataFrame,
    how: str = "inner",
) -> pd.DataFrame:
    merged = demand_df.merge(weather_df, on="timestamp_utc", how=how)

    merged = merged.sort_values("timestamp_utc").reset_index(drop=True)

    if merged["timestamp_utc"].duplicated().any():
        raise ValueError("Merged dataset contains duplicate timestamps")

    
    return merged


def save_merged_dataset(df: pd.DataFrame, output_path: str) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)
    logging.info("Saved merged dataset to %s", output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge demand and weather feature datasets.")
    parser.add_argument("--demand-path", required=True, help="Path to hourly demand parquet")
    parser.add_argument("--weather-path", required=True, help="Path to weather features parquet")
    parser.add_argument("--output-path", required=True, help="Path to save merged parquet")
    parser.add_argument("--merge-how", default="inner", choices=["inner", "left"], help="Merge type")
    args = parser.parse_args()

    demand_df = load_demand(args.demand_path)
    weather_df = load_weather_features(args.weather_path)

    merged_df = merge_demand_weather(
        demand_df=demand_df,
        weather_df=weather_df,
        how=args.merge_how,
    )

    logging.info("Merged shape: %s", merged_df.shape)
    logging.info(
        "Merged timestamp range: %s to %s",
        merged_df["timestamp_utc"].min(),
        merged_df["timestamp_utc"].max(),
    )

    save_merged_dataset(merged_df, args.output_path)


if __name__ == "__main__":
    main()