import argparse
import logging
from pathlib import Path
from typing import List

import pandas as pd
import yaml


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)


def load_config(path: str = "config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)

def load_raw_weather(path: str) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    return df


def build_single_city_features(
    df: pd.DataFrame,
    weather_features: list[str],
    city_name: str
) -> pd.DataFrame:
    city_df = df.loc[df["city"] == city_name, ["timestamp_utc", *weather_features]].copy()
    city_df = city_df.sort_values("timestamp_utc").reset_index(drop=True)
    return city_df


def build_mean_features(df: pd.DataFrame, weather_features: list[str]) -> pd.DataFrame:
    mean_df = (
        df.groupby("timestamp_utc", as_index=False)[weather_features]
        .mean()
        .sort_values("timestamp_utc")
        .reset_index(drop=True)
    )
    return mean_df


def build_population_weighted_features(
    df: pd.DataFrame,
    weather_features: list[str]
) -> pd.DataFrame:
    df = df.copy()

    city_weights = (
        df[["city", "population"]]
        .drop_duplicates()
        .assign(weight=lambda x: x["population"] / x["population"].sum())
    )

    df = df.merge(city_weights[["city", "weight"]], on="city", how="left")

    weighted_parts = []
    for col in weather_features:
        tmp = df[["timestamp_utc", col, "weight"]].copy()
        tmp[col] = tmp[col] * tmp["weight"]

        agg = tmp.groupby("timestamp_utc", as_index=False)[col].sum()
        weighted_parts.append(agg)

    result = weighted_parts[0]
    for part in weighted_parts[1:]:
        result = result.merge(part, on="timestamp_utc", how="inner")

    result = result.sort_values("timestamp_utc").reset_index(drop=True)
    return result


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["hour"] = df["timestamp_utc"].dt.hour
    df["day_of_week"] = df["timestamp_utc"].dt.dayofweek
    df["month"] = df["timestamp_utc"].dt.month
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)
    return df


def add_lag_features(
        df: pd.DataFrame,
        cols: list[str],
        lags: list[str] 
        ) -> pd.DataFrame: 
    df = df.copy()
    df = df.sort_values("timestamp_utc").reset_index(drop=True)
    
    for col in cols:
        for lag in lags:
            df[f"{col}_lag_{lag}h"] = df[col]

    return df


def add_rolling_features(
        df: pd.DataFrame,
        mean_cols: list[str],
        sum_cols: list[str],
        windows: list[int]
):
    df = df.copy()
    df = df.sort_values("timestamp_utc").reset_index(drop=True)

    for col in mean_cols:
        for w in windows:
            df[f"{col}_rollmean_{w}h"] = (
                df[col].shift(1).rolling(window=w, min_periods=w).mean()
            )

    for col in sum_cols:
        for w in windows:
            df[f"{col}_rollsum_{w}h"] = (
                df[col].shift(1).rolling(window=w, min_periods=w).sum()
            )

    return df

def save_features(df: pd.DataFrame, outpath: str) -> None:
    outpath = Path(outpath)
    outpath.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(outpath, index=False)
    logging.info("Saved features to %s", outpath)

def enrich_weather_features(df: pd.DataFrame) -> pd.DataFrame:
    lag_cols = [
        "temperature_2m",
        "apparent_temperature",
        "wind_speed_10m",
        "precipitation",
        "shortwave_radiation",
        "cloud_cover",
    ]
    lag_hours = [1, 3, 6, 24, 168]

    roll_mean_cols = [
        "temperature_2m",
        "apparent_temperature",
        "wind_speed_10m",
        "shortwave_radiation",
        "cloud_cover",
    ]
    roll_sum_cols = [
        "precipitation",
    ]
    roll_windows = [3, 6, 24]

    df = add_lag_features(df, lag_cols, lag_hours)
    df = add_rolling_features(df, roll_mean_cols, roll_sum_cols, roll_windows)

    return df

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--output-dir", default="data/features/weather")
    parser.add_argument("--baseline-city", default="Amsterdam")
    args = parser.parse_args()

    config = load_config(args.config)
    weather_features = config["weather"]["hourly_vars"]

    df = load_raw_weather(args.input)

    missing = [col for col in weather_features if col not in df.columns]
    if missing: 
        raise ValueError(f"Missing weather feature columns in parquet: {missing}")

    # single city features
    single_city = build_single_city_features(df, weather_features, args.baseline_city)
    single_city = add_time_features(single_city)
    single_city = enrich_weather_features(single_city)
    save_features(single_city, f"{args.output_dir}/weather_features_singlecity_{args.baseline_city.lower()}.parquet")
    
    # mean features 
    mean_features = build_mean_features(df, weather_features)
    mean_features = add_time_features(mean_features)
    mean_features = enrich_weather_features(mean_features)
    save_features(mean_features, f"{args.output_dir}/weather_features_mean.parquet")

    # population weighted 
    weighted_features = build_population_weighted_features(df, weather_features)
    weighted_features = add_time_features(weighted_features)
    weighted_features = enrich_weather_features(weighted_features)
    save_features(weighted_features, f"{args.output_dir}/weather_features_popweighted.parquet")


if __name__ == "__main__":
    main()