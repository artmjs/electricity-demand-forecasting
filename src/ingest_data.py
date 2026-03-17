from pathlib import Path
import argparse 
import logging 

import openmeteo_requests
import pandas as pd
import requests_cache
from retry_requests import retry
import yaml 

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

def load_yaml_config(path: str = "config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)

def save_weather_raw(df: pd.DataFrame, output_dir: str, period_start: str, period_end: str) -> None:
    outdir = Path(output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    filepath = outdir / f"openmeteo_weather_{period_start}_{period_end}.parquet"
    df.to_parquet(filepath, index=False)

    logging.info("Saved parquet file to %s", filepath)

def fetch_weather(period_start: str, period_end: str, config: dict) -> pd.DataFrame:
    """
    Fetch weather data time series from Open Meteo with a set of features. 

    Parameters
    ----------
    period_start: str
        start date of the time series written as YYYY-MM-DD
    period_end: str
        end date of the time series written as YYYY-MM-DD
    config: dict
        config dict to be used
    """

    weather_cfg = config["weather"] 
    cities = config['cities']

    if not cities:
        raise ValueError("No cities found in config.yaml")
    
    hourly_vars = weather_cfg["hourly_vars"]
    timezone = weather_cfg.get("timezone", "GMT")
    source = weather_cfg.get("source", "openmeteo_archive")

    cache_session = requests_cache.CachedSession(".cache", expire_after=-1)
    retry_session = retry(cache_session, retries=5, backoff_factor=0.2)
    openmeteo = openmeteo_requests.Client(session=retry_session)
    
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": [city["latitude"] for city in cities],
        "longitude": [city["longitude"] for city in cities],
        "start_date": period_start,
        "end_date": period_end,
        "hourly": hourly_vars,
        "timezone": timezone,
    }

    logging.info("Fetching weather for %d cities from %s to %s", len(cities), period_start, period_end)
    responses = openmeteo.weather_api(url, params=params)

    all_dfs = []

    for city_info, response in zip(cities, responses):
        city_name = city_info["city"]
        logging.info("Processing %s", city_name)

        hourly = response.Hourly()

        city_data = {
            "timestamp_utc": pd.date_range(
                start=pd.to_datetime(hourly.Time(), unit="s", utc=True),
                end=pd.to_datetime(hourly.TimeEnd(), unit="s", utc=True), 
                freq=pd.Timedelta(seconds=hourly.Interval()),
                inclusive="left"
            )
        }

        # mapping requested variables 
        for i, var_name in enumerate(hourly_vars):
            city_data[var_name] = hourly.Variables(i).ValuesAsNumpy()
        
        city_data["city"] = city_name
        city_data["latitude"] = city_info["latitude"]
        city_data["longitude"] = city_info["longitude"]
        city_data["population"] = city_info["population"]
        city_data["source"] = source

        city_df = pd.DataFrame(city_data)
        all_dfs.append(city_df)
        
        logging.info("Fetched %d rows for %s", len(city_df), city_name)

    df = pd.concat(all_dfs, ignore_index=True)

    logging.info("Combined dataframe shape: %s", df.shape)
    logging.info(
        "Timestamp range: %s to %s",
        df["timestamp_utc"].min(),
        df["timestamp_utc"].max(),
    )

    return df

def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch Open-Meteo weather for multiple cities.")
    parser.add_argument("--start-date", required=True, help="Start date in YYYY-MM-DD")
    parser.add_argument("--end-date", required=True, help="End date in YYYY-MM-DD")
    parser.add_argument("--config", default="config.yaml", help="Path to YAML config")
    args = parser.parse_args()

    config = load_yaml_config(args.config)
    df = fetch_weather(args.start_date, args.end_date, config)
    save_weather_raw(
        df,
        output_dir=config["weather"]["output_dir"],
        period_start=args.start_date,
        period_end=args.end_date,
    )

    logging.info("Rows per city:\n%s", df["city"].value_counts())


if __name__ == "__main__":
    main()