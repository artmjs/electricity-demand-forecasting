# Meteo Project

Electricity demand forecasting for the Netherlands using hourly weather features and multi-horizon regression models. The repository contains the full pipeline from raw ENTSO-E load data and Open-Meteo weather ingestion through feature engineering, model training, ablation experiments, and saved artifacts.

## What This Project Does

The project builds hourly electricity demand forecasts for horizons up to 72 or 168 hours ahead. The main workflow is:

1. Fetch hourly weather data for major Dutch cities from the Open-Meteo archive API.
2. Clean and merge monthly ENTSO-E demand CSV files.
3. Build weather feature tables:
   - single-city baseline (`Amsterdam`)
   - simple mean across cities
   - population-weighted aggregation across cities
4. Merge weather features with hourly demand.
5. Train multi-output models that predict all forecast horizons in one run.
6. Save metrics, predictions, plots, model artifacts, and model comparison summaries.

## Key Findings

On the current 72-hour forecasting setup, the strongest saved model is a calendar-only Random Forest, as supposed a full model with all features included:

- avg MAE: 509.82
- avg RMSE: 684.85
- avg R²: 0.8804

## Weather Input Assumption

The current experiments use realized hourly weather values from the historical Open-Meteo archive when constructing forecast features.

This means the model is evaluated under a retrospective setup: for a forecast issued at time t, the feature table includes weather information that would be known historically for future target periods, but would not be available in a real operational forecasting setting unless replaced with weather forecasts.

As a result, the current results should be interpreted as:
- a study of how demand relates to calendar and weather signals in a multi-horizon setting
- a comparison of feature groups and model classes under a controlled historical setup

They should not yet be interpreted as a fully deployable real-time demand forecasting system.

A production-style version would replace realized future weather inputs with weather forecast data available at issue time.

## Repository Structure

```text
.
├── config.yaml                      # Weather variables and city definitions
├── requirements.txt                # Python dependencies
├── src/
│   ├── ingest_data.py              # Fetch raw weather data from Open-Meteo
│   ├── clean_merge_demand.py       # Clean/merge ENTSO-E demand files
│   ├── build_weather_features.py   # Build single-city, mean, and weighted weather features
│   ├── merge_features_demand.py    # Merge hourly demand with weather features
│   ├── train_model.py              # Train and evaluate multi-horizon models
│   ├── compare_runs.py             # Compare saved experiment runs
│   └── visualisation.py            # Plot metrics, forecasts, errors, and importances
├── data/
│   ├── raw/                        # Source weather and demand data
│   ├── interim/                    # Cleaned demand data
│   ├── features/                   # Engineered weather feature tables
│   └── processed/                  # Final model input tables
├── artifacts/                      # Saved models, metrics, plots, and comparisons
└── notebooks/
    └── demand_forecast_analysis.ipynb
```

## Data Included In This Repository

The repository already contains a working snapshot of the data used for the saved runs:

- Raw ENTSO-E demand CSVs for January 2024 through December 2025 in `data/raw/demand/`
- Raw Open-Meteo weather data in `data/raw/weather/openmeteo_weather_2024-01-01_2025-12-31.parquet`
- Processed hourly demand in `data/interim/demand/merged_demand_60m.parquet`
- Engineered weather features in `data/features/weather/`
- A merged modeling table in `data/processed/model_input_popweighted.parquet`

The hourly modeling tables span `2024-01-01 00:00:00+00:00` through `2025-12-31 23:00:00+00:00` with `17,544` hourly rows.

## Environment Setup

### Option 1: Use the existing virtual environment

If you are working in the checked-in project environment:

```bash
source .venv/bin/activate
python -V
```

### Option 2: Create a fresh environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Configuration

`config.yaml` defines:

- the weather source (`openmeteo_archive`)
- the output directory for raw weather data
- the hourly weather variables to request
- the city list and population weights

Current city configuration:

- Amsterdam
- Rotterdam
- Utrecht
- Eindhoven

## Running The Pipeline

All commands below assume you are in the project root and your environment is activated.

### 1. Fetch raw weather data

This step calls the Open-Meteo archive API and writes a parquet file to `data/raw/weather/`.

```bash
python -m src.ingest_data \
  --start-date 2024-01-01 \
  --end-date 2025-12-31 \
  --config config.yaml
```

Expected output:

- `data/raw/weather/openmeteo_weather_2024-01-01_2025-12-31.parquet`

### 2. Clean and merge demand data

This step combines the monthly ENTSO-E TSV files, filters the Netherlands 15-minute series, and aggregates it to hourly demand.

```bash
python -m src.clean_merge_demand \
  --input-dir data/raw/demand \
  --output-15min-path data/interim/demand/merged_demand_15m.parquet \
  --output-60m-path data/interim/demand/merged_demand_60m.parquet
```

Expected outputs:

- `data/interim/demand/merged_demand_15m.parquet`
- `data/interim/demand/merged_demand_60m.parquet`

### 3. Build weather feature tables

This creates three weather feature datasets: Amsterdam-only, mean across cities, and population-weighted.

```bash
python -m src.build_weather_features \
  --input data/raw/weather/openmeteo_weather_2024-01-01_2025-12-31.parquet \
  --config config.yaml \
  --output-dir data/features/weather \
  --baseline-city Amsterdam
```

Expected outputs:

- `data/features/weather/weather_features_singlecity_amsterdam.parquet`
- `data/features/weather/weather_features_mean.parquet`
- `data/features/weather/weather_features_popweighted.parquet`

### 4. Merge hourly demand with weather features

The main saved run in this repository uses the population-weighted weather feature table.

```bash
python -m src.merge_features_demand \
  --demand-path data/interim/demand/merged_demand_60m.parquet \
  --weather-path data/features/weather/weather_features_popweighted.parquet \
  --output-path data/processed/model_input_popweighted.parquet
```

Expected output:

- `data/processed/model_input_popweighted.parquet`

### 5. Train the main 72-hour random forest model

This reproduces the main saved run in `artifacts/rf_popweighted_72h/`.

```bash
python -m src.train_model \
  --input data/processed/model_input_popweighted.parquet \
  --output-dir artifacts/rf_popweighted_72h \
  --model-type rf \
  --feature-set full \
  --max-horizon 72 \
  --split-timestamp "2025-07-01 00:00:00+00:00"
```

Saved outputs include:

- `model.joblib`
- `metrics_by_horizon.csv`
- `predictions_long.parquet`
- `overall_summary.json`
- `feature_columns.json`
- `model_params.json`
- plots in `artifacts/rf_popweighted_72h/plots/`

### 6. Run ablation experiments

These commands reproduce the 72-hour ablation runs already present in `artifacts/`.

```bash
python -m src.train_model \
  --input data/processed/model_input_popweighted.parquet \
  --output-dir artifacts/ablation_calendar_only_72h \
  --model-type rf \
  --feature-set calendar_only \
  --max-horizon 72 \
  --split-timestamp "2025-07-01 00:00:00+00:00"

python -m src.train_model \
  --input data/processed/model_input_popweighted.parquet \
  --output-dir artifacts/ablation_lag_only_72h \
  --model-type rf \
  --feature-set lag_only \
  --max-horizon 72 \
  --split-timestamp "2025-07-01 00:00:00+00:00"

python -m src.train_model \
  --input data/processed/model_input_popweighted.parquet \
  --output-dir artifacts/ablation_rolling_only_72h \
  --model-type rf \
  --feature-set rolling_only \
  --max-horizon 72 \
  --split-timestamp "2025-07-01 00:00:00+00:00"

python -m src.train_model \
  --input data/processed/model_input_popweighted.parquet \
  --output-dir artifacts/ablation_calendar_lag_72h \
  --model-type rf \
  --feature-set calendar_lag \
  --max-horizon 72 \
  --split-timestamp "2025-07-01 00:00:00+00:00"

python -m src.train_model \
  --input data/processed/model_input_popweighted.parquet \
  --output-dir artifacts/ablation_calendar_rolling_72h \
  --model-type rf \
  --feature-set calendar_rolling \
  --max-horizon 72 \
  --split-timestamp "2025-07-01 00:00:00+00:00"
```

### 7. Compare runs

You can compare the main model against baselines or ablations with:

```bash
python -m src.compare_runs \
  --run-dirs \
    artifacts/rf_popweighted_72h \
    artifacts/ablation_calendar_only_72h \
    artifacts/rf_popweighted_72h_linear \
  --run-labels \
    rf_full \
    rf_calendar_only \
    linear_full \
  --output-dir artifacts/model_comparison
```

Ablation comparison example:

```bash
python -m src.compare_runs \
  --run-dirs \
    artifacts/ablation_calendar_only_72h \
    artifacts/ablation_lag_only_72h \
    artifacts/ablation_rolling_only_72h \
    artifacts/ablation_calendar_lag_72h \
    artifacts/ablation_calendar_rolling_72h \
    artifacts/rf_popweighted_72h \
  --run-labels \
    calendar_only \
    lag_only \
    rolling_only \
    calendar_lag \
    calendar_rolling \
    full \
  --output-dir artifacts/ablation_comparison_72h
```

## How To Reproduce The Saved Results

To reproduce the main published artifacts already present in this repository, run these steps in order:

1. Create and activate the Python environment.
2. Run `src.clean_merge_demand` to regenerate hourly demand.
3. Run `src.build_weather_features` on `data/raw/weather/openmeteo_weather_2024-01-01_2025-12-31.parquet`.
4. Run `src.merge_features_demand` to rebuild `data/processed/model_input_popweighted.parquet`.
5. Run `src.train_model` with:
   - `--model-type rf`
   - `--feature-set full`
   - `--max-horizon 72`
   - `--split-timestamp "2025-07-01 00:00:00+00:00"`
   - `--output-dir artifacts/rf_popweighted_72h`
6. Optionally run the ablation experiments and compare them with `src.compare_runs`.

The saved main run metadata in `artifacts/rf_popweighted_72h/overall_summary.json` reports:

- training rows: `13,104`
- test rows: `4,344`
- features used: `39`
- average MAE across horizons: `554.30`
- average RMSE across horizons: `750.12`
- average R² across horizons: `0.8561`
- MAE at 1 hour: `481.99`
- MAE at 24 hours: `541.85`
- MAE at 72 hours: `585.67`

## Saved Comparison Results

The repository already contains two useful comparison outputs:

- `artifacts/model_comparison/`
  - compares `rf_full`, `rf_calendar_only`, and `linear_full`
- `artifacts/ablation_comparison_72h/`
  - compares calendar-only, lag-only, rolling-only, calendar+lag, calendar+rolling, and full models

From `artifacts/ablation_comparison_72h/model_comparison_summary.csv`, the strongest saved 72-hour result is currently the `calendar_only` random forest run:

- average MAE: `509.82`
- average RMSE: `684.85`
- average R²: `0.8804`

## Notebook

`notebooks/demand_forecast_analysis.ipynb` contains exploratory analysis and intermediate inspection steps. The reproducible pipeline is the Python module workflow documented above; the notebook should be treated as supplementary analysis rather than the primary execution path.

## Notes And Limitations

- Weather ingestion requires network access to the Open-Meteo archive API.
- Training writes logs and plots into the selected artifact directory.
- The current train/test split is time-based, using `2025-07-01 00:00:00+00:00` as the cutoff.
- `src/evaluate_model.py` is currently empty and is not part of the active pipeline.

## Quick Start

If you only want to rerun the main saved 72-hour model from the data already in the repository:

```bash
source .venv/bin/activate

python -m src.clean_merge_demand \
  --input-dir data/raw/demand \
  --output-15min-path data/interim/demand/merged_demand_15m.parquet \
  --output-60m-path data/interim/demand/merged_demand_60m.parquet

python -m src.build_weather_features \
  --input data/raw/weather/openmeteo_weather_2024-01-01_2025-12-31.parquet \
  --config config.yaml \
  --output-dir data/features/weather \
  --baseline-city Amsterdam

python -m src.merge_features_demand \
  --demand-path data/interim/demand/merged_demand_60m.parquet \
  --weather-path data/features/weather/weather_features_popweighted.parquet \
  --output-path data/processed/model_input_popweighted.parquet

python -m src.train_model \
  --input data/processed/model_input_popweighted.parquet \
  --output-dir artifacts/rf_popweighted_72h \
  --model-type rf \
  --feature-set full \
  --max-horizon 72 \
  --split-timestamp "2025-07-01 00:00:00+00:00"
```
