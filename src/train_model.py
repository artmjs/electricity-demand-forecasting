import argparse
import json
import logging
from pathlib import Path

from src.visualisation import save_evaluation_plots
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

def setup_logging(output_dir: str) -> None:
    log_dir = Path(output_dir) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    log_path = log_dir / "train_model.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_path)
        ]
    )

def load_dataset(path: str) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    df = df.sort_values("timestamp_utc").reset_index(drop=True)
    return df 


def build_feature_cols(
    df: pd.DataFrame,
    feature_set: str = "full"
) -> list[str]:
    time_cols = ["hour", "day_of_week", "month", "is_weekend"]

    lag_feature_map = {
        "temperature_2m": [1, 3, 6, 24, 168],
        "apparent_temperature": [1, 3, 6, 24, 168],
        "wind_speed_10m": [1, 3, 24],
        "precipitation": [1, 3, 24],
        "shortwave_radiation": [1, 24],
        "cloud_cover": [1, 3, 24],
    }

    lag_cols = [
        f"{feature}_lag_{lag}h"
        for feature, lags in lag_feature_map.items()
        for lag in lags
    ]

    rolling_cols = [
        "temperature_2m_rollmean_3h",
        "temperature_2m_rollmean_6h",
        "temperature_2m_rollmean_24h",
        "apparent_temperature_rollmean_3h",
        "apparent_temperature_rollmean_6h",
        "apparent_temperature_rollmean_24h",
        "wind_speed_10m_rollmean_3h",
        "wind_speed_10m_rollmean_24h",
        "shortwave_radiation_rollmean_3h",
        "shortwave_radiation_rollmean_24h",
        "cloud_cover_rollmean_3h",
        "cloud_cover_rollmean_24h",
        "precipitation_rollsum_3h",
        "precipitation_rollsum_24h",
    ]

    feature_set_map = {
        "calendar_only": time_cols,
        "lag_only": lag_cols,
        "rolling_only": rolling_cols,
        "calendar_lag": time_cols + lag_cols,
        "calendar_rolling": time_cols + rolling_cols,
        "full": time_cols + lag_cols + rolling_cols,
    }

    if feature_set not in feature_set_map:
        raise ValueError(
            f"Unknown feature_set: {feature_set}. "
            f"Valid options: {list(feature_set_map.keys())}"
        )

    candidate_cols = feature_set_map[feature_set]

    missing = [col for col in candidate_cols if col not in df.columns]
    present = [col for col in candidate_cols if col in df.columns]

    if missing:
        logging.warning(
            "Some expected feature columns are missing and will be skipped: %s",
            missing
        )

    if not present:
        raise ValueError("No valid feature columns found in dataframe.")

    return present

def add_multi_horizon_targets(
        df: pd.DataFrame,
        target_col: str = "total_load_mw",
        max_horizon: int = 168) -> pd.DataFrame:
    
    df = df.copy()
    df = df.sort_values("timestamp_utc").reset_index(drop=True)

    target_data = {
        f"target_t_plus_{h}h": df[target_col].shift(-h)
        for h in range(1, max_horizon + 1)
    }

    target_df = pd.DataFrame(target_data, index=df.index)
    df = pd.concat([df, target_df], axis=1)

    return df

def prepare_train_test_split_multi(
        df: pd.DataFrame,
        feature_cols: list[str],
        target_cols: list[str],
        split_timestamp: str
        ):
    required = ["timestamp_utc", *feature_cols, *target_cols]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    model_df = df.dropna(subset=feature_cols + target_cols).copy()

    split_ts = pd.Timestamp(split_timestamp)
    if split_ts.tzinfo is None:
        split_ts = split_ts.tz_localize("UTC")
    else:
        split_ts = split_ts.tz_convert("UTC")

    train_df = model_df.loc[model_df["timestamp_utc"] < split_ts].copy()
    test_df = model_df.loc[model_df["timestamp_utc"] >= split_ts].copy()

    if train_df.empty:
        raise ValueError("Train set is empty after split.")
    if test_df.empty:
        raise ValueError("Test set is empty after split.")

    X_train = train_df[feature_cols]
    Y_train = train_df[target_cols]

    X_test = test_df[feature_cols]
    Y_test = test_df[target_cols]

    return train_df, test_df, X_train, Y_train, X_test, Y_test

def train_multioutput_model(
    X_train: pd.DataFrame,
    Y_train: pd.DataFrame,
    model_type: str = "rf",
    random_state: int = 42,
):
    if model_type == "rf":
        base_model = RandomForestRegressor(
            n_estimators=300,
            max_depth=12,
            min_samples_leaf=5,
            random_state=random_state,
            n_jobs=-1,
        )
    elif model_type == "linear":
        base_model = LinearRegression()
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    model = MultiOutputRegressor(base_model)
    model.fit(X_train, Y_train)
    return model


def evaluate_multioutput_model(
        model,
        X_test: pd.DataFrame,
        Y_test: pd.DataFrame
        ) -> tuple[pd.DataFrame, np.ndarray]:
    
    Y_pred = model.predict(X_test)

    rows = []
    for i, col in enumerate(Y_test.columns, start=1):
        y_true_h = Y_test.iloc[:, i - 1]
        y_pred_h = Y_pred[:, i - 1]

        rows.append({
            "horizon_h": i,
            "mae": float(mean_absolute_error(y_true_h, y_pred_h)),
            "rmse": float(np.sqrt(mean_squared_error(y_true_h, y_pred_h))),
            "r2": float(r2_score(y_true_h, y_pred_h)),
        })

    metrics_df = pd.DataFrame(rows)
    return metrics_df, Y_pred

def build_target_cols(max_horizon: int = 168) -> list[str]:
    return [f"target_t_plus_{h}h" for h in range(1, max_horizon + 1)]


def build_predictions_long_df(
    test_df: pd.DataFrame,
    Y_test: pd.DataFrame,
    Y_pred: np.ndarray
) -> pd.DataFrame:
    rows = []

    for row_idx in range(len(test_df)):
        issue_time = test_df.iloc[row_idx]["timestamp_utc"]

        for h in range(1, Y_pred.shape[1] + 1):
            actual = float(Y_test.iloc[row_idx, h - 1])
            pred = float(Y_pred[row_idx, h - 1])
            error = pred - actual

            rows.append({
                "issue_time": issue_time,
                "horizon_h": h,
                "target_time": issue_time + pd.Timedelta(hours=h),
                "actual_load_mw": actual,
                "predicted_load_mw": pred,
                "error_mw": error,
                "abs_error_mw": abs(error),
                "squared_error_mw2": error ** 2,
            })

    return pd.DataFrame(rows)


def build_overall_summary(
    metrics_df: pd.DataFrame,
    train_rows: int,
    test_rows: int,
    feature_cols: list[str],
    split_timestamp: str,
    target_col: str,
    max_horizon: int = 168,
) -> dict:
    summary = {
        "train_rows": int(train_rows),
        "test_rows": int(test_rows),
        "n_features": int(len(feature_cols)),
        "feature_columns": feature_cols,
        "split_timestamp": split_timestamp,
        "target_col": target_col,
        "forecast_horizon_h": max_horizon,
        "avg_mae": float(metrics_df["mae"].mean()),
        "avg_rmse": float(metrics_df["rmse"].mean()),
        "avg_r2": float(metrics_df["r2"].mean()),
        "mae_h1": float(metrics_df.loc[metrics_df["horizon_h"] == 1, "mae"].iloc[0]),
    }

    if max_horizon >= 24:
        summary["mae_h24"] = float(
            metrics_df.loc[metrics_df["horizon_h"] == 24, "mae"].iloc[0]
        )

    summary[f"mae_h{max_horizon}"] = float(
        metrics_df.loc[metrics_df["horizon_h"] == max_horizon, "mae"].iloc[0]
    )

    return summary

def extract_feature_importance_by_horizon(
    model,
    feature_cols: list[str],
    horizons: list[int] | None = None,
) -> dict[int, pd.DataFrame]:
    if horizons is None:
        horizons = [1, 24, 72, 168]

    importance_dict = {}

    for h in horizons:
        est = model.estimators_[h - 1]

        if not hasattr(est, "feature_importances_"):
            continue

        imp_df = pd.DataFrame({
            "feature": feature_cols,
            "importance": est.feature_importances_,
        }).sort_values("importance", ascending=False)

        importance_dict[h] = imp_df

    return importance_dict


def save_multioutput_outputs(
    outdir: str,
    model,
    metrics_df: pd.DataFrame,
    test_df: pd.DataFrame,
    Y_test: pd.DataFrame,
    Y_pred: np.ndarray,
    feature_cols: list[str],
    importance_horizons: list[int] = [1, 24, 168],
) -> tuple[pd.DataFrame, dict[int, pd.DataFrame]]:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    model_path = outdir / "model.joblib"
    metrics_path = outdir / "metrics_by_horizon.csv"
    preds_path = outdir / "predictions_long.parquet"
    importances_dir = outdir / "feature_importances"

    importances_dir.mkdir(parents=True, exist_ok=True)

    # save model
    joblib.dump(model, model_path)

    # save per-horizon metrics
    metrics_df.to_csv(metrics_path, index=False)

    # save long-format predictions
    preds_long_df = build_predictions_long_df(test_df, Y_test, Y_pred)
    preds_long_df.to_parquet(preds_path, index=False)

    # save selected horizon feature importances
    importance_dict = extract_feature_importance_by_horizon(
        model=model,
        feature_cols=feature_cols,
        horizons=importance_horizons,
    )

    for h, imp_df in importance_dict.items():
        imp_path = importances_dir / f"feature_importance_h{h}.csv"
        imp_df.to_csv(imp_path, index=False)
        logging.info("Saved feature importance for horizon %dh to %s", h, imp_path)

    logging.info("Saved model to %s", model_path)
    logging.info("Saved per-horizon metrics to %s", metrics_path)
    logging.info("Saved long-format predictions to %s", preds_path)

    return preds_long_df, importance_dict


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", default="artifacts/random_forest")
    parser.add_argument("--target-col", default="total_load_mw")
    parser.add_argument("--max-horizon", type=int, default=168)
    parser.add_argument("--model-type", default="rf", choices=["rf", "linear"])
    parser.add_argument("--split-timestamp", default="2025-07-01 00:00:00+00:00")
    parser.add_argument(
        "--feature-set",
        default="full",
        choices=[
            "calendar_only",
            "lag_only",
            "rolling_only",
            "calendar_lag",
            "calendar_rolling",
            "full",
        ],
    )    
    
    args = parser.parse_args()

    setup_logging(args.output_dir)

    logging.info("Starting training pipeline")
    logging.info("Input file: %s", args.input)
    logging.info("Output dir: %s", args.output_dir)

    df = load_dataset(args.input)
    df = add_multi_horizon_targets(df, target_col=args.target_col, max_horizon=args.max_horizon)

    feature_cols = build_feature_cols(df, feature_set=args.feature_set)
    target_cols = build_target_cols(max_horizon=args.max_horizon)

    train_df, test_df, X_train, Y_train, X_test, Y_test = prepare_train_test_split_multi(
        df=df,
        feature_cols=feature_cols,
        target_cols=target_cols,
        split_timestamp=args.split_timestamp,
    )

    importance_horizons = sorted(set([1, 24, 72, args.max_horizon]))
    importance_horizons = [h for h in importance_horizons if h <= args.max_horizon]

    logging.info("Train rows: %d", len(train_df))
    logging.info("Test rows: %d", len(test_df))
    logging.info("Forecast horizon: %d", args.max_horizon)
    logging.info("Split timestamp: %s", args.split_timestamp)
    logging.info("Using %d features", len(feature_cols))
    logging.info("Importance horizons: %s", importance_horizons)

    logging.info("Training multi-output model...")
    model = train_multioutput_model(
    X_train=X_train,
    Y_train=Y_train,
    model_type=args.model_type,
    )   

    logging.info("Evaluating multi-output model...")
    metrics_df, Y_pred = evaluate_multioutput_model(model, X_test, Y_test)

    logging.info("Average MAE across horizons: %.3f", metrics_df["mae"].mean())
    logging.info("Average RMSE across horizons: %.3f", metrics_df["rmse"].mean())
    logging.info("Average R^2 across horizons: %.4f", metrics_df["r2"].mean())
    logging.info("Horizon 1 MAE: %.3f", metrics_df.loc[metrics_df["horizon_h"] == 1, "mae"].iloc[0])
    logging.info("Horizon 24 MAE: %.3f", metrics_df.loc[metrics_df["horizon_h"] == 24, "mae"].iloc[0])
    logging.info(
        "Horizon %d MAE: %.3f",
        args.max_horizon,
        metrics_df.loc[metrics_df["horizon_h"] == args.max_horizon, "mae"].iloc[0],
    )

    # save outputs 
    preds_long_df, importance_dict = save_multioutput_outputs(
        outdir=args.output_dir,
        model=model,
        metrics_df=metrics_df,
        test_df=test_df,
        Y_test=Y_test,
        Y_pred=Y_pred,
        feature_cols=feature_cols,
        importance_horizons=importance_horizons,
    )   

    # build summary json / save it 
    summary_json = build_overall_summary(
    metrics_df=metrics_df,
    train_rows=len(train_df),
    test_rows=len(test_df),
    feature_cols=feature_cols,
    split_timestamp=args.split_timestamp,
    target_col=args.target_col,
    max_horizon=args.max_horizon,
    )

    summary_path = Path(args.output_dir) / "overall_summary.json"
    with open(summary_path, "w") as f: 
        json.dump(summary_json, f, indent=2)
    
    # save features
    feature_cols_path = Path(args.output_dir) / "feature_columns.json"
    with open(feature_cols_path, "w") as f:
        json.dump(feature_cols, f, indent=2)
    
    # save model params 
    model_params = model.estimators_[0].get_params()
    params_path = Path(args.output_dir) / "model_params.json"
    with open(params_path, "w") as f:
        json.dump(model_params, f, indent=2, default=str)
    
    # save plots
    plots_dir = Path(args.output_dir) / "plots"
    save_evaluation_plots(
        metrics_df=metrics_df,
        preds_long_df=preds_long_df,
        importance_dict=importance_dict,
        output_dir=plots_dir,
        n_sample_forecasts=3,
        top_n_features=15,
    )

    logging.info("Saved summary json to: %s", str(summary_path))
    logging.info("Saved plots to: %s", str(plots_dir))
    logging.info("Training pipeline complete")
    
if __name__ == "__main__":
    main()