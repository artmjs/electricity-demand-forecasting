from pathlib import Path
import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _ensure_output_dir(output_dir: str | Path) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def plot_metric_by_horizon(
    metrics_df: pd.DataFrame,
    metric_col: str,
    output_path: str | Path,
    title: str,
    ylabel: str,
) -> None:
    required_cols = {"horizon_h", metric_col}
    missing = required_cols - set(metrics_df.columns)
    if missing:
        raise ValueError(f"metrics_df is missing required columns: {missing}")

    metrics_df = metrics_df.sort_values("horizon_h")

    plt.figure(figsize=(10, 5))
    plt.plot(metrics_df["horizon_h"], metrics_df[metric_col], linewidth=2)
    plt.xlabel("Forecast horizon (hours)")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    logging.info("Saved plot: %s", output_path)


def plot_mae_by_horizon(metrics_df: pd.DataFrame, output_dir: str | Path) -> None:
    output_dir = _ensure_output_dir(output_dir)
    plot_metric_by_horizon(
        metrics_df=metrics_df,
        metric_col="mae",
        output_path=output_dir / "mae_by_horizon.png",
        title="MAE by Forecast Horizon",
        ylabel="MAE",
    )


def plot_rmse_by_horizon(metrics_df: pd.DataFrame, output_dir: str | Path) -> None:
    output_dir = _ensure_output_dir(output_dir)
    plot_metric_by_horizon(
        metrics_df=metrics_df,
        metric_col="rmse",
        output_path=output_dir / "rmse_by_horizon.png",
        title="RMSE by Forecast Horizon",
        ylabel="RMSE",
    )


def plot_r2_by_horizon(metrics_df: pd.DataFrame, output_dir: str | Path) -> None:
    output_dir = _ensure_output_dir(output_dir)
    plot_metric_by_horizon(
        metrics_df=metrics_df,
        metric_col="r2",
        output_path=output_dir / "r2_by_horizon.png",
        title="R² by Forecast Horizon",
        ylabel="R²",
    )


def plot_sample_forecasts(
    preds_long_df: pd.DataFrame,
    output_dir: str | Path,
    n_samples: int = 3,
) -> None:
    required_cols = {
        "issue_time",
        "horizon_h",
        "target_time",
        "actual_load_mw",
        "predicted_load_mw",
    }
    missing = required_cols - set(preds_long_df.columns)
    if missing:
        raise ValueError(f"preds_long_df is missing required columns: {missing}")

    output_dir = _ensure_output_dir(output_dir)

    unique_issue_times = (
        preds_long_df["issue_time"]
        .drop_duplicates()
        .sort_values()
        .tolist()
    )

    if len(unique_issue_times) == 0:
        raise ValueError("preds_long_df contains no issue_time values.")

    # choose evenly spaced sample forecast origins
    selected_issue_times = np.linspace(
        0,
        len(unique_issue_times) - 1,
        num=min(n_samples, len(unique_issue_times)),
        dtype=int,
    )
    selected_issue_times = [unique_issue_times[i] for i in selected_issue_times]

    for idx, issue_time in enumerate(selected_issue_times, start=1):
        sample_df = preds_long_df.loc[
            preds_long_df["issue_time"] == issue_time
        ].sort_values("horizon_h")

        plt.figure(figsize=(12, 5))
        plt.plot(
            sample_df["target_time"],
            sample_df["actual_load_mw"],
            label="Actual",
            linewidth=2,
        )
        plt.plot(
            sample_df["target_time"],
            sample_df["predicted_load_mw"],
            label="Predicted",
            linewidth=2,
        )
        plt.xlabel("Target time")
        plt.ylabel("Load (MW)")
        plt.title(f"Sample Forecast #{idx} | Issue time: {issue_time}")
        plt.xticks(rotation=30)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        output_path = output_dir / f"sample_forecast_{idx}.png"
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()

        logging.info("Saved plot: %s", output_path)


def plot_error_heatmap(
    preds_long_df: pd.DataFrame,
    output_dir: str | Path,
    value_col: str = "abs_error_mw",
    max_rows: int = 200,
) -> None:
    required_cols = {"issue_time", "horizon_h", value_col}
    missing = required_cols - set(preds_long_df.columns)
    if missing:
        raise ValueError(f"preds_long_df is missing required columns: {missing}")

    output_dir = _ensure_output_dir(output_dir)

    heatmap_df = preds_long_df.pivot_table(
        index="issue_time",
        columns="horizon_h",
        values=value_col,
        aggfunc="mean",
    ).sort_index()

    if heatmap_df.empty:
        raise ValueError("Heatmap data is empty.")

    # optionally limit rows so the image stays readable
    if len(heatmap_df) > max_rows:
        selected_idx = np.linspace(
            0, len(heatmap_df) - 1, num=max_rows, dtype=int
        )
        heatmap_df = heatmap_df.iloc[selected_idx]

    plt.figure(figsize=(14, 6))
    plt.imshow(heatmap_df.values, aspect="auto", interpolation="nearest")
    plt.colorbar(label=value_col)
    plt.xlabel("Forecast horizon (hours)")
    plt.ylabel("Forecast issue time index")
    plt.title("Absolute Error Heatmap")

    # show a manageable number of x ticks
    horizon_values = heatmap_df.columns.to_list()
    if len(horizon_values) > 0:
        xtick_positions = np.arange(0, len(horizon_values), 24)
        xtick_labels = [horizon_values[i] for i in xtick_positions]
        plt.xticks(xtick_positions, xtick_labels)

    plt.tight_layout()
    output_path = output_dir / "absolute_error_heatmap.png"
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    logging.info("Saved plot: %s", output_path)


def plot_feature_importances(
    importance_dict: dict[int, pd.DataFrame],
    output_dir: str | Path,
    top_n: int = 15,
) -> None:
    output_dir = _ensure_output_dir(output_dir)

    for horizon, imp_df in importance_dict.items():
        required_cols = {"feature", "importance"}
        missing = required_cols - set(imp_df.columns)
        if missing:
            raise ValueError(
                f"Importance DataFrame for horizon {horizon} is missing columns: {missing}"
            )

        top_df = (
            imp_df.sort_values("importance", ascending=False)
            .head(top_n)
            .sort_values("importance", ascending=True)
        )

        plt.figure(figsize=(9, 6))
        plt.barh(top_df["feature"], top_df["importance"])
        plt.xlabel("Importance")
        plt.ylabel("Feature")
        plt.title(f"Top {top_n} Feature Importances | Horizon {horizon}h")
        plt.tight_layout()

        output_path = output_dir / f"feature_importance_h{horizon}.png"
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()

        logging.info("Saved plot: %s", output_path)


def save_evaluation_plots(
    metrics_df: pd.DataFrame,
    preds_long_df: pd.DataFrame,
    importance_dict: dict[int, pd.DataFrame],
    output_dir: str | Path,
    n_sample_forecasts: int = 3,
    top_n_features: int = 15,
) -> None:
    output_dir = _ensure_output_dir(output_dir)

    plot_mae_by_horizon(metrics_df, output_dir)
    plot_rmse_by_horizon(metrics_df, output_dir)
    plot_r2_by_horizon(metrics_df, output_dir)
    plot_sample_forecasts(
        preds_long_df=preds_long_df,
        output_dir=output_dir,
        n_samples=n_sample_forecasts,
    )
    plot_error_heatmap(
        preds_long_df=preds_long_df,
        output_dir=output_dir,
        value_col="abs_error_mw",
    )
    if importance_dict:
        plot_feature_importances(
            importance_dict=importance_dict,
            output_dir=output_dir,
            top_n=top_n_features,
        )