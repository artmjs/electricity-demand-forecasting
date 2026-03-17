import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def load_run(run_dir: str) -> tuple[dict, pd.DataFrame]:
    run_path = Path(run_dir)

    summary_path = run_path / "overall_summary.json"
    metrics_path = run_path / "metrics_by_horizon.csv"

    with open(summary_path, "r") as f:
        summary = json.load(f)

    metrics_df = pd.read_csv(metrics_path)

    return summary, metrics_df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dirs", nargs="+", required=True)
    parser.add_argument("--run-labels", nargs="+", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    if len(args.run_dirs) != len(args.run_labels):
        raise ValueError("run-dirs and run-labels must have the same length")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    metrics_list = []

    for run_dir, label in zip(args.run_dirs, args.run_labels):
        summary, metrics_df = load_run(run_dir)

        summary_rows.append({
            "model_label": label,
            "avg_mae": summary["avg_mae"],
            "avg_rmse": summary["avg_rmse"],
            "avg_r2": summary["avg_r2"],
            "mae_h1": summary["mae_h1"],
            "mae_h24": summary.get("mae_h24"),
            "mae_h168": summary.get("mae_h168"),
            "train_rows": summary["train_rows"],
            "test_rows": summary["test_rows"],
            "n_features": summary["n_features"],
        })

        temp = metrics_df.copy()
        temp["model_label"] = label
        metrics_list.append(temp)

    summary_df = pd.DataFrame(summary_rows)
    all_metrics_df = pd.concat(metrics_list, ignore_index=True)

    summary_df.to_csv(output_dir / "model_comparison_summary.csv", index=False)
    all_metrics_df.to_csv(output_dir / "model_comparison_metrics_by_horizon.csv", index=False)

    # comparison plot: MAE vs horizon
    plt.figure(figsize=(10, 5))
    for label in all_metrics_df["model_label"].unique():
        subset = all_metrics_df.loc[all_metrics_df["model_label"] == label].sort_values("horizon_h")
        plt.plot(subset["horizon_h"], subset["mae"], label=label, linewidth=2)

    plt.xlabel("Forecast horizon (hours)")
    plt.ylabel("MAE")
    plt.title("MAE by Horizon: Model Comparison")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "comparison_mae_by_horizon.png", dpi=150, bbox_inches="tight")
    plt.close()

    # comparison plot: RMSE vs horizon
    plt.figure(figsize=(10, 5))
    for label in all_metrics_df["model_label"].unique():
        subset = all_metrics_df.loc[all_metrics_df["model_label"] == label].sort_values("horizon_h")
        plt.plot(subset["horizon_h"], subset["rmse"], label=label, linewidth=2)

    plt.xlabel("Forecast horizon (hours)")
    plt.ylabel("RMSE")
    plt.title("RMSE by Horizon: Model Comparison")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "comparison_rmse_by_horizon.png", dpi=150, bbox_inches="tight")
    plt.close()

    # comparison plot: R2 vs horizon
    plt.figure(figsize=(10, 5))
    for label in all_metrics_df["model_label"].unique():
        subset = all_metrics_df.loc[all_metrics_df["model_label"] == label].sort_values("horizon_h")
        plt.plot(subset["horizon_h"], subset["r2"], label=label, linewidth=2)

    plt.xlabel("Forecast horizon (hours)")
    plt.ylabel("R²")
    plt.title("R² by Horizon: Model Comparison")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "comparison_r2_by_horizon.png", dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()