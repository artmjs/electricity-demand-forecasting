import argparse
import pandas as pd
import glob
import os


def load_and_merge_demand_data(
    folder: str,
    pattern: str = "*.csv",
    sep: str = "\t",
    area_map_code: str = "NL",
    resolution_code: str = "PT15M",
    drop_duplicates: bool = True,
    aggregate_hourly: bool = True,
    save_outputs: bool = False,
    output_15min_path: str = "merged_demand_15min.parquet",
    output_60m_path: str = "merged_demand_hourly.parquet",
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """
    Load monthly electricity demand files from ENTSOE file library, clean them, merge them. 
    Allows for optional aggregation from 15m to 60m resolution.

    CSVs have to have the following columns:

    "DateTime(UTC)",
    "ResolutionCode",
    "AreaCode",
    "AreaDisplayName",
    "AreaMapCode",
    "TotalLoad[MW]",
    "UpdateTime(UTC)" 

    Parameters
    ----------
    folder : str
        Folder containing the CSV files.
    pattern : str, default "*.csv"
        File pattern to match.
    sep : str, default "\\t"
        File separator. Use "\\t" for tab-separated files.
    drop_duplicates : bool, default True
        Remove duplicate timestamps.
    aggregate_hourly : bool, default True
        Create an hourly aggregated dataset.
    save_outputs : bool, default False
        Whether to save the merged outputs to Parquet files.
    output_15min_path : str
        File path for saving the merged 15m data.
    output_hourly_path : str
        File path for saving the 60m aggregated data.

    Returns
    -------
    merged_15min : pd.DataFrame
        Cleaned and merged 15m dataset.
    hourly : pd.DataFrame or None
        Hourly aggregated dataset, or None if aggregate_hourly=False.
    """

    files = sorted(glob.glob(os.path.join(folder, pattern)))
    if not files:
        raise FileNotFoundError(f"No files found in {folder!r} matching {pattern!r}.")

    dfs = []

    for f in files:
        df = pd.read_csv(f, sep=sep)

        # keep only relevant columns
        df = df[
            [
                "DateTime(UTC)",
                "ResolutionCode",
                "AreaCode",
                "AreaDisplayName",
                "AreaMapCode",
                "TotalLoad[MW]",
                "UpdateTime(UTC)",
            ]
        ].copy()

        # rename columns
        df = df.rename(
            columns={
                "DateTime(UTC)": "datetime_utc",
                "ResolutionCode": "resolution_code",
                "AreaCode": "area_code",
                "AreaDisplayName": "area_name",
                "AreaMapCode": "area_map_code",
                "TotalLoad[MW]": "total_load_mw",
                "UpdateTime(UTC)": "update_time_utc",
            }
        )

        # filter based on area code and resolution code
        df = df[
            (df["area_map_code"] == area_map_code) &
            (df["resolution_code"] == resolution_code)
        ].copy()
 
        # parse datetime columns
        df["datetime_utc"] = pd.to_datetime(df["datetime_utc"], errors="coerce", utc=True)
        df["update_time_utc"] = pd.to_datetime(df["update_time_utc"], errors="coerce", utc=True)

        # remove rows with invalid timestamps
        df = df.dropna(subset=["datetime_utc"])

        # add source column
        df["source_file"] = os.path.basename(f)

        dfs.append(df)

    # merge all monthly files
    merged_15min = pd.concat(dfs, ignore_index=True)
    merged_15min = merged_15min.sort_values("datetime_utc").reset_index(drop=True)

    print("Unique area_map_code:", merged_15min["area_map_code"].unique())
    print("Unique resolution_code:", merged_15min["resolution_code"].unique())
    print("Time range:", merged_15min["datetime_utc"].min(), "to", merged_15min["datetime_utc"].max())

    # duplicate check
    dup_count = merged_15min.duplicated(subset=["datetime_utc"]).sum()
    print(f"Duplicate timestamps after filtering: {dup_count}")

    if drop_duplicates:
        merged_15min = merged_15min.drop_duplicates(subset=["datetime_utc"], keep="first")

    hourly = None
    if aggregate_hourly:
        hourly = (
            merged_15min
            .set_index("datetime_utc")
            .resample("h")["total_load_mw"]
            .mean()
            .reset_index()
            .rename(columns={"datetime_utc": "timestamp_utc"})
        )

    if save_outputs:
        merged_15min.to_parquet(output_15min_path, index=False)
        if hourly is not None:
            hourly.to_parquet(output_60m_path, index=False)

    return merged_15min, hourly


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Clean monthly ENTSO-E demand CSVs and optionally aggregate them to hourly resolution."
    )
    parser.add_argument(
        "--input-dir",
        default="data/raw/demand",
        help="Directory containing the monthly demand CSV files.",
    )
    parser.add_argument(
        "--pattern",
        default="*.csv",
        help="Glob pattern used to select demand files inside input-dir.",
    )
    parser.add_argument(
        "--area-map-code",
        default="NL",
        help="AreaMapCode filter applied before merging.",
    )
    parser.add_argument(
        "--resolution-code",
        default="PT15M",
        help="ResolutionCode filter applied before merging.",
    )
    parser.add_argument(
        "--sep",
        default="\t",
        help="CSV separator used in the source files.",
    )
    parser.add_argument(
        "--keep-duplicates",
        action="store_true",
        help="Keep duplicate timestamps instead of dropping them.",
    )
    parser.add_argument(
        "--no-hourly",
        action="store_true",
        help="Skip hourly aggregation and only write the 15-minute parquet.",
    )
    parser.add_argument(
        "--output-15min-path",
        default="data/interim/demand/merged_demand_15m.parquet",
        help="Path for the merged 15-minute parquet.",
    )
    parser.add_argument(
        "--output-60m-path",
        default="data/interim/demand/merged_demand_60m.parquet",
        help="Path for the hourly parquet.",
    )
    args = parser.parse_args()

    merged_15min, hourly = load_and_merge_demand_data(
        folder=args.input_dir,
        pattern=args.pattern,
        sep=args.sep,
        area_map_code=args.area_map_code,
        resolution_code=args.resolution_code,
        drop_duplicates=not args.keep_duplicates,
        aggregate_hourly=not args.no_hourly,
        save_outputs=True,
        output_15min_path=args.output_15min_path,
        output_60m_path=args.output_60m_path,
    )

    print("Saved merged 15-minute demand:", args.output_15min_path)
    print("Merged 15-minute shape:", merged_15min.shape)
    if hourly is not None:
        print("Saved hourly demand:", args.output_60m_path)
        print("Hourly demand shape:", hourly.shape)


if __name__ == "__main__":
    main()
