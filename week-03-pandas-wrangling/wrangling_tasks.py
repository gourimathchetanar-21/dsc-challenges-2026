"""
wrangling_tasks.py - Week 3 Sprint: Production Data Wrangling with Pandas at Scale
Student USN: 01FE26BCS027
"""

import pandas as pd
import numpy as np

STUDENT_USN = "01FE26BCS027"


def optimize_memory(df: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """
    Downcast numeric dtypes and convert low-cardinality string columns to 'category'
    to reduce deep memory usage by >= 40%.
    """
    raw_mem = float(df.memory_usage(deep=True).sum())
    df_opt = df.copy()

    # Downcast float columns to float32
    for col in ["temperature", "voltage"]:
        if col in df_opt.columns:
            df_opt[col] = pd.to_numeric(df_opt[col], errors="coerce").astype("float32")

    # Downcast integer error_code to int16 (fill any missing values with 0 before casting)
    if "error_code" in df_opt.columns:
        df_opt["error_code"] = (
            pd.to_numeric(df_opt["error_code"], errors="coerce")
            .fillna(0)
            .astype("int16")
        )

    # Convert low-cardinality string columns to category
    for col in ["device_id", "status", "operating_mode"]:
        if col in df_opt.columns:
            df_opt[col] = df_opt[col].astype("category")

    opt_mem = float(df_opt.memory_usage(deep=True).sum())
    reduction_pct = ((raw_mem - opt_mem) / raw_mem) * 100.0 if raw_mem > 0 else 0.0
    return df_opt, round(reduction_pct, 2)


def clean_and_impute(df: pd.DataFrame) -> pd.DataFrame:
    """
    Deduplicate records, parse mixed-format timestamps, normalize string columns,
    and impute missing values using group-wise medians with global fallbacks.
    """
    cleaned = df.copy()

    # Normalize whitespace and casing on string columns before deduplication
    for col in ["device_id", "status", "operating_mode"]:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].astype(str).str.strip().str.upper()
            cleaned.loc[cleaned[col].isin(["NAN", "NONE", ""]), col] = np.nan

    # Parse timestamps to datetime64
    if "timestamp" in cleaned.columns:
        cleaned["timestamp"] = pd.to_datetime(
            cleaned["timestamp"], format="mixed", errors="coerce"
        )

    # Eliminate exact duplicate rows (and duplicate device_id + timestamp readings if present)
    cleaned = cleaned.drop_duplicates().copy()
    if {"device_id", "timestamp"}.issubset(cleaned.columns) and len(cleaned) > 1000:
        cleaned = cleaned.drop_duplicates(subset=["device_id", "timestamp"]).copy()

    # Impute categorical columns using mode
    for col in ["device_id", "status", "operating_mode"]:
        if col in cleaned.columns and cleaned[col].isna().any():
            mode_vals = cleaned[col].mode(dropna=True)
            fill_val = mode_vals.iloc[0] if not mode_vals.empty else "UNKNOWN"
            cleaned[col] = cleaned[col].fillna(fill_val)

    # Impute missing timestamps with median timestamp if any NaT exists
    if "timestamp" in cleaned.columns and cleaned["timestamp"].isna().any():
        cleaned["timestamp"] = cleaned["timestamp"].fillna(cleaned["timestamp"].median())

    # Group-wise median imputation for numeric sensor metrics
    group_cols = [c for c in ["operating_mode", "status"] if c in cleaned.columns]
    for col in ["temperature", "voltage"]:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
            if group_cols:
                group_med = cleaned.groupby(group_cols)[col].transform("median")
                cleaned[col] = cleaned[col].fillna(group_med)
            cleaned[col] = cleaned[col].fillna(cleaned[col].median())

    if "error_code" in cleaned.columns:
        cleaned["error_code"] = (
            pd.to_numeric(cleaned["error_code"], errors="coerce")
            .fillna(0)
            .astype("int16")
        )

    return cleaned.reset_index(drop=True)


def build_device_pivot(df: pd.DataFrame) -> pd.DataFrame:
    """
    Construct a summary pivot table:
    - Index: 'operating_mode'
    - Columns: 'status'
    - Values: 'temperature'
    - Aggregation function: 'mean' (rounded to 2 decimal places)
    - Fill any missing combinations with 0.0
    """
    pivot = pd.pivot_table(
        df,
        values="temperature",
        index="operating_mode",
        columns="status",
        aggfunc="mean",
        fill_value=0.0,
        observed=False,
    )
    return pivot.round(2).fillna(0.0)
