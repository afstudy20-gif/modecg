from __future__ import annotations

import csv
import io
import re

import numpy as np
import pandas as pd

from app.models import ECGRecording


TIME_HINTS = {"time", "timestamp", "seconds", "secs", "sec", "ms", "milliseconds", "t"}
COMMON_DELIMITERS = ",;\t|"


def load_csv_recording(csv_bytes: bytes, sample_rate_hz: float | None = None) -> ECGRecording:
    df = _read_csv_bytes(csv_bytes)
    if df.empty:
        raise ValueError("The CSV file is empty.")

    numeric_df = df.apply(pd.to_numeric, errors="coerce")
    numeric_columns = [col for col in numeric_df.columns if numeric_df[col].notna().any()]
    if not numeric_columns:
        raise ValueError("No numeric ECG columns were found in the CSV file.")

    time_column = _pick_time_column(numeric_columns)
    inferred_sample_rate = None

    if time_column is not None:
        inferred_sample_rate = _infer_sample_rate_from_time(numeric_df[time_column].to_numpy(), time_column)

    final_sample_rate = float(sample_rate_hz or inferred_sample_rate or 500.0)
    if final_sample_rate <= 0:
        raise ValueError("Sample rate must be positive.")

    if sample_rate_hz is not None:
        sample_rate_origin = "provided"
    elif inferred_sample_rate is not None:
        sample_rate_origin = "inferred"
    else:
        sample_rate_origin = "assumed"

    lead_columns = [col for col in numeric_columns if col != time_column]
    if not lead_columns:
        raise ValueError("No lead columns remain after removing the detected time column.")

    lead_frame = numeric_df[lead_columns].copy()
    lead_frame = lead_frame.interpolate(limit_direction="both").ffill().bfill()
    lead_frame = lead_frame.dropna(axis=0, how="all")
    if lead_frame.empty:
        raise ValueError("Lead columns contain only missing values after interpolation.")

    signal = lead_frame.to_numpy(dtype=float).T

    return ECGRecording(
        lead_names=[str(col) for col in lead_columns],
        signal=signal,
        sample_rate_hz=final_sample_rate,
        source="csv",
        metadata={
            "rows": int(lead_frame.shape[0]),
            "leads": int(lead_frame.shape[1]),
            "time_column": time_column,
            "sample_rate_inferred": inferred_sample_rate,
            "sample_rate_origin": sample_rate_origin,
            "sample_rate_assumed": sample_rate_origin == "assumed",
        },
    )


def _read_csv_bytes(csv_bytes: bytes) -> pd.DataFrame:
    sample = csv_bytes[:4096].decode("utf-8", errors="ignore")
    delimiter = _detect_delimiter(sample)
    if delimiter is None:
        return pd.read_csv(io.BytesIO(csv_bytes))
    return pd.read_csv(io.BytesIO(csv_bytes), sep=delimiter)


def _detect_delimiter(sample: str) -> str | None:
    if not sample.strip():
        return None
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=COMMON_DELIMITERS)
    except csv.Error:
        return None
    return str(dialect.delimiter)


def _pick_time_column(columns: list[str]) -> str | None:
    for col in columns:
        normalized = re.sub(r"[^a-z]", "", str(col).lower())
        if normalized in TIME_HINTS or "time" in normalized:
            return col
    return None


def _infer_sample_rate_from_time(time_values: np.ndarray, column_name: str) -> float | None:
    clean = np.asarray(time_values, dtype=float)
    clean = clean[np.isfinite(clean)]
    if clean.size < 3:
        return None

    diffs = np.diff(clean)
    diffs = diffs[diffs > 0]
    if diffs.size == 0:
        return None

    median_diff = float(np.median(diffs))
    normalized_name = column_name.lower()

    if "ms" in normalized_name or "milli" in normalized_name:
        seconds = median_diff / 1000.0
    elif median_diff > 0.5:
        # Many exported ECG CSVs store time in milliseconds.
        seconds = median_diff / 1000.0
    else:
        seconds = median_diff

    if seconds <= 0:
        return None

    sample_rate_hz = 1.0 / seconds
    if not 10.0 <= sample_rate_hz <= 5000.0:
        return None

    return float(sample_rate_hz)
