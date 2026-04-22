import re
import warnings
from typing import Union

import pandas as pd


# ---------------------------------------------------------------------
# Timestamp coercion
# ---------------------------------------------------------------------
_PLAUSIBLE_TS_CUTOFF = pd.Timestamp("2000-01-01")
_EXCEL_SERIAL_ORIGIN = pd.Timestamp("1899-12-30")


def _coerce_timestamp(series: pd.Series) -> pd.Series:
    """
    Coerce a timestamp-like column into real datetimes.

    Priority:
      1) Parse as datetime strings/objects (normal case).
         After acceptance, any values that parsed as implausibly early dates
         (before 2000-01-01) are re-examined: if the original value is a float
         in the range typical of Excel serial dates (days since 1899-12-30),
         it is re-converted using that origin.  This handles mixed columns where
         most cells are proper datetimes but a trailing block was saved as Excel
         date serial numbers.
      2) If mostly numeric, treat as elapsed seconds and anchor at a fixed t0.

    This prevents the "1970-epoch nanoseconds" issue when a file stores time
    as numeric elapsed seconds.
    """
    # 1) Try normal datetime parsing
    dt = pd.to_datetime(series, errors="coerce")

    # If at least half (or >=3) parse successfully, accept as real datetimes
    non_null = series.dropna()
    if len(non_null) == 0:
        return dt
    if dt.notna().sum() >= max(3, int(0.5 * len(non_null))):
        # Patch any near-epoch entries that may be Excel serial date floats.
        # Excel serials are floats (days since 1899-12-30); plausible session
        # dates fall in roughly 30000–60000 (1982–2064).  Anything parsed as
        # pre-2000 that is also numeric in that range is reinterpreted.
        suspect = dt.notna() & (dt < _PLAUSIBLE_TS_CUTOFF)
        if suspect.any():
            orig_num = pd.to_numeric(series, errors="coerce")
            excel_ts = _EXCEL_SERIAL_ORIGIN + pd.to_timedelta(orig_num, unit="D")
            # Accept the Excel conversion only where it yields a plausible date
            excel_ok = excel_ts.notna() & (excel_ts >= _PLAUSIBLE_TS_CUTOFF)
            dt = dt.where(~(suspect & excel_ok), excel_ts)
        return dt

    # 2) Try numeric elapsed seconds
    s_num = pd.to_numeric(series, errors="coerce")
    if s_num.notna().sum() == 0:
        return dt  # all NaT

    s_min = float(s_num.min())
    t0 = pd.Timestamp("2000-01-01")  # arbitrary anchor; only deltas matter
    return t0 + pd.to_timedelta(s_num - s_min, unit="s")


# ---------------------------------------------------------------------
# Helpers for ingestion paths
# ---------------------------------------------------------------------
def _warn_large_timestamp_gaps(df_clean: pd.DataFrame) -> None:
    time_diffs = df_clean["timestamp"].diff().dt.total_seconds()
    if not time_diffs.dropna().empty and time_diffs.dropna().max() > 10:
        warnings.warn("Large timestamp gap detected (>10 s).")


def _structured_fast_path(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]] | None:
    """
    If df already contains timestamp + ch1..ch15 numeric columns, normalize and return.
    Returns None if not applicable.
    """
    lower_map = {str(c).strip().lower(): c for c in df.columns}

    # timestamp variants
    ts_candidates = ["timestamp", "time", "datetime", "date/time", "date time"]
    timestamp_col = None
    for name in ts_candidates:
        if name in lower_map:
            timestamp_col = lower_map[name]
            break

    # channel columns
    ch_cols = []
    for i in range(1, 16):
        key = f"ch{i}"
        if key in lower_map:
            ch_cols.append(lower_map[key])

    # Require timestamp + a meaningful number of channels to avoid false positives
    if timestamp_col is None or len(ch_cols) < 9:
        return None

    df_clean = df[[timestamp_col] + ch_cols].copy()
    df_clean.rename(columns={timestamp_col: "timestamp"}, inplace=True)

    df_clean["timestamp"] = _coerce_timestamp(df_clean["timestamp"])
    df_clean = df_clean.dropna(subset=["timestamp"])

    # Ensure all ch1..ch15 exist; coerce numeric and fill missing
    for i in range(1, 16):
        col = f"ch{i}"
        if col in df_clean.columns:
            df_clean[col] = pd.to_numeric(df_clean[col], errors="coerce").fillna(0.0)
        else:
            df_clean[col] = 0.0

    df_clean = (
        df_clean.sort_values("timestamp")
        .drop_duplicates(subset="timestamp")
        .reset_index(drop=True)
    )

    _warn_large_timestamp_gaps(df_clean)
    channels = [f"ch{i}" for i in range(1, 16)]
    return df_clean[["timestamp"] + channels], channels


def _sync_chi_fast_path(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]] | None:
    """
    Parse raw control box logs that contain payload strings like:
      sync:chi:<n>:<hex>:$

    - Finds a payload column containing 'sync:chi:'
    - Extracts the hex blob
    - Interprets each 2 hex chars as one channel intensity (int)
    - Outputs timestamp + ch1..ch15

    Returns None if not applicable.
    """
    payload_col = None
    for col in df.columns:
        s = df[col].astype(str)
        if s.str.contains("sync:chi:", na=False).any():
            payload_col = col
            break
    if payload_col is None:
        return None

    # Choose a timestamp column: first column whose values are plausible datetimes
    # (year >= 2000) or, failing that, numeric elapsed-seconds values.
    #
    # Plausibility guard: integer columns (e.g. log sequence numbers like 10612352)
    # are silently interpreted as nanoseconds since epoch by pd.to_datetime, giving
    # valid-looking but near-1970 timestamps.  When a column parses as datetimes but
    # all results are before 2000-01-01 we skip it entirely — including the numeric
    # fallback — so the same column cannot re-enter via a different check.
    _PLAUSIBLE_CUTOFF = pd.Timestamp("2000-01-01")
    timestamp_col = None
    for col in df.columns:
        if col == payload_col:
            continue
        non_null = df[col].dropna()
        if non_null.empty:
            continue
        dt = pd.to_datetime(non_null.iloc[:5], errors="coerce")
        if dt.notna().any():
            # Column parses as datetimes.  Accept only if at least one result is
            # on or after the plausibility cutoff.  If all results are near epoch,
            # skip this column entirely (do not fall through to the numeric check).
            if (dt.dropna() >= _PLAUSIBLE_CUTOFF).any():
                timestamp_col = col
                break
            continue  # near-epoch result — not a real timestamp column
        # Values do not parse as datetimes at all: try as numeric elapsed seconds.
        num = pd.to_numeric(non_null.iloc[:5], errors="coerce")
        if num.notna().any():
            timestamp_col = col
            break

    if timestamp_col is None:
        return None

    hex_re = re.compile(r"sync:chi:\d+:(?P<hex>[0-9a-fA-F]+):\$")
    records: list[dict] = []

    for _, row in df.iterrows():
        payload = str(row[payload_col])
        m = hex_re.search(payload)
        if not m:
            continue

        hex_str = m.group("hex")

        # Parse every 2 hex chars as a value
        vals: list[int] = []
        for i in range(0, len(hex_str), 2):
            byte = hex_str[i : i + 2]
            if len(byte) < 2:
                break
            vals.append(int(byte, 16))

        rec = {"timestamp": row[timestamp_col]}
        for i in range(15):
            rec[f"ch{i+1}"] = float(vals[i]) if i < len(vals) else 0.0
        records.append(rec)

    if not records:
        return None

    df_clean = pd.DataFrame(records)
    df_clean["timestamp"] = _coerce_timestamp(df_clean["timestamp"])
    df_clean = df_clean.dropna(subset=["timestamp"])

    df_clean = (
        df_clean.sort_values("timestamp")
        .drop_duplicates(subset="timestamp")
        .reset_index(drop=True)
    )

    _warn_large_timestamp_gaps(df_clean)
    channels = [f"ch{i}" for i in range(1, 16)]
    return df_clean[["timestamp"] + channels], channels


# ---------------------------------------------------------------------
# Private core: all parsing logic + quality tracking
# ---------------------------------------------------------------------
def _load_core(
    filepath: str, sheet_name: Union[int, str] = 0
) -> tuple[pd.DataFrame, list[str], dict]:
    """
    Load and parse a session file, returning the cleaned DataFrame, active
    channel list, and a data_quality dict.

    quality_dict keys:
        ingestion_mode              "structured" | "sync_chi" | "intensity_legacy"
        n_rows_raw                  rows after initial read + dropna(how="all")
        n_rows_parsed               rows in final df_clean (post-dedup)
        n_unique_timestamps         unique timestamp values in df_clean
        timestamp_min               ISO 8601 string
        timestamp_max               ISO 8601 string
        max_dt_s                    largest gap between consecutive timestamps (s)
        duplicates_dropped          n_rows_raw - n_rows_parsed (includes all cleaning)
        missing_channel_values_filled  NaN→0.0 fills; meaningful for structured path only
        warnings                    list of warning message strings captured during load
    """
    with warnings.catch_warnings(record=True) as _caught:
        warnings.simplefilter("always")

        # ── 1. Read raw ────────────────────────────────────────────────
        if filepath.endswith(".xlsx"):
            df_raw = pd.read_excel(filepath, sheet_name=sheet_name)
        elif filepath.endswith(".csv"):
            df_raw = pd.read_csv(filepath)
        else:
            raise ValueError("Unsupported file type.")

        df_raw = df_raw.dropna(how="all")
        n_rows_raw = len(df_raw)

        # ── 2. Structured fast-path ────────────────────────────────────
        structured = _structured_fast_path(df_raw)
        if structured is not None:
            df_clean, channels = structured
            ingestion_mode = "structured"
            # Count NaN/non-numeric values that were filled with 0.0
            lower_map = {str(c).strip().lower(): c for c in df_raw.columns}
            missing_filled = 0
            for i in range(1, 16):
                raw_col = lower_map.get(f"ch{i}")
                if raw_col is not None:
                    missing_filled += int(
                        pd.to_numeric(df_raw[raw_col], errors="coerce").isna().sum()
                    )
        else:
            # ── 3. sync:chi fast-path ──────────────────────────────────
            sync_parsed = _sync_chi_fast_path(df_raw)
            if sync_parsed is not None:
                df_clean, channels = sync_parsed
                ingestion_mode = "sync_chi"
                missing_filled = 0  # channels constructed from hex; no NaN fill
            else:
                # ── 4. Legacy "Intensity:" fallback ───────────────────
                timestamp_col = None
                intensity_col = None

                for col in df_raw.columns:
                    series = df_raw[col].astype(str)

                    if timestamp_col is None:
                        try:
                            _ = pd.to_datetime(
                                series.dropna().iloc[0], errors="coerce"
                            )
                            if pd.notna(_):
                                timestamp_col = col
                        except Exception:
                            pass

                    if intensity_col is None and series.str.contains(
                        "Intensity:", na=False
                    ).any():
                        intensity_col = col

                if timestamp_col is None:
                    raise ValueError("Could not detect timestamp column.")
                if intensity_col is None:
                    raise ValueError("Could not detect intensity column.")

                records: list[dict] = []

                for _, row in df_raw.iterrows():
                    cell = str(row[intensity_col])
                    if "Intensity:" not in cell:
                        continue

                    ts = _coerce_timestamp(
                        pd.Series([row[timestamp_col]])
                    ).iloc[0]
                    if pd.isna(ts):
                        continue

                    values_str = cell.split("Intensity:")[-1].strip()
                    try:
                        values = [float(v) for v in values_str.split()]
                    except Exception:
                        continue

                    rec = {"timestamp": ts}
                    for i in range(15):
                        rec[f"ch{i+1}"] = values[i] if i < len(values) else 0.0
                    records.append(rec)

                if not records:
                    raise ValueError("No valid stimulation records found.")

                df_clean = pd.DataFrame(records)
                df_clean = (
                    df_clean.sort_values("timestamp")
                    .drop_duplicates(subset="timestamp")
                    .reset_index(drop=True)
                )

                _warn_large_timestamp_gaps(df_clean)
                channels = [f"ch{i}" for i in range(1, 16)]
                df_clean = df_clean[["timestamp"] + channels]
                ingestion_mode = "intensity_legacy"
                missing_filled = 0

    # ── 5. Quality metrics from final df_clean ─────────────────────────
    n_rows_parsed = len(df_clean)
    time_diffs = df_clean["timestamp"].diff().dt.total_seconds().dropna()
    max_dt_s = float(time_diffs.max()) if not time_diffs.empty else 0.0

    quality: dict = {
        "ingestion_mode": ingestion_mode,
        "n_rows_raw": n_rows_raw,
        "n_rows_parsed": n_rows_parsed,
        "n_unique_timestamps": int(df_clean["timestamp"].nunique()),
        "timestamp_min": df_clean["timestamp"].min().isoformat(),
        "timestamp_max": df_clean["timestamp"].max().isoformat(),
        "max_dt_s": max_dt_s,
        "duplicates_dropped": max(0, n_rows_raw - n_rows_parsed),
        "missing_channel_values_filled": missing_filled,
        "warnings": [str(w.message) for w in _caught],
    }

    return df_clean, channels, quality


# ---------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------
def load_session(filepath: str, sheet_name: Union[int, str] = 0):
    """
    Load Neuro20 session file (.xlsx or .csv).
    Supports three input styles:
      1) Structured: timestamp + ch1..ch15 numeric columns
      2) Raw control box logs: payload strings containing 'sync:chi:...:<hex>:$'
      3) Legacy payload column: cells containing 'Intensity: <15 values>'

    Returns:
      df_clean (timestamp + ch1..ch15), channels list
    """
    df, channels, _ = _load_core(filepath, sheet_name)
    return df, channels


def load_session_with_quality(filepath: str, sheet_name: Union[int, str] = 0):
    """
    Same as load_session but also returns a data_quality dict as the third element.

    Returns:
      df_clean (timestamp + ch1..ch15), channels list, data_quality dict
    """
    return _load_core(filepath, sheet_name)