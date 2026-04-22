"""
Tier 3 — Longitudinal Analytics Layer (PRD §24)

Cross-session aggregation, within-subject trend analysis, and cohort-level
summary statistics from accumulated per-session pipeline outputs.

Tier 3 consumes pipeline output dicts (from run_full_pipeline), never raw
data or Tier 1 internals.

Data preconditions are validated at entry; functions raise ValueError with
descriptive messages if minimum data requirements are not met.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import pandas as pd

from neuro.transitions import construct_transition_events


# ---------------------------------------------------------------------------
# 24.3  Session table
# ---------------------------------------------------------------------------

def build_session_table(results: list[dict]) -> pd.DataFrame:
    """
    Produce a flat DataFrame with one row per session.

    Columns include all scalar features from extract_session_features, plus
    metadata columns: session_id, source_file, sheet_name, session_mode,
    analytics_version, schema_version, and normalization context fields.

    Parameters
    ----------
    results : list[dict]
        List of pipeline output dicts from run_full_pipeline.

    Returns
    -------
    pd.DataFrame

    Raises
    ------
    ValueError
        If results is empty.
    """
    if not results:
        raise ValueError(
            "build_session_table requires at least 1 pipeline result."
        )

    rows: list[dict] = []

    for r in results:
        dq = r.get("data_quality", {})
        source = dq.get("source_file", r.get("_source_file", "unknown"))
        sheet = r.get("_sheet_name", dq.get("sheet_name", "unknown"))
        session_id = _make_session_id(source, sheet)

        row: dict[str, Any] = {
            "session_id": session_id,
            "source_file": source,
            "sheet_name": sheet,
            "session_mode": r.get("session_mode"),
            "analytics_version": r.get("analytics_version", ""),
            "schema_version": r.get("schema_version", ""),
        }

        # Normalization context
        nc = r.get("normalization_context", {})
        for key in ("baseline_median", "p10", "p90", "session_min", "session_max"):
            row[f"norm_{key}"] = nc.get(key, 0.0)

        # Session summary scalars
        ss = r.get("session_summary", {})
        for key, val in ss.items():
            if isinstance(val, (int, float)):
                row[f"summary_{key}"] = val
            elif val is None:
                row[f"summary_{key}"] = np.nan

        # Contact integrity scalars
        ci = r.get("contact_integrity", {})
        for key, val in ci.items():
            if isinstance(val, (int, float)):
                row[f"ci_{key}"] = val

        # All flat features
        features = r.get("features", {})
        for key, val in features.items():
            row[f"feat_{key}"] = val

        rows.append(row)

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 24.4  Event table
# ---------------------------------------------------------------------------

def build_event_table(results: list[dict]) -> pd.DataFrame:
    """
    Produce a flat DataFrame with one row per transition event across all
    sessions.

    Columns include all event attributes from construct_transition_events,
    plus session_id to link events to their parent session.

    Parameters
    ----------
    results : list[dict]
        List of pipeline output dicts from run_full_pipeline.

    Returns
    -------
    pd.DataFrame

    Raises
    ------
    ValueError
        If results is empty or no transition events exist.
    """
    if not results:
        raise ValueError(
            "build_event_table requires at least 1 pipeline result."
        )

    rows: list[dict] = []

    for r in results:
        dq = r.get("data_quality", {})
        source = dq.get("source_file", r.get("_source_file", "unknown"))
        sheet = r.get("_sheet_name", dq.get("sheet_name", "unknown"))
        session_id = _make_session_id(source, sheet)

        segments = r.get("segments", [])
        config = {"max_settling_window_s": 60.0}

        eq_for_events = [
            ({**s, "is_equilibrium": False} if s.get("open_circuit", False) else s)
            for s in segments
        ]
        events = construct_transition_events(eq_for_events, config)

        for i, evt in enumerate(events):
            row = {"session_id": session_id, "event_index": i}
            for key in (
                "event_start_time", "event_end_time", "event_duration_s",
                "settling_time_s", "oscillation_count", "stabilized",
                "delta_norm_initial",
            ):
                row[key] = evt.get(key)
            rows.append(row)

    if not rows:
        raise ValueError(
            "build_event_table found no transition events in provided results."
        )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 24.5  Longitudinal trends
# ---------------------------------------------------------------------------

def compute_longitudinal_trends(
    session_table: pd.DataFrame,
    subject_id: str,
) -> dict:
    """
    Compute within-subject trend statistics across ordered sessions.

    Parameters
    ----------
    session_table : pd.DataFrame
        Output of build_session_table, augmented with a "subject_id" column.
        Sessions are assumed ordered chronologically by row index.
    subject_id : str
        Subject identifier to filter on.

    Returns
    -------
    dict with trend statistics per PRD §24.5.

    Raises
    ------
    ValueError
        If fewer than 3 sessions for the subject, or mixed session modes.
    """
    if "subject_id" not in session_table.columns:
        raise ValueError(
            "session_table must contain a 'subject_id' column. "
            "Add subject IDs before calling compute_longitudinal_trends."
        )

    subj = session_table[session_table["subject_id"] == subject_id].copy()

    if len(subj) < 3:
        raise ValueError(
            f"compute_longitudinal_trends requires >= 3 sessions for subject "
            f"{subject_id!r}; found {len(subj)}."
        )

    # Mode homogeneity check
    modes = subj["session_mode"].dropna().unique()
    if len(modes) > 1:
        raise ValueError(
            f"Mixed session modes for subject {subject_id!r}: {list(modes)}. "
            f"Cross-mode comparison requires explicit mode-aware normalization."
        )

    warnings_list: list[str] = []
    session_mode = modes[0] if len(modes) == 1 else None
    if session_mode is None:
        warnings_list.append(
            "No session_mode metadata available; mode boundary not enforced."
        )

    n_sessions = len(subj)
    order = np.arange(n_sessions)

    def _spearman_trend(series_key: str) -> dict:
        if series_key not in subj.columns:
            return {
                "spearman_r": np.nan, "spearman_p": np.nan,
                "direction": "unavailable",
            }

        values = subj[series_key].values.astype(float)
        valid = ~np.isnan(values)

        if valid.sum() < 3:
            return {
                "spearman_r": np.nan, "spearman_p": np.nan,
                "direction": "insufficient_data",
            }

        from scipy.stats import spearmanr
        r, p = spearmanr(order[valid], values[valid])

        if p > 0.05:
            direction = "stable"
        elif r > 0:
            direction = "increasing"
        else:
            direction = "decreasing"

        return {
            "spearman_r": float(r),
            "spearman_p": float(p),
            "direction": direction,
        }

    intensity_trend = _spearman_trend("norm_baseline_median")
    equilibrium_trend = _spearman_trend("summary_equilibrium_fraction")
    settling_trend = _spearman_trend("feat_mean_settling_time_s")
    symmetry_trend = _spearman_trend("feat_asymmetry_index")

    # Coefficient of variation for key metrics
    cv_dict = {}
    for metric_key in (
        "norm_baseline_median",
        "summary_equilibrium_fraction",
        "feat_mean_settling_time_s",
    ):
        if metric_key in subj.columns:
            vals = subj[metric_key].dropna().values.astype(float)
            if len(vals) > 1 and np.mean(vals) != 0:
                cv_dict[metric_key] = float(
                    np.std(vals, ddof=1) / abs(np.mean(vals))
                )
            else:
                cv_dict[metric_key] = np.nan

    return {
        "subject_id": subject_id,
        "n_sessions": n_sessions,
        "session_mode": session_mode,
        "intensity_trend": intensity_trend,
        "equilibrium_trend": equilibrium_trend,
        "settling_trend": settling_trend,
        "symmetry_trend": symmetry_trend,
        "coefficient_of_variation": cv_dict,
        "warnings": warnings_list,
        "disclaimer": (
            "Intensity trends are descriptive only and require correlation "
            "with external outcomes data (ROM, patient-reported outcomes) "
            "before clinical interpretation."
        ),
    }


# ---------------------------------------------------------------------------
# 24.7  Cohort summary
# ---------------------------------------------------------------------------

def compute_cohort_summary(session_table: pd.DataFrame) -> dict:
    """
    Compute cohort-level summary statistics across all subjects.

    Parameters
    ----------
    session_table : pd.DataFrame
        Must contain "subject_id" column.

    Returns
    -------
    dict with cohort-level statistics.

    Raises
    ------
    ValueError
        If fewer than 2 subjects.
    """
    if "subject_id" not in session_table.columns:
        raise ValueError("session_table must contain a 'subject_id' column.")

    subjects = session_table["subject_id"].nunique()
    if subjects < 2:
        raise ValueError(
            f"compute_cohort_summary requires >= 2 subjects; found {subjects}."
        )

    summary_metrics = {}
    for col in session_table.select_dtypes(include="number").columns:
        vals = session_table[col].dropna()
        if len(vals) > 0:
            summary_metrics[col] = {
                "mean": float(vals.mean()),
                "std": float(vals.std()),
                "median": float(vals.median()),
                "min": float(vals.min()),
                "max": float(vals.max()),
                "n": int(len(vals)),
            }

    return {
        "n_subjects": subjects,
        "n_sessions": len(session_table),
        "sessions_per_subject": {
            "mean": float(session_table.groupby("subject_id").size().mean()),
            "min": int(session_table.groupby("subject_id").size().min()),
            "max": int(session_table.groupby("subject_id").size().max()),
        },
        "metric_summaries": summary_metrics,
        "disclaimer": (
            "Cohort statistics are descriptive only. Clinical conclusions "
            "require correlation with external outcomes data."
        ),
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_session_id(source: str, sheet: str) -> str:
    raw = f"{source}::{sheet}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]