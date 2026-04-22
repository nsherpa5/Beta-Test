"""
neuro/pipeline.py

End-to-end orchestrator for the Neuro20 Session Intelligence Engine.

Pipeline order (canonical per PRD §4):
    1.  Data ingestion
    2.  Data quality capture
    3.  Segmentation
    4.  Open-circuit detection          ← must precede equilibrium detection
    5.  Equilibrium detection
    6.  Tier 2 metric computation
    7.  Transition event construction   ← handled inside compute_stability_metrics
    8.  Normalization context computation
    9.  Feature extraction
    10. Return structured output dict

The return dict satisfies the ground truth contract in PRD §21.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from neuro import ANALYTICS_VERSION, SCHEMA_VERSION
from neuro.loader import load_session_with_quality
from neuro.segments import build_segments
from neuro.equilibrium import detect_equilibrium
from neuro.open_circuit import detect_open_circuit_events
from neuro.stability_metrics import compute_stability_metrics
from neuro.features import extract_session_features


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_metadata(
    filepath: str,
    sheet_name: int | str,
    session_mode: str | None,
    device_id: str | None,
) -> dict:
    """
    Construct the metadata block required by PRD §5.2 and §21.

    session_id is a deterministic string built from source_file and
    sheet_name so that the same session always produces the same key,
    enabling stable joins across longitudinal datasets (PRD §22).

    device_id and session_mode are passed through unchanged and are never
    inferred from the data.
    """
    source_file = os.path.basename(filepath)
    sheet_label = str(sheet_name)
    session_id = f"{source_file}::{sheet_label}"

    return {
        "session_id":   session_id,
        "source_file":  source_file,
        "sheet_name":   sheet_label,
        "session_mode": session_mode,
        "device_id":    device_id,
    }


def _build_normalization_context(df: pd.DataFrame, channels: list[str]) -> dict:
    """
    Compute per-session normalization parameters from all active channel
    values across the entire session (PRD §15.4).

    Zero values are excluded because they represent inactive or reserved
    channels, not genuine therapeutic intensities.  The resulting
    statistics reflect only the commanded stimulation range.

    These parameters are returned in the pipeline output dict so that
    downstream consumers (dashboard, cross-session comparison, Tier 3)
    can normalize on demand without re-reading raw data.
    """
    channel_values = df[channels].to_numpy(dtype=float)
    active_values = channel_values[channel_values > 0]

    if len(active_values) > 0:
        return {
            "baseline_median": float(np.median(active_values)),
            "p10":             float(np.percentile(active_values, 10)),
            "p90":             float(np.percentile(active_values, 90)),
            "session_min":     float(np.min(active_values)),
            "session_max":     float(np.max(active_values)),
        }

    # No active channel values — return zero-filled context.
    # This can occur for zero-vector sessions (e.g. Cool Down rest) or
    # malformed data.  Callers should check session_min == 0.0 as a
    # signal that normalization parameters are not meaningful.
    return {
        "baseline_median": 0.0,
        "p10":             0.0,
        "p90":             0.0,
        "session_min":     0.0,
        "session_max":     0.0,
    }


def _build_calibration_placeholder() -> dict:
    """
    Return the calibration stub required by PRD §21.

    The calibration framework is defined (PRD §8.1) but deferred pending
    a multi-session dataset.  Until it is implemented, every pipeline run
    must include this placeholder so that downstream consumers can detect
    whether threshold selection was performed programmatically or left at
    the caller-supplied default.
    """
    return {"calibration_enabled": False}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_full_pipeline(
    filepath: str,
    config: dict,
    session_mode: str | None = None,
    sheet_name: int | str = 0,
    device_id: str | None = None,
) -> dict:
    """
    Execute the complete analytics pipeline on a single session file and
    return a structured output dict satisfying the ground truth contract
    in PRD §21.

    Parameters
    ----------
    filepath : str
        Path to the .xlsx or .csv session export.
    config : dict
        Threshold configuration.

        Required keys:
            delta_threshold       float   equilibrium classification (PRD §7.2)
            min_stable_duration   float   minimum equilibrium segment duration (PRD §7.2)

        Optional keys (defaults applied internally):
            max_settling_window_s float   transition settling window, default 60.0 (PRD §12.4)
            open_circuit_threshold float  OC detection level, default 10.0 mA (PRD §14.1)
            oc_min_duration_s     float   minimum OC duration, default 2.0 s  (PRD §14.1)

    session_mode : str or None
        Session mode label (e.g. "Conditioning", "Strength").  Stored as
        metadata only; never inferred from data (PRD §15.5).
    sheet_name : int or str
        Excel sheet to load.  Passed directly to the loader.
    device_id : str or None
        Device identifier if known.  Stored as metadata only; never
        inferred from data (PRD §5.2).

    Returns
    -------
    dict
        Satisfies the ground truth contract (PRD §21).  Keys:

        analytics_version     str    engine version (PRD §18.3, §21)
        schema_version        str    feature schema version (PRD §18.3, §21)
        metadata              dict   session_id, source_file, sheet_name,
                                     session_mode, device_id (PRD §5.2)
        data_quality          dict   ingestion quality metrics (PRD §5.5)
        calibration           dict   {"calibration_enabled": False} until
                                     §8.1 is implemented (PRD §21)
        session_summary       dict   equilibrium aggregate metrics (PRD §7.3)
        contact_integrity     dict   open-circuit metrics (PRD §14.3)
        stability_metrics     dict   full Tier 2 metrics (PRD §11–§12)
        normalization_context dict   per-session normalization params (PRD §15.4)
        features              dict   flat scalar feature dict (PRD §17)
        segments              list   annotated segment list (OC + eq flags)
        session_mode          str|None  passed through from parameter
    """
    # ------------------------------------------------------------------
    # Steps 1–2: Ingestion + data quality
    # ------------------------------------------------------------------
    df, channels, data_quality = load_session_with_quality(
        filepath, sheet_name=sheet_name
    )

    # ------------------------------------------------------------------
    # Step 3: Segmentation
    # ------------------------------------------------------------------
    segments = build_segments(df, channels)

    # ------------------------------------------------------------------
    # Step 4: Open-circuit detection
    #
    # Must run before detect_equilibrium so that OC flags are present on
    # all segments when equilibrium classification executes.  The flags
    # propagate into the equilibrium layer via {**seg, ...} spreading.
    # ------------------------------------------------------------------
    annotated_segments, contact_integrity = detect_open_circuit_events(
        segments, channels, config
    )

    # ------------------------------------------------------------------
    # Step 5: Equilibrium detection (Tier 1 — locked)
    # ------------------------------------------------------------------
    equilibrium_segments, session_summary = detect_equilibrium(
        annotated_segments, config
    )

    # ------------------------------------------------------------------
    # Step 6–7: Tier 2 metric computation + transition event construction
    #
    # Confirmed open-circuit segments are demoted to non-equilibrium so
    # they are excluded from physiological indices (asymmetry, variance,
    # participation rate) while still contributing to ramp acceleration
    # and other non-equilibrium calculations.
    # Suspect-only segments are NOT demoted (PRD §14.2).
    # ------------------------------------------------------------------
    equilibrium_segments_for_metrics = [
        ({**s, "is_equilibrium": False} if s.get("open_circuit", False) else s)
        for s in equilibrium_segments
    ]

    stability_metrics = compute_stability_metrics(
        equilibrium_segments_for_metrics,
        annotated_segments,
        df,
        channels,
        config,
    )

    # ------------------------------------------------------------------
    # Step 8: Normalization context
    # ------------------------------------------------------------------
    normalization_context = _build_normalization_context(df, channels)

    # ------------------------------------------------------------------
    # Step 9: Feature extraction
    # ------------------------------------------------------------------
    features = extract_session_features(session_summary, stability_metrics)

    # ------------------------------------------------------------------
    # Step 10: Assemble and return ground truth output dict (PRD §21)
    # ------------------------------------------------------------------
    return {
        # Versioning — required on every run (PRD §18.3, §21)
        "analytics_version":    ANALYTICS_VERSION,
        "schema_version":       SCHEMA_VERSION,

        # Identity metadata (PRD §5.2, §21)
        "metadata":             _build_metadata(
                                    filepath, sheet_name,
                                    session_mode, device_id
                                ),

        # Ingestion quality (PRD §5.5, §21)
        "data_quality":         data_quality,

        # Calibration placeholder (PRD §8.1, §21)
        "calibration":          _build_calibration_placeholder(),

        # Core analytical outputs (PRD §7.3, §14.3, §11–§12, §21)
        "session_summary":      session_summary,
        "contact_integrity":    contact_integrity,
        "stability_metrics":    stability_metrics,

        # Normalization parameters (PRD §15.4, §21)
        "normalization_context": normalization_context,

        # Flat feature vector for ML / CSV export (PRD §17, §21)
        "features":             features,

        # Full annotated segment list for dashboard and Tier 3 (PRD §21)
        "segments":             equilibrium_segments,

        # Session mode passed through unchanged — never inferred (PRD §15.5)
        "session_mode":         session_mode,
    }


# ---------------------------------------------------------------------------
# Export utilities
# ---------------------------------------------------------------------------

def export_features_to_csv(features: dict, path: str) -> None:
    """
    Write a flat feature dictionary as a single-row CSV file.

    No index column is written.  The column order matches the key
    insertion order of the features dict, which is deterministic by
    construction (PRD §17.2).
    """
    pd.DataFrame([features]).to_csv(path, index=False)


def export_session_record_to_csv(result: dict, path: str) -> None:
    """
    Write a complete flattened session record as a single-row CSV file.

    Combines metadata, session_summary, contact_integrity,
    normalization_context, and features into one flat row.  This is the
    building block for the Tier 3 session record table (PRD §24.2).

    Nested dicts are flattened with underscore-joined keys.
    analytics_version and schema_version are included for traceability.
    """
    row: dict = {
        "analytics_version": result["analytics_version"],
        "schema_version":    result["schema_version"],
    }

    # Flatten metadata block
    for k, v in result.get("metadata", {}).items():
        row[f"meta_{k}"] = v

    # Flatten session_summary
    for k, v in result.get("session_summary", {}).items():
        row[k] = v

    # Flatten contact_integrity
    for k, v in result.get("contact_integrity", {}).items():
        row[k] = v

    # Flatten normalization_context
    for k, v in result.get("normalization_context", {}).items():
        row[f"norm_{k}"] = v

    # All feature scalars
    row.update(result.get("features", {}))

    pd.DataFrame([row]).to_csv(path, index=False)
