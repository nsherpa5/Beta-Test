# test_pipeline.py

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from neuro.loader import load_session
from neuro.segments import build_segments
from neuro.open_circuit import detect_open_circuit_events
from neuro.equilibrium import detect_equilibrium
from neuro.config import TIER1_DEFAULT_CONFIG
from neuro.stability_metrics import compute_stability_metrics
from neuro.pipeline import run_full_pipeline


# ----------------------------
# Config for this test run
# ----------------------------
FILEPATH = "data/test2.xlsx"
SHEET_NAME = "Session 4"        # single-session focus target
ALL_SESSIONS = [                # all sheets for cross-session comparison
    "Session 1",
    "Session 2",
    "Session 3",
    "Session 4",
]
THRESH_SWEEP = [0.5, 1.0, 2.0, 5.0, 10.0]
CHOSEN_DELTA_THRESHOLD = 2.0  # Path 1: try 2.0 first; increase if equilibrium remains 0


def print_basic_df_stats(df, channels):
    print("timestamp dtype:", df["timestamp"].dtype)
    print("min/max:", df["timestamp"].min(), df["timestamp"].max())
    print("Session length:", len(df))
    print("Active channels:", channels)
    print("Unique timestamps:", df["timestamp"].nunique(), "of", len(df))
    max_dt = df["timestamp"].diff().dt.total_seconds().max()
    print("Max dt (s):", max_dt)


def equilibrium_diagnostics(segments, config):
    durations = np.array([s["duration_s"] for s in segments], dtype=float)
    deltas = np.array([s["delta_norm"] for s in segments], dtype=float)

    print("\n--- Equilibrium Diagnostics ---")
    print("Total segments:", len(segments))
    print(
        "Duration (s) min/median/max:",
        float(durations.min()),
        float(np.median(durations)),
        float(durations.max()),
    )
    print(
        "Delta_norm min/median/max:",
        float(deltas.min()),
        float(np.median(deltas)),
        float(deltas.max()),
    )

    min_dur = float(config["min_stable_duration"])
    dur_ok = durations >= min_dur
    print(
        f"Segments with duration >= {min_dur}s:",
        int(dur_ok.sum()),
        f"({dur_ok.mean()*100:.1f}%)",
    )

    delta_thr = float(config["delta_threshold"])
    if dur_ok.any():
        long_deltas = deltas[dur_ok]
        print(
            f"Among duration>= {min_dur}s segments: delta_norm min/median/max:",
            float(long_deltas.min()),
            float(np.median(long_deltas)),
            float(long_deltas.max()),
        )
        print(
            f"Among duration>= {min_dur}s segments: delta_norm <= {delta_thr}:",
            int((long_deltas <= delta_thr).sum()),
        )
    else:
        print("No segments meet the duration threshold; equilibrium cannot trigger.")

    # Sensitivity scan (counts only, using current segments)
    candidates = [0.5, 1.0, 2.0, 5.0, 10.0]
    if dur_ok.any():
        print("Qualifying segments count if delta_threshold were:")
        for thr in candidates:
            count = int(((durations >= min_dur) & (deltas <= thr)).sum())
            print(f"  <= {thr:>4}: {count}")


def threshold_sweep(annotated_segments, base_config, sweep_vals):
    print("\n--- Threshold sweep (delta_threshold) ---")
    for thr in sweep_vals:
        cfg = dict(base_config)
        cfg["delta_threshold"] = thr
        _, summary = detect_equilibrium(annotated_segments, cfg)
        print(
            f"thr={thr:<4} | "
            f"eq_frac={summary['equilibrium_fraction']:.3f} | "
            f"eq_dur_s={summary['total_equilibrium_duration_s']:.1f} | "
            f"t_first_eq={summary['time_to_first_equilibrium_s']}"
        )


def plot_total_intensity_seconds(df, channels, title="Session Intensity"):
    t0 = df["timestamp"].iloc[0]
    t_sec = (df["timestamp"] - t0).dt.total_seconds()
    total_intensity = df[channels].sum(axis=1)

    plt.close("all")
    plt.figure()
    plt.plot(t_sec, total_intensity, label="Total Intensity")
    plt.xlabel("Time (s)")
    plt.ylabel("Total Intensity (mA)")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.show()


def main():
    cfg = dict(TIER1_DEFAULT_CONFIG)
    cfg["delta_threshold"] = CHOSEN_DELTA_THRESHOLD

    # ------------------------------------------------------------------
    # Single-session deep diagnostics (SHEET_NAME target)
    # ------------------------------------------------------------------

    # 1) Load
    df, channels = load_session(FILEPATH, sheet_name=SHEET_NAME)
    print_basic_df_stats(df, channels)

    # 2) Segments
    segments = build_segments(df, channels)
    assert len(segments) > 0
    assert all(s["duration_s"] >= 0 for s in segments)

    # 3) Open-circuit contact integrity
    annotated_segments, contact_integrity = detect_open_circuit_events(
        segments, channels, cfg
    )
    print("\nContact integrity:", contact_integrity)

    # Verify new OC fields exist
    assert "max_simultaneous_channels" in contact_integrity
    for seg in annotated_segments:
        assert "channels_at_threshold" in seg

    # 4) Diagnostics using base config (as-is)
    equilibrium_diagnostics(segments, TIER1_DEFAULT_CONFIG)

    # 5) Sweep delta_threshold choices (Path 1)
    threshold_sweep(annotated_segments, TIER1_DEFAULT_CONFIG, THRESH_SWEEP)

    # 6) Tier 1 equilibrium
    equilibrium_segments, session_summary = detect_equilibrium(annotated_segments, cfg)

    # Tier 1 invariants
    assert session_summary["total_session_duration_s"] > 0
    assert 0.0 <= session_summary["equilibrium_fraction"] <= 1.0

    # 7) Tier 2 metrics (config forwarded for transition window)
    equilibrium_segments_for_metrics = [
        ({**s, "is_equilibrium": False} if s.get("open_circuit", False) else s)
        for s in equilibrium_segments
    ]
    metrics = compute_stability_metrics(
        equilibrium_segments_for_metrics,
        annotated_segments,
        df,
        channels,
        cfg,
    )

    print("\nSession Summary (chosen threshold):")
    for k, v in session_summary.items():
        print(f"  {k}: {v}")

    print("\nStability Metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    # 8) Compact single-session summary
    print_assignment_summary(SHEET_NAME, session_summary, contact_integrity, metrics)

    # ------------------------------------------------------------------
    # Full pipeline test (exercises versioning, normalization, all paths)
    # ------------------------------------------------------------------
    print("\n--- Full Pipeline Test (run_full_pipeline) ---")
    result = run_full_pipeline(
        filepath=FILEPATH,
        config=cfg,
        session_mode="Conditioning",
        sheet_name=SHEET_NAME,
    )

    # Verify PRD §21 required top-level keys
    assert "analytics_version" in result, "Missing analytics_version"
    assert "schema_version" in result, "Missing schema_version"
    assert "metadata" in result, "Missing metadata"
    assert "calibration" in result, "Missing calibration"
    assert "features" in result, "Missing features"
    assert "session_summary" in result, "Missing session_summary"
    assert "contact_integrity" in result, "Missing contact_integrity"
    assert "stability_metrics" in result, "Missing stability_metrics"
    assert "data_quality" in result, "Missing data_quality"
    assert "normalization_context" in result, "Missing normalization_context"
    assert result["session_mode"] == "Conditioning"

    # Verify metadata block (PRD §5.2)
    meta = result["metadata"]
    assert "session_id" in meta, "Missing metadata.session_id"
    assert "source_file" in meta, "Missing metadata.source_file"
    assert "sheet_name" in meta, "Missing metadata.sheet_name"
    assert meta["session_mode"] == "Conditioning"

    # Verify calibration placeholder (PRD §8.1)
    assert result["calibration"]["calibration_enabled"] is False

    print(f"  analytics_version: {result['analytics_version']}")
    print(f"  schema_version:    {result['schema_version']}")
    print(f"  session_mode:      {result['session_mode']}")
    print(f"  session_id:        {meta['session_id']}")
    print(f"  data_quality mode: {result['data_quality']['ingestion_mode']}")

    nc = result["normalization_context"]
    print(f"\n  Normalization context:")
    print(f"    baseline_median: {nc['baseline_median']:.1f} mA")
    print(f"    p10:             {nc['p10']:.1f} mA")
    print(f"    p90:             {nc['p90']:.1f} mA")
    print(f"    session range:   {nc['session_min']:.1f} – {nc['session_max']:.1f} mA")

    # Verify feature vector is flat scalars
    for k, v in result["features"].items():
        assert isinstance(v, (int, float)), f"Feature {k!r} is {type(v)}, expected numeric"
    print(f"\n  Feature vector: {len(result['features'])} scalar features — OK")

    print("\n  Full pipeline test PASSED.")

    # ------------------------------------------------------------------
    # Cross-session comparison table (all sessions in workbook)
    # ------------------------------------------------------------------
    print("\nRunning all sessions for comparison table …")
    comparison_results = []
    for sheet in ALL_SESSIONS:
        r = _run_session_pipeline(FILEPATH, sheet, cfg)
        comparison_results.append(r)

    print_cross_session_comparison(comparison_results, cfg)

    # ------------------------------------------------------------------
    # Plot for the single focused session
    # ------------------------------------------------------------------
    plot_total_intensity_seconds(
        df,
        channels,
        title=f"Session Intensity ({SHEET_NAME})",
    )


def _run_session_pipeline(filepath: str, sheet_name: str, cfg: dict) -> dict:
    """
    Run the full analytics pipeline for one session and return a flat result
    dict containing everything needed for the comparison table.

    Returns None (with a warning printed) if the session fails to load.
    """
    try:
        result = run_full_pipeline(
            filepath=filepath,
            config=cfg,
            sheet_name=sheet_name,
        )
    except Exception as exc:
        print(f"  [SKIP] {sheet_name}: pipeline failed — {exc}")
        return None

    return {
        "session_label": result.get("metadata", {}).get("sheet_name", sheet_name),
        "session_summary": result["session_summary"],
        "contact_integrity": result["contact_integrity"],
        "metrics": result["stability_metrics"],
        "normalization_context": result["normalization_context"],
    }


def print_cross_session_comparison(results: list[dict], cfg: dict) -> None:
    """
    Print a one-row-per-session comparison table.

    Columns
    -------
    Session             Session label
    Dur(s)              Total session duration in seconds
    EqFrac              Fraction of session in equilibrium (0-1)
    T1stEq(s)           Time to first equilibrium; "-" if never reached
    MeanSettle(s)       Mean settling time; "-" if no event reached eq
    StabRate            Stabilization rate (0-1)
    FailCount           Failed stabilization events
    OCEvents            Confirmed open-circuit events
    MaxSimCh            Max channels simultaneously at threshold
    FragCount           Mean transition fragmentation count
    Drift               Cross-equilibrium drift episodes
    Median(mA)          Session baseline median (active channels)
    """
    window = cfg.get("max_settling_window_s", 60.0)

    headers = [
        ("Session",        9),
        ("Dur(s)",         7),
        ("EqFrac",         7),
        ("T1stEq(s)",      9),
        ("MeanSettle(s)", 13),
        ("StabRate",       9),
        ("FailCount",      9),
        ("OCEvents",       9),
        ("MaxSimCh",       9),
        ("FragCount",     10),
        ("Drift",          6),
        ("Median(mA)",    10),
    ]

    border  = "=" * sum(w + 2 for _, w in headers)
    divider = "-" * sum(w + 2 for _, w in headers)

    header_line = "  ".join(f"{h:<{w}}" for h, w in headers)
    print(f"\n{border}")
    print(f"CROSS-SESSION COMPARISON  (delta_threshold={cfg['delta_threshold']},"
          f"  max_settling_window={window}s)")
    print(border)
    print(header_line)
    print(divider)

    for r in results:
        if r is None:
            continue
        ss   = r["session_summary"]
        ci   = r["contact_integrity"]
        met  = r["metrics"]
        nc   = r.get("normalization_context", {})

        t1eq = ss["time_to_first_equilibrium_s"]
        t1eq_str = f"{t1eq:.0f}" if t1eq is not None else "-"

        settle = met["mean_settling_time_s"]
        settle_str = f"{settle:.1f}" if settle >= 0 else "-"

        median_str = f"{nc.get('baseline_median', 0):.1f}"

        row_vals = [
            (r["session_label"],                                        9),
            (f"{ss['total_session_duration_s']:.0f}",                  7),
            (f"{ss['equilibrium_fraction']:.3f}",                      7),
            (t1eq_str,                                                  9),
            (settle_str,                                               13),
            (f"{met['successful_stabilization_rate']:.3f}",            9),
            (str(met["failed_stabilization_count"]),                    9),
            (str(ci["open_circuit_event_count"]),                       9),
            (str(ci.get("max_simultaneous_channels", "-")),            9),
            (f"{met['mean_transition_fragmentation_count']:.1f}",     10),
            (str(met["drift_segments"]),                                6),
            (median_str,                                               10),
        ]
        print("  ".join(f"{v:<{w}}" for v, w in row_vals))

    print(f"\n  Configured window: max_settling_window_s = {window}s")
    print(
        "  MeanSettle '-' = no transition event reached equilibrium.\n"
        "  T1stEq     '-' = session never reached equilibrium at this threshold.\n"
        "  MaxSimCh       = max channels at 10 mA simultaneously in any confirmed\n"
        "                   OC segment (higher = stronger safety-behavior signal).\n"
        "  Ramp accel     = mA/s (time-normalized rate of intensity change).\n"
        "  Drift          = consecutive equilibrium segments with monotonic intensity trend.\n"
    )


def print_assignment_summary(
    session_label: str,
    session_summary: dict,
    contact_integrity: dict,
    metrics: dict,
) -> None:
    """Print a compact, human-readable session summary table for report use."""
    COL_W = 42

    rows = [
        (
            "Total session duration (s)",
            f"{session_summary['total_session_duration_s']:.1f}",
        ),
        (
            "Stable duration (s)",
            f"{session_summary['total_equilibrium_duration_s']:.1f}",
        ),
        (
            "Equilibrium fraction",
            f"{session_summary['equilibrium_fraction']:.3f}",
        ),
        (
            "Time to first equilibrium (s)",
            f"{session_summary['time_to_first_equilibrium_s']:.0f}"
            if session_summary["time_to_first_equilibrium_s"] is not None
            else "N/A",
        ),
        (
            "Longest stable segment (s)",
            f"{session_summary['longest_equilibrium_segment_s']:.1f}",
        ),
        (
            "Open circuit events",
            str(contact_integrity["open_circuit_event_count"]),
        ),
        (
            "Open circuit fraction",
            f"{contact_integrity['open_circuit_fraction_of_session']:.3f}",
        ),
        (
            "Max simultaneous OC channels",
            str(contact_integrity.get("max_simultaneous_channels", "-")),
        ),
        (
            "Mean ramp acceleration (mA/s)",
            f"{metrics['mean_ramp_acceleration']:.2f}",
        ),
        (
            "Max ramp acceleration (mA/s)",
            f"{metrics['max_ramp_acceleration']:.1f}",
        ),
        (
            "Drift episodes",
            str(metrics["drift_segments"]),
        ),
    ]

    border = "=" * 62
    divider = "-" * 62

    print(f"\n{border}")
    print(f"SESSION SUMMARY — {session_label}")
    print(border)
    print(f"\n{'Metric':<{COL_W}}{'Value'}")
    print(divider)
    for label, value in rows:
        print(f"{label:<{COL_W}}{value}")
    print()


if __name__ == "__main__":
    main()
