# test_tier3.py
#
# End-to-end Tier 3 integration test.
#
# Generates synthetic progressive sessions, runs each through the full
# pipeline, then exercises build_session_table, build_event_table,
# compute_longitudinal_trends, compute_cohort_summary, and
# power_summary_for_metric.
#
# No real patient data required — runs entirely on synthetic data.

from __future__ import annotations

import numpy as np

from neuro.config import TIER1_DEFAULT_CONFIG
from neuro.pipeline import run_full_pipeline
from neuro.synthetic import (
    generate_progressive_series,
    generate_session,
    preset_baseline,
    preset_open_circuit,
    preset_asymmetric,
    ProgressionProfile,
    SessionProfile,
    save_series_to_excel,
)
from neuro.longitudinal import (
    build_session_table,
    build_event_table,
    compute_longitudinal_trends,
    compute_cohort_summary,
)
from neuro.power import power_summary_for_metric


def _run_synthetic_through_pipeline(df, metadata, config, sheet_label="Synthetic"):
    """
    Write a synthetic session DataFrame to a temp CSV, run the full
    pipeline on it, and return the result dict with _sheet_name set.
    """
    import tempfile, os

    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False, mode="w") as f:
        df.to_csv(f, index=False)
        tmp_path = f.name

    try:
        result = run_full_pipeline(
            filepath=tmp_path,
            config=config,
            session_mode=metadata.get("session_mode"),
        )
        result["_sheet_name"] = sheet_label
        result["_source_file"] = f"synthetic_{metadata.get('scenario_name', 'unknown')}"
        return result
    finally:
        os.unlink(tmp_path)


def main():
    cfg = dict(TIER1_DEFAULT_CONFIG)
    cfg["delta_threshold"] = 2.0

    border = "=" * 70
    divider = "-" * 70

    # ------------------------------------------------------------------
    # 1. Generate a 10-session progressive series for Subject A
    # ------------------------------------------------------------------
    print(f"\n{border}")
    print("TIER 3 INTEGRATION TEST — Synthetic Progressive Series")
    print(border)

    profile_a = ProgressionProfile(
        n_sessions=10,
        subject_id="SYNTH_SUBJ_A",
        session_mode="Conditioning",
        base_profile=SessionProfile(
            session_duration_s=600,
            base_intensity_range=(40, 70),
            equilibrium_target_fraction=0.65,
            n_adjustments=8,
        ),
        intensity_drift_per_session=2.5,
        equilibrium_improvement_per_session=0.02,
        settling_improvement_factor=0.95,
        seed=42,
    )
    series_a = generate_progressive_series(profile_a)
    print(f"  Generated {len(series_a)} sessions for Subject A")

    # ------------------------------------------------------------------
    # 2. Generate a shorter series for Subject B (different baseline)
    # ------------------------------------------------------------------
    profile_b = ProgressionProfile(
        n_sessions=5,
        subject_id="SYNTH_SUBJ_B",
        session_mode="Conditioning",
        base_profile=SessionProfile(
            session_duration_s=600,
            base_intensity_range=(30, 60),
            equilibrium_target_fraction=0.55,
            n_adjustments=10,
        ),
        intensity_drift_per_session=3.0,
        equilibrium_improvement_per_session=0.015,
        settling_improvement_factor=0.97,
        seed=100,
    )
    series_b = generate_progressive_series(profile_b)
    print(f"  Generated {len(series_b)} sessions for Subject B")

    # ------------------------------------------------------------------
    # 3. Run all sessions through the full pipeline
    # ------------------------------------------------------------------
    print(f"\n{divider}")
    print("Running pipeline on all synthetic sessions...")
    print(divider)

    all_results = []

    for i, (df, meta) in enumerate(series_a):
        label = f"SubjA_Session_{i+1:02d}"
        result = _run_synthetic_through_pipeline(df, meta, cfg, sheet_label=label)
        result["_subject_id"] = "SYNTH_SUBJ_A"
        all_results.append(result)
        eq_frac = result["session_summary"]["equilibrium_fraction"]
        median_mA = result["normalization_context"]["baseline_median"]
        print(f"  {label}: eq_frac={eq_frac:.3f}  median={median_mA:.1f} mA")

    for i, (df, meta) in enumerate(series_b):
        label = f"SubjB_Session_{i+1:02d}"
        result = _run_synthetic_through_pipeline(df, meta, cfg, sheet_label=label)
        result["_subject_id"] = "SYNTH_SUBJ_B"
        all_results.append(result)
        eq_frac = result["session_summary"]["equilibrium_fraction"]
        median_mA = result["normalization_context"]["baseline_median"]
        print(f"  {label}: eq_frac={eq_frac:.3f}  median={median_mA:.1f} mA")

    print(f"\n  Total sessions processed: {len(all_results)}")

    # ------------------------------------------------------------------
    # 4. Build session table
    # ------------------------------------------------------------------
    print(f"\n{divider}")
    print("Building session table (build_session_table)...")
    print(divider)

    session_table = build_session_table(all_results)

    # Inject subject_id for longitudinal analysis
    subject_ids = [r["_subject_id"] for r in all_results]
    session_table["subject_id"] = subject_ids

    print(f"  Shape: {session_table.shape}")
    print(f"  Columns: {len(session_table.columns)}")
    print(f"  Subjects: {session_table['subject_id'].nunique()}")

    # Verify key columns exist
    for col in [
        "session_id", "source_file", "sheet_name", "session_mode",
        "norm_baseline_median", "norm_p10", "norm_p90",
        "summary_equilibrium_fraction", "summary_total_session_duration_s",
        "feat_equilibrium_fraction", "feat_mean_settling_time_s",
    ]:
        assert col in session_table.columns, f"Missing column: {col}"
    print("  All expected columns present — OK")

    # ------------------------------------------------------------------
    # 5. Build event table
    # ------------------------------------------------------------------
    print(f"\n{divider}")
    print("Building event table (build_event_table)...")
    print(divider)

    event_table = build_event_table(all_results)
    print(f"  Shape: {event_table.shape}")
    print(f"  Total transition events across all sessions: {len(event_table)}")

    for col in ["session_id", "event_index", "settling_time_s", "stabilized"]:
        assert col in event_table.columns, f"Missing event column: {col}"
    print("  All expected columns present — OK")

    # ------------------------------------------------------------------
    # 6. Longitudinal trends for Subject A
    # ------------------------------------------------------------------
    print(f"\n{divider}")
    print("Computing longitudinal trends (Subject A, 10 sessions)...")
    print(divider)

    trends_a = compute_longitudinal_trends(session_table, "SYNTH_SUBJ_A")

    print(f"  Subject: {trends_a['subject_id']}")
    print(f"  Sessions: {trends_a['n_sessions']}")
    print(f"  Mode: {trends_a['session_mode']}")

    for trend_name in ["intensity_trend", "equilibrium_trend", "settling_trend", "symmetry_trend"]:
        t = trends_a[trend_name]
        print(f"  {trend_name}:")
        print(f"    direction={t['direction']}  r={t['spearman_r']:.3f}  p={t['spearman_p']:.4f}")

    print(f"\n  CV metrics:")
    for k, v in trends_a["coefficient_of_variation"].items():
        print(f"    {k}: {v:.4f}" if not np.isnan(v) else f"    {k}: NaN")

    if trends_a.get("warnings"):
        print(f"  Warnings: {trends_a['warnings']}")

    print(f"\n  Disclaimer: {trends_a['disclaimer']}")

    # ------------------------------------------------------------------
    # 7. Cohort summary (both subjects)
    # ------------------------------------------------------------------
    print(f"\n{divider}")
    print("Computing cohort summary (2 subjects)...")
    print(divider)

    cohort = compute_cohort_summary(session_table)
    print(f"  Subjects: {cohort['n_subjects']}")
    print(f"  Total sessions: {cohort['n_sessions']}")
    print(f"  Sessions/subject: mean={cohort['sessions_per_subject']['mean']:.1f}"
          f"  min={cohort['sessions_per_subject']['min']}"
          f"  max={cohort['sessions_per_subject']['max']}")

    # Show a few key metric summaries
    for metric_key in ["norm_baseline_median", "summary_equilibrium_fraction"]:
        if metric_key in cohort["metric_summaries"]:
            ms = cohort["metric_summaries"][metric_key]
            print(f"  {metric_key}: mean={ms['mean']:.3f}  std={ms['std']:.3f}"
                  f"  range=[{ms['min']:.3f}, {ms['max']:.3f}]  n={ms['n']}")

    print(f"\n  Disclaimer: {cohort['disclaimer']}")

    # ------------------------------------------------------------------
    # 8. Power analysis for intensity trend
    # ------------------------------------------------------------------
    print(f"\n{divider}")
    print("Power analysis — intensity change (first 3 vs last 3 sessions, Subject A)...")
    print(divider)

    subj_a = session_table[session_table["subject_id"] == "SYNTH_SUBJ_A"]
    pre_intensity = subj_a["norm_baseline_median"].iloc[:3].values
    post_intensity = subj_a["norm_baseline_median"].iloc[-3:].values

    power = power_summary_for_metric(
        pre=pre_intensity,
        post=post_intensity,
        metric_name="baseline_median_intensity",
    )
    es = power["effect_size"]
    pc = power["power_curve"]

    print(f"  Metric: {power['metric_name']}")
    print(f"  Cohen's d: {es['cohens_d']:.3f}  ({es['interpretation']})")
    print(f"  95% CI: [{es['ci_lower']:.3f}, {es['ci_upper']:.3f}]")
    print(f"  Mean diff: {es['mean_diff']:.2f} mA  (n_pairs={es['n_pairs']})")

    if pc["required_n"]:
        print(f"  Required sample sizes:")
        for power_level, n in pc["required_n"].items():
            print(f"    {power_level}: n={n}")
    else:
        print(f"  Power curve: {pc['note']}")

    print(f"\n  Note: {es['note']}")

    # ------------------------------------------------------------------
    # 9. Final validation summary
    # ------------------------------------------------------------------
    print(f"\n{border}")
    print("TIER 3 INTEGRATION TEST — RESULTS")
    print(border)
    checks = [
        ("Progressive series generation", len(series_a) == 10 and len(series_b) == 5),
        ("Pipeline execution (all sessions)", len(all_results) == 15),
        ("Session table shape", session_table.shape[0] == 15),
        ("Event table non-empty", len(event_table) > 0),
        ("Longitudinal trends computed", "intensity_trend" in trends_a),
        ("Cohort summary computed", cohort["n_subjects"] == 2),
        ("Power analysis computed", "cohens_d" in es),
        ("Disclaimer present (trends)", bool(trends_a.get("disclaimer"))),
        ("Disclaimer present (cohort)", bool(cohort.get("disclaimer"))),
    ]

    all_pass = True
    for label, passed in checks:
        status = "PASS" if passed else "FAIL"
        if not passed:
            all_pass = False
        print(f"  [{status}] {label}")

    print(f"\n  {'ALL CHECKS PASSED' if all_pass else 'SOME CHECKS FAILED'}")
    print(border)


if __name__ == "__main__":
    main()
