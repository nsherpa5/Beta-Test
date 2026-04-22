"""
generate_beta_test_data.py

Generate a single Excel workbook containing sessions that collectively
exercise every analytical capability of the Neuro20 Session Intelligence
Engine.  Upload the output file to the dashboard for beta testing.

Usage:
    PYTHONPATH=. python generate_beta_test_data.py

Output:
    data/beta_test_sessions.xlsx
"""

from neuro.synthetic import (
    generate_session,
    SessionProfile,
    save_series_to_excel,
)


def main():
    sessions = []

    # ------------------------------------------------------------------
    # Session 1: Stable Conditioning session
    # High equilibrium, clean contact, balanced bilateral symmetry.
    # Demonstrates: equilibrium detection, stability metrics, symmetry,
    #               normalization context, feature extraction.
    # ------------------------------------------------------------------
    s1 = SessionProfile(
        scenario_name="stable_conditioning",
        session_mode="Conditioning",
        session_duration_s=600,
        base_intensity_range=(35, 65),
        equilibrium_target_fraction=0.75,
        n_adjustments=4,
        ramp_steps_per_adjustment=4,
        asymmetry_bias_mA=0.0,
        open_circuit_events=0,
        seed=10,
    )
    sessions.append(generate_session(s1))

    # ------------------------------------------------------------------
    # Session 2: Contact integrity failure
    # Moderate equilibrium but with open-circuit events showing
    # multi-channel simultaneous drops to 10 mA.
    # Demonstrates: OC detection, confirmed vs suspect classification,
    #               max_simultaneous_channels, OC exclusion from eq.
    # ------------------------------------------------------------------
    s2 = SessionProfile(
        scenario_name="contact_failure",
        session_mode="Conditioning",
        session_duration_s=600,
        base_intensity_range=(40, 70),
        equilibrium_target_fraction=0.60,
        n_adjustments=5,
        ramp_steps_per_adjustment=4,
        open_circuit_events=3,
        open_circuit_duration_range=(4, 12),
        open_circuit_channels=5,
        seed=20,
    )
    sessions.append(generate_session(s2))

    # ------------------------------------------------------------------
    # Session 3: Bilateral asymmetry
    # Left-side channels receive higher intensity than right-side,
    # producing a visible asymmetry in the symmetry bar chart.
    # Demonstrates: asymmetry_index, bilateral symmetry chart,
    #               muscle-level participation differences.
    # ------------------------------------------------------------------
    s3 = SessionProfile(
        scenario_name="asymmetric_session",
        session_mode="Conditioning",
        session_duration_s=600,
        base_intensity_range=(35, 65),
        equilibrium_target_fraction=0.70,
        n_adjustments=5,
        ramp_steps_per_adjustment=4,
        asymmetry_bias_mA=20.0,
        seed=30,
    )
    sessions.append(generate_session(s3))

    # ------------------------------------------------------------------
    # Session 4: Unstable / high adjustment frequency
    # Many rapid adjustments, low equilibrium fraction, high
    # fragmentation count.  Settling time may not be reached.
    # Demonstrates: failed stabilization, fragmentation metrics,
    #               threshold sensitivity (eq fraction changes with
    #               delta_threshold slider), ramp acceleration.
    # ------------------------------------------------------------------
    s4 = SessionProfile(
        scenario_name="unstable_session",
        session_mode="Conditioning",
        session_duration_s=600,
        base_intensity_range=(30, 80),
        equilibrium_target_fraction=0.20,
        n_adjustments=18,
        ramp_steps_per_adjustment=8,
        ramp_step_mA=2.0,
        seed=40,
    )
    sessions.append(generate_session(s4))

    # ------------------------------------------------------------------
    # Session 5: Improved follow-up (progression signal)
    # Higher intensity tolerance, high equilibrium, fast settling.
    # When compared to Sessions 1-4, the cross-session progression
    # charts should show an upward intensity trend and improving
    # equilibrium in the final session.
    # Demonstrates: cross-session comparison table, progression trend
    #               charts, normalization context differences.
    # ------------------------------------------------------------------
    s5 = SessionProfile(
        scenario_name="improved_followup",
        session_mode="Conditioning",
        session_duration_s=600,
        base_intensity_range=(50, 85),
        equilibrium_target_fraction=0.85,
        n_adjustments=3,
        ramp_steps_per_adjustment=3,
        asymmetry_bias_mA=0.0,
        open_circuit_events=0,
        seed=50,
    )
    sessions.append(generate_session(s5))

    # ------------------------------------------------------------------
    # Save to Excel workbook
    # ------------------------------------------------------------------
    output_path = "data/beta_test_sessions.xlsx"
    save_series_to_excel(sessions, output_path)

    print(f"Generated {len(sessions)} sessions → {output_path}")
    print()
    for i, (df, meta) in enumerate(sessions):
        print(f"  Session {i+1}: {meta['scenario_name']:<25} "
              f"mode={meta['session_mode']:<14} "
              f"rows={len(df):<4} "
              f"seed={meta['seed']}")
    print()
    print("Upload this file to the Streamlit dashboard to verify all features.")


if __name__ == "__main__":
    main()
