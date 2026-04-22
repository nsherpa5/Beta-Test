"""
Synthetic Data Generator (PRD §26)

Generate realistic synthetic Neuro20 session data for pipeline validation,
longitudinal analysis testing, and demonstration.

This is the ONLY module in the project permitted to use stochastic behavior
(PRD §9 exemption).  Uses numpy.random.Generator with explicit seeds for
full reproducibility.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class SessionProfile:
    """Configuration for generating one synthetic session."""

    scenario_name: str = "baseline"
    session_mode: str = "Conditioning"
    n_channels_active: int = 9
    session_duration_s: float = 600.0
    base_intensity_range: tuple[float, float] = (30.0, 80.0)
    equilibrium_target_fraction: float = 0.65
    n_adjustments: int = 8
    timestamp_noise_s: float = 0.3
    open_circuit_events: int = 0
    open_circuit_duration_range: tuple[float, float] = (3.0, 10.0)
    open_circuit_channels: int = 3
    asymmetry_bias_mA: float = 0.0
    include_cool_down_rest: bool = False
    cool_down_rest_fraction: float = 0.0
    ramp_step_mA: float = 1.0
    ramp_steps_per_adjustment: int = 5
    seed: int = 42


@dataclass
class ProgressionProfile:
    """Configuration for a multi-session progressive series."""

    n_sessions: int = 10
    subject_id: str = "SYNTH_SUBJ_001"
    session_mode: str = "Conditioning"
    base_profile: SessionProfile = field(default_factory=SessionProfile)
    intensity_drift_per_session: float = 3.0
    equilibrium_improvement_per_session: float = 0.02
    settling_improvement_factor: float = 0.95
    seed: int = 42


# ---------------------------------------------------------------------------
# Core generator
# ---------------------------------------------------------------------------

def generate_session(profile: SessionProfile) -> tuple[pd.DataFrame, dict]:
    """
    Generate a single synthetic session DataFrame.

    Returns
    -------
    df : pd.DataFrame   — columns: timestamp, ch1..ch15
    metadata : dict      — includes is_synthetic=True
    """
    rng = np.random.default_rng(profile.seed)
    channels = [f"ch{i}" for i in range(1, 16)]
    n_active = min(profile.n_channels_active, 9)
    active_indices = list(range(n_active))
    lo, hi = profile.base_intensity_range

    base_intensities = rng.uniform(lo, hi, size=n_active)

    # Apply asymmetry bias
    if profile.asymmetry_bias_mA != 0 and n_active >= 9:
        for i in [1, 4, 6]:   # left channels
            base_intensities[i] += profile.asymmetry_bias_mA / 2
        for i in [2, 3, 7]:   # right channels
            base_intensities[i] -= profile.asymmetry_bias_mA / 2
        base_intensities = np.clip(base_intensities, lo, hi)

    base_vector = np.zeros(15)
    for i in active_indices:
        base_vector[i] = base_intensities[i]

    t0 = pd.Timestamp("2025-06-15 10:00:00")
    records: list[dict] = []
    current_time = 0.0
    current_vector = np.zeros(15)

    # Phase 1: Ramp-up
    ramp_up_steps = max(3, int(base_intensities.mean() / max(profile.ramp_step_mA, 0.1)))
    ramp_duration = min(30.0, profile.session_duration_s * 0.05)
    ramp_dt = ramp_duration / ramp_up_steps

    for step in range(ramp_up_steps):
        frac = (step + 1) / ramp_up_steps
        vec = base_vector * frac
        current_time += ramp_dt + rng.uniform(0, profile.timestamp_noise_s)
        current_vector = vec.copy()
        records.append(_make_record(t0, current_time, current_vector, channels))

    # Phase 2: Alternating equilibrium and adjustments
    time_remaining = profile.session_duration_s - current_time
    n_adj = max(1, profile.n_adjustments)
    eq_time_budget = time_remaining * profile.equilibrium_target_fraction
    adj_time_budget = time_remaining - eq_time_budget
    eq_segment_time = eq_time_budget / (n_adj + 1)
    adj_segment_time = adj_time_budget / n_adj

    for adj_idx in range(n_adj):
        eq_duration = eq_segment_time * rng.uniform(0.7, 1.3)
        current_time += eq_duration
        records.append(_make_record(t0, current_time, current_vector, channels))

        n_steps = max(2, profile.ramp_steps_per_adjustment + rng.integers(-1, 2))
        step_dt = adj_segment_time / n_steps
        delta = rng.uniform(
            -profile.ramp_step_mA * 2, profile.ramp_step_mA * 3, size=n_active
        )

        for step in range(n_steps):
            frac = (step + 1) / n_steps
            adjusted = current_vector.copy()
            for i in active_indices:
                adjusted[i] = np.clip(
                    current_vector[i] + delta[i] * frac, lo * 0.5, hi * 1.2
                )
            current_time += step_dt + rng.uniform(0, profile.timestamp_noise_s)
            records.append(_make_record(t0, current_time, adjusted, channels))
        current_vector = adjusted.copy()

    # Final equilibrium hold
    current_time += eq_segment_time * rng.uniform(0.8, 1.2)
    records.append(_make_record(t0, current_time, current_vector, channels))

    # Phase 3: Cool-down rest
    if profile.include_cool_down_rest and profile.cool_down_rest_fraction > 0:
        rest_duration = profile.session_duration_s * profile.cool_down_rest_fraction
        zero_vec = np.zeros(15)
        current_time += 2.0
        records.append(_make_record(t0, current_time, zero_vec, channels))
        current_time += rest_duration
        records.append(_make_record(t0, current_time, zero_vec, channels))

    # Phase 4: Open-circuit events
    if profile.open_circuit_events > 0:
        records.extend(_generate_oc_events(
            t0, current_time, profile.open_circuit_events,
            profile.open_circuit_duration_range, profile.open_circuit_channels,
            n_active, current_vector, rng, channels,
        ))

    # Phase 5: Ramp-down
    ramp_down_steps = max(3, ramp_up_steps // 2)
    ramp_down_dt = ramp_duration / ramp_down_steps
    for step in range(ramp_down_steps):
        frac = 1.0 - (step + 1) / ramp_down_steps
        current_time += ramp_down_dt + rng.uniform(0, profile.timestamp_noise_s)
        records.append(_make_record(t0, current_time, current_vector * frac, channels))

    df = (
        pd.DataFrame(records)
        .sort_values("timestamp")
        .drop_duplicates(subset="timestamp")
        .reset_index(drop=True)
    )

    metadata = {
        "scenario_name": profile.scenario_name,
        "session_mode": profile.session_mode,
        "seed": profile.seed,
        "is_synthetic": True,
        "generation_parameters": {
            "session_duration_s": profile.session_duration_s,
            "n_channels_active": profile.n_channels_active,
            "base_intensity_range": profile.base_intensity_range,
            "equilibrium_target_fraction": profile.equilibrium_target_fraction,
            "n_adjustments": profile.n_adjustments,
            "open_circuit_events": profile.open_circuit_events,
            "asymmetry_bias_mA": profile.asymmetry_bias_mA,
        },
    }
    return df, metadata


# ---------------------------------------------------------------------------
# Scenario presets
# ---------------------------------------------------------------------------

def preset_baseline(seed=42):
    return SessionProfile(
        scenario_name="baseline", session_mode="Conditioning",
        session_duration_s=600, base_intensity_range=(40, 70),
        equilibrium_target_fraction=0.70, n_adjustments=5, seed=seed,
    )

def preset_ramp_heavy(seed=100):
    return SessionProfile(
        scenario_name="ramp_heavy", session_mode="Strength",
        session_duration_s=600, base_intensity_range=(30, 90),
        equilibrium_target_fraction=0.25, n_adjustments=25,
        ramp_steps_per_adjustment=8, seed=seed,
    )

def preset_open_circuit(seed=200):
    return SessionProfile(
        scenario_name="open_circuit", session_mode="Conditioning",
        session_duration_s=600, base_intensity_range=(40, 70),
        equilibrium_target_fraction=0.55, n_adjustments=6,
        open_circuit_events=3, open_circuit_duration_range=(3, 12),
        open_circuit_channels=4, seed=seed,
    )

def preset_asymmetric(seed=300):
    return SessionProfile(
        scenario_name="asymmetric", session_mode="Conditioning",
        session_duration_s=600, base_intensity_range=(40, 70),
        equilibrium_target_fraction=0.65, n_adjustments=6,
        asymmetry_bias_mA=15.0, seed=seed,
    )

def preset_cool_down(seed=400):
    return SessionProfile(
        scenario_name="cool_down", session_mode="Cool Down",
        session_duration_s=300, base_intensity_range=(20, 50),
        equilibrium_target_fraction=0.50, n_adjustments=4,
        include_cool_down_rest=True, cool_down_rest_fraction=0.25, seed=seed,
    )

def preset_high_noise(seed=500):
    return SessionProfile(
        scenario_name="high_noise", session_mode="Strength",
        session_duration_s=600, base_intensity_range=(35, 80),
        equilibrium_target_fraction=0.40, n_adjustments=20,
        ramp_step_mA=0.5, ramp_steps_per_adjustment=12,
        timestamp_noise_s=2.0, seed=seed,
    )

def preset_device_error(seed=600):
    return SessionProfile(
        scenario_name="device_error", session_mode="Conditioning",
        session_duration_s=600, base_intensity_range=(50, 80),
        equilibrium_target_fraction=0.35, n_adjustments=8,
        open_circuit_events=6, open_circuit_duration_range=(4, 20),
        open_circuit_channels=7, seed=seed,
    )


# ---------------------------------------------------------------------------
# Progressive series
# ---------------------------------------------------------------------------

def generate_progressive_series(profile: ProgressionProfile) -> list[tuple[pd.DataFrame, dict]]:
    """Generate a multi-session sequence with configurable trends."""
    results = []
    base = profile.base_profile

    for i in range(profile.n_sessions):
        shift = profile.intensity_drift_per_session * i
        lo = base.base_intensity_range[0] + shift
        hi = base.base_intensity_range[1] + shift
        eq_target = min(0.95, base.equilibrium_target_fraction + profile.equilibrium_improvement_per_session * i)
        n_adj = max(2, int(base.n_adjustments * (profile.settling_improvement_factor ** i)))

        sp = SessionProfile(
            scenario_name=f"progressive_session_{i + 1:02d}",
            session_mode=profile.session_mode,
            n_channels_active=base.n_channels_active,
            session_duration_s=base.session_duration_s,
            base_intensity_range=(lo, hi),
            equilibrium_target_fraction=eq_target,
            n_adjustments=n_adj,
            timestamp_noise_s=base.timestamp_noise_s,
            open_circuit_events=base.open_circuit_events,
            asymmetry_bias_mA=base.asymmetry_bias_mA,
            ramp_step_mA=base.ramp_step_mA,
            ramp_steps_per_adjustment=base.ramp_steps_per_adjustment,
            seed=profile.seed + i,
        )
        df, meta = generate_session(sp)
        meta["subject_id"] = profile.subject_id
        meta["session_index"] = i
        meta["n_sessions_total"] = profile.n_sessions
        results.append((df, meta))

    return results


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def save_series_to_excel(series, filepath):
    with pd.ExcelWriter(filepath, engine="openpyxl") as writer:
        for i, (df, _) in enumerate(series):
            df.to_excel(writer, sheet_name=f"Session {i + 1}", index=False)

def save_session_to_csv(df, filepath):
    df.to_csv(filepath, index=False)

def run_all_presets() -> dict[str, tuple[pd.DataFrame, dict]]:
    presets = {
        "baseline": preset_baseline, "ramp_heavy": preset_ramp_heavy,
        "open_circuit": preset_open_circuit, "asymmetric": preset_asymmetric,
        "cool_down": preset_cool_down, "high_noise": preset_high_noise,
        "device_error": preset_device_error,
    }
    return {name: generate_session(factory()) for name, factory in presets.items()}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _make_record(t0, offset_s, vector, channels):
    rec = {"timestamp": t0 + pd.Timedelta(seconds=offset_s)}
    for i, ch in enumerate(channels):
        rec[ch] = round(float(vector[i]), 1)
    return rec

def _generate_oc_events(t0, session_end_s, n_events, oc_dur_range, n_oc_ch,
                         n_active, base_vector, rng, channels):
    records = []
    margin = session_end_s * 0.2
    oc_starts = sorted(rng.uniform(margin, session_end_s - margin, size=n_events))
    for start_s in oc_starts:
        duration = rng.uniform(*oc_dur_range)
        oc_vector = base_vector.copy()
        drop_ch = rng.choice(n_active, size=min(n_oc_ch, n_active), replace=False)
        for idx in drop_ch:
            oc_vector[idx] = 10.0
        # Create multiple records throughout the OC interval so the segment
        # survives even when other records interleave after timestamp sorting.
        # Records at: start, start+1s, midpoint, end-1s, end (restore).
        records.append(_make_record(t0, start_s, oc_vector, channels))
        records.append(_make_record(t0, start_s + 1.0, oc_vector, channels))
        if duration > 4.0:
            records.append(_make_record(t0, start_s + duration / 2, oc_vector, channels))
        if duration > 3.0:
            records.append(_make_record(t0, start_s + duration - 1.0, oc_vector, channels))
        # Restore base vector
        records.append(_make_record(t0, start_s + duration, base_vector, channels))
    return records