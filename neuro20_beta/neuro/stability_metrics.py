import numpy as np
import pandas as pd

from neuro.anatomy import MUSCLE_MAP, LEFT_SIDE, RIGHT_SIDE
from neuro.transitions import construct_transition_events, compute_transition_metrics

_LEFT_CHANNELS  = sorted({ch for m in LEFT_SIDE  for ch in MUSCLE_MAP.get(m, [])})
_RIGHT_CHANNELS = sorted({ch for m in RIGHT_SIDE for ch in MUSCLE_MAP.get(m, [])})

# Minimum duration (seconds) used as the denominator in ramp acceleration.
# Sync:chi data often produces multiple packets within the same second,
# resulting in segments with sub-second durations (floored to 1e-3 by the
# segmentation layer).  Dividing by these tiny durations produces
# meaninglessly large mA/s values.  A 1.0 s floor gives physically
# interpretable rates while preserving relative ordering.
_RAMP_MIN_DT_S = 1.0

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _equilibrium_df(
    df: pd.DataFrame,
    eq_segs: list[dict],
    channels: list[str],
) -> pd.DataFrame:
    """Return the subset of df whose timestamps fall within any equilibrium segment."""
    if not eq_segs:
        return df.iloc[0:0][["timestamp"] + channels]

    mask = pd.Series(False, index=df.index)
    for seg in eq_segs:
        mask |= (df["timestamp"] >= seg["start_time"]) & (
            df["timestamp"] <= seg["end_time"]
        )
    return df[mask]


def _channel_index(channels: list[str], ch: str) -> int | None:
    try:
        return channels.index(ch)
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Public function
# ---------------------------------------------------------------------------

def compute_stability_metrics(
    equilibrium_segments: list[dict],
    segments: list[dict],
    df: pd.DataFrame,
    channels: list[str],
    config: dict | None = None,
) -> dict:
    """
    Compute Tier 2 stability quality metrics from labelled segments and raw df.

    Parameters
    ----------
    equilibrium_segments : list[dict]
        Output of detect_equilibrium — segments with added "is_equilibrium" flag.
        Should be the OC-demoted list so confirmed open-circuit intervals are
        treated as non-equilibrium for all Tier 2 computations.
    segments : list[dict]
        Original segment list (used for ramp acceleration).
    df : pd.DataFrame
        Canonical session DataFrame from load_session.
    channels : list[str]
        Active channel names in vector order (e.g. ["ch1", ..., "ch15"]).
    config : dict or None
        Pipeline config dict.  Used to forward ``max_settling_window_s`` to
        transition metrics.  If None, transition defaults apply.

    Returns
    -------
    dict with keys:
        channel_variance, asymmetry_index,
        mean_ramp_acceleration, max_ramp_acceleration,
        drift_segments, channel_participation_rate,
        muscle_variance, muscle_participation_rate, muscle_asymmetry_index,
        mean_settling_time_s, max_settling_time_s,
        successful_stabilization_rate, mean_transition_fragmentation_count,
        mean_fragmentation_rate, failed_stabilization_count
    """
    eq_segs = [s for s in equilibrium_segments if s["is_equilibrium"]]
    non_eq_segs = [s for s in equilibrium_segments if not s["is_equilibrium"]]

    eq_df = _equilibrium_df(df, eq_segs, channels)

    # ------------------------------------------------------------------
    # 1. Channel variance during equilibrium
    # ------------------------------------------------------------------
    channel_variance: dict[str, float] = {}
    for ch in channels:
        if ch not in eq_df.columns or eq_df.empty:
            channel_variance[ch] = 0.0
        else:
            var_val = eq_df[ch].var()  # ddof=1; NaN if fewer than 2 rows
            channel_variance[ch] = 0.0 if pd.isna(var_val) else float(var_val)

    # ------------------------------------------------------------------
    # 2. Left-right asymmetry index during equilibrium
    # ------------------------------------------------------------------
    left_active = [ch for ch in _LEFT_CHANNELS if ch in channels and ch in eq_df.columns]
    right_active = [ch for ch in _RIGHT_CHANNELS if ch in channels and ch in eq_df.columns]

    if not eq_df.empty and left_active and right_active:
        left_mean = float(eq_df[left_active].sum(axis=1).mean())
        right_mean = float(eq_df[right_active].sum(axis=1).mean())
        asymmetry_index = left_mean - right_mean
    else:
        asymmetry_index = 0.0

    # ------------------------------------------------------------------
    # 3. Ramp acceleration (non-equilibrium segments only)
    #
    # Computed as the rate of total-intensity change between consecutive
    # non-equilibrium segments, in mA/s.
    #
    # Time base: the elapsed time between consecutive segment start times
    # is used as the denominator, with a floor of _RAMP_MIN_DT_S (1.0 s).
    # This prevents sub-second segments (common in sync:chi rapid-fire
    # packet data) from producing unrealistically large acceleration
    # values.  The floor does not affect relative ordering of ramp rates.
    # ------------------------------------------------------------------
    if len(non_eq_segs) >= 2:
        totals = [float(np.sum(s["vector"])) for s in non_eq_segs]
        accelerations = []
        for i in range(len(totals) - 1):
            delta = abs(totals[i + 1] - totals[i])
            # Use elapsed time between segment starts as the time base
            dt = (non_eq_segs[i + 1]["start_time"] - non_eq_segs[i]["start_time"]).total_seconds()
            dt = max(dt, _RAMP_MIN_DT_S)  # floor to prevent division by near-zero
            accelerations.append(delta / dt)
        mean_ramp_acceleration = float(np.mean(accelerations))
        max_ramp_acceleration = float(np.max(accelerations))
    else:
        mean_ramp_acceleration = 0.0
        max_ramp_acceleration = 0.0

    # ------------------------------------------------------------------
    # 4. Drift detection across equilibrium segments
    #
    # Equilibrium segments are piecewise-constant by definition, so
    # within-segment row-level intensity changes are always zero (or
    # floating-point noise).  Drift is instead detected across consecutive
    # equilibrium segments: if the stable-state total intensity is
    # monotonically increasing or decreasing over 3+ consecutive
    # equilibrium segments, that sequence is counted as one drift episode.
    # This captures gradual operator adjustments that individually qualify
    # as equilibrium but collectively trend in one direction.
    # ------------------------------------------------------------------
    drift_count = 0
    if len(eq_segs) >= 3:
        eq_totals = [float(np.sum(s["vector"])) for s in eq_segs]
        # Scan for runs of 3+ consecutive monotonic equilibrium intensities
        run_start = 0
        for i in range(1, len(eq_totals)):
            diffs_so_far = [
                eq_totals[j + 1] - eq_totals[j]
                for j in range(run_start, i)
            ]
            all_up = all(d > 0 for d in diffs_so_far)
            all_down = all(d < 0 for d in diffs_so_far)

            if not (all_up or all_down):
                # Run broken — check if the run we just ended was long enough
                run_len = i - run_start
                if run_len >= 3:
                    drift_count += 1
                run_start = i

        # Check the final run
        final_run_len = len(eq_totals) - run_start
        if final_run_len >= 3:
            final_diffs = [
                eq_totals[j + 1] - eq_totals[j]
                for j in range(run_start, len(eq_totals) - 1)
            ]
            if all(d > 0 for d in final_diffs) or all(d < 0 for d in final_diffs):
                drift_count += 1

    # ------------------------------------------------------------------
    # 5. Channel equilibrium participation rate
    # ------------------------------------------------------------------
    total_eq_duration = sum(s["duration_s"] for s in eq_segs)
    channel_participation_rate: dict[str, float] = {}

    for ch in channels:
        idx = _channel_index(channels, ch)
        if total_eq_duration <= 0 or idx is None:
            channel_participation_rate[ch] = 0.0
        else:
            active_duration = sum(
                s["duration_s"] for s in eq_segs if s["vector"][idx] > 0
            )
            channel_participation_rate[ch] = float(active_duration / total_eq_duration)

    # ------------------------------------------------------------------
    # 6. Muscle-level metrics (Equilibrium only)
    # ------------------------------------------------------------------

    muscle_variance = {}
    muscle_participation_rate = {}

    total_eq_duration = sum(s["duration_s"] for s in eq_segs)

    for muscle, ch_list in MUSCLE_MAP.items():
        active_channels = [ch for ch in ch_list if ch in channels]

        if not eq_df.empty and active_channels:
            # Variance
            combined = eq_df[active_channels].sum(axis=1)
            var_val = combined.var()
            muscle_variance[muscle] = 0.0 if pd.isna(var_val) else float(var_val)
        else:
            muscle_variance[muscle] = 0.0

        # Participation rate
        if total_eq_duration > 0 and active_channels:
            idxs = [channels.index(ch) for ch in active_channels if ch in channels]

            active_duration = sum(
                s["duration_s"]
                for s in eq_segs
                if any(s["vector"][i] > 0 for i in idxs)
            )
            muscle_participation_rate[muscle] = float(active_duration / total_eq_duration)
        else:
            muscle_participation_rate[muscle] = 0.0

    # Muscle asymmetry (Left vs Right equilibrium intensity)

    left_muscles = [m for m in LEFT_SIDE if m in muscle_participation_rate]
    right_muscles = [m for m in RIGHT_SIDE if m in muscle_participation_rate]

    if left_muscles and right_muscles:
        left_total = sum(muscle_participation_rate[m] for m in left_muscles)
        right_total = sum(muscle_participation_rate[m] for m in right_muscles)
        muscle_asymmetry_index = left_total - right_total
    else:
        muscle_asymmetry_index = 0.0

    # ------------------------------------------------------------------
    # 7. Transition dynamics (PRD §12–13)
    # ------------------------------------------------------------------
    _config = config if config is not None else {}
    transition_events = construct_transition_events(equilibrium_segments, _config)
    transition_metrics = compute_transition_metrics(transition_events)

    return {
        "channel_variance": channel_variance,
        "asymmetry_index": asymmetry_index,
        "mean_ramp_acceleration": mean_ramp_acceleration,
        "max_ramp_acceleration": max_ramp_acceleration,
        "drift_segments": drift_count,
        "channel_participation_rate": channel_participation_rate,

        # Muscle-level metrics
        "muscle_variance": muscle_variance,
        "muscle_participation_rate": muscle_participation_rate,
        "muscle_asymmetry_index": muscle_asymmetry_index,

        # Transition dynamics metrics
        **transition_metrics,
    }
