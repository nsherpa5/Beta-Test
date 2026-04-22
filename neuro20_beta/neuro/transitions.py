"""
Tier 2 — Transition Event Construction and Metrics (PRD §12–13)

Definitions
-----------
Transition event
    A contiguous non-equilibrium episode in the ordered annotated segment list.
    Begins when the session starts in a non-equilibrium state, or when it leaves
    equilibrium and enters a non-equilibrium period.
    Ends when equilibrium is re-established, or when the session terminates.

Settling time
    Elapsed seconds from the start of a transition event to the start of the
    first closing equilibrium segment.  Set to -1.0 if the session ended without
    reaching equilibrium (failed stabilization sentinel).

Oscillation count (per-event field)
    Number of non-equilibrium segments inside the episode minus one.
    A single-segment episode has oscillation_count = 0.

    Interpretation note: this field counts repeated stimulation adjustments
    within a single transition episode and is better described as a transition
    fragmentation count.  The aggregate session-level metric is exposed as
    mean_transition_fragmentation_count.

Numeric defaults and sentinels
-------------------------------
All outputs are deterministic scalars; no None or NaN values are produced.

    mean_settling_time_s              -1.0  when no event reached equilibrium
    max_settling_time_s               -1.0  when no event reached equilibrium
    successful_stabilization_rate      0.0  when zero transition events exist
    mean_transition_fragmentation_count
                                       0.0  when zero transition events exist
    mean_fragmentation_rate            0.0  when zero transition events exist
    failed_stabilization_count         0    when zero transition events exist

Sentinel -1.0 for settling times is unambiguous: real settling times are
non-negative, so -1.0 is never a valid measurement.
"""

from __future__ import annotations


# ---------------------------------------------------------------------------
# construct_transition_events
# ---------------------------------------------------------------------------

def construct_transition_events(
    annotated_segments: list[dict],
    config: dict,
) -> list[dict]:
    """
    Identify contiguous non-equilibrium episodes in an ordered annotated
    segment list and return one event record per episode.

    Parameters
    ----------
    annotated_segments : list[dict]
        Output of detect_equilibrium (with ``is_equilibrium`` flag on every
        segment).  Should be the OC-demoted list used for Tier 2 metrics so
        that confirmed open-circuit intervals extend — rather than silently
        close — transition episodes.
    config : dict
        Must contain ``max_settling_window_s`` (float).

    Returns
    -------
    list[dict]
        One dict per transition event.  Keys:

        event_start_time    pandas Timestamp — start of first non-eq segment
        event_end_time      pandas Timestamp — start of closing eq segment, or
                            end of last non-eq segment if session ended
        event_duration_s    float
        settling_time_s     float  ≥ 0 if stabilized; -1.0 if not
        oscillation_count   int    = n_non_eq_segments - 1  (≥ 0)
        stabilized          bool
        delta_norm_initial  float  delta_norm of the episode's first segment
    """
    max_settling_window_s: float = config.get("max_settling_window_s", 60.0)

    events: list[dict] = []

    # --- single linear pass -------------------------------------------------
    in_event = False
    event_start = None
    event_last_end = None
    n_segs = 0
    delta_norm_initial = 0.0

    for seg in annotated_segments:
        is_eq: bool = seg["is_equilibrium"]

        if not is_eq:
            if not in_event:
                # Open a new transition event.
                in_event = True
                event_start = seg["start_time"]
                delta_norm_initial = float(seg["delta_norm"])
                n_segs = 0
            n_segs += 1
            event_last_end = seg["end_time"]

        else:  # is_equilibrium
            if in_event:
                # Close the current event — equilibrium re-established.
                settling_time_s = float(
                    (seg["start_time"] - event_start).total_seconds()
                )
                stabilized = settling_time_s <= max_settling_window_s
                events.append({
                    "event_start_time": event_start,
                    "event_end_time": seg["start_time"],
                    "event_duration_s": settling_time_s,
                    "settling_time_s": settling_time_s,
                    "oscillation_count": max(0, n_segs - 1),
                    "stabilized": stabilized,
                    "delta_norm_initial": delta_norm_initial,
                })
                in_event = False
                event_start = None
                event_last_end = None
                n_segs = 0
                delta_norm_initial = 0.0

    # --- close any open event at session end (failed stabilization) ---------
    if in_event and event_start is not None:
        event_duration_s = float(
            (event_last_end - event_start).total_seconds()
        )
        events.append({
            "event_start_time": event_start,
            "event_end_time": event_last_end,
            "event_duration_s": event_duration_s,
            "settling_time_s": -1.0,
            "oscillation_count": max(0, n_segs - 1),
            "stabilized": False,
            "delta_norm_initial": delta_norm_initial,
        })

    return events


# ---------------------------------------------------------------------------
# compute_transition_metrics
# ---------------------------------------------------------------------------

def compute_transition_metrics(transition_events: list[dict]) -> dict:
    """
    Aggregate per-event transition records into session-level scalars.

    Parameters
    ----------
    transition_events : list[dict]
        Output of construct_transition_events.

    Returns
    -------
    dict with keys (all purely numeric — no None or NaN):

        mean_settling_time_s                float  mean over events that reached
                                                   equilibrium (settling_time_s >= 0),
                                                   regardless of window; -1.0 if none
        max_settling_time_s                 float  max  over events that reached
                                                   equilibrium; -1.0 if none
        successful_stabilization_rate       float  n_stabilized / n_total; 0.0 if none
        mean_transition_fragmentation_count float  mean oscillation_count per event;
                                                   counts repeated stimulation
                                                   adjustments within each transition
                                                   episode (segments - 1); 0.0 if none
        mean_fragmentation_rate             float  mean of (oscillation_count /
                                                   event_duration_s) per event with
                                                   duration > 0; units = adjustments/s;
                                                   0.0 if no such events
        failed_stabilization_count          int    count of events where stabilized=False
    """
    n_total = len(transition_events)

    if n_total == 0:
        return {
            "mean_settling_time_s": -1.0,
            "max_settling_time_s": -1.0,
            "successful_stabilization_rate": 0.0,
            "mean_transition_fragmentation_count": 0.0,
            "mean_fragmentation_rate": 0.0,
            "failed_stabilization_count": 0,
        }

    stabilized_events = [e for e in transition_events if e["stabilized"]]
    n_stabilized = len(stabilized_events)
    n_failed = n_total - n_stabilized

    # Settling-time stats cover all events that actually reached equilibrium,
    # regardless of whether the settling time was within max_settling_window_s.
    # Events where the session ended without equilibrium have settling_time_s=-1.0
    # (sentinel) and are correctly excluded by the >= 0 guard.
    # This separates "reached equilibrium slowly" from "never reached equilibrium".
    reached_eq_events = [e for e in transition_events if e["settling_time_s"] >= 0]
    if reached_eq_events:
        settling_times = [e["settling_time_s"] for e in reached_eq_events]
        mean_settling_time_s = float(sum(settling_times) / len(settling_times))
        max_settling_time_s = float(max(settling_times))
    else:
        mean_settling_time_s = -1.0
        max_settling_time_s = -1.0

    successful_stabilization_rate = float(n_stabilized / n_total)

    # Transition fragmentation: mean number of within-episode stimulation
    # adjustments (= oscillation_count per event).  Renamed from
    # mean_oscillation_count to better reflect that segments represent discrete
    # stimulation state changes, not physiological oscillations.
    frag_counts = [e["oscillation_count"] for e in transition_events]
    mean_transition_fragmentation_count = float(sum(frag_counts) / n_total)

    # Fragmentation rate: adjustments per second of transition duration.
    # Normalises fragmentation by how long each episode lasted.
    timed_events = [e for e in transition_events if e["event_duration_s"] > 0]
    if timed_events:
        frag_rates = [
            e["oscillation_count"] / e["event_duration_s"] for e in timed_events
        ]
        mean_fragmentation_rate = float(sum(frag_rates) / len(frag_rates))
    else:
        mean_fragmentation_rate = 0.0

    return {
        "mean_settling_time_s": mean_settling_time_s,
        "max_settling_time_s": max_settling_time_s,
        "successful_stabilization_rate": successful_stabilization_rate,
        "mean_transition_fragmentation_count": mean_transition_fragmentation_count,
        "mean_fragmentation_rate": mean_fragmentation_rate,
        "failed_stabilization_count": n_failed,
    }
