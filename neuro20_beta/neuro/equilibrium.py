def detect_equilibrium(segments: list[dict], config: dict):
    """
    Classify equilibrium segments and compute session summary.
    """

    if not segments:
        return [], {
            "total_session_duration_s": 0.0,
            "total_equilibrium_duration_s": 0.0,
            "equilibrium_fraction": 0.0,
            "time_to_first_equilibrium_s": None,
            "longest_equilibrium_segment_s": 0.0,
        }

    delta_threshold = config["delta_threshold"]
    min_stable_duration = config["min_stable_duration"]

    equilibrium_segments = []

    for seg in segments:
        is_eq = (
            seg["duration_s"] >= min_stable_duration
            and seg["delta_norm"] <= delta_threshold
        )

        equilibrium_segments.append({**seg, "is_equilibrium": is_eq})

    total_session_duration_s = sum(s["duration_s"] for s in segments)
    eq_segs = [s for s in equilibrium_segments if s["is_equilibrium"]]

    total_equilibrium_duration_s = sum(s["duration_s"] for s in eq_segs)

    equilibrium_fraction = (
        total_equilibrium_duration_s / total_session_duration_s
        if total_session_duration_s > 0
        else 0.0
    )

    if eq_segs:
        session_start = segments[0]["start_time"]
        time_to_first_equilibrium_s = (
            eq_segs[0]["start_time"] - session_start
        ).total_seconds()
        longest_equilibrium_segment_s = max(s["duration_s"] for s in eq_segs)
    else:
        time_to_first_equilibrium_s = None
        longest_equilibrium_segment_s = 0.0

    session_summary = {
        "total_session_duration_s": total_session_duration_s,
        "total_equilibrium_duration_s": total_equilibrium_duration_s,
        "equilibrium_fraction": equilibrium_fraction,
        "time_to_first_equilibrium_s": time_to_first_equilibrium_s,
        "longest_equilibrium_segment_s": longest_equilibrium_segment_s,
    }

    return equilibrium_segments, session_summary