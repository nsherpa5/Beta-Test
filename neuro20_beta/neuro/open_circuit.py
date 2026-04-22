def detect_open_circuit_events(
    segments: list[dict],
    channels: list[str],
    config: dict,
) -> tuple[list[dict], dict]:
    """
    Annotate every segment with open-circuit flags and compute Contact Integrity
    metrics.

    A segment is classified as open-circuit if ANY channel value in its vector
    is within 1e-9 of the threshold (default 10.0 mA), which is the device
    safety-cutoff level.

    Classification rules:
        open_circuit=True         duration_s >= oc_min_duration_s (confirmed)
        open_circuit_suspect=True duration_s <  oc_min_duration_s (informational)

    Multi-channel simultaneity (PRD §14.1, §19.1):
        Each annotated segment includes ``channels_at_threshold``: the number of
        channels whose value equals exactly 10.0 mA.  Multiple channels dropping
        to threshold simultaneously is a stronger indicator of safety behavior
        than a single channel at threshold during a gradual ramp.  This field is
        informational only and does not currently alter the classification rules.
        It is exposed in contact_integrity as ``max_simultaneous_channels`` for
        future heuristic refinement.

    Parameters
    ----------
    segments : list[dict]
        Base segment list from build_segments.  Operated on before
        detect_equilibrium so that OC flags cover the full session.
    channels : list[str]
        Active channel names in vector order.
    config : dict
        May supply open_circuit_threshold (default 10.0) and
        oc_min_duration_s (default 2.0).  TIER1_DEFAULT_CONFIG is not
        modified; defaults are resolved here via .get().

    Returns
    -------
    annotated_segments : list[dict]
        Copies of input segments with added keys per entry:
            "open_circuit"            bool
            "open_circuit_suspect"    bool
            "channels_at_threshold"   int  (0 if no channel at threshold)
        Input segments are not mutated.
    contact_integrity : dict
        Aggregate Contact Integrity metrics computed from confirmed
        (open_circuit=True) events only:
            open_circuit_event_count            int
            open_circuit_total_duration_s       float
            open_circuit_fraction_of_session    float
            open_circuit_mean_event_duration_s  float
            max_simultaneous_channels           int
    """
    threshold = config.get("open_circuit_threshold", 10.0)
    min_dur = config.get("oc_min_duration_s", 2.0)

    total_session_duration_s = sum(s["duration_s"] for s in segments)

    annotated_segments: list[dict] = []

    for seg in segments:
        channels_at_threshold = sum(
            1 for v in seg["vector"] if abs(float(v) - threshold) < 1e-9
        )
        at_threshold = channels_at_threshold > 0

        if at_threshold and seg["duration_s"] >= min_dur:
            open_circuit, open_circuit_suspect = True, False
        elif at_threshold:
            open_circuit, open_circuit_suspect = False, True
        else:
            open_circuit, open_circuit_suspect = False, False

        annotated_segments.append({
            **seg,
            "open_circuit": open_circuit,
            "open_circuit_suspect": open_circuit_suspect,
            "channels_at_threshold": channels_at_threshold,
        })

    confirmed = [s for s in annotated_segments if s["open_circuit"]]
    total_oc_duration = sum(s["duration_s"] for s in confirmed)

    # Max simultaneous channels across all confirmed OC segments
    max_simultaneous = (
        max(s["channels_at_threshold"] for s in confirmed) if confirmed else 0
    )

    # Count episodes (runs of consecutive confirmed open-circuit segments)
    event_count = 0
    in_event = False
    for seg in annotated_segments:
        if seg["open_circuit"]:
            if not in_event:
                event_count += 1
                in_event = True
        else:
            in_event = False
                    
    oc_fraction = (
        total_oc_duration / total_session_duration_s
        if total_session_duration_s > 0
        else 0.0
    )
    mean_event_duration = total_oc_duration / event_count if event_count > 0 else 0.0

    contact_integrity = {
        "open_circuit_event_count": event_count,
        "open_circuit_total_duration_s": total_oc_duration,
        "open_circuit_fraction_of_session": oc_fraction,
        "open_circuit_mean_event_duration_s": mean_event_duration,
        "max_simultaneous_channels": max_simultaneous,
    }

    return annotated_segments, contact_integrity
