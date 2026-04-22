_REQUIRED_SUMMARY_KEYS = (
    "equilibrium_fraction",
    "total_equilibrium_duration_s",
    "longest_equilibrium_segment_s",
    "time_to_first_equilibrium_s",
)

_REQUIRED_METRICS_KEYS = (
    "mean_ramp_acceleration",
    "max_ramp_acceleration",
    "drift_segments",
    "asymmetry_index",
    "muscle_asymmetry_index",
    "muscle_participation_rate",
    "muscle_variance",
    # Transition dynamics (PRD §12)
    "mean_settling_time_s",
    "max_settling_time_s",
    "successful_stabilization_rate",
    "mean_transition_fragmentation_count",
    "mean_fragmentation_rate",
    "failed_stabilization_count",
)


def _validate_keys(source: dict, required: tuple, label: str) -> None:
    for key in required:
        if key not in source:
            raise ValueError(f"Missing required key in {label}: {key!r}")


def extract_session_features(
    session_summary: dict,
    stability_metrics: dict,
) -> dict:
    """
    Flatten session_summary and stability_metrics into a single dict of numeric
    features suitable for downstream modelling or export.

    All values are float or int.  No nested dicts.  No new computation is
    performed; values are taken as-is from the inputs.

    Muscle-level features are expanded with alphabetically sorted muscle names
    to guarantee deterministic key ordering across sessions.

    Raises ValueError immediately on any missing required key.
    """
    _validate_keys(session_summary, _REQUIRED_SUMMARY_KEYS, "session_summary")
    _validate_keys(stability_metrics, _REQUIRED_METRICS_KEYS, "stability_metrics")

    features: dict[str, float | int] = {}

    # ------------------------------------------------------------------
    # Session-level stability scalars
    # ------------------------------------------------------------------
    features["equilibrium_fraction"] = float(
        session_summary["equilibrium_fraction"]
    )
    features["total_equilibrium_duration_s"] = float(
        session_summary["total_equilibrium_duration_s"]
    )
    features["longest_equilibrium_segment_s"] = float(
        session_summary["longest_equilibrium_segment_s"]
    )
    features["time_to_first_equilibrium_s"] = float(
        session_summary["time_to_first_equilibrium_s"] or 0
    )

    # ------------------------------------------------------------------
    # Ramp and asymmetry scalars
    # ------------------------------------------------------------------
    features["mean_ramp_acceleration"] = float(
        stability_metrics["mean_ramp_acceleration"]
    )
    features["max_ramp_acceleration"] = float(
        stability_metrics["max_ramp_acceleration"]
    )
    features["drift_segments"] = int(stability_metrics["drift_segments"])
    features["asymmetry_index"] = float(stability_metrics["asymmetry_index"])
    features["muscle_asymmetry_index"] = float(
        stability_metrics["muscle_asymmetry_index"]
    )

    # ------------------------------------------------------------------
    # Muscle participation rate  →  <muscle>_participation
    # ------------------------------------------------------------------
    muscle_participation: dict = stability_metrics["muscle_participation_rate"]
    for muscle in sorted(muscle_participation):
        features[f"{muscle}_participation"] = float(muscle_participation[muscle])

    # ------------------------------------------------------------------
    # Muscle variance  →  <muscle>_variance
    # ------------------------------------------------------------------
    muscle_variance: dict = stability_metrics["muscle_variance"]
    for muscle in sorted(muscle_variance):
        features[f"{muscle}_variance"] = float(muscle_variance[muscle])

    # ------------------------------------------------------------------
    # Transition dynamics scalars (PRD §12)
    # Sentinel: mean/max_settling_time_s = -1.0 when no stabilized events.
    # ------------------------------------------------------------------
    features["mean_settling_time_s"] = float(stability_metrics["mean_settling_time_s"])
    features["max_settling_time_s"] = float(stability_metrics["max_settling_time_s"])
    features["successful_stabilization_rate"] = float(
        stability_metrics["successful_stabilization_rate"]
    )
    features["mean_transition_fragmentation_count"] = float(
        stability_metrics["mean_transition_fragmentation_count"]
    )
    features["mean_fragmentation_rate"] = float(stability_metrics["mean_fragmentation_rate"])
    features["failed_stabilization_count"] = int(stability_metrics["failed_stabilization_count"])

    return features
