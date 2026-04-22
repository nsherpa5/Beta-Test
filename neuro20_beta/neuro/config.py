TIER1_DEFAULT_CONFIG = {
    "delta_threshold": 0.5,
    "min_stable_duration": 20.0,
    "max_settling_window_s": 60.0,
}

# Open-circuit detection defaults (resolved via config.get() in open_circuit.py)
# Documented here for reference; not merged into TIER1_DEFAULT_CONFIG to keep
# Tier 1 config minimal.
OC_DEFAULTS = {
    "open_circuit_threshold": 10.0,   # mA; confirmed valid therapeutic intensity
    "oc_min_duration_s": 2.0,         # seconds; duration heuristic for confirmed OC
}

# ---------------------------------------------------------------------------
# Session mode hardware parameters (confirmed by client, PRD §8.2)
# ---------------------------------------------------------------------------
# Modes differ in stimulation frequency and pulse width.  Waveform shape and
# channel activation patterns are the same across all modes.
#
# These parameters are NOT present in the sync:chi data stream (which reports
# commanded mA only).  They affect physiological response and must be treated
# as a context boundary for cross-session comparison (PRD §15.4).

SESSION_MODE_PARAMS = {
    "Strength": {
        "work_frequency_hz": 84,
        "work_pulse_width_us": 175,
        "rest_frequency_hz": 7,
        "rest_pulse_width_us": 175,
        "rest_has_stimulation": True,
    },
    "Conditioning": {
        "work_frequency_hz": 40,
        "work_pulse_width_us": 175,
        "rest_frequency_hz": 7,
        "rest_pulse_width_us": 175,
        "rest_has_stimulation": True,
    },
    "Massage": {
        "work_frequency_hz": 84,
        "work_pulse_width_us": 175,
        "rest_frequency_hz": 7,
        "rest_pulse_width_us": 175,
        "rest_has_stimulation": True,
    },
    "Cool Down": {
        "work_frequency_hz": 100,
        "work_pulse_width_us": 75,
        "rest_frequency_hz": None,      # no stimulation in rest
        "rest_pulse_width_us": None,
        "rest_has_stimulation": False,
    },
}