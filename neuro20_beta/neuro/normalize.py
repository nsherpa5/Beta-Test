import pandas as pd


_VALID_STRATEGIES = ("baseline_ratio", "baseline_delta", "p10_p90_scale")

_STRATEGY_CONTEXT_KEYS = {
    "baseline_ratio": ("baseline_median",),
    "baseline_delta": ("baseline_median",),
    "p10_p90_scale": ("p10", "p90"),
}


def normalize(
    data: pd.DataFrame | list[dict],
    strategy: str,
    context: dict | None = None,
) -> pd.DataFrame | list[dict]:
    """
    Apply a normalization strategy to a session DataFrame or segment list.

    Strategies
    ----------
    "baseline_ratio"   I / baseline_median
    "baseline_delta"   I - baseline_median
    "p10_p90_scale"    (I - P10) / (P90 - P10)

    Parameters
    ----------
    data : pd.DataFrame or list[dict]
        Session DataFrame (all numeric channel columns normalized) or segment
        list (each segment's "vector" normalized in a copy).
    strategy : str
        One of the three supported strategy names above.
    context : dict or None
        Must supply the keys required for the chosen strategy:
            "baseline_ratio" / "baseline_delta"  ->  "baseline_median": float
            "p10_p90_scale"                      ->  "p10": float, "p90": float

    Returns
    -------
    Normalized copy of the input.  Inputs are not mutated.

    Raises
    ------
    ValueError
        Unknown strategy name, or a required context key is missing.

    Not implemented
    ---------------
    - Longitudinal per-patient baseline profiles
    - Cross-session or cross-user normalization state
    - Automatic baseline inference from session data
    - Any storage or persistence of normalization parameters
    """
    if strategy not in _VALID_STRATEGIES:
        raise ValueError(
            f"Unknown strategy: {strategy!r}. "
            f"Must be one of {_VALID_STRATEGIES}."
        )

    required_keys = _STRATEGY_CONTEXT_KEYS[strategy]
    ctx = context or {}
    for key in required_keys:
        if key not in ctx:
            raise ValueError(f"Missing context key: {key!r}")

    if isinstance(data, pd.DataFrame):
        return _normalize_df(data, strategy, ctx)
    else:
        return _normalize_segments(data, strategy, ctx)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _apply(value: float, strategy: str, ctx: dict) -> float:
    if strategy == "baseline_ratio":
        baseline = ctx["baseline_median"]
        return value / baseline if baseline != 0 else 0.0
    if strategy == "baseline_delta":
        return value - ctx["baseline_median"]
    if strategy == "p10_p90_scale":
        p10, p90 = ctx["p10"], ctx["p90"]
        spread = p90 - p10
        return (value - p10) / spread if spread != 0 else 0.0


def _normalize_df(df: pd.DataFrame, strategy: str, ctx: dict) -> pd.DataFrame:
    """Normalize all numeric channel columns; leave non-numeric columns unchanged."""
    result = df.copy()
    numeric_cols = result.select_dtypes(include="number").columns
    result[numeric_cols] = result[numeric_cols].map(
        lambda v: _apply(v, strategy, ctx)
    )
    return result


def _normalize_segments(
    segments: list[dict], strategy: str, ctx: dict
) -> list[dict]:
    """Return segment copies with normalized 'vector' arrays."""
    import numpy as np

    normalized = []
    for seg in segments:
        new_vector = np.array(
            [_apply(float(v), strategy, ctx) for v in seg["vector"]]
        )
        normalized.append({**seg, "vector": new_vector})
    return normalized
