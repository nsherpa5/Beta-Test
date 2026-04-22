import numpy as np
import pandas as pd


def build_segments(df: pd.DataFrame, channels: list[str]) -> list[dict]:
    """
    Partition session into piecewise-constant vector segments.
    """

    if df.empty:
        return []

    values = df[channels].to_numpy(dtype=float)
    timestamps = df["timestamp"].to_numpy()

    segments = []
    prev_vector = None
    seg_start = 0

    for i in range(1, len(df) + 1):
        at_end = i == len(df)

        vector_changed = (
            not at_end
            and not np.allclose(values[i], values[i - 1], atol=1e-6)
        )

        if at_end or vector_changed:
            vector = values[seg_start]
            start_time = pd.Timestamp(timestamps[seg_start])
            end_time = pd.Timestamp(timestamps[i - 1])

            duration_s = (end_time - start_time).total_seconds()
            if duration_s == 0.0:
                duration_s = 1e-3  # 1 ms minimum to preserve ordering and avoid zero-session totals
            delta_norm = (
                0.0
                if prev_vector is None
                else float(np.linalg.norm(vector - prev_vector))
            )

            segments.append({
                "start_time": start_time,
                "end_time": end_time,
                "duration_s": duration_s,
                "vector": vector,
                "delta_norm": delta_norm,
            })

            prev_vector = vector
            seg_start = i

    return segments