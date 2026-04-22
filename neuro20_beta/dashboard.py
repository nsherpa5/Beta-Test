"""
Neuro20 Session Intelligence Dashboard

Streamlit dashboard for visualizing Neuro20 session analytics.
Run with: streamlit run dashboard.py

Requires: pip install streamlit plotly
"""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from neuro.anatomy import LEFT_SIDE, RIGHT_SIDE, MUSCLE_MAP
from neuro.loader import load_session
from neuro.pipeline import run_full_pipeline


st.set_page_config(
    page_title="Neuro20 Session Intelligence",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)


st.markdown(
    """
<style>
    .metric-card {
        background: linear-gradient(135deg, #1e293b 0%, #334155 100%);
        border-radius: 12px;
        padding: 20px;
        color: white;
        text-align: center;
    }
    .metric-value {
        font-size: 2.1rem;
        font-weight: 700;
        margin: 4px 0;
    }
    .metric-label {
        font-size: 0.85rem;
        opacity: 0.85;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .metric-sublabel {
        font-size: 0.75rem;
        opacity: 0.68;
        margin-top: 4px;
    }
    .status-good { border-left: 4px solid #22c55e; }
    .status-warn { border-left: 4px solid #f59e0b; }
    .status-bad  { border-left: 4px solid #ef4444; }
    .disclaimer-box {
        background: #fef3c7;
        border-left: 4px solid #f59e0b;
        padding: 12px 16px;
        border-radius: 4px;
        font-size: 0.85rem;
        color: #92400e;
        margin: 16px 0;
    }
    div[data-testid="stSidebar"] {
        background: #0f172a;
    }
    div[data-testid="stSidebar"] .stMarkdown,
    div[data-testid="stSidebar"] .stCaption,
    div[data-testid="stSidebar"] label {
        color: #e2e8f0;
    }
</style>
""",
    unsafe_allow_html=True,
)


def metric_card(label: str, value: str, sublabel: str = "", status: str = "good") -> str:
    return f"""
    <div class="metric-card status-{status}">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-sublabel">{sublabel}</div>
    </div>
    """


def _status_from_thresholds(value: float, good_cut: float, warn_cut: float) -> str:
    if value >= good_cut:
        return "good"
    if value >= warn_cut:
        return "warn"
    return "bad"


def _reverse_muscle_map() -> dict[str, str]:
    reverse = {}
    for muscle, ch_list in MUSCLE_MAP.items():
        for ch in ch_list:
            reverse[ch] = muscle
    return reverse


CHANNEL_TO_MUSCLE = _reverse_muscle_map()


def _channel_label(ch: str) -> str:
    muscle = CHANNEL_TO_MUSCLE.get(ch)
    return f"{ch} · {muscle}" if muscle else ch


def save_uploaded_file(uploaded_file) -> str:
    if "_temp_path" not in st.session_state:
        tmp = tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False)
        tmp.close()
        st.session_state["_temp_path"] = tmp.name

    temp_path = st.session_state["_temp_path"]
    with open(temp_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return temp_path


def run_sessions(filepath: str, sheets: list[str], config: dict, session_mode=None) -> list[dict]:
    results = []
    progress = st.progress(0, text="Processing sessions...")

    for i, sheet in enumerate(sheets):
        try:
            result = run_full_pipeline(
                filepath=filepath,
                config=config,
                session_mode=session_mode,
                sheet_name=sheet,
            )
            # Pipeline now returns metadata.sheet_name; keep _sheet_name
            # as a convenience alias for dashboard rendering.
            meta = result.get("metadata", {})
            result["_sheet_name"] = meta.get("sheet_name", str(sheet))
            results.append(result)
        except Exception as e:
            st.warning(f"Failed to process {sheet}: {e}")

        progress.progress((i + 1) / max(len(sheets), 1), text=f"Processed {sheet}")

    progress.empty()
    return results


def load_sheet_df(filepath: str, sheet_name: str):
    df, channels = load_session(filepath, sheet_name=sheet_name)
    return df, channels


def build_intensity_timeline(df: pd.DataFrame, channels: list[str], segments: list[dict], sheet_name: str):
    t0 = df["timestamp"].iloc[0]
    t_sec = (df["timestamp"] - t0).dt.total_seconds()
    total_intensity = df[channels].sum(axis=1)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=t_sec,
            y=total_intensity,
            mode="lines",
            name="Total Intensity",
            line=dict(color="#3b82f6", width=1.5),
        )
    )

    for seg in segments:
        s = (seg["start_time"] - t0).total_seconds()
        e = (seg["end_time"] - t0).total_seconds()

        if seg.get("is_equilibrium", False):
            fig.add_vrect(
                x0=s,
                x1=e,
                fillcolor="rgba(34, 197, 94, 0.15)",
                line_width=0,
                annotation_text="EQ" if (e - s) > 15 else "",
                annotation_position="top left",
                annotation_font_size=9,
                annotation_font_color="#16a34a",
            )

        if seg.get("open_circuit", False):
            fig.add_vrect(
                x0=s,
                x1=e,
                fillcolor="rgba(239, 68, 68, 0.20)",
                line_width=0,
                annotation_text="OC" if (e - s) > 5 else "",
                annotation_position="top left",
                annotation_font_size=9,
                annotation_font_color="#dc2626",
            )

    fig.update_layout(
        title=f"Session Timeline — {sheet_name}",
        xaxis_title="Time (s)",
        yaxis_title="Total Intensity (mA)",
        template="plotly_dark",
        height=360,
        margin=dict(l=60, r=20, t=50, b=40),
        legend=dict(orientation="h", y=1.12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.8)",
    )
    return fig


def build_channel_timeline(df: pd.DataFrame, channels: list[str], sheet_name: str):
    t0 = df["timestamp"].iloc[0]
    t_sec = (df["timestamp"] - t0).dt.total_seconds()

    display_channels = [ch for ch in channels if ch in df.columns]
    if not display_channels:
        return None

    z_data = df[display_channels].T.values
    labels = [_channel_label(ch) for ch in display_channels]

    fig = go.Figure(
        data=go.Heatmap(
            z=z_data,
            x=t_sec,
            y=labels,
            colorscale="Viridis",
            colorbar_title="mA",
        )
    )
    fig.update_layout(
        title=f"Channel Intensity Map — {sheet_name}",
        xaxis_title="Time (s)",
        template="plotly_dark",
        height=max(320, 30 * len(display_channels) + 120),
        margin=dict(l=170, r=20, t=50, b=40),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.8)",
    )
    return fig


def build_symmetry_chart(metrics: dict):
    muscle_participation = metrics.get("muscle_participation_rate", {})

    paired = []
    for left, right in zip(LEFT_SIDE, RIGHT_SIDE):
        paired.append((left, right))

    categories = []
    left_vals = []
    right_vals = []
    for left, right in paired:
        if left in muscle_participation or right in muscle_participation:
            categories.append(left.replace("Left_", "").replace("_", "/"))
            left_vals.append(muscle_participation.get(left, 0.0))
            right_vals.append(muscle_participation.get(right, 0.0))

    if not categories:
        return None

    fig = go.Figure()
    fig.add_trace(go.Bar(name="Left", x=categories, y=left_vals, marker_color="#3b82f6"))
    fig.add_trace(go.Bar(name="Right", x=categories, y=right_vals, marker_color="#f59e0b"))
    fig.update_layout(
        title="Bilateral Symmetry — Equilibrium Participation Rate",
        yaxis_title="Participation Rate",
        barmode="group",
        template="plotly_dark",
        height=300,
        margin=dict(l=60, r=20, t=50, b=40),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.8)",
    )
    return fig


def build_cross_session_table(results: list[dict]) -> pd.DataFrame:
    rows = []
    for r in results:
        ss = r["session_summary"]
        ci = r["contact_integrity"]
        met = r["stability_metrics"]
        nc = r.get("normalization_context", {})

        t1eq = ss.get("time_to_first_equilibrium_s")
        settle = met.get("mean_settling_time_s", -1)

        rows.append(
            {
                "Session": r["_sheet_name"],
                "Duration (s)": f"{ss.get('total_session_duration_s', 0):.0f}",
                "Eq Fraction": f"{ss.get('equilibrium_fraction', 0):.3f}",
                "T to 1st Eq (s)": f"{t1eq:.0f}" if t1eq is not None else "—",
                "Mean Settle (s)": f"{settle:.1f}" if settle >= 0 else "—",
                "Stab Rate": f"{met.get('successful_stabilization_rate', 0):.3f}",
                "Not Stabilized in Window": met.get("failed_stabilization_count", 0),
                "OC Events": ci.get("open_circuit_event_count", 0),
                "Max Sim Ch": ci.get("max_simultaneous_channels", 0),
                "Baseline Median (mA)": f"{nc.get('baseline_median', 0):.1f}",
                "Asymmetry (mA)": f"{met.get('asymmetry_index', 0):.2f}",
            }
        )
    return pd.DataFrame(rows)


def build_progression_chart(results: list[dict]):
    if len(results) < 2:
        return None

    sessions = [r["_sheet_name"] for r in results]
    eq_fracs = [r["session_summary"].get("equilibrium_fraction", 0) for r in results]
    baselines = [r.get("normalization_context", {}).get("baseline_median", 0) for r in results]
    settle_times = [
        r["stability_metrics"].get("mean_settling_time_s")
        if r["stability_metrics"].get("mean_settling_time_s", -1) >= 0
        else None
        for r in results
    ]
    asymmetry = [abs(r["stability_metrics"].get("asymmetry_index", 0)) for r in results]

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "Equilibrium Fraction",
            "Baseline Median (mA)",
            "Mean Settling Time (s)",
            "Asymmetry Index (|mA|)",
        ),
        vertical_spacing=0.15,
        horizontal_spacing=0.10,
    )

    fig.add_trace(
        go.Scatter(x=sessions, y=eq_fracs, mode="lines+markers", marker=dict(color="#22c55e", size=10), line=dict(color="#22c55e"), showlegend=False),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=sessions, y=baselines, mode="lines+markers", marker=dict(color="#3b82f6", size=10), line=dict(color="#3b82f6"), showlegend=False),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Scatter(x=sessions, y=settle_times, mode="lines+markers", marker=dict(color="#f59e0b", size=10), line=dict(color="#f59e0b"), showlegend=False, connectgaps=False),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=sessions, y=asymmetry, mode="lines+markers", marker=dict(color="#a855f7", size=10), line=dict(color="#a855f7"), showlegend=False),
        row=2,
        col=2,
    )

    fig.update_layout(
        template="plotly_dark",
        height=520,
        margin=dict(l=60, r=20, t=40, b=40),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.8)",
    )
    return fig


def render_session_detail(result: dict, config: dict, temp_path: str):
    ss = result["session_summary"]
    ci = result["contact_integrity"]
    met = result["stability_metrics"]
    nc = result.get("normalization_context", {})
    segments = result["segments"]
    dq = result["data_quality"]
    sheet_name = result["_sheet_name"]
    sheet_key = sheet_name.replace(" ", "_")

    df, channels = load_sheet_df(temp_path, sheet_name)

    c1, c2, c3, c4, c5 = st.columns(5)

    eq_frac = ss.get("equilibrium_fraction", 0)
    with c1:
        status = _status_from_thresholds(eq_frac, 0.6, 0.3)
        st.markdown(
            metric_card(
                "Equilibrium",
                f"{eq_frac:.1%}",
                f"{ss.get('total_equilibrium_duration_s', 0):.0f}s of {ss.get('total_session_duration_s', 0):.0f}s",
                status,
            ),
            unsafe_allow_html=True,
        )

    with c2:
        t1eq = ss.get("time_to_first_equilibrium_s")
        t1eq_str = f"{t1eq:.0f}s" if t1eq is not None else "N/A"
        status = "good" if t1eq is not None and t1eq < 60 else "warn" if t1eq is not None else "bad"
        st.markdown(
            metric_card(
                "Time to 1st Eq",
                t1eq_str,
                f"longest: {ss.get('longest_equilibrium_segment_s', 0):.0f}s",
                status,
            ),
            unsafe_allow_html=True,
        )

    with c3:
        stab = met.get("successful_stabilization_rate", 0)
        status = _status_from_thresholds(stab, 0.8, 0.5)
        st.markdown(
            metric_card(
                "Stabilization Rate",
                f"{stab:.0%}",
                f"{met.get('failed_stabilization_count', 0)} not stabilized in window",
                status,
            ),
            unsafe_allow_html=True,
        )

    with c4:
        oc_count = ci.get("open_circuit_event_count", 0)
        sim_ch = ci.get("max_simultaneous_channels", 0)
        status = "good" if oc_count == 0 else "warn" if oc_count < 3 else "bad"
        sublabel = f"max {sim_ch} simultaneous ch" if oc_count > 0 else "contact intact"
        st.markdown(metric_card("OC Events", str(oc_count), sublabel, status), unsafe_allow_html=True)

    with c5:
        asym = abs(met.get("asymmetry_index", 0))
        status = "good" if asym < 2 else "warn" if asym < 5 else "bad"
        st.markdown(metric_card("Asymmetry", f"{asym:.1f} mA", "left-right deviation", status), unsafe_allow_html=True)

    st.markdown("")

    timeline_fig = build_intensity_timeline(df, channels, segments, sheet_name)
    st.plotly_chart(timeline_fig, use_container_width=True, key=f"timeline_{sheet_key}")

    left_col, right_col = st.columns([3, 2])
    with left_col:
        heatmap_fig = build_channel_timeline(df, channels, sheet_name)
        if heatmap_fig is not None:
            st.plotly_chart(heatmap_fig, use_container_width=True, key=f"heatmap_{sheet_key}")
    with right_col:
        symmetry_fig = build_symmetry_chart(met)
        if symmetry_fig is not None:
            st.plotly_chart(symmetry_fig, use_container_width=True, key=f"symmetry_{sheet_key}")

    st.markdown("### Transition Dynamics")
    tc1, tc2, tc3, tc4 = st.columns(4)
    with tc1:
        settle = met.get("mean_settling_time_s", -1)
        st.metric("Mean Settling Time", f"{settle:.1f}s" if settle >= 0 else "—")
    with tc2:
        max_settle = met.get("max_settling_time_s", -1)
        st.metric("Max Settling Time", f"{max_settle:.1f}s" if max_settle >= 0 else "—")
    with tc3:
        st.metric("Mean Frag Count", f"{met.get('mean_transition_fragmentation_count', 0):.1f}")
    with tc4:
        st.metric("Drift Episodes", str(met.get("drift_segments", 0)))

    st.markdown("### Ramp Behavior & Session Profile")
    rc1, rc2, rc3, rc4 = st.columns(4)
    with rc1:
        st.metric("Mean Ramp Accel", f"{met.get('mean_ramp_acceleration', 0):.2f} mA/s")
        st.caption("Time-normalized rate of intensity change")
    with rc2:
        st.metric("Max Ramp Accel", f"{met.get('max_ramp_acceleration', 0):.1f} mA/s")
    with rc3:
        st.metric("Baseline Median", f"{nc.get('baseline_median', 0):.1f} mA")
        st.caption("Normalization anchor")
    with rc4:
        st.metric("Intensity Range", f"{nc.get('session_min', 0):.0f}–{nc.get('session_max', 0):.0f} mA")

    with st.expander("Configuration Impact — How Thresholds Affect This Session"):
        st.caption(
            "This section shows how the current slider values determine which segments qualify as equilibrium. "
            "Adjusting the sliders in the sidebar re-runs the analysis and updates the metrics above."
        )

        all_segs = [s for s in segments if not s.get("open_circuit", False)]
        n_total = len(all_segs)
        n_dur_ok = sum(1 for s in all_segs if s["duration_s"] >= config["min_stable_duration"])
        n_delta_ok = sum(1 for s in all_segs if s["delta_norm"] <= config["delta_threshold"])
        n_both = sum(
            1
            for s in all_segs
            if s["duration_s"] >= config["min_stable_duration"] and s["delta_norm"] <= config["delta_threshold"]
        )

        cfg1, cfg2, cfg3, cfg4 = st.columns(4)
        with cfg1:
            st.metric("Total Segments", n_total)
        with cfg2:
            st.metric(f"Duration ≥ {config['min_stable_duration']}s", n_dur_ok)
        with cfg3:
            st.metric(f"Delta ≤ {config['delta_threshold']}", n_delta_ok)
        with cfg4:
            st.metric("Both (= Equilibrium)", n_both)

        st.markdown("**Threshold sensitivity** — equilibrium fraction at different delta thresholds:")
        sweep_rows = []
        total_dur = sum(s["duration_s"] for s in all_segs)
        for thr in [0.5, 1.0, 2.0, 5.0, 10.0]:
            eq_count = sum(
                1
                for s in all_segs
                if s["duration_s"] >= config["min_stable_duration"] and s["delta_norm"] <= thr
            )
            eq_dur = sum(
                s["duration_s"]
                for s in all_segs
                if s["duration_s"] >= config["min_stable_duration"] and s["delta_norm"] <= thr
            )
            frac = eq_dur / total_dur if total_dur > 0 else 0.0
            current = " ◀ current" if abs(thr - config["delta_threshold"]) < 0.01 else ""
            sweep_rows.append(
                {
                    "Delta Threshold": f"{thr}{current}",
                    "Eq Segments": eq_count,
                    "Eq Duration (s)": f"{eq_dur:.0f}",
                    "Eq Fraction": f"{frac:.3f}",
                }
            )
        st.dataframe(pd.DataFrame(sweep_rows), use_container_width=True, hide_index=True)

    with st.expander("Data Quality & Ingestion Details"):
        dq1, dq2, dq3 = st.columns(3)
        with dq1:
            st.metric("Ingestion Mode", dq.get("ingestion_mode", "—"))
            st.metric("Rows Raw", dq.get("n_rows_raw", 0))
        with dq2:
            st.metric("Rows Parsed", dq.get("n_rows_parsed", 0))
            st.metric("Unique Timestamps", dq.get("n_unique_timestamps", 0))
        with dq3:
            st.metric("Max Gap (s)", f"{dq.get('max_dt_s', 0):.1f}")
            st.metric("Duplicates Dropped", dq.get("duplicates_dropped", 0))

        if dq.get("warnings"):
            st.warning("Ingestion warnings: " + "; ".join(dq["warnings"]))

    st.markdown(
        """
    <div class="disclaimer-box">
        <strong>Clinical Disclaimer:</strong> Metrics are derived from event-driven stimulation
        command data only. Intensity trends require correlation with external outcomes
        (ROM, patient-reported outcomes) before clinical interpretation. This tool does not
        diagnose or evaluate treatment efficacy.
        <br><br>
        <strong>Method note:</strong> Some dashboard intensity summary values are event-based
        command summaries and normalization anchors, not duration-weighted exposure summaries.
    </div>
    """,
        unsafe_allow_html=True,
    )


with st.sidebar:
    st.title("⚡ Neuro20 Engine")
    st.caption("Session Intelligence Dashboard")
    st.divider()

    uploaded_file = st.file_uploader(
        "Upload session file (.xlsx)",
        type=["xlsx"],
        help="Upload a Neuro20 session export. Multi-tab workbooks supported.",
    )

    if uploaded_file is not None:
        temp_path = save_uploaded_file(uploaded_file)
        xls = pd.ExcelFile(temp_path)
        sheet_names = xls.sheet_names

        if len(sheet_names) > 1:
            selected_sheets = st.multiselect("Select sessions to analyze", sheet_names, default=sheet_names)
        else:
            selected_sheets = sheet_names

        st.divider()
        st.subheader("Configuration")

        delta_threshold = st.slider(
            "Delta threshold",
            min_value=0.5,
            max_value=10.0,
            value=2.0,
            step=0.5,
            help="Maximum delta_norm for equilibrium classification.",
        )
        min_stable = st.slider(
            "Min stable duration (s)",
            min_value=5.0,
            max_value=60.0,
            value=20.0,
            step=5.0,
            help="Minimum segment duration for equilibrium.",
        )
        max_settling = st.slider(
            "Max settling window (s)",
            min_value=15.0,
            max_value=120.0,
            value=60.0,
            step=15.0,
            help="Window for successful stabilization.",
        )

        st.divider()
        st.markdown(
            """
        <div style="font-size: 0.75rem; opacity: 0.5; text-align: center;">
            Neuro20 Session Intelligence Engine<br>
            Analytics v0.4.0 · Schema v1.0.0
        </div>
        """,
            unsafe_allow_html=True,
        )


if uploaded_file is None:
    st.markdown("# ⚡ Neuro20 Session Intelligence Engine")
    st.markdown("### Deterministic Analytics for EMS Session Data")
    st.markdown("")
    st.markdown(
        "Upload a Neuro20 session file (.xlsx) using the sidebar to begin analysis. "
        "Multi-tab workbooks with multiple sessions are supported."
    )

    st.markdown("")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**Session Stability**")
        st.caption("Equilibrium detection, transition dynamics, settling time analysis")
    with col2:
        st.markdown("**Bilateral Symmetry**")
        st.caption("Left-right muscle group balance using equilibrium participation rates")
    with col3:
        st.markdown("**Contact Integrity**")
        st.caption("Open-circuit safety event detection and multi-channel simultaneity")

    st.divider()
    st.markdown(
        """
    <div class="disclaimer-box">
        <strong>Clinical Disclaimer:</strong> This engine computes descriptive analytics from
        event-driven stimulation command data. Intensity-derived metrics require correlation
        with external outcomes data (range of motion, patient-reported outcomes) before
        clinical conclusions can be drawn. This tool does not diagnose conditions or evaluate
        treatment efficacy.
        <br><br>
        <strong>Method note:</strong> Some intensity summary values shown in the dashboard are
        event-based command summaries and normalization anchors, not duration-weighted exposure
        summaries.
    </div>
    """,
        unsafe_allow_html=True,
    )
else:
    config = {
        "delta_threshold": delta_threshold,
        "min_stable_duration": min_stable,
        "max_settling_window_s": max_settling,
    }

    results = run_sessions(temp_path, selected_sheets, config, session_mode=None)

    if not results:
        st.error("No sessions could be processed. Check the file format.")
        st.stop()

    if len(results) > 1:
        tab_names = ["📊 Cross-Session Overview"] + [f"📋 {r['_sheet_name']}" for r in results]
        tabs = st.tabs(tab_names)

        with tabs[0]:
            st.markdown("## Cross-Session Comparison")

            avg_eq = float(np.mean([r["session_summary"].get("equilibrium_fraction", 0) for r in results]))
            total_oc = int(sum(r["contact_integrity"].get("open_circuit_event_count", 0) for r in results))
            avg_baseline = float(np.mean([r.get("normalization_context", {}).get("baseline_median", 0) for r in results]))

            c1, c2, c3, c4 = st.columns(4)
            with c1:
                status = _status_from_thresholds(avg_eq, 0.6, 0.3)
                st.markdown(metric_card("Avg Eq Fraction", f"{avg_eq:.3f}", f"across {len(results)} sessions", status), unsafe_allow_html=True)
            with c2:
                st.markdown(metric_card("Sessions Analyzed", str(len(results)), "", "good"), unsafe_allow_html=True)
            with c3:
                status = "good" if total_oc == 0 else "warn" if total_oc < 3 else "bad"
                st.markdown(metric_card("Total OC Events", str(total_oc), "across all sessions", status), unsafe_allow_html=True)
            with c4:
                st.markdown(metric_card("Avg Baseline Median", f"{avg_baseline:.1f} mA", "normalization anchor across active channels", "good"), unsafe_allow_html=True)

            st.markdown("")
            st.caption(
                "Method note: Baseline median values are normalization anchors derived from "
                "event-based command data, not duration-weighted exposure summaries."
            )
            st.dataframe(build_cross_session_table(results), use_container_width=True, hide_index=True)

            st.markdown("### Progression Trends")
            st.markdown(
                """
            <div class="disclaimer-box">
                <strong>Interpretation note:</strong> Cross-session trends shown here are descriptive and
                exploratory. Intensity-related values may reflect operator adjustments, tolerance,
                protocol differences, or patient-specific factors. They should not be interpreted as
                evidence of improvement or deterioration without external outcomes data and mode-aware
                comparison.
            </div>
            """,
                unsafe_allow_html=True,
            )

            prog_fig = build_progression_chart(results)
            if prog_fig is not None:
                st.plotly_chart(prog_fig, use_container_width=True, key="progression_overview")

        for i, result in enumerate(results):
            with tabs[i + 1]:
                render_session_detail(result, config, temp_path)
    else:
        st.markdown(f"## Session Analysis — {results[0]['_sheet_name']}")
        render_session_detail(results[0], config, temp_path)