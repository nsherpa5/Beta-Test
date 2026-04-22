# Neuro20 Session Intelligence Engine

Deterministic analytics engine for Neuro20 EMS stimulation sessions.
Transforms raw event-driven stimulation logs into structured, interpretable
session-level and event-level analytical outputs.

**Analytics Version: 0.4.0 · Schema Version: 1.0.0**

Prepared for Neuro20 Technologies — Binghamton University Senior Design Project,
Department of Biomedical Engineering.

---

## Quick Start

```python
from neuro.pipeline import run_full_pipeline
from neuro.config import TIER1_DEFAULT_CONFIG

config = dict(TIER1_DEFAULT_CONFIG)
config["delta_threshold"] = 2.0  # recommended operational value

result = run_full_pipeline(
    filepath="data/test2.xlsx",
    config=config,
    session_mode="Conditioning",
    sheet_name="Session 1",
)

print(result["analytics_version"])          # "0.4.0"
print(result["metadata"])                   # session_id, source_file, sheet_name, mode
print(result["session_summary"])            # equilibrium fraction, timing
print(result["contact_integrity"])          # open-circuit event metrics
print(result["features"])                   # flat ML-ready feature dict
print(result["normalization_context"])      # p10/p90/median for cross-session comparison
```

## Pipeline Architecture

```
load_session → build_segments → detect_open_circuit_events → detect_equilibrium
    → compute_stability_metrics → extract_session_features → export
```

The engine follows a locked tiered architecture:

- **Tier 1** (Segmentation + Equilibrium) — locked definitions, cannot be modified by higher layers
- **Tier 2** (Stability metrics, transitions, normalization) — extends analytics without modifying Tier 1
- **Tier 3** (Longitudinal analytics, power analysis) — operates on accumulated pipeline outputs, never on raw data

## Module Map

| Module | Layer | Purpose |
|--------|-------|---------|
| `loader.py` | Ingestion | Ingests .xlsx/.csv, decodes sync:chi hex or structured columns |
| `segments.py` | Tier 1 | Piecewise-constant vector segmentation |
| `open_circuit.py` | Tier 1 | 10 mA safety event detection + contact integrity metrics |
| `equilibrium.py` | Tier 1 | Equilibrium classification (LOCKED) |
| `stability_metrics.py` | Tier 2 | Variance, asymmetry, ramp acceleration, drift, transitions |
| `transitions.py` | Tier 2 | Transition event construction + aggregate settling/fragmentation metrics |
| `features.py` | Tier 2 | Flat scalar feature extraction for ML/export |
| `normalize.py` | Tier 2 | Cross-session normalization strategies (baseline ratio/delta, percentile) |
| `anatomy.py` | Reference | Channel-to-muscle mapping (firmware-defined, ch1–ch9 active) |
| `config.py` | Reference | Default thresholds + session mode hardware parameters |
| `pipeline.py` | Orchestration | End-to-end runner, returns PRD §21 ground truth dict |
| `longitudinal.py` | Tier 3 | Cross-session tables, Spearman trend detection, cohort summaries |
| `power.py` | Tier 3 | Cohen's d effect size estimation, power curve sample size guidance |
| `synthetic.py` | Testing | Configurable scenario-based synthetic data generation |

## Pipeline Output Contract (PRD §21)

Every call to `run_full_pipeline` returns a dict containing:

| Key | Type | Description |
|-----|------|-------------|
| `analytics_version` | str | Engine version (`"0.4.0"`) |
| `schema_version` | str | Feature schema version (`"1.0.0"`) |
| `metadata` | dict | session_id, source_file, sheet_name, session_mode, device_id |
| `data_quality` | dict | Ingestion quality metrics |
| `calibration` | dict | Calibration status (placeholder until §8.1 implemented) |
| `session_summary` | dict | Equilibrium fraction, timing, duration |
| `contact_integrity` | dict | Open-circuit event metrics |
| `stability_metrics` | dict | Full Tier 2 metrics |
| `normalization_context` | dict | Per-session normalization parameters (p10/p90/median) |
| `features` | dict | Flat numeric feature vector (ML/CSV ready) |
| `segments` | list | Annotated segment list with OC + equilibrium flags |
| `session_mode` | str or None | Passed through; never inferred |

**Determinism rule:** same file + same config = same outputs (within float tolerance).

## Tier 3 — Longitudinal Analytics

```python
from neuro.longitudinal import build_session_table, compute_longitudinal_trends

# Accumulate pipeline results from multiple sessions
session_table = build_session_table(results)
session_table["subject_id"] = subject_ids  # add subject identifiers

# Compute within-subject trends (requires ≥3 same-mode sessions)
trends = compute_longitudinal_trends(session_table, "SUBJ_001")
print(trends["intensity_trend"])     # direction, spearman_r, spearman_p
print(trends["equilibrium_trend"])
```

## Synthetic Data for Testing

```python
from neuro.synthetic import generate_progressive_series, ProgressionProfile

series = generate_progressive_series(ProgressionProfile(
    n_sessions=10,
    subject_id="TEST_001",
    session_mode="Conditioning",
))
# Returns list of (DataFrame, metadata) tuples — run each through the pipeline
```

Seven scenario presets are available: `baseline`, `ramp_heavy`, `open_circuit`,
`asymmetric`, `cool_down`, `high_noise`, `device_error`.

## Dashboard

```bash
streamlit run dashboard.py
```

Interactive Streamlit dashboard with session intensity timelines,
equilibrium/open-circuit overlays, channel heatmaps, bilateral symmetry charts,
cross-session comparison tables, and progression trend charts.

## Running Tests

```bash
# Core pipeline test (requires session data in data/)
python test_pipeline.py

# Tier 3 integration test (runs on synthetic data, no real data needed)
python tests/test_tier3.py
```

## Requirements

- Python 3.10+
- pandas, numpy, openpyxl
- scipy (for Tier 3 longitudinal trends and power analysis)
- streamlit, plotly (for dashboard only)
- matplotlib (for test_pipeline.py plotting only)

## Data

Place session files in `data/`. The loader supports:
- **Structured**: timestamp + ch1..ch15 numeric columns
- **sync:chi**: raw control box hex payloads
- **Legacy**: "Intensity: \<values\>" format

## Clinical Disclaimer

Metrics are derived from stimulation command data only. Intensity trends
require correlation with external outcomes (range of motion, patient-reported
outcomes) before clinical interpretation. This engine does not diagnose
conditions or evaluate treatment efficacy.

## Version History

| Version | Changes |
|---------|---------|
| 0.3.0 | Tier 2 complete: stability metrics, transition dynamics, normalization context, multi-channel OC simultaneity |
| 0.4.0 | Tier 3: longitudinal analytics, power analysis, synthetic data generator. Ramp acceleration time-base improved. PRD v3.0 naming audit complete. Pipeline output dict includes metadata and calibration blocks. |
