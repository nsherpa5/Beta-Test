# neuro/__init__.py

"""
Neuro20 Session Intelligence Engine

Version constants are imported by pipeline.py and stamped onto every
run_full_pipeline output dict, ensuring deterministic feature evolution
per PRD §18.3 and §21.

Increment rules
---------------
ANALYTICS_VERSION  — increment when any Tier 1 or Tier 2 analytical
                     definition changes (equilibrium logic, metric
                     computation, OC heuristic, segment schema).
                     Format: MAJOR.MINOR.PATCH

SCHEMA_VERSION     — increment when the flat feature dict produced by
                     extract_session_features changes shape: new keys
                     added (MINOR), keys removed or renamed (MAJOR).
                     Features must be additive only per PRD §18.3.
                     Format: MAJOR.MINOR.PATCH

Both strings must appear as top-level keys in every dict returned by
run_full_pipeline.  Downstream consumers (dashboards, databases, ML
pipelines) may use these to detect schema drift without re-running the
full pipeline.

Version History
---------------
0.3.0  Tier 2 complete: stability metrics, transition dynamics,
       normalization context, multi-channel OC simultaneity.
0.4.0  Tier 3 additions: longitudinal analytics (longitudinal.py),
       power analysis (power.py), synthetic data generator (synthetic.py).
       Ramp acceleration time-base improved (inter-segment start-time
       delta with 1.0 s floor).  PRD v3.0 naming audit complete.
       Pipeline output dict now includes metadata and calibration blocks.
"""

ANALYTICS_VERSION: str = "0.4.0"
SCHEMA_VERSION: str = "1.0.0"
