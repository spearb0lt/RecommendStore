"""Operations: the parts of the MLOps loop that run in-process (PLAN.md section 12).

    gate        promotion gate: accuracy against the popularity baseline, coverage against the
                champion, latency and memory budgets; three rule states (pass, fail, not checked)
    rollout     champion / challenger definitions (configs/rollout.yaml), the sticky canary split,
                the rolling health window that turns a canary off
    monitors    recommender monitors computed from the event log, with thresholds and states
    drift       population stability index, Kolmogorov-Smirnov, chi-square / total variation,
                embedding drift, behind a backend interface
    loadtest    a dependency-free load-test runner that drives loadtest/scenario.py
    labdoc      the Lab documents `gate`, `drift` and `loadtest`

Everything here runs on NumPy, SciPy, DuckDB and the standard library. Nothing imports PyTorch, so
the serving path can import `rollout` and `monitors`. Formulas and sources are in docs/mlops.md.
"""

STATES = ("ok", "alarm", "no data")
