"""Online experimentation: assignment, analysis, interleaving, position-bias interventions.

    config        experiment definitions (configs/experiments.yaml)
    assignment    deterministic hash bucketing, variant weights, holdouts
    stats         sample-ratio check, two-sample and ratio (delta method) tests, CUPED, mixture SPRT
    interleaving  team-draft interleaving, click credit, per-user sign test
    position_bias adjacent-swap intervention, examination curve, inverse-examination weights
    simulate      a small traffic simulator with known truth (SIMULATED DATA)
    demo, labdoc  the demonstrations of PLAN.md section 9.3, written as the Lab document `experiments`
    analysis      analysis of one experiment from per-visitor aggregates of the event log

Everything here runs on NumPy and SciPy only, so the serving path can import it. Formulas and their
sources are in docs/experiments.md.
"""

SIMULATED_LABEL = "Simulated data"
ILLUSTRATIVE_LABEL = "Illustrative only: far too little traffic"
