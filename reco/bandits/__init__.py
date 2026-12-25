"""Bandits B1 to B5 of PLAN.md section 8.2. NumPy only.

    arms.py              B1  Bernoulli Thompson sampling, UCB1, epsilon-greedy; epsilon-greedy and softmax
                             logging policies over a ranker (built on the exploration layer)
    linear.py            B2  LinUCB and linear Thompson sampling over a candidate pool
                         B3  the same Bayesian linear head on frozen embedding features (neural-linear)
    policy_selection.py  B4  Thompson sampling or Exp3 over whole recommender policies (uses live.py)
    live.py              B4  the storage-agnostic version for the live site
    bundle.py            B5  a discount level per bundle impression
    experiments.py       regret curves in the simulator, over seeds, with intervals

Everything learned or measured here comes from the simulator and is labelled as simulated.
"""
