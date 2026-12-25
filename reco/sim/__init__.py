"""The simulator: a ground-truth shopper model that policies never see.

SIMULATED DATA. Everything produced by this package (logs, policy values, regret curves) comes from
a model of shoppers, not from shoppers. The model is seeded by the real catalog and real histories
(see `reco.sim.world`), and its behavioural parameters are assumptions that are listed there.
"""

SIMULATED_LABEL = "Simulated data"
