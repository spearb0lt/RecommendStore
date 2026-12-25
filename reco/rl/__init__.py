"""Reinforcement learning and reward presets (PLAN.md section 8, Stage 7).

SIMULATED DATA. Every policy in this package that is trained on `reco.sim` logs, and every value
measured in the simulator, describes modelled shoppers. Results carry `simulated: True` and the Lab
documents carry the "Simulated data" badge. The one exception is the RetailRocket benchmark
(`reco.rl.benchmark`), which is real logged data and is labelled as such.

    policy_gradient   R1  off-policy policy gradient for a softmax policy: IPS, self-normalised, doubly
                          robust and the Top-K correction (NumPy)
    rewards           the reward presets of PLAN.md section 8.3 as functions of a logged interaction
    sessions          session logs from the simulator: interaction sequences and transitions
    sqn               R2  GRU or SASRec backbone with a supervised head and a Q-head: SQN and SAC (torch)
    sqn_job, jobs     R2  the training worker (torch) and the torch-free side that starts it and loads
                          the exported models
    preset_eval       R2  what each preset's lists look like: accuracy by outcome, coverage, diversity, price
    benchmark         R2  the RetailRocket comparison against a tuned GRU4Rec (real data)
    qmodels           R3  a small MLP with hand-written gradients, and the policies built on it (NumPy)
    offline           R3  behaviour cloning, double DQN, discrete CQL, discrete BCQ, fitted Q evaluation (NumPy)
    seq_ope           R3  per-decision importance sampling and the sequential doubly robust estimator
    worlds            the fitted world restricted to its most popular items, for laptop-scale runs
    experiments       the runs behind every reported number, over seeds and simulator variants
    report            the Lab documents `presets` and `rl`
    cli               `reco rl ...`

Only `sqn` and `sqn_job` need PyTorch. They are imported lazily, so `import reco.rl` and everything
used at serving time work without torch.

Rule (PLAN.md section 8.4): a policy is never evaluated by the model that trained it. The value of a
policy is its Monte Carlo return in the simulator; estimates from logs come from separately fitted
models on held-out logs and are shown next to that truth.
"""

from reco.sim import SIMULATED_LABEL

__all__ = ["SIMULATED_LABEL"]
