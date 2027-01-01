"""R4: a return-conditioned Decision Transformer on logged one-slot sessions. Needs PyTorch. SIMULATED DATA.

Chen, Lu, Rajeswaran, Lee, Grover, Laskin, Abbeel, Srinivas, Mordatch, "Decision Transformer:
Reinforcement Learning via Sequence Modeling", NeurIPS 2021 (arXiv 2106.01345). Sections 1 to 5.4 and
Algorithm 1 were read on 2027-01-01 (the appendix with the hyperparameters was not, so none of the
settings below is claimed to be the paper's).

From the paper:
- a session is the token sequence (R_1, s_1, a_1, R_2, s_2, a_2, ...), where R_t is the return-to-go,
  the undiscounted sum of the rewards from step t on (section 3, eq. 2);
- every kind of token has its own linear embedding followed by layer normalisation, and one learned
  embedding per time step is added to the three tokens of that step (section 3, "Architecture");
- a causally masked Transformer reads the sequence; the output at the position of s_t predicts a_t,
  with cross-entropy for discrete actions, averaged over steps. States and returns are not
  predicted (section 3, "Training");
- at test time a target return is given for the first step and each reward received is subtracted
  from it (section 3 and Algorithm 1);
- the baseline "%BC": behaviour cloning on the top X% of time steps, ordered by the return of their
  session (section 5.1). `top_sessions` selects that part of a log.

This project's adaptation, because an action here is not one of a fixed set: every request has its
own pool of M candidates, each described by a feature vector (`reco.rl.sessions.SESSION_FEATURES`).
- One small network encodes a candidate. The state token is made from the mean and the maximum of
  the pool's encodings (the order of the pool carries no information), the action token from the
  encoding of the candidate that was shown.
- The action is scored the same way: logit of candidate j = <W h_t, enc(x_tj)> + b(enc(x_tj)), where
  h_t is the Transformer's output at the state token.
- `conditioned=False` feeds a zero in place of every return token: the same network as a behaviour
  cloner that sees the session so far (the paper's Atari behaviour-cloning baseline is built this
  way), which separates what the return token adds from what the history adds.

A policy here depends on the session so far, not only on the current request, so it cannot be judged
by fitted Q evaluation on the request features. The importance-sampling estimators still apply: the
probability of each logged action is computed along the logged session (`DTPolicy.on_log`).

The learned policy keeps a uniform floor like every other policy in this package.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from reco.rl.qmodels import MIN_EPSILON
from reco.rl.sessions import Transitions


@dataclass(frozen=True)
class DTConfig:
    d: int = 64
    n_layers: int = 2
    n_heads: int = 2
    dropout: float = 0.1
    lr: float = 1e-3
    lr_final: float = 0.1  # the step size falls linearly to this share of `lr` after the warm-up
    warmup: int = 100
    weight_decay: float = 1e-4
    batch: int = 128  # sessions per step
    steps: int = 2000
    grad_clip: float = 1.0
    conditioned: bool = True
    seed: int = 0
    device: str = "cpu"


@dataclass
class Episodes:
    """A log as padded sessions. Steps after a session's end are zero and `row` is -1 there."""

    feats: np.ndarray  # [E, H, M, F] float32
    action: np.ndarray  # [E, H] int64
    reward: np.ndarray  # [E, H] float32
    rtg: np.ndarray  # [E, H] float32: undiscounted return from this step on
    length: np.ndarray  # [E] int64
    row: np.ndarray  # [E, H] int64: the row of the log

    def __len__(self) -> int:
        return len(self.length)

    @property
    def returns(self) -> np.ndarray:
        return self.rtg[:, 0].astype(np.float64)


def episodes_of(data: Transitions) -> Episodes:
    """Arrange a log by session and step. The width is the environment's horizon when the log
    records it, so that a model trained on short sessions can still be asked about a long one."""
    e = int(data.n_episodes)
    h = max(int(data.t.max()) + 1 if len(data) else 1, int(data.meta.get("horizon", 0)))
    _, m, f = data.feats.shape
    feats = np.zeros((e, h, m, f), dtype=np.float32)
    action = np.zeros((e, h), dtype=np.int64)
    reward = np.zeros((e, h), dtype=np.float32)
    row = np.full((e, h), -1, dtype=np.int64)
    feats[data.episode, data.t] = data.feats
    action[data.episode, data.t] = data.action
    reward[data.episode, data.t] = data.reward
    row[data.episode, data.t] = np.arange(len(data))
    length = (row >= 0).sum(axis=1)
    if not ((row >= 0) == (np.arange(h)[None, :] < length[:, None])).all():
        raise ValueError("a session in the log has a gap between its steps")
    rtg = np.cumsum(reward[:, ::-1], axis=1)[:, ::-1].copy()
    return Episodes(feats, action, reward, rtg, length.astype(np.int64), row)


def top_sessions(data: Transitions, share: float) -> Transitions:
    """The sessions with the highest returns that together hold `share` of the log's time steps
    (the data of the paper's %BC baseline). Ties at the cut go to the earlier session."""
    if not 0.0 < share <= 1.0:
        raise ValueError(f"share must be in (0, 1]; got {share}")
    returns = data.episode_returns()
    lengths = np.bincount(data.episode, minlength=data.n_episodes)
    order = np.argsort(-returns, kind="stable")
    taken = np.cumsum(lengths[order])
    n = int(np.searchsorted(taken, share * len(data), side="left")) + 1
    keep = np.zeros(data.n_episodes, dtype=bool)
    keep[order[: min(n, data.n_episodes)]] = True
    return data.take_episodes(keep)


class DecisionTransformer(nn.Module):
    def __init__(
        self,
        n_features: int,
        horizon: int,
        d: int = 64,
        n_layers: int = 2,
        n_heads: int = 2,
        dropout: float = 0.1,
        conditioned: bool = True,
    ) -> None:
        super().__init__()
        self.horizon, self.conditioned = int(horizon), bool(conditioned)
        self.candidate = nn.Sequential(nn.Linear(n_features, d), nn.ReLU(), nn.Linear(d, d))
        self.embed_state = nn.Linear(2 * d, d)
        self.embed_action = nn.Linear(d, d)
        self.embed_return = nn.Linear(1, d)
        self.embed_step = nn.Embedding(self.horizon, d)
        self.embed_ln = nn.LayerNorm(d)
        layer = nn.TransformerEncoderLayer(
            d, n_heads, 4 * d, dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.blocks = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.final_ln = nn.LayerNorm(d)
        self.query = nn.Linear(d, d)
        self.item_bias = nn.Linear(d, 1)
        self.drop = nn.Dropout(dropout)
        self.register_buffer("mean", torch.zeros(n_features))
        self.register_buffer("scale", torch.ones(n_features))
        self.register_buffer("return_scale", torch.ones(()))

    def forward(self, feats: torch.Tensor, action: torch.Tensor, rtg: torch.Tensor) -> torch.Tensor:
        """feats [B, T, M, F], action [B, T] (the last step's entry is not read by its own logits),
        rtg [B, T] in reward units. Returns logits [B, T, M]."""
        b, t, _, _ = feats.shape
        enc = self.candidate((feats - self.mean) / self.scale)  # [B, T, M, d]
        state = self.embed_state(torch.cat([enc.mean(dim=2), enc.amax(dim=2)], dim=-1))
        shown = torch.gather(enc, 2, action[:, :, None, None].expand(b, t, 1, enc.shape[-1]))[:, :, 0]
        act = self.embed_action(shown)
        ret = self.embed_return((rtg / self.return_scale)[:, :, None])
        if not self.conditioned:
            ret = torch.zeros_like(ret)
        step = self.embed_step(torch.arange(t, device=feats.device))[None, :, :]
        tokens = torch.stack([ret + step, state + step, act + step], dim=2).reshape(b, 3 * t, -1)
        tokens = self.drop(self.embed_ln(tokens))
        causal = torch.triu(torch.ones(3 * t, 3 * t, dtype=torch.bool, device=feats.device), diagonal=1)
        hidden = self.final_ln(self.blocks(tokens, mask=causal))
        h = hidden.reshape(b, t, 3, -1)[:, :, 1]  # the output at each state token
        return (
            torch.einsum("btd,btmd->btm", self.query(h), enc) / enc.shape[-1] ** 0.5
            + self.item_bias(enc)[..., 0]
        )


@dataclass
class DTModel:
    """A fitted network and what is needed to use it."""

    net: DecisionTransformer
    horizon: int
    device: str = "cpu"
    simulated: bool = True

    @torch.no_grad()
    def logits(self, feats: np.ndarray, action: np.ndarray, rtg: np.ndarray, batch: int = 4096) -> np.ndarray:
        """Logits [B, T, M] for padded sessions (`DecisionTransformer.forward` in batches, no dropout)."""
        self.net.eval()
        out = []
        for start in range(0, len(feats), batch):
            sl = slice(start, start + batch)
            out.append(
                self.net(
                    torch.as_tensor(feats[sl], dtype=torch.float32, device=self.device),
                    torch.as_tensor(action[sl], dtype=torch.long, device=self.device),
                    torch.as_tensor(rtg[sl], dtype=torch.float32, device=self.device),
                )
                .double()
                .cpu()
                .numpy()
            )
        return np.concatenate(out)


def fit_dt(data: Transitions, cfg: DTConfig | None = None) -> tuple[DTModel, dict[str, Any]]:
    """Train on a log. Returns the model and what the training saw."""
    cfg = cfg or DTConfig()
    t0 = time.time()
    ep = episodes_of(data)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    horizon = ep.feats.shape[1]
    net = DecisionTransformer(
        ep.feats.shape[3], horizon, cfg.d, cfg.n_layers, cfg.n_heads, cfg.dropout, cfg.conditioned
    )
    flat = data.feats.reshape(-1, data.feats.shape[2]).astype(np.float64)
    std = flat.std(axis=0)
    net.mean.copy_(torch.as_tensor(np.where(std > 1e-6, flat.mean(axis=0), 0.0), dtype=torch.float32))
    net.scale.copy_(torch.as_tensor(np.where(std > 1e-6, std, 1.0), dtype=torch.float32))
    top = float(np.abs(ep.returns).max()) if len(ep) else 0.0
    net.return_scale.fill_(top if top > 0 else 1.0)
    net.to(cfg.device)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    feats = torch.as_tensor(ep.feats, device=cfg.device)
    action = torch.as_tensor(ep.action, device=cfg.device)
    rtg = torch.as_tensor(ep.rtg, device=cfg.device)
    valid = torch.as_tensor(ep.row >= 0, device=cfg.device)
    losses: list[float] = []
    net.train()
    for step in range(cfg.steps):
        if step < cfg.warmup:
            lr = cfg.lr * (step + 1) / cfg.warmup
        else:
            lr = cfg.lr * (
                1.0 - (1.0 - cfg.lr_final) * (step - cfg.warmup) / max(cfg.steps - cfg.warmup - 1, 1)
            )
        for group in opt.param_groups:
            group["lr"] = lr
        idx = torch.as_tensor(rng.integers(0, len(ep), cfg.batch), device=cfg.device)
        logits = net(feats[idx], action[idx], rtg[idx])
        loss = F.cross_entropy(logits[valid[idx]], action[idx][valid[idx]])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), cfg.grad_clip)
        opt.step()
        losses.append(float(loss.detach()))
    net.eval()
    info = {
        "loss": float(np.mean(losses[-100:])) if losses else float("nan"),
        "first_loss": float(np.mean(losses[:20])) if losses else float("nan"),
        "steps": cfg.steps,
        "sessions": len(ep),
        "horizon": horizon,
        "return_scale": float(net.return_scale),
        "parameters": int(sum(p.numel() for p in net.parameters())),
        "conditioned": cfg.conditioned,
        "seconds": time.time() - t0,
    }
    return DTModel(net, horizon, cfg.device), info


class DTPolicy:
    """The model as a policy over the pool, asked for `target` return per session.

    It remembers the session: `probs` is called once per request with the features of the pool,
    `observe` with what was shown and what came back. `rollout` does both. `greedy=True` takes the
    most likely candidate instead of sampling; both keep a uniform floor of `epsilon`.
    """

    def __init__(
        self, model: DTModel, target: float, epsilon: float = 0.05, greedy: bool = False, name: str = "dt"
    ) -> None:
        if epsilon < MIN_EPSILON:
            raise ValueError(
                f"epsilon must be at least {MIN_EPSILON}; a deterministic policy is never served"
            )
        self.model, self.target, self.epsilon, self.greedy, self.name = (
            model,
            float(target),
            epsilon,
            greedy,
            name,
        )
        self.simulated = True
        self._feats: list[np.ndarray] = []
        self._actions: list[np.ndarray] = []
        self._rewards: list[np.ndarray] = []

    def begin(self) -> None:
        self._feats, self._actions, self._rewards = [], [], []

    def observe(self, action: np.ndarray, reward: np.ndarray, active: np.ndarray | None = None) -> None:
        if len(self._actions) != len(self._feats) - 1:
            raise RuntimeError("observe() must follow each call of probs()")
        self._actions.append(np.asarray(action, dtype=np.int64))
        self._rewards.append(np.asarray(reward, dtype=np.float32))

    def _mix(self, logits: np.ndarray) -> np.ndarray:
        m = logits.shape[-1]
        if self.greedy:
            p = np.zeros_like(logits)
            np.put_along_axis(p, np.argmax(logits, axis=-1)[..., None], 1.0, axis=-1)
        else:
            z = logits - logits.max(axis=-1, keepdims=True)
            p = np.exp(z)
            p /= p.sum(axis=-1, keepdims=True)
        return (1.0 - self.epsilon) * p + self.epsilon / m

    def probs(self, feats: np.ndarray, obs: dict[str, Any] | None = None) -> np.ndarray:
        if obs is None:
            raise ValueError("this policy depends on the session so far; use on_log() for a logged session")
        if int(obs["t"]) == 0:
            self.begin()
        if len(self._actions) != len(self._feats):
            raise RuntimeError("probs() was called twice without observe(): the session so far is unknown")
        if len(self._feats) >= self.model.horizon:
            raise ValueError(f"the model was trained on sessions of at most {self.model.horizon} requests")
        self._feats.append(np.asarray(feats, dtype=np.float32))
        b, t = len(feats), len(self._feats)
        x = np.stack(self._feats, axis=1)
        action = np.zeros((b, t), dtype=np.int64)
        rtg = np.full((b, t), self.target, dtype=np.float32)
        if t > 1:
            action[:, :-1] = np.stack(self._actions, axis=1)
            rtg[:, 1:] -= np.cumsum(np.stack(self._rewards, axis=1), axis=1)
        return self._mix(self.model.logits(x, action, rtg)[:, -1])

    def on_log(self, data: Transitions) -> np.ndarray:
        """This policy's probabilities for every request of a log, [n, M]: each logged session is
        replayed with its own actions and rewards, and the target is reduced by the logged rewards."""
        ep = episodes_of(data)
        if ep.feats.shape[1] > self.model.horizon:
            raise ValueError(f"the model was trained on sessions of at most {self.model.horizon} requests")
        before = np.cumsum(ep.reward, axis=1) - ep.reward
        p = self._mix(self.model.logits(ep.feats, ep.action, self.target - before))
        out = np.empty(data.feats.shape[:2], dtype=np.float64)
        ok = ep.row >= 0
        out[ep.row[ok]] = p[ok]
        return out
