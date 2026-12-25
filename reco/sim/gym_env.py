"""A Gymnasium view of the simulator: one shopper, one episode. SIMULATED DATA.

`reco.sim.env.SlateEnv` is the simulator; it steps a whole batch of shoppers and does not import
gymnasium. This wrapper exposes a single shopper through the standard `gymnasium.Env` interface for
libraries that expect it (Stage 7). gymnasium is imported when this module is imported, which only
happens when the wrapper is asked for.

    observation   Dict(history: Box[int, H], candidates: Box[int, M])   item ids; -1 pads the history
    action        MultiDiscrete([M] * K): positions in `candidates`, no repeats
    reward        the slate's reward under the environment's RewardSpec
    terminated    the shopper ran out of patience
    truncated     the horizon was reached
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np

from reco.sim.env import SlateEnv


class GymSlateEnv(gym.Env):
    metadata = {"render_modes": [], "simulated": True}

    def __init__(self, env: SlateEnv) -> None:
        if env.n_users != 1:
            raise ValueError("GymSlateEnv wraps a SlateEnv with n_users=1")
        self.env = env
        n = env.world.n_items
        h = env.world.hist_items.shape[1]
        self.observation_space = gym.spaces.Dict(
            {
                "history": gym.spaces.Box(-1, n - 1, shape=(h,), dtype=np.int64),
                "candidates": gym.spaces.Box(0, n - 1, shape=(env.n_candidates,), dtype=np.int64),
            }
        )
        self.action_space = gym.spaces.MultiDiscrete([env.n_candidates] * env.slate_size)

    @staticmethod
    def _obs(obs: dict[str, Any]) -> dict[str, np.ndarray]:
        return {
            "history": obs["history"][0].astype(np.int64),
            "candidates": obs["candidates"][0].astype(np.int64),
        }

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        obs = self.env.reset(seed=seed)
        return self._obs(obs), {"simulated": True}

    def step(self, action):
        action = np.asarray(action, dtype=np.int64)
        if len(set(action.tolist())) != len(action):
            raise ValueError("a slate may not repeat a candidate")
        cand = self.env.observe()["candidates"]
        obs, reward, terminated, truncated, info = self.env.step(cand[:, action])
        extra = {key: value[0] for key, value in info.items()}
        extra["simulated"] = True
        return self._obs(obs), float(reward[0]), bool(terminated[0]), bool(truncated[0]), extra
