from rl.reward import compute_reward
from rl.actions import ACTIONS
import gymnasium as gym
import numpy as np

class MixEnv(gym.Env):

    def __init__(self, states):
        super().__init__()

        self.states = states
        self.idx = 0

        self.action_space = gym.spaces.Discrete(3)

        # flatten observation
        self.observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(8,),
            dtype=np.float32
        )

    def _obs(self):
        s = self.states[self.idx]

        return np.array([
            s["vocal_entrance"],
            s["drum_entrance"],
            s["beat_strength"],
            s["rms"],
            s["energy_growth"],
            s["silence_break"],
            s["vocal_gap"],
            s["rms_diff"]
        ], dtype=np.float32)

    def reset(self, seed=None, options=None):
        self.idx = 0
        return self._obs(), {}

    def step(self, action):

        prev = self.states[self.idx]

        # АГЕНТ ДОЛЖЕН ВЛИЯТЬ НА СЛЕДУЮЩИЙ STATE
        self.idx += action  # или трансформация

        self.idx = min(self.idx, len(self.states) - 1)

        curr = self.states[self.idx]

        done = self.idx >= len(self.states) - 2

        reward = compute_reward(prev, curr)

        return self._obs(), reward, done, False, {}