import gymnasium as gym
import numpy as np
from rl_dj.reward import compute_reward

class DJEnv(gym.Env):

    def __init__(self, trackA, trackB):
        super().__init__()

        self.A = trackA
        self.B = trackB

        self.step_idx = 0

        self.action_space = gym.spaces.MultiDiscrete([3,5,3,3,3])

        self.observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(10,),
            dtype=np.float32
        )

    def reset(self, seed=None, options=None):
        self.step_idx = 0
        return self._obs(), {}

    def _obs(self):

        a = self.A[self.step_idx]
        b = self.B[self.step_idx]

        return np.array([
            a["rms"], b["rms"],
            a["onset"], b["onset"],
            a["spectral_centroid"], b["spectral_centroid"],
            *a["chroma"][:2],
            *b["chroma"][:2]
        ], dtype=np.float32)

    def step(self, action):

        prev = (self.A[self.step_idx], self.B[self.step_idx])

        self.step_idx += 1
        done = self.step_idx >= len(self.A) - 2

        curr = (self.A[self.step_idx], self.B[self.step_idx])

        reward = compute_reward(prev[0], curr[1])

        return self._obs(), reward, done, False, {}