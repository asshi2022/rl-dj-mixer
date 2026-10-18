from stable_baselines3 import PPO
from rl_dj.env import DJEnv

def train(trackA, trackB):

    env = DJEnv(trackA, trackB)

    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        device="cpu"
    )

    model.learn(total_timesteps=50_000)

    return model