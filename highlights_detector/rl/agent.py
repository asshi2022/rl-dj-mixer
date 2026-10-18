from stable_baselines3 import PPO
from rl.env import MixEnv

def train(states):

    env = MixEnv(states)

    model = PPO(
        "MlpPolicy",
        env,
        verbose=1
    )

    model.learn(total_timesteps=10_000)

    return model