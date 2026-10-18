import gymnasium as gym

ACTION_SPACE = gym.spaces.MultiDiscrete([
    3,  # cut offset
    5,  # crossfade
    3,  # tempo
    3,  # EQ
    3,  # beat align
])