from rl.state_builder import build_states
from rl.agent import train

def run_rl(candidates):

    states = build_states(candidates)

    model = train(states)

    return model