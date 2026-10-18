import numpy as np

def cosine(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8)

def compute_reward(A, B):

    beat = cosine(A["onset"], B["onset"])
    harmony = cosine(A["chroma"], B["chroma"])

    energy = 1 - abs(A["rms"] - B["rms"])

    smoothness = 1 - abs(
        A["spectral_centroid"] - B["spectral_centroid"]
    )

    reward = (
        2.5 * harmony +
        2.0 * beat +
        1.5 * energy +
        1.0 * smoothness
    )

    # drop bonus (очень важно)
    if A["rms"] < B["rms"] and B["onset"] > 0.6:
        reward += 1.5

    return reward