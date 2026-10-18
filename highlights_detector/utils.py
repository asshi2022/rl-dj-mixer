import numpy as np


def normalize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values)

    minimum = values.min()
    maximum = values.max()

    if minimum == maximum:
        return np.zeros_like(values)

    return (values - minimum) / (maximum - minimum)
