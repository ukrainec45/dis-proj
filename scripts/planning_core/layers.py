"""Sampling of dimensionless navigation layers along graph segments."""
import numpy as np


def sample_layer(layer, start, end, n=5):
    """Average layer values at evenly spaced sample points in grid coordinates."""
    values = []
    for t in np.linspace(0.0, 1.0, n):
        x = int(start[0] + t * (end[0] - start[0]))
        y = int(start[1] + t * (end[1] - start[1]))
        values.append(layer[y, x])
    return float(np.mean(values))
