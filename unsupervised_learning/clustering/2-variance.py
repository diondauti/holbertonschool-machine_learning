#!/usr/bin/env python3
"""
Intra-cluster variance.
"""
import numpy as np


def variance(X, C):
    """
    Calculates the total intra-cluster variance for a data set.

    The variance is the sum of the squared distances from each data
    point to the centroid of the cluster it belongs to (its closest
    centroid).

    Args:
        X: numpy.ndarray of shape (n, d) containing the data set, where
            n is the number of data points and d is the number of
            dimensions of each data point.
        C: numpy.ndarray of shape (k, d) containing the centroid means
            for each cluster.

    Returns:
        var: The total variance, or None on failure.
    """
    if not isinstance(X, np.ndarray) or X.ndim != 2:
        return None
    if not isinstance(C, np.ndarray) or C.ndim != 2:
        return None
    if X.shape[1] != C.shape[1]:
        return None

    distances = np.linalg.norm(X[:, np.newaxis] - C, axis=-1)
    min_distances = distances.min(axis=-1)
    var = np.sum(min_distances ** 2)

    return var
