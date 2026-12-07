#!/usr/bin/env python3
"""
K-means centroid initialization.
"""
import numpy as np


def initialize(X, k):
    """
    Initializes the cluster centroids of K-means.

    Each centroid is drawn at random, evenly spread between the
    minimum and the maximum value of the dataset along every dimension.

    Args:
        X: numpy.ndarray of shape (n, d) containing the dataset, where
            n is the number of data points and d is the number of
            dimensions of each data point.
        k: Positive integer containing the number of clusters.

    Returns:
        centroids: numpy.ndarray of shape (k, d) containing the
            initialized centroid of each cluster, or None on failure.
    """
    if not isinstance(X, np.ndarray) or X.ndim != 2:
        return None
    if not isinstance(k, int) or k <= 0:
        return None

    d = X.shape[1]
    low = X.min(axis=0)
    high = X.max(axis=0)
    centroids = np.random.uniform(low, high, size=(k, d))

    return centroids
