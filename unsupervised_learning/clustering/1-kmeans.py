#!/usr/bin/env python3
"""
K-means clustering.
"""
import numpy as np


def kmeans(X, k, iterations=1000):
    """
    Performs K-means on a dataset.

    Centroids are initialized with a multivariate uniform distribution
    along each dimension of the dataset. Clusters that end up empty
    during an update step are reinitialized the same way.

    Args:
        X: numpy.ndarray of shape (n, d) containing the dataset, where
            n is the number of data points and d is the number of
            dimensions of each data point.
        k: Positive integer containing the number of clusters.
        iterations: Positive integer containing the maximum number of
            iterations that should be performed.

    Returns:
        C: numpy.ndarray of shape (k, d) containing the centroid means
            for each cluster.
        clss: numpy.ndarray of shape (n,) containing the index of the
            cluster in C that each data point belongs to.
        Or None, None on failure.
    """
    if not isinstance(X, np.ndarray) or X.ndim != 2:
        return None, None
    if not isinstance(k, int) or k <= 0:
        return None, None
    if not isinstance(iterations, int) or iterations <= 0:
        return None, None

    n, d = X.shape
    low = X.min(axis=0)
    high = X.max(axis=0)
    C = np.random.uniform(low, high, size=(k, d))

    for _ in range(iterations):
        C_prev = np.copy(C)
        distances = np.linalg.norm(X[:, np.newaxis] - C, axis=-1)
        clss = np.argmin(distances, axis=-1)

        for j in range(k):
            if X[clss == j].size == 0:
                C[j] = np.random.uniform(low, high, size=(1, d))
            else:
                C[j] = X[clss == j].mean(axis=0)

        if np.array_equal(C, C_prev):
            break

    distances = np.linalg.norm(X[:, np.newaxis] - C, axis=-1)
    clss = np.argmin(distances, axis=-1)

    return C, clss
