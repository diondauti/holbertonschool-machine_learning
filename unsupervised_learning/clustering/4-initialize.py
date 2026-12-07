#!/usr/bin/env python3
"""
GMM initialization.
"""
import numpy as np
kmeans = __import__('1-kmeans').kmeans


def initialize(X, k):
    """
    Initializes variables for a Gaussian Mixture Model.

    Args:
        X: numpy.ndarray of shape (n, d) containing the data set, where
            n is the number of data points and d is the number of
            dimensions of each data point.
        k: Positive integer containing the number of clusters.

    Returns:
        pi: numpy.ndarray of shape (k,) containing the priors for each
            cluster, initialized evenly.
        m: numpy.ndarray of shape (k, d) containing the centroid means
            for each cluster, initialized with K-means.
        S: numpy.ndarray of shape (k, d, d) containing the covariance
            matrices for each cluster, initialized as identity matrices.
        Or None, None, None on failure.
    """
    if not isinstance(X, np.ndarray) or X.ndim != 2:
        return None, None, None
    if not isinstance(k, int) or k <= 0:
        return None, None, None

    d = X.shape[1]
    pi = np.full((k,), 1 / k)
    m, _ = kmeans(X, k)
    S = np.tile(np.identity(d), (k, 1, 1))

    return pi, m, S
