#!/usr/bin/env python3
"""
Optimum number of clusters by variance.
"""
import numpy as np
kmeans = __import__('1-kmeans').kmeans
variance = __import__('2-variance').variance


def optimum_k(X, kmin=1, kmax=None, iterations=1000):
    """
    Tests for the optimum number of clusters by variance.

    Args:
        X: numpy.ndarray of shape (n, d) containing the data set, where
            n is the number of data points and d is the number of
            dimensions of each data point.
        kmin: Positive integer containing the minimum number of
            clusters to check for (inclusive).
        kmax: Positive integer containing the maximum number of
            clusters to check for (inclusive). Defaults to the number
            of data points when not given.
        iterations: Positive integer containing the maximum number of
            iterations for K-means.

    Returns:
        results: List containing the outputs of K-means for each
            cluster size.
        d_vars: List containing the difference in variance from the
            smallest cluster size for each cluster size.
        Or None, None on failure.
    """
    if not isinstance(X, np.ndarray) or X.ndim != 2:
        return None, None
    if not isinstance(kmin, int) or kmin <= 0:
        return None, None
    if kmax is None:
        kmax = X.shape[0]
    if not isinstance(kmax, int) or kmax <= 0:
        return None, None
    if kmax <= kmin:
        return None, None
    if not isinstance(iterations, int) or iterations <= 0:
        return None, None

    results = []
    d_vars = []
    for k in range(kmin, kmax + 1):
        C, clss = kmeans(X, k, iterations)
        results.append((C, clss))
        if k == kmin:
            min_var = variance(X, C)
        d_vars.append(min_var - variance(X, C))

    return results, d_vars
