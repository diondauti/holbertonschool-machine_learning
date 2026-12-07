#!/usr/bin/env python3
"""
Expectation step of the EM algorithm for a GMM.
"""
import numpy as np
pdf = __import__('5-pdf').pdf


def expectation(X, pi, m, S):
    """
    Calculates the expectation step in the EM algorithm for a GMM.

    Args:
        X: numpy.ndarray of shape (n, d) containing the data set, where
            n is the number of data points and d is the number of
            dimensions of each data point.
        pi: numpy.ndarray of shape (k,) containing the priors for each
            cluster.
        m: numpy.ndarray of shape (k, d) containing the centroid means
            for each cluster.
        S: numpy.ndarray of shape (k, d, d) containing the covariance
            matrices for each cluster.

    Returns:
        g: numpy.ndarray of shape (k, n) containing the posterior
            probabilities for each data point in each cluster.
        l: The total log likelihood.
        Or None, None on failure.
    """
    if not isinstance(X, np.ndarray) or X.ndim != 2:
        return None, None
    if not isinstance(pi, np.ndarray) or pi.ndim != 1:
        return None, None
    if not isinstance(m, np.ndarray) or m.ndim != 2:
        return None, None
    if not isinstance(S, np.ndarray) or S.ndim != 3:
        return None, None
    n, d = X.shape
    k = pi.shape[0]
    if m.shape[0] != k or m.shape[1] != d:
        return None, None
    if S.shape[0] != k or S.shape[1] != d or S.shape[2] != d:
        return None, None
    if not np.isclose(np.sum(pi), 1):
        return None, None

    g = np.zeros((k, n))
    for i in range(k):
        g[i] = pi[i] * pdf(X, m[i], S[i])

    total = np.sum(g, axis=0)
    log_likelihood = np.sum(np.log(total))
    g /= total

    return g, log_likelihood
