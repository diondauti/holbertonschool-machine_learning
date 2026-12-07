#!/usr/bin/env python3
"""
Best number of clusters for a GMM by Bayesian Information Criterion.
"""
import numpy as np
expectation_maximization = __import__('8-EM').expectation_maximization


def BIC(X, kmin=1, kmax=None, iterations=1000, tol=1e-5, verbose=False):
    """
    Finds the best number of clusters for a GMM using the Bayesian
    Information Criterion.

    Args:
        X: numpy.ndarray of shape (n, d) containing the data set, where
            n is the number of data points and d is the number of
            dimensions of each data point.
        kmin: Positive integer containing the minimum number of
            clusters to check for (inclusive).
        kmax: Positive integer containing the maximum number of
            clusters to check for (inclusive). Defaults to the maximum
            number of clusters possible.
        iterations: Positive integer containing the maximum number of
            iterations for the EM algorithm.
        tol: Non-negative float containing the tolerance for the EM
            algorithm.
        verbose: Boolean that determines if the EM algorithm should
            print information to the standard output.

    Returns:
        best_k: The best value for k based on its BIC.
        best_result: Tuple containing pi, m, S for the best number of
            clusters.
        l: numpy.ndarray of shape (kmax - kmin + 1) containing the log
            likelihood for each cluster size tested.
        b: numpy.ndarray of shape (kmax - kmin + 1) containing the BIC
            value for each cluster size tested.
        Or None, None, None, None on failure.
    """
    if not isinstance(X, np.ndarray) or X.ndim != 2:
        return None, None, None, None
    n, d = X.shape
    if not isinstance(kmin, int) or kmin <= 0 or kmin >= n:
        return None, None, None, None
    if kmax is None:
        kmax = n
    if not isinstance(kmax, int) or kmax <= 0 or kmax > n:
        return None, None, None, None
    if kmax <= kmin:
        return None, None, None, None
    if not isinstance(iterations, int) or iterations <= 0:
        return None, None, None, None
    if not isinstance(tol, float) or tol < 0:
        return None, None, None, None
    if not isinstance(verbose, bool):
        return None, None, None, None

    likelihoods = np.zeros((kmax - kmin + 1,))
    bics = np.zeros((kmax - kmin + 1,))
    results = []

    for k in range(kmin, kmax + 1):
        pi, m, S, _, lkhd = expectation_maximization(
            X, k, iterations, tol, verbose)
        results.append((pi, m, S))
        p = k * d + k * d * (d + 1) / 2 + k - 1
        likelihoods[k - kmin] = lkhd
        bics[k - kmin] = p * np.log(n) - 2 * lkhd

    best = np.argmin(bics)
    best_k = kmin + best
    best_result = results[best]

    return best_k, best_result, likelihoods, bics
