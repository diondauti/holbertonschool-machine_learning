#!/usr/bin/env python3
"""
Expectation maximization for a GMM.
"""
import numpy as np
initialize = __import__('4-initialize').initialize
expectation = __import__('6-expectation').expectation
maximization = __import__('7-maximization').maximization


def expectation_maximization(X, k, iterations=1000, tol=1e-5, verbose=False):
    """
    Performs the expectation maximization for a GMM.

    Args:
        X: numpy.ndarray of shape (n, d) containing the data set, where
            n is the number of data points and d is the number of
            dimensions of each data point.
        k: Positive integer containing the number of clusters.
        iterations: Positive integer containing the maximum number of
            iterations for the algorithm.
        tol: Non-negative float containing tolerance of the log
            likelihood, used to determine early stopping.
        verbose: Boolean that determines if information about the
            algorithm should be printed.

    Returns:
        pi: numpy.ndarray of shape (k,) containing the priors for each
            cluster.
        m: numpy.ndarray of shape (k, d) containing the centroid means
            for each cluster.
        S: numpy.ndarray of shape (k, d, d) containing the covariance
            matrices for each cluster.
        g: numpy.ndarray of shape (k, n) containing the probabilities
            for each data point in each cluster.
        l: The log likelihood of the model.
        Or None, None, None, None, None on failure.
    """
    if not isinstance(X, np.ndarray) or X.ndim != 2:
        return None, None, None, None, None
    if not isinstance(k, int) or k <= 0:
        return None, None, None, None, None
    if not isinstance(iterations, int) or iterations <= 0:
        return None, None, None, None, None
    if not isinstance(tol, float) or tol < 0:
        return None, None, None, None, None
    if not isinstance(verbose, bool):
        return None, None, None, None, None

    pi, m, S = initialize(X, k)
    g, lkhd = expectation(X, pi, m, S)

    for i in range(iterations):
        if verbose and i % 10 == 0:
            print("Log Likelihood after {} iterations: {}"
                  .format(i, lkhd.round(5)))
        pi, m, S = maximization(X, g)
        g, new_lkhd = expectation(X, pi, m, S)
        if abs(new_lkhd - lkhd) <= tol:
            lkhd = new_lkhd
            break
        lkhd = new_lkhd

    if verbose:
        print("Log Likelihood after {} iterations: {}"
              .format(i + 1, lkhd.round(5)))

    return pi, m, S, g, lkhd
