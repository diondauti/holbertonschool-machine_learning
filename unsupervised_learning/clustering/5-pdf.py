#!/usr/bin/env python3
"""
Gaussian probability density function.
"""
import numpy as np


def pdf(X, m, S):
    """
    Calculates the probability density function of a Gaussian
    distribution.

    Args:
        X: numpy.ndarray of shape (n, d) containing the data points
            whose PDF should be evaluated.
        m: numpy.ndarray of shape (d,) containing the mean of the
            distribution.
        S: numpy.ndarray of shape (d, d) containing the covariance of
            the distribution.

    Returns:
        P: numpy.ndarray of shape (n,) containing the PDF values for
            each data point, with a minimum value of 1e-300, or None
            on failure.
    """
    if not isinstance(X, np.ndarray) or X.ndim != 2:
        return None
    if not isinstance(m, np.ndarray) or m.ndim != 1:
        return None
    if not isinstance(S, np.ndarray) or S.ndim != 2:
        return None
    d = X.shape[1]
    if m.shape[0] != d or S.shape[0] != d or S.shape[1] != d:
        return None

    det = np.linalg.det(S)
    inv = np.linalg.inv(S)
    deviation = X - m
    exponent = -0.5 * np.sum(deviation @ inv * deviation, axis=1)
    norm = np.sqrt(((2 * np.pi) ** d) * det)
    P = np.exp(exponent) / norm

    return np.maximum(P, 1e-300)
