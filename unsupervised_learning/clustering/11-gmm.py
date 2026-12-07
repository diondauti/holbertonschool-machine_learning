#!/usr/bin/env python3
"""
GMM with scikit-learn.
"""
import sklearn.mixture


def gmm(X, k):
    """
    Calculates a GMM from a dataset.

    Args:
        X: numpy.ndarray of shape (n, d) containing the dataset, where
            n is the number of data points and d is the number of
            dimensions of each data point.
        k: The number of clusters.

    Returns:
        pi: numpy.ndarray of shape (k,) containing the cluster priors.
        m: numpy.ndarray of shape (k, d) containing the centroid means.
        S: numpy.ndarray of shape (k, d, d) containing the covariance
            matrices.
        clss: numpy.ndarray of shape (n,) containing the cluster
            indices for each data point.
        bic: numpy.ndarray of shape (kmax - kmin + 1) containing the
            BIC value for each cluster size tested.
    """
    model = sklearn.mixture.GaussianMixture(n_components=k).fit(X)

    pi = model.weights_
    m = model.means_
    S = model.covariances_
    clss = model.predict(X)
    bic = model.bic(X)

    return pi, m, S, clss, bic
