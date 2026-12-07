#!/usr/bin/env python3
"""
Agglomerative clustering with scipy.
"""
import scipy.cluster.hierarchy
import matplotlib.pyplot as plt


def agglomerative(X, dist):
    """
    Performs agglomerative clustering on a dataset with Ward linkage
    and displays the dendrogram with each cluster in a different color.

    Args:
        X: numpy.ndarray of shape (n, d) containing the dataset, where
            n is the number of data points and d is the number of
            dimensions of each data point.
        dist: The maximum cophenetic distance for all clusters.

    Returns:
        clss: numpy.ndarray of shape (n,) containing the cluster
            indices for each data point.
    """
    linkage = scipy.cluster.hierarchy.linkage(X, method='ward')
    clss = scipy.cluster.hierarchy.fcluster(
        linkage, t=dist, criterion='distance')
    scipy.cluster.hierarchy.dendrogram(linkage, color_threshold=dist)
    plt.show()

    return clss
