"""Shared quadrature grids for integration in the frequency domain."""

from operator import index

import numpy as np
from scipy.special import roots_legendre


def gauss_legendre_grid(edges, order):
    """Return nodes and weights in panel order for the given interval edges."""
    if len(edges) < 2:
        raise ValueError('Gauss–Legendre quadrature requires at least one panel')

    roots, weights = roots_legendre(index(order))
    half_widths = np.diff(edges) / 2
    centers = edges[:-1] + half_widths
    nodes = centers[:, None] + half_widths[:, None] * roots
    panel_weights = half_widths[:, None] * weights
    return nodes.ravel(), panel_weights.ravel()


def integrate_gauss_legendre(edges, integrand, order=8):
    """Integrate a callable over consecutive panels."""
    nodes, weights = gauss_legendre_grid(edges, order)
    values = np.asarray(integrand(nodes))
    if values.shape != nodes.shape:
        raise ValueError('The integrand must return one value per quadrature node')
    return np.dot(weights, values)


def cumulative_gauss_legendre(edges, integrand, order=8):
    """Integrate a callable independently on each cell and accumulate the cells."""
    edges = np.asarray(edges, dtype=float)
    if edges.ndim != 1 or len(edges) < 2 or not np.all(np.diff(edges) > 0):
        raise ValueError('Cumulative Gauss–Legendre quadrature requires increasing 1-D edges')

    nodes, weights = gauss_legendre_grid(edges, order)
    values = np.asarray(integrand(nodes))
    if values.shape != nodes.shape:
        raise ValueError('The integrand must return one value per quadrature node')
    cell_integrals = (weights * values).reshape(len(edges) - 1, index(order)).sum(axis=1)
    result = np.zeros(edges.shape, dtype=cell_integrals.dtype)
    result[1:] = np.cumsum(cell_integrals)
    return result
