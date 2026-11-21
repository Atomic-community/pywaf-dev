"""Shared Fourier-series evaluation for atomic families."""

from operator import index

import numpy as np


def _parameters(derivative, nsum, nprod):
    derivative, nsum, nprod = index(derivative), index(nsum), index(nprod)
    if derivative < 0:
        raise ValueError('derivative must be a nonnegative integer')
    if nsum < 1:
        raise ValueError('nsum must be greater than 0')
    if nprod < 1:
        raise ValueError('nprod must be greater than 0')
    return derivative, nsum, nprod


def _restore(values, points):
    result = values.reshape(points.shape)
    return result.item() if points.ndim == 0 else result


def cosine_series(x, spectrum, radius, *, derivative=0, nsum=100, nprod=10):
    """Evaluate a real even family with a unit-area Fourier transform."""
    derivative, nsum, nprod = _parameters(derivative, nsum, nprod)
    points = np.asarray(x, dtype=float)
    coordinates = points.reshape(-1)
    scale = 1.0/radius
    indices = np.arange(1, nsum+1, dtype=float)
    coefficients = spectrum(scale*np.pi*indices, nprod)
    angles = np.pi*scale*np.multiply.outer(coordinates, indices)
    if derivative == 0:
        values = scale*(0.5+np.sum(coefficients*np.cos(angles), axis=1))
    else:
        factor = scale**(derivative+1)*np.pi**derivative
        values = factor*np.sum(
            indices**derivative*coefficients*np.cos(angles+derivative*np.pi/2), axis=1,
        )
    values = np.where(np.abs(coordinates) <= radius, values, 0.0)
    return _restore(values, points)


def hermitian_series(x, spectrum, radius, *, derivative=0, nsum=100, nprod=10):
    """Evaluate f(-x)=conj(f(x)) from its real, generally non-even spectrum."""
    derivative, nsum, nprod = _parameters(derivative, nsum, nprod)
    points = np.asarray(x, dtype=float)
    coordinates = points.reshape(-1)
    scale = 1.0/radius
    indices = np.arange(1, nsum+1, dtype=float)
    frequencies = scale*np.pi*indices
    positive = spectrum(frequencies, nprod)
    negative = spectrum(-frequencies, nprod)
    angles = np.multiply.outer(coordinates, frequencies)
    if derivative == 0:
        cosine = (positive+negative)/2
        sine = (positive-negative)/2
        real = 0.5+np.sum(cosine*np.cos(angles), axis=1)
        imaginary = np.sum(sine*np.sin(angles), axis=1)
        values = scale*(real+1j*imaginary)
    else:
        plus = (1j*frequencies)**derivative*positive*np.exp(1j*angles)
        minus = (-1j*frequencies)**derivative*negative*np.exp(-1j*angles)
        values = scale*np.sum(plus+minus, axis=1)/2
    values = np.where(np.abs(coordinates) <= radius, values, 0.0+0.0j)
    return _restore(values, points)
