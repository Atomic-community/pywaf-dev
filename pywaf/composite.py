"""Composite atomic families built from convolutions of canonical kernels."""

import numpy as np

from .polynomial import ft_up
from .trigonometric import ft_scupa, ft_tupa
from ._series import cosine_series, hermitian_series


def ft_ftr(t, N=2, nprod=10):
    """Fourier transform of up * tup_{1/N} * ... * tup_{(N-1)/N}."""
    if N < 1:
        raise ValueError('N must be >= 1')
    t = np.atleast_1d(np.asarray(t, dtype=float))
    result = ft_up(t, nprod)
    for n in range(1, N):
        result *= ft_tupa(t, n/N, nprod)
    return result


def ftr(x, N=2, nsum=100, nprod=10, *, derivative=0):
    """Evaluate complex-valued ``ftr_{N-1}`` or one of its derivatives."""
    if N < 1:
        raise ValueError('N must be >= 1')
    return hermitian_series(
        x, lambda t, depth: ft_ftr(t, N, depth), N,
        derivative=derivative, nsum=nsum, nprod=nprod,
    )


def ftr_deriv(x, N=2, nsum=100, nprod=10):
    """Evaluate the first derivative of ``ftr_{N-1}``."""
    return ftr(x, N, nsum, nprod, derivative=1)


def ft_fsc(t, N=2, nprod=10):
    """Fourier transform of up * scup_{1/N} * ... * scup_{(N-1)/N}."""
    if N < 1:
        raise ValueError('N must be >= 1')
    t = np.atleast_1d(np.asarray(t, dtype=float))
    result = ft_up(t, nprod)
    for n in range(1, N):
        result *= ft_scupa(t, n/N, nprod)
    return result


def fsc(x, N=2, nsum=100, nprod=10, *, derivative=0):
    """Evaluate ``fsc_{N-1}`` or one of its derivatives."""
    if N < 1:
        raise ValueError('N must be >= 1')
    return cosine_series(
        x, lambda t, depth: ft_fsc(t, N, depth), 2*N-1,
        derivative=derivative, nsum=nsum, nprod=nprod,
    )


def fsc_deriv(x, N=2, nsum=100, nprod=10):
    """Evaluate the first derivative of ``fsc_{N-1}``."""
    return fsc(x, N, nsum, nprod, derivative=1)
