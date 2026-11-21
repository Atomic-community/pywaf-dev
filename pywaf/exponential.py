"""Exponential atomic families eup_a and hup_a.

The canonical constructions are the infinite sinh-product for ``eup_a`` and
``hup_a(x) = (eup_a * eup_a(-.))(x)``. Both families have unit area; their
supports are [-1, 1] and [-2, 2], respectively.
"""

import numpy as np

from ._series import cosine_series, hermitian_series

def _restore_spectrum(values, points):
    result = np.asarray(values).reshape(points.shape)
    return result.item() if points.ndim == 0 else result


def _shc(z):
    """Return sinh(z)/z with the removable value one at zero."""
    z = np.asarray(z)
    out = np.ones_like(z, dtype=complex if np.iscomplexobj(z) else float)
    mask = z != 0
    out[mask] = np.sinh(z[mask])/z[mask]
    return out


def ft_eupa(t, a=2.0, nprod=10):
    """Fourier transform of ``eup_a``."""
    if not np.isfinite(a) or a <= 1:
        raise ValueError('a must be finite and greater than one')
    if nprod < 1:
        raise ValueError('nprod must be greater than 0')
    points = np.asarray(t, dtype=float)
    t = points.reshape(-1)
    log_scale = np.log(a)/2
    normalization = _shc(log_scale)
    powers = np.power.outer(2, np.linspace(1, nprod, nprod))
    arguments = log_scale-1j*np.divide.outer(t, powers)
    return _restore_spectrum(np.prod(_shc(arguments)/normalization, axis=1), points)


def eupa(x, a=2.0, nsum=100, nprod=10, *, derivative=0):
    """Evaluate ``eup_a`` or one of its derivatives."""
    if not np.isfinite(a) or a <= 1:
        raise ValueError('a must be finite and greater than one')
    return hermitian_series(
        x, lambda t, depth: ft_eupa(t, a, depth), 1,
        derivative=derivative, nsum=nsum, nprod=nprod,
    )


def eupa_deriv(x, a=2.0, nsum=100, nprod=10):
    """Evaluate the first derivative of ``eup_a``."""
    return eupa(x, a, nsum, nprod, derivative=1)


def ft_hupa(t, a=2.0, nprod=10):
    """Fourier transform of ``hup_a``."""
    if not np.isfinite(a) or a <= 1:
        raise ValueError('a must be finite and greater than one')
    return np.abs(ft_eupa(t, a, nprod))**2


def hupa(x, a=2.0, nsum=100, nprod=10, *, derivative=0):
    """Evaluate ``hup_a`` or one of its derivatives."""
    if not np.isfinite(a) or a <= 1:
        raise ValueError('a must be finite and greater than one')
    return cosine_series(
        x, lambda t, depth: ft_hupa(t, a, depth), 2,
        derivative=derivative, nsum=nsum, nprod=nprod,
    )


def hupa_deriv(x, a=2.0, nsum=100, nprod=10):
    """Evaluate the first derivative of ``hup_a``."""
    return hupa(x, a, nsum, nprod, derivative=1)
