"""Trigonometric atomic families tup_a, scup_a and g_{kappa,h}."""

import numpy as np

from ._series import cosine_series, hermitian_series

def _restore_spectrum(values, points):
    result = np.asarray(values).reshape(points.shape)
    return result.item() if points.ndim == 0 else result


def ft_tupa(t, a=0.5, nprod=10):
    """Fourier transform of ``tup_a``."""
    if not np.isfinite(a) or (a > 0 and float(a).is_integer()):
        raise ValueError('a must be finite and avoid positive integer zeros of sinc(a)')
    if nprod < 1:
        raise ValueError('nprod must be greater than 0')
    points = np.asarray(t, dtype=float)
    t = points.reshape(-1)
    powers = np.power.outer(2, np.linspace(1, nprod, nprod))
    shifted = a-np.divide.outer(t/np.pi, powers)
    return _restore_spectrum(np.prod(np.sinc(shifted)/np.sinc(a), axis=1), points)


def tupa(x, a=0.5, nsum=100, nprod=10, *, derivative=0):
    """Evaluate complex-valued ``tup_a`` or one of its derivatives."""
    return hermitian_series(
        x, lambda t, depth: ft_tupa(t, a, depth), 1,
        derivative=derivative, nsum=nsum, nprod=nprod,
    )


def tupa_deriv(x, a=0.5, nsum=100, nprod=10):
    """Evaluate the first derivative of ``tup_a``."""
    return tupa(x, a, nsum, nprod, derivative=1)


def ft_scupa(t, a=0.5, nprod=10):
    """Fourier transform of ``scup_a = tup_a * tup_a(-.)``."""
    return ft_tupa(t, a, nprod)*ft_tupa(-np.asarray(t), a, nprod)


def scupa(x, a=0.5, nsum=100, nprod=10, *, derivative=0):
    """Evaluate ``scup_a`` or one of its derivatives on [-2, 2]."""
    return cosine_series(
        x, lambda t, depth: ft_scupa(t, a, depth), 2,
        derivative=derivative, nsum=nsum, nprod=nprod,
    )


def scupa_deriv(x, a=0.5, nsum=100, nprod=10):
    """Evaluate the first derivative of ``scup_a``."""
    return scupa(x, a, nsum, nprod, derivative=1)


def ft_gkh(t, kappa=3.0, h=1.0, nprod=10):
    """Fourier transform of ``g_{kappa,h}`` with support [-h, h]."""
    if nprod < 1:
        raise ValueError('nprod must be greater than 0')
    if kappa <= 0:
        raise ValueError('kappa must be greater than 0')
    if h <= 0:
        raise ValueError('h must be greater than 0')
    t = np.atleast_1d(np.asarray(t, dtype=float))
    argument = 2*kappa*h/3
    cosine = np.cos(argument)
    denominator = 2*np.sin(argument/2)**2
    if abs(denominator) < np.finfo(float).eps * max(1.0, abs(cosine)):
        raise ValueError('1-cos(2*kappa*h/3) is too small')
    result = np.ones_like(t)
    half_argument = kappa*h/3
    normalizer = np.sinc(half_argument/np.pi)**2
    for j in range(1, nprod+1):
        frequency = t*h*3.0**(-j)
        result *= (np.sinc((half_argument+frequency)/np.pi)
                   * np.sinc((half_argument-frequency)/np.pi)/normalizer)
    return result


def gkh(x, kappa=3.0, h=1.0, nsum=100, nprod=10, *, derivative=0):
    """Evaluate ``g_{kappa,h}`` or one of its derivatives."""
    if kappa <= 0:
        raise ValueError('kappa must be greater than 0')
    if h <= 0:
        raise ValueError('h must be greater than 0')
    return cosine_series(
        x, lambda t, depth: ft_gkh(t, kappa, h, depth), h,
        derivative=derivative, nsum=nsum, nprod=nprod,
    )


def gkh_deriv(x, kappa=3.0, h=1.0, nsum=100, nprod=10):
    """Evaluate the first derivative of ``g_{kappa,h}``."""
    return gkh(x, kappa, h, nsum, nprod, derivative=1)
