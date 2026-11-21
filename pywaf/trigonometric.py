"""Trigonometric atomic families tup_a, scup_a and g_{kappa,h}."""

import numpy as np

from ._series import cosine_series, hermitian_series


def ft_tupa(t, a=0.5, nprod=10):
    """Fourier transform of ``tup_a``."""
    if nprod < 1:
        raise ValueError('nprod must be greater than 0')
    t = np.atleast_1d(np.asarray(t, dtype=float))
    powers = np.power.outer(2, np.linspace(1, nprod, nprod))
    shifted = a-np.divide.outer(t/np.pi, powers)
    return np.prod(np.sinc(shifted)/np.sinc(a), axis=1)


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
    denominator = 1-cosine
    if abs(denominator) < 1e-15:
        raise ValueError('1-cos(2*kappa*h/3) is too small')
    normalization = kappa**2/denominator
    ratio_limit = h*np.sin(argument)/(3*kappa)
    result = np.ones_like(t)
    for j in range(1, nprod+1):
        scale = 3.0**(-j)
        numerator = np.cos(2*t*h*scale)-cosine
        denominator = kappa**2-t**2*9.0**(1-j)
        singular = np.abs(denominator) < 1e-14
        ratio = np.empty_like(t)
        ratio[~singular] = numerator[~singular]/denominator[~singular]
        ratio[singular] = ratio_limit
        result *= normalization*ratio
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
