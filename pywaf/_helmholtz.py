"""Causal Green operator for y'' + kappa²*y = rhs with zero left data."""

import numpy as np
from scipy.integrate import cumulative_simpson
from scipy.interpolate import CubicSpline

from ._quadrature import cumulative_gauss_legendre


def _phase(distance, kappa):
    phase = kappa*distance
    return np.cos(phase), distance*np.sinc(phase/np.pi)


def inverse_helmholtz(rhs, x, kappa, *, quadrature='simpson', quadrature_order=8):
    """Apply the Green operator using Simpson or cellwise Gauss–Legendre integration."""
    cosine, sine_over_kappa = _phase(x-x[0], kappa)
    if quadrature == 'gauss':
        if callable(rhs):
            evaluate = rhs
        else:
            spline = CubicSpline(x, rhs, extrapolate=False)
            evaluate = lambda z: np.nan_to_num(spline(z), nan=0.0)

        def cos_integral(nodes):
            values, _ = _phase(nodes-x[0], kappa)
            return evaluate(nodes)*values

        def sin_integral(nodes):
            _, values = _phase(nodes-x[0], kappa)
            return evaluate(nodes)*values

        cos_integral = cumulative_gauss_legendre(x, cos_integral, quadrature_order)
        sin_integral = cumulative_gauss_legendre(x, sin_integral, quadrature_order)
    elif quadrature == 'simpson':
        values = rhs(x) if callable(rhs) else rhs
        cos_integral = cumulative_simpson(values*cosine, x=x, initial=0.0)
        sin_integral = cumulative_simpson(values*sine_over_kappa, x=x, initial=0.0)
    else:
        raise ValueError("quadrature must be 'simpson' or 'gauss'")
    return sine_over_kappa*cos_integral-cosine*sin_integral


def inverse_helmholtz_cells(rhs, step, kappa):
    """Integrate constant forcing on each cell and return midpoint value and slope."""
    cosine, sine_over_kappa = _phase(step*np.arange(rhs.size), kappa)
    cos_sum = np.zeros_like(rhs)
    sin_sum = np.zeros_like(rhs)
    np.cumsum(rhs[:-1]*cosine[:-1], out=cos_sum[1:])
    np.cumsum(rhs[:-1]*sine_over_kappa[:-1], out=sin_sum[1:])
    # Each previous cell integrates to a centered sinc factor. The
    # current cell contributes only its left half.
    cell = step*np.sinc(kappa*step/(2*np.pi))
    half_value = (step**2/8)*np.sinc(kappa*step/(4*np.pi))**2
    value = cell*(sine_over_kappa*cos_sum-cosine*sin_sum)+half_value*rhs
    slope = cell*(cosine*cos_sum+(kappa*sine_over_kappa)*(kappa*sin_sum))+cell*rhs/2
    return value, slope
