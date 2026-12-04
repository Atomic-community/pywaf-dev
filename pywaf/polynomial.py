"""Polynomial-type atomic families and their canonical mathematical definitions.

Each FamilySpec keeps the spectrum, support, normalization, and FDE together.
The Fourier convention normalizes the zero-frequency spectrum to the profile area.
"""

from dataclasses import dataclass
from operator import index
from typing import Callable

import numpy as np


def _restore_spectrum(values, points):
    result = np.asarray(values).reshape(points.shape)
    return result.item() if points.ndim == 0 else result


@dataclass(frozen=True)
class FamilySpec:
    """Canonical spectrum, support, normalization, and FDE of one family."""

    spectrum: Callable
    support: tuple[float, float]
    normalization: str
    area: float
    fde_rhs: Callable | None
    fde_order: int
    fde_terms: tuple | None = None

    def fde(self):
        """Return the legacy ``(rhs, order, support)`` cascade description."""
        if self.fde_rhs is None:
            raise ValueError('No direct FDE is registered for this family')
        return self.fde_rhs, self.fde_order, self.support


def _rhs_from_terms(terms):
    scales, shifts, coefficients = (np.asarray(column) for column in zip(*terms))

    def rhs(evaluate, x):
        arguments = scales*x[..., None]+shifts
        return np.sum(coefficients*evaluate(arguments), axis=-1)

    return rhs


def _ratio_mask(scale, argument):
    """Exponential mask of sin(scale*argument*z)/sin(argument*z)."""
    if scale < 1 or int(scale) != scale:
        return None
    scale = int(scale)
    return {(scale-1-2*k)*argument: 1.0 for k in range(scale)}


def _mask_product(left, right):
    result = {}
    for left_shift, left_coefficient in left.items():
        for right_shift, right_coefficient in right.items():
            shift = left_shift+right_shift
            result[shift] = result.get(shift, 0.0)+left_coefficient*right_coefficient
    return {shift: coefficient for shift, coefficient in result.items() if coefficient}


def _convolution_fde_terms(mother_terms, power, spline_scale, mother_scale, order=1):
    """Differentiate the spectral mask instead of prescribing a new FDE."""
    if mother_terms is None:
        return None
    scale = mother_terms[0][0]
    ratio = _ratio_mask(scale, 1.0/spline_scale)
    if ratio is None:
        return None
    mask = {shift/mother_scale: mother_scale**order*coefficient
            for _, shift, coefficient in mother_terms}
    for _ in range(power):
        mask = _mask_product(mask, ratio)
    factor = scale**(-power)
    return tuple((scale, shift, factor*coefficient)
                 for shift, coefficient in mask.items())


def _validate_series(nsum, nprod):
    if nprod < 1:
        raise Exception('nprod must be greater than 0')
    if nsum < 1:
        raise Exception('nsum must be greater than 0')


def _evaluate_fourier(x, spec, nsum, nprod, derivative=0):
    _validate_series(nsum, nprod)
    points = np.asarray(x)
    coordinates = points.reshape(-1)
    radius = float(spec.support[1])
    # The cosine series lives on [-radius, radius], so frequencies need this scaling.
    scale = 1.0/radius
    indices = np.linspace(1, nsum, nsum)
    coefficients = spec.spectrum(scale*np.pi*indices, nprod)
    angles = np.pi*np.multiply.outer(scale*coordinates, indices)
    derivative = index(derivative)
    if derivative < 0:
        raise ValueError('derivative must be a nonnegative integer')
    # Differentiating the series adds one scale factor from the chain rule.
    if derivative == 0:
        out = scale*(spec.area/2+np.sum(coefficients*np.cos(angles), axis=1))
    else:
        phase = derivative % 4
        if phase == 1:
            trig = -np.sin(angles)
        elif phase == 2:
            trig = -np.cos(angles)
        elif phase == 3:
            trig = np.sin(angles)
        else:
            trig = np.cos(angles)
        factor = scale**(derivative+1)*np.pi**derivative
        out = factor*np.sum(indices**derivative*coefficients*trig, axis=1)
    result = np.where(np.abs(coordinates) <= radius, out, 0.0).reshape(points.shape)
    return result.item() if points.ndim == 0 else result


def evaluate(x, spec, *, method='fourier', derivative=0,
             nsum=100, nprod=10, n_iter=10, n_grid=16385,
             quadrature='simpson', quadrature_order=8):
    """Evaluate a family by Fourier, spline cascade, or the iterative FDE algorithm."""
    derivative = index(derivative)
    if derivative < 0:
        raise ValueError('derivative must be a nonnegative integer')
    if method == 'fourier':
        return _evaluate_fourier(x, spec, nsum, nprod, derivative)
    if method not in ('cascade', 'iterative'):
        raise ValueError("method must be 'fourier', 'cascade', or 'iterative'")
    if method == 'cascade':
        from .fast_af import FastAF
        spline = FastAF.from_rhs(*spec.fde(), n_iter=n_iter, n_grid=n_grid,
                                 quadrature=quadrature, quadrature_order=quadrature_order,
                                 initial=None, fde_terms=spec.fde_terms)
        return spline.derivative(x, derivative)

    if spec.fde_terms is None:
        raise ValueError('No FDE terms are registered for the iterative backend')
    if derivative in (0, 1):
        from . import iterative
        from .fde import FDESpec
        points = np.asarray(x, dtype=float)
        values, derivatives = iterative.iterate_af(
            FDESpec(
                spec.fde_terms, spec.support, order=spec.fde_order), n_iter=n_iter,
            x_out=points.reshape(-1), normalize='area')
        result = (derivatives if derivative else values).reshape(points.shape)
        return result.item() if points.ndim == 0 else result

    from .fde_iteration import FDEIteration
    return FDEIteration(spec, n_grid=n_grid).evaluate(
        x, n=n_iter, derivative=derivative, method='iterative')


def _upm_terms(m):
    a = 2.0*m
    k = np.arange(1, m+1)
    # The two telescoping shift sequences in the FDE have different offsets.
    left_shifts = 2*m-2*k+1
    right_shifts = 2*k-1
    return (tuple((a, float(shift), 2.0) for shift in left_shifts)
            + tuple((a, float(-shift), -2.0) for shift in right_shifts))


def _upm_rhs(m):
    terms = _upm_terms(m)
    scales, shifts, coefficients = (np.asarray(column) for column in zip(*terms))

    def rhs(evaluate, x):
        # Evaluate all shifted copies in one vectorized call.
        arguments = scales*x[..., None]+shifts
        return np.sum(coefficients*evaluate(arguments), axis=-1)

    return rhs


def upm_spec(m):
    """Return the canonical definition of ``up_m`` (also called ``mup_m``)."""
    return FamilySpec(
        spectrum=lambda t, nprod=10: ft_upm(t, m, nprod),
        support=(-1.0, 1.0),
        normalization='area',
        area=1.0,
        fde_rhs=_upm_rhs(m),
        fde_order=1,
        fde_terms=_upm_terms(m),
    )


def _fupn_terms(n):
    # Coefficients of (z-1)*(z+1)^(n+1) generate the shifted FDE terms.
    poly = np.array([1.0, -1.0])
    for _ in range(n+1):
        poly = np.convolve(poly, [1.0, 1.0])
    degree = len(poly)-1
    return tuple((2.0, degree/2.0-k, float(poly[k])*2.0**(1-n))
                 for k in range(degree+1) if abs(poly[k]) > 1e-15)


def _fupn_rhs(n):
    terms = _fupn_terms(n)
    scales, shifts, coefficients = (np.asarray(column) for column in zip(*terms))

    def rhs(evaluate, x):
        arguments = scales*x[..., None]+shifts
        return np.sum(coefficients*evaluate(arguments), axis=-1)

    return rhs


def fupn_spec(n):
    """Return the canonical definition of ``fup_n``."""
    return FamilySpec(
        spectrum=lambda t, nprod=10: ft_fupn(t, n, nprod),
        support=(-(n+2)/2.0, (n+2)/2.0),
        normalization='area',
        area=1.0,
        fde_rhs=_fupn_rhs(n),
        fde_order=1,
        fde_terms=_fupn_terms(n),
    )


def fpmn_spec(m, n):
    """Return ``fp_{m,n}`` and its FDE derived from the spectral mask."""
    if n == 0:
        return upm_spec(m)
    return f_nm_spec(upm_spec(m), 2, n-1, mother_scale=1)


def ft_upm(t, m=1, nprod=10):
    """Fourier transform of ``up_m``."""
    points = np.asarray(t)
    t = points.reshape(-1)
    powers = np.power.outer(2*m, np.linspace(1, nprod, nprod))
    numerator = np.power(np.sinc(np.divide.outer(m*t, powers)/np.pi), 2)
    denominator = np.sinc(np.divide.outer(t, powers)/np.pi)
    return _restore_spectrum(np.prod(numerator/denominator, axis=1), points)


def ft_up(t, nprod=10):
    """Fourier transform of ``up``."""
    return ft_upm(t, m=1, nprod=nprod)


def ft_fpmn(t, m=2, n=1, nprod=10):
    """Fourier transform of ``fp_{m,n}`` with generator ``up_m``."""
    points = np.asarray(t)
    t = points.reshape(-1)
    spline_factor = np.power(np.sinc(0.5*t/np.pi), n)
    return _restore_spectrum(spline_factor * np.asarray(ft_upm(t, m, nprod)).reshape(-1), points)


def ft_fupn(t, n=1, nprod=10):
    """Fourier transform of ``fup_n``."""
    return ft_fpmn(t, m=1, n=n, nprod=nprod)


def upm(x, m=1, nsum=100, nprod=10):
    """Evaluate ``up_m`` by its Fourier series."""
    return _evaluate_fourier(x, upm_spec(m), nsum, nprod)


def up(x, nsum=100, nprod=10):
    """Evaluate ``up``."""
    return upm(x, m=1, nsum=nsum, nprod=nprod)


def mup_s(x, s=1, nsum=100, nprod=10):
    """Evaluate the Makarichev notation ``mup_s``, equal to ``up_s``."""
    return upm(x, m=s, nsum=nsum, nprod=nprod)


def upm_deriv(x, m=1, nsum=100, nprod=10):
    """Evaluate the first derivative of ``up_m``."""
    return _evaluate_fourier(x, upm_spec(m), nsum, nprod, derivative=1)


def up_deriv(x, nsum=100, nprod=10):
    """Evaluate the first derivative of ``up``."""
    return upm_deriv(x, m=1, nsum=nsum, nprod=nprod)


def fpmn(x, m=2, n=1, nsum=100, nprod=10):
    """Evaluate ``fp_{m,n}`` with generator ``up_m``."""
    return _evaluate_fourier(x, fpmn_spec(m, n), nsum, nprod)


def fupn(x, n=1, nsum=100, nprod=10):
    """Evaluate ``fup_n``."""
    return fpmn(x, m=1, n=n, nsum=nsum, nprod=nprod)


def fpmn_deriv(x, m=2, n=1, nsum=100, nprod=10):
    """Evaluate the first derivative of ``fp_{m,n}``."""
    return _evaluate_fourier(x, fpmn_spec(m, n), nsum, nprod, derivative=1)


def fupn_deriv(x, n=1, nsum=100, nprod=10):
    """Evaluate the first derivative of ``fup_n``."""
    return fpmn_deriv(x, m=1, n=n, nsum=nsum, nprod=nprod)


def _chan_terms(a, n):
    from math import comb

    prefactor = a**(n+1)/2.0**n
    return tuple((a, float(n-2*k), prefactor*(-1)**k*comb(n, k))
                 for k in range(n+1))


def _chan_rhs(a, n):
    terms = _chan_terms(a, n)
    scales, shifts, coefficients = (np.asarray(column) for column in zip(*terms))

    def rhs(evaluate, x):
        arguments = scales*x[..., None]+shifts
        return np.sum(coefficients*evaluate(arguments), axis=-1)

    return rhs


def chan_spec(a, n):
    """Return the canonical definition of the n-fold autoconvolution ``ch_{a,n}``."""
    from fractions import Fraction
    radius = Fraction(n, int(a)-1) if int(a) == a else n/(a-1.0)
    return FamilySpec(
        spectrum=lambda t, nprod=10: ft_chan(t, a, n, nprod),
        support=(-radius, radius),
        normalization='area',
        area=1.0,
        fde_rhs=_chan_rhs(a, n),
        fde_order=n,
        fde_terms=_chan_terms(a, n),
    )


def fipan_spec(a, n):
    """Return ``fip_{a,n}`` and its FDE when the scale has a finite mask."""
    if n == 0:
        return chan_spec(a, 1)
    return f_nm_spec(chan_spec(a, 1), 2, n-1, mother_scale=1)


def ft_chan(t, a=2, n=1, nprod=10):
    """Fourier transform of ``ch_{a,n}``."""
    points = np.asarray(t)
    t = points.reshape(-1)
    powers = np.power.outer(a, np.linspace(1, nprod, nprod))
    factors = np.power(np.sinc(np.divide.outer(t, powers)/np.pi), n)
    return _restore_spectrum(np.prod(factors, axis=1), points)


def ft_ha(t, a=2, nprod=10):
    """Fourier transform of ``h_a``, equal to ``ch_{a,1}``."""
    return ft_chan(t, a=a, n=1, nprod=nprod)


def ft_fipan(t, a=2, n=1, nprod=10):
    """Fourier transform of ``fip_{a,n}``."""
    t = np.atleast_1d(t)
    spline_factor = np.power(np.sinc(0.5*t/np.pi), n)
    return np.multiply(spline_factor, ft_ha(t, a, nprod))


def ft_xin(t, n=1, nprod=10):
    """Fourier transform of ``xi_n``, equal to ``ch_{n+1,n}``."""
    return ft_chan(t, a=n+1, n=n, nprod=nprod)


def ft_cup(t, nprod=10):
    """Fourier transform of ``cup``, equal to ``ch_{2,2}``."""
    return ft_chan(t, a=2, n=2, nprod=nprod)


def chan(x, a=2, n=1, nsum=100, nprod=10):
    """Evaluate ``ch_{a,n}`` by its Fourier series."""
    return _evaluate_fourier(x, chan_spec(a, n), nsum, nprod)


def ha(x, a=2, nsum=100, nprod=10):
    """Evaluate ``h_a`` as ``ch_{a,1}``."""
    return chan(x, a=a, n=1, nsum=nsum, nprod=nprod)


def fipan(x, a=2, n=1, nsum=100, nprod=10):
    """Evaluate ``fip_{a,n}`` by its Fourier series."""
    return _evaluate_fourier(x, fipan_spec(a, n), nsum, nprod)


def xin(x, n=1, nsum=100, nprod=10):
    """Evaluate ``xi_n`` as ``ch_{n+1,n}``."""
    return chan(x, a=n+1, n=n, nsum=nsum, nprod=nprod)


def cup(x, nsum=100, nprod=10):
    """Evaluate ``cup`` as ``ch_{2,2}``."""
    return chan(x, a=2, n=2, nsum=nsum, nprod=nprod)


def chan_deriv(x, a=2, n=1, nsum=100, nprod=10):
    """Evaluate the first derivative of ``ch_{a,n}``."""
    return _evaluate_fourier(x, chan_spec(a, n), nsum, nprod, derivative=1)


def ha_deriv(x, a=2, nsum=100, nprod=10):
    """Evaluate the first derivative of ``h_a``."""
    return chan_deriv(x, a=a, n=1, nsum=nsum, nprod=nprod)


def fipan_deriv(x, a=2, n=1, nsum=100, nprod=10):
    """Evaluate the first derivative of ``fip_{a,n}``."""
    return _evaluate_fourier(x, fipan_spec(a, n), nsum, nprod, derivative=1)


def xin_deriv(x, n=1, nsum=100, nprod=10):
    """Evaluate the first derivative of ``xi_n``."""
    return chan_deriv(x, a=n+1, n=n, nsum=nsum, nprod=nprod)


def cup_deriv(x, nsum=100, nprod=10):
    """Evaluate the first derivative of ``cup``."""
    return chan_deriv(x, a=2, n=2, nsum=nsum, nprod=nprod)


def pi_mask(m):
    """Return the robust two-term spectral mask of ``pi_m``."""
    def mask(u):
        u = np.asarray(u)
        cosine = np.cos(u)
        numerator = m*_sinc(2*m*u)+2*(m-1)*_sinc(2*(m-1)*u)
        near = np.abs(cosine) < 1e-7
        safe_u = np.where(near, u, 1.0)
        limit = ((-1.0)**m*(2*m-4))/(2*(3*m-2)*safe_u*np.sin(safe_u))
        return np.where(near, limit, numerator/((3*m-2)*cosine))

    return mask


def _sinc(x):
    """Unnormalized sinc, shared locally by the polynomial spectral masks."""
    return np.sinc(x/np.pi)


def _pim_terms(m):
    dilation = 2.0*m
    prefactor = m*m/(3.0*m-2.0)
    k = np.arange(2, 2*m)
    shifts = np.concatenate(([2*m-1], 2*m-2*k+1, [-2*m+1]))
    coefficients = np.concatenate(([1.0], (-1.0)**k, [-1.0]))
    return tuple((dilation, float(shift), float(prefactor*coefficient))
                 for shift, coefficient in zip(shifts, coefficients))


def _pim_rhs(m):
    terms = _pim_terms(m)
    scales, shifts, coefficients = (np.asarray(column) for column in zip(*terms))

    def rhs(evaluate, x):
        arguments = scales*x[..., None]+shifts
        return np.sum(coefficients*evaluate(arguments), axis=-1)

    return rhs


def pim_spec(m):
    """Return the canonical definition of ``pi_m`` on ``[-1,1]``."""
    return FamilySpec(
        spectrum=lambda t, nprod=10: ft_pim(t, m, nprod),
        support=(-1.0, 1.0),
        normalization='area',
        area=1.0,
        fde_rhs=_pim_rhs(m),
        fde_order=1,
        fde_terms=_pim_terms(m),
    )


def ft_pim(t, m=2, nprod=10):
    """Fourier transform of ``pi_m`` as an infinite product of its mask."""
    t = np.atleast_1d(t)
    powers = np.power.outer(2*m, np.linspace(1, nprod, nprod))
    mask = pi_mask(m)
    return np.prod(mask(np.divide.outer(t, powers)), axis=1)


def pim(x, m=2, nsum=100, nprod=10):
    """Evaluate ``pi_m`` by its Fourier series."""
    return _evaluate_fourier(x, pim_spec(m), nsum, nprod)


def pim_deriv(x, m=2, nsum=100, nprod=10):
    """Evaluate the first derivative of ``pi_m``."""
    return _evaluate_fourier(x, pim_spec(m), nsum, nprod, derivative=1)


def _Fup_n_terms(n):
    from math import comb

    result = []
    for k in range(n+3):
        coefficient = comb(n+1, k)-(comb(n+1, k-1) if k else 0)
        shift = -k*2.0**(-n)+(n+2)*2.0**(-n-1)
        result.append((2.0, shift, 2.0*coefficient))
    return tuple(result)


def _Fup_n_rhs(n):
    terms = _Fup_n_terms(n)
    scales, shifts, coefficients = (np.asarray(column) for column in zip(*terms))

    def rhs(evaluate, x):
        arguments = scales*x[..., None]+shifts
        return np.sum(coefficients*evaluate(arguments), axis=-1)

    return rhs


def ft_Fup_n(t, n=1, nprod=10):
    """Fourier transform of Rvachev's ``Fup_n``."""
    t = np.atleast_1d(t)
    leading = np.sinc(t*2.0**(-n-1)/np.pi)**(n+1)
    tail = np.prod([np.sinc(t*2.0**(-j)/np.pi)
                    for j in range(n+2, n+2+nprod)], axis=0)
    return leading*tail


def Fup_n_spec(n):
    """Return the canonical definition of Rvachev's ``Fup_n``."""
    radius = (n+2)*2.0**(-n-1)
    return FamilySpec(
        spectrum=lambda t, nprod=10: ft_Fup_n(t, n, nprod),
        support=(-radius, radius),
        normalization='area',
        area=1.0,
        fde_rhs=_Fup_n_rhs(n),
        fde_order=1,
        fde_terms=_Fup_n_terms(n),
    )


def Fup_n(x, n=1, nsum=100, nprod=10):
    """Evaluate Rvachev's ``Fup_n`` through shifted ``fup_{n+1}`` values."""
    from math import comb

    x = np.asarray(x)
    scale = 2**(n+1)
    k = np.arange(n+2)
    shifts = (n+1-2*k)/2.0
    coefficients = np.asarray([comb(n+1, j) for j in k])
    arguments = scale*x[..., None]+shifts
    result = np.sum(coefficients*fupn(arguments, n=n+1, nsum=nsum, nprod=nprod), axis=-1)
    return result.item() if x.ndim == 0 else result


def Fup_n_deriv(x, n=1, nsum=100, nprod=10):
    """Evaluate the first derivative of Rvachev's ``Fup_n``."""
    from math import comb

    x = np.asarray(x)
    scale = 2**(n+1)
    k = np.arange(n+2)
    shifts = (n+1-2*k)/2.0
    coefficients = np.asarray([comb(n+1, j) for j in k])
    arguments = scale*x[..., None]+shifts
    result = scale*np.sum(
        coefficients*fupn_deriv(arguments, n=n+1, nsum=nsum, nprod=nprod), axis=-1)
    return result.item() if x.ndim == 0 else result


def f_nm_spec(mother, n, m, mother_scale=None):
    """Return a generalized Fup family with independent mother and spline scales.

    ``n`` is the B-spline scale N. ``mother_scale`` is M in the two-scale form;
    by default M=N, reproducing the literature definition of ``f_{N,m}``.
    """
    if not isinstance(mother, FamilySpec):
        raise TypeError('mother must be a FamilySpec')
    if n <= 0:
        raise ValueError('n must be positive')
    scale = n if mother_scale is None else mother_scale
    if scale <= 0:
        raise ValueError('mother_scale must be positive')
    if m < 0 or int(m) != m:
        raise ValueError('m must be a nonnegative integer')
    m = int(m)
    spline_radius = (m+1)/n
    left = mother.support[0]/scale-spline_radius
    right = mother.support[1]/scale+spline_radius

    def spectrum(t, nprod=10):
        spline = np.sinc(t/(n*np.pi))**(m+1)
        return spline*mother.spectrum(t/scale, nprod)

    terms = _convolution_fde_terms(mother.fde_terms, m+1, n, scale, mother.fde_order)
    return FamilySpec(
        spectrum=spectrum,
        support=(left, right),
        normalization='area',
        area=mother.area,
        fde_rhs=_rhs_from_terms(terms) if terms is not None else None,
        fde_order=mother.fde_order,
        fde_terms=terms,
    )


def f_nm(x, mother, n, m, *, mother_scale=None, nsum=100, nprod=10):
    """Evaluate the generalized Fup function ``f_{N,m}`` or its two-scale form."""
    spec = f_nm_spec(mother, n, m, mother_scale)
    return _evaluate_fourier(x, spec, nsum, nprod)


def f_nm_deriv(x, mother, n, m, *, mother_scale=None, nsum=100, nprod=10):
    """Evaluate the first derivative of a generalized Fup function."""
    spec = f_nm_spec(mother, n, m, mother_scale)
    return _evaluate_fourier(x, spec, nsum, nprod, derivative=1)


def _g_a_terms(a):
    prefactor = a**4/48.0
    shifts = (6, 4, 2, -2, -4, -6)
    signs = (1, -1, -1, 1, 1, -1)
    return tuple((a, float(shift), float(prefactor*sign))
                 for shift, sign in zip(shifts, signs))


def _g_a_rhs(a):
    terms = _g_a_terms(a)
    scales, shifts, coefficients = (np.asarray(column) for column in zip(*terms))

    def rhs(evaluate, x):
        arguments = scales*x[..., None]+shifts
        return np.sum(coefficients*evaluate(arguments), axis=-1)

    return rhs


def ft_g_a(t, a=7, nprod=10):
    """Fourier transform of the triple-sinc family ``g_a``."""
    if a <= 1:
        raise ValueError('a must be greater than one')
    points = np.asarray(t)
    coordinates = points.reshape(-1)
    powers = np.power.outer(a, np.linspace(1, nprod, nprod))
    scaled = np.divide.outer(coordinates, powers)
    factors = (np.sinc(scaled/np.pi)*np.sinc(2*scaled/np.pi)
               *np.sinc(3*scaled/np.pi))
    return _restore_spectrum(np.prod(factors, axis=1), points)


def g_a_spec(a):
    """Return the canonical definition of ``g_a`` generalizing ``g_7``."""
    if a <= 1:
        raise ValueError('a must be greater than one')
    radius = 6.0/(a-1.0)
    return FamilySpec(
        spectrum=lambda t, nprod=10: ft_g_a(t, a, nprod),
        support=(-radius, radius),
        normalization='area',
        area=1.0,
        fde_rhs=_g_a_rhs(a),
        fde_order=3,
        fde_terms=_g_a_terms(a),
    )


def g_a(x, a=7, nsum=100, nprod=10):
    """Evaluate ``g_a`` by its Fourier series."""
    return _evaluate_fourier(x, g_a_spec(a), nsum, nprod)


def g_a_deriv(x, a=7, nsum=100, nprod=10):
    """Evaluate the first derivative of ``g_a``."""
    return _evaluate_fourier(x, g_a_spec(a), nsum, nprod, derivative=1)


def _dilation_sequence(m_sequence, depth):
    values = tuple(m_sequence)
    if not values:
        raise ValueError('m_sequence must not be empty')
    if any(int(m) != m or m < 1 for m in values):
        raise ValueError('Dilation parameters must be positive integers')
    return tuple(values[j] if j < len(values) else values[-1] for j in range(depth))


def ft_h_l(t, m_sequence=(2,), nprod=40):
    """Fourier transform of Rvachev's variable-dilation ``h_l`` at ``l=1``."""
    t = np.atleast_1d(t)
    m = _dilation_sequence(m_sequence, nprod)
    products = np.cumprod(1.0/np.asarray(m, dtype=float))
    if m[-1] <= 1:
        raise ValueError("h_l requires a final dilation greater than one")
    area_scale = products.sum()
    if not np.isfinite(area_scale):
        raise ValueError('The dilation sequence must give a finite normalization')
    result = np.ones_like(t, dtype=float)
    for product in products:
        result *= np.sinc(t*product/(area_scale*np.pi))
    return result


def h_l_spec(m_sequence=(2,)):
    """Return ``h_1`` for a finite prefix whose last dilation is continued."""
    return FamilySpec(
        spectrum=lambda t, nprod=40: ft_h_l(t, m_sequence, nprod),
        support=(-1.0, 1.0),
        normalization='area',
        area=1.0,
        fde_rhs=None,
        fde_order=1,
    )


def h_l(x, m_sequence=(2,), nsum=100, nprod=40):
    """Evaluate the variable-dilation ``h_1`` by its Fourier series."""
    return _evaluate_fourier(x, h_l_spec(m_sequence), nsum, nprod)


def h_l_deriv(x, m_sequence=(2,), nsum=100, nprod=40):
    """Evaluate the first derivative of the variable-dilation ``h_1``."""
    return _evaluate_fourier(x, h_l_spec(m_sequence), nsum, nprod, derivative=1)


def ft_y_r(t, m_sequence=(2,), nprod=40):
    """Fourier transform of Kuznichenko's variable-dilation ``y_r``."""
    t = np.atleast_1d(t)
    m = _dilation_sequence(m_sequence, nprod)
    result = np.ones_like(t, dtype=float)
    cumulative = 1.0
    for value in m:
        cumulative *= 2*value
        z = t/cumulative
        result *= np.sinc(value*z/np.pi)**2/np.sinc(z/np.pi)
    return result


def y_r_spec(m_sequence=(2,)):
    """Return ``y_r`` for a finite prefix whose last dilation is continued."""
    return FamilySpec(
        spectrum=lambda t, nprod=40: ft_y_r(t, m_sequence, nprod),
        support=(-1.0, 1.0),
        normalization='area',
        area=1.0,
        fde_rhs=None,
        fde_order=1,
    )


def y_r(x, m_sequence=(2,), nsum=100, nprod=40):
    """Evaluate Kuznichenko's variable-dilation ``y_r``."""
    return _evaluate_fourier(x, y_r_spec(m_sequence), nsum, nprod)


def y_r_deriv(x, m_sequence=(2,), nsum=100, nprod=40):
    """Evaluate the first derivative of ``y_r``."""
    return _evaluate_fourier(x, y_r_spec(m_sequence), nsum, nprod, derivative=1)
