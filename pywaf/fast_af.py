# -*- coding: utf-8 -*-
"""Uniform-grid spline representations built by functional-equation cascades.

Evaluation uses direct cell indexing and Horner evaluation. Cascades retain
previous profiles to differentiate finite iterates using their defining equation.
Grid, quadrature and finite-iteration errors remain in the spatial result.
"""
import math

import numpy as np

from .fde import _unset_normalization, _normalization

try:
    from scipy.interpolate import CubicSpline
    from scipy.integrate import cumulative_simpson
    _HAVE_SCIPY = True
except Exception:                                        # pragma: no cover
    _HAVE_SCIPY = False

try:
    from numba import njit
    HAVE_NUMBA = True
except Exception:                                        # pragma: no cover
    HAVE_NUMBA = False

    def njit(*a, **k):
        return (a[0] if a and callable(a[0]) else (lambda f: f))


@njit(cache=True, fastmath=True)
def _eval_cs(x, x0, h, n, C, out):
    for j in range(x.shape[0]):
        u = (x[j] - x0) / h
        idx = int(np.floor(u))
        if idx < 0 or idx >= n - 1:
            out[j] = 0.0
        else:
            dx = x[j] - (x0 + idx * h)
            out[j] = ((C[0, idx] * dx + C[1, idx]) * dx + C[2, idx]) * dx + C[3, idx]
    return out


@njit(cache=True, fastmath=True)
def _eval_cs_d(x, x0, h, n, C, out):
    for j in range(x.shape[0]):
        u = (x[j] - x0) / h
        idx = int(np.floor(u))
        if idx < 0 or idx >= n - 1:
            out[j] = 0.0
        else:
            dx = x[j] - (x0 + idx * h)
            out[j] = (3.0 * C[0, idx] * dx + 2.0 * C[1, idx]) * dx + C[2, idx]
    return out


def _cascade_order(rhs_fn, order, n_iter, n_grid, support, normalize='area', kappa_sq=0,
                   quadrature='simpson', quadrature_order=8, initial=None, history=None):
    """Build the spline cascade using Simpson or cellwise Gauss–Legendre integration."""
    if not _HAVE_SCIPY:
        raise ImportError("FastAF требует scipy (CubicSpline, cumulative_simpson)")
    if quadrature not in ('simpson', 'gauss'):
        raise ValueError("quadrature must be 'simpson' or 'gauss'")
    if normalize not in ('area', None):
        raise ValueError("normalize must be 'area' or None")
    if quadrature == 'gauss':
        from ._quadrature import cumulative_gauss_legendre, integrate_gauss_legendre

    left, right = map(float, support)
    x = np.linspace(left, right, n_grid)
    if initial is None:
        s = np.where((x > left) & (x < right), 1.0 / (right - left), 0.0)
    elif callable(initial):
        s = np.asarray(initial(x), dtype=float)
    else:
        raise TypeError('initial must be a callable or None')
    if kappa_sq:
        from ._helmholtz import inverse_helmholtz

        kappa = np.sqrt(float(kappa_sq))
    for _ in range(n_iter):
        previous_values = s.copy()
        divisor = 1.0
        cs = CubicSpline(x, s, extrapolate=False)
        ev = lambda z: np.nan_to_num(cs(z))
        if kappa_sq:
            rhs = (lambda z: rhs_fn(ev, z)) if quadrature == 'gauss' else rhs_fn(ev, x)
            cur = inverse_helmholtz(rhs, x, kappa, quadrature=quadrature,
                                    quadrature_order=quadrature_order)
        elif quadrature == 'gauss':
            integrand = lambda z: rhs_fn(ev, z)
            for step in range(order):
                cur = cumulative_gauss_legendre(x, integrand, quadrature_order)
                if step + 1 < order:
                    current_spline = CubicSpline(x, cur, extrapolate=False)
                    integrand = lambda z, spline=current_spline: np.nan_to_num(
                        spline(z), nan=0.0)
        else:
            cur = np.asarray(rhs_fn(ev, x), dtype=float)
            for _o in range(order):
                cur = cumulative_simpson(cur, x=x, initial=0.0)
        s = cur
        if normalize == 'area':
            if quadrature == 'gauss':
                current_spline = CubicSpline(x, cur, extrapolate=False)
                integ = integrate_gauss_legendre(
                    x, lambda z: current_spline(z), quadrature_order)
            else:
                integ = cumulative_simpson(cur, x=x)[-1]
            if not np.isfinite(integ) or integ == 0:
                raise ArithmeticError("cascade mass is zero or nonfinite")
            divisor = integ
            s = cur / integ
        if history is not None:
            history.append((previous_values, divisor))
    return x, s


class FastAF:
    """Spline profile of an atomic function with constant-time cell indexing.

    Пример:
        F = FastAF.from_rhs(*FastAF.fde_upm(3))
        y = F(np.linspace(-1, 1, 1000))
    """

    def __init__(self, x, vals, support, *, fde_terms=None, fde_order=None,
                 normalization=None, kappa_sq=0, use_fde_derivatives=True):
        """Build a spline on a uniformly spaced grid."""
        x = np.asarray(x, dtype=float)
        support = tuple(map(float, support))
        if (len(x) < 2 or not np.isclose(x[0], support[0])
                or not np.isclose(x[-1], support[1])):
            raise ValueError('the sample grid endpoints must match the declared support')
        cs = CubicSpline(x, vals)
        h = (x[-1] - x[0]) / (len(x) - 1)
        if not np.allclose(np.diff(x), h, rtol=1e-8, atol=0):
            raise ValueError("FastAF requires a uniformly spaced grid")
        self.left, self.right = support
        self.x0, self.h, self.n = float(x[0]), float(h), len(x)
        self.C = np.ascontiguousarray(cs.c)              # (4, n-1)
        self.fde_terms = fde_terms
        if fde_terms is not None and (fde_order is None or int(fde_order) != fde_order or fde_order < 1):
            raise ValueError("fde_order must be a positive integer with FDE terms")
        self.fde_order = fde_order
        self.normalization = normalization
        self.kappa_sq = kappa_sq
        self.use_fde_derivatives = bool(use_fde_derivatives)
        self._previous = None
        self._iteration_divisor = 1.0
        self.fde_multiplier = 1.0
        if normalization == 'area' and fde_terms is not None:
            from scipy.special import roots_legendre
            # Integrate x**order P(D)f by parts to recover the common
            # multiplier introduced by area normalization of the cascade.
            nodes, weights = roots_legendre(max(8, (fde_order+5)//2))
            points = ((x[:-1, None]+x[1:, None])/2 + h*nodes/2).ravel()
            weights = np.tile(weights*h/2, len(x)-1)
            rhs = sum(c*self(a*points+b) for a, b, c in fde_terms)
            # Centering the test polynomial removes the artificial dependence
            # of the normalization estimate on the chosen origin.  This is
            # essential for translated supports and finite cascade iterates.
            center = 0.5*(float(support[0]) + float(support[1]))
            centered = points - center
            moment = weights @ (centered**fde_order*rhs)
            lhs = (-1)**fde_order*math.factorial(fde_order)*(weights @ self(points))
            lhs += kappa_sq*(weights @ (centered**fde_order*self(points)))
            if moment != 0:
                self.fde_multiplier = lhs/moment

    @property
    def support(self):
        return self.left, self.right

    @staticmethod
    def _restore_shape(values, points):
        result = values.reshape(points.shape)
        return result.item() if points.ndim == 0 else result

    def __call__(self, x):
        points = np.asarray(x, dtype=float)
        coordinates = np.ascontiguousarray(points.reshape(-1))
        if HAVE_NUMBA:
            out = np.empty_like(coordinates)
            values = _eval_cs(coordinates, self.x0, self.h, self.n, self.C, out)
            return self._restore_shape(values, points)
        u = (coordinates - self.x0) / self.h
        idx = np.clip(np.floor(u).astype(np.intp), 0, self.n - 2)
        dx = coordinates - (self.x0 + idx * self.h)
        y = ((self.C[0, idx] * dx + self.C[1, idx]) * dx + self.C[2, idx]) * dx + self.C[3, idx]
        values = np.where((u >= 0) & (u < self.n - 1), y, 0.0)
        return self._restore_shape(values, points)

    def _first_derivative(self, x):
        """Evaluate the derivative of the stored cubic spline."""
        points = np.asarray(x, dtype=float)
        coordinates = np.ascontiguousarray(points.reshape(-1))
        if HAVE_NUMBA:
            out = np.empty_like(coordinates)
            values = _eval_cs_d(coordinates, self.x0, self.h, self.n, self.C, out)
            return self._restore_shape(values, points)
        u = (coordinates - self.x0) / self.h
        idx = np.clip(np.floor(u).astype(np.intp), 0, self.n - 2)
        dx = coordinates - (self.x0 + idx * self.h)
        y = (3.0 * self.C[0, idx] * dx + 2.0 * self.C[1, idx]) * dx + self.C[2, idx]
        values = np.where((u >= 0) & (u < self.n - 1), y, 0.0)
        return self._restore_shape(values, points)

    def derivative(self, x, derivative=0):
        """Evaluate an arbitrary derivative, using the FDE above the cubic order."""
        from operator import index

        derivative = index(derivative)
        if derivative < 0:
            raise ValueError('derivative must be nonnegative')
        if derivative == 0:
            return self(x)
        if derivative == 1:
            return self._first_derivative(x)
        if self._previous is not None and self.fde_terms is not None and derivative >= self.fde_order:
            q = derivative-self.fde_order
            points = np.asarray(x, dtype=float)
            result = sum(c*a**q*self._previous.derivative(a*points+b, q)
                         for a,b,c in self.fde_terms)/self._iteration_divisor
            if self.kappa_sq:
                result -= self.kappa_sq*self.derivative(points, derivative-2)
            return self._restore_shape(np.asarray(result).reshape(-1), points)
        if (self.use_fde_derivatives and self.fde_terms is not None
                and derivative >= self.fde_order):
            points = np.asarray(x, dtype=float)
            result = np.zeros_like(points)
            for scale, shift, coefficient in self.fde_terms:
                result += self.fde_multiplier*coefficient*scale**(derivative-self.fde_order)*self.derivative(
                    scale*points+shift, derivative-self.fde_order)
            if self.kappa_sq:
                result -= self.kappa_sq*self.derivative(points, derivative-2)
            return self._restore_shape(result.reshape(-1), points)
        if derivative > 3:
            raise ValueError('Higher derivatives require FDE terms')

        coefficients = self.C
        for _ in range(derivative):
            degree = coefficients.shape[0]-1
            coefficients = np.asarray([
                (degree-j)*coefficients[j] for j in range(degree)
            ])
        points = np.asarray(x, dtype=float)
        coordinates = np.ascontiguousarray(points.reshape(-1))
        u = (coordinates-self.x0)/self.h
        idx = np.clip(np.floor(u).astype(np.intp), 0, self.n-2)
        dx = coordinates-(self.x0+idx*self.h)
        y = np.zeros_like(coordinates)
        for coefficient in coefficients:
            y = y*dx+coefficient[idx]
        values = np.where((u >= 0) & (u < self.n-1), y, 0.0)
        return self._restore_shape(values, points)

    @classmethod
    def from_rhs(cls, rhs_fn, order, support, n_iter=10, n_grid=16385, *,
                 quadrature='simpson', quadrature_order=8, initial=None,
                 fde_terms=None, normalize="area", use_fde_derivatives=True):
        history = []
        x, s = _cascade_order(rhs_fn, order, n_iter, n_grid, support, normalize=normalize,
                              quadrature=quadrature, quadrature_order=quadrature_order,
                              initial=initial, history=history)
        result = cls(x, s, support, fde_terms=fde_terms, fde_order=order,
                   normalization=normalize,
                   use_fde_derivatives=use_fde_derivatives)
        result._attach_history(x, history)
        return result

    @classmethod
    def from_fde(cls, spec, n_iter=10, n_grid=16385, *, normalize=_unset_normalization,
                 quadrature='simpson', quadrature_order=8, initial=None,
                 use_fde_derivatives=True):
        """Build a spline cascade. Symbolic FDEs require an explicit normalization."""
        if not (spec.is_pure_derivative or spec.is_helmholtz):
            raise ValueError('FastAF supports only D**r and D**2+kappa**2; use OperatorAtom.from_fde')
        normalize = _normalization(spec, normalize, 'area')
        support = tuple(map(float, spec.support))
        history = []
        x, samples = _cascade_order(spec.rhs, spec.order, n_iter, n_grid, support,
                                    normalize, kappa_sq=spec.kappa_sq,
                                    quadrature=quadrature, quadrature_order=quadrature_order,
                                    initial=initial, history=history)
        result = cls(x, samples, support, fde_terms=spec.terms, fde_order=spec.order,
                   normalization=normalize, kappa_sq=spec.kappa_sq,
                   use_fde_derivatives=use_fde_derivatives)
        result._attach_history(x, history)
        return result

    def _attach_history(self, x, history):
        previous = None
        for values, divisor in history:
            profile = type(self)(x, values, self.support, fde_terms=self.fde_terms,
                                 fde_order=self.fde_order, kappa_sq=self.kappa_sq,
                                 use_fde_derivatives=False)
            profile._previous = previous
            if previous is not None:
                profile._iteration_divisor = previous_divisor
            previous = profile
            previous_divisor = divisor
        self._previous = previous
        if history:
            self._iteration_divisor = history[-1][1]
        else:
            self.use_fde_derivatives = False

    # ── ФДУ книжных семейств: (rhs_fn, order, support) ─────────────
    @staticmethod
    def fde_up():
        from .polynomial import upm_spec
        return upm_spec(1).fde()

    @staticmethod
    def fde_upm(m):
        from .polynomial import upm_spec
        return upm_spec(m).fde()

    @staticmethod
    def fde_ha(a):
        from .polynomial import chan_spec
        return chan_spec(a, 1).fde()

    @staticmethod
    def fde_fupn(N):
        from .polynomial import fupn_spec
        return fupn_spec(N).fde()

    @staticmethod
    def fde_chan(a, n):
        from .polynomial import chan_spec
        return chan_spec(a, n).fde()

    @staticmethod
    def fde_pim(m):
        from .polynomial import pim_spec
        return pim_spec(m).fde()
