"""Unit-shift reproduction of polynomials times exponential harmonics."""

import math
from dataclasses import dataclass, field
from functools import partial
from types import MappingProxyType
from typing import Mapping

import numpy as np
from scipy.special import roots_legendre

from ._exppoly import ExpPoly, _is_real
from .kernel import AtomicKernel
from .operator_atom import OperatorAtom


def _reciprocal_moment_series(moments):
    """Coefficients of the reciprocal exponential generating function."""
    series = np.array([mu / math.factorial(r) for r, mu in enumerate(moments)])
    reciprocal = np.empty_like(series)
    reciprocal[0] = 1 / series[0]
    for r in range(1, len(series)):
        reciprocal[r] = -(series[1:r+1] @ reciprocal[r-1::-1]) / series[0]
    return reciprocal


def _finite_terms(expression):
    if not isinstance(expression, ExpPoly):
        raise TypeError("exact() expects an ExpPoly expression")
    roots = {complex(root): np.asarray(p, dtype=complex) for root, p in expression.terms.items()}
    if any(not np.isfinite(root) or not np.all(np.isfinite(p)) for root, p in roots.items()):
        raise ValueError("exact() requires finite exponents and coefficients")
    return roots


def _channels(expression):
    roots = _finite_terms(expression)
    tilt = next(iter(roots)).real if roots else 0.0
    channels = {}
    for root, polynomial in roots.items():
        if root.real != tilt or not root.imag.is_integer():
            raise ValueError("exact() requires exponents sigma + i*j with common real sigma and integer j")
        channels[int(root.imag)] = polynomial
    return tilt, channels, _is_real(roots)


@dataclass(frozen=True, eq=False)
class _ExactBasis:
    """A callable atom and its reusable moment data for exact decompositions."""

    interval: tuple
    tilt: float
    support: tuple
    _frequencies: np.ndarray = field(repr=False)
    _spectrum: np.ndarray = field(repr=False)
    _series: dict = field(repr=False)
    _negative_spectrum: np.ndarray | None = field(default=None, repr=False)

    def _untilted(self, x):
        asymmetric = self._negative_spectrum is not None
        result = np.zeros(x.shape, dtype=complex if asymmetric else float)
        inside = np.abs(x) < self.support[1]
        points = x[inside]
        values = np.empty(points.shape, dtype=result.dtype)
        for start in range(0, len(points), 1024):
            batch = slice(start, start + 1024)
            phases = np.outer(points[batch], self._frequencies)
            if asymmetric:
                values[batch] = (1 + np.cos(phases) @ (self._spectrum + self._negative_spectrum)
                                 + 1j * (np.sin(phases) @ (self._spectrum - self._negative_spectrum)))
                values[batch] /= 2 * self.support[1]
            else:
                values[batch] = (0.5 + np.cos(phases) @ self._spectrum) / self.support[1]
        result[inside] = values
        return result

    def __call__(self, x):
        x = np.asarray(x, dtype=float)
        values = self._untilted(x)
        inside = np.abs(x) < self.support[1]
        values[inside] *= np.exp(self.tilt * x[inside])
        return values[()] if values.ndim == 0 else values


def _make_atom(interval, tilt, radius, degree, modes, transform, *, asymmetric=False):
    frequencies = np.pi * np.arange(1, 641 if asymmetric else 257) / radius

    def kernel_transform(frequencies):
        return transform(frequencies) ** (degree + 1)

    series = {}
    basis = _ExactBasis(interval, tilt, (-radius, radius), frequencies,
                        kernel_transform(frequencies), series,
                        kernel_transform(-frequencies) if asymmetric else None)
    if degree:
        nodes, weights = roots_legendre(512)
        points = radius * nodes
        density = radius * weights * basis._untilted(points)
        integrand = np.array([(-points)**r for r in range(1, degree + 1)]) * density
    for j in modes:
        normalizer = kernel_transform(float(j))[0]
        if not np.isfinite(normalizer) or abs(normalizer) < 1e-15:
            raise ValueError(f"kernel normalizer at harmonic {j} is too small for numerical evaluation")
        moments = np.empty(degree + 1, dtype=complex)
        moments[0] = normalizer
        if degree:
            moments[1:] = integrand @ np.exp(-1j * j * points)
        series[j] = _reciprocal_moment_series(moments)
        if j and not asymmetric:
            series[-j] = series[j].conj()
    return basis


def _make_basis(interval, tilt, modes, degree):
    harmonics = sorted(set(abs(j) for j in modes) - {0})
    radius = (1 + 2 * len(harmonics)) * (degree + 1)

    def transform(frequencies):
        spectrum = AtomicKernel.ft_up(frequencies, nprod=50)
        for j in harmonics:
            spectrum *= AtomicKernel.ft_scupa(frequencies, a=j / (2 * np.pi), nprod=50)
        return spectrum

    return _make_atom(interval, tilt, radius, degree, [0, *harmonics], transform)


def _make_harmonic_basis(interval, tilt, channels, family):
    # A signed tup reproduces one mode. An even scup can serve both signs.
    degrees = {}
    for j, polynomial in channels.items():
        mode = abs(j) if family == "scup" else j
        degrees[mode] = max(degrees.get(mode, 0), len(polynomial) - 1)

    atoms = {}
    for j, degree in degrees.items():
        asymmetric = bool(j) and family == "tup"
        if j == 0:
            transform = partial(AtomicKernel.ft_up, nprod=50)
        else:
            fourier = AtomicKernel.ft_tupa if asymmetric else AtomicKernel.ft_scupa
            transform = partial(fourier, a=j / (2 * np.pi), nprod=50)
        radius = (1 if j == 0 or asymmetric else 2) * (degree + 1)
        atoms[j] = _make_atom(interval, tilt, radius, degree, [j], transform,
                              asymmetric=asymmetric)
        if j and family == "scup":
            atoms[-j] = atoms[j]
    return _HarmonicBasis(interval, tilt, family, MappingProxyType(atoms))


def _check_points(x, interval):
    left, right = interval
    if np.any(~np.isfinite(x) | (x < left) | (x > right)):
        raise ValueError("evaluation points must belong to the expansion interval")


@dataclass(frozen=True, eq=False)
class _ExactExpansion:
    """A finite expansion with shift indices ``k`` and weights ``coeffs``."""

    basis: _ExactBasis | OperatorAtom
    interval: tuple
    k: np.ndarray
    _scaled_coeffs: np.ndarray = field(repr=False)
    h: float = 1.0

    @property
    def coeffs(self):
        """Numerical weights multiplying ``basis(x-h*k)``."""
        if isinstance(self.basis, OperatorAtom):
            return self._scaled_coeffs.copy()
        return np.exp(self.basis.tilt * self.k) * self._scaled_coeffs

    def __call__(self, x):
        """Evaluate the sum at points on the expansion interval."""
        x = np.asarray(x, dtype=float)
        _check_points(x, self.interval)
        points = x.ravel()
        values = np.empty(points.shape, dtype=self._scaled_coeffs.dtype)
        operator_atom = isinstance(self.basis, OperatorAtom)
        evaluate = self.basis if operator_atom else self.basis._untilted
        for start in range(0, len(points), 256):
            batch = slice(start, start + 256)
            atoms = evaluate(points[batch, None] - self.h * self.k)
            values[batch] = atoms @ self._scaled_coeffs
            if not operator_atom:
                values[batch] *= np.exp(self.basis.tilt * points[batch])
        values = values.reshape(x.shape)
        return values[()] if values.ndim == 0 else values


@dataclass(frozen=True, eq=False)
class _HarmonicBasis:
    interval: tuple
    tilt: float
    family: str
    _atoms: Mapping[int, _ExactBasis] = field(repr=False)


@dataclass(frozen=True, eq=False)
class _HarmonicExpansion:
    basis: _HarmonicBasis
    interval: tuple
    components: Mapping[int, _ExactExpansion] = field(repr=False)
    _real: bool = field(repr=False)

    def __call__(self, x):
        """Evaluate the sum of the harmonic shift expansions."""
        x = np.asarray(x, dtype=float)
        _check_points(x, self.interval)
        values = sum((part(x) for part in self.components.values()), np.zeros(x.shape))
        if self._real:
            values = np.real(values)
        return values[()] if np.ndim(values) == 0 else values


def _shift_indices(interval, support, h=1.0):
    left, right = interval
    a, b = support
    return np.arange(math.floor((left - b) / h) + 1, math.ceil((right - a) / h))


def _appell_weights(polynomial, series, nodes):
    result = np.zeros(nodes.shape, dtype=complex)
    derivative = polynomial
    for q in series[:len(polynomial)]:
        result += q * np.polynomial.polynomial.polyval(nodes, derivative)
        derivative = np.polynomial.polynomial.polyder(derivative)
    return result


def _finish_expansion(weights, k, real, interval, basis, *, h=1.0):
    if real:
        weights = weights.real.copy()
    k.flags.writeable = False
    weights.flags.writeable = False
    return _ExactExpansion(basis, interval, k, weights, h)


def _expand_atom(channels, real, interval, basis):
    k = _shift_indices(interval, basis.support)
    weights = np.zeros(k.shape, dtype=complex)
    for j, polynomial in channels.items():
        weights += np.exp(1j * j * k) * _appell_weights(polynomial, basis._series[j], k)
    return _finish_expansion(weights, k, real, interval, basis)


def _operator_terms(terms, basis, interval):
    for exponent, polynomial in terms.items():
        # Accept differences from rounding the symbolic operator's roots to floats.
        root = min(basis.roots, key=lambda candidate: abs(candidate - exponent))
        tolerance = 16 * np.finfo(float).eps * abs(root)
        if (abs(root - exponent) > tolerance
                or abs(root-exponent)*max(map(abs, interval)) > 1e-14
                or len(polynomial) > basis.roots[root]):
            raise ValueError("expression contains a mode outside the operator's kernel")
        yield root, polynomial


def _expand_operator(expression, interval, basis, precision, fourier_cutoff):
    terms = _finite_terms(expression)
    matched = list(_operator_terms(terms, basis, interval))
    real = _is_real(terms)
    if basis.method == "cascade":
        if fourier_cutoff is not None:
            raise ValueError("fourier_cutoff requires an OperatorAtom with method='fourier'")
        from ._operator_controlled import ControlledExpansion

        backend = basis._cascade_backend(precision)
        return ControlledExpansion(backend, matched, real, interval, backend.shift_indices(interval))
    k = _shift_indices(interval, basis.support, basis.h)
    if precision is not None:
        from ._operator_controlled import ControlledExpansion, OperatorPrecision, _context_lock

        cutoff = math.pi / basis.h if fourier_cutoff is None else float(fourier_cutoff)
        if not math.isfinite(cutoff) or cutoff <= 0:
            raise ValueError("fourier_cutoff must be finite and positive")
        key = precision, cutoff
        with _context_lock:
            backends = basis._precision_backends
            if key not in backends:
                if len(backends) == 4:
                    backends.pop(next(iter(backends)))
                backends[key] = OperatorPrecision(basis, precision, cutoff)
            return ControlledExpansion(backends[key], matched, real, interval, k)
    if fourier_cutoff is not None:
        raise ValueError("fourier_cutoff requires precision")

    nodes = basis.h * k
    weights = np.zeros(k.shape, dtype=complex)
    for root, polynomial in matched:
        moments = basis._tilted_moments(root, len(polynomial) - 1)
        if not np.all(np.isfinite(moments)) or abs(moments[0]) < 1e-15:
            raise ValueError(f"operator atom cannot reproduce mode {root}: singular numerical normalizer")
        series = _reciprocal_moment_series(moments)
        weights += np.exp(root * nodes) * _appell_weights(polynomial, series, nodes)
    return _finish_expansion(weights, k, real, interval, basis, h=basis.h)


def _interval(interval, basis):
    if interval is None:
        if basis is None or isinstance(basis, OperatorAtom):
            raise ValueError("interval is required when there is no previous expansion interval")
        interval = basis.interval
    left, right = map(float, interval)
    if not (math.isfinite(left) and math.isfinite(right) and left < right):
        raise ValueError("interval must have finite, increasing endpoints")
    return left, right


def exact(expression, interval=None, *, basis=None, family=None, precision=None,
          fourier_cutoff=None):
    """Reproduce an ``ExpPoly`` on a finite interval with atomic shifts.

    The supported exponents are ``sigma + i*j`` for a common real ``sigma``
    and integer harmonics ``j``. Coefficients follow from exact reproduction
    identities, while the atom and its Appell weights are evaluated numerically.
    Large degrees or harmonics can make the numerical evaluation ill-conditioned.

    With the default ``family="combined"``, the callable result exposes ``k``,
    ``coeffs`` and a callable ``basis`` for a single composite atom. Choose
    ``family="tup"`` or ``family="scup"`` for separate harmonic expansions.
    The result's ``components[j]`` then exposes the callable atom, shift
    indices and coefficients for signed mode ``j``. Mode zero uses ``up``.

    For every family, pass the result's ``basis`` to reuse its atoms and
    moments, for example for a derivative. Omitted ``interval`` and ``family``
    are inherited from the basis when it is supplied.

    With ``basis=OperatorAtom.from_operator(P, h=..., a=...)``, give ``interval``
    explicitly. The expression can be any linear combination of modes of
    ``P(D)`` within their root multiplicities. The result uses spacing ``h``
    and coefficients multiplying ``basis(x-h*k)``. ``family`` is omitted.

    For an ``OperatorAtom``, set ``precision`` in decimal digits to evaluate
    the finite sum with exponentially tilted kernels in ball arithmetic
    (requires ``pywaf[certified]``). ``fourier_cutoff`` is the physical angular
    frequency cutoff of the inverse series, defaulting to ``pi/h``. This
    path checks the sampled sum against the operator mode and raises if it
    differs by more than ``1e-12 * max(1, abs(mode(x)))``. Evaluations return
    NumPy numbers and ``coeffs`` contains the high-precision weights.

    With ``method="cascade"`` on the basis, the finite sum uses the cascade
    samples. It inherits the atom's working precision unless ``precision``
    is given here. Omit ``fourier_cutoff``. Grid and window errors remain in
    the result. Check convergence by reducing ``cascade_step`` or decreasing
    ``cascade_tail_tol`` (or increasing an explicit ``cascade_window``).
    """
    if isinstance(basis, OperatorAtom):
        if family is not None:
            raise ValueError("family must be omitted with an OperatorAtom basis")
        return _expand_operator(expression, _interval(interval, basis), basis, precision,
                                fourier_cutoff)
    if precision is not None or fourier_cutoff is not None:
        raise ValueError("precision and fourier_cutoff require an OperatorAtom basis")
    tilt, channels, real = _channels(expression)
    degree = max((len(p) - 1 for p in channels.values()), default=0)
    if basis is not None and not isinstance(basis, (_ExactBasis, _HarmonicBasis)):
        raise TypeError("basis must be an OperatorAtom or come from a previous exact() result")
    basis_family = basis.family if isinstance(basis, _HarmonicBasis) else "combined"
    if family is None:
        family = basis_family
    if family not in ("combined", "tup", "scup"):
        raise ValueError("family must be 'combined', 'tup' or 'scup'")
    if basis is not None and basis_family != family:
        raise ValueError("family does not match the supplied basis")
    interval = _interval(interval, basis)
    if family != "combined":
        if basis is None:
            basis = _make_harmonic_basis(interval, tilt, channels, family)
        elif channels and (tilt != basis.tilt or any(
            j not in basis._atoms or len(p) > len(basis._atoms[j]._series[j])
            for j, p in channels.items()
        )):
            raise ValueError("basis does not cover the expression's tilt, harmonics and degree")
        parts = {j: _expand_atom({j: p}, real and j == 0, interval, basis._atoms[j])
                 for j, p in channels.items()}
        return _HarmonicExpansion(basis, interval, MappingProxyType(parts), real)
    if basis is None:
        basis = _make_basis(interval, tilt, channels, degree)
    elif channels and (tilt != basis.tilt or any(
        j not in basis._series or len(p) > len(basis._series[j]) for j, p in channels.items()
    )):
        raise ValueError("basis does not cover the expression's tilt, harmonics and degree")

    return _expand_atom(channels, real, interval, basis)
