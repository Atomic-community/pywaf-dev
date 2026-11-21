"""Atomic generalized Taylor partial sums on [-1, 1]."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import lcm

import numpy as np
from scipy.signal import convolve

from ._ch_controlled import _as_fraction
from .dyadic import _check_level, _integer, table
from .kernel import AtomicKernel


def _integer_data(values):
    denominator = lcm(*(value.denominator for value in values))
    return tuple(value.numerator*(denominator//value.denominator)
                 for value in values), denominator


@lru_cache(maxsize=16)
def _derivative_grid(level, order):
    """Sample up^(order) / 2**(order*(order+1)/2) on the dyadic grid."""
    base, denominator = _integer_data(table(1, level-order))
    positive, negative = base[:-1], tuple(-value for value in base[:-1])
    values = [value for cell in range(1 << order)
              for value in (negative if cell.bit_count() % 2 else positive)]
    return (*values, 0), denominator


@lru_cache(maxsize=12)
def _float_grid(level, order):
    kernel, denominator = _derivative_grid(level, order)
    return np.array([value/denominator for value in kernel])


def _grid_sums(points, centers, weights, kernel, radius):
    for point in points:
        lo = bisect_right(centers, point-radius)
        hi = bisect_left(centers, point+radius)
        yield sum(weights[i]*kernel[point-centers[i]+radius] for i in range(lo, hi))


def _add_level(stencil, weights, order, resolution):
    if order == 0:
        for shift, weight in zip((-resolution, 0, resolution), weights):
            stencil[shift] = stencil.get(shift, Fraction(0))+weight
        return

    integers, denominator = _integer_data(weights)
    layer = list(integers)
    # The normalized derivative samples of this shift lattice form a
    # lower-triangular Thue–Morse convolution. Invert the whole block,
    # including the right endpoint, with stride-wise prefix sums.
    for j in range(order):
        stride = 1 << j
        for i in range(stride, len(layer)):
            layer[i] += layer[i-stride]
    offset = resolution >> order
    for i, weight in enumerate(layer):
        if weight:
            shift = (2*i-1)*offset
            stencil[shift] = stencil.get(shift, Fraction(0))+Fraction(weight, denominator)


@lru_cache(maxsize=1)
def _fourier_data():
    frequencies = np.pi*np.arange(1, 513)
    return frequencies, AtomicKernel.ft_up(frequencies, 60)


@dataclass(frozen=True)
class GeneralizedTaylorSeries:
    """An atomic generalized Taylor partial sum on [-1, 1].

    Use :func:`generalized_taylor` to construct it from derivative data.
    """

    max_order: int
    _centers: tuple
    _weights: tuple
    _denominator: int

    @property
    def shifts(self):
        """Exact centers of the merged translates of up."""
        return tuple(Fraction(center, 1 << self.max_order) for center in self._centers)

    @property
    def coefficients(self):
        """Exact weights of the merged translates of up."""
        return tuple(Fraction(weight, self._denominator) for weight in self._weights)

    def _on_grid(self, points, level, order, exact):
        if order > level or not self._centers:
            return np.full(len(points), Fraction(0) if exact else 0., dtype=object if exact else float)
        radius = 1 << level
        centers = tuple(center << (level-self.max_order) for center in self._centers)
        kernel, denominator = _derivative_grid(level, order)
        scale = Fraction(1 << (order*(order+1)//2), denominator*self._denominator)
        if exact or len(points) < 32:
            sums = _grid_sums(points, centers, self._weights, kernel, radius)
            return np.array([scale*value for value in sums], dtype=object if exact else float)

        # A uniform dyadic lattice lets all point evaluations share one
        # convolution (SciPy selects direct convolution or FFT by size).
        dense = np.zeros(centers[-1]-centers[0]+1)
        dense[np.asarray(centers)-centers[0]] = [weight/self._denominator for weight in self._weights]
        sums = convolve(dense, _float_grid(level, order), method='auto')
        indices = points-centers[0]+radius
        active = (0 <= indices) & (indices < len(sums))
        values = np.zeros(len(points))
        values[active] = np.ldexp(sums[indices[active]], order*(order+1)//2)
        return values

    def _fourier_sums(self, points, order):
        centers = np.array(self._centers, dtype=float)/(1 << self.max_order)
        weights = np.array([value/self._denominator for value in self._weights])
        lo = np.searchsorted(centers, points-1, side='right')
        hi = np.searchsorted(centers, points+1, side='left')
        values = np.zeros(len(points))
        if order == 0:
            prefix = np.r_[0., np.cumsum(weights)]
            values += (prefix[hi]-prefix[lo])/2

        # For each mode the phase of a translate factors into a sample
        # phase and a shift phase. Prefix sums give the modes of exactly
        # the translates active at each sample, without periodic aliases.
        frequencies, spectrum = _fourier_data()
        differentiated = spectrum*(1j*frequencies)**order
        width = max(1, min(32, 262144//max(len(centers), len(points), 1)))
        for start in range(0, len(frequencies), width):
            block = slice(start, start+width)
            freq = frequencies[block]
            shift_modes = np.exp(-1j*np.outer(centers, freq))
            prefix = np.vstack((np.zeros(len(freq)), np.cumsum(weights[:, None]*shift_modes, axis=0)))
            active_modes = prefix[hi]-prefix[lo]
            sample_modes = np.exp(1j*np.outer(points, freq))
            values += np.sum(active_modes*sample_modes*differentiated[block], axis=1).real
        return values

    def _folded_sums(self, points, order):
        centers = np.array(self.shifts, dtype=float)
        weights = np.array(self.coefficients, dtype=float)
        values = np.zeros(len(points))
        frequencies, spectrum = _fourier_data()
        width = 1 << self.max_order
        for i, x in enumerate(points):
            lo = bisect_right(centers, x-1)
            hi = bisect_left(centers, x+1)
            x_exact = Fraction(float(x))
            arguments = []
            signed_weights = []
            # Fold exactly at derivative cell boundaries before converting
            # the local coordinate to float for Fourier evaluation.
            for j in range(lo, hi):
                position = (x_exact-Fraction(self._centers[j], width)+1)*(1 << order)
                cell = position//2
                local = position-2*cell-1
                if abs(local) < 1:
                    arguments.append(float(local))
                    signed_weights.append((-1 if cell.bit_count() % 2 else 1)*weights[j])
            for start in range(0, len(arguments), 1024):
                block = slice(start, start+1024)
                samples = .5+np.cos(np.outer(arguments[block], frequencies))@spectrum
                values[i] += samples@signed_weights[block]
        return np.ldexp(values, order*(order+1)//2)

    def __call__(self, x, *, derivative=0, exact=False):
        """Evaluate values or derivatives on [-1, 1].

        exact=True returns Fractions at dyadic coordinates. Ordinary calls
        return floats, using a shared convolution when points lie on a
        moderate dyadic grid and Fourier evaluation elsewhere.
        """
        order = _integer(derivative, 'derivative', 0)
        if exact:
            x = np.asarray(x, dtype=object)
            points = [_as_fraction(point, 'x') for point in x.flat]
            if any(abs(point) > 1 for point in points):
                raise ValueError('x must lie in [-1, 1]')
            if any(point.denominator.bit_count() != 1 for point in points):
                raise ValueError('exact evaluation requires dyadic coordinates')
            level = max(self.max_order, max((point.denominator.bit_length()-1 for point in points), default=0))
            _check_level(level)
            values = self._on_grid([int(point*(1 << level)) for point in points], level, order, True)
        else:
            x = np.asarray(x, dtype=float)
            if not np.all((x >= -1) & (x <= 1)):
                raise ValueError('x must be finite and lie in [-1, 1]')
            points = x.ravel()
            level = max(self.max_order, 12)
            lattice = np.ldexp(points, level)
            if np.all(lattice == np.rint(lattice)):
                numerators = lattice.astype(np.int64)
                # Common trailing bits determine the coarsest useful lattice.
                combined = int(np.bitwise_or.reduce(np.abs(numerators), initial=1 << (level-self.max_order)))
                trim = (combined & -combined).bit_length()-1
                values = self._on_grid(numerators >> trim, level-trim, order, False)
            elif order <= 1:
                values = self._fourier_sums(points, order)
            else:
                values = self._folded_sums(points, order)
        return values.item() if x.ndim == 0 else values.reshape(x.shape)


# Keep the old name available when loading pickled partial sums.
_GeneralizedTaylor = GeneralizedTaylorSeries


def generalized_taylor(jet, max_order) -> GeneralizedTaylorSeries:
    """Construct an atomic generalized Taylor partial sum on [-1, 1].

    jet(order, x) returns the derivative of the indicated order at the
    exact Fraction node x. For order 0 the nodes are -1, 0, 1. For order n
    >= 1 they are k / 2**(n-1) in [-1, 1]. Returned values must be finite
    real numbers. Rational data are retained exactly, including binary
    floats interpreted as their supplied values.

    The returned GeneralizedTaylorSeries is callable as
    series(x, derivative=0, exact=False) and
    exposes the merged translates as series.shifts and series.coefficients.
    The partial sum interpolates the prescribed data. Convergence as
    max_order grows requires additional bounds on the input derivatives.
    """
    maximum = _integer(max_order, 'max_order', 0)
    _check_level(maximum)
    if not callable(jet):
        raise TypeError('jet must be callable as jet(order, x)')
    resolution = 1 << maximum
    stencil = {}
    # Each shift lattice has zero data at higher orders. Back substitution
    # and inversion of the diagonal blocks avoid constructing cardinal functions.
    for order in reversed(range(maximum+1)):
        spacing = resolution >> max(order-1, 0)
        nodes = range(-resolution, resolution+1, spacing)
        scale = 1 << (order*(order+1)//2)
        residuals = [_as_fraction(jet(order, Fraction(node, resolution)), 'jet value')/scale
                     for node in nodes]
        if stencil:
            centers = tuple(sorted(stencil))
            weights, denominator = _integer_data([stencil[center] for center in centers])
            kernel, atom_denominator = _derivative_grid(maximum, order)
            residuals = [target-Fraction(value, denominator*atom_denominator)
                         for target, value in zip(residuals, _grid_sums(nodes, centers, weights, kernel, resolution))]
        _add_level(stencil, residuals, order, resolution)
    centers = tuple(sorted(center for center, weight in stencil.items() if weight))
    weights, denominator = _integer_data([stencil[center] for center in centers])
    return GeneralizedTaylorSeries(maximum, centers, weights, denominator)
