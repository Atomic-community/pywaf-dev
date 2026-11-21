"""Ball evaluation of the operator Fourier product and tilted shift sums."""

import math
from collections import OrderedDict
from functools import cached_property
from fractions import Fraction
from operator import index

import numpy as np

from ._fourier_controlled import _context_lock, acb, arb, ctx, fmpq


def _sinc_series(z, degree):
    if degree == 0:
        return [z.sinc()]
    if z.is_zero():
        return [acb(0) if n % 2 else acb((-1)**(n//2)) / math.factorial(n+1)
                for n in range(degree + 1)]
    iz = acb(0, 1) * z
    return [((acb(0, 1)**n * iz.hypgeom_1f1(n+1, n+2))
             + (acb(0, -1)**n * (-iz).hypgeom_1f1(n+1, n+2))) / (2 * math.factorial(n+1))
            for n in range(degree + 1)]


def _multiply(left, right):
    return [sum(left[k] * right[n-k] for k in range(n+1)) for n in range(len(left))]


def _log_series(series):
    result = [acb(0)]
    for n in range(1, len(series)):
        result.append((series[n] - sum(k * result[k] * series[n-k]
                                       for k in range(1, n))/n) / series[0])
    return result


def _exp_series(series):
    result = [series[0].exp()]
    for n in range(1, len(series)):
        result.append(sum(k * series[k] * result[n-k] for k in range(1, n+1)) / n)
    return result


def _with_error(value, error):
    error = arb(0, error.abs_upper())
    return value + acb(error, error)


class _FourierProduct:
    """Evaluate the normalized physical Fourier transform ``hat(phi)/h``."""

    _degree = 96

    def __init__(self, atom, error):
        self.half_step = arb(atom.h) / 2
        self.ratio = 1 / arb(atom.a)
        self.centers = [(acb(0, 1) * acb(root) * self.half_step, m)
                        for root, m in atom.roots.items()]
        self.error = arb(error)
        self.order = atom.order

    @cached_property
    def _normalizers(self):
        return [z.sinc() for z, _ in self.centers]

    @cached_property
    def _zero_distance(self):
        # d bounds |z - k*pi| / |k| simultaneously for all k != 0.
        radius = max(z.abs_upper() for z, _ in self.centers)
        count = max(1, int(math.ceil(2 * float(radius / arb.pi()))))
        distances = [(arb.pi() - radius / (count+1)).lower()]
        distances.extend((abs(z - k*arb.pi()) / abs(k)).lower()
                         for z, _ in self.centers for k in range(-count, count+1) if k)
        return min(distances)

    @cached_property
    def _tail_coefficients(self):
        degree = self._degree
        sums = [acb(0) for _ in range(degree+1)]
        for z, m in self.centers:
            logarithm = _log_series(_sinc_series(z, degree))
            sums = [total + m*c for total, c in zip(sums, logarithm)]
        return [sums[0]] + [sums[n] / (1 - self.ratio**n) for n in range(1, degree+1)]

    def series(self, omega, degree=0):
        # The formal variable is the increment in physical angular frequency.
        w = self.half_step * omega
        disk = arb(1)/64 if degree else arb(0)
        scale = arb(1)
        head = [acb(1)] + [acb(0)] * degree
        p = self._degree + 1
        for iteration in range(4096):
            r = (w.abs_upper() + disk*self.half_step) * scale / self._zero_distance
            # Euler's product gives |c_n| <= 2*zeta(n)/(n*d**n), n >= 2.
            if r < arb(1):
                remainder = (4*self.order * r**p / (p*(1-self.ratio**p)*(1-r))).abs_upper()
                if remainder < self.error:
                    break
            for (z, multiplicity), normalizer in zip(self.centers, self._normalizers):
                coeffs = _sinc_series(z + w*scale, degree)
                factor = [c * (self.half_step*scale)**n / normalizer
                          for n, c in enumerate(coeffs)]
                for _ in range(multiplicity):
                    head = _multiply(head, factor)
            scale *= self.ratio
        else:
            raise ValueError(
                'controlled Fourier product needs more than 4096 refinement '
                'levels; use a less near-unit dilation or a cascade window')

        tail = [acb(0)] * (degree+1)
        for coefficient in reversed(self._tail_coefficients):
            for j in range(degree, 0, -1):
                tail[j] = tail[j] * (w*scale) + tail[j-1] * (self.half_step*scale)
            tail[0] = tail[0] * (w*scale) + coefficient
        for j in range(degree+1):
            tail[j] = _with_error(tail[j], remainder / disk**j if j else remainder)
        return _multiply(head, _exp_series(tail))

    def value(self, omega):
        return self.series(omega)[0]


def _bits(precision):
    digits = index(precision)
    if digits < 16:
        raise ValueError("precision must be at least 16 decimal digits")
    return math.ceil((digits+8) * math.log2(10))


def fourier_controlled(atom, omega, *, atol, precision):
    omega = np.asarray(omega, dtype=object)
    if not math.isfinite(atol) or atol <= 0:
        raise ValueError("atol must be finite and positive")
    if any(not (math.isfinite(complex(w).real) and math.isfinite(complex(w).imag))
           for w in omega.flat):
        raise ValueError("Fourier arguments must be finite")
    values = np.empty(omega.shape, dtype=complex)
    errors = np.empty(omega.shape, dtype=float)
    with _context_lock, ctx.workprec(_bits(precision)):
        tolerance = arb(fmpq(atol.numerator, atol.denominator)) if isinstance(atol, Fraction) else arb(float(atol))
        model = _FourierProduct(atom, min(tolerance / 8, arb("1e-36")))
        for j in np.ndindex(omega.shape):
            argument = omega[j]
            if isinstance(argument, Fraction):
                argument = acb(fmpq(argument.numerator, argument.denominator))
            else:
                argument = acb(argument.item() if isinstance(argument, np.generic) else argument)
            value = model.value(argument)
            values[j] = complex(float(value.real.mid()), float(value.imag.mid()))
            errors[j] = math.nextafter(float((value - acb(values[j])).abs_upper()), math.inf)
    if np.any(~np.isfinite(errors) | (errors > atol)):
        raise ArithmeticError("could not enclose the normalized transform to the requested atol")
    return (values[()], errors[()]) if omega.ndim == 0 else (values, errors)


def _tilted_weights(model, root, degree):
    coeffs = model.series(acb(0, -1)*root, degree)
    normalizer = coeffs[0]
    if normalizer.contains(0):
        raise ValueError(f"operator atom cannot reproduce mode {root}: singular numerical normalizer")
    # Relative moments of the tilted atom, with powers of -t for Appell.
    series = [acb(0, -1)**j*c/normalizer for j, c in enumerate(coeffs)]
    reciprocal = [acb(1)]
    for j in range(1, degree+1):
        reciprocal.append(-sum(series[r]*reciprocal[j-r] for r in range(1, j+1)))
    return normalizer, reciprocal


class _TiltedGrid:
    """Evaluate shifted sums of the preweighted atom on lattice phases."""

    def __init__(self, model, root, degree, atom, cutoff):
        self.step = arb(atom.h)
        # Compute the support radius from the binary inputs in ball arithmetic.
        a = arb(atom.a)
        self.radius = self.step * atom.order * a / (2*(a-1))
        self.root = acb(root)
        self.degree = degree
        slot_ratio = 2*atom.support[1]/atom.h + 2
        # A -> 1 makes the compact support and the phase lattice grow like
        # 1/(A-1).  Refuse an allocation that would exhaust the process
        # before Arb has a chance to provide a certified answer.
        if not math.isfinite(slot_ratio) or slot_ratio > 2**20:
            raise ValueError(
                'controlled operator evaluation needs too many phase slots; '
                'use a coarser dilation or a finite cascade_window')
        self.slots = 1 << math.ceil(math.log2(slot_ratio))
        self.spacing = 2*arb.pi() / (self.slots*self.step)
        center = acb(0, -1) * self.root
        self.normalizer, self.reciprocal = _tilted_weights(model, self.root, degree)
        count = int(cutoff / float(self.spacing))
        if count > 2**20:
            raise ValueError(
                'controlled operator evaluation needs too many spectral terms; '
                'increase atol or use a finite cascade_window')
        self.spectrum = [model.value(center + self.spacing*j) / self.normalizer
                         for j in range(-count, count+1)]
        self.phases = OrderedDict()

    def moments(self, phase_key):
        if phase_key in self.phases:
            self.phases.move_to_end(phase_key)
            return self.phases[phase_key]
        phase = arb(fmpq(phase_key.numerator, phase_key.denominator))
        grid = [acb(0)] * self.slots
        start = -(len(self.spectrum)//2)
        rotation = (acb(0, 1)*self.spacing*phase).exp()
        factor = rotation**start
        for j, coefficient in enumerate(self.spectrum, start):
            grid[j % self.slots] += coefficient * factor
            factor *= rotation
        values = acb.dft(grid, inverse=True)
        moments = [acb(0)] * (self.degree+1)
        for j, value in enumerate(values):
            t = phase + self.step*(j if j < self.slots//2 else j-self.slots)
            if abs(t) < self.radius:
                for r in range(self.degree+1):
                    moments[r] += (-t)**r * value
        self.phases[phase_key] = moments
        if len(self.phases) > 512:
            self.phases.popitem(last=False)
        return moments


def polynomial_weights(polynomial, reciprocal):
    """Form Q(x) = sum_j q_j P^(j)(x) in ball arithmetic."""
    polynomial = [acb(value) for value in polynomial]
    return [sum(reciprocal[j] * (math.factorial(k+j)//math.factorial(k)) * polynomial[k+j]
                for j in range(len(polynomial)-k)) for k in range(len(polynomial))]


def evaluate_polynomial(coeffs, x):
    value = acb(0)
    for c in reversed(coeffs):
        value = value*x + c
    return value


class OperatorPrecision:
    check_reproduction = True

    def __init__(self, atom, precision, cutoff):
        self.bits = _bits(precision)
        self.cutoff = cutoff
        self.atom = atom
        self.grids = {}

    @cached_property
    def model(self):
        return _FourierProduct(self.atom, min(1e-34, 10.0**(-min(300, self.bits//4))))

    def grid(self, root):
        if root not in self.grids:
            self.grids[root] = _TiltedGrid(self.model, root, self.atom.roots[root]-1,
                                           self.atom, self.cutoff)
        return self.grids[root]


class ControlledExpansion:
    """Shift expansion using Arb internally, with NumPy-compatible evaluations."""

    def __init__(self, backend, terms, real, interval, k):
        self.basis = backend.atom
        self.interval = interval
        self.h = self.basis.h
        self.k = k
        self.k.flags.writeable = False
        self._backend = backend
        self._real = real
        with _context_lock, ctx.workprec(backend.bits):
            self._terms = []
            for root, polynomial in terms:
                if real and root.imag < 0:
                    continue
                grid = backend.grid(root)
                self._terms.append((grid, polynomial_weights(polynomial, grid.reciprocal), polynomial))

    @property
    def coeffs(self):
        """Arb/Acb weights of the translates ``basis(x-h*k)``."""
        with _context_lock, ctx.workprec(self._backend.bits):
            step = arb(self.h)
            values = np.empty(self.k.shape, dtype=object)
            for j, k in enumerate(self.k):
                x = step * int(k)
                values[j] = self._sum_at(x, lambda grid, weights, _: (
                    evaluate_polynomial(weights, x) / grid.normalizer))
        return values

    def _sum_at(self, x, evaluate):
        total = acb(0)
        for grid, coeffs, polynomial in self._terms:
            term = (grid.root*x).exp() * evaluate(grid, coeffs, polynomial)
            if self._real:
                total += term.real if grid.root.imag.is_zero() else 2 * term.real
            else:
                total += term
        return total.real if self._real else total

    def __call__(self, x):
        """Evaluate the actual finite sum at points on the expansion interval."""
        from ._exact_decomposition import _check_points

        x = np.asarray(x, dtype=float)
        _check_points(x, self.interval)
        values = np.empty(x.shape, dtype=float if self._real else complex)
        spacing = Fraction.from_float(self.h)
        with _context_lock, ctx.workprec(self._backend.bits):
            for index_ in np.ndindex(x.shape):
                point = float(x[index_])
                phase = Fraction.from_float(point) % spacing
                point = arb(point)

                def evaluate(grid, coeffs, _):
                    moments = grid.moments(phase)
                    return sum(moments[r] * sum(math.comb(p, r)*coeffs[p]*point**(p-r)
                                                for p in range(r, len(coeffs)))
                               for r in range(len(coeffs)))

                value = self._sum_at(point, evaluate)
                # Check that Fourier-series inversion suffices at the queried
                # point. The value above comes only from sampled atom translates.
                if self._backend.check_reproduction:
                    target = self._sum_at(point, lambda _, weights, polynomial:
                                          evaluate_polynomial(polynomial, point))
                    if not abs(value-target) < arb("1e-12") * max(arb(1), abs(target)):
                        raise ArithmeticError("shift sum did not converge; increase precision or fourier_cutoff")
                values[index_] = (float(value.mid()) if self._real else
                                  complex(float(value.real.mid()), float(value.imag.mid())))
        return values[()] if values.ndim == 0 else values
