"""Atomic functions matched to constant-coefficient operators."""

import math
from functools import cached_property
from operator import index
from types import MappingProxyType

import numpy as np
from scipy.special import roots_legendre

from ._exppoly import ExpPoly


class OperatorAtom:
    """Compact real atom for an operator specified by its roots and multiplicities.

    ``h`` is the shift spacing in physical coordinates and ``a > 1`` is the
    dilation. The first box factor has width ``h`` for every dilation, so its
    Fourier zeros match the translate lattice. The atom has integral ``h``
    and support radius ``order * h * a / (2 * (a - 1))``.

    ``fourier_controlled`` includes a bound for the tail of the Fourier
    product. It can also evaluate long products for dilations close to one.

    Select ``method="cascade"`` to evaluate the atom with a spatial FDE
    cascade and degree-seven interpolation (requires ``pywaf[certified]``).
    ``precision`` is the number of working decimal digits, default 60.
    ``cascade_step`` defaults to ``h/32``. By default, the work radius is
    selected from a bound on the lattice tails of the normalized tilted
    moments, with ``cascade_tail_tol=1e-20``. If the bound cannot be applied,
    the cascade uses the full support. Supply ``cascade_window`` to set the
    radius manually. The tolerance bounds each exact tail, separate from
    interpolation, accumulated cropping and rounding errors. Evaluations
    return NumPy numbers.
    """

    def __init__(self, roots, *, h=1.0, a=2.0, leading_coefficient=1.0,
                 method="fourier", precision=60, cascade_step=None, cascade_window=None,
                 cascade_tail_tol=None):
        self._h = float(h)
        if not math.isfinite(self.h) or self.h <= 0:
            raise ValueError("h must be finite and positive")
        self._a = float(a)
        if not math.isfinite(self.a) or self.a <= 1:
            raise ValueError("a must be finite and greater than one")
        leading_coefficient = float(leading_coefficient)
        if not math.isfinite(leading_coefficient) or leading_coefficient == 0:
            raise ValueError("the operator leading coefficient must be finite and nonzero")
        roots = {complex(root): index(m) for root, m in roots.items()}
        if not roots or any(not np.isfinite(root) or m < 1 for root, m in roots.items()):
            raise ValueError("the operator needs finite roots with positive multiplicities")
        if any(roots.get(root.conjugate()) != m for root, m in roots.items()):
            raise ValueError("nonreal roots must occur in conjugate pairs of equal multiplicity")
        self._roots = MappingProxyType(roots)
        repeated = np.repeat(list(roots), list(roots.values()))
        self._rho = self.h * repeated
        self._normalization = np.sinc(0.5j * self._rho / np.pi)
        if np.any(~np.isfinite(self._normalization) | (np.abs(self._normalization) < 1e-15)):
            raise ValueError("a scaled operator root is singular for the atom")
        self._operator = leading_coefficient * np.poly(repeated).real[::-1]
        mask = np.array([1.0])
        for root, normalizer in zip(self._rho, self._normalization):
            mask = np.convolve(mask, np.array([np.exp(-root/2), -np.exp(root/2)]) / normalizer)
        self._offsets = (self.a / 2) * self.h * np.arange(-self.order, self.order + 1, 2)
        self._mask = (self.a * leading_coefficient / self.h**self.order) * mask.real
        if method not in ("fourier", "cascade"):
            raise ValueError("method must be 'fourier' or 'cascade'")
        if method == "fourier" and any(value is not None for value in
                                       (cascade_step, cascade_window, cascade_tail_tol)):
            raise ValueError("cascade options require method='cascade'")
        self._method = method
        self._precision = index(precision)
        if self._precision < 16:
            raise ValueError("precision must be at least 16 decimal digits")
        self._cascade_step = self.h / 32 if cascade_step is None else float(cascade_step)
        if not math.isfinite(self._cascade_step) or self._cascade_step <= 0:
            raise ValueError("cascade_step must be finite and positive")
        self._cascade_window = None if cascade_window is None else float(cascade_window)
        if self._cascade_window is not None and (
            not math.isfinite(self._cascade_window) or self._cascade_window < self.order*self.h/2
        ):
            raise ValueError("cascade_window must be finite and cover the first mask kernel")
        if cascade_window is not None and cascade_tail_tol is not None:
            raise ValueError("choose either cascade_window or cascade_tail_tol")
        self._cascade_tail_tol = 1e-20 if cascade_tail_tol is None else float(cascade_tail_tol)
        if not 0 < self._cascade_tail_tol < 1:
            raise ValueError("cascade_tail_tol must be between zero and one")

    @classmethod
    def from_operator(cls, polynomial, *, h=1.0, a=2.0, method="fourier",
                      precision=60, cascade_step=None, cascade_window=None,
                      cascade_tail_tol=None):
        """Build from a real univariate SymPy polynomial in ``D``.

        Requires the ``symbolic`` extra. Use exact coefficients such as
        ``sympy.Rational(1, 3)`` to preserve root multiplicities. The regular
        constructor accepts a root-to-multiplicity mapping without SymPy.
        """
        import sympy as sp

        if not isinstance(polynomial, sp.Poly):
            polynomial = sp.sympify(polynomial)
            variables = polynomial.free_symbols
            if len(variables) != 1 or not polynomial.is_polynomial(*variables):
                raise ValueError("expected a nonconstant univariate polynomial in D")
            polynomial = sp.Poly(polynomial, *variables)
        if len(polynomial.gens) != 1 or polynomial.degree() < 1:
            raise ValueError("expected a nonconstant univariate polynomial in D")
        if any(coefficient.is_real is not True or coefficient.is_finite is not True
               for coefficient in polynomial.all_coeffs()):
            raise ValueError("operator coefficients must be finite and real")
        # Square-free factorization preserves multiplicities before approximation.
        leading, factors = polynomial.sqf_list()
        roots = {complex(root): m for factor, m in factors for root in factor.nroots(n=30)}
        if sum(roots.values()) != polynomial.degree():
            raise ValueError("distinct operator roots could not be represented numerically")
        return cls(roots, h=h, a=a, leading_coefficient=leading, method=method,
                   precision=precision, cascade_step=cascade_step, cascade_window=cascade_window,
                   cascade_tail_tol=cascade_tail_tol)

    @classmethod
    def from_fde(cls, spec, *, method="cascade", precision=60, cascade_step=None,
                 cascade_window=None, cascade_tail_tol=None):
        """Build from an FDESpec and verify its operator-matched right mask."""
        from .fde import FDESpec

        if not isinstance(spec, FDESpec):
            raise TypeError('spec must be an FDESpec')
        from fractions import Fraction
        if spec.order == 1 and spec.operator == {1: 1}:
            mass_rhs = sum(Fraction(c) / Fraction(a) for a, _, c in spec.terms)
            if mass_rhs != 0:
                raise ValueError('the first-order mask violates the zero-integral moment condition')
        scales = {float(term[0]) for term in spec.terms}
        if len(scales) != 1:
            raise ValueError('The operator backend requires one common dilation')
        a = scales.pop()
        shifts = [float(term[1]) for term in spec.terms]
        h = (max(shifts)-min(shifts))/(a*spec.order)
        if not math.isfinite(h) or h <= 0:
            raise ValueError('The shifts do not determine a positive operator spacing')
        try:
            import sympy as sp
        except ImportError as error:
            raise ImportError("Install pywaf[symbolic] for OperatorAtom.from_fde.") from error

        variable = sp.Symbol('D')
        polynomial = sum(sp.sympify(coefficient)*variable**order
                         for order, coefficient in spec.operator.items())
        atom = cls.from_operator(
            polynomial, h=h, a=a, method=method, precision=precision,
            cascade_step=cascade_step, cascade_window=cascade_window,
            cascade_tail_tol=cascade_tail_tol,
        )
        if not np.allclose(atom.support, tuple(map(float, spec.support)), rtol=1e-12, atol=0):
            raise ValueError('The support is inconsistent with the operator-matched atom')
        expected = sorted(zip(-atom._offsets, atom._mask))
        supplied = sorted((float(shift), float(coefficient))
                          for _, shift, coefficient in spec.terms)
        if len(expected) != len(supplied):
            raise ValueError('The RHS is not the mask generated by the differential operator')
        locations = np.array([t for t, _ in supplied])/h
        targets = np.array([t for t, _ in expected])/h
        weights = np.array([c for _, c in supplied])
        reference = np.array([c for _, c in expected])
        magnitude = np.max(np.abs(reference))
        if (not np.allclose(locations, targets, rtol=1e-13, atol=1e-13)
                or not np.allclose(weights/magnitude, reference/magnitude,
                                   rtol=1e-14, atol=1e-15)):
            raise ValueError('The RHS is not the mask generated by the differential operator')
        return atom

    @property
    def method(self):
        """Numerical method used for atom values."""
        return self._method

    @property
    def cascade_window(self):
        """Effective cascade radius at the atom's precision, or None for Fourier."""
        return float(self._cascade_backend().window) if self.method == "cascade" else None

    def _cascade_backend(self, precision=None):
        from ._operator_cascade import OperatorCascade
        from ._operator_controlled import _context_lock

        precision = self._precision if precision is None else index(precision)
        key = "cascade", precision
        with _context_lock:
            backends = self._precision_backends
            if key not in backends:
                if len(backends) == 4:
                    backends.pop(next(iter(backends)))
                backends[key] = OperatorCascade(self, precision)
            return backends[key]

    @property
    def h(self):
        """Spacing of the translates in physical coordinates."""
        return self._h

    @property
    def a(self):
        """Dilation in the refinement equation."""
        return self._a

    @property
    def roots(self):
        """Roots of the physical-coordinate operator, with multiplicities."""
        return self._roots

    @property
    def order(self):
        return len(self._rho)

    @property
    def support(self):
        radius = self.h * self._radius
        return -radius, radius

    @property
    def left(self):
        return self.support[0]

    @property
    def right(self):
        return self.support[1]

    @property
    def _radius(self):
        return 0.5 * self.order * (self.a / (self.a - 1))

    def _transform(self, omega):
        omega = np.asarray(omega, dtype=complex)
        values = np.ones(omega.shape, dtype=complex)
        # Keep the dyadic truncation depth in frequency units for all dilations.
        levels = math.ceil(50 * math.log(2) / math.log(self.a))
        if levels > 4096:
            return self.fourier_controlled(omega / self.h)[0]
        scale = 0.5
        for _ in range(levels):
            args = (omega[..., None] * scale + 0.5j * self._rho) / np.pi
            values *= (np.sinc(args) / self._normalization).prod(axis=-1)
            scale /= self.a
        return values

    def fourier_controlled(self, omega, *, atol=1e-13, precision=50):
        """Return ``hat(phi)(omega)/h`` and an absolute error bound.

        Arguments are physical angular frequencies, real or complex. The
        enclosure includes the product tail and rounding to complex128.
        It applies to the binary64 h, a and roots stored on this object.
        Constructor inputs are converted to these binary64 parameters.
        ``precision`` is working precision in decimal digits. Requires
        ``pywaf[certified]``.
        """
        from ._operator_controlled import fourier_controlled

        return fourier_controlled(self, omega, atol=atol, precision=precision)

    @cached_property
    def _precision_backends(self):
        return {}

    @cached_property
    def _fourier_data(self):
        count = max(400, math.ceil(400*self.a))
        if count > 1_000_000:
            raise ArithmeticError("Fourier resolution exceeds the work limit; use method='cascade'")
        frequencies = np.pi * np.arange(1, count+1) / self._radius
        return frequencies / self.h, self._transform(frequencies)

    def __call__(self, x):
        return self.derivative(x)

    def derivative(self, x, derivative=0):
        """Evaluate with respect to physical ``x``.

        Order zero uses the selected method. Positive orders use Fourier
        differentiation.
        """
        derivative = index(derivative)
        if derivative < 0:
            raise ValueError("derivative must be nonnegative")
        if derivative == 0 and self.method == "cascade":
            return self._cascade_backend()(x)
        x = np.asarray(x, dtype=float)
        # For the pure-zero operator, the controlled rational evaluator is
        # both more accurate and substantially cheaper than expanding the
        # FDE recurrence when a is large.  Keep this branch ahead of the
        # generic recurrence (which otherwise fans out exponentially).
        if self.a > 16 and set(self.roots) == {0j}:
            from ._ch_controlled import chan_controlled
            from fractions import Fraction
            factor = 2/self.a
            points = [Fraction.from_float(float(value*factor/self.h)) for value in x.flat]
            values, _ = chan_controlled(points, Fraction.from_float(self.a), self.order,
                                        derivative=derivative, atol=Fraction(1, 10**12),
                                        rational=True)
            scale = Fraction.from_float(factor) * (Fraction.from_float(factor/self.h)
                                                    ** derivative)
            result = np.asarray([float(value * scale) for value in values])
            return result.reshape(x.shape).item() if x.ndim == 0 else result.reshape(x.shape)
        if derivative >= self.order:
            q = derivative - self.order
            result = np.zeros_like(x, dtype=float)
            for offset, coefficient in zip(self._offsets, self._mask):
                result += coefficient * self.a**q * self.derivative(self.a*x-offset, q)
            for r, coefficient in enumerate(self._operator[:-1]):
                if coefficient:
                    result -= coefficient * self.derivative(x, r + q)
            result /= self._operator[-1]
            return result.item() if result.ndim == 0 else result
        values = np.zeros(x.shape)
        inside = np.abs(x) < self.support[1]
        points = x[inside]
        frequencies, spectrum = self._fourier_data
        coefficients = (1j * frequencies)**derivative * spectrum
        result = np.empty(points.shape)
        batch_size = max(1, 2_000_000//len(frequencies))
        for start in range(0, len(points), batch_size):
            batch = slice(start, start + batch_size)
            phase = np.exp(1j * np.outer(points[batch], frequencies))
            result[batch] = ((phase @ coefficients).real + (0.5 if derivative == 0 else 0)) / self._radius
        values[inside] = result
        return values.item() if values.ndim == 0 else values

    def lhs(self, x):
        """Evaluate ``P(D)`` applied to the atom."""
        return sum(c * self.derivative(x, r) for r, c in enumerate(self._operator) if c != 0)

    def rhs(self, x):
        """Evaluate the scaled and shifted right-hand side of the FDE."""
        x = np.asarray(x, dtype=float)
        return self(self.a*x[..., None] - self._offsets) @ self._mask

    def modes(self):
        """Return a real basis of ``ker P(D)`` as ``ExpPoly`` expressions."""
        modes = []
        for root, multiplicity in self.roots.items():
            if root.imag < 0:
                continue
            for degree in range(multiplicity):
                zeros = (0,) * degree
                if root.imag == 0:
                    modes.append(ExpPoly({root: zeros + (1,)}))
                else:
                    modes.append(ExpPoly({root: zeros + (0.5,), root.conjugate(): zeros + (0.5,)}))
                    modes.append(ExpPoly({root: zeros + (-0.5j,), root.conjugate(): zeros + (0.5j,)}))
        return tuple(modes)

    @cached_property
    def _quadrature(self):
        nodes, weights = roots_legendre(256)
        points = self._radius * nodes
        return points, self._radius * weights * self(self.h * points)

    def _tilted_moments(self, root, degree):
        rho = self.h * root
        moments = np.empty(degree + 1, dtype=complex)
        moments[0] = self._transform(-1j * rho)
        if degree:
            points, density = self._quadrature
            integrand = density * np.exp(-rho * points)
            moments[1:] = [((-self.h * points)**r) @ integrand for r in range(1, degree + 1)]
        return moments
