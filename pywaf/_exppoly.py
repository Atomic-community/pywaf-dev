"""Coefficient algebra for finite sums of polynomials times exponentials."""

from dataclasses import dataclass
from numbers import Number
from operator import index
from types import MappingProxyType
from typing import Mapping

import numpy as np


def _trim(coeffs):
    coeffs = list(coeffs)
    while coeffs and coeffs[-1] == 0:
        coeffs.pop()
    return tuple(coeffs)


def _add_polynomials(left, right):
    size = max(len(left), len(right))
    return tuple((left[j] if j < len(left) else 0) +
                 (right[j] if j < len(right) else 0) for j in range(size))


@dataclass(frozen=True)
class ExpPoly:
    """Finite sum of terms ``P(x) * exp(root * x)``.

    Start with ``x = ExpPoly.variable()`` and use arithmetic to construct an
    expression. Functions ``exp()``, ``sin()`` and ``cos()`` accept affine
    arguments. ``terms`` maps each exponent to ascending polynomial coefficients.
    """

    terms: Mapping

    def __post_init__(self):
        cleaned = {}
        for root, coeffs in self.terms.items():
            coefficients = _trim(coeffs)
            if coefficients:
                cleaned[root] = coefficients
        object.__setattr__(self, "terms", MappingProxyType(cleaned))

    @classmethod
    def variable(cls):
        """Return the independent variable ``x``."""
        return cls.from_polynomial((0, 1))

    @classmethod
    def from_polynomial(cls, coeffs):
        """Build a polynomial from coefficients in ascending order."""
        return cls({0: coeffs})

    @staticmethod
    def _coerce(value):
        if isinstance(value, ExpPoly):
            return value
        if isinstance(value, Number):
            return ExpPoly.from_polynomial((value,))
        return NotImplemented

    def __add__(self, other):
        other = self._coerce(other)
        if other is NotImplemented:
            return NotImplemented
        terms = dict(self.terms)
        for root, coeffs in other.terms.items():
            terms[root] = _add_polynomials(terms.get(root, ()), coeffs)
        return ExpPoly(terms)

    __radd__ = __add__

    def __neg__(self):
        return ExpPoly({root: tuple(-c for c in p) for root, p in self.terms.items()})

    def __sub__(self, other):
        other = self._coerce(other)
        if other is NotImplemented:
            return NotImplemented
        return self + (-other)

    def __rsub__(self, other):
        return -self + other

    def __mul__(self, other):
        other = self._coerce(other)
        if other is NotImplemented:
            return NotImplemented
        terms = {}
        for left_root, left in self.terms.items():
            for right_root, right in other.terms.items():
                root = left_root + right_root
                product = [0] * (len(left) + len(right) - 1)
                for i, a in enumerate(left):
                    for j, b in enumerate(right):
                        product[i + j] += a * b
                terms[root] = _add_polynomials(terms.get(root, ()), product)
        return ExpPoly(terms)

    __rmul__ = __mul__

    def __truediv__(self, divisor):
        if not isinstance(divisor, Number):
            return NotImplemented
        if divisor == 0:
            raise ZeroDivisionError("division by zero")
        return ExpPoly({root: tuple(c / divisor for c in p) for root, p in self.terms.items()})

    def __pow__(self, power):
        power = index(power)
        if power < 0:
            raise ValueError("ExpPoly powers must be nonnegative integers")
        result = self.from_polynomial((1,))
        factor = self
        while power:
            if power & 1:
                result = result * factor
            power >>= 1
            if power:
                factor = factor * factor
        return result

    def derivative(self, order=1):
        """Differentiate each term using ``(D + root) P``."""
        order = index(order)
        if order < 0:
            raise ValueError("derivative order must be nonnegative")
        result = self
        for _ in range(order):
            result = ExpPoly({root: _add_polynomials(
                tuple(root * c for c in p), tuple(j * p[j] for j in range(1, len(p)))
            ) for root, p in result.terms.items()})
        return result

    def __call__(self, x):
        """Evaluate at real points, with a real result for real expressions."""
        x = np.asarray(x, dtype=float)
        terms = {complex(root): np.asarray(p, dtype=complex) for root, p in self.terms.items()}
        values = np.zeros(x.shape, dtype=complex)
        for root, coeffs in terms.items():
            values += np.polynomial.polynomial.polyval(x, coeffs) * np.exp(root * x)
        if _is_real(terms):
            values = values.real
        return values[()] if values.ndim == 0 else values


def _is_real(terms):
    return all(np.array_equal(terms.get(root.conjugate()), np.conj(coeffs))
               for root, coeffs in terms.items())


def exp(argument):
    """Construct the exponential of an affine ``ExpPoly`` argument."""
    argument = ExpPoly._coerce(argument)
    if argument is NotImplemented:
        raise TypeError("expected an ExpPoly expression or a scalar")
    coeffs = argument.terms.get(0, ())
    if len(coeffs) > 2 or any(root != 0 for root in argument.terms):
        raise ValueError("exp, sin and cos require an affine argument")
    constant, slope = (coeffs + (0, 0))[:2]
    amplitude = 1 if constant == 0 else np.exp(complex(constant))
    return ExpPoly({slope: (amplitude,)})


def sin(argument):
    """Construct the sine of an affine ``ExpPoly`` argument."""
    return (exp(1j * argument) - exp(-1j * argument)) / (2j)


def cos(argument):
    """Construct the cosine of an affine ``ExpPoly`` argument."""
    return (exp(1j * argument) + exp(-1j * argument)) / 2
