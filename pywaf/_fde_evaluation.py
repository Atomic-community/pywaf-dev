"""Evaluation algorithms for functional differential equations with prescribed data."""

from fractions import Fraction

import numpy as np

from ._ch_controlled import _as_fraction
from .dyadic import _integer


def advanced_pantograph_controlled(x, lam, p, *, derivative=0, atol=1e-12,
                                    max_terms=65536, max_shifts=8192):
    """Return a value or derivative with a certified absolute error bound.

    Solve f'(x) = lam**2 * f(lam*x) on R for lam > 1 by extending the profile
    of the normalized atom u(x) = lam * (p * u)(lam*x) near zero. Here p * u
    denotes convolution. The condition f(0) = 0 alone admits multiple smooth
    solutions. The kernel p contains consecutive (right_endpoint, height)
    pairs starting at zero, with first height and total integral both one.
    Requires the certified extra.
    """
    from ._advanced_pantograph import advanced_pantograph_controlled as evaluate

    return evaluate(x, lam, p, derivative=derivative, atol=atol,
                    max_terms=max_terms, max_shifts=max_shifts)


def _dyadic_reflections(a, left, right, levels, mode_value):
    # P_n(t) = F((1+t)/2**n) + (-1)**(n+1) F((1-t)/2**n).
    # Differentiating gives P_n' = (a/2**n) P_(n-1).
    polynomials = [(left+right,)]
    for n in range(2, levels+1):
        factor = a/2**n
        coefficients = tuple(factor*value/k for k, value in enumerate(polynomials[-1], 1))
        constant = Fraction(0)
        if n % 2:
            # P_(n+1)(1) = F(2**-n) - F(0) = P_n(0)/2 - left.
            factor /= 2
            if 2*factor == 1:
                constant = 2*mode_value
            else:
                integral = sum(value/(k+1) for k, value in enumerate(coefficients, 1))
                constant = (left+factor*integral)/(Fraction(1, 2)-factor)
        polynomials.append((constant, *coefficients))
    return polynomials


def _folded_value(x, left, polynomials):
    value = Fraction(0)
    sign = 1
    for n, polynomial in enumerate(polynomials, 1):
        if not x:
            break
        x *= 2
        if x >= 1:
            reflected = x-1
            sample = Fraction(0)
            for coefficient in reversed(polynomial):
                sample = sample*reflected+coefficient
            value += sign*sample
            if n % 2:
                sign = -sign
            x = 2-x
    return value+sign*left


def reflected_dyadic_bvp(x, a, *, left, right, mode_value=None, derivative=0, exact=False):
    """Solve F'(x) = a*F(2*min(x, 1-x)) on [0, 1].

    The boundary values left=F(0) and right=F(1) are both required and must
    satisfy (2-a)*right = (2+a)*left. At a=8, 32, 128, ... only zero boundary
    data are admissible. In that case mode_value=F(1/a) selects a member of
    the one-dimensional solution space. At other a the solution is unique.

    Return values or first derivatives at scalar or array coordinates.
    With exact=True coordinates must be dyadic and results are Fractions.
    Otherwise non-dyadic coordinates are rounded to binary64 and results
    are floats. a, left, right and mode_value use exact supplied values.
    """
    a = _as_fraction(a, 'a')
    left = _as_fraction(left, 'left')
    right = _as_fraction(right, 'right')
    order = _integer(derivative, 'derivative', 0)
    if order > 1:
        raise ValueError('derivative must be 0 or 1 for this C^1 problem')

    numerator = a.numerator
    resonant = (a.denominator == 1 and numerator >= 8
                and numerator.bit_count() == 1 and numerator.bit_length() % 2 == 0)
    if resonant:
        if left or right:
            raise ValueError('No solution at resonance with nonzero boundary values')
        if mode_value is None:
            raise ValueError('Infinitely many solutions at resonance; supply mode_value=F(1/a)')
        mode_value = _as_fraction(mode_value, 'mode_value')
    else:
        if mode_value is not None:
            raise ValueError('mode_value is only defined at resonance')
        if (2-a)*right != (2+a)*left:
            raise ValueError('Boundary values must satisfy (2-a)*right = (2+a)*left')

    x = np.asarray(x, dtype=object)
    points = []
    for point in x.flat:
        point = _as_fraction(point, 'x')
        if not 0 <= point <= 1:
            raise ValueError('x must lie in [0, 1]')
        if point.denominator.bit_count() != 1:
            if exact:
                raise ValueError('exact evaluation requires dyadic coordinates')
            point = Fraction(float(point))
        points.append(2*min(point, 1-point) if order else point)

    # A dyadic coordinate with denominator 2**k reaches zero in at most
    # k+1 reflections (the last step can start from the right endpoint).
    levels = max((point.denominator.bit_length() for point in points if point), default=0)
    polynomials = _dyadic_reflections(a, left, right, levels, mode_value) if levels else ()
    scale = a if order else 1
    values = {point: scale*_folded_value(point, left, polynomials) for point in set(points)}
    result = np.array([values[point] for point in points], dtype=object if exact else float)
    return result.item() if x.ndim == 0 else result.reshape(x.shape)
