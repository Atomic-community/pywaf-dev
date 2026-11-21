"""Bernoulli series for the dyadic boundary problem with wraparound."""

from fractions import Fraction
from functools import lru_cache
from math import factorial, ulp

import numpy as np
from scipy.optimize import brentq

from ._ch_controlled import _as_fraction
from .dyadic import _integer


@lru_cache(maxsize=16)
def _bernoulli_series(count):
    """Coefficients of B_n/n!, from (exp(t)-1)/t times its reciprocal."""
    inverse_factorials = [Fraction(1, factorial(n)) for n in range(count+1)]
    numbers = [Fraction(1)]
    for n in range(1, count):
        numbers.append(-sum(numbers[k]*inverse_factorials[n-k+1] for k in range(n)))
    polynomials = tuple(tuple(numbers[n-k]*inverse_factorials[k] for k in range(n+1))
                        for n in range(count))
    characteristic = tuple(numbers[n]/2**(n*(n-1)//2) for n in range(count))
    return characteristic, polynomials


def _series_size(radius, tolerance=Fraction(1, 2**60)):
    # For n >= 2, the Fourier series of B_n gives |B_n(t)|/n! <= 4/6**n
    # on [0, 1]. Once successive majorant terms decrease by at least 1/2,
    # twice the first omitted majorant bounds the whole tail.
    ratio = radius/6
    term = 2*ratio**2
    magnitude = 1+radius
    for count in range(2, 257):
        step = ratio/2**count
        if step <= Fraction(1, 2) and 2*term <= tolerance:
            return count, 2*term, magnitude+2*(count+1)*term
        magnitude += count*term
        term *= step
    raise ArithmeticError('The Bernoulli series needs more than 256 terms at this scale')


def _horner(coefficients, x):
    value = Fraction(0)
    for coefficient in reversed(coefficients):
        value = value*x+coefficient
    return value


def _brackets_root(coefficients, tail, lower, upper):
    left = _horner(coefficients, lower)
    right = _horner(coefficients, upper)
    return (left < -tail and right > tail) or (right < -tail and left > tail)


def _near_root(coefficients, tail, a):
    allowance = 8*Fraction(ulp(float(a)))
    return _brackets_root(coefficients, tail, a-allowance, a+allowance)


def wrapped_dyadic_parameter(lower, upper):
    """Find an admissible a in a sign-changing bracket for wrapped_dyadic_bvp.

    The characteristic function is G(a) = sum B_n(0)*a**n /
    (n! * 2**(n*(n-1)/2)). Supply a bracket around the desired root. A bracket
    containing several sign-changing roots does not select a specific one.
    Return a binary64 approximation to a root.
    """
    lower = _as_fraction(lower, 'lower')
    upper = _as_fraction(upper, 'upper')
    if lower >= upper:
        raise ValueError('Expected lower < upper')
    lower, upper = float(lower), float(upper)
    radius = max(abs(Fraction(lower)), abs(Fraction(upper)))
    count, tail, _ = _series_size(radius+8*Fraction(ulp(float(radius))))
    characteristic, _ = _bernoulli_series(count)
    if not _brackets_root(characteristic, tail, Fraction(lower), Fraction(upper)):
        raise ValueError('The bracket must show a sign change of the Bernoulli series')

    # Exact polynomial signs avoid overflow and cancellation on wide brackets.
    def sign(x):
        value = _horner(characteristic, Fraction(x))
        return (value > 0)-(value < 0)

    result = brentq(sign, lower, upper, xtol=ulp(0.), rtol=4*np.finfo(float).eps,
                    maxiter=2048)
    if not _near_root(characteristic, tail, Fraction(result)):
        raise ArithmeticError('Could not resolve the characteristic root at binary64 precision')
    return result


@lru_cache(maxsize=16)
def _refined_parameter(a):
    allowance = 8*Fraction(ulp(float(a)))
    radius = abs(a)+allowance
    count, tail, magnitude = _series_size(radius)
    characteristic, _ = _bernoulli_series(count)
    if not _near_root(characteristic, tail, a):
        raise ValueError('a must approximate a root of the Bernoulli series')

    # Large terms may cancel in the profile. Refine the binary64 root
    # using enough extra bits to absorb the series' absolute majorant.
    extra = max(0, magnitude.numerator.bit_length()-magnitude.denominator.bit_length())
    step = Fraction(1, 2**(80+extra))
    count, tail, _ = _series_size(radius+step, step**2)
    characteristic, polynomials = _bernoulli_series(count)
    lower, upper = a-allowance, a+allowance
    positive = _horner(characteristic, lower) > 0
    while upper-lower > step:
        mid = (lower+upper)/2
        if (_horner(characteristic, mid) > 0) == positive:
            lower = mid
        else:
            upper = mid
    mid = (lower+upper)/2
    if not _brackets_root(characteristic, tail, mid-step, mid+step):
        raise ArithmeticError('Could not refine the characteristic root for profile evaluation')
    return mid, polynomials


def _profile(point, a, right, polynomials):
    if point == 0:
        return Fraction(0)
    if point == 1:
        return right
    result = Fraction(1)
    weight = Fraction(1)
    for n, polynomial in enumerate(polynomials[1:], 1):
        weight *= a/2**(n-1)
        result += weight*_horner(polynomial, point)
        point = (2*point) % 1
    return right*result/a


def wrapped_dyadic_bvp(x, a, *, left, right, derivative=0, side=None):
    """Evaluate F' = a*F(2*x) on the left and a*F(2*x-1) on the right.

    This is the continuous, piecewise C^1 problem on [0, 1] with left=0
    and a nonzero right. Use wrapped_dyadic_parameter to obtain a signed
    characteristic root a. Evaluation uses the Bernoulli series and returns
    floats. For derivative=1 at x=1/2 specify side='left' or side='right'.
    At the endpoints the derivative is taken from inside the interval.
    """
    if _as_fraction(left, 'left') != 0:
        raise ValueError('This boundary problem requires left=0')
    right = _as_fraction(right, 'right')
    if not right:
        raise ValueError('This normalized boundary problem requires a nonzero right')
    order = _integer(derivative, 'derivative', 0)
    if order > 1:
        raise ValueError('derivative must be 0 or 1')
    if side not in (None, 'left', 'right'):
        raise ValueError("side must be None, 'left', or 'right'")
    a, polynomials = _refined_parameter(Fraction(float(_as_fraction(a, 'a'))))

    x = np.asarray(x, dtype=object)
    values = []
    for point in x.flat:
        point = _as_fraction(point, 'x')
        if not 0 <= point <= 1:
            raise ValueError('x must lie in [0, 1]')
        if order:
            if point == Fraction(1, 2) and side is None:
                raise ValueError('The derivative at x=1/2 requires a side')
            point *= 2
            if point > 1 or (point == 1 and side == 'right'):
                point -= 1
        values.append((a if order else 1)*_profile(point, a, right, polynomials))
    result = np.array(values, dtype=float)
    return result.item() if x.ndim == 0 else result.reshape(x.shape)
