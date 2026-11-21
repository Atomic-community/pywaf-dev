"""Exact evaluation of atomic functions on rational grids.

For up_m, use Makarichev and Kharchenko (2021), equations (4)--(14).
The paper writes s for the family parameter m. Its natural grid is
x_j=-1+j/[m*(2m)**n]. Values and moments are Fractions, not Fourier sums.
The numerator in the published moment recurrence (5) is 1.
"""
from fractions import Fraction
from functools import lru_cache, partial
from math import comb, factorial, prod
from numbers import Integral

from ._ch_affine import ch2_coefficients, ch3_even_coefficients, ch3_even_constants, gamma_estimate
from ._rational import spline_values

_max_grid_denominator = 1_000_000
_max_table_entries = 2 * _max_grid_denominator + 1
_grid_too_large = 'Requested exact table exceeds 2,000,001 entries'


def _integer(value, name, minimum):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return int(value)


def _numerator_request(numerators):
    scalar = isinstance(numerators, Integral)
    ks = [numerators] if scalar else list(numerators)
    if any(isinstance(k, bool) or not isinstance(k, Integral) for k in ks):
        raise ValueError('numerators must be integers')
    return scalar, [int(k) for k in ks]


def _return_values(values, scalar, exact):
    out = list(values) if exact else [float(value) for value in values]
    return out[0] if scalar else out


def _check_level(level):
    if level >= _max_grid_denominator.bit_length():
        raise ValueError(_grid_too_large)


def _even_moments(a, innovation):
    """Even moments of X = (U + X')/a from the positive even moments of U."""
    innovation = tuple(innovation)
    mu = [Fraction(1)]
    for p in range(1, len(innovation) + 1):
        total = sum(comb(2*p, 2*k) * innovation[k-1] * mu[p-k]
                    for k in range(1, p + 1))
        mu.append(total / (a**(2*p) - 1))
    return tuple(mu)


@lru_cache(maxsize=32)
def moments(m, order):
    """Return exact even moments mu_0,...,mu_(2*order)."""
    m, order = _integer(m, 'm', 1), _integer(order, 'order', 0)
    innovation = (
        Fraction(sum((2*i-1)**(2*k+1) for i in range(1, m+1)), m*m*(2*k+1))
        for k in range(1, order+1)
    )
    return _even_moments(2*m, innovation)


@lru_cache(maxsize=8)
def table(m=1, n=8):
    """Exact full natural-grid table, including both support endpoints.

    DP uses O(n) working partial sums, integer arithmetic and a common
    denominator. Table entries are exact reduced rational numbers.
    n may be odd as well as even. Guard prevents accidental huge allocations.
    """
    m, n = _integer(m, 'm', 1), _integer(n, 'n', 0)
    base = 2*m
    if m > _max_grid_denominator or n >= _max_grid_denominator.bit_length():
        raise ValueError(_grid_too_large)
    length = base**n
    if m*length > _max_grid_denominator:
        raise ValueError(_grid_too_large)
    factor = Fraction(2**(n+1), factorial(n)*base**((n+1)*(n+2)//2))
    delta = [1]*length
    for k in range(1, length):
        delta[k] = delta[k//base]*(1 if k % base < m else -1)
    left = [Fraction(0)]
    knots = ((2*j, sign) for j, sign in enumerate(delta))
    left.extend(spline_values(knots, range(1, 2*length, 2), n, moments(m, n//2), factor))
    # Translation identity (9), then evenness (8).
    negative = [Fraction(k, m)+left[j] for k in range(m) for j in range(length)]
    negative.append(Fraction(1))
    assert left[-1] == Fraction(1, m)
    return tuple(negative+negative[-2::-1])


def upm_dyadic(numerators, level, m=1, exact=False):
    """Evaluate up_m(k/2**level) without interpolation or Fourier truncation.

    Scalar integer or iterable of integer numerators. exact=True returns
    Fraction(s); otherwise converts final rational values to floats.
    For m=2**r the natural grid is dyadic with exponent r+(r+1)*n.
    For other m, a dyadic point is selected exactly from the natural grid.
    """
    m, level = _integer(m, 'm', 1), _integer(level, 'level', 0)
    scalar, ks = _numerator_request(numerators)
    _check_level(level)
    denominator = 1 << level
    n, grid_den = 0, m
    while grid_den % denominator:
        n += 1
        grid_den *= 2*m
        if grid_den > _max_grid_denominator:
            raise ValueError(_grid_too_large)
    values = table(m, n)
    out = (values[grid_den+k*grid_den//denominator]
           if abs(k) <= denominator else Fraction(0) for k in ks)
    return _return_values(out, scalar, exact)


@lru_cache(maxsize=32)
def _ha_moments(a, order):
    """Even moments of X = (U + X')/a with U uniform on [-1, 1]."""
    if a == 2:
        return moments(1, order)
    return _even_moments(a, (Fraction(1, 2*k+1) for k in range(1, order+1)))


@lru_cache(maxsize=32)
def _chan_moments(a, n, order):
    """Even moments of the n-fold convolution of h_a."""
    mu = _ha_moments(a, order)
    if n == 1:
        return mu
    series = [value / factorial(2*k) for k, value in enumerate(mu)]
    power = [Fraction(1)]
    # A B' = n A' B for B = A**n, using the even moment series A.
    for k in range(1, order + 1):
        power.append(sum(((n+1)*j - k) * series[j] * power[k-j]
                         for j in range(1, k + 1)) / k)
    return tuple(value * factorial(2*k) for k, value in enumerate(power))


def _check_polynomial_degree(degree):
    if (degree + 1) * (degree + 2) // 2 > _max_table_entries:
        raise ValueError('Requested exact polynomial is too large')


def _box_spline_values(boxes, points, scale, tail_moments, primitive_order=0):
    """Evaluate a box convolution or its left-anchored repeated primitive.

    Boxes are (width, multiplicity) pairs in integer lattice coordinates.
    The caller chooses the lattice so the remaining tail crosses no knot.
    """
    boxes = tuple(boxes)
    degree = sum(count for _, count in boxes) + primitive_order - 1
    if prod(count + 1 for _, count in boxes) > _max_table_entries:
        raise ValueError(_grid_too_large)
    _check_polynomial_degree(degree)

    left = -(sum(width*count for width, count in boxes) // 2)
    weights = {left: 1}
    for width, count in boxes:
        shifted = weights.copy()
        for j in range(1, count + 1):
            coefficient = (-1)**j * comb(count, j)
            for knot, weight in weights.items():
                endpoint = knot + j*width
                shifted[endpoint] = shifted.get(endpoint, 0) + coefficient*weight
        weights = shifted

    knots = sorted((knot, weight) for knot, weight in weights.items() if weight)
    volume = prod(width**count for width, count in boxes)
    factor = Fraction(scale, factorial(degree) * volume * scale**primitive_order)
    return spline_values(knots, points, degree, tail_moments(degree//2), factor)


def _adic_depth(a, level, k):
    # Even a gives odd knots, so make query coordinates even. For odd a,
    # the knots have parity depth while a query keeps the parity of k.
    # The parity rule also holds when each box occurs an odd number of times.
    return level + (a % 2 == 0 or (level-k) % 2 == 0)


def _even_base_fip(a, level, n, numerators):
    depth = max(2, level + 1)
    scale = a**depth
    stride = a**(depth-level)
    # The geometric boxes give odd knots. At depth >= 2 the additional
    # unit boxes preserve that parity and the query coordinates are even.
    boxes = [(scale, n)]
    boxes.extend((2*a**j, 1) for j in range(depth))
    return _box_spline_values(boxes, (k*stride for k in numerators), scale,
                              partial(_ha_moments, a))


def _double_ha_moments(a, order):
    return tuple(2**(2*k) * v for k, v in enumerate(_ha_moments(a, order)))


def _odd_base_fip(a, level, n, numerators):
    _check_polynomial_degree(n-1)
    denominator = a**level
    offsets = [(n-2*j)*denominator for j in range(n+1)]
    coefficients = [(-1)**j * comb(n, j) for j in range(n+1)]

    # In the doubled lattice, an odd shifted numerator is between knots.
    # An even shifted numerator is a-adic and uses the usual parity rule.
    groups = {}
    for k in numerators:
        for offset in offsets:
            shifted = 2*k + offset
            depth = level if shifted % 2 else _adic_depth(a, level, shifted//2)
            groups.setdefault(depth, set()).add(shifted)

    primitives = {}
    for depth, shifted in groups.items():
        nodes = sorted(shifted)
        stride = a**(depth-level)
        boxes = ((4*a**j, 1) for j in range(depth))
        values = _box_spline_values(
            boxes, (k*stride for k in nodes), 2*a**depth,
            partial(_double_ha_moments, a), primitive_order=n,
        )
        primitives.update(zip(nodes, values))

    # Taking an n-th finite difference of the n-fold primitive adds
    # the same n centered unit-width boxes as convolution with the B-spline.
    return (sum(c * primitives[2*k+offset] for c, offset in zip(coefficients, offsets))
            for k in numerators)


def fupn_dyadic(numerators, level, n=1, exact=False):
    """Return fup_n(k/2**level) as floats or, with exact=True, Fractions."""
    return fipan_adic(numerators, level, a=2, n=n, exact=exact)


def fipan_adic(numerators, level, a=2, n=1, exact=False):
    """Evaluate fip_{a,n}(k/a**level) for integer a >= 2 and n >= 0."""
    a, n, level = _integer(a, 'a', 2), _integer(n, 'n', 0), _integer(level, 'level', 0)
    if n == 0:
        if a == 2:
            return upm_dyadic(numerators, level, exact=exact)
        return ha_adic(numerators, level, a=a, exact=exact)
    scalar, ks = _numerator_request(numerators)
    _check_level(level)
    radius_numerator = (2 + n*(a-1)) * a**level
    inside = sorted({abs(k) for k in ks if 2*abs(k)*(a-1) < radius_numerator})
    samples = {}
    if inside:
        evaluate = _odd_base_fip if a % 2 else _even_base_fip
        samples.update(zip(inside, evaluate(a, level, n, inside)))
    return _return_values((samples.get(abs(k), Fraction(0)) for k in ks), scalar, exact)


def ha_adic(numerators, level, a=2, exact=False):
    """Return h_a(k/a**level) for integer a >= 2, using exact rational arithmetic."""
    return chan_adic(numerators, level, a=a, n=1, exact=exact)


def cup_dyadic(numerators, level, exact=False):
    """Evaluate cup(k/2**level). With exact=True, return (p, q) for p + q*gamma."""
    return _affine_chan_adic(numerators, level, a=2, n=2, exact=exact)


@lru_cache(maxsize=32)
def _ch2_gamma(a):
    # Eight backward steps bound the absolute seed error below 4e-32
    # for every integer a >= 2, with the largest bound at a=2.
    return gamma_estimate(a, _chan_moments(a, 2, 8))


@lru_cache(maxsize=32)
def _ch3_even_constants(n):
    # Five backward steps from primitive order 6*n-1.
    return ch3_even_constants(n, _chan_moments(3, n, 3*n-1))


def _affine_chan_adic(numerators, level, a, n, exact):
    level = _integer(level, 'level', 0)
    scalar, ks = _numerator_request(numerators)
    degree = n*(level+1)-1
    _check_polynomial_degree(degree)
    radius_numerator = n*a**level
    inside = sorted({abs(k) for k in ks if abs(k)*(a-1) < radius_numerator})
    samples = {}
    if inside:
        moments = _chan_moments(a, n, degree//2)
        evaluate = partial(ch2_coefficients, a) if n == 2 else partial(ch3_even_coefficients, n)
        samples.update(zip(inside, evaluate(inside, level, moments)))
    zero = (Fraction(0),) * (n//2+1)
    coefficients = (samples.get(abs(k), zero) for k in ks)
    if not exact:
        constants = ((_ch2_gamma(a),) if n == 2 else _ch3_even_constants(n)) if inside else ()
        coefficients = (p + sum(q*v for q, v in zip(weights, constants))
                        for p, *weights in coefficients)
    return _return_values(coefficients, scalar, exact)


@lru_cache(maxsize=8)
def _general_chan_engine(a, n):
    from ._ch_exact import ChN, fmpq

    engine = ChN(n, a)
    if engine._leapfrog:
        points = engine._refpts
    elif a == 2:
        points = tuple(fmpq(j) for j in range(engine.r))
    else:
        points = engine.S
    points = tuple(Fraction(int(point.p), int(point.q)) for point in points)
    return engine, points


@lru_cache(maxsize=8)
def _general_chan_constants(a, n):
    _, points = _general_chan_engine(a, n)
    if not points:
        return ()
    from ._ch_controlled import chan_controlled

    values, _ = chan_controlled(points, a=a, n=n, atol=1e-13)
    return tuple(values)


def _general_chan_adic(numerators, level, a, n, exact):
    from ._ch_exact import fmpq

    scalar, ks = _numerator_request(numerators)
    _check_level(level)
    _check_polynomial_degree(n*(level+1)-1)
    engine, points = _general_chan_engine(a, n)
    denominator = a**level
    radius_numerator = n*denominator
    inside = sorted({abs(k) for k in ks if abs(k)*(a-1) < radius_numerator})
    samples = {}
    for k in inside:
        vector = engine.value(fmpq(k, denominator))
        row = [vector.get('1', fmpq(0))]
        row.extend(vector.get(('v', i), fmpq(0)) for i in range(len(points)))
        samples[k] = tuple(Fraction(int(value.p), int(value.q)) for value in row)
    zero = (Fraction(0),) * (len(points)+1)
    coefficients = (samples.get(abs(k), zero) for k in ks)
    if not exact:
        constants = _general_chan_constants(a, n) if inside else ()
        coefficients = (row[0] + sum(q*v for q, v in zip(row[1:], constants))
                        for row in coefficients)
    return _return_values(coefficients, scalar, exact)


def chan_adic(numerators, level, a=2, n=1, exact=False):
    """Evaluate ch_{a,n}(k/a**level) for every integer a >= 2 and n >= 1.

    With exact=True, rational cases return Fractions. Other cases return
    affine coefficients in a finite basis of terminal values. For n=2 the
    basis is 1, integral(h_a**2); for a=3 and even n it is
    1, ch_{3,n}(0), ..., ch_{3,n}(n/2-1). The general backend selects
    independent a-adic reference values when additional constants are needed.
    """
    a, n, level = _integer(a, 'a', 2), _integer(n, 'n', 1), _integer(level, 'level', 0)
    if n == 2 or (a == 3 and n % 2 == 0):
        return _affine_chan_adic(numerators, level, a=a, n=n, exact=exact)
    if n % 2 == 0 or n > a-1:
        return _general_chan_adic(numerators, level, a, n, exact)
    scalar, ks = _numerator_request(numerators)
    _check_level(level)
    radius_numerator = n*a**level
    groups = {}
    for k in sorted({abs(k) for k in ks if abs(k)*(a-1) < radius_numerator}):
        depth = _adic_depth(a, level, k)
        groups.setdefault(depth, []).append(k)
    samples = {}
    for depth, ks_at_depth in groups.items():
        stride = a**(depth-level)
        boxes = ((2*a**j, n) for j in range(depth))
        values = _box_spline_values(
            boxes, (k*stride for k in ks_at_depth), a**depth, partial(_chan_moments, a, n),
        )
        samples.update(zip(ks_at_depth, values))
    return _return_values((samples.get(abs(k), Fraction(0)) for k in ks), scalar, exact)


def chan_reference_points(a, n):
    """Return terminal reference coordinates for general exact ch coefficients.

    With the general backend, a returned row (c0,c1,...) represents
    c0 + sum(cj*ch(a,n)(points[j-1])). The specialized n=2 backend uses
    integral(h_a**2), which is not a point value.
    """
    a, n = _integer(a, 'a', 2), _integer(n, 'n', 1)
    if n == 2:
        raise ValueError('order two uses the energy integral, not point references')
    if a == 3 and n % 2 == 0:
        return tuple(Fraction(j) for j in range(n//2))
    if n % 2 == 0 or n > a-1:
        return _general_chan_engine(a,n)[1]
    return ()
