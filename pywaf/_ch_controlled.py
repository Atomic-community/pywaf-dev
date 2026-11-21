"""Bounded evaluation of ch and fip by primitive refinement."""

from fractions import Fraction
from functools import lru_cache
from math import ceil, comb, factorial, inf, lcm, nextafter

import numpy as np

from ._ch_affine import _stencil
from .dyadic import _chan_moments, _check_polynomial_degree, _integer


def _as_fraction(value, name):
    try:
        if isinstance(value, np.floating):
            return Fraction(*value.as_integer_ratio())
        result = Fraction(value)
        return Fraction(int(result.numerator), int(result.denominator))
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f'{name} must be a finite real number') from error


def _depth(a, n, radius, tolerance, order, scale):
    """A depth sufficient even if every surviving weight has the same sign."""
    depth = 0
    while True:
        _check_polynomial_degree(order)
        # Reflection leaves only nonpositive arguments. There T_j is
        # bounded by R**j/(2*j!) since the negative half has mass 1/2.
        if scale * radius**order / (2*factorial(order)) <= tolerance:
            return depth, order
        scale /= a**order
        order += n
        depth += 1


def _merge_nearby(active, denominator, scale, mass, slope, allowance):
    """Move nearby nodes to a common grid with bounded primitive error."""
    grid = ceil(mass*slope / allowance)
    if grid >= denominator:
        return active, denominator, Fraction(0)

    merged = {}
    deviation = 0
    for point, weight in active.items():
        node = -((-point*grid) // denominator)  # toward zero
        deviation += abs(weight) * (node*denominator - point*grid)
        merged[node] = merged.get(node, 0) + weight
    error = scale*slope*Fraction(deviation, grid*denominator)
    return {point: weight for point, weight in merged.items() if weight}, grid, error


def _refine_nodes(nodes, denominator, a, stencil):
    denominator *= a.denominator
    refined = {}
    for point, weight in nodes.items():
        for shift, coefficient in stencil:
            node = a.numerator*point + shift*denominator
            refined[node] = refined.get(node, 0) + weight*coefficient
    return refined, denominator


def _primitive_evaluator(a, n, radius, tolerance, primitive_order, mass_bound):
    """Build an evaluator for a weighted sum of primitives of ch_{a,n}."""
    depth, highest_order = _depth(a, n, radius, tolerance/2, primitive_order, mass_bound)
    allowance = tolerance / (2*(depth+1))
    moments = _chan_moments(a, n, highest_order//2)
    stencil = _stencil(n)
    width = 2**n

    @lru_cache(maxsize=64)
    def polynomial(order, denominator):
        # P_j(s) = E[(s-X)**j]/j!. Clear denominators once for the
        # entire level so each polynomial evaluation uses only integers.
        rational = [moment * denominator**(2*k) /
                    (factorial(2*k)*factorial(order-2*k))
                    for k, moment in enumerate(moments[:order//2+1])]
        common = lcm(*(c.denominator for c in rational))
        return [int(c*common) for c in rational], common*denominator**order

    def evaluate(pending, denominator, scale):
        value = Fraction(0)
        spent = Fraction(0)
        order = primitive_order
        for _ in range(depth+1):
            active = {}
            whole = []
            edge = radius.numerator*denominator
            reflection_sign = (-1)**(order+1)
            for point, weight in pending.items():
                if point > 0:
                    # T_j(s) = P_j(s) - (-1)**j*T_j(-s).
                    whole.append((point, 2*weight))
                    point = -point
                    weight *= reflection_sign
                if point == 0 and order % 2 == 0:
                    whole.append((0, weight))
                elif -point*radius.denominator < edge:
                    active[point] = active.get(point, 0) + weight

            if whole:
                coefficients, divisor = polynomial(order, denominator)
                total = 0
                for point, weight in whole:
                    power = point*point
                    term = 0
                    for coefficient in coefficients:
                        term = term*power + coefficient
                    if order % 2:
                        term *= point
                    total += weight*term
                value += scale * Fraction(total, 2*divisor)

            active = {point: weight for point, weight in active.items() if weight}
            if not active:
                return value, spent
            mass = scale * sum(map(abs, active.values()))
            distance = radius + Fraction(max(active), denominator)
            remainder = mass * distance**order / (2*factorial(order))
            if spent + remainder <= tolerance:
                return value, spent + remainder

            # T'_j = T_{j-1}; T'_0 is the density, bounded by a/2
            # because the first uniform box has that height.
            slope = radius**(order-1) / (2*factorial(order-1)) if order else a/2
            active, denominator, error = _merge_nearby(
                active, denominator, scale, mass, slope, allowance,
            )
            spent += error

            pending, denominator = _refine_nodes(active, denominator, a, stencil)
            scale /= width*a**order
            order += n
        raise ArithmeticError('Could not bound the refinement error by atol')

    return evaluate


def _evaluate_chan(points, a, n, radius, tolerance, derivative):
    # D^r ch = a^(r+1)/2^n * sum_j c_j D^(r-n) ch(ax+shift_j)
    # when r >= n. For 0 <= r < n, the same stencil acts on T_(n-1-r).
    fde_steps, reduced_order = divmod(derivative, n)
    layers = fde_steps+1
    exponent = layers*(derivative+1) - n*fde_steps*layers//2
    mass_bound = a**exponent
    scale = mass_bound/(2**n)**layers
    primitive = _primitive_evaluator(a, n, radius, tolerance, n-1-reduced_order, mass_bound)
    stencil = _stencil(n)

    def evaluate(x):
        start = a*x
        denominator = start.denominator
        pending = {start.numerator + shift*denominator: weight
                   for shift, weight in stencil}
        # These layers still act on derivatives of ch, which vanish
        # at and beyond the support edges. The last layer acts on T_j.
        for _ in range(fde_steps):
            edge = radius.numerator*denominator
            interior = {point: weight for point, weight in pending.items()
                        if weight and abs(point)*radius.denominator < edge}
            if not interior:
                return Fraction(0), Fraction(0)
            pending, denominator = _refine_nodes(interior, denominator, a, stencil)
        return primitive(pending, denominator, scale)

    return {point: evaluate(point) for point in points}


def _evaluate_fipan(points, a, n, radius, tolerance, derivative):
    h_radius = radius - Fraction(n, 2)
    weights = tuple((-1)**j * comb(n, j) for j in range(n+1))
    mass_bound = Fraction(2**n)
    # Each unit box acts as a centered difference of a primitive.
    if derivative < n:
        primitive = _primitive_evaluator(a, 1, h_radius, tolerance, n-1-derivative, mass_bound)
        results = {}
        for point in points:
            start = point + Fraction(n, 2)
            denominator = start.denominator
            pending = {start.numerator - j*denominator: weight
                       for j, weight in enumerate(weights)}
            results[point] = primitive(pending, denominator, Fraction(1))
        return results

    h_order = derivative-n
    offsets = tuple(Fraction(n, 2)-j for j in range(n+1))
    nodes = {abs(point+offset) for point in points for offset in offsets}
    nodes = {node for node in nodes if node < h_radius and (node or h_order % 2 == 0)}
    samples = (_evaluate_chan(nodes, a, 1, h_radius, tolerance/mass_bound, h_order)
               if nodes else {})
    results = {}
    zero = Fraction(0)
    for point in points:
        value, bound = zero, zero
        for offset, weight in zip(offsets, weights):
            node = point+offset
            sample, error = samples.get(abs(node), (zero, zero))
            if node < 0 and h_order % 2:
                sample = -sample
            value += weight*sample
            bound += abs(weight)*error
        results[point] = value, bound
    return results


def chan_controlled(x, a=2, n=1, *, derivative=0, atol=1e-12, rational=False):
    """Return (value, absolute error bound) for ch_{a,n} or its derivative.

    The bound applies to the supplied inputs. Floats are interpreted as their
    exact binary values. The bound includes the discarded tail and the
    merging of nearby nodes. Float outputs include rounding of the value.
    With rational=True both outputs are Fractions.
    """
    return _controlled(x, a, n, derivative, atol, rational, fipan=False)


def fipan_controlled(x, a=2, n=1, *, derivative=0, atol=1e-12, rational=False):
    """Return (value, absolute error bound) for fip_{a,n} or its derivative.

    Supports real a > 1 and nonnegative integer n and derivative.
    The bound and output formats follow chan_controlled.
    """
    return _controlled(x, a, n, derivative, atol, rational, fipan=True)


def _controlled(x, a, n, derivative, atol, rational, *, fipan):
    a = _as_fraction(a, 'a')
    if a <= 1:
        raise ValueError('a must be greater than 1')
    n = _integer(n, 'n', 0 if fipan else 1)
    derivative = _integer(derivative, 'derivative', 0)
    atol = _as_fraction(atol, 'atol')
    if atol <= 0:
        raise ValueError('atol must be positive')
    x = np.asarray(x, dtype=object)
    points = [_as_fraction(value, 'x') for value in x.flat]
    if fipan and n == 0:
        fipan, n = False, 1  # fip_{a,0} = h_a = ch_{a,1}
    radius = 1/(a-1) + Fraction(n, 2) if fipan else n/(a-1)
    active = {abs(point) for point in points
              if abs(point) < radius and (point or derivative % 2 == 0)}
    evaluate = _evaluate_fipan if fipan else _evaluate_chan
    tolerance = atol if rational else atol/2
    results = evaluate(active, a, n, radius, tolerance, derivative) if active else {}

    values = np.empty(x.size, dtype=object if rational else float)
    bounds = np.empty_like(values)
    zero = Fraction(0)
    for i, point in enumerate(points):
        value, bound = results.get(abs(point), (zero, zero))
        if point < 0 and derivative % 2:
            value = -value
        if rational:
            values[i], bounds[i] = value, bound
            continue
        try:
            rounded = float(value)
            total_bound = bound + abs(Fraction(rounded)-value)
            rounded_bound = float(total_bound)
        except OverflowError as error:
            raise ValueError('Float output overflowed. Use rational=True.') from error
        if Fraction(rounded_bound) < total_bound:
            rounded_bound = nextafter(rounded_bound, inf)
        if Fraction(rounded_bound) > atol:
            raise ValueError('The float result cannot meet atol. Use rational=True.')
        values[i], bounds[i] = rounded, rounded_bound
    if x.ndim == 0:
        return values.item(), bounds.item()
    return values.reshape(x.shape), bounds.reshape(x.shape)
