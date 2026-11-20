"""Exact polynomial sums over signed knots on an integer lattice."""

from math import comb, lcm


def spline_values(knots, points, degree, moments, normalization):
    """Evaluate the moment-averaged truncated powers at sorted points.

    Knots are sorted (position, weight) pairs. The tail of the convolution
    must fit between knots around every query point. Its odd moments vanish.
    Both the knots and the tail moments are in the query lattice coordinates.
    """
    polynomial = [0] * (degree + 1)
    for k, moment in enumerate(moments):
        polynomial[degree - 2*k] = comb(degree, 2*k) * moment
    denominator = lcm(*(c.denominator for c in polynomial))
    coefficients = [int(c * denominator) for c in polynomial]
    factor = normalization / denominator

    knots = iter(knots)
    knot = next(knots, None)
    partial = [0] * (degree + 1)
    previous = last_step = None
    for point in points:
        if previous is not None:
            step = point - previous
            if step != last_step:
                powers = [step**r for r in range(degree + 1)]
                rows = [[comb(r, i) * powers[r-i] for i in range(r + 1)]
                        for r in range(degree + 1)]
                last_step = step
            partial = [sum(c*v for c, v in zip(row, partial)) for row in rows]

        while knot is not None and knot[0] < point:
            distance, weight = point - knot[0], knot[1]
            for r in range(degree + 1):
                partial[r] += weight
                weight *= distance
            knot = next(knots, None)

        yield factor * sum(c*v for c, v in zip(coefficients, partial))
        previous = point
