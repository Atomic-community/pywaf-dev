"""Affine coefficients for ch families with finitely many terminal moments."""

from fractions import Fraction
from functools import lru_cache
from math import comb, factorial

def _full_primitive(moments):
    """Build the whole-support polynomial for each order of primitive."""
    scaled_moments = [moment / factorial(2*k) for k, moment in enumerate(moments)]
    inverse_factorials = [Fraction(1, factorial(j)) for j in range(2*len(moments))]

    @lru_cache(maxsize=512)
    def full_primitive(order, point):
        return sum(scaled_moments[k] * point**(order-2*k) * inverse_factorials[order-2*k]
                   for k in range(order//2 + 1))

    return full_primitive


def gamma_estimate(a, moments):
    """Estimate gamma_a by running the zero-node recurrence backwards."""
    full_primitive = _full_primitive(moments)
    # For K = len(moments)-1, setting T_(2K+1)(0) to zero incurs at most
    # R**(2K+1)/(2*(2K+1)!) there. Each backward step contracts the error.
    at_zero = Fraction(0)
    for order in range(2*len(moments)-3, 0, -2):
        at_zero = (full_primitive(order+2, 2) - 2*at_zero) / (4*a**order)
    return Fraction(a, 2) * (1 - at_zero)


def ch2_coefficients(a, numerators, level, moments):
    """Yield (p, q) for ch_{a,2}(k / a**level) = p + q*gamma_a."""
    full_primitive = _full_primitive(moments)
    # gamma_a = a/2 * (1 - T_1(0)). At zero, refinement determines each higher
    # odd primitive from its predecessor and the full primitive at 2.
    at_zero = [(Fraction(1), Fraction(-2, a))]
    for order in range(3, 2*level + 2, 2):
        p, q = at_zero[-1]
        factor = 2*a**(order-2)
        at_zero.append((full_primitive(order, 2) / 2 - factor*p, -factor*q))
    return _affine_values(a, 2, numerators, level, full_primitive, {0: at_zero})


def _stencil(n):
    return tuple((n-2*j, (-1)**j * comb(n, j)) for j in range(n+1))


@lru_cache(maxsize=32)
def _ch3_system(n):
    """Build the terminal matrix and the rational offsets after reflection."""
    radius = n//2
    stencil = _stencil(n)
    matrix = []
    offsets = []
    for node in range(radius):
        row = [0] * radius
        whole_terms = []
        for shift, coefficient in stencil:
            point = 3*node + shift
            if point >= radius:
                whole_terms.append((point, coefficient))
            elif point > -radius:
                row[abs(point)] += coefficient
                if point < 0:
                    # At odd order, T(-s) = T(s) - P(s).
                    whole_terms.append((-point, -coefficient))
        matrix.append(tuple(row))
        offsets.append(tuple(whole_terms))
    return tuple(matrix), tuple(offsets)


@lru_cache(maxsize=32)
def _ch3_inverse(n):
    # Before folding by reflection, each parity block is a binomial
    # path matrix up to row and column signs. Ordered diagonal paths
    # can be chosen disjoint, hence the blocks are invertible by LGV.
    # Reflection commutes with the stencil, so its even restriction
    # (the folded matrix) is invertible too.
    matrix, _ = _ch3_system(n)
    size = len(matrix)
    rows = [[Fraction(value) for value in row] +
            [Fraction(i == j) for j in range(size)] for i, row in enumerate(matrix)]
    for i in range(size):
        pivot = next(j for j in range(i, size) if rows[j][i])
        rows[i], rows[pivot] = rows[pivot], rows[i]
        diagonal = rows[i][i]
        rows[i] = [value / diagonal for value in rows[i]]
        for j, row in enumerate(rows):
            if j != i and row[i]:
                factor = row[i]
                rows[j] = [value-factor*p for value, p in zip(row, rows[i])]
    return tuple(tuple(row[size:]) for row in rows)


def _offsets(whole, terms, order):
    return [sum(coefficient * whole(order, point) for point, coefficient in row)
            for row in terms]


def ch3_even_constants(n, moments):
    """Estimate ch_{3,n}(j), j=0,...,n/2-1, by backward refinement."""
    whole = _full_primitive(moments)
    matrix, terms = _ch3_system(n)
    current = (Fraction(0),) * len(matrix)
    width = 2**n
    # At an interior terminal node s the omitted primitive is bounded by
    # (s+n/2)**order / order!. The row norm of the stencil is <= 2**n.
    for order in range(2*len(moments)-1-n, n-2, -n):
        offsets = _offsets(whole, terms, order+n)
        current = tuple((p + sum(c*v for c, v in zip(row, current))) / (width*3**order)
                        for p, row in zip(offsets, matrix))
    return tuple(Fraction(3, width)*(p + sum(c*v for c, v in zip(row, current)))
                 for p, row in zip(_offsets(whole, terms, n-1), matrix))


def ch3_even_coefficients(n, numerators, level, moments):
    """Yield coefficients in the basis 1, ch_{3,n}(0), ..., ch_{3,n}(n/2-1)."""
    whole = _full_primitive(moments)
    _, terms = _ch3_system(n)
    inverse = _ch3_inverse(n)
    offsets = _offsets(whole, terms, n-1)
    width = 2**n
    current = [(-sum(c*p for c, p in zip(row, offsets)),
                *(Fraction(width, 3)*c for c in row)) for row in inverse]
    terminal = {node: [row] for node, row in enumerate(current)}
    for order in range(n-1, n*(level+1)-1, n):
        factor = width * 3**order
        offsets = _offsets(whole, terms, order+n)
        columns = tuple(zip(*((factor*p-offset, *(factor*q for q in tail))
                              for (p, *tail), offset in zip(current, offsets))))
        current = [tuple(sum(c*v for c, v in zip(row, column)) for column in columns)
                   for row in inverse]
        for node, row in enumerate(current):
            terminal[node].append(row)
    return _affine_values(3, n, numerators, level, whole, terminal)


def _affine_values(a, n, numerators, level, whole, terminal):
    """Refine T_j(s) = integral (s-u)_+**j / j! against ch_{a,n}(u).

    The stencil follows from integrating the n centered boxes at one scale.
    The interior primitives at integer nodes are supplied in terminal.
    """
    radius = Fraction(n, a-1)
    width = 2**n
    dimension = len(terminal[0][0])
    stencil = _stencil(n)

    denominator = a**level
    density_factor = Fraction(a, width)
    for numerator in numerators:
        scaled_x = Fraction(a*numerator, denominator)
        pending = {scaled_x+shift: sign*density_factor for shift, sign in stencil}
        value = [Fraction(0)] * dimension
        order = n-1
        while pending:
            refined = {}
            for point, weight in pending.items():
                if point >= radius:
                    value[0] += weight * whole(order, point)
                elif abs(point) in terminal:
                    if point < 0:
                        # Only odd primitive orders are used here.
                        value[0] -= weight * whole(order, -point)
                    for j, coefficient in enumerate(terminal[abs(point)][order//n]):
                        value[j] += weight * coefficient
                elif point > -radius and weight:
                    factor = weight / (width*a**order)
                    for shift, sign in stencil:
                        node = a*point + shift
                        refined[node] = refined.get(node, 0) + sign*factor
            pending = refined
            order += n
        yield tuple(value)
