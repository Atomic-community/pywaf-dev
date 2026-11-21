from fractions import Fraction as Q
from itertools import product
from math import prod, sqrt

import numpy as np
import pytest

from pywaf import AtomicKernel, FDESpec, FastAF
from pywaf.fde import advanced_pantograph_controlled


@pytest.mark.parametrize('kernel', [
    [(1, 1)],
    [(Q(1, 2), 1), (Q(9, 10), Q(5, 4))],
    [(Q(1, 2), 1), (Q(5, 6), Q(3, 2))],
    [(Q(1, 2), 1), (Q(3, 4), 2)],
])
def test_advanced_pantograph_published_cases(kernel):
    pytest.importorskip('flint')
    lam = Q(3, 2)
    x = np.array([[Q(-1), Q(0), Q(1, 3)], [Q(1), Q(7, 3), Q(4)]])
    values, bounds = advanced_pantograph_controlled(x, lam, kernel)
    assert values.shape == bounds.shape == x.shape
    assert np.all((0 <= bounds) & (bounds <= 1e-12))
    np.testing.assert_array_equal(values[0, :2], 0)
    np.testing.assert_array_equal(bounds[0, :2], 0)
    derivative, derivative_bound = advanced_pantograph_controlled(x, lam, kernel, derivative=1)
    scaled, scaled_bound = advanced_pantograph_controlled(lam*x, lam, kernel)
    for d, db, f, fb in zip(derivative.flat, derivative_bound.flat, scaled.flat, scaled_bound.flat):
        assert abs(Q(d)-lam**2*Q(f)) <= Q(db)+lam**2*Q(fb)

    # Independent atom from the spline cascade and a direct product expansion.
    jumps = [(right, following-height)
             for (right, height), (_, following) in zip(kernel, [*kernel[1:], (0, 0)])]
    terms = [(lam, 0, lam**2), *((lam, -right, lam**2*jump) for right, jump in jumps)]
    atom = FastAF.from_fde(FDESpec(terms, (0, kernel[-1][0]/(lam-1))),
                          n_iter=64, normalize='area')
    factors = []
    scale = Q(1)
    while scale*kernel[0][0] < x.max():
        factors.append([(0, 1), *((scale*right, jump) for right, jump in jumps)])
        scale *= lam
    reference = np.zeros(x.size)
    for combination in product(*factors):
        shift = sum(knot for knot, _ in combination)
        if shift < x.max():
            reference += float(prod(weight for _, weight in combination))*atom(
                (x-shift).astype(float).ravel(),
            )
    np.testing.assert_allclose(values.ravel(), reference, atol=2e-9, rtol=0)


@pytest.mark.parametrize('order', [0, 1, 3])
def test_advanced_pantograph_at_two_matches_signed_up_series(order):
    pytest.importorskip('flint')
    x = [Q(-1), Q(0), Q(1, 8), Q(3, 4), Q(1), Q(9, 8), Q(15, 4)]
    values, bounds = advanced_pantograph_controlled(x, 2, [(1, 1)], derivative=order)
    for point, value, bound in zip(x, values, bounds):
        if point <= 0 or point.denominator == 1:
            assert value == bound == 0
            continue
        cell = point.numerator//point.denominator
        argument = 2*(point-cell)-1
        sample, error = AtomicKernel.chan_controlled(argument, a=2, n=1, derivative=order,
                                                      atol=Q(1, 10**16), rational=True)
        scale = 2**(order+1)
        target = (-1)**cell.bit_count()*scale*sample
        assert abs(Q(value)-target) <= Q(bound)+scale*error
        assert bound <= 1e-12


def test_advanced_pantograph_real_dilation_and_signed_kernel():
    pytest.importorskip('flint')
    lam = sqrt(2)
    p = [(1, 1), (1.5, -.1), (2, .1)]
    x = Q(5, 4)
    d, db = advanced_pantograph_controlled(x, lam, p, derivative=1)
    f, fb = advanced_pantograph_controlled(Q(lam)*x, lam, p)
    assert abs(Q(d)-Q(lam)**2*Q(f)) <= Q(db)+Q(lam)**2*Q(fb)
    assert max(db, fb) <= 1e-12


def test_advanced_pantograph_checks_inputs_and_limits():
    pytest.importorskip('flint')
    with pytest.raises(ValueError, match='greater than 1'):
        advanced_pantograph_controlled(1, 1, [(1, 1)])
    with pytest.raises(ValueError, match='integral one'):
        advanced_pantograph_controlled(1, 2, [(2, 1)])
    with pytest.raises(ArithmeticError, match='max_shifts'):
        advanced_pantograph_controlled(5, Q(3, 2), [(1, 1)], max_shifts=1)
    with pytest.raises(ArithmeticError, match='max_terms'):
        advanced_pantograph_controlled(Q(1, 3), Q(3, 2), [(1, 1)], max_terms=1)
