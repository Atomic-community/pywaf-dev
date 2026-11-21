from fractions import Fraction as Q

import numpy as np
import pytest

from pywaf import AtomicKernel
from pywaf.fde import (reflected_dyadic_bvp, wrapped_dyadic_bvp,
                     wrapped_dyadic_parameter)


def test_reflected_bvp_fabius_density():
    x = np.linspace(0, 1, 33)
    values = reflected_dyadic_bvp(x, 2, left=0, right=1, exact=True)
    assert (values[0], values[8], values[16], values[-1]) == (0, Q(5, 72), Q(1, 2), 1)
    np.testing.assert_array_equal(values+values[::-1], 1)
    derivative = reflected_dyadic_bvp(x, 2, left=0, right=1, derivative=1)
    np.testing.assert_allclose(derivative, 2*AtomicKernel.up(2*x-1, nsum=512, nprod=60),
                               atol=2e-13, rtol=0)


@pytest.mark.parametrize('a,left,right,mode', [(3, -1, 5, None), (8, 0, 0, 1), (32, 0, 0, -2)])
def test_reflected_bvp_satisfies_both_branches(a, left, right, mode):
    kwargs = dict(a=a, left=left, right=right, mode_value=mode, exact=True)
    step = Q(1, 2**20)
    for x in (Q(7, 64), Q(55, 64)):
        numerical = (reflected_dyadic_bvp(x+step, **kwargs)
                     - reflected_dyadic_bvp(x-step, **kwargs))/(2*step)
        expected = a*reflected_dyadic_bvp(2*min(x, 1-x), **kwargs)
        assert reflected_dyadic_bvp(x, derivative=1, **kwargs) == expected
        assert abs(numerical-expected) < Q(1, 10**7)
    if mode is not None:
        assert reflected_dyadic_bvp(Q(1, a), **kwargs) == mode
    assert tuple(reflected_dyadic_bvp([0, 1], **kwargs)) == (left, right)


def test_reflected_bvp_checks_boundary_data_and_resonance():
    with pytest.raises(ValueError, match='Boundary values'):
        reflected_dyadic_bvp(0, 2, left=1, right=1)
    with pytest.raises(ValueError, match='No solution'):
        reflected_dyadic_bvp(0, 8, left=-6, right=10)
    with pytest.raises(ValueError, match='Infinitely many'):
        reflected_dyadic_bvp(0, 8, left=0, right=0)
    with pytest.raises(ValueError, match='dyadic coordinates'):
        reflected_dyadic_bvp(Q(1, 3), 0, left=1, right=1, exact=True)
    assert reflected_dyadic_bvp(Q(1, 3), 0, left=1, right=1) == 1


@pytest.mark.parametrize('bracket,reference', [((10, 11), 10.195227332931714),
                                              ((-53, -52), -52.1525463330584)])
def test_wrapped_bvp_bernoulli_series_and_both_branches(bracket, reference):
    from math import comb, factorial

    a = wrapped_dyadic_parameter(*bracket)
    assert a == pytest.approx(reference, abs=5e-13)
    numbers = [Q(1)]
    for n in range(1, 21):
        numbers.append(-sum(comb(n+1, k)*numbers[k] for k in range(n))/(n+1))
    residual = sum(number*Q(a)**n/(2**(n*(n-1)//2)*factorial(n))
                   for n, number in enumerate(numbers))
    assert abs(residual) < Q(1, 10**11)

    x = np.array([0.13, 0.31, 0.59, 0.84])
    F = lambda points: wrapped_dyadic_bvp(points, a, left=0, right=1)
    assert tuple(F([0, 0.5, 1])) == (0, 0.5, 1)
    np.testing.assert_allclose(F(x[:2]+0.5)-F(x[:2]), 0.5, atol=5e-14, rtol=0)
    step = 2**-20
    np.testing.assert_allclose((F(x+step)-F(x-step))/(2*step), a*F(np.remainder(2*x, 1)),
                               atol=2e-6, rtol=0)
    assert wrapped_dyadic_bvp(0.5, a, left=0, right=1, derivative=1, side='left') == pytest.approx(a)
    assert wrapped_dyadic_bvp(0.5, a, left=0, right=1, derivative=1, side='right') == 0
    assert wrapped_dyadic_bvp(1, a, left=0, right=1, derivative=1) == pytest.approx(a)


def test_wrapped_bvp_checks_bracket_parameter_and_corner():
    with pytest.raises(ValueError, match='sign change'):
        wrapped_dyadic_parameter(-3, -2)
    assert wrapped_dyadic_parameter(2, 3) == pytest.approx(2.532806928123582)
    with pytest.raises(ValueError, match='approximate a root'):
        wrapped_dyadic_bvp(0, 10, left=0, right=1)
    a = wrapped_dyadic_parameter(9100, 9103)
    assert wrapped_dyadic_bvp(0.5, a, left=0, right=1) == 0.5
    with pytest.raises(ValueError, match='requires a side'):
        wrapped_dyadic_bvp(0.5, a, left=0, right=1, derivative=1)
