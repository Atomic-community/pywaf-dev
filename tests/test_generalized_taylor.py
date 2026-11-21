from fractions import Fraction as Q

import numpy as np
import pytest

from pywaf import AtomicKernel, decompose
from pywaf.decompose import GeneralizedTaylorSeries


def test_generalized_taylor_reproduces_a_quadratic_exactly():
    def jet(n, x):
        return ((1+x)**2, 2*(1+x), 2)[n]

    series = decompose.generalized_taylor(jet, max_order=2)
    assert isinstance(series, GeneralizedTaylorSeries)
    nodes = [Q(k, 64) for k in range(-64, 65)]
    for n in range(3):
        assert list(series(nodes, derivative=n, exact=True)) == [jet(n, x) for x in nodes]
    assert len(series.shifts) == len(series.coefficients)
    assert len(set(series.shifts)) == len(series.shifts)
    # Non-dyadic float samples exercise the Fourier path.
    x = np.linspace(-1, 1, 100).reshape(10, 10)
    for n in range(3):
        np.testing.assert_allclose(series(x, derivative=n), jet(n, x), atol=2e-13, rtol=0)


def _up_derivative(order, x):
    if abs(x) >= 1:
        return Q(0)
    if order == 0:
        return AtomicKernel.upm_dyadic(x.numerator, x.denominator.bit_length()-1, exact=True)
    return 2**order*(_up_derivative(order-1, 2*x+1)-_up_derivative(order-1, 2*x-1))


def test_generalized_taylor_interpolates_jets_and_converges():
    def jet(n, x):
        return (1+x/2)*_up_derivative(n, x)+(Q(n, 2)*_up_derivative(n-1, x) if n else 0)

    grid = [Q(k, 64) for k in range(-64, 65)]
    errors = []
    for maximum in (2, 4, 6):
        series = decompose.generalized_taylor(jet, max_order=maximum)
        for n in range(maximum+1):
            denominator = 2**max(n-1, 0)
            nodes = [Q(k, denominator) for k in range(-denominator, denominator+1)]
            assert list(series(nodes, derivative=n, exact=True)) == [jet(n, x) for x in nodes]
        current = []
        for n in (0, 1):
            exact = series(grid, derivative=n, exact=True)
            numeric = series(grid, derivative=n)
            np.testing.assert_allclose(numeric, exact.astype(float), atol=2e-13, rtol=0)
            current.append(max(abs(value-jet(n, x)) for value, x in zip(exact, grid)))
        errors.append(current)
    assert np.all(np.array(errors[1:]) < np.array(errors[:-1])/8)
    assert errors[-1][0] < Q(15, 100000)
    assert errors[-1][1] < Q(6, 10000)


def test_generalized_taylor_shape_zero_and_point_validation():
    series = decompose.generalized_taylor(lambda n, x: 0, max_order=1)
    assert series.shifts == series.coefficients == ()
    assert series(Q(1, 8), exact=True) == Q(0)
    assert series(np.empty((0, 2))).shape == (0, 2)
    with pytest.raises(ValueError, match='dyadic'):
        series(Q(1, 3), exact=True)
    with pytest.raises(ValueError, match='lie in'):
        series(1.1)
