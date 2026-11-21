from fractions import Fraction
from math import comb, e, factorial, pi, sqrt

import numpy as np
import pytest
from scipy.interpolate import BSpline, CubicSpline

from pywaf import AtomicKernel, FastAF
from pywaf._quadrature import gauss_legendre_grid


def test_upm_dyadic_exact_values():
    numerators = [np.iinfo(np.int64).min, -2, -1, 0, 1, 2, 3]
    expected = [Fraction(0), Fraction(0), Fraction(1, 2), Fraction(1),
                Fraction(1, 2), Fraction(0), Fraction(0)]
    values = AtomicKernel.upm_dyadic(np.array(numerators), level=1, exact=True)
    assert values == expected
    assert all(isinstance(value, Fraction) for value in values)
    assert AtomicKernel.upm_dyadic(1, level=1) == 0.5


def test_upm_dyadic_preserves_fractions_for_odd_m():
    values = AtomicKernel.upm_dyadic([7, 1, 3, 0, -3, 8, 9], level=3, m=3, exact=True)
    assert values == [
        Fraction(937, 10080), Fraction(9143, 10080), Fraction(6623, 10080),
        Fraction(1), Fraction(6623, 10080), Fraction(0), Fraction(0),
    ]


@pytest.mark.parametrize('m', [1, 2, 3])
def test_upm_dyadic_agrees_with_fourier(m):
    numerators = np.arange(-16, 17)
    values = AtomicKernel.upm_dyadic(numerators, level=4, m=m)
    fourier = AtomicKernel.upm(numerators / 16, m=m, nsum=320, nprod=64)
    np.testing.assert_allclose(values, fourier, atol=1e-7, rtol=0)


def test_upm_dyadic_rejects_oversized_grid():
    with pytest.raises(ValueError, match='exact table exceeds'):
        AtomicKernel.upm_dyadic(1, level=10**9)


def test_fupn_dyadic_exact_fractions_and_support():
    values = AtomicKernel.fupn_dyadic([2, -1, 0, 1, 6, -7], level=2, n=1, exact=True)
    assert values == [
        Fraction(1, 2), Fraction(107, 144), Fraction(31, 36),
        Fraction(107, 144), Fraction(0), Fraction(0),
    ]
    assert all(isinstance(value, Fraction) for value in values)
    value = AtomicKernel.fupn_dyadic(2, level=2, n=2, exact=True)
    assert isinstance(value, Fraction)
    assert value == Fraction(71, 144)
    assert AtomicKernel.fupn_dyadic(2, level=2, n=2) == float(value)


@pytest.mark.parametrize('a', [3, 4, 5])
def test_ha_adic_exact_partition_of_unity(a):
    # The periodized first box has constant height a/2. Convolution
    # with the tail preserves that height.
    step = 2*a
    for k in range(step):
        values = AtomicKernel.ha_adic(
            [k + j*step for j in range(-a, a+1)], level=2, a=a, exact=True,
        )
        assert all(isinstance(value, Fraction) for value in values)
        assert sum(values) == Fraction(a, 2)


def test_ha_adic_exact_fractions_for_odd_and_even_base():
    assert AtomicKernel.ha_adic([3, -4, 2, 5], level=2, a=3, exact=True) == [
        Fraction(3, 4), Fraction(25, 384), Fraction(551, 384), Fraction(0),
    ]
    assert AtomicKernel.ha_adic(3, level=2, a=4, exact=True) == Fraction(697, 360)
    assert AtomicKernel.ha_adic(3, level=2, a=4) == float(Fraction(697, 360))
    with pytest.raises(ValueError, match='a must be an integer'):
        AtomicKernel.ha_adic(1, level=1, a=2.5)


def test_rational_evaluators_agree_on_up():
    nodes = range(-18, 19)
    values = AtomicKernel.upm_dyadic(nodes, level=4, exact=True)
    assert AtomicKernel.ha_adic(nodes, level=4, a=2, exact=True) == values
    assert AtomicKernel.fupn_dyadic(nodes, level=4, n=0, exact=True) == values


@pytest.mark.parametrize('n', [0, 1, 2, 3, 8])
def test_fipan_adic_matches_fupn_on_dyadic_grids(n):
    for level in (0, 2, 4):
        radius = (n+2) * 2**level // 2
        nodes = range(-radius-1, radius+2)
        values = AtomicKernel.fipan_adic(nodes, level, a=2, n=n, exact=True)
        assert values == AtomicKernel.fupn_dyadic(nodes, level, n=n, exact=True)


def test_fipan_adic_exact_fractions_across_grid_parities():
    values = AtomicKernel.fipan_adic([2, -2, 9, 10], level=2, a=3, n=1, exact=True)
    assert values == [Fraction(521, 576), Fraction(521, 576), Fraction(0), Fraction(0)]
    assert all(isinstance(value, Fraction) for value in values)
    assert AtomicKernel.fipan_adic(2, level=2, a=3, n=2, exact=True) == Fraction(
        252726017, 335923200,
    )
    assert AtomicKernel.fipan_adic(2, level=2, a=4, n=2, exact=True) == Fraction(1211, 1440)
    assert AtomicKernel.fipan_adic(0, level=0, a=3, n=1, exact=True) == Fraction(1)
    assert AtomicKernel.fipan_adic(2, level=2, a=3, n=0, exact=True) == Fraction(551, 384)
    assert AtomicKernel.fipan_adic(2, level=2, a=3) == float(Fraction(521, 576))


def test_chan_adic_exact_fractions_and_support():
    values = AtomicKernel.chan_adic([3, -3, 19, 25], level=2, a=5, n=3, exact=True)
    assert values == [Fraction(51887113, 31948800)]*2 + [Fraction(0)]*2
    assert all(isinstance(value, Fraction) for value in values)
    assert AtomicKernel.chan_adic(3, level=2, a=5, n=3) == float(Fraction(51887113, 31948800))
    assert AtomicKernel.chan_adic([-16, 16], level=2, a=4, n=3, exact=True) == [0, 0]


@pytest.mark.parametrize('a,n', [(4, 3), (5, 3), (6, 5)])
def test_chan_adic_preserves_partition_of_unity(a, n):
    step = 2*a
    for k in range(step):
        values = AtomicKernel.chan_adic(
            [k + j*step for j in range(-a, a+1)], level=2, a=a, n=n, exact=True,
        )
        assert sum(values) == Fraction(a, 2)


def test_chan_adic_order_one_matches_ha():
    nodes = range(-10, 11)
    assert AtomicKernel.chan_adic(nodes, level=2, a=3, n=1, exact=True) == (
        AtomicKernel.ha_adic(nodes, level=2, a=3, exact=True)
    )


@pytest.mark.parametrize('a,n,level,numerators', [
    (3, 3, 2, [0, 1, 3, 9]),
    (4, 4, 2, [0, 1, 4, 16]),
    (5, 2, 2, [0, 1, 5, 25]),
    (2, 3, 3, [0, 1, 8, 24]),
])
def test_chan_adic_general_orders_agree_with_controlled(a, n, level, numerators):
    pytest.importorskip('flint')
    denominator = a**level
    points = [Fraction(k, denominator) for k in numerators]
    expected, bounds = AtomicKernel.chan_controlled(points, a=a, n=n, atol=1e-12)
    actual = AtomicKernel.chan_adic(numerators, level, a=a, n=n)
    np.testing.assert_allclose(actual, expected, atol=2e-11, rtol=0)
    assert np.all(np.asarray(bounds) <= 1e-12)


def test_chan_adic_general_orders_return_exact_affine_coefficients():
    pytest.importorskip('flint')
    assert AtomicKernel.chan_adic(1, 1, a=3, n=3, exact=True) == (
        Fraction(189, 256), Fraction(0),
    )
    assert AtomicKernel.chan_adic(1, 1, a=4, n=4, exact=True) == (
        Fraction(796052964809, 909428083200), Fraction(1, 18),
    )
    assert AtomicKernel.chan_adic(0, 0, a=4, n=3, exact=True) == Fraction(22, 15)
    assert AtomicKernel.chan_adic(22, 2, a=4, n=4, exact=True) == (Fraction(0), Fraction(0))


@pytest.mark.parametrize('evaluate', [AtomicKernel.fipan_adic, AtomicKernel.chan_adic])
def test_exact_konovalov_evaluators_require_a_greater_than_one(evaluate):
    with pytest.raises(ValueError, match='a must be an integer >= 2'):
        evaluate(0, level=0, a=1, exact=True)


def test_cup_dyadic_affine_coefficients_and_support():
    assert AtomicKernel.cup_dyadic(1, level=2, exact=True) == (
        Fraction(352031, 345600), Fraction(-3, 8),
    )
    nodes = [-5, -4, -3, -2, -1, 0, 1, 3, 4]
    expected = [
        (0, 0), (0, 0), (Fraction(-29, 144), Fraction(1, 4)),
        (Fraction(1, 2), Fraction(-1, 2)), (Fraction(101, 144), Fraction(-1, 4)),
        (0, 1), (Fraction(101, 144), Fraction(-1, 4)),
        (Fraction(-29, 144), Fraction(1, 4)), (0, 0),
    ]
    values = AtomicKernel.cup_dyadic(nodes, level=1, exact=True)
    assert values == expected
    assert all(isinstance(component, Fraction) for pair in values for component in pair)
    assert AtomicKernel.chan_adic(nodes, level=1, a=2, n=2, exact=True) == values


def test_cup_dyadic_reproduces_constant_and_linear_polynomials():
    d = 16
    shifts = range(-2, 3)
    for k in range(d):
        coefficients = AtomicKernel.cup_dyadic([k-j*d for j in shifts], 4, exact=True)
        p, q = zip(*coefficients)
        assert (sum(p), sum(q)) == (1, 0)
        assert sum(j*v for j, v in zip(shifts, p)) == Fraction(k, d)
        assert sum(j*v for j, v in zip(shifts, q)) == 0


def test_cup_dyadic_agrees_with_fourier_series():
    # Integrate exact dyadic up values squared with the trapezoid rule.
    # Both endpoints are zero, so every nonzero sample has weight 1/256.
    up = AtomicKernel.upm_dyadic(range(-256, 257), level=8, exact=True)
    gamma = float(sum(value**2 for value in up) / 256)
    k = np.arange(-130, 131)
    coefficients = AtomicKernel.cup_dyadic(k, level=6, exact=True)
    evaluated = [float(p) + float(q)*gamma for p, q in coefficients]
    fourier = AtomicKernel.chan(k / 64, a=2, n=2, nsum=220, nprod=35)
    np.testing.assert_allclose(evaluated, fourier, atol=2e-13, rtol=0)
    np.testing.assert_allclose(AtomicKernel.chan_adic(k, 6, a=2, n=2),
                               fourier, atol=2e-13, rtol=0)


def test_cup_dyadic_is_exact_on_equivalent_deep_nodes():
    assert AtomicKernel.cup_dyadic(11, level=32, exact=True) == (
        AtomicKernel.cup_dyadic(22, level=33, exact=True)
    )


def test_chan_adic_a3_affine_coefficients_and_symmetry():
    nodes = [0, 1, 2, 3, -4, 6, 7, 9, -10]
    values = AtomicKernel.chan_adic(nodes, level=2, a=3, n=2, exact=True)
    assert values == [
        (0, 1), (Fraction(235, 192), 0), (Fraction(319, 192), Fraction(-1, 2)),
        (Fraction(3, 4), 0), (Fraction(65, 384), Fraction(1, 4)),
        (Fraction(3, 4), Fraction(-1, 2)), (Fraction(5, 384), 0),
        (0, 0), (0, 0),
    ]
    assert all(isinstance(component, Fraction) for pair in values for component in pair)
    assert AtomicKernel.chan_adic([-k for k in nodes], 2, a=3, n=2, exact=True) == values


def test_chan_adic_a3_agrees_with_fourier_series():
    # Numerically integrate h_3**2 on its exact triadic samples, independently
    # of both the implemented gamma estimate and the Fourier series.
    d = 3**6
    radius = d//2
    samples = AtomicKernel.ha_adic(range(-radius, radius+1), 6, a=3, exact=True)
    gamma = float(sum(value**2 for value in samples) / d)
    k = np.arange(-82, 83)
    coefficients = AtomicKernel.chan_adic(k, 4, a=3, n=2, exact=True)
    evaluated = [float(p) + float(q)*gamma for p, q in coefficients]
    fourier = AtomicKernel.chan(k / 81, a=3, n=2, nsum=1000, nprod=30)
    np.testing.assert_allclose(evaluated, fourier, atol=2e-13, rtol=0)
    np.testing.assert_allclose(AtomicKernel.chan_adic(k, 4, a=3, n=2),
                               fourier, atol=2e-13, rtol=0)


@pytest.mark.parametrize('a', [3, 4, 5, 7])
def test_chan_adic_order_two_periodizes_to_a_over_two(a):
    for k in range(2*a):
        # Lattice step 2/a expressed in integer coordinates on the level-2 grid.
        nodes = [k + j*2*a for j in range(-2, 3)]
        p, q = zip(*AtomicKernel.chan_adic(nodes, 2, a=a, n=2, exact=True))
        assert (sum(p), sum(q)) == (Fraction(a, 2), 0)
    assert AtomicKernel.chan_adic(1, 1, a=a, n=2, exact=True) == (Fraction(a, 4), 0)


def test_chan_adic_a3_order_four_exact_triples():
    nodes = [0, 3, 6, -9, 12, 18, 19]
    triples = AtomicKernel.chan_adic(nodes, level=2, a=3, n=4, exact=True)
    assert triples == [
        (0, 1, 0), (Fraction(47, 64), 0, Fraction(-2, 3)),
        (Fraction(29, 32), Fraction(-2, 3), 0), (0, 0, 1),
        (Fraction(-5, 32), Fraction(1, 6), 0), (0, 0, 0), (0, 0, 0),
    ]
    assert all(isinstance(c, Fraction) for triple in triples for c in triple)
    assert AtomicKernel.chan_adic([-k for k in nodes], 2, a=3, n=4, exact=True) == triples


def test_chan_adic_a3_order_four_preserves_parity_and_periodization():
    d = 27
    nodes = range(-2*d, 2*d+1)
    triples = AtomicKernel.chan_adic(nodes, 3, a=3, n=4, exact=True)
    assert all(triple[1 if k % 2 else 2] == 0 for k, triple in zip(nodes, triples))
    for k in range(2*d//3):
        p, q0, q1 = zip(*triples[k::2*d//3])
        assert (sum(p), sum(q0), sum(q1)) == (Fraction(3, 2), 0, 0)


@pytest.mark.parametrize('a,level', [(3, 3), (1.5, 6)])
def test_chan_order_four_agrees_with_integrated_fde_spline(a, level):
    bound = int(4*a**level/(a-1))
    k = np.arange(-bound, bound+1)
    x = k/a**level
    spline = FastAF.from_rhs(*FastAF.fde_chan(a, 4), n_grid=16385, n_iter=64)
    fourier = AtomicKernel.chan(x, a=a, n=4, nsum=1000, nprod=40)
    np.testing.assert_allclose(spline(x), fourier, atol=5e-12, rtol=0)
    if a == 3:
        c0, c1 = spline([0, 1])
        triples = AtomicKernel.chan_adic(k, level, a=3, n=4, exact=True)
        evaluated = [float(p) + float(q0)*c0 + float(q1)*c1 for p, q0, q1 in triples]
        np.testing.assert_allclose(evaluated, spline(x), atol=5e-12, rtol=0)
        np.testing.assert_allclose(AtomicKernel.chan_adic(k, level, a=3, n=4),
                                   fourier, atol=2e-13, rtol=0)


def test_chan_adic_a3_order_six_exact_coefficients():
    nodes = [0, 1, -2, 3, 6, 9, 10]
    values = AtomicKernel.chan_adic(nodes, 1, a=3, n=6, exact=True)
    assert values == [
        (0, 1, 0, 0),
        (Fraction(429151, 614400), 0, Fraction(-5, 9), 0),
        (Fraction(343351, 384000), Fraction(-32, 45), 0, Fraction(7, 9)),
        (0, 0, 1, 0), (0, 0, 0, 1), (0, 0, 0, 0), (0, 0, 0, 0),
    ]
    assert all(isinstance(c, Fraction) for row in values for c in row)


@pytest.mark.parametrize('n', [6, 8, 10, 12])
def test_chan_adic_a3_even_orders_periodize_coefficientwise(n):
    level = 2
    step = 2*3**(level-1)
    bound = n*3**level//2
    nodes = range(-bound, bound+1)
    rows = AtomicKernel.chan_adic(nodes, level, a=3, n=n, exact=True)
    assert len(rows[0]) == n//2+1
    for residue in range(step):
        sums = tuple(map(sum, zip(*rows[residue::step])))
        assert sums == (Fraction(3, 2),) + (0,)*(n//2)


def _chan_integral_spline(a, n, iterations, panels_per_box=4):
    radius = n/(a-1)
    grid = np.linspace(-radius, radius, 4097)
    u, weights = gauss_legendre_grid(np.linspace(-n, n, panels_per_box*n+1), 8)
    box_spline = BSpline.basis_element(np.arange(-n, n+1, 2))
    weights *= box_spline(u) / 2
    evaluation_points = (a*grid[:, None] - u).ravel()

    # Apply C(x) = a * integral B_n(u)*C(a*x-u) du using a cubic spline for C.
    y = np.maximum(1-np.abs(grid)/radius, 0) / radius
    for _ in range(iterations):
        spline = CubicSpline(grid, y, extrapolate=False)
        samples = np.nan_to_num(spline(evaluation_points)).reshape(grid.size, u.size)
        y = a * (samples @ weights)
        y /= np.trapezoid(y, x=grid)
    return CubicSpline(grid, y, extrapolate=False)


def test_chan_adic_a3_order_six_agrees_with_fourier_and_integral_spline():
    a, n = 3, 6
    spline = _chan_integral_spline(a, n, iterations=42)
    k = np.arange(-243, 244)
    x = k/81
    fourier = AtomicKernel.chan(x, a=a, n=n, nsum=900, nprod=42)
    values = AtomicKernel.chan_adic(k, 4, a=a, n=n)
    np.testing.assert_allclose(values, fourier, atol=2e-13, rtol=0)
    np.testing.assert_allclose(values, spline(x), atol=5e-12, rtol=0)


@pytest.mark.parametrize('n', [3, 4, 5, 6])
@pytest.mark.parametrize('a', [Fraction(4, 3), sqrt(2), e, pi])
def test_chan_controlled_orders_agree_with_fourier_and_spline(a, n):
    base = float(a)
    radius = float(n/(a-1))
    x = np.linspace(-radius, radius, 13)
    spline = _chan_integral_spline(base, n, iterations=58, panels_per_box=12 if n == 3 else 4)
    fourier = AtomicKernel.chan(x, a=base, n=n, nsum=1100, nprod=64)
    values, bounds = AtomicKernel.chan_controlled(x, a=a, n=n, atol=1e-12)
    assert np.all((0 <= bounds) & (bounds <= 1e-12))
    np.testing.assert_array_less(np.abs(values-fourier), bounds + 5e-14)
    np.testing.assert_allclose(values, spline(x), atol=2e-10, rtol=0)


def test_chan_controlled_rational_encloses_exact_values():
    xs = np.array([[Fraction(-4, 9), Fraction(2, 9)], [0, 1]], dtype=object)
    reference = np.array([[Fraction(25, 384), Fraction(551, 384)],
                          [Fraction(3, 2), Fraction(0)]])
    for atol in (Fraction(1, 10**5), Fraction(1, 10**22)):
        values, bounds = AtomicKernel.chan_controlled(xs, a=3, n=1, atol=atol, rational=True)
        assert values.shape == bounds.shape == xs.shape
        assert all(isinstance(value, Fraction) for value in values.flat)
        assert all(isinstance(bound, Fraction) for bound in bounds.flat)
        assert np.all(np.abs(values-reference) <= bounds)
        assert np.all(bounds <= atol)


def test_chan_controlled_reports_float_rounding_and_exact_zero():
    x = Fraction(4, 9)
    value, bound = AtomicKernel.chan_controlled(x, a=3, n=1, atol=1e-12)
    assert abs(Fraction(value)-Fraction(25, 384)) <= Fraction(bound)
    assert AtomicKernel.chan_controlled(4, a=2, n=1) == (0.0, 0.0)
    with pytest.raises(ValueError, match='rational=True'):
        AtomicKernel.chan_controlled(x, a=3, n=1, atol=Fraction(1, 10**25))


@pytest.mark.parametrize('kwargs', [
    {'a': 1}, {'a': np.inf}, {'n': 0}, {'n': 1.5}, {'atol': 0}, {'atol': np.nan},
    {'derivative': -1}, {'derivative': 1.5},
])
def test_chan_controlled_validates_inputs(kwargs):
    with pytest.raises(ValueError):
        AtomicKernel.chan_controlled(0, **kwargs)


def test_chan_controlled_derivatives_enclose_exact_values():
    x = Fraction(4, 9)
    for order, expected in [(1, Fraction(-27, 8)), (2, Fraction(729, 8))]:
        values, bounds = AtomicKernel.chan_controlled(
            [-x, 0, x, Fraction(1, 2), 1], a=3, n=1, derivative=order,
            atol=Fraction(1, 10**22), rational=True,
        )
        assert abs(values[2]-expected) <= bounds[2]
        assert values[0] == (-1)**order * values[2]
        assert bounds[0] == bounds[2] <= Fraction(1, 10**22)
        assert list(values[-2:]) == list(bounds[-2:]) == [0, 0]
        if order % 2:
            assert values[1] == bounds[1] == 0


@pytest.mark.parametrize('a,n,order', [
    (Fraction(4, 3), 2, 1), (sqrt(2), 3, 2), (e, 4, 4), (pi, 4, 5),
])
def test_chan_controlled_derivatives_agree_with_fourier(a, n, order):
    radius = float(n/(a-1))
    x = radius * np.array([-0.8, -0.4, -0.1, 0, 0.1, 0.4, 0.8])
    values, bounds = AtomicKernel.chan_controlled(x, a=a, n=n, derivative=order, atol=2e-11)
    omega = np.pi*np.arange(1, 1300)/radius
    coeff = AtomicKernel.ft_chan(omega, a=float(a), n=n, nprod=60) * omega**order
    trig = np.sin if order % 2 else np.cos
    series = ((-1)**((order+1)//2) / radius) * (trig(np.outer(x, omega)) @ coeff)
    assert np.all((0 <= bounds) & (bounds <= 2e-11))
    np.testing.assert_array_less(np.abs(values-series), bounds+2e-12)


def test_chan_controlled_first_derivative_agrees_with_integral_spline():
    a = Fraction(4, 3)
    x = np.linspace(-8, 8, 17)
    values, _ = AtomicKernel.chan_controlled(x, a=a, n=4, derivative=1, atol=1e-11)
    spline = _chan_integral_spline(float(a), 4, iterations=58)
    np.testing.assert_allclose(values, spline(x, 1), atol=2e-9, rtol=0)


def test_fipan_controlled_encloses_exact_grid_values():
    atol = Fraction(1, 10**14)
    nodes = np.array([[-11, -2, 0], [1, 2, 11]])
    for n in range(4):
        exact = AtomicKernel.fipan_adic(nodes.ravel(), 2, a=3, n=n, exact=True)
        values, bounds = AtomicKernel.fipan_controlled(
            nodes.astype(object)/Fraction(9), a=3, n=n, atol=atol, rational=True,
        )
        assert values.shape == bounds.shape == nodes.shape
        for value, bound, target in zip(values.flat, bounds.flat, exact):
            assert isinstance(value, Fraction) and isinstance(bound, Fraction)
            assert abs(value-target) <= bound <= atol


@pytest.mark.parametrize('order, target', [(1, Fraction(-31, 36)), (2, Fraction(-2))])
def test_fipan_controlled_derivative_encloses_exact_value(order, target):
    atol = Fraction(1, 10**14)
    x = Fraction(1, 4)
    values, bounds = AtomicKernel.fipan_controlled(
        [x, -x, Fraction(3, 2), -2], a=2, n=1,
        derivative=order, atol=atol, rational=True,
    )
    assert abs(values[0]-target) <= bounds[0] <= atol
    assert values[1] == (-1)**order * values[0]
    assert bounds[1] == bounds[0]
    assert all(value == 0 for value in values[2:])
    assert all(bound == 0 for bound in bounds[2:])


def test_fipan_controlled_derivative_below_n_encloses_exact_value():
    atol = Fraction(1, 10**14)
    right, left = AtomicKernel.fipan_adic([3, -1], 2, a=2, n=1, exact=True)
    value, bound = AtomicKernel.fipan_controlled(
        Fraction(1, 4), a=2, n=2, derivative=1, atol=atol, rational=True,
    )
    assert abs(value-(right-left)) <= bound <= atol


def test_fipan_controlled_zero_order_family_is_ha():
    a = Fraction(4, 3)
    x = Fraction(1, 5)
    assert AtomicKernel.fipan_controlled(x, a=a, n=0, derivative=2) == (
        AtomicKernel.chan_controlled(x, a=a, n=1, derivative=2)
    )
    assert AtomicKernel.fipan_controlled(0, a=a, n=2, derivative=3) == (0.0, 0.0)
    with pytest.raises(ValueError, match='Use rational=True'):
        AtomicKernel.fipan_controlled(Fraction(1, 4), derivative=1, atol=Fraction(1, 10**25))


def _ha_integral_spline(a):
    radius = 1/(a-1)
    grid = np.linspace(-radius, radius, 32769)
    left = np.clip(a*grid-1, -radius, radius)
    right = np.clip(a*grid+1, -radius, radius)
    density = (1-np.abs(grid)/radius) / radius
    for _ in range(65):
        # Integrate h'(x)=a²/2*(h(ax+1)-h(ax-1)) once.
        primitive = CubicSpline(grid, density).antiderivative()
        density = (a/2) * (primitive(right)-primitive(left)) / primitive(radius)
    return CubicSpline(grid, density, extrapolate=False)


def _fipan_from_integral_spline(x, a, n, order, spline):
    radius = 1/(a-1)
    nodes = x[:, None] + n/2 - np.arange(n+1)
    if order < n:
        # Continue the primitive of the zero-extended spline on the right.
        primitive = spline.antiderivative(n-order)
        tail = [primitive(radius, k)/factorial(k) for k in range(n-order)]
        samples = np.where(nodes <= radius, primitive(np.clip(nodes, -radius, radius)),
                           np.polynomial.polynomial.polyval(nodes-radius, tail))
        samples[nodes <= -radius] = 0
    else:
        inside = np.abs(nodes) < radius
        samples = np.zeros_like(nodes)
        samples[inside] = spline(nodes[inside], order-n)
    return samples @ [(-1)**j * comb(n, j) for j in range(n+1)]


@pytest.mark.parametrize('a, n', [(Fraction(4, 3), 2), (sqrt(2), 1), (e, 2), (pi, 3)])
def test_fipan_controlled_agrees_with_fourier_and_integral_spline(a, n):
    atol = 1e-12
    base = float(a)
    radius = n/2 + 1/(base-1)
    x = np.linspace(-0.93, 0.93, 13) * radius
    omega = np.pi*np.arange(1, 32001)/radius
    coeff = AtomicKernel.ft_fipan(omega, a=base, n=n, nprod=80)
    spline = _ha_integral_spline(base)
    for order in sorted({0, 1, n, n+1}):
        values, bounds = AtomicKernel.fipan_controlled(x, a=a, n=n, derivative=order, atol=atol)
        trig = np.sin if order % 2 else np.cos
        series = (-1)**((order+1)//2) * (trig(np.outer(x, omega)) @ (coeff*omega**order))
        series = (series + (0.5 if order == 0 else 0)) / radius
        integral = _fipan_from_integral_spline(x, base, n, order, spline)
        assert np.all((0 <= bounds) & (bounds <= atol))
        np.testing.assert_array_less(np.abs(values-series), bounds+2e-12)
        np.testing.assert_allclose(values, integral, atol=5e-10, rtol=0)
