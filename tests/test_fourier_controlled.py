from collections import OrderedDict
from fractions import Fraction

import numpy as np
import pytest
from scipy.interpolate import CubicSpline

from pywaf import AtomicKernel


def test_hup_spectrum_is_reflected_convolution():
    t = np.linspace(-9, 9, 41)
    spectrum = AtomicKernel.ft_hupa(t, a=3)
    np.testing.assert_allclose(spectrum, abs(AtomicKernel.ft_eupa(t, a=3))**2)
    np.testing.assert_allclose(spectrum, spectrum[::-1], atol=1e-15)
    assert abs(AtomicKernel.hupa_deriv(0, a=3)) < 1e-15


def test_scup_spectrum_is_reflected_convolution_at_resonance():
    a = 0.5
    t = np.array([0, np.pi, -np.pi, 2*np.pi, -2*np.pi])
    expected = AtomicKernel.ft_tupa(t, a=a)*AtomicKernel.ft_tupa(-t, a=a)
    np.testing.assert_allclose(AtomicKernel.ft_scupa(t, a=a), expected)


def _weighted_convolution(grid, values, x, shift):
    primitive = CubicSpline(grid, np.exp(-shift*grid)*values).antiderivative()
    right = primitive(np.clip(x+1, grid[0], grid[-1]))
    left = primitive(np.clip(x-1, grid[0], grid[-1]))
    norm = np.sinh(shift)/shift if shift else 1
    return np.exp(shift*x)*(right-left)/(2*norm)


def _integral_spline(shift, paired):
    radius = 2 if paired else 1
    grid = np.linspace(-radius, radius, 8193)
    values = (1-abs(grid)/radius)/radius
    if paired:
        inner_grid = np.linspace(-3, 3, 12289)
    for _ in range(52):
        if paired:
            inner = _weighted_convolution(grid, values, inner_grid, shift)
            values = 2*_weighted_convolution(inner_grid, inner, 2*grid, -shift)
        else:
            values = 2*_weighted_convolution(grid, values, 2*grid, shift)
        values /= CubicSpline(grid, values).integrate(-radius, radius)
    return CubicSpline(grid, values)


def _spline_derivative(spline, x, shift, paired, order):
    radius = 2 if paired else 1
    inside = abs(x) < radius
    if order == 0 or (paired and order == 1):
        return np.where(inside, spline(np.clip(x, -radius, radius), order), 0)
    norm = np.sinh(shift)/shift
    if paired:
        left, middle, right = (_spline_derivative(spline, 2*x+offset, shift, paired, 0)
                               for offset in (2, 0, -2))
        value = 4*shift**2*spline(np.clip(x, -radius, radius)) + (
            2/norm**2 * (left-2*np.cosh(2*shift)*middle+right)
        )
    else:
        previous = _spline_derivative(spline, x, shift, paired, order-1)
        left = _spline_derivative(spline, 2*x+1, shift, paired, order-1)
        right = _spline_derivative(spline, 2*x-1, shift, paired, order-1)
        value = 2*shift*previous + (2**order/norm)*(np.exp(-shift)*left-np.exp(shift)*right)
    return np.where(inside, value, 0)


@pytest.mark.parametrize('name, a, shift, paired', [
    ('eupa', 2, np.log(2)/2, False),
    ('hupa', 2, np.log(2)/2, True),
    ('tupa', Fraction(1, 2), 0.5j*np.pi, False),
    ('tupa', Fraction(2, 5), 0.4j*np.pi, False),
    ('scupa', Fraction(1, 2), 0.5j*np.pi, True),
])
def test_controlled_fourier_agrees_with_integral_spline(name, a, shift, paired):
    pytest.importorskip('flint')
    radius = 2 if paired else 1
    xs = radius*np.array([[-0.91, -0.39, -0.12], [0, 0.19, 0.56]])
    spline = _integral_spline(shift, paired)
    evaluate = getattr(AtomicKernel, f'{name}_controlled')
    tolerances = [2e-11, 2e-8, 5e-9]
    for derivative, spline_tolerance in enumerate(tolerances):
        values, bounds = evaluate(xs, a=a, derivative=derivative, atol=1e-12)
        assert values.shape == bounds.shape == xs.shape
        assert np.all((bounds >= 0) & (bounds <= 1e-12))
        expected = _spline_derivative(spline, xs, shift, paired, derivative)
        np.testing.assert_array_less(abs(values-expected), bounds+spline_tolerance)


def test_controlled_fourier_includes_float_rounding():
    pytest.importorskip('flint')
    x = Fraction(1, 4)
    value, error = AtomicKernel.eupa_controlled(x, a=1)
    assert abs(Fraction(value)-Fraction(67, 72)) <= Fraction(error)
    with pytest.raises(ValueError, match='float result'):
        AtomicKernel.eupa_controlled(x, a=1, atol=Fraction(1, 10**23))


def test_controlled_fourier_symmetry_and_term_limit():
    pytest.importorskip('flint')
    values, bounds = AtomicKernel.tupa_controlled([-0.23, 0.23, 1], derivative=1)
    assert values[0] == -values[1].conjugate()
    assert bounds[0] == bounds[1]
    assert values[2] == bounds[2] == 0
    assert AtomicKernel.hupa_controlled(0, derivative=3) == (0.0, 0.0)
    with pytest.raises(ArithmeticError, match='max_terms'):
        AtomicKernel.eupa_controlled(0, max_terms=1)
    with pytest.raises(ValueError, match='positive integer'):
        AtomicKernel.scupa_controlled(0, a=1)


def test_half_integer_tup_uses_sparse_harmonics_for_third_derivative():
    pytest.importorskip('flint')
    x = 0.25
    value, error = AtomicKernel.tupa_controlled(x, derivative=3, max_terms=4096)
    omega = np.pi*np.arange(-4096, 4097)
    spectrum = AtomicKernel.ft_tupa(omega, nprod=60)
    reference = np.sum(np.exp(1j*omega*x)*(1j*omega)**3*spectrum)/2
    assert error <= 1e-12
    assert abs(value-reference) <= error+2e-11


def test_tup_third_derivative_from_values_agrees_with_direct_fourier(monkeypatch):
    pytest.importorskip('flint')
    from pywaf import _fourier_controlled

    points = [Fraction(-1, 2), 0, Fraction(1, 4), Fraction(2, 3)]
    points.extend(Fraction(k, 17) for k in range(1, 7))
    options = {'a': Fraction(2, 5), 'derivative': 3, 'atol': 1e-12}
    accelerated, error = AtomicKernel.tupa_controlled(points, **options, max_terms=2048)
    monkeypatch.setattr(_fourier_controlled, '_tup_from_values', lambda *args: None)
    monkeypatch.setattr(_fourier_controlled, '_sum_tup_blocks', lambda *args: {})
    direct, direct_error = AtomicKernel.tupa_controlled(points, **options)
    assert np.all((error >= 0) & (error <= options['atol']))
    for fast, slow, fast_bound, slow_bound in zip(accelerated, direct, error, direct_error):
        dx = Fraction(fast.real)-Fraction(slow.real)
        dy = Fraction(fast.imag)-Fraction(slow.imag)
        assert dx**2+dy**2 <= (Fraction(fast_bound)+Fraction(slow_bound))**2


def test_tup_caches_certified_series_across_points(monkeypatch):
    pytest.importorskip('flint')
    from pywaf import _fourier_controlled

    monkeypatch.setattr(_fourier_controlled, '_series_cache', OrderedDict())
    original_series = _fourier_controlled._series
    calls = []

    def counted_series(*args):
        calls.append(args[1])
        return original_series(*args)

    monkeypatch.setattr(_fourier_controlled, '_series', counted_series)
    x = Fraction(1, 4)
    options = {'a': Fraction(2, 5), 'derivative': 3, 'atol': 1e-12}
    value, error = AtomicKernel.tupa_controlled(x, **options)
    values, bounds = AtomicKernel.tupa_controlled([x, Fraction(-2, 3)], **options)
    assert calls == [0]
    assert (values[0], bounds[0]) == (value, error)
    assert np.all((bounds >= 0) & (bounds <= options['atol']))

    AtomicKernel.tupa_controlled(x, **{**options, 'atol': 5e-13})
    assert calls == [0, 0]
    with pytest.raises(ArithmeticError, match='max_terms'):
        AtomicKernel.tupa_controlled(x, **options, max_terms=1)


@pytest.mark.parametrize('evaluate, shift, center', [
    (AtomicKernel.hupa_controlled, np.log(2)/2, np.cosh(np.log(2))),
    (AtomicKernel.scupa_controlled, np.pi*0.5j, np.cos(np.pi)),
])
def test_paired_fde_from_weighted_convolution(evaluate, shift, center):
    pytest.importorskip('flint')
    x = np.array([0.09, 0.31, 0.69])
    value, _ = evaluate(x)
    second, _ = evaluate(x, derivative=2)
    shifted, _ = evaluate(2*x[:, None]+np.array([2, 0, -2]))
    coefficient = (2/(np.sinh(shift)/shift)**2).real
    rhs = coefficient*(shifted @ [1, -2*center, 1])
    lhs = second-(4*shift**2).real*value
    np.testing.assert_allclose(lhs, rhs, atol=1e-10, rtol=0)
