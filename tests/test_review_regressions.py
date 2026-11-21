from fractions import Fraction

import numpy as np
import pytest

from pywaf import AtomicKernel, FDESpec, FastAF, OperatorAtom, Wavelet, polynomial, solve_fde


def test_spline_polynomial_derivatives():
    x = np.linspace(-1, 1, 17)
    spline = FastAF(x, x**3 + x*x, (-1, 1))
    points = np.array([0., .125, .21])
    np.testing.assert_allclose(spline.derivative(points, 2), 6*points+2, atol=1e-12)
    np.testing.assert_allclose(spline.derivative(points, 3), 6, atol=1e-11)


def test_iterative_preserves_second_order_operator():
    family = polynomial.chan_spec(3, 2)
    points = np.linspace(-.8, .8, 21)
    expected = polynomial.evaluate(points, family, nsum=256, nprod=40)
    actual = solve_fde(family, points, method='iterative', n_iter=9, n_grid=257)
    np.testing.assert_allclose(actual, expected, atol=.003)


def test_helmholtz_derivatives_and_iterative_operator():
    pytest.importorskip('flint')
    c = np.pi**2/2
    spec = FDESpec(((2, 2, c), (2, 0, 2*c), (2, -2, c)),
                   (-2, 2), order=2, kappa_sq=np.pi**2)
    points = np.array([-.6, -.25, 0., .25, .6])
    expected = AtomicKernel.scupa(points, .5, nsum=1024, nprod=40)
    actual = solve_fde(spec, points, method='iterative', n_iter=12, n_grid=1025)
    np.testing.assert_allclose(actual, expected, atol=.003)
    spline = FastAF.from_fde(spec, n_iter=20, n_grid=4097)
    expected_d2, _ = AtomicKernel.scupa_controlled(points, .5, derivative=2, atol=1e-10)
    np.testing.assert_allclose(spline.derivative(points, 2), expected_d2, atol=2e-6)
    np.testing.assert_allclose(spline.derivative(points, 2)+np.pi**2*spline(points),
                               spec.rhs(spline, points), atol=1e-12)


def test_convolution_preserves_mother_order():
    family = polynomial.f_nm_spec(polynomial.chan_spec(2, 2), 2, 0)
    assert family.fde_order == 2
    points = np.linspace(-.8, .8, 31)
    expected = polynomial.evaluate(points, family, nsum=512, nprod=40)
    actual = solve_fde(family, points, n_iter=12, n_grid=4097)
    np.testing.assert_allclose(actual, expected, atol=2e-5)


def test_operator_mask_accepts_rational_geometry():
    pytest.importorskip('sympy')
    atom = OperatorAtom({1: 3}, h=.1)
    shifts = (Fraction(3, 10), Fraction(1, 10), Fraction(-1, 10), Fraction(-3, 10))
    terms = tuple((2, shift, float(c)) for shift, c in zip(shifts, atom._mask))
    spec = FDESpec(terms, atom.support, order=3, operator={0: -1, 1: 3, 2: -3, 3: 1})
    result = OperatorAtom.from_fde(spec, method='fourier')
    np.testing.assert_allclose(result([0, .1]), atom([0, .1]), atol=1e-12)


def test_operator_mask_rejects_reversed_small_coefficients():
    pytest.importorskip('sympy')
    atom = OperatorAtom({1e-10: 1}, h=1e10)
    terms = tuple((2, float(-t), float(-c)) for t, c in zip(atom._offsets, atom._mask))
    spec = FDESpec(terms, atom.support, operator={1: 1, 0: -1e-10})
    with pytest.raises(ValueError, match='mask'):
        OperatorAtom.from_fde(spec, method='fourier')


def test_controlled_fourier_preserves_exact_frequency():
    flint = pytest.importorskip('flint')
    atom = OperatorAtom({0: 1})
    value, bound = atom.fourier_controlled(Fraction(44, 7), atol=1e-19)
    with flint.ctx.workprec(260):
        w = flint.arb(flint.fmpq(44, 7))
        reference = flint.arb(1)
        for j in range(1, 161):
            reference *= (w/2**j).sinc()
        reference += flint.arb(0, (w*w/(18*2**320)).abs_upper())
        assert abs(reference-flint.arb(value.real)) <= flint.arb(bound)
    assert bound <= 1e-19


@pytest.mark.parametrize('length', [4, 5, 32, 33])
def test_wavelet_reconstruction_filter_parity(length):
    filters = Wavelet('up').filter(length)
    np.testing.assert_array_equal(filters['rec_hi'], filters['dec_hi'][::-1])


def test_fourier_spectra_preserve_nd_shape():
    points = np.array([[0., 1.], [2., 3.]])
    expected = polynomial.ft_up(points.ravel(), nprod=5).reshape(points.shape)
    np.testing.assert_array_equal(polynomial.ft_up(points, nprod=5), expected)


def test_verify_rejects_vector_valued_quadrature_integrand():
    with pytest.raises(ValueError, match='one scalar'):
        from pywaf import verify
        verify._gl_integrate(lambda _: np.array([1.]), 0., 1.)


def test_fde_iteration_cache_is_immutable_and_grid_sensitive():
    spec = FDESpec(((2, 1, 2), (2, -1, -2)), (-1, 1))
    process = __import__('pywaf').FDEIteration(spec, n_grid=33)
    values, _, _ = process.perfect_splines(3, method='iterative')
    values[:] = 0
    assert process.evaluate(0., n=3, method='iterative') != 0
    process.n_grid = 65
    assert process.perfect_splines(3, method='iterative')[0].shape == (65,)


def test_operator_exact_rejects_nearby_exp_mode():
    delta = 2**-50
    expr = __import__('pywaf').decompose.ExpPoly({1: (-1/delta,), 1+delta: (1/delta,)})
    with pytest.raises(ValueError, match='outside'):
        __import__('pywaf').decompose.exact(expr, (0, 1), basis=OperatorAtom({1: 1}))


def test_complex_wavelet_uses_resolved_quadrature():
    x = np.linspace(-1, 1, 4097)
    window = lambda t: np.maximum(1-np.abs(t), 0)
    psi = AtomicKernel.complex_wavelet(x, 16*np.pi, window=window, n_int=17)
    assert abs(np.trapezoid(psi, x)) < 1e-8


def test_operator_large_dilation_derivative_remains_finite():
    atom = OperatorAtom({0: 5}, a=1024)
    value = atom.derivative(.1*atom.support[1], 1)
    assert np.isfinite(value)


def test_sdist_manifest_includes_all_tests():
    from pathlib import Path
    manifest = Path(__file__).parents[1] / 'MANIFEST.in'
    assert 'recursive-include tests test_*.py' in manifest.read_text()
