import numpy as np
import pytest

import pywaf
from pywaf import (
    AtomicKernel, FDE, FDESpec, FDEIteration, FastAF, GenWavelet, Wavelet,
    iterative, polynomial, window,
)


def test_evaluate_up_preserves_values_and_input_shape():
    for x in (0.25, [-0.5, 0.0, 0.25], np.zeros((2, 3))):
        values = AtomicKernel.evaluate_up(x, nsum=23, nprod=13)
        np.testing.assert_array_equal(values, AtomicKernel.up(x, nsum=23, nprod=13))
        if np.ndim(x) == 0:
            assert np.isscalar(values)
        else:
            assert values.shape == np.shape(x)


def test_ft_g_a_preserves_values_and_input_shape():
    for x in (0.25, [-0.5, 0.0, 0.25], np.zeros((2, 3))):
        values = polynomial.ft_g_a(x)
        expected = polynomial.ft_g_a(np.reshape(x, -1))
        if np.ndim(x) == 0:
            assert np.isscalar(values)
        else:
            assert values.shape == np.shape(x)
        np.testing.assert_array_equal(np.reshape(values, -1), expected)
    points = np.array([[0.1, 0.2], [0.3, 0.4]])
    np.testing.assert_allclose(
        polynomial.ft_g_a(points),
        polynomial.ft_g_a(points.ravel()).reshape(points.shape))


def _table_six_equation():
    sympy = pytest.importorskip('sympy')
    x, y = sympy.Symbol('x'), sympy.Function('y')
    return sympy.Eq(y(x).diff(x), y(2*x+1)-y(4*x-1)-y(4*x-3))


def test_symbolic_eq19_reproduces_table_six():
    spec = FDE.from_equation(_table_six_equation(), support=(-1, 1))
    sequence, derivative, support = iterative.iterate_af(spec, n_iter=2, normalize=None)
    np.testing.assert_array_equal(sequence, [1, 2, 4, 6, 7, 8, 8, 8, 7, 5, 4, 4, 3, 1, 0, 0])
    np.testing.assert_array_equal(derivative, np.diff(sequence, prepend=0))
    assert support == (-1, 1)

    with pytest.raises(TypeError, match='normalize'):
        iterative.iterate_af(spec, x_out=[0])
    with pytest.raises(TypeError, match='normalize'):
        FastAF.from_fde(spec)


def test_mixed_refinement_places_and_adds_terms_at_their_shifts():
    terms = [(4, -1, 1), (2, 1, 1), (4, 1, -2)]
    _, derivative, _ = iterative.iterate_af(terms, (-1, 1), n_iter=1)
    np.testing.assert_array_equal(derivative, [1, -1, 1, 0])

    printed_terms = [(2, -1, 1), (4, -1, -1), (4, -3, -1)]
    _, derivative, _ = iterative.iterate_af(printed_terms, (-1, 1), n_iter=1)
    np.testing.assert_array_equal(derivative, [0, 0, 0, 0])


def test_eq19_normalized_multiplier_from_shared_fde():
    spec = FDE.from_equation(_table_six_equation(), support=(-1, 1))
    doubled = FDESpec([(a, b, 2*c) for a, b, c in spec.terms], spec.support)
    x = np.linspace(-1, 1, 4001)
    spline = FastAF.from_fde(spec, n_iter=24, normalize='area')
    same_profile = FastAF.from_fde(doubled, n_iter=24, normalize='area')
    values = spline(x)
    np.testing.assert_array_equal(values, same_profile(x))
    moment = np.trapezoid(x*values, x=x)
    multiplier = 2/(1-moment/4)
    assert multiplier == pytest.approx(2.01521319, abs=1e-7)
    rhs = spec.rhs(spline, x)
    assert np.max(np.abs(spline.derivative(x, 1)-multiplier*rhs)) < 1e-7
    assert np.max(np.abs(spline.derivative(x, 1)-2*rhs)) > 1e-2


def test_symbolic_second_order_works_with_both_cascades():
    sympy = pytest.importorskip('sympy')
    x, y = sympy.Symbol('x'), sympy.Function('y')
    equation = sympy.Eq(3*y(x).diff(x, 2),
                        sympy.Rational(81, 4)*(y(3*x+2)-2*y(3*x)+y(3*x-2)))
    spec = FDE.from_equation(equation, support=(-1, 1))
    assert spec.order == 2
    assert {shift: weight for _, shift, weight in spec.terms}[2] == sympy.Rational(27, 4)
    grid = np.linspace(-.95, .95, 129)
    reference = AtomicKernel.chan(grid, a=3, n=2, nsum=600, nprod=40)
    spline = FastAF.from_fde(spec, n_iter=40, normalize='area')
    values, _ = iterative.iterate_af(spec, x_out=grid, n_iter=10, normalize='area')
    np.testing.assert_allclose(spline(grid), reference, atol=1e-9, rtol=0)
    np.testing.assert_allclose(values, reference, atol=1e-3, rtol=0)

    mixed = FDE.from_equation(
        sympy.Eq(y(x).diff(x, 2)+y(x).diff(x), equation.rhs), support=(-1, 1),
    )
    assert dict(mixed.operator) == {1: 1, 2: 1}
    with pytest.raises(ValueError, match='operator backend'):
        FDEIteration(mixed)


@pytest.mark.parametrize('numerator, denominator', [(1, 2), (2, 5)])
def test_symbolic_helmholtz_cascades_match_scup_fourier(numerator, denominator):
    sympy = pytest.importorskip('sympy')
    x, y = sympy.Symbol('x'), sympy.Function('y')
    alpha = sympy.Rational(numerator, denominator)
    kappa = 2*sympy.pi*alpha
    cosine = sympy.cos(kappa)
    rhs = kappa**2/(1-cosine)*(y(2*x+2)-2*cosine*y(2*x)+y(2*x-2))
    equation = sympy.Eq(3*(y(x).diff(x, 2)+kappa**2*y(x)), 3*rhs)
    spec = FDE.from_equation(equation, support=(-2, 2))
    assert spec.order == 2
    assert spec.kappa_sq == pytest.approx(float(kappa**2))

    grid = np.linspace(-2, 2, 513)
    reference = AtomicKernel.scupa(grid, float(alpha), nsum=1024, nprod=60)
    reference_slope = AtomicKernel.scupa_deriv(grid, float(alpha), nsum=1024, nprod=60)
    spline = FastAF.from_fde(spec, n_iter=35, normalize='area')
    values, derivative = iterative.iterate_af(spec, x_out=grid, n_iter=15, normalize='area')
    np.testing.assert_allclose(spline(grid), reference, atol=1e-10, rtol=0)
    np.testing.assert_allclose(spline.derivative(grid, 1), reference_slope, atol=2e-8, rtol=0)
    np.testing.assert_allclose(values, reference, atol=2.5e-5, rtol=0)
    np.testing.assert_allclose(derivative, reference_slope, atol=6e-5, rtol=0)


def test_sample_up_window_preserves_normalization_and_legacy_export():
    for mode in ('max', 'area'):
        values = window.sample_up_window(101, mode=mode)
        assert values.shape == (101,)
        np.testing.assert_array_equal(values, window.up(101, mode=mode))
        np.testing.assert_array_equal(values, pywaf.up(101, mode=mode))
    assert np.max(window.sample_up_window(101)) == 1.0


@pytest.mark.parametrize('npt', [6, 17, 65])
def test_window_continuous_and_sample_area_on_physical_grid(npt):
    def profile(x):
        return 1 - (2*x)**2

    grid = np.linspace(-0.5, 0.5, npt)
    continuous = window.Window(profile, interval=(-0.5, 0.5), normalize_continuous='area')
    np.testing.assert_allclose(continuous.sample(npt), 1.5*profile(grid), rtol=1e-14, atol=0)
    assert continuous(0.0) == pytest.approx(1.5)
    assert np.trapezoid(continuous.sample(npt), x=grid) < 1

    raw = window.Window(profile, interval=(-0.5, 0.5))
    samples = raw.sample(npt, normalize_samples='area')
    assert np.trapezoid(samples, x=grid) == pytest.approx(1.0)
    np.testing.assert_allclose(continuous.sample(npt, normalize_samples='area'), samples)

    centered = window.Window(profile, interval=(-0.5, 0.5), normalize_continuous='center')
    assert centered(0.0) == 1.0
    assert (np.max(centered.sample(npt)) == 1.0) == (npt % 2 == 1)
    assert np.max(centered.sample(npt, normalize_samples='max')) == 1.0


@pytest.mark.parametrize('npt', [6, 17, 64])
def test_window_center_and_sample_max_with_atomic_profile(npt):
    def profile(x):
        return AtomicKernel.ha(x, a=3)

    centered = window.Window(profile, interval=(-0.5, 0.5), normalize_continuous='center')
    grid = np.linspace(-0.5, 0.5, npt)
    assert centered(0.0) == 1.0
    np.testing.assert_array_equal(centered.sample(npt), centered(grid))
    assert np.trapezoid(centered.sample(npt, normalize_samples='area'), x=grid) == pytest.approx(1.0)
    points = np.array([[-0.6, 0.0], [0.0, 0.6]])
    np.testing.assert_array_equal(centered(points), [[0.0, 1.0], [1.0, 0.0]])


@pytest.mark.parametrize('npt', [6, 17, 65])
def test_up_and_ha_keep_legacy_window_normalization(npt):
    up = AtomicKernel.up(np.linspace(-1, 1, npt))
    ha_grid = np.linspace(-0.5, 0.5, npt)
    ha = AtomicKernel.ha(ha_grid, a=3)
    for samples, legacy in ((up, window.up), (ha, lambda n, mode='max': window.ha(n, 3, mode))):
        np.testing.assert_array_equal(legacy(npt), samples / samples.max())
        area = np.trapezoid(samples, dx=2/(npt-1))
        np.testing.assert_array_equal(legacy(npt, mode='area'), samples / area)
    assert np.trapezoid(window.ha(npt, a=3, mode='area'), x=ha_grid) == pytest.approx(0.5)


def test_window_rejects_invalid_normalization():
    with pytest.raises(ValueError, match='continuous area'):
        window.Window(lambda x: x, (-1, 1), normalize_continuous='area')
    with pytest.raises(ValueError, match='window center'):
        window.Window(lambda x: x, (-1, 1), normalize_continuous='center')
    raw = window.Window(lambda x: x*x, (-1, 1))
    with pytest.raises(ValueError, match='at least two'):
        raw.sample(1, normalize_samples='area')
    with pytest.raises(ValueError, match='normalize_samples'):
        raw.sample(17, normalize_samples='center')


def test_window_normalize_rejects_unknown_mode():
    with pytest.raises(ValueError, match='mode'):
        window.normalize(np.ones(5), 'bogus', 5)
    with pytest.raises(ValueError, match='mode'):
        window.up(17, mode='bogus')
    with pytest.raises(ValueError, match='mode'):
        pywaf.sample_up_window(17, mode='bogus')


def test_genwavelet_from_up_preserves_preset(monkeypatch):
    specs = []

    def from_spec(cls, mask, dilation, a, r, *, name):
        specs.append((mask(np.array([0.0, 0.5])), dilation, a, r, name))
        return cls(AtomicKernel.up, a, r, name=name)

    monkeypatch.setattr(GenWavelet, 'from_spec', classmethod(from_spec))
    before, after = GenWavelet.up(), GenWavelet.from_up()
    assert type(before) is type(after) is GenWavelet
    np.testing.assert_array_equal(specs[0][0], specs[1][0])
    assert specs[0][1:] == specs[1][1:]


def test_fupn_inverse_fourier_uses_full_spectral_support():
    wavelet = Wavelet('fupn', 16)
    x = np.array([-0.5, 0.0, 1.25])
    w = np.linspace(0, 4 * np.pi, 8193)
    phase = np.exp(1j * x[:, None] * w)

    for evaluate, spectrum in ((wavelet.phi, wavelet.phi_f),
                               (wavelet.psi, wavelet.psi_f)):
        reference = np.trapezoid((spectrum(w) * phase).real, x=w) / np.pi
        for quadrature in ('trapezoid', 'gauss'):
            np.testing.assert_allclose(
                evaluate(x, N=2048, quadrature=quadrature),
                reference, rtol=0, atol=1e-8,
            )


def test_ha_is_zero_outside_its_compact_support():
    a = 100
    radius = 1 / (a - 1)
    x = np.array([-1.0, -1.01 * radius, 0.0, 1.01 * radius, 1.0])
    values = AtomicKernel.ha(x, a=a)
    np.testing.assert_array_equal(values[[0, 1, 3, 4]], np.zeros(4))
    assert values[2] > 0


@pytest.mark.parametrize('radius, kwargs', [(1.0, {}), (2.5, {'support': 2.5})])
def test_genwavelet_periodizes_wide_spectrum(radius, kwargs):
    def triangle(x):
        return np.maximum(1 - np.abs(x) / radius, 0)

    a = radius / (16 * np.pi)
    wavelet = GenWavelet(triangle, a, r=0, **kwargs)
    w = np.array([-2.0, 0.0, 1.0])
    shifts = 2 * np.pi * np.arange(-5, 6)
    expected = np.sqrt(triangle(2 * a * (w[:, None] - shifts))).sum(axis=1)
    np.testing.assert_allclose(wavelet.H(w), expected, rtol=0, atol=1e-14)
    np.testing.assert_allclose(wavelet.H(w + 4 * np.pi), expected, rtol=0, atol=1e-14)

    # Integrating the periodization over a period recovers the integral
    # of sqrt(1 - 2*a*|w|/radius) over its support.
    h0 = 2 * radius / (3 * a * np.sqrt(2) * np.pi)
    assert wavelet.filter(0)[0] == pytest.approx(h0, abs=1e-6, rel=0)


def test_fastaf_reproduces_a_cubic_on_a_uniform_grid():
    grid = np.linspace(-1, 1, 12)
    spline = FastAF(grid, grid**3 - 2 * grid, (-1, 1))
    x = np.linspace(-0.98, 0.98, 33)
    np.testing.assert_allclose(spline(x), x**3 - 2 * x, atol=1e-14, rtol=0)
    np.testing.assert_allclose(spline.derivative(x, 1), 3 * x**2 - 2, atol=1e-14, rtol=0)


def test_fastaf_rejects_a_nonuniform_grid():
    grid = np.array([0.0, 1.0, 3.0, 4.0])
    with pytest.raises(ValueError, match='uniformly spaced grid'):
        FastAF(grid, grid, (0, 4))


def test_cellwise_gauss_legendre_cumulative_integral():
    from pywaf._quadrature import cumulative_gauss_legendre, integrate_gauss_legendre

    grid = np.linspace(-1, 1, 17)
    values = cumulative_gauss_legendre(grid, lambda x: x**3, order=4)
    np.testing.assert_allclose(values, (grid**4-1)/4, atol=2e-15, rtol=0)
    assert integrate_gauss_legendre(grid, lambda x: x**3, order=4) == pytest.approx(0.0)


def test_gauss_spline_cascade_matches_exact_up_grid():
    reference_x = np.arange(-16, 17, dtype=float)/16
    reference = np.asarray(
        AtomicKernel.upm_dyadic(range(-16, 17), level=4, exact=True), dtype=float)
    spline = FastAF.from_rhs(*FastAF.fde_up(), n_iter=10, n_grid=129,
                             quadrature='gauss')
    np.testing.assert_allclose(spline(reference_x), reference, atol=2e-6, rtol=0)


def test_gauss_spline_cascade_supports_second_order_fde():
    grid = np.linspace(-.9, .9, 65)
    reference = AtomicKernel.chan(grid, a=3, n=2, nsum=600, nprod=40)
    spline = FastAF.from_rhs(*FastAF.fde_chan(3, 2), n_iter=30, n_grid=257,
                             quadrature='gauss')
    np.testing.assert_allclose(spline(grid), reference, atol=1e-7, rtol=0)


def test_spline_cascade_rejects_unknown_quadrature():
    with pytest.raises(ValueError, match='quadrature'):
        FastAF.from_rhs(*FastAF.fde_up(), quadrature='unknown')


@pytest.mark.parametrize('n', [0, 1, 2, 3])
def test_rvachev_fup_spectrum_is_shifted_fup_next_order(n):
    t = np.linspace(.03, 20, 257)
    capital = (np.sinc(t*2**(-n-1)/np.pi)**(n+1)
               * np.prod([np.sinc(t*2.0**(-j)/np.pi)
                          for j in range(n+2, n+82)], axis=0))
    scale = 2**(n+1)
    lower_scaled = AtomicKernel.ft_fupn(t/scale, n=n+1, nprod=80)
    cosine_factor = np.cos(t*2**(-n-2))**(n+1)
    np.testing.assert_allclose(capital, cosine_factor*lower_scaled, atol=2e-13, rtol=0)


def test_polynomial_subkernel_preserves_aliases_specs_and_fastaf_fde():
    from pywaf import polynomial

    x = np.linspace(-.9, .9, 31)
    np.testing.assert_array_equal(AtomicKernel.mup_s(x, s=2), AtomicKernel.upm(x, m=2))
    np.testing.assert_array_equal(AtomicKernel.fupn(x, n=2), AtomicKernel.fpmn(x, m=1, n=2))
    np.testing.assert_array_equal(AtomicKernel.fpmn(x, m=3, n=0), AtomicKernel.upm(x, m=3))

    spec = polynomial.upm_spec(2)
    assert spec.support == (-1.0, 1.0)
    assert spec.normalization == 'area'
    assert spec.area == 1.0
    np.testing.assert_array_equal(spec.spectrum(x), AtomicKernel.ft_upm(x, m=2))

    def evaluate(z):
        return np.interp(z, x, AtomicKernel.up(x), left=0.0, right=0.0)

    for factory, reference in [
        (FastAF.fde_up, polynomial.upm_spec(1).fde),
        (FastAF.fde_upm, polynomial.upm_spec(2).fde),
        (FastAF.fde_fupn, polynomial.fupn_spec(2).fde),
    ]:
        args = () if factory is FastAF.fde_up else (2,)
        rhs, order, support = factory(*args)
        ref_rhs, ref_order, ref_support = reference()
        assert order == ref_order
        assert support == ref_support
        np.testing.assert_array_equal(rhs(evaluate, x), ref_rhs(evaluate, x))


def test_ch_fip_subkernel_aliases_and_shared_fde():
    from pywaf import polynomial

    x = np.linspace(-.8, .8, 31)
    np.testing.assert_array_equal(AtomicKernel.ha(x, a=3),
                                  AtomicKernel.chan(x, a=3, n=1))
    np.testing.assert_array_equal(AtomicKernel.xin(x, n=2),
                                  AtomicKernel.chan(x, a=3, n=2))
    np.testing.assert_array_equal(AtomicKernel.cup(x), AtomicKernel.chan(x, a=2, n=2))
    np.testing.assert_array_equal(AtomicKernel.fipan(x, a=2, n=2),
                                  AtomicKernel.fupn(x, n=2))

    spec = polynomial.chan_spec(3, 2)
    assert spec.support == (-1.0, 1.0)
    assert spec.normalization == 'area'
    assert spec.area == 1.0
    np.testing.assert_array_equal(spec.spectrum(x), AtomicKernel.ft_chan(x, a=3, n=2))

    rhs, order, support = FastAF.fde_ha(3)
    reference_rhs, reference_order, reference_support = polynomial.chan_spec(3, 1).fde()
    assert order == reference_order == 1
    assert support == reference_support

    def evaluate(z):
        values = AtomicKernel.ha(x, a=3)
        return np.interp(z, x, values, left=0.0, right=0.0)

    np.testing.assert_array_equal(rhs(evaluate, x), reference_rhs(evaluate, x))


def test_pi_family_special_cases_and_shared_fde():
    from pywaf import polynomial

    x = np.linspace(-.9, .9, 31)
    np.testing.assert_allclose(AtomicKernel.pim(x, m=1), AtomicKernel.up(x),
                               atol=2e-15, rtol=0)
    np.testing.assert_allclose(AtomicKernel.pim(x, m=2), AtomicKernel.upm(x, m=2),
                               atol=2e-15, rtol=0)

    spec = polynomial.pim_spec(3)
    assert spec.support == (-1.0, 1.0)
    assert spec.normalization == 'area'
    assert spec.area == 1.0
    np.testing.assert_array_equal(spec.spectrum(x), AtomicKernel.ft_pim(x, m=3))

    rhs, order, support = FastAF.fde_pim(3)
    reference_rhs, reference_order, reference_support = spec.fde()
    assert order == reference_order == 1
    assert support == reference_support

    def evaluate(z):
        values = AtomicKernel.pim(x, m=3)
        return np.interp(z, x, values, left=0.0, right=0.0)

    np.testing.assert_array_equal(rhs(evaluate, x), reference_rhs(evaluate, x))


def test_polynomial_evaluate_dispatches_fourier_and_cascade():
    from pywaf import polynomial

    spec = polynomial.upm_spec(1)
    x = np.linspace(-.9, .9, 31)
    cascade = polynomial.evaluate(x, spec, method='cascade', n_iter=10, n_grid=257)
    direct = FastAF.from_rhs(*spec.fde(), n_iter=10, n_grid=257)
    np.testing.assert_array_equal(cascade, direct(x))
    np.testing.assert_allclose(
        cascade,
        polynomial.evaluate(x, spec, method='fourier', nsum=600, nprod=40),
        atol=2e-6,
        rtol=0,
    )
    with pytest.raises(ValueError, match='method'):
        polynomial.evaluate(x, spec, method='unknown')


def test_polynomial_iterative_backend_uses_shared_terms():
    from pywaf import polynomial

    spec = polynomial.upm_spec(1)
    x = np.linspace(-.9, .9, 31)
    values = polynomial.evaluate(x, spec, method='iterative', n_iter=20)
    np.testing.assert_allclose(values, AtomicKernel.up(x, nsum=600, nprod=40),
                               atol=2e-3, rtol=0)
    derivative = polynomial.evaluate(x, spec, method='iterative', n_iter=20, derivative=1)
    assert derivative.shape == x.shape
    with pytest.raises(ValueError, match='terms'):
        polynomial.evaluate(x, polynomial.fipan_spec(2.5, 2), method='iterative')


def test_rvachev_fup_matches_shifted_fup_and_generalized_form():
    from pywaf import polynomial

    for n in (0, 1, 2):
        spec = polynomial.Fup_n_spec(n)
        radius = spec.support[1]
        x = np.linspace(-.8*radius, .8*radius, 31)
        shifted = polynomial.Fup_n(x, n=n, nsum=600, nprod=40)
        direct = polynomial.evaluate(x, spec, method='fourier', nsum=600, nprod=40)
        np.testing.assert_allclose(shifted, direct, atol=2e-8, rtol=0)
        generalized = polynomial.f_nm(x, polynomial.upm_spec(1), 2**(n+1), n,
                                      nsum=600, nprod=40)
        np.testing.assert_allclose(shifted, generalized, atol=2e-8, rtol=0)


def test_generalized_fup_two_scale_form_covers_fup_and_fp():
    from pywaf import polynomial

    x = np.linspace(-.8, .8, 31)
    up = polynomial.upm_spec(1)
    up_2 = polynomial.upm_spec(2)
    generalized_fup = polynomial.f_nm(x, up, 2, 1, mother_scale=1)
    generalized_fp = polynomial.f_nm(x, up_2, 2, 0, mother_scale=1)
    np.testing.assert_allclose(generalized_fup, AtomicKernel.fupn(x, n=2),
                               atol=2e-14, rtol=0)
    np.testing.assert_allclose(generalized_fp, AtomicKernel.fpmn(x, m=2, n=1),
                               atol=2e-14, rtol=0)
    assert polynomial.f_nm_spec(up, 2, 1, mother_scale=1).support == (-2.0, 2.0)


def test_g_a_family_support_fde_and_derivative():
    from pywaf import polynomial

    spec = polynomial.g_a_spec(7)
    assert spec.support == (-1.0, 1.0)
    assert spec.area == 1.0
    assert spec.fde_order == 3
    assert spec.spectrum(0.0) == pytest.approx(1.0)

    x = np.linspace(-.5, .5, 21)
    nsum, nprod = 600, 40
    values = polynomial.g_a(x, a=7, nsum=nsum, nprod=nprod)
    step = 1e-5
    finite_difference = (polynomial.g_a(x+step, a=7, nsum=nsum, nprod=nprod)
                         -polynomial.g_a(x-step, a=7, nsum=nsum, nprod=nprod))/(2*step)
    np.testing.assert_allclose(polynomial.g_a_deriv(x, a=7, nsum=nsum, nprod=nprod),
                               finite_difference, atol=2e-6, rtol=0)

    indices = np.arange(1, nsum+1)
    coefficients = spec.spectrum(np.pi*indices, nprod)
    third_derivative = np.pi**3*np.sum(
        indices**3*coefficients*np.sin(np.pi*np.multiply.outer(x, indices)), axis=1)
    rhs = spec.fde_rhs(lambda z: polynomial.g_a(z, a=7, nsum=nsum, nprod=nprod), x)
    np.testing.assert_allclose(third_derivative, rhs, atol=2e-5, rtol=0)


def test_fde_iteration_custom_spec_backends_and_cache():
    from pywaf import FDEIteration, FDESpec, polynomial

    spec = FDESpec(((2, 1, 1.0), (2, -1, -1.0)), (-1, 1))
    process = FDEIteration(spec, n_grid=257)
    x = np.linspace(-.9, .9, 31)
    values = process.evaluate(x, n=10)
    np.testing.assert_allclose(values, AtomicKernel.up(x, nsum=600, nprod=40),
                               atol=2e-6, rtol=0)
    derivative = process.evaluate(x, n=10, derivative=1)
    assert derivative.shape == x.shape
    assert process.fast_representation(10) is process.fast_representation(10)

    sequence, sequence_derivative, support = process.perfect_splines(20, method='iterative')
    np.testing.assert_allclose(sequence, AtomicKernel.up(process._grid(), nsum=600, nprod=40),
                               atol=2e-3, rtol=0)
    assert sequence_derivative.shape == sequence.shape
    assert support == (-1, 1)

    family_process = FDEIteration(polynomial.upm_spec(1), n_grid=257)
    np.testing.assert_array_equal(family_process.evaluate(x, n=10), values)
    with pytest.raises(ValueError, match='method'):
        process.fast_representation(10, method='unknown')


def test_perfect_spline_uses_shared_iteration_and_custom_initial():
    from pywaf import FDEIteration, perfect_spline, polynomial

    x = np.linspace(-.9, .9, 31)
    canonical = FDEIteration(polynomial.upm_spec(1), n_grid=257).evaluate(x, n=8)

    def rhs(evaluate, z):
        return 2*(evaluate(2*z+1)-evaluate(2*z-1))

    spec = polynomial.FamilySpec(
        spectrum=None, support=(-1.0, 1.0), normalization='area', area=1.0,
        fde_rhs=rhs, fde_order=1)
    generic = FDEIteration(spec, n_grid=257).evaluate(x, n=8)
    np.testing.assert_array_equal(canonical, generic)

    custom = FDEIteration(
        spec, n_grid=257, initial=lambda z: np.where(np.abs(z) < 1, .5, 0),
    ).evaluate(x, n=2)
    assert custom.shape == x.shape
    convergence = perfect_spline.convergence(polynomial.upm_spec(1), x, [1, 2], n_grid=257)
    assert [item[0] for item in convergence] == [1, 2]


def test_variable_dilation_h_l_and_y_r_canonical_relations():
    x = np.linspace(-.9, .9, 31)
    np.testing.assert_allclose(polynomial.h_l(x, [5, 2]), polynomial.h_l(x, [2]),
                               atol=5e-15, rtol=0)
    assert np.max(np.abs(polynomial.h_l(x, [2, 3])-polynomial.h_l(x, [2]))) > 1e-3
    np.testing.assert_allclose(polynomial.y_r(x, [1]), AtomicKernel.up(x, nprod=40),
                               atol=2e-14, rtol=0)
    np.testing.assert_allclose(polynomial.y_r(x, [2]), AtomicKernel.upm(x, m=2, nprod=40),
                               atol=2e-14, rtol=0)
    np.testing.assert_allclose(polynomial.y_r(x, [3]), AtomicKernel.upm(x, m=3, nprod=40),
                               atol=2e-14, rtol=0)


def test_fip_fp_and_generalized_fup_derivative_recurrences():
    x = np.linspace(-.4, .4, 21)
    np.testing.assert_allclose(
        polynomial.fipan_deriv(x, a=3, n=2, nsum=600, nprod=40),
        polynomial.fipan(x+.5, a=3, n=1, nsum=600, nprod=40)
        -polynomial.fipan(x-.5, a=3, n=1, nsum=600, nprod=40),
        atol=6e-11, rtol=0,
    )
    np.testing.assert_allclose(
        polynomial.fpmn_deriv(x, m=2, n=2, nsum=600, nprod=40),
        polynomial.fpmn(x+.5, m=2, n=1, nsum=600, nprod=40)
        -polynomial.fpmn(x-.5, m=2, n=1, nsum=600, nprod=40),
        atol=6e-11, rtol=0,
    )
    mother = polynomial.upm_spec(1)
    np.testing.assert_allclose(
        polynomial.f_nm_deriv(x, mother, 4, 2, nsum=600, nprod=40),
        2*(polynomial.f_nm(x+.25, mother, 4, 1, nsum=600, nprod=40)
           -polynomial.f_nm(x-.25, mother, 4, 1, nsum=600, nprod=40)),
        atol=6e-11, rtol=0,
    )


def test_higher_derivatives_use_fde_above_cubic_order():
    process = FDEIteration(polynomial.upm_spec(1), n_grid=257)
    x = np.array([-.4, 0.0, .4])
    tolerances = {2: 5e-4, 3: 5e-4, 4: 2e-2}
    for order, tolerance in tolerances.items():
        actual = process.evaluate(x, n=16, derivative=order)
        reference = polynomial.evaluate(
            x, polynomial.upm_spec(1), method='fourier', derivative=order,
            nsum=600, nprod=40,
        )
        np.testing.assert_allclose(actual, reference, atol=tolerance, rtol=0)


@pytest.mark.parametrize('method', ['fourier', 'cascade', 'iterative'])
def test_family_evaluation_has_uniform_shape_and_derivative_contract(method):
    spec = polynomial.upm_spec(1)
    options = dict(method=method, n_iter=8, n_grid=257, nsum=40, nprod=12)
    for derivative in (0, 1):
        scalar = polynomial.evaluate(0.2, spec, derivative=derivative, **options)
        values = polynomial.evaluate([[-0.5, 0.0], [0.5, 2.0]], spec,
                                     derivative=derivative, **options)
        assert np.isscalar(scalar)
        assert values.shape == (2, 2)
        assert np.all(np.isfinite(values))
        assert values[1, 1] == 0
        assert scalar == polynomial.evaluate(0.2, spec, derivative=derivative, **options)
    with pytest.raises(ValueError, match='derivative'):
        polynomial.evaluate(0, spec, derivative=-1, **options)


def test_fast_representation_preserves_shape_for_every_derivative_order():
    representation = FDEIteration(polynomial.upm_spec(1), n_grid=257).fast_representation(8)
    points = np.array([[-0.4, 0.0], [0.4, 2.0]])
    for derivative in (0, 1, 2, 4):
        scalar = representation.derivative(0.2, derivative)
        values = representation.derivative(points, derivative)
        assert np.isscalar(scalar)
        assert values.shape == points.shape
        assert values[1, 1] == 0
    np.testing.assert_array_equal(representation(points), representation.derivative(points))
    assert representation.support == (-1.0, 1.0)
    assert representation.normalization == 'area'


@pytest.mark.parametrize('spec_factory', [
    lambda: polynomial.fpmn_spec(2, 2),
    lambda: polynomial.fipan_spec(3, 2),
    lambda: polynomial.f_nm_spec(polynomial.upm_spec(1), 4, 2),
])
def test_convolution_fde_is_derived_from_the_spectral_mask(spec_factory):
    spec = spec_factory()
    x = np.linspace(-0.2, 0.2, 5)
    derivative = polynomial.evaluate(x, spec, derivative=1, nsum=600, nprod=40)
    rhs = spec.fde_rhs(
        lambda points: polynomial.evaluate(points, spec, nsum=600, nprod=40), x,
    )
    np.testing.assert_allclose(rhs, derivative, atol=6e-11, rtol=0)


@pytest.mark.parametrize('spec_factory', [
    lambda: polynomial.fpmn_spec(2, 2),
    lambda: polynomial.fipan_spec(3, 2),
])
def test_derived_convolution_fde_supports_cascade_backends(spec_factory):
    spec = spec_factory()
    x = np.linspace(-0.4, 0.4, 9)
    cascade = polynomial.evaluate(x, spec, method='cascade', n_grid=513, n_iter=40)
    iterative = polynomial.evaluate(x, spec, method='iterative', n_iter=10)
    fourier = polynomial.evaluate(x, spec, nsum=600, nprod=40)
    np.testing.assert_allclose(cascade, fourier, atol=3e-9, rtol=0)
    np.testing.assert_allclose(iterative, fourier, atol=1e-4, rtol=0)
    assert polynomial.fipan_spec(2.5, 2).fde_terms is None
