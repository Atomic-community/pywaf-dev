"""Регрессионные тесты ядра АФ (lock). Запуск: pytest tests/."""
import numpy as np
from pywaf import AtomicKernel as AK
from pywaf import Wavelet
from pywaf import iterative as IT
from pywaf import verify as V


def test_hupa_kernel_matches_iter():
    """hup_a = eup_a*eup_a: спектральная (kernel) и итеративная реализации совпадают."""
    d = V.verify_kernel_vs_iter(
        lambda x: AK.hupa(x, a=2.0), lambda x: IT.hupa(x, a=2.0), (-2, 2))[0]
    assert d < 1e-3, f"hupa kernel vs iter mismatch: {d}"


def test_hupa_deriv_fd():
    x = np.linspace(-1.8, 1.8, 50)
    h = 1e-6
    fd = (AK.hupa(x + h, a=2.0) - AK.hupa(x - h, a=2.0)) / (2 * h)
    an = np.real(AK.hupa_deriv(x, a=2.0))
    assert np.max(np.abs(an - fd)) < 1e-6


def test_kernel_vs_iter_families():
    cases = [
        (lambda x: AK.up(x), lambda x: IT.up(x), (-1, 1)),
        (lambda x: AK.upm(x, m=2), lambda x: IT.upm(x, m=2), (-1, 1)),
        (lambda x: AK.fupn(x, n=1), lambda x: IT.fupn(x, n=1), (-1.5, 1.5)),
        (lambda x: AK.eupa(x, a=2.0), lambda x: IT.eupa(x, a=2.0), (-1, 1)),
        (lambda x: AK.hupa(x, a=2.0), lambda x: IT.hupa(x, a=2.0), (-2, 2)),
    ]
    for kf, itf, sup in cases:
        assert V.verify_kernel_vs_iter(kf, itf, sup)[0] < 1e-3


def test_kk_kernel_reconstruction():
    """Ядро КК восстанавливает финитно-спектральный (передискретиз.) сигнал точно."""
    B = np.pi / 2
    cc = {-2: 1.0, 1: 0.7, 3: -0.5}
    f = lambda t: sum(c * np.sinc(B / np.pi * (t - k)) for k, c in cc.items())
    t = np.linspace(-6, 6, 1000)
    ft = f(t)
    nodes = np.arange(-20, 21)
    rec = sum(v * AK.kk_kernel(t - n, k=6) for n, v in zip(nodes, f(nodes)))
    assert np.max(np.abs(rec - ft)[(t > -5) & (t < 5)]) < 5e-3


def test_kk_kernel_center():
    """K_k(0) = (2k+1)/(2(k+1)) (ft_up(0)=1, ядро Дирихле = 2k+1)."""
    k = 4
    assert abs(float(AK.kk_kernel(0.0, k=k)[0]) - (2 * k + 1) / (2 * (k + 1))) < 1e-9


def test_complex_wavelet_zero_mean():
    """Комплексный вейвлет Кравченко: точное нулевое среднее при ЛЮБОМ eta."""
    xg = np.linspace(-1, 1, 40001)
    for eta in (1.0, 3.0, 5.0, 8.0, 12.0):
        psi = AK.complex_wavelet(xg, eta)
        assert abs(np.trapezoid(psi, xg)) < 1e-9, f"eta={eta}"


def test_complex_wavelet_needs_subtraction():
    """Без вычитания A(eta) среднее НЕ нулевое (контроль конструкции)."""
    xg = np.linspace(-1, 1, 40001)
    wg = np.asarray(AK.up(xg)).ravel()
    raw = wg * np.exp(1j * 2.0 * xg)  # без -A(eta)
    assert abs(np.trapezoid(raw, xg)) > 1e-2


def test_complex_wavelet_real_part_even():
    """Для чётного окна Re psi чётна, Im psi нечётна (A(eta) вещественна)."""
    x = np.linspace(-1, 1, 401)
    psi = AK.complex_wavelet(x, 4.0)
    assert np.max(np.abs(psi.real - psi.real[::-1])) < 1e-9
    assert np.max(np.abs(psi.imag + psi.imag[::-1])) < 1e-9


def test_modified_wavelet_closed_form():
    """Каскад prod_k m_mod(w/2^k) = sinc^{M-1}(w/2)*up_hat(w) (замкнутая форма)."""
    from pywaf import ModifiedWavelet
    for M in (2, 3):
        W = ModifiedWavelet(M)
        w = np.linspace(-60, 60, 4001)
        casc = np.ones_like(w, dtype=complex)
        for k in range(1, 25):
            casc *= W.m_mod(w / 2 ** k)
        # каскад сдвинут на e^{-iMw/2}; phi_f центрирована -> сравниваем по модулю
        assert np.max(np.abs(np.abs(casc) - np.abs(W.phi_f(w)))) < 1e-5


def test_modified_wavelet_vanishing_moments():
    """psi имеет РОВНО M нулевых моментов (m=0..M-1 ~0, m=M != 0)."""
    from pywaf import ModifiedWavelet
    for M in (2, 3):
        mom = ModifiedWavelet(M).vanishing_moments(kmax=M, xspan=(-8, 8), nx=3201)
        assert np.max(np.abs(mom[:M])) < 1e-6, f"M={M}: первые {M} момента не нулевые"
        assert np.abs(mom[M]) > 1e-3, f"M={M}: момент {M} должен быть != 0"


def test_modified_wavelet_window_not_orthonormal():
    """phi симметрична, КОМПАКТНА, но НЕ ортонормирована (окно, не базис)."""
    from pywaf import ModifiedWavelet
    W = ModifiedWavelet(2)
    w = np.linspace(-20, 20, 401)
    assert np.max(np.abs(W.phi_f(w).imag)) < 1e-9          # phi_f вещественна (симметрия)
    xg = np.linspace(-6, 6, 6001)
    phi = np.asarray(W.phi(xg)).ravel()
    assert abs(np.trapezoid(phi ** 2, xg) - 1.0) > 0.1     # НЕ нормирована к 1 (окно)


def test_modified_orthogonalization_collapses_to_sqrt_chi():
    """Контраст: cos^M(w/2) СОКРАЩАЕТСЯ при ортогонализации (=sqrt-chi, не зависит
    от M) -- поэтому ортонорм. вейвлет с >1 моментом так не построить (нужна
    факторизация Добеши); конструкция Смирнова -- окно, а не ортонорм. базис."""
    M = 2
    w = np.linspace(-3, 3, 41)
    up = lambda ww: np.asarray(AK.ft_up(ww)).ravel()
    base = lambda ww: np.cos(ww / 2) ** M * up(ww)
    P = sum(np.abs(base(w + 2 * np.pi * n)) ** 2 for n in range(-60, 61))
    U = sum(np.abs(up(w + 2 * np.pi * n)) ** 2 for n in range(-60, 61))
    assert np.max(np.abs(base(w) / np.sqrt(P) - up(w) / np.sqrt(U))) < 1e-12


def test_normalization():
    cases = [
        (lambda x: AK.up(x), (-1, 1)),
        (lambda x: AK.hupa(x, a=2.0), (-2, 2)),
        (lambda x: AK.scupa(x, a=0.5), (-2, 2)),
        (lambda x: AK.fupn(x, n=1), (-1.5, 1.5)),
    ]
    for f, sup in cases:
        assert V.verify_normalization(f, sup)[0] < 1e-2


def test_wavelet_gauss_legendre_matches_dense_trapezoid():
    wavelet = Wavelet('meyer4')
    x = np.linspace(-8, 8, 65)
    for evaluate in (wavelet.phi, wavelet.psi):
        reference = evaluate(x)
        values = evaluate(x, N=256, quadrature='gauss')
        np.testing.assert_allclose(values, reference, atol=1e-13, rtol=0)


def test_kk_kernel_preserves_array_shape():
    """kk_kernel сохраняет форму входа; для скаляра остаётся массив (1,)."""
    points = np.array([[-0.4, 0.0], [0.4, 1.2]])
    values = AK.kk_kernel(points, k=3)
    assert values.shape == points.shape
    np.testing.assert_allclose(
        values, AK.kk_kernel(points.ravel(), k=3).reshape(points.shape))
    assert AK.kk_kernel(0.0, k=3).shape == (1,)


def test_complex_wavelet_preserves_array_shape():
    """complex_wavelet сохраняет форму входа; для скаляра остаётся массив (1,)."""
    points = np.array([[-0.4, 0.0], [0.4, 0.8]])
    values = AK.complex_wavelet(points, 3.0)
    assert values.shape == points.shape
    np.testing.assert_allclose(
        values, AK.complex_wavelet(points.ravel(), 3.0).reshape(points.shape))
    assert AK.complex_wavelet(0.0, 3.0).shape == (1,)
