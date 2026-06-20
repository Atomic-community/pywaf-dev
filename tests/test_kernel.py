"""Регрессионные тесты ядра АФ (lock). Запуск: pytest tests/."""
import numpy as np
from waf import AtomicKernel as AK
from waf import iterative as IT
from waf import verify as V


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


def test_modified_wavelet_orthonormal():
    """Конструкция Смирнова (симм. модификация + ортогонализация) ОРТОНОРМИРОВАНА."""
    from waf import ModifiedWavelet
    W = ModifiedWavelet(2)
    xg = np.linspace(-8, 8, 8001)
    phi = np.asarray(W.phi(xg)).ravel()
    assert abs(np.trapezoid(phi ** 2, xg) - 1.0) < 0.03      # ||phi||^2 ~ 1
    o1 = np.trapezoid(phi * np.asarray(W.phi(xg - 1)).ravel(), xg)
    assert abs(o1) < 0.03                                     # <phi,phi(.-1)> ~ 0


def test_modified_wavelet_vanishing_moments():
    """Модификатор cos^M(w/2) даёт ~M нулевых моментов (m=0..M-1 малы, m=M нет)."""
    from waf import ModifiedWavelet
    M = 2
    mom = ModifiedWavelet(M).vanishing_moments(kmax=M, xspan=(-8, 8), nx=2001)
    assert np.max(np.abs(mom[:M])) < 2e-2          # первые M моментов малы
    assert np.abs(mom[M]) > 5 * np.max(np.abs(mom[:M]))  # момент M заметно больше


def test_modified_wavelet_filter_pr():
    """Фильтр ортонормирован (sum h=sqrt2, sum h^2~1) и даёт совершенное
    восстановление (PR-ошибка мала -- в отличие от прежней наивной версии)."""
    import pywt
    from waf import ModifiedWavelet
    fb = ModifiedWavelet(2).filter(64)
    h = np.asarray(fb['dec_lo']).ravel()
    assert abs(h.sum() - np.sqrt(2)) < 1e-2
    assert abs(np.sum(h * h) - 1.0) < 0.05           # ОРТОНОРМИРОВАН
    kw = pywt.Wavelet('m', filter_bank=[list(np.asarray(fb[k]).ravel())
                      for k in ('dec_lo', 'dec_hi', 'rec_lo', 'rec_hi')])
    N = 1024
    t = np.linspace(0, 1, N, endpoint=False)
    sig = np.sin(2 * np.pi * 3 * t)
    pr = pywt.waverec(pywt.wavedec(sig, kw, level=3, mode='periodization'),
                      kw, mode='periodization')[:N]
    assert np.max(np.abs(pr - sig)) < 0.05           # PR работает (было 0.22)


def test_normalization():
    cases = [
        (lambda x: AK.up(x), (-1, 1)),
        (lambda x: AK.hupa(x, a=2.0), (-2, 2)),
        (lambda x: AK.scupa(x, a=0.5), (-2, 2)),
        (lambda x: AK.fupn(x, n=1), (-1.5, 1.5)),
    ]
    for f, sup in cases:
        assert V.verify_normalization(f, sup)[0] < 1e-2
