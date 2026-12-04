import numpy as np

from . import polynomial


def _ha_wavelet_parameters(a, eta, scale, shift):
    parameters = []
    for name, value in [('a', a), ('eta', eta), ('scale', scale), ('shift', shift)]:
        if not np.isscalar(value) or not np.isrealobj(value):
            raise ValueError(f'{name} must be a finite real scalar')
        try:
            value = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f'{name} must be a finite real scalar') from exc
        if not np.isfinite(value):
            raise ValueError(f'{name} must be a finite real scalar')
        parameters.append(value)
    a, eta, scale, shift = parameters
    if a <= 1:
        raise ValueError('a must be greater than one')
    if eta == 0:
        raise ValueError('eta must be nonzero: eta=0 gives the zero function')
    if scale <= 0:
        raise ValueError('scale must be positive')
    return a, eta, scale, shift


class AtomicKernel:
    @classmethod
    def upm_dyadic(cls, numerators, level, m=1, exact=False):
        """up_m(k/2**level), exact rational DP of Makarichev (2021).

        Pass integer numerator(s); exact=True keeps Fraction results.
        No Fourier expansion or interpolation is used.
        """
        from .dyadic import upm_dyadic
        return upm_dyadic(numerators, level, m=m, exact=exact)

    @classmethod
    def fupn_dyadic(cls, numerators, level, n=1, exact=False):
        """Evaluate fup_n(k/2**level). Pass exact=True to return Fractions."""
        from .dyadic import fupn_dyadic
        return fupn_dyadic(numerators, level, n=n, exact=exact)

    @classmethod
    def ha_adic(cls, numerators, level, a=2, exact=False):
        """Evaluate h_a(k/a**level) for integer a >= 2. exact=True returns Fractions."""
        from .dyadic import ha_adic
        return ha_adic(numerators, level, a=a, exact=exact)

    @classmethod
    def fipan_adic(cls, numerators, level, a=2, n=1, exact=False):
        """Evaluate fip_{a,n}(k/a**level) for integer a >= 2 and n >= 0."""
        from .dyadic import fipan_adic
        return fipan_adic(numerators, level, a=a, n=n, exact=exact)

    @classmethod
    def chan_adic(cls, numerators, level, a=2, n=1, exact=False):
        """Evaluate ch_{a,n}(k/a**level) for integer a >= 2.

        All integer orders n >= 1 are supported. With exact=True, rational
        cases return Fractions; other cases return affine coefficients in a
        finite basis of terminal values. For n=2 the basis is
        1, integral(h_a**2); for a=3 and even n it is
        1, ch_{3,n}(0), ..., ch_{3,n}(n/2-1).
        """
        from .dyadic import chan_adic
        return chan_adic(numerators, level, a=a, n=n, exact=exact)

    @classmethod
    def chan_controlled(cls, x, a=2, n=1, *, derivative=0, atol=1e-12, rational=False):
        """Evaluate ch_{a,n} or its derivative and return an absolute error bound."""
        from ._ch_controlled import chan_controlled
        return chan_controlled(x, a=a, n=n, derivative=derivative, atol=atol, rational=rational)

    @classmethod
    def fipan_controlled(cls, x, a=2, n=1, *, derivative=0, atol=1e-12, rational=False):
        """Evaluate fip_{a,n} or its derivative with an absolute error bound."""
        from ._ch_controlled import fipan_controlled
        return fipan_controlled(x, a=a, n=n, derivative=derivative, atol=atol, rational=rational)

    @classmethod
    def eupa_controlled(cls, x, a=2, *, derivative=0, atol=1e-12, max_terms=65536):
        """Return eup_a or its derivative and a certified absolute error bound."""
        from ._fourier_controlled import controlled_fourier
        return controlled_fourier(x, a, trig=False, paired=False, derivative=derivative,
                                  atol=atol, max_terms=max_terms)

    @classmethod
    def hupa_controlled(cls, x, a=2, *, derivative=0, atol=1e-12, max_terms=65536):
        """Return hup_a or its derivative and a certified absolute error bound."""
        from ._fourier_controlled import controlled_fourier
        return controlled_fourier(x, a, trig=False, paired=True, derivative=derivative,
                                  atol=atol, max_terms=max_terms)

    @classmethod
    def tupa_controlled(cls, x, a=0.5, *, derivative=0, atol=1e-12, max_terms=65536):
        """Return tup_a or its derivative and a certified complex-modulus error bound."""
        from ._fourier_controlled import controlled_fourier
        return controlled_fourier(x, a, trig=True, paired=False, derivative=derivative,
                                  atol=atol, max_terms=max_terms)

    @classmethod
    def scupa_controlled(cls, x, a=0.5, *, derivative=0, atol=1e-12, max_terms=65536):
        """Return scup_a or its derivative and a certified absolute error bound."""
        from ._fourier_controlled import controlled_fourier
        return controlled_fourier(x, a, trig=True, paired=True, derivative=derivative,
                                  atol=atol, max_terms=max_terms)

    @classmethod
    def cup_dyadic(cls, numerators, level, exact=False):
        """Evaluate cup(k/2**level), with exact (p, q) if exact=True."""
        from .dyadic import cup_dyadic
        return cup_dyadic(numerators, level, exact=exact)

    @classmethod
    def ft_up(cls, t: float, nprod: int = 10) -> float:
        """Fourier transform of the atomic function up."""
        return polynomial.ft_up(t, nprod)

    @classmethod
    def up(cls, x: float, nsum: int = 100, nprod: int = 10) -> float:
        """Evaluate up by its Fourier series."""
        return polynomial.up(x, nsum, nprod)

    @classmethod
    def evaluate_up(cls, x, nsum: int = 100, nprod: int = 10) -> np.ndarray:
        """Return the values of the atomic function up at the given coordinates."""
        return cls.up(x, nsum=nsum, nprod=nprod)

    @classmethod
    def up_deriv(cls, x: float, nsum: int = 100, nprod: int = 10) -> float:
        """Evaluate the first derivative of up."""
        return polynomial.up_deriv(x, nsum, nprod)

    @classmethod
    def kk_kernel(cls, tau, k=3, nprod=12):
        """ Ядро обобщённого ряда отсчётов Кравченко--Котельникова (РиЭ 2013, ф. (1)).

        Восстановление сигнала с финитным спектром по отсчётам f_n = f(n*dt):
            f(t) = sum_n f(n*dt) * kk_kernel((t - n*dt)/dt, k).
        Ядро = ft_up(pi*tau/(k+1)) * D_k(pi*tau/(k+1)) / (2(k+1)),
        где D_k(phi) = 1 + 2 sum_{l=1}^k cos(l*phi) — ядро Дирихле.
        Быстрое затухание ft_up даёт более локализованное ядро, чем sinc.

        :param tau: нормированный аргумент (t - n*dt)/dt, скаляр или массив
        :param k: integer >= 1, число членов внутренней суммы
        :param nprod: integer, для ft_up
        """
        if k < 1:
            raise Exception('k must be >= 1')
        tau = np.atleast_1d(np.asarray(tau, dtype=float))
        shape = tau.shape
        phi = np.pi * tau.reshape(-1) / (k + 1)
        ell = np.arange(1, k + 1)
        dirichlet = 1.0 + 2.0 * np.sum(np.cos(np.multiply.outer(phi, ell)), axis=1)
        return (cls.ft_up(phi, nprod) * dirichlet / (2.0 * (k + 1))).reshape(shape)

    @classmethod
    def complex_wavelet(cls, x, eta, window=None, support=(-1.0, 1.0),
                        n_int=8001):
        r""" Комплексный вейвлет Кравченко (WA-системы, ч. II, ф. 44-45).

        Аналог вейвлета Морле на атомарной функции:
            psi(x) = w(x) * (exp(i*eta*x) - A(eta)),   A(eta) = \int w(x) exp(i*eta*x) dx,
        где w — финитное нормированное окно (\int w = 1, по умолчанию up на [-1,1]),
        eta — частота модуляции. Вычитание A(eta) обеспечивает в точной арифметике нулевое
        среднее (условие допустимости) \int psi = 0 при ЛЮБОМ eta — в отличие от
        вейвлета Морле, у которого среднее лишь асимптотически мало (~exp(-eta^2/2)).

        Спектр: \hat psi(omega) = \hat w(omega - eta) - A(eta) \hat w(omega),
        откуда \hat psi(0) = \hat w(-eta) - A(eta)\hat w(0) = 0
        (т.к. \hat w(-eta)=A(eta) и \hat w(0)=\int w=1).
        Для чётного w величина A(eta) вещественна.

        Компактный носитель не даёт строго одностороннего спектра: здесь
        «комплексный» не означает «аналитический» в этом строгом смысле.
        Нормировка окна на единичную площадь является условием на window;
        данный метод не нормирует произвольное окно автоматически.

        :param x: вещественный скаляр или массив
        :param eta: частота модуляции (скаляр)
        :param window: callable w(x) (по умолчанию AtomicKernel.up)
        :param support: носитель окна (a, b) для квадратуры A(eta)
        :param n_int: лимит разбиений адаптивной осциллирующей квадратуры
        :return: комплексный массив psi(x)
        """
        if window is None:
            window = cls.up
        if int(n_int) < 2:
            raise ValueError('n_int must be at least two')
        from scipy.integrate import quad
        def profile(t):
            values = np.asarray(window(np.array([t])), dtype=float)
            if values.size != 1:
                raise ValueError('window must return one value per coordinate')
            return float(values.reshape(-1)[0])
        real, real_error = quad(profile, *support, weight='cos', wvar=float(eta),
                                epsabs=1e-11, limit=max(100, int(n_int)))
        imag, imag_error = quad(profile, *support, weight='sin', wvar=float(eta),
                                epsabs=1e-11, limit=max(100, int(n_int)))
        if real_error+imag_error > 1e-8:
            raise ArithmeticError('modulated window quadrature did not converge')
        A = real+1j*imag
        x = np.atleast_1d(np.asarray(x, dtype=float))
        shape = x.shape
        flat = x.reshape(-1)
        wx = np.asarray(window(flat), dtype=float).ravel()
        return (wx * (np.exp(1j * eta * flat) - A)).reshape(shape)

    @classmethod
    def ft_upm(cls, t, m=1, nprod=10):
        """Fourier transform of up_m."""
        return polynomial.ft_upm(t, m, nprod)

    @classmethod
    def upm(cls, x, m=1, nsum=100, nprod=10):
        """Evaluate up_m by its Fourier series."""
        return polynomial.upm(x, m, nsum, nprod)

    @classmethod
    def mup_s(cls, x, s=1, nsum=100, nprod=10):
        """Evaluate mup_s, the Makarichev notation for up_s."""
        return polynomial.mup_s(x, s, nsum, nprod)

    @classmethod
    def upm_deriv(cls, x, m=1, nsum=100, nprod=10):
        """Evaluate the first derivative of up_m."""
        return polynomial.upm_deriv(x, m, nsum, nprod)

    @classmethod
    def ft_pim(cls, t, m=2, nprod=10):
        """Fourier transform of pi_m."""
        return polynomial.ft_pim(t, m, nprod)

    @classmethod
    def pim(cls, x, m=2, nsum=100, nprod=10):
        """Evaluate pi_m by its Fourier series."""
        return polynomial.pim(x, m, nsum, nprod)

    @classmethod
    def pim_deriv(cls, x, m=2, nsum=100, nprod=10):
        """Evaluate the first derivative of pi_m."""
        return polynomial.pim_deriv(x, m, nsum, nprod)

    @classmethod
    def ft_Fup_n(cls, t, n=1, nprod=10):
        """Fourier transform of Rvachev's Fup_n."""
        return polynomial.ft_Fup_n(t, n, nprod)

    @classmethod
    def Fup_n(cls, x, n=1, nsum=100, nprod=10):
        """Evaluate Rvachev's Fup_n through shifted fup_{n+1} values."""
        return polynomial.Fup_n(x, n, nsum, nprod)

    @classmethod
    def Fup_n_deriv(cls, x, n=1, nsum=100, nprod=10):
        """Evaluate the first derivative of Rvachev's Fup_n."""
        return polynomial.Fup_n_deriv(x, n, nsum, nprod)

    @classmethod
    def ft_g_a(cls, t, a=7, nprod=10):
        """Fourier transform of the triple-sinc family g_a."""
        return polynomial.ft_g_a(t, a, nprod)

    @classmethod
    def g_a(cls, x, a=7, nsum=100, nprod=10):
        """Evaluate g_a by its Fourier series."""
        return polynomial.g_a(x, a, nsum, nprod)

    @classmethod
    def g_a_deriv(cls, x, a=7, nsum=100, nprod=10):
        """Evaluate the first derivative of g_a."""
        return polynomial.g_a_deriv(x, a, nsum, nprod)

    @classmethod
    def h_l(cls, x, m_sequence=(2,), nsum=100, nprod=40):
        """Evaluate the variable-dilation h_1 family."""
        return polynomial.h_l(x, m_sequence, nsum, nprod)

    @classmethod
    def y_r(cls, x, m_sequence=(2,), nsum=100, nprod=40):
        """Evaluate Kuznichenko's variable-dilation y_r family."""
        return polynomial.y_r(x, m_sequence, nsum, nprod)

    @classmethod
    def ft_ha(cls, t, a=2, nprod=10):
        """Fourier transform of h_a, equal to ch_{a,1}."""
        return polynomial.ft_ha(t, a, nprod)

    @classmethod
    def ha(cls, x, a=2, nsum=100, nprod=10):
        """Evaluate h_a as ch_{a,1}."""
        return polynomial.ha(x, a, nsum, nprod)

    @classmethod
    def ha_deriv(cls, x, a=2, nsum=100, nprod=10):
        """Evaluate the first derivative of h_a."""
        return polynomial.ha_deriv(x, a, nsum, nprod)

    @classmethod
    def ha_wavelet(cls, x, eta, a=2, *, scale=1.0, shift=0.0,
                   nsum=100, nprod=32):
        r"""Complex h_a wavelet of Kravchenko--Churikov (2012), Eq. (11).

        Mother: psi(t) = h_a(t) * (exp(i*eta*t) - H_a(eta)), where
        H_a(w) = product_{k>=1} sinc(w/a**k), sinc(z) = sin(z)/z.
        Returns scale**(-1/2) * psi((x-shift)/scale), for scale > 0.
        The support is [shift-scale/(a-1), shift+scale/(a-1)].

        h_a has unit area. The correction gives zero mean in the limiting
        infinite-product definition, to numerical accuracy in evaluation.
        The mother is not normalized to unit L2 norm; the scale factor
        preserves its L2 norm. This is a compact complex wavelet, not a
        strictly analytic (one-sided-spectrum) wavelet.

        a > 1, eta != 0; negative eta conjugates the mother wavelet.
        Scalars and arbitrary-shaped arrays are accepted and shape preserved.
        nsum controls h_a's Fourier series; nprod controls H_a's product.
        See also ft_ha_wavelet and complex_wavelet for arbitrary windows.
        """
        a, eta, scale, shift = _ha_wavelet_parameters(a, eta, scale, shift)
        from .atomic_wavelet import AtomicWavelet
        wavelet = AtomicWavelet(
            lambda t: cls.ha(t, a=a, nsum=nsum, nprod=nprod), eta,
            spectrum=lambda w: cls.ft_ha(w, a=a, nprod=nprod),
            support=(-1/(a-1), 1/(a-1)), scale=scale, shift=shift)
        return wavelet(x)

    @classmethod
    def ft_ha_wavelet(cls, omega, eta, a=2, *, scale=1.0, shift=0.0,
                      nprod=32):
        r"""Fourier transform of ha_wavelet, with exp(-i*omega*x).

        sqrt(scale)*exp(-i*omega*shift) *
          [H_a(scale*omega-eta) - H_a(eta)*H_a(scale*omega)].

        No 1/(2*pi) factor is included in the forward transform, consistent
        with ft_ha. omega and eta are angular frequencies. No quadrature is
        needed. Scalar and array shapes are preserved; see ha_wavelet.
        """
        a, eta, scale, shift = _ha_wavelet_parameters(a, eta, scale, shift)
        from .atomic_wavelet import AtomicWavelet
        wavelet = AtomicWavelet(
            lambda t: cls.ha(t, a=a, nprod=nprod), eta,
            spectrum=lambda w: cls.ft_ha(w, a=a, nprod=nprod),
            support=(-1/(a-1), 1/(a-1)), scale=scale, shift=shift)
        return wavelet.psi_f(omega)

    @classmethod
    def ft_xin(cls, t, n=1, nprod=10):
        """Fourier transform of xi_n, equal to ch_{n+1,n}."""
        return polynomial.ft_xin(t, n, nprod)

    @classmethod
    def xin(cls, x, n=1, nsum=100, nprod=10):
        """Evaluate xi_n as ch_{n+1,n}."""
        return polynomial.xin(x, n, nsum, nprod)

    @classmethod
    def xin_deriv(cls, x, n=1, nsum=100, nprod=10):
        """Evaluate the first derivative of xi_n."""
        return polynomial.xin_deriv(x, n, nsum, nprod)

    @classmethod
    def ft_fupn(cls, t, n=1, nprod=10):
        """Fourier transform of fup_n."""
        return polynomial.ft_fupn(t, n, nprod)

    @classmethod
    def fupn(cls, x, n=1, nsum=100, nprod=10):
        """Evaluate fup_n by its Fourier series."""
        return polynomial.fupn(x, n, nsum, nprod)

    @classmethod
    def fupn_deriv(cls, x, n=1, nsum=100, nprod=10):
        """Evaluate the first derivative of fup_n."""
        return polynomial.fupn_deriv(x, n, nsum, nprod)

    @classmethod
    def ft_chan(cls, t, a=2, n=1, nprod=10):
        """Fourier transform of ch_{a,n}."""
        return polynomial.ft_chan(t, a, n, nprod)

    @classmethod
    def chan(cls, x, a=2, n=1, nsum=100, nprod=10):
        """Evaluate ch_{a,n} by its Fourier series."""
        return polynomial.chan(x, a, n, nsum, nprod)

    @classmethod
    def chan_deriv(cls, x, a=2, n=1, nsum=100, nprod=10):
        """Evaluate the first derivative of ch_{a,n}."""
        return polynomial.chan_deriv(x, a, n, nsum, nprod)

    @classmethod
    def ft_fipan(cls, t, a=2, n=1, nprod=10):
        """Fourier transform of fip_{a,n}."""
        return polynomial.ft_fipan(t, a, n, nprod)

    @classmethod
    def fipan(cls, x, a=2, n=1, nsum=100, nprod=10):
        """Evaluate fip_{a,n} by its Fourier series."""
        return polynomial.fipan(x, a, n, nsum, nprod)

    @classmethod
    def fipan_deriv(cls, x, a=2, n=1, nsum=100, nprod=10):
        """Evaluate the first derivative of fip_{a,n}."""
        return polynomial.fipan_deriv(x, a, n, nsum, nprod)

    @classmethod
    def cup(cls, x, nsum=100, nprod=10):
        """Evaluate cup as ch_{2,2}."""
        return polynomial.cup(x, nsum, nprod)

    @classmethod
    def cup_deriv(cls, x, nsum=100, nprod=10):
        """Evaluate the first derivative of cup."""
        return polynomial.cup_deriv(x, nsum, nprod)

    @classmethod
    def ft_fpmn(cls, t, m=2, n=1, nprod=10):
        """Fourier transform of fp_{m,n} with generator up_m."""
        return polynomial.ft_fpmn(t, m, n, nprod)

    @classmethod
    def fpmn(cls, x, m=2, n=1, nsum=100, nprod=10):
        """Evaluate fp_{m,n} with generator up_m."""
        return polynomial.fpmn(x, m, n, nsum, nprod)

    @classmethod
    def fpmn_deriv(cls, x, m=2, n=1, nsum=100, nprod=10):
        """Evaluate the first derivative of fp_{m,n}."""
        return polynomial.fpmn_deriv(x, m, n, nsum, nprod)

    # ── Exponential atomic functions ─────────────────────────────

    @classmethod
    def ft_eupa(cls, t, a=2.0, nprod=10):
        """Fourier transform of ``eup_a``."""
        from . import exponential
        return exponential.ft_eupa(t, a, nprod)

    @classmethod
    def eupa(cls, x, a=2.0, nsum=100, nprod=10, *, derivative=0):
        """Evaluate ``eup_a`` or one of its derivatives."""
        from . import exponential
        return exponential.eupa(x, a, nsum, nprod, derivative=derivative)

    @classmethod
    def eupa_deriv(cls, x, a=2.0, nsum=100, nprod=10):
        """Evaluate the first derivative of ``eup_a``."""
        from . import exponential
        return exponential.eupa(x, a, nsum, nprod, derivative=1)

    @classmethod
    def ft_hupa(cls, t, a=2.0, nprod=10):
        """Fourier transform of ``hup_a``."""
        from . import exponential
        return exponential.ft_hupa(t, a, nprod)

    @classmethod
    def hupa(cls, x, a=2.0, nsum=100, nprod=10, *, derivative=0):
        """Evaluate ``hup_a`` or one of its derivatives."""
        from . import exponential
        return exponential.hupa(x, a, nsum, nprod, derivative=derivative)

    @classmethod
    def hupa_deriv(cls, x, a=2.0, nsum=100, nprod=10):
        """Evaluate the first derivative of ``hup_a``."""
        from . import exponential
        return exponential.hupa(x, a, nsum, nprod, derivative=1)

    # ── Trigonometric atomic functions ────────────────────────────

    @classmethod
    def ft_tupa(cls, t, a=0.5, nprod=10):
        """Fourier transform of ``tup_a``."""
        from . import trigonometric
        return trigonometric.ft_tupa(t, a, nprod)

    @classmethod
    def tupa(cls, x, a=0.5, nsum=100, nprod=10, *, derivative=0):
        """Evaluate ``tup_a`` or one of its derivatives."""
        from . import trigonometric
        return trigonometric.tupa(x, a, nsum, nprod, derivative=derivative)

    @classmethod
    def tupa_deriv(cls, x, a=0.5, nsum=100, nprod=10):
        """Evaluate the first derivative of ``tup_a``."""
        from . import trigonometric
        return trigonometric.tupa(x, a, nsum, nprod, derivative=1)

    @classmethod
    def ft_scupa(cls, t, a=0.5, nprod=10):
        """Fourier transform of ``scup_a``."""
        from . import trigonometric
        return trigonometric.ft_scupa(t, a, nprod)

    @classmethod
    def scupa(cls, x, a=0.5, nsum=100, nprod=10, *, derivative=0):
        """Evaluate ``scup_a`` or one of its derivatives."""
        from . import trigonometric
        return trigonometric.scupa(x, a, nsum, nprod, derivative=derivative)

    @classmethod
    def scupa_deriv(cls, x, a=0.5, nsum=100, nprod=10):
        """Evaluate the first derivative of ``scup_a``."""
        from . import trigonometric
        return trigonometric.scupa(x, a, nsum, nprod, derivative=1)

    @classmethod
    def ft_gkh(cls, t, kappa=3.0, h=1.0, nprod=10):
        """Fourier transform of ``g_{kappa,h}``."""
        from . import trigonometric
        return trigonometric.ft_gkh(t, kappa, h, nprod)

    @classmethod
    def gkh(cls, x, kappa=3.0, h=1.0, nsum=100, nprod=10, *, derivative=0):
        """Evaluate ``g_{kappa,h}`` or one of its derivatives."""
        from . import trigonometric
        return trigonometric.gkh(x, kappa, h, nsum, nprod, derivative=derivative)

    @classmethod
    def gkh_deriv(cls, x, kappa=3.0, h=1.0, nsum=100, nprod=10):
        """Evaluate the first derivative of ``g_{kappa,h}``."""
        from . import trigonometric
        return trigonometric.gkh(x, kappa, h, nsum, nprod, derivative=1)

    # ── Composite atomic functions ────────────────────────────────

    @classmethod
    def ft_ftr(cls, t, N=2, nprod=10):
        """Fourier transform of ``ftr_{N-1}``."""
        from . import composite
        return composite.ft_ftr(t, N, nprod)

    @classmethod
    def ftr(cls, x, N=2, nsum=100, nprod=10, *, derivative=0):
        """Evaluate ``ftr_{N-1}`` or one of its derivatives."""
        from . import composite
        return composite.ftr(x, N, nsum, nprod, derivative=derivative)

    @classmethod
    def ftr_deriv(cls, x, N=2, nsum=100, nprod=10):
        """Evaluate the first derivative of ``ftr_{N-1}``."""
        from . import composite
        return composite.ftr(x, N, nsum, nprod, derivative=1)

    @classmethod
    def ft_fsc(cls, t, N=2, nprod=10):
        """Fourier transform of ``fsc_{N-1}``."""
        from . import composite
        return composite.ft_fsc(t, N, nprod)

    @classmethod
    def fsc(cls, x, N=2, nsum=100, nprod=10, *, derivative=0):
        """Evaluate ``fsc_{N-1}`` or one of its derivatives."""
        from . import composite
        return composite.fsc(x, N, nsum, nprod, derivative=derivative)

    @classmethod
    def fsc_deriv(cls, x, N=2, nsum=100, nprod=10):
        """Evaluate the first derivative of ``fsc_{N-1}``."""
        from . import composite
        return composite.fsc(x, N, nsum, nprod, derivative=1)
