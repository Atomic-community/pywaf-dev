from operator import index

import numpy as np

from ._quadrature import gauss_legendre_grid
from .kernel import AtomicKernel


def _inverse_cosine(x, spectrum, bounds, N, quadrature, shift=0):
    left, split, right = bounds
    if quadrature == 'trapezoid':
        w = np.linspace(left, right, N)
        values = spectrum(w)
        integrals = [np.trapezoid(values * np.cos(w * (item + shift)), x=w)
                     for item in x]
    elif quadrature == 'gauss':
        N = index(N)
        if N < 1:
            raise ValueError('N must be positive for Gauss–Legendre quadrature')
        order = 8
        panels = (N + 2 * order - 1) // (2 * order)
        edges = np.concatenate([np.linspace(left, split, panels, endpoint=False),
                                np.linspace(split, right, panels + 1)])
        w, weights = gauss_legendre_grid(edges, order)
        weighted_values = spectrum(w) * weights
        integrals = [np.sum(weighted_values * np.cos(w * (item + shift)))
                     for item in x]
    else:
        raise ValueError("quadrature must be 'trapezoid' or 'gauss'")
    return np.asarray(integrals) / np.pi


# Параметры окна (a, r) для вейвлетов Кравченко {fup_N(ω)} по порядку N.
# Источник: книга «Вычислительные методы в современной радиофизике»
# (гл. 3, §3.2.2, материал А. В. Юрина), табл. 3.6. Окно строится по общей
# формуле (3.78): chi(ω)=Σ_{n=-r}^{r} fup_N( (a/π)((N+2)/2+r)·ω + n ).
# ПРИМЕЧАНИЕ: для N=16 в книге напечатано a=6.32653 — опечатка (десятичная
# точка); подбор по табл. 3.5 даёт a≈0.6304 (воспроизводит столбец до <1e-4).
_fupn_ar = {
    2: (0.75, 4),      3: (0.73333, 5),   4: (0.72222, 6),   5: (0.71428, 7),
    6: (0.70833, 8),   7: (0.70833, 9),   8: (0.67857, 9),   9: (0.67741, 10),
    10: (0.67647, 11), 11: (0.675675, 12), 12: (0.65789, 12), 13: (0.65853, 13),
    14: (0.65909, 14), 15: (0.64444, 14), 16: (0.6304, 14),
}


class Wavelet(AtomicKernel):

    def __init__(self, waf, coef=2):
        waf_list = ['up', 'upm', 'fupn', 'meyer4', 'meyer6']
        if waf not in waf_list:
            raise Exception('waf must be "up", "upm", "fupn", "meyer4" or "meyer6"')
        if waf == 'fupn' and int(coef) not in _fupn_ar:
            raise Exception('fupn order coef=N must be in 2..16 (book table 3.6)')
        self.coef = coef
        self.waf = waf

    def chi(self, x):
        m = self.coef

        def sum(f, x, a, b, m):
            return f(a*x-b, m)+f(a*x, m)+f(a*x+b, m)

        match self.waf:

            case 'up':
                return self.up(x*3/(2*np.pi)+1)+self.up(x*3/(2*np.pi))+self.up(x*3/(2*np.pi)-1)

            case 'upm':
                return sum(self.upm, x, 3/2/np.pi, 1, m)

            case 'fupn':
                # Окно по табл. 3.6 / формула (3.78): N=coef, шаг s=1, сдвиг +n.
                N = int(m)
                a, r = _fupn_ar[N]
                scale = (a / np.pi) * ((N + 2) / 2.0 + r)
                acc = 0
                for n in range(-r, r + 1):
                    acc = acc + self.fupn(scale * x + n, N)
                return acc

            case 'meyer4':
                def nu(x):
                    return x**4*(35-84*x+70*x**2-20*x**3)

                chi = []
                for item in x:
                    if np.abs(item) >= 2*np.pi/3 and np.abs(item) <= 4*np.pi/3:
                        chi.append(
                            np.cos(np.pi/2*nu(3/2/np.pi*np.abs(item)-1)))

                    elif np.abs(item) > -2*np.pi/3 and np.abs(item) <= np.pi*2/3:
                        chi.append(1)
                    else:
                        chi.append(0)

                return np.array(chi)**2

            case 'meyer6':
                def nu(x):
                    return x**6*(462-1980*x+3465*x**2-3080*x**3+1386*x**4-252*x**5)

                chi = []
                for item in x:
                    if np.abs(item) >= 2*np.pi/3 and np.abs(item) <= 4*np.pi/3:
                        chi.append(
                            np.cos(np.pi/2*nu(3/2/np.pi*np.abs(item)-1)))

                    elif np.abs(item) > -2*np.pi/3 and np.abs(item) <= np.pi*2/3:
                        chi.append(1)
                    else:
                        chi.append(0)

                return np.array(chi)**2
            case _:
                raise Exception('waf must be "up", "upm", "meyer4" or "meyer6"')

    def phi_f(self, x):
        return np.sqrt(np.abs(self.chi(x)))

    def H(self, x):
        x = np.atleast_1d(np.asarray(x, dtype=float))
        x = (x + np.pi) % (2*np.pi) - np.pi
        n = [-1, 0, 1]
        sum = 0
        for item in n:
            sum += self.phi_f(2*(x-2*np.pi*item))
        return sum

    def dec_lo(self, n):
        w = np.linspace(-np.pi, np.pi, 10000)

        def fourier_series(f, n):
            h = []
            func = f(w)
            for i in n:
                h.append(np.trapezoid(func*np.exp(1j*w*i), x=w)/(2**0.5*np.pi))
            return np.real(h)

        return fourier_series(self.H, n)

    def rec_lo(self, dec_lo):
        return np.conj(dec_lo[::-1])

    def dec_hi(self, dec_lo, n, N):
        coef = np.power(-np.ones(N), n)
        return coef*dec_lo[::-1]

    def rec_hi(self, dec_lo, n, N):
        coef = np.power(-np.ones(N), n+1+(N % 2))
        return coef*dec_lo

    def filter(self, N):
        n = np.arange(-N//2, N//2)
        dec_lo_mass = self.dec_lo(n)
        dec_hi_mass = self.dec_hi(dec_lo_mass, n, N)
        rec_lo_mass = self.rec_lo(dec_lo_mass)
        rec_hi_mass = self.rec_hi(dec_lo_mass, n, N)

        return {'dec_lo': dec_lo_mass,'dec_hi': dec_hi_mass,'rec_lo': rec_lo_mass,'rec_hi': rec_hi_mass}

    def psi_f(self, w):
        return np.exp(1j*w/2)*(self.phi_f(w-2*np.pi) + self.phi_f(w+2*np.pi))*self.phi_f(w/2)

    def _fupn_spectral_radius(self):
        a, _ = _fupn_ar[int(self.coef)]
        return np.pi / a

    def psi(self, x, N=10000, *, quadrature='trapezoid'):
        """Evaluate the wavelet using trapezoids or composite Gauss–Legendre.

        For Gauss–Legendre, N is rounded up to a multiple of 16 nodes.
        """
        def spectrum(w):
            return self.phi_f(w/2) * self.phi_f(w-2*np.pi)

        bounds = (2*np.pi/3, 4*np.pi/3, 8*np.pi/3)
        if self.waf == 'fupn':
            radius = self._fupn_spectral_radius()
            # On positive frequencies, both w/2 and w-2*pi must lie in the support.
            bounds = (2*np.pi - radius, radius, 2*radius)
        return _inverse_cosine(x, spectrum, bounds, N, quadrature, shift=0.5)

    def phi(self, x, N=10000, *, quadrature='trapezoid'):
        """Evaluate the scaling function using the same rules as psi."""
        bounds = (0, 2*np.pi/3, 4*np.pi/3)
        if self.waf == 'fupn':
            radius = self._fupn_spectral_radius()
            bounds = (0, radius/2, radius)
        return _inverse_cosine(x, self.phi_f, bounds, N, quadrature)


class ModifiedWavelet(AtomicKernel):
    r""" Финитное окно/атом Кравченко--Рвачёва с M нулевыми моментами
    (конструкция Смирнова, дисс. гл. 4 §4.2). Точно воспроизводит его
    рис. 4.6/4.7 (сверка с расчётными данными --- совпадение до 0.0).

    Атомарную функцию up нельзя взять масштабирующим символом напрямую
    (m_up(pi)=2/pi != 0 -> нет нулевых моментов). Спектральная модификация
    добавляет M нулей в w=pi:
        m_mod(w)   = ((1+e^{-iw})/2)^M * sinc(w/2),     sinc(z)=sin(z)/z,
        phi_hat(w) = prod_{k>=1} m_mod(w/2^k)
                   = sinc^{M-1}(w/2) * up_hat(w)   (центрированная замкнутая
                     форма; свёртка каскада, см. вывод в дисс. Юрина §1.2),
        psi_hat(w) = e^{-iw/2} * conj(m_mod(w/2+pi)) * phi_hat(w/2).

    Свойства (проверены символьно и численно): phi симметрична, носитель
    КОМПАКТЕН (supp phi = [-(M+1)/2, (M+1)/2]), psi имеет РОВНО M нулевых
    моментов (множитель cos^M(w/2) даёт M-кратный нуль m_mod в w=pi, см.
    Series[m_mod(w/2+pi)]~w^M).

    ВАЖНО: символ m_mod НЕ удовлетворяет условию QMF, поэтому система НЕ
    ортонормирована (<phi,phi(.-1)> != 0). Это окно/атом для весовой и
    согласованной обработки, спектрального оценивания (применения --- гл. 1-3
    дисс. Смирнова), а НЕ ортонормированный базис БВП. Для ортонормированного
    вейвлета Кравченко используйте класс :class:`Wavelet` (sqrt-chi).

    :param M: число нулевых моментов (целое >= 1; M=1 даёт phi = up)
    """

    def __init__(self, M=2):
        if int(M) < 1:
            raise Exception('M must be >= 1')
        self.M = int(M)

    @staticmethod
    def _sinch(w):
        # sinc(w/2) = sin(w/2)/(w/2)
        return np.sinc(np.asarray(w, dtype=float) / (2 * np.pi))

    def m_mod(self, w):
        """ Модифицированный масштабирующий символ m_mod(w). """
        w = np.atleast_1d(np.asarray(w, dtype=float))
        return ((1 + np.exp(-1j * w)) / 2) ** self.M * self._sinch(w)

    def phi_f(self, w):
        """ Спектр масштабирующей функции (центрированная замкнутая форма,
        вещественный чётный): sinc^{M-1}(w/2) * up_hat(w). """
        w = np.atleast_1d(np.asarray(w, dtype=float))
        return self._sinch(w) ** (self.M - 1) * np.asarray(self.ft_up(w)).ravel()

    def psi_f(self, w):
        """ Спектр вейвлета: e^{-iw/2} conj(m_mod(w/2+pi)) phi_hat(w/2). """
        w = np.atleast_1d(np.asarray(w, dtype=float))
        positive = np.exp(-1j*w/2)*np.conj(self.m_mod(w/2+np.pi))*self.phi_f(w/2)
        negative = np.exp(1j*w/2)*np.conj(self.m_mod(-w/2+np.pi))*self.phi_f(-w/2)
        # Spectrum of the real part used by the spatial inverse transform.
        return (positive+negative.conj())/2

    def _ift(self, spec, x, W=300.0, n=30001):
        """ Обратное преобразование Фурье spec(w) в точках x (функция вещественна). """
        w = np.linspace(-W, W, n)
        F = np.asarray(spec(w)).ravel()
        x = np.atleast_1d(np.asarray(x, dtype=float))
        dw = w[1] - w[0]
        out = (F[None, :] * np.exp(1j * np.outer(x, w))).sum(axis=1) * dw / (2 * np.pi)
        return out.real

    def phi(self, x, W=300.0, n=30001):
        """ Масштабирующая функция phi(x) (обратное ПФ). """
        return self._ift(self.phi_f, x, W, n)

    def psi(self, x, W=300.0, n=30001):
        """ Вейвлет psi(x) (обратное ПФ). """
        return self._ift(self.psi_f, x, W, n)

    def vanishing_moments(self, kmax=4, xspan=(-6.0, 6.0), nx=2401):
        """ Вектор моментов [int t^k psi dt], k=0..kmax (первые M ~ 0). """
        x = np.linspace(xspan[0], xspan[1], nx)
        psi = self.psi(x)
        return np.array([np.trapezoid(x ** k * psi, x) for k in range(kmax + 1)])
