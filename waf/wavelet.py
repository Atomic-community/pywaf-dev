import numpy as np
from .kernel import AtomicKernel


class Wavelet(AtomicKernel):

    def __init__(self, waf, coef=2):
        waf_list = ['up', 'upm', 'meyer4','meyer6']
        if waf not in waf_list:
            raise Exception('waf must be "up", "upm", "meyer4" or "meyer6"')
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
                h.append(np.trapz(func*np.exp(1j*w*i), x=w)/(2**0.5*np.pi))
            return np.real(h)

        return fourier_series(self.H, n)

    def rec_lo(self, dec_lo):
        return np.conj(dec_lo[::-1])

    def dec_hi(self, dec_lo, n, N):
        coef = np.power(-np.ones(N), n)
        return coef*dec_lo[::-1]

    def rec_hi(self, dec_lo, n, N):
        coef = np.power(-np.ones(N), n+1)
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

    def psi(self, x, N=10000):
        w = np.linspace(2*np.pi/3, 8*np.pi/3, N)
        psi = []
        C = self.phi_f(w/2)*self.phi_f(w-2*np.pi)
        for item in x:
            psi.append(np.trapz(C*np.cos(w*(item+0.5)), x=w))
        return np.array(psi)/np.pi

    def phi(self, x, N=10000):
        w = np.linspace(0, 4*np.pi/3, N)
        phi = []
        C = self.phi_f(w)
        for item in x:
            phi.append(np.trapz(C*np.cos(w*item), x=w))
        return np.array(phi)/np.pi


class ModifiedWavelet(AtomicKernel):
    r""" Ортонормированный вейвлет Кравченко--Рвачёва со спектральной модификацией
    для M нулевых моментов (конструкция Смирнова, гл. 4 §4.2).

    Атомарную функцию up нельзя взять масштабирующим символом напрямую
    (up_hat(pi) != 0 -> нет нулевых моментов). СИММЕТРИЧНЫЙ множитель
    cos^M(w/2) добавляет M нулей в w=pi (=> M нулевых моментов), после чего
    проводится ОРТОГОНАЛИЗАЦИЯ (Мейера--Малла), дающая ортонормированный базис:

        base(w)    = cos^M(w/2) * up_hat(w),
        phi_hat(w) = base(w) / sqrt( sum_n |base(w + 2*pi*n)|^2 ),
        H0(w)      = phi_hat(2w) / phi_hat(w)      (2pi-периодич. QMF-символ),
        psi_hat(w) = e^{-i w/2} * conj(H0(w/2 + pi)) * phi_hat(w/2).

    Базис ОРТОНОРМИРОВАН (<phi, phi(.-k)> = delta) и имеет M нулевых моментов;
    выполняется QMF |H0(w)|^2+|H0(w+pi)|^2=1, поэтому блок фильтров даёт
    совершенное восстановление (с точностью усечения).

    Отличие от :class:`Wavelet` (тоже ортонормированный, sqrt-chi, 1 момент):
    модификация даёт БОЛЬШЕ нулевых моментов (M против 1). Ортогонализация
    делает носитель бесконечным (но быстро убывающим) у ОБЕИХ конструкций ---
    компактность носителя не достигается одновременно с ортонормированностью
    (для этого нужна спектральная факторизация типа Добеши).

    ВНИМАНИЕ (исправлено): прежняя версия применяла несимметричный множитель
    ((1+e^{-iw})/2)^M БЕЗ ортогонализации -- та функция была сдвинута и НЕ
    ортонормирована и не совпадала с phi Смирнова; здесь это исправлено.

    :param M: число нулевых моментов (целое >= 1)
    :param nper: число членов периодизации при ортогонализации
    """

    def __init__(self, M=2, nper=40):
        if int(M) < 1:
            raise Exception('M must be >= 1')
        self.M = int(M)
        self.nper = int(nper)

    def _base(self, w):
        """ Симметричный модиф. спектр cos^M(w/2)*up_hat(w) (до ортогонализации). """
        w = np.atleast_1d(np.asarray(w, dtype=float))
        return np.cos(w / 2) ** self.M * np.asarray(self.ft_up(w)).ravel()

    def _periodsum(self, w):
        """ sum_n |base(w + 2 pi n)|^2 (периодизованная мощность для ортогонализации). """
        w = np.atleast_1d(np.asarray(w, dtype=float))
        P = np.zeros_like(w, dtype=float)
        for nn in range(-self.nper, self.nper + 1):
            P += np.abs(self._base(w + 2 * np.pi * nn)) ** 2
        return P

    def phi_f(self, w):
        """ Спектр масштабирующей функции (ортогонализованный, вещественный чётный). """
        base = self._base(w)
        P = self._periodsum(w)
        return np.divide(base, np.sqrt(P), out=np.zeros_like(base), where=P > 1e-12)

    def H0(self, w):
        """ 2pi-периодический НЧ QMF-символ h(w) = phi_hat(2w)/phi_hat(w). """
        w = np.atleast_1d(np.asarray(w, dtype=float))
        ph = self.phi_f(w)
        return np.divide(self.phi_f(2 * w), ph, out=np.zeros_like(ph),
                         where=np.abs(ph) > 1e-9)

    def psi_f(self, w):
        """ Спектр вейвлета psi_hat(w)=e^{-iw/2} conj(H0(w/2+pi)) phi_hat(w/2). """
        w = np.atleast_1d(np.asarray(w, dtype=float))
        return np.exp(-1j * w / 2) * np.conj(self.H0(w / 2 + np.pi)) * self.phi_f(w / 2)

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

    def vanishing_moments(self, kmax=5, xspan=(-5.0, 6.0), nx=441):
        """ Вектор моментов [int t^k psi dt], k=0..kmax (для проверки: первые M ~ 0). """
        x = np.linspace(xspan[0], xspan[1], nx)
        psi = self.psi(x)
        return np.array([np.trapezoid(x ** k * psi, x) for k in range(kmax + 1)])

    def dec_lo(self, n, nw=8000):
        """ Коэффициенты НЧ-фильтра h_n = sqrt(2) * Фурье-коэф. QMF-символа H0.

        h_n = sqrt(2) * (1/2pi) int_{-pi}^{pi} H0(w) e^{i n w} dw.
        Базис ортонормирован (H0 удовлетворяет QMF), поэтому блок фильтров
        обеспечивает совершенное восстановление с точностью усечения до длины N.
        """
        w = np.linspace(-np.pi, np.pi, nw)
        H = self.H0(w)
        h = [np.trapezoid(H * np.exp(1j * w * i), x=w) / (2 * np.pi) * np.sqrt(2)
             for i in n]
        return np.real(np.array(h))

    def rec_lo(self, dec_lo):
        return np.conj(dec_lo[::-1])

    def dec_hi(self, dec_lo, n, N):
        coef = np.power(-np.ones(N), n)
        return coef * dec_lo[::-1]

    def rec_hi(self, dec_lo, n, N):
        coef = np.power(-np.ones(N), n + 1)
        return coef * dec_lo

    def filter(self, N):
        """ Блок фильтров {dec_lo, dec_hi, rec_lo, rec_hi} длины N (для pywt). """
        n = np.arange(-N // 2, N // 2)
        dlo = self.dec_lo(n)
        return {'dec_lo': dlo, 'dec_hi': self.dec_hi(dlo, n, N),
                'rec_lo': self.rec_lo(dlo), 'rec_hi': self.rec_hi(dlo, n, N)}