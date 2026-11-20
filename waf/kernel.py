import numpy as np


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
    def fipan_controlled(cls, x, a=2, n=1, *, derivative=0, atol=1e-12, rational=False):
        """Evaluate fip_{a,n} or its derivative with an absolute error bound."""
        from ._ch_controlled import fipan_controlled
        return fipan_controlled(x, a=a, n=n, derivative=derivative, atol=atol, rational=rational)

    @classmethod
    def ft_up(cls, t: float, nprod: int = 10) -> float:
        """ Fourier transform of atomic function \mathrm{up}{(x)}

        :param t: real scalar or array
        :param nprod: integer scalar, nprod=10 by default, 
        nprod>=5 for appropriate computation
        """
        if nprod < 1:
            raise Exception('nprod must be greater than 1')

        t = np.atleast_1d(t)
        p = np.power.outer(2, np.linspace(1, nprod, nprod))  # 2^p sinc(t/2^p)
        out = np.prod(np.sinc(np.divide.outer(t, p)/np.pi), axis=1)
        return out

    @classmethod
    def up(cls, x: float, nsum: int = 100, nprod: int = 10) -> float:
        """ Fourier series of atomic function \mathrm{up}{(x)}

        :param x: real scalar or array
        :param nsum: integer scalar, nsum=100 by default
        :param nprod: integer scalar, nprod=10 by default,
        nprod>=5 for appropriate computation
        """
        if nprod < 1:
            raise Exception('nprod must be greater than 0')
        if nsum < 1:
            raise Exception('nsum must be greater than 0')

        x = np.atleast_1d(x)
        idx = np.linspace(1, nsum, nsum)
        coeff = cls.ft_up(np.pi*idx, nprod)
        out = .5 + \
            np.sum(coeff*np.cos(np.pi*np.multiply.outer(x, idx)), axis=1)
        return np.where(np.abs(x) <= 1., out, .0)

    @classmethod
    def up_deriv(cls, x: float, nsum: int = 100, nprod: int = 10) -> float:
        """ Fourier series of atomic function \mathrm{up}{(x)} 1st derivation

        :param x: real scalar or array
        :param nsum: integer scalar, nsum=100 by default
        :param nprod: integer scalar, nprod=10 by default,
        nprod>=5 for appropriate computation
        """
        if nprod < 1:
            raise Exception('nprod must be greater than 0')
        if nsum < 1:
            raise Exception('nsum must be greater than 0')
        x = np.atleast_1d(x)
        idx = np.linspace(1, nsum, nsum)
        coeff = cls.ft_up(np.pi*idx, nprod)
        out = -np.pi*np.sum(idx*coeff*np.sin(np.pi *
                            np.multiply.outer(x, idx)), axis=1)
        return np.where(np.abs(x) <= 1., out, 0.)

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
        phi = np.pi * tau / (k + 1)
        ell = np.arange(1, k + 1)
        dirichlet = 1.0 + 2.0 * np.sum(np.cos(np.multiply.outer(phi, ell)), axis=1)
        return cls.ft_up(phi, nprod) * dirichlet / (2.0 * (k + 1))

    @classmethod
    def complex_wavelet(cls, x, eta, window=None, support=(-1.0, 1.0),
                        n_int=8001):
        r""" Комплексный (аналитический) вейвлет Кравченко (WA-системы, ч. II, ф. 44-45).

        Аналог вейвлета Морле на атомарной функции:
            psi(x) = w(x) * (exp(i*eta*x) - A(eta)),   A(eta) = \int w(x) exp(i*eta*x) dx,
        где w — финитное нормированное окно (\int w = 1, по умолчанию up на [-1,1]),
        eta — частота модуляции. Вычитание A(eta) обеспечивает ТОЧНОЕ нулевое
        среднее (условие допустимости) \int psi = 0 при ЛЮБОМ eta — в отличие от
        вейвлета Морле, у которого среднее лишь асимптотически мало (~exp(-eta^2/2)).

        Спектр: \hat psi(omega) = \hat w(omega - eta) - A(eta) \hat w(omega),
        откуда \hat psi(0) = A(eta)(1 - \hat w(0)) = 0 (т.к. \hat w(0)=\int w=1).
        Для чётного w величина A(eta) вещественна.

        :param x: вещественный скаляр или массив
        :param eta: частота модуляции (скаляр)
        :param window: callable w(x) (по умолчанию AtomicKernel.up)
        :param support: носитель окна (a, b) для квадратуры A(eta)
        :param n_int: число узлов квадратуры (трапеции) для A(eta)
        :return: комплексный массив psi(x)
        """
        if window is None:
            window = cls.up
        xg = np.linspace(support[0], support[1], int(n_int))
        wg = np.asarray(window(xg), dtype=float).ravel()
        A = np.trapezoid(wg * np.exp(1j * eta * xg), xg)
        x = np.atleast_1d(np.asarray(x, dtype=float))
        wx = np.asarray(window(x), dtype=float).ravel()
        return wx * (np.exp(1j * eta * x) - A)

    @classmethod
    def ft_upm(cls, t, m=1, nprod=10):
        """ Fourier transform of atomic function \mathrm{up}_m{(x)}

        :param t: real scalar or array
        :param m: integer scalar, m=1 by default
        m>=1 for appropriate computation
        :param nprod: integer scalar, nprod=10 by default, 
        nprod>=5 for appropriate computation
        """
        t = np.atleast_1d(t)
        p = np.power.outer(2*m, np.linspace(1, nprod, nprod))
        numerator = np.power(np.sinc(np.divide.outer(m*t, p)/np.pi), 2)
        denominator = np.sinc(np.divide.outer(t, p)/np.pi)
        return np.prod(numerator/denominator, axis=1)

    @classmethod
    def upm(cls, x, m=1, nsum=100, nprod=10):
        """ Fourier series of atomic function \mathrm{up}_m{(x)}

        :param x: real scalar or array
        :param m: integer scalar, m=1 by default,
        m>=1 for appropriate computation
        :param nsum:  nsum is an integer, nsum=100 by default,
        :param nprod:  nprod is an integer, nprod=10 by default,
        nprod>=5 for appropriate computation
        """
        x = np.atleast_1d(x)
        idx = np.linspace(1, nsum, nsum)
        coeff = cls.ft_upm(np.pi*idx, m, nprod)
        out = .5 + \
            np.sum(coeff*np.cos(np.pi*np.multiply.outer(x, idx)), axis=1)
        return np.where(np.abs(x) <= 1., out, .0)

    @classmethod
    def upm_deriv(cls, x, m=1, nsum=100, nprod=10):
        """ Fourier series of atomic function \mathrm{up}_m{(x)} 1st derivation

        :param x: real scalar or array
        :param m: integer scalar, m=1 by default,
        m>=1 for appropriate computation
        :param nsum:  nsum is an integer, nsum=100 by default
        :param nprod:  nprod is an integer, nprod=10 by default,
        nprod>=5 for appropriate computation
        """
        x = np.atleast_1d(x)
        idx = np.linspace(1, nsum, nsum)
        coeff = cls.ft_upm(np.pi*idx, m, nprod)
        out = -np.pi*np.sum(idx*coeff*np.sin(np.pi *
                            np.multiply.outer(x, idx)), axis=1)
        return np.where(np.abs(x) <= 1., out, 0.)

    @classmethod
    def ft_ha(cls, t, a=2, nprod=10):
        """ Fourier transform of atomic function \mathrm{h}_a{(x)}

        :param t: real scalar or array
        :param a: real scalar, a=2 by default,
        a>1 for appropriate computation
        :param nprod: integer, nprod=10 by default, 
        nprod>=5 for appropriate computation
        """
        t = np.atleast_1d(t)
        p = np.power.outer(a, np.linspace(1, nprod, nprod))
        return np.prod(np.sinc(np.divide.outer(t, p)/np.pi), axis=1)

    @classmethod
    def ha(cls, x, a=2, nsum=100, nprod=10):
        """ Fourier series of atomic function \mathrm{h}_a{(x)}

        :param x: real scalar or array
        :param a: real scalar, a=2 by default,
        a>1 for appropriate computation
        :param nsum:  nsum is an integer, nsum=100 by default,
        :param nprod:  nprod is an integer, nprod=10 by default,
        nprod>=5 for appropriate computation
        """
        mlt = a-1
        x = np.atleast_1d(x)
        x = np.where(np.abs(x) <= 1./mlt, x, 1./mlt)
        idx = np.linspace(1, nsum, nsum)
        coeff = cls.ft_ha(mlt*np.pi*idx, a, nprod)
        return mlt*(.5 + np.sum(coeff*np.cos(np.pi*np.multiply.outer(mlt*x, idx)), axis=1))

    @classmethod
    def ha_deriv(cls, x, a=2, nsum=100, nprod=10):
        """ Fourier series of atomic function \mathrm{h}_a{(x)} 1st derivation

        :param x: real scalar or array
        :param a: real scalar, a=2 by default,
        a>1 for appropriate computation
        :param nsum:  nsum is an integer, nsum=100 by default
        :param nprod:  nprod is an integer, nprod=10 by default,
        nprod>=5 for appropriate computation

        Note: previous version was missing the factor (a-1)**2 = mlt**2 that
        comes from differentiating h_a(x) = mlt * [1/2 + sum_n coeff_n *
        cos(pi * mlt * x * n)] with respect to x: one mlt from the outer
        scaling, one from the chain rule on the cos argument. The bug was
        invisible at a=2 (mlt=1) but gave wrong results for a != 2.
        Cross-checked against finite differences and torch autograd.
        """
        mlt = a-1
        x = np.atleast_1d(x)
        idx = np.linspace(1, nsum, nsum)
        coeff = cls.ft_ha(mlt*np.pi*idx, a, nprod)
        out = -np.pi * mlt**2 * np.sum(idx*coeff*np.sin(np.pi *
                            np.multiply.outer(mlt*x, idx)), axis=1)
        return np.where(np.abs(x) <= 1./mlt, out, .0)

    @classmethod
    def ft_xin(cls, t, n=1, nprod=10):
        """ Fourier transform of atomic function \mathrm{xi}_n{(x)}

        :param t: real scalar or array
        :param n: integer scalar, n=1 by default,
        n>=1 for appropriate computation
        :param nprod: integer, nprod=10 by default, 
        nprod>=5 for appropriate computation
        """
        t = np.atleast_1d(t)
        p = np.power.outer(n+1, np.linspace(1, nprod, nprod))
        tmp = np.power(np.sinc(np.divide.outer(t, p)/np.pi), n)
        return np.prod(tmp, axis=1)

    @classmethod
    def xin(cls, x, n=1, nsum=100, nprod=10):
        """ Fourier series of atomic function \mathrm{xi}_n{(x)}

        :param x: real scalar or array
        :param n: integer scalar, n=1 by default,
        n>=1 for appropriate computation
        :param nsum:  nsum is an integer, nsum=100 by default,
        :param nprod:  nprod is an integer, nprod=10 by default,
        nprod>=5 for appropriate computation
        """
        x = np.atleast_1d(x)
        idx = np.linspace(1, nsum, nsum)
        coeff = cls.ft_xin(np.pi*idx, n, nprod)
        out = .5 + \
            np.sum(coeff*np.cos(np.pi*np.multiply.outer(x, idx)), axis=1)
        return np.where(np.abs(x) <= 1., out, .0)

    @classmethod
    def xin_deriv(cls, x, n=1, nsum=100, nprod=10):
        """ Fourier series of atomic function \mathrm{xi}_n{(x)} 1st derivation

        :param x: real scalar or array
        :param n: integer scalar, n=1 by default,
        n>=1 for appropriate computation
        :param nsum:  nsum is an integer, nsum=100 by default
        :param nprod:  nprod is an integer, nprod=10 by default,
        nprod>=5 for appropriate computation
        """
        x = np.atleast_1d(x)
        idx = np.linspace(1, nsum, nsum)
        coeff = cls.ft_xin(np.pi*idx, n)
        out = -np.pi*np.sum(idx*coeff*np.sin(np.pi *
                            np.multiply.outer(x, idx)), axis=1)
        return np.where(np.abs(x) <= 1., out, .0)

    @classmethod
    def ft_fupn(cls, t, n=1, nprod=10):
        """ Fourier transform of atomic function \mathrm{fup}_n{(x)}

        :param t: real scalar or array
        :param n: integer scalar, n=1 by default,
        n>=0 for appropriate computation
        :param nprod: integer, nprod=10 by default, 
        nprod>=5 for appropriate computation
        """
        t = np.atleast_1d(t)
        p = np.power.outer(2, np.linspace(1, nprod, nprod))  # 2^p sinc(t/2^p)
        mult01 = np.power(np.sinc(0.5*t/np.pi), n)
        mult02 = np.prod(np.sinc(np.divide.outer(t, p)/np.pi), axis=1)
        return np.multiply(mult01, mult02)

    @classmethod
    def fupn(cls, x, n=1, nsum=100, nprod=10):
        """ Fourier series of atomic function \mathrm{fup}_n{(x)}

        :param x: real scalar or array
        :param n: integer scalar, n=1 by default,
        n>=0 for appropriate computation
        :param nsum:  nsum is an integer, nsum=100 by default,
        :param nprod:  nprod is an integer, nprod=10 by default,
        nprod>=5 for appropriate computation
        """
        x = np.atleast_1d(x)
        mlt = 2./(n+2)
        idx = np.linspace(1, nsum, nsum)
        coeff = cls.ft_fupn(mlt*np.pi*idx, n,  nprod)
        out = mlt*(.5 + np.sum(coeff*np.cos(mlt*np.pi *
                                            np.multiply.outer(x, idx)), axis=1))
        return np.where(np.abs(x) <= 1./mlt, out, .0)

    @classmethod
    def fupn_deriv(cls, x, n=1, nsum=100, nprod=10):
        """ Fourier series of atomic function \mathrm{fup}_n{(x)} 1st derivation

        :param x: real scalar or array
        :param n: integer scalar, n=1 by default,
        n>=0 for appropriate computation
        :param nsum:  nsum is an integer, nsum=100 by default
        :param nprod:  nprod is an integer, nprod=10 by default,
        nprod>=5 for appropriate computation
        """
        x = np.atleast_1d(x)
        mlt = 2./(n+2)
        idx = np.linspace(1, nsum, nsum)
        coeff = cls.ft_fupn(mlt*np.pi*idx, n,  nprod)
        out = -np.pi * mlt**2 * np.sum(idx*coeff*np.sin(mlt*np.pi *
                            np.multiply.outer(x, idx)), axis=1)
        return np.where(np.abs(x) <= 1./mlt, out, .0)

    @classmethod
    def ft_chan(cls, t, a=2, n=1, nprod=10):
        """ Fourier transform of atomic function \mathrm{ch}_{a,n}{(x)}

        :param t: real scalar or array
        :param a: real scalar, a=2 by default,
        a>1 for appropriate computation        
        :param n: integer scalar, n=1 by default,
        n>=1 for appropriate computation
        :param nprod: integer, nprod=10 by default, 
        nprod>=5 for appropriate computation
        """
        t = np.atleast_1d(t)
        p = np.power.outer(a, np.linspace(1, nprod, nprod))
        return np.prod(np.power(np.sinc(np.divide.outer(t, p)/np.pi), n), axis=1)

    @classmethod
    def chan(cls, x, a=2, n=1, nsum=100, nprod=10):
        """ Fourier series of atomic function \mathrm{ch}_{a,n}{(x)}

        :param x: real scalar or array
        :param a: real scalar, a=2 by default,
        a>1 for appropriate computation               
        :param n: integer scalar, n=1 by default,
        n>=1 for appropriate computation
        :param nsum:  nsum is an integer, nsum=100 by default,
        :param nprod:  nprod is an integer, nprod=10 by default,
        nprod>=5 for appropriate computation
        """
        mlt = (a-1)/n
        x = np.atleast_1d(x)
        idx = np.linspace(1, nsum, nsum)
        coeff = cls.ft_chan(mlt*np.pi*idx, a, n, nprod)
        out = mlt * \
            (.5 + np.sum(coeff*np.cos(np.pi*np.multiply.outer(mlt*x, idx)), axis=1))
        return np.where(np.abs(x) <= 1./mlt, out, .0)

    @classmethod
    def chan_deriv(cls, x, a=2, n=1, nsum=100, nprod=10):
        """ Fourier series of atomic function \mathrm{ch}_{a,n}{(x)} 1st derivation

        :param x: real scalar or array
        :param a: real scalar, a=2 by default,
        a>1 for appropriate computation     
        :param n: integer scalar, n=1 by default,
        n>=1 for appropriate computation
        :param nsum:  nsum is an integer, nsum=100 by default
        :param nprod:  nprod is an integer, nprod=10 by default,
        nprod>=5 for appropriate computation
        """
        mlt = (a-1)/n
        x = np.atleast_1d(x)
        x = np.where(np.abs(x) <= 1./mlt, x, 1./mlt)
        idx = np.linspace(1, nsum, nsum)
        coeff = cls.ft_chan(mlt*np.pi*idx, a, n, nprod)
        out = -np.pi * mlt**2 * np.sum(idx*coeff*np.sin(np.pi *
                            np.multiply.outer(mlt*x, idx)), axis=1)
        return np.where(np.abs(x) <= 1./mlt, out, .0)

    @classmethod
    def ft_fipan(cls, t, a=2, n=1, nprod=10):
        """ Fourier transform of atomic function \mathrm{fip}_{a,n}{(x)}

        :param t: real scalar or array
        :param a: real scalar, a=2 by default,
        a>1 for appropriate computation        
        :param n: integer scalar, n=1 by default,
        n>=0 for appropriate computation
        :param nprod: integer, nprod=10 by default, 
        nprod>=5 for appropriate computation
        """
        t = np.atleast_1d(t)
        p = np.power.outer(a, np.linspace(1, nprod, nprod))
        mult01 = np.power(np.sinc(0.5*t/np.pi), n)
        mult02 = np.prod(np.sinc(np.divide.outer(t, p)/np.pi), axis=1)
        return np.multiply(mult01, mult02)

    @classmethod
    def fipan(cls, x, a=2, n=1, nsum=100, nprod=10):
        """ Fourier series of atomic function \mathrm{fip}_{a,n}{(x)}

        :param x: real scalar or array
        :param a: real scalar, a=2 by default,
        a>1 for appropriate computation               
        :param n: integer scalar, n=1 by default,
        n>=0 for appropriate computation
        :param nsum:  nsum is an integer, nsum=100 by default,
        :param nprod:  nprod is an integer, nprod=10 by default,
        nprod>=5 for appropriate computation
        """
        l = n + 2./(a-1.)
        mlt = 2./l
        x = np.atleast_1d(x)
        idx = np.linspace(1, nsum, nsum)
        coeff = cls.ft_fipan(mlt*np.pi*idx, a, n,  nprod)
        out = mlt * \
            (.5 + np.sum(coeff*np.cos(np.pi*np.multiply.outer(mlt*x, idx)), axis=1))
        return np.where(np.abs(x) <= 1./mlt, out, .0)

    @classmethod
    def fipan_deriv(cls, x, a=2, n=1, nsum=100, nprod=10):
        """ Fourier series of atomic function \mathrm{fip}_{a,n}{(x)} 1st derivation

        :param x: real scalar or array
        :param a: real scalar, a=2 by default,
        a>1 for appropriate computation     
        :param n: integer scalar, n=1 by default,
        n>=0 for appropriate computation  
        :param nsum:  nsum is an integer, nsum=100 by default
        :param nprod:  nprod is an integer, nprod=10 by default,
        nprod>=5 for appropriate computation
        """
        l = n + 2./(a-1.)
        mlt = 2./l
        x = np.atleast_1d(x)
        x = np.where(np.abs(x) <= 1./mlt, x, 1./mlt)
        idx = np.linspace(1, nsum, nsum)
        coeff = cls.ft_fipan(mlt*np.pi*idx, a, n,  nprod)
        out = -np.pi * mlt**2 * np.sum(idx*coeff*np.sin(np.pi *
                            np.multiply.outer(mlt*x, idx)), axis=1)
        return np.where(np.abs(x) <= 1./mlt, out, .0)

    @classmethod
    def ft_fpmn(cls, t, m=2, n=1, nprod=10):
        """ Fourier transform of atomic function \mathrm{fp}_{m,n}{(x)}

        :param t: real scalar or array
        :param m: integer scalar, m=2 by default,
        m>=1 for appropriate computation        
        :param n: integer scalar, n=1 by default,
        n>=0 for appropriate computation
        :param nprod: integer, nprod=10 by default, 
        nprod>=5 for appropriate computation
        """
        t = np.atleast_1d(t)
        p = np.power.outer(2, np.linspace(1, nprod, nprod))
        mult01 = np.power(np.sinc(0.5*t/np.pi), n)
        return np.multiply(mult01, cls.ft_upm(t, m, nprod))

    @classmethod
    def fpmn(cls, x, m=2, n=1, nsum=100, nprod=10):
        """ Fourier series of atomic function \mathrm{fp}_{m,n}{(x)}

        :param x: real scalar or array
        :param m: integer scalar, m=2 by default,
        m>=1 for appropriate computation               
        :param n: integer scalar, n=1 by default,
        n>=0 for appropriate computation
        :param nsum:  nsum is an integer, nsum=100 by default,
        :param nprod:  nprod is an integer, nprod=10 by default,
        nprod>=5 for appropriate computation
        """
        mlt = 2./(n+2)
        x = np.atleast_1d(x)
        x = np.where(np.abs(x) <= 1./mlt, x, 1./mlt)
        idx = np.linspace(1, nsum, nsum)
        coeff = cls.ft_fpmn(mlt*np.pi*idx, m, n, nprod)
        out = mlt * \
            (.5 + np.sum(coeff*np.cos(np.pi*np.multiply.outer(mlt*x, idx)), axis=1))
        return np.where(np.abs(x) <= 1./mlt, out, .0)

    @classmethod
    def fpmn_deriv(cls, x, m=2, n=1, nsum=100, nprod=10):
        """ Fourier series of atomic function \mathrm{fp}_{m,n}{(x)} 1st derivation

        :param x: real scalar or array
        :param m: integer scalar, m=2 by default,
        m>=1 for appropriate computation        
        :param n: integer scalar, n=1 by default,
        n>=0 for appropriate computation
        :param nsum:  nsum is an integer, nsum=100 by default
        :param nprod:  nprod is an integer, nprod=10 by default,
        nprod>=5 for appropriate computation
        """
        mlt = 2./(n+2)
        x = np.atleast_1d(x)
        x = np.where(np.abs(x) <= 1./mlt, x, 1./mlt)
        idx = np.linspace(1, nsum, nsum)
        coeff = cls.ft_fpmn(mlt*np.pi*idx, m, n, nprod)
        out = -np.pi * mlt**2 * np.sum(idx*coeff*np.sin(np.pi *
                            np.multiply.outer(mlt*x, idx)), axis=1)
        return np.where(np.abs(x) <= 1./mlt, out, .0)

    # ── Exponential atomic functions ─────────────────────────────

    @staticmethod
    def _shc(z):
        """Hyperbolic sinc: sinh(z)/z, with shc(0)=1. Works for complex z."""
        z = np.asarray(z)
        needs_complex = np.iscomplexobj(z)
        out = np.ones_like(z, dtype=complex if needs_complex else float)
        mask = z != 0
        out[mask] = np.sinh(z[mask]) / z[mask]
        return out

    @classmethod
    def ft_eupa(cls, t, a=2.0, nprod=10):
        """ Fourier transform of exponential atomic function eup_a(x).

        Returns complex array (asymmetric function).

        :param t: real scalar or array
        :param a: real scalar, a>0, a!=1
        :param nprod: integer scalar, nprod>=5 for appropriate computation
        """
        if nprod < 1:
            raise Exception('nprod must be greater than 0')

        t = np.atleast_1d(np.asarray(t, dtype=float))
        lga2 = np.log(a) / 2.0
        coef = cls._shc(lga2)  # real scalar
        p = np.power.outer(2, np.linspace(1, nprod, nprod))  # 2^k
        # Complex argument: lga2 - i*t/2^k, shape (len(t), nprod)
        args = lga2 - 1j * np.divide.outer(t, p)
        factors = cls._shc(args) / coef
        return np.prod(factors, axis=1)

    @classmethod
    def eupa(cls, x, a=2.0, nsum=100, nprod=10):
        """ Fourier series of exponential atomic function eup_a(x).

        Uses generalised Fourier series (cos + sin) because the
        Fourier transform is complex-valued (asymmetric function).

        :param x: real scalar or array
        :param a: real scalar, a>0, a!=1
        :param nsum: integer scalar, nsum=100 by default
        :param nprod: integer scalar, nprod>=5 for appropriate computation
        """
        if nprod < 1:
            raise Exception('nprod must be greater than 0')
        if nsum < 1:
            raise Exception('nsum must be greater than 0')

        x = np.atleast_1d(x)
        idx = np.linspace(1, nsum, nsum)
        coeff = cls.ft_eupa(np.pi * idx, a, nprod)  # complex
        cos_terms = np.real(coeff) * np.cos(np.pi * np.multiply.outer(x, idx))
        sin_terms = np.imag(coeff) * np.sin(np.pi * np.multiply.outer(x, idx))
        out = 0.5 + np.sum(cos_terms - sin_terms, axis=1)
        return np.where(np.abs(x) <= 1.0, out, 0.0)

    @classmethod
    def eupa_deriv(cls, x, a=2.0, nsum=100, nprod=10):
        """ Fourier series of eup_a(x) 1st derivative.

        :param x: real scalar or array
        :param a: real scalar, a>0, a!=1
        :param nsum: integer scalar, nsum=100 by default
        :param nprod: integer scalar, nprod>=5 for appropriate computation
        """
        if nprod < 1:
            raise Exception('nprod must be greater than 0')
        if nsum < 1:
            raise Exception('nsum must be greater than 0')

        x = np.atleast_1d(x)
        idx = np.linspace(1, nsum, nsum)
        coeff = cls.ft_eupa(np.pi * idx, a, nprod)  # complex
        sin_terms = np.real(coeff) * np.sin(np.pi * np.multiply.outer(x, idx))
        cos_terms = np.imag(coeff) * np.cos(np.pi * np.multiply.outer(x, idx))
        out = -np.pi * np.sum(idx * (sin_terms + cos_terms), axis=1)
        return np.where(np.abs(x) <= 1.0, out, 0.0)

    @classmethod
    def ft_hupa(cls, t, a=2.0, nprod=10):
        """ Fourier transform of exponential atomic function hup_a(x).

        Complex-valued (asymmetric function): hup_a = eup_a * eup_a,
        so its Fourier transform equals (ft_eupa)^2.

        :param t: real scalar or array
        :param a: real scalar, a>0, a!=1
        :param nprod: integer scalar, nprod>=5 for appropriate computation
        """
        if nprod < 1:
            raise Exception('nprod must be greater than 0')

        t = np.atleast_1d(np.asarray(t, dtype=float))
        # hup_a = eup_a * eup_a  =>  FT is the square of the (complex) FT of eup_a.
        return cls.ft_eupa(t, a, nprod) ** 2

    @classmethod
    def hupa(cls, x, a=2.0, nsum=100, nprod=10):
        """ Fourier series of exponential atomic function hup_a(x).

        :param x: real scalar or array
        :param a: real scalar, a>0, a!=1
        :param nsum: integer scalar, nsum=100 by default
        :param nprod: integer scalar, nprod>=5 for appropriate computation
        """
        if nprod < 1:
            raise Exception('nprod must be greater than 0')
        if nsum < 1:
            raise Exception('nsum must be greater than 0')

        mlt = 0.5
        x = np.atleast_1d(x)
        idx = np.linspace(1, nsum, nsum)
        coeff = cls.ft_hupa(mlt * np.pi * idx, a, nprod)  # complex (asymmetric)
        ang = np.pi * np.multiply.outer(mlt * x, idx)
        cos_terms = np.real(coeff) * np.cos(ang)
        sin_terms = np.imag(coeff) * np.sin(ang)
        out = mlt * (0.5 + np.sum(cos_terms - sin_terms, axis=1))
        return np.where(np.abs(x) <= 2.0, out, 0.0)

    @classmethod
    def hupa_deriv(cls, x, a=2.0, nsum=100, nprod=10):
        """ Fourier series of hup_a(x) 1st derivative.

        :param x: real scalar or array
        :param a: real scalar, a>0, a!=1
        :param nsum: integer scalar, nsum=100 by default
        :param nprod: integer scalar, nprod>=5 for appropriate computation
        """
        if nprod < 1:
            raise Exception('nprod must be greater than 0')
        if nsum < 1:
            raise Exception('nsum must be greater than 0')

        mlt = 0.5
        x = np.atleast_1d(x)
        idx = np.linspace(1, nsum, nsum)
        coeff = cls.ft_hupa(mlt * np.pi * idx, a, nprod)  # complex (asymmetric)
        ang = np.pi * np.multiply.outer(mlt * x, idx)
        out = -np.pi * mlt ** 2 * np.sum(
            idx * (np.real(coeff) * np.sin(ang) + np.imag(coeff) * np.cos(ang)),
            axis=1)
        return np.where(np.abs(x) <= 2.0, out, 0.0)

    @classmethod
    def ft_tupa(cls, t, a=0.5, nprod=10):
        """ Fourier transform of trigonometric atomic function tup_a(x).

        Real-valued. Parameter a must not be integer.

        :param t: real scalar or array
        :param a: real scalar, a>0, a not integer
        :param nprod: integer scalar, nprod>=5 for appropriate computation
        """
        if nprod < 1:
            raise Exception('nprod must be greater than 0')

        t = np.atleast_1d(np.asarray(t, dtype=float))
        sinpa = np.sin(np.pi * a)
        pa = np.pi * a
        p = np.power.outer(2, np.linspace(1, nprod, nprod))
        t_scaled = np.divide.outer(t, p)  # shape (len(t), nprod)
        numer = np.sin(pa - t_scaled)
        denom = sinpa * (1 - t_scaled / pa)
        # Handle singularity at t_scaled = pi*a (limit = pi*a / sin(pi*a))
        singular = np.abs(denom) < 1e-15
        safe_denom = np.where(singular, 1.0, denom)
        result = np.where(singular, pa / sinpa, numer / safe_denom)
        return np.prod(result, axis=1)

    @classmethod
    def tupa(cls, x, a=0.5, nsum=100, nprod=10):
        """ Fourier series of trigonometric atomic function tup_a(x).

        tup_a is complex-valued (Hermitian-symmetric: f(-x) = conj(f(x)))
        because its Fourier transform is real but not even.

        Returns complex array. Use .real for Re[tup_a], .imag for Im[tup_a],
        np.abs() for |tup_a|.

        :param x: real scalar or array
        :param a: real scalar, a>0, a not integer
        :param nsum: integer scalar, nsum=100 by default
        :param nprod: integer scalar, nprod>=5 for appropriate computation
        """
        if nprod < 1:
            raise Exception('nprod must be greater than 0')
        if nsum < 1:
            raise Exception('nsum must be greater than 0')

        x = np.atleast_1d(x)
        idx = np.linspace(1, nsum, nsum)
        fp = cls.ft_tupa(np.pi * idx, a, nprod)   # F(+pi*k)
        fn = cls.ft_tupa(-np.pi * idx, a, nprod)   # F(-pi*k)
        cos_coeff = (fp + fn) / 2   # for Re part
        sin_coeff = (fp - fn) / 2   # for Im part
        phases = np.pi * np.multiply.outer(x, idx)
        re = 0.5 + np.sum(cos_coeff * np.cos(phases), axis=1)
        im = np.sum(sin_coeff * np.sin(phases), axis=1)
        out = re + 1j * im
        return np.where(np.abs(x) <= 1.0, out, 0.0 + 0j)

    @classmethod
    def tupa_deriv(cls, x, a=0.5, nsum=100, nprod=10):
        """ Fourier series of tup_a(x) 1st derivative.

        Returns complex array (derivative of complex-valued tup_a).

        :param x: real scalar or array
        :param a: real scalar, a>0, a not integer
        :param nsum: integer scalar, nsum=100 by default
        :param nprod: integer scalar, nprod>=5 for appropriate computation
        """
        if nprod < 1:
            raise Exception('nprod must be greater than 0')
        if nsum < 1:
            raise Exception('nsum must be greater than 0')

        x = np.atleast_1d(x)
        idx = np.linspace(1, nsum, nsum)
        fp = cls.ft_tupa(np.pi * idx, a, nprod)
        fn = cls.ft_tupa(-np.pi * idx, a, nprod)
        cos_coeff = (fp + fn) / 2
        sin_coeff = (fp - fn) / 2
        phases = np.pi * np.multiply.outer(x, idx)
        # d/dx Re = -pi * sum k * cos_coeff * sin(pi*k*x)
        dre = -np.pi * np.sum(idx * cos_coeff * np.sin(phases), axis=1)
        # d/dx Im = pi * sum k * sin_coeff * cos(pi*k*x)
        dim = np.pi * np.sum(idx * sin_coeff * np.cos(phases), axis=1)
        out = dre + 1j * dim
        return np.where(np.abs(x) <= 1.0, out, 0.0 + 0j)

    @classmethod
    def ft_scupa(cls, t, a=0.5, nprod=10):
        """ Fourier transform of trigonometric atomic function scup_a(x).

        Real-valued. scup_a = tup_a * tup_a. Parameter a must not be integer.

        :param t: real scalar or array
        :param a: real scalar, a>0, a not integer
        :param nprod: integer scalar, nprod>=5 for appropriate computation
        """
        if nprod < 1:
            raise Exception('nprod must be greater than 0')

        t = np.atleast_1d(np.asarray(t, dtype=float))
        cos2pa = np.cos(2 * np.pi * a)
        coef = 1 - cos2pa
        pa = np.pi * a
        pa2 = pa ** 2
        p = np.power.outer(2, np.linspace(1, nprod, nprod))
        t_scaled = np.divide.outer(t, p)  # shape (len(t), nprod)
        numer = np.cos(2 * t_scaled) - cos2pa
        denom = (1 - t_scaled ** 2 / pa2) * coef
        # Handle singularity at t_scaled^2 = pa2 (limit = pa/tan(pa))
        singular = np.abs(denom) < 1e-15
        safe_denom = np.where(singular, 1.0, denom)
        tanpa = np.tan(pa)
        limit_val = pa / tanpa if abs(tanpa) > 1e-15 else pa2
        result = np.where(singular, limit_val, numer / safe_denom)
        return np.prod(result, axis=1)

    @classmethod
    def scupa(cls, x, a=0.5, nsum=100, nprod=10):
        """ Fourier series of trigonometric atomic function scup_a(x).

        :param x: real scalar or array
        :param a: real scalar, a>0, a not integer
        :param nsum: integer scalar, nsum=100 by default
        :param nprod: integer scalar, nprod>=5 for appropriate computation
        """
        if nprod < 1:
            raise Exception('nprod must be greater than 0')
        if nsum < 1:
            raise Exception('nsum must be greater than 0')

        mlt = 0.5
        x = np.atleast_1d(x)
        idx = np.linspace(1, nsum, nsum)
        coeff = cls.ft_scupa(mlt * np.pi * idx, a, nprod)
        out = mlt * (0.5 + np.sum(
            coeff * np.cos(np.pi * np.multiply.outer(mlt * x, idx)), axis=1))
        return np.where(np.abs(x) <= 2.0, out, 0.0)

    @classmethod
    def scupa_deriv(cls, x, a=0.5, nsum=100, nprod=10):
        """ Fourier series of scup_a(x) 1st derivative.

        Note: carries the factor mlt**2 (mlt=0.5) from differentiating
        scup_a(x) = mlt*[1/2 + sum_n c_n cos(pi*mlt*n*x)] — one mlt from the
        outer scaling, one from the chain rule (same fix as ha_deriv). The
        previous version omitted mlt**2 and was too large by 1/mlt**2 = 4.
        Verified against finite differences (scripts/levicivita_af.py).

        :param x: real scalar or array
        :param a: real scalar, a>0, a not integer
        :param nsum: integer scalar, nsum=100 by default
        :param nprod: integer scalar, nprod>=5 for appropriate computation
        """
        if nprod < 1:
            raise Exception('nprod must be greater than 0')
        if nsum < 1:
            raise Exception('nsum must be greater than 0')

        mlt = 0.5
        x = np.atleast_1d(x)
        idx = np.linspace(1, nsum, nsum)
        coeff = cls.ft_scupa(mlt * np.pi * idx, a, nprod)
        out = -np.pi * mlt ** 2 * np.sum(
            idx * coeff * np.sin(np.pi * np.multiply.outer(mlt * x, idx)),
            axis=1)
        return np.where(np.abs(x) <= 2.0, out, 0.0)

    @classmethod
    def ft_gkh(cls, t, kappa=3.0, h=1.0, nprod=10):
        """ Fourier transform of trigonometric AF g_{kappa,h}(x).

        Uses the product form from the AF table:
            ft_gkh(t) = prod_{j>=1} a0 *
                        (cos(2*t*h*3^{-j}) - cos(2*kappa*h/3)) /
                        (kappa^2 - t^2*9^{1-j}),
        where a0 = kappa^2 / (1 - cos(2*kappa*h/3)).

        :param t: real scalar or array
        :param kappa: real scalar, kappa > 0
        :param h: real scalar, h > 0
        :param nprod: integer scalar, nprod>=5 for appropriate computation
        """
        if nprod < 1:
            raise Exception('nprod must be greater than 0')
        if kappa <= 0:
            raise Exception('kappa must be greater than 0')
        if h <= 0:
            raise Exception('h must be greater than 0')

        t = np.atleast_1d(np.asarray(t, dtype=float))
        arg0 = 2.0 * kappa * h / 3.0
        cos0 = np.cos(arg0)
        denom0 = 1.0 - cos0
        if abs(denom0) < 1e-15:
            raise Exception('invalid parameters: 1-cos(2*kappa*h/3) is too small')

        a0 = (kappa ** 2) / denom0
        # L'Hospital limit for removable singular points:
        # t = ±kappa*3^{j-1} where both numerator and denominator vanish.
        ratio_limit = (h * np.sin(arg0)) / (3.0 * kappa)

        out = np.ones_like(t, dtype=float)
        for j in range(1, nprod + 1):
            s3 = 3.0 ** (-j)
            c1 = np.cos(2.0 * t * h * s3) - cos0
            c2 = (kappa ** 2) - (t ** 2) * (9.0 ** (1 - j))
            singular = np.abs(c2) < 1e-14
            ratio = np.empty_like(t, dtype=float)
            ratio[~singular] = c1[~singular] / c2[~singular]
            ratio[singular] = ratio_limit
            out = out * (a0 * ratio)
        return out

    @classmethod
    def gkh(cls, x, kappa=3.0, h=1.0, nsum=100, nprod=10):
        """ Fourier series of trigonometric AF g_{kappa,h}(x).

        Support [-h, h]. Real-valued.

        :param x: real scalar or array
        :param kappa: real scalar, kappa > 0
        :param h: real scalar, h > 0
        :param nsum: integer scalar, nsum=100 by default
        :param nprod: integer scalar, nprod>=5 for appropriate computation
        """
        if nprod < 1:
            raise Exception('nprod must be greater than 0')
        if nsum < 1:
            raise Exception('nsum must be greater than 0')
        if kappa <= 0:
            raise Exception('kappa must be greater than 0')
        if h <= 0:
            raise Exception('h must be greater than 0')

        mlt = 1.0 / h
        x = np.atleast_1d(np.asarray(x, dtype=float))
        idx = np.linspace(1, nsum, nsum)
        coeff = cls.ft_gkh(mlt * np.pi * idx, kappa, h, nprod)
        out = mlt * (0.5 + np.sum(
            coeff * np.cos(np.pi * np.multiply.outer(mlt * x, idx)), axis=1))
        return np.where(np.abs(x) <= float(h), out, 0.0)

    @classmethod
    def gkh_deriv(cls, x, kappa=3.0, h=1.0, nsum=100, nprod=10):
        """ Fourier series of g_{kappa,h}(x) 1st derivative.

        Real-valued. Support [-h, h].

        :param x: real scalar or array
        :param kappa: real scalar, kappa > 0
        :param h: real scalar, h > 0
        :param nsum: integer scalar, nsum=100 by default
        :param nprod: integer scalar, nprod>=5 for appropriate computation
        """
        if nprod < 1:
            raise Exception('nprod must be greater than 0')
        if nsum < 1:
            raise Exception('nsum must be greater than 0')
        if kappa <= 0:
            raise Exception('kappa must be greater than 0')
        if h <= 0:
            raise Exception('h must be greater than 0')

        mlt = 1.0 / h
        x = np.atleast_1d(np.asarray(x, dtype=float))
        idx = np.linspace(1, nsum, nsum)
        coeff = cls.ft_gkh(mlt * np.pi * idx, kappa, h, nprod)
        out = -mlt**2 * np.pi * np.sum(
            idx * coeff * np.sin(np.pi * np.multiply.outer(mlt * x, idx)),
            axis=1)
        return np.where(np.abs(x) <= float(h), out, 0.0)

    # ── Composite atomic functions ftr_{N-1} and fsc_{N-1} ──────

    @classmethod
    def ft_ftr(cls, t, N=2, nprod=10):
        """ Fourier transform of composite atomic function ftr_{N-1}(x).

        ftr_{N-1} = up * tup_{1/N} * tup_{2/N} * ... * tup_{(N-1)/N}.
        FT is the product: ft_up(t) · prod_{n=1}^{N-1} ft_tupa(t, n/N).

        Real-valued but NOT even for N>=2 (since ft_tupa is not even).
        For N=1 reduces to ft_up(t).

        :param t: real scalar or array
        :param N: integer >= 1
        :param nprod: integer scalar, nprod>=5 for appropriate computation
        """
        if nprod < 1:
            raise Exception('nprod must be greater than 0')
        if N < 1:
            raise Exception('N must be >= 1')

        t = np.atleast_1d(np.asarray(t, dtype=float))
        result = cls.ft_up(t, nprod)
        for n in range(1, N):
            a = n / N
            result = result * cls.ft_tupa(t, a, nprod)
        return result

    @classmethod
    def ftr(cls, x, N=2, nsum=100, nprod=10):
        """ Fourier series of composite atomic function ftr_{N-1}(x).

        ftr_{N-1} is complex-valued (Hermitian-symmetric: f(-x) = conj(f(x)))
        because its Fourier transform is real but not even.

        Returns complex array. Support [-N, N].
        For N=1 reduces to up(x) (real).

        :param x: real scalar or array
        :param N: integer >= 1
        :param nsum: integer scalar, nsum=100 by default
        :param nprod: integer scalar, nprod>=5 for appropriate computation
        """
        if nprod < 1:
            raise Exception('nprod must be greater than 0')
        if nsum < 1:
            raise Exception('nsum must be greater than 0')
        if N < 1:
            raise Exception('N must be >= 1')

        mlt = 1.0 / N
        x = np.atleast_1d(x)
        idx = np.linspace(1, nsum, nsum)
        fp = cls.ft_ftr(mlt * np.pi * idx, N, nprod)   # F(+mlt*pi*k)
        fn = cls.ft_ftr(-mlt * np.pi * idx, N, nprod)   # F(-mlt*pi*k)
        cos_coeff = (fp + fn) / 2
        sin_coeff = (fp - fn) / 2
        phases = np.pi * np.multiply.outer(mlt * x, idx)
        re = mlt * (0.5 + np.sum(cos_coeff * np.cos(phases), axis=1))
        im = mlt * np.sum(sin_coeff * np.sin(phases), axis=1)
        out = re + 1j * im
        return np.where(np.abs(x) <= float(N), out, 0.0 + 0j)

    @classmethod
    def ftr_deriv(cls, x, N=2, nsum=100, nprod=10):
        """ Fourier series of ftr_{N-1}(x) 1st derivative.

        Returns complex array (derivative of complex-valued ftr_{N-1}).
        Support [-N, N].

        :param x: real scalar or array
        :param N: integer >= 1
        :param nsum: integer scalar, nsum=100 by default
        :param nprod: integer scalar, nprod>=5 for appropriate computation
        """
        if nprod < 1:
            raise Exception('nprod must be greater than 0')
        if nsum < 1:
            raise Exception('nsum must be greater than 0')
        if N < 1:
            raise Exception('N must be >= 1')

        mlt = 1.0 / N
        x = np.atleast_1d(x)
        idx = np.linspace(1, nsum, nsum)
        fp = cls.ft_ftr(mlt * np.pi * idx, N, nprod)
        fn = cls.ft_ftr(-mlt * np.pi * idx, N, nprod)
        cos_coeff = (fp + fn) / 2
        sin_coeff = (fp - fn) / 2
        phases = np.pi * np.multiply.outer(mlt * x, idx)
        dre = -mlt**2 * np.pi * np.sum(
            idx * cos_coeff * np.sin(phases), axis=1)
        dim = mlt**2 * np.pi * np.sum(
            idx * sin_coeff * np.cos(phases), axis=1)
        out = dre + 1j * dim
        return np.where(np.abs(x) <= float(N), out, 0.0 + 0j)

    @classmethod
    def ft_fsc(cls, t, N=2, nprod=10):
        """ Fourier transform of composite atomic function fsc_{N-1}(x).

        fsc_{N-1} = up * scup_{1/N} * scup_{2/N} * ... * scup_{(N-1)/N}.
        FT is the product: ft_up(t) · prod_{n=1}^{N-1} ft_scupa(t, n/N).

        Real-valued and even. For N=1 reduces to ft_up(t).

        :param t: real scalar or array
        :param N: integer >= 1
        :param nprod: integer scalar, nprod>=5 for appropriate computation
        """
        if nprod < 1:
            raise Exception('nprod must be greater than 0')
        if N < 1:
            raise Exception('N must be >= 1')

        t = np.atleast_1d(np.asarray(t, dtype=float))
        result = cls.ft_up(t, nprod)
        for n in range(1, N):
            a = n / N
            result = result * cls.ft_scupa(t, a, nprod)
        return result

    @classmethod
    def fsc(cls, x, N=2, nsum=100, nprod=10):
        """ Fourier series of composite atomic function fsc_{N-1}(x).

        fsc_{N-1} is real-valued and even.
        Support [-(2N-1), 2N-1]. For N=1 reduces to up(x).

        :param x: real scalar or array
        :param N: integer >= 1
        :param nsum: integer scalar, nsum=100 by default
        :param nprod: integer scalar, nprod>=5 for appropriate computation
        """
        if nprod < 1:
            raise Exception('nprod must be greater than 0')
        if nsum < 1:
            raise Exception('nsum must be greater than 0')
        if N < 1:
            raise Exception('N must be >= 1')

        half_supp = 2 * N - 1
        mlt = 1.0 / half_supp
        x = np.atleast_1d(x)
        idx = np.linspace(1, nsum, nsum)
        coeff = cls.ft_fsc(mlt * np.pi * idx, N, nprod)
        out = mlt * (0.5 + np.sum(
            coeff * np.cos(np.pi * np.multiply.outer(mlt * x, idx)), axis=1))
        return np.where(np.abs(x) <= float(half_supp), out, 0.0)

    @classmethod
    def fsc_deriv(cls, x, N=2, nsum=100, nprod=10):
        """ Fourier series of fsc_{N-1}(x) 1st derivative.

        Real-valued. Support [-(2N-1), 2N-1].

        :param x: real scalar or array
        :param N: integer >= 1
        :param nsum: integer scalar, nsum=100 by default
        :param nprod: integer scalar, nprod>=5 for appropriate computation
        """
        if nprod < 1:
            raise Exception('nprod must be greater than 0')
        if nsum < 1:
            raise Exception('nsum must be greater than 0')
        if N < 1:
            raise Exception('N must be >= 1')

        half_supp = 2 * N - 1
        mlt = 1.0 / half_supp
        x = np.atleast_1d(x)
        idx = np.linspace(1, nsum, nsum)
        coeff = cls.ft_fsc(mlt * np.pi * idx, N, nprod)
        out = -mlt**2 * np.pi * np.sum(
            idx * coeff * np.sin(np.pi * np.multiply.outer(mlt * x, idx)),
            axis=1)
        return np.where(np.abs(x) <= float(half_supp), out, 0.0)
