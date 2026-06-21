# -*- coding: utf-8 -*-
"""Унифицированный ортогональный вейвлет Кравченко (GenWavelet).

Один класс вместо отдельных кейсов: образующая АФ F(x) (координатная) → окно
по книжной схеме (Юрин, формула 3.78) → масштабирующий спектр → QMF-фильтр.

    χ(ω) = (1/A) Σ_{q=-r}^{r} F( a·ω − q/s ),   φ̂(ω) = √|χ(ω)|,
    H(ω) = Σ_l φ̂(2(ω−2πl)),   h_n = (1/√2π) ∫_{-π}^{π} H(ω) cos(nω) dω.

Меняется только (F, a, r, s, A). Фильтр считается составной квадратурой
Гаусса–Лежандра (самодостаточно, без внешних зависимостей).

Покрывает семейства книги: up (§3.2.1), fup_N (§3.2.2), Ξ_n (§3.2.3),
g_{k,h}/g_k (§3.2.4), up_m (§3.2.5), π_m (§3.2.6), а также обобщённое
семейство y_{r,s} (Кузниченко) с последовательностью дилатаций.
"""
import numpy as np
from .kernel import AtomicKernel as AK

PI = np.pi
_sinc = lambda z: np.sinc(z / PI)               # sinc(z)=sin z/z

# Параметры окна (a,r) для fup_N (книга, табл. 3.6); N=16 a исправлено.
_FUPN_AR = {2: (0.75, 4), 3: (0.73333, 5), 4: (0.72222, 6), 5: (0.71428, 7),
            6: (0.70833, 8), 7: (0.70833, 9), 8: (0.67857, 9), 16: (0.6304, 14)}


def _gauss_composite(a, b, npan, ng):
    """Узлы/веса составной квадратуры Гаусса–Лежандра на [a,b]."""
    x, w = np.polynomial.legendre.leggauss(ng)
    edges = np.linspace(a, b, npan + 1)
    nodes, wts = [], []
    for i in range(npan):
        mid = 0.5 * (edges[i] + edges[i + 1])
        half = 0.5 * (edges[i + 1] - edges[i])
        nodes.append(mid + half * x)
        wts.append(half * w)
    return np.concatenate(nodes), np.concatenate(wts)


def _M_pi(m):
    """Маска π_m — робастная 2-членная sinc-форма (книга 3.37 свёрнута)."""
    def M(u):
        c = np.cos(u)
        num = m * _sinc(2 * m * u) + 2 * (m - 1) * _sinc(2 * (m - 1) * u)
        near = np.abs(c) < 1e-7
        ul = np.where(near, u, 1.0)
        lim = ((-1.0) ** m * (2 * m - 4)) / (2 * (3 * m - 2) * ul * np.sin(ul))
        return np.where(near, lim, num / ((3 * m - 2) * c))
    return M


def _M_yseq(m_seq):
    """FT-произведение y_r (Кузниченко): ∏_k sinc²(m_k t/m_{r,k})/sinc(t/m_{r,k})."""
    def F(t, K=26):
        out = np.ones_like(t)
        m_rk = 1.0
        for i in range(K):
            m_k = m_seq[i] if i < len(m_seq) else m_seq[-1]
            m_rk *= 2 * m_k
            s = t / m_rk
            out = out * _sinc(m_k * s) ** 2 / _sinc(s)
        return out
    return F


def _M_gkh(omega, b, h):
    """FT-произведение g_{k,h} (Коновалов): ∏_k sinc(ω0-s)sinc(ω0+s)/sinc²(ω0)."""
    def F(t, K=40):
        out = np.ones_like(t)
        for k in range(1, K + 1):
            s = h * t / b ** k
            out = out * _sinc(omega - s) * _sinc(omega + s) / _sinc(omega) ** 2
        return out
    return F


def _M_gk_book(k):
    """FT g_k (книга, §3.1, форм. 3.24): косинус-маска, дилатация 3, носитель [-1,1].
    ĝ_k(ω)=∏_{j≥0} M(ω/3^j), M(u)=k²[cos(2u/3)-cos(2k/3)]/[(1-cos(2k/3))(k²-u²)].
    Тождество cos A-cos B=-2 sin·sin ⇒ это sinc-пара Коновалова (ω0=k/3, b=3)."""
    C = np.cos(2 * k / 3.0)

    def F(t, K=30):
        out = np.ones_like(t)
        for j in range(K):
            u = t / 3.0 ** j
            near = np.abs(k ** 2 - u ** 2) < 1e-7      # устранимая особенность u=±k
            ul = np.where(near, k - 1e-4, u)
            out = out * (k ** 2 * (np.cos(2 * ul / 3.0) - C) /
                         ((1 - C) * (k ** 2 - ul ** 2)))
        return out
    return F


def _ift_compact(ft_func, radius=1.0, nx=1600, T=220.0, nt=26000):
    """Координатная АФ (носитель [-radius,radius]) как ОПФ вещественного чётного
    спектра ft_func(t). Возвращает интерполятор (0 вне носителя)."""
    t = np.linspace(-T, T, nt)
    Fw = np.asarray(ft_func(t)).ravel()
    dt = t[1] - t[0]
    xg = np.linspace(-radius * 1.02, radius * 1.02, nx)
    vals = (np.cos(np.outer(xg, t)) @ Fw) * dt / (2 * PI)
    vals = np.where(np.abs(xg) <= radius, vals, 0.0)
    return lambda x: np.interp(x, xg, vals, left=0.0, right=0.0)


class GenWavelet:
    """Унифицированный вейвлет Кравченко: F(x) + окно (a,r,s,A)."""

    def __init__(self, F, a, r, s=1, A=1.0, name='gen'):
        self.F, self.a, self.r, self.s, self.A, self.name = F, a, r, s, A, name

    def chi(self, w):
        w = np.atleast_1d(np.asarray(w, dtype=float))
        acc = np.zeros_like(w)
        for q in range(-self.r, self.r + 1):
            acc = acc + np.asarray(self.F(self.a * w - q / self.s)).ravel()
        return acc / self.A

    def phi_f(self, w):
        return np.sqrt(np.abs(self.chi(w)))

    def H(self, w):
        return sum(self.phi_f(2 * (w - 2 * PI * l)) for l in (-1, 0, 1))

    def filter(self, nmax, npan=500, ng=18):
        nodes, wts = _gauss_composite(-PI, PI, npan, ng)
        Hv = self.H(nodes)
        return np.array([float(np.sum(wts * Hv * np.cos(n * nodes)) /
                               (np.sqrt(2) * PI)) for n in range(nmax + 1)])

    # ── пресеты ──────────────────────────────────────────────────
    @classmethod
    def up(cls):
        return cls(lambda x: AK.up(x), 3 / (2 * PI), 1, 1, 1.0, 'up')

    @classmethod
    def upm(cls, m):
        return cls(lambda x: AK.upm(x, m), 3 / (2 * PI), 1, 1, 1.0, 'upm(%d)' % m)

    @classmethod
    def fupn(cls, N):
        a_w, r = _FUPN_AR[N]
        scale = (a_w / PI) * ((N + 2) / 2.0 + r)
        return cls(lambda x: AK.fupn(x, N), scale, r, 1, 1.0, 'fupn(%d)' % N)

    @classmethod
    def xin(cls, n, s=4, r=10):
        a = 3 * (r + s) / (4 * PI * s)
        return cls(lambda x: AK.xin(x, n), a, r, s, float(s), 'xin(%d)' % n)

    @classmethod
    def pim(cls, m):
        F = _ift_compact(lambda t: _prod_mask(_M_pi(m), t, 2 * m))
        a = 3 * (2 * m - 1) / (2 * PI * m)
        return cls(F, a, 3 * m - 2, m, float(m), 'pim(%d)' % m)

    @classmethod
    def yrs(cls, m_seq, variant='up'):
        """Обобщённое семейство Кузниченко y_{r,s}: последовательность дилатаций
        m_seq и операторный вариант (коэффициент ФДУ).

        variant='up' (коэф. a=2): m_seq=[1]→up, [m]→up_m, переменная→смешанно-
            масштабные гибриды. Окно 3 члена, 3/2π.
        variant='pi' (коэф. a=2m²/(3m-2)): π_m — ВТОРАЯ ветвь y_{r,s} (DissKuzn:
            Π_m=y_r при m_i≡m с модифицированным коэффициентом). Требует
            постоянной m_seq=[m]; диспетчеризуется на pim(m).
        """
        if variant == 'pi':
            if len(set(m_seq)) != 1:
                raise ValueError('variant="pi" (π_m) требует постоянной m_seq=[m]')
            return cls.pim(m_seq[0])
        F = _ift_compact(_M_yseq(m_seq))
        return cls(F, 3 / (2 * PI), 1, 1, 1.0, 'yrs(%s)' % m_seq)

    @classmethod
    def gk(cls, k, s=4, r=10):
        """§3.2.4 вейвлет Кравченко g_k (тригонометрический, косинус-маска книги).
        Образующая g_k(t) координатно (ОПФ), окно как у Ξ_n (s=4, r=10)."""
        F = _ift_compact(_M_gk_book(k))
        a = 3 * (r + s) / (4 * PI * s)
        return cls(F, a, r, s, float(s), 'gk(%d)' % k)

    @classmethod
    def gkh(cls, omega, b, h, r=10, s=4):
        """Тригонометрический вейвлет g_{k,h} (Коновалов, sinc-пара). Носитель 2h/(b-1).
        Окно как у Ξ_n/g_k (s=4, r=10, a=3(r+s)/4πs)."""
        rad = 2 * abs(h) / (b - 1)
        F = _ift_compact(_M_gkh(omega, b, h), radius=rad)
        a = 3 * (r + s) / (4 * PI * s)
        return cls(F, a, r, s, float(s), 'gkh(%.3f,%g,%g)' % (omega, b, h))


def _prod_mask(M, t, dilate, K=24):
    out = np.ones_like(t)
    for k in range(1, K + 1):
        out = out * M(t / dilate ** k)
    return out
