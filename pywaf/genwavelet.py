# -*- coding: utf-8 -*-
"""Унифицированный ортогональный вейвлет Кравченко (GenWavelet).

Один класс вместо отдельных кейсов: образующая АФ F(x) (координатная) → окно
по книжной схеме (Юрин, формула 3.78) → масштабирующий спектр → QMF-фильтр.

    χ(ω) = (1/A) Σ_{q=-r}^{r} F( a·ω − q/s ),   φ̂(ω) = √|χ(ω)|,
    H(ω) = Σ_l φ̂(2(ω−2πl)),   h_n = (1/√2π) ∫_{-π}^{π} H(ω) cos(nω) dω.

Меняется только (F, a, r, s, A). Фильтр считается составной квадратурой
Гаусса–Лежандра.

Покрывает семейства книги: up (§3.2.1), fup_N (§3.2.2), Ξ_n (§3.2.3),
g_{k,h}/g_k (§3.2.4), up_m (§3.2.5), π_m (§3.2.6), а также обобщённое
семейство y_{r,s} (Кузниченко) с последовательностью дилатаций.
"""
import numpy as np
from ._quadrature import gauss_legendre_grid
from .kernel import AtomicKernel as AK

pi = np.pi
_sinc = lambda z: np.sinc(z / pi)               # sinc(z)=sin z/z

# Параметры окна (a,r) для fup_N (книга, табл. 3.6); N=16 a исправлено.
from .wavelet import _fupn_ar


def _M_ch(n):
    """Маска ch_{a,n} (произведение): sinc(s)^n. → up/h_a/ch/Ξ/fup/fip."""
    return lambda s: _sinc(s) ** n


def _M_upm(m):
    """Маска up_m (отношение): sinc²(ms)/sinc(s). → up_m/fp."""
    return lambda s: _sinc(m * s) ** 2 / _sinc(s)


def _M_pi(m):
    """Spectral mask of pi_m, shared with the polynomial subkernel."""
    from .polynomial import pi_mask
    return pi_mask(m)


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


def _M_gk(k):
    """Per-level маска g_k для from_spec (∏_{k≥1} mask(ω/3^k)), дилатация 3.
    Рекурсия (3.24): ĝ_k(ω)=M_gk(ω)ĝ_k(ω/3), M_gk(ω)=k²[cos(2ω/3)-cos(2k/3)]/
    [(1-cos(2k/3))(k²-ω²)] ⇒ для ∏ с k=1 нужна mask(s)=M_gk(3s):
       mask(s)=k²[cos(2s)-cos(2k/3)]/[(1-cos(2k/3))(k²-9s²)], особ. s=±k/3 устранима.
    Тождество cos A-cos B=-2 sin·sin ⇒ sinc-пара Коновалова (ω0=k/3, b=3)."""
    C = np.cos(2 * k / 3.0)

    def M(s):
        near = np.abs(k ** 2 - 9 * s ** 2) < 1e-7
        sl = np.where(near, k / 3.0 - 1e-4, s)
        return k ** 2 * (np.cos(2 * sl) - C) / ((1 - C) * (k ** 2 - 9 * sl ** 2))
    return M


def _ift_compact(ft_func, radius=1.0, nx=4000, T=400.0, nt=60000):
    """Координатная АФ (носитель [-radius,radius]) как ОПФ вещественного чётного
    спектра ft_func(t). КУБИЧЕСКАЯ интерполяция + высокое разрешение ОПФ → точность
    на уровне родной АФ (~1e-7); чанки по x от перерасхода памяти."""
    t = np.linspace(-T, T, nt)
    Fw = np.asarray(ft_func(t)).ravel()
    dt = t[1] - t[0]
    xg = np.linspace(-radius * 1.02, radius * 1.02, nx)
    vals = np.empty(nx)
    chunk = 400                                          # |x|-блоки: матрица chunk×nt
    for i in range(0, nx, chunk):
        xb = xg[i:i + chunk]
        vals[i:i + chunk] = (np.cos(np.outer(xb, t)) @ Fw) * dt / (2 * pi)
    vals = np.where(np.abs(xg) <= radius, vals, 0.0)
    try:
        from scipy.interpolate import interp1d
        f = interp1d(xg, vals, kind='cubic', bounds_error=False, fill_value=0.0)
        return lambda x: np.asarray(f(x))
    except Exception:                                    # без scipy — частая линейная
        return lambda x: np.interp(x, xg, vals, left=0.0, right=0.0)


class GenWavelet:
    """Унифицированный вейвлет Кравченко: F(x) + окно (a,r,s,A).

    support задаёт радиус носителя F относительно нуля. По умолчанию
    берётся радиус из границ left/right образующей или 1.
    """

    def __init__(self, F, a, r, s=1, A=1.0, name='gen', *, support=None):
        if support is None:
            support = max(abs(getattr(F, 'left', -1)), abs(getattr(F, 'right', 1)))
        if not np.isfinite(support) or support <= 0:
            raise ValueError('support must be a positive finite radius')
        if not np.isfinite(a) or a == 0 or not np.isfinite(s) or s == 0:
            raise ValueError('a and s must be finite and nonzero')
        self.F, self.a, self.r, self.s, self.A, self.name = F, a, r, s, A, name
        self.support = support

    def chi(self, w):
        w = np.atleast_1d(np.asarray(w, dtype=float))
        acc = np.zeros_like(w)
        for q in range(-self.r, self.r + 1):
            acc = acc + np.asarray(self.F(self.a * w - q / self.s)).reshape(w.shape)
        return acc / self.A

    def phi_f(self, w):
        return np.sqrt(np.abs(self.chi(w)))

    def H(self, w):
        w = np.atleast_1d(np.asarray(w, dtype=float))
        outside = np.abs(w) > pi
        w = np.where(outside, (w + pi) % (2 * pi) - pi, w)
        # For |w| <= pi, a shifted term can contribute only if
        # 2 * (2*pi*abs(shift) - pi) <= the radius of phi_f.
        radius = (self.support + self.r / abs(self.s)) / abs(self.a)
        max_shift = max(1, int((radius / 2 + pi) // (2 * pi)))
        return sum(self.phi_f(2 * (w - 2 * pi * shift))
                   for shift in range(-max_shift, max_shift + 1))

    def filter(self, nmax, npan=500, ng=18):
        edges = np.linspace(-pi, pi, npan + 1)
        nodes, wts = gauss_legendre_grid(edges, ng)
        Hv = self.H(nodes)
        return np.array([float(np.sum(wts * Hv * np.cos(n * nodes)) /
                               (np.sqrt(2) * pi)) for n in range(nmax + 1)])

    # ── ОБОБЩЁННЫЙ вход: маска + значения → любое семейство ──────
    @classmethod
    def from_spec(cls, mask, dilation, a, r, s=1, A=1.0, p=0, support=1.0,
                  name='spec'):
        """ЕДИНАЯ точка построения. Подаёшь спектральную маску M(s), дилатацию,
        порядок B-сплайна p и параметры окна (a,r,s,A) — получаешь вейвлет.

        Образующая: F = ОПФ от  sinc^p(ω/2) · ∏_{k≥1} M(ω/dilation^k),
        затем χ(ω)=(1/A)Σ_{q=-r}^{r} F(a·ω − q/s), φ̂=√|χ|.

        ЛЮБОЕ книжное семейство = конкретный набор (маска, дилатация, p, окно):
          up   = from_spec(M_ch(1),  2,   3/2π,           1,  1, 1)
          Ξ_n  = from_spec(M_ch(n),  n+1, 3(r+s)/4πs,     10, 4, 4)
          up_m = from_spec(M_upm(m), 2m,  3/2π,           1,  1, 1)
          π_m  = from_spec(M_pi(m),  2m,  3(2m-1)/2πm,  3m-2, m, m)
          g_k  = from_spec(M_gk(k),  3,   3(r+s)/4πs,     10, 4, 4)
        """
        def ft(t, K=28):
            out = _sinc(t / 2) ** p
            for k in range(1, K + 1):
                out = out * mask(t / dilation ** k)
            return out
        F = _ift_compact(ft, radius=support)
        return cls(F, a, r, s, A, name, support=support)

    @classmethod
    def from_fde(cls, fde_spec, a, r, s=1, A=1.0, name='fde',
                 n_iter=10, n_grid=16385):
        """Образующую строит БЫСТРЫЙ сплайновый каскад от ФДУ (FastAF, ~нс/точку),
        а не ОПФ спектральной маски. Предпочтительно для фрактальных up_m/π_m
        (Фурье там медленный). fde_spec=(rhs_fn, order, support) — см. FastAF.fde_*."""
        from .fast_af import FastAF
        from .fde import FDESpec
        if isinstance(fde_spec, FDESpec):
            F = FastAF.from_fde(fde_spec, normalize='area', n_iter=n_iter, n_grid=n_grid)
        else:
            rhs_fn, order, support = fde_spec
            F = FastAF.from_rhs(rhs_fn, order, support, n_iter=n_iter, n_grid=n_grid)
        return cls(F, a, r, s, A, name)

    # ── пресеты: на маске (машинная точность фильтра); from_fde — опция ──
    @classmethod
    def up(cls):
        return cls.from_spec(_M_ch(1), 2, 3 / (2 * pi), 1, name='up')

    @classmethod
    def from_up(cls) -> 'GenWavelet':
        """Construct a GenWavelet with the atomic function up as its generator."""
        return cls.up()

    @classmethod
    def upm(cls, m):
        return cls.from_spec(_M_upm(m), 2 * m, 3 / (2 * pi), 1, name='upm(%d)' % m)

    @classmethod
    def fupn(cls, N):
        a_w, r = _fupn_ar[N]
        scale = (a_w / pi) * ((N + 2) / 2.0 + r)
        return cls.from_spec(_M_ch(1), 2, scale, r, p=N, support=(N + 2) / 2.0,
                             name='fupn(%d)' % N)

    @classmethod
    def xin(cls, n, s=4, r=10):
        a = 3 * (r + s) / (4 * pi * s)
        return cls.from_spec(_M_ch(n), n + 1, a, r, s, float(s), name='xin(%d)' % n)

    @classmethod
    def pim(cls, m):
        a = 3 * (2 * m - 1) / (2 * pi * m)
        return cls.from_spec(_M_pi(m), 2 * m, a, 3 * m - 2, m, float(m),
                             name='pim(%d)' % m)

    @classmethod
    def gk(cls, k, s=4, r=10):
        a = 3 * (r + s) / (4 * pi * s)
        return cls.from_spec(_M_gk(k), 3, a, r, s, float(s), name='gk(%d)' % k)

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
        return cls(F, 3 / (2 * pi), 1, 1, 1.0, 'yrs(%s)' % m_seq)

    @classmethod
    def gkh(cls, omega, b, h, r=10, s=4):
        """Тригонометрический вейвлет g_{k,h} (Коновалов, sinc-пара). Носитель 2h/(b-1)."""
        mask = lambda u: (_sinc(omega - h * u) * _sinc(omega + h * u)
                          / _sinc(omega) ** 2)
        a = 3 * (r + s) / (4 * pi * s)
        return cls.from_spec(mask, b, a, r, s, float(s),
                             support=2 * abs(h) / (b - 1),
                             name='gkh(%.3f,%g,%g)' % (omega, b, h))


def _prod_mask(M, t, dilate, K=24):
    out = np.ones_like(t)
    for k in range(1, K + 1):
        out = out * M(t / dilate ** k)
    return out
