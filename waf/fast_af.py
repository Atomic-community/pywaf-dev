# -*- coding: utf-8 -*-
"""Быстрый вычислитель атомарных функций (нс/точку) от их ФДУ.

Сборка (один раз): сплайновый каскад высокого порядка (Симпсон + кубическая
eval_psi) строит σ_n ≈ AF на равномерной сетке из её функционально-
дифференциального уравнения  y^(order)(x) = R[y](x). Хранение: коэффициенты
кубического сплайна. Вычисление: равномерная сетка ⇒ индекс ячейки за O(1) +
Хорнер (numba). Это «правильное» представление АФ (сплайновое) — отсюда и
точность, и наносекундная скорость (локальный полином вместо суммы cos/итераций).

Зависимости: numpy + scipy (сборка); numba опционально (ускорение вычисления).
"""
import numpy as np

try:
    from scipy.interpolate import CubicSpline
    from scipy.integrate import cumulative_simpson
    _HAVE_SCIPY = True
except Exception:                                        # pragma: no cover
    _HAVE_SCIPY = False

try:
    from numba import njit
    HAVE_NUMBA = True
except Exception:                                        # pragma: no cover
    HAVE_NUMBA = False

    def njit(*a, **k):
        return (a[0] if a and callable(a[0]) else (lambda f: f))


@njit(cache=True, fastmath=True)
def _eval_cs(x, x0, h, n, C, out):
    for j in range(x.shape[0]):
        u = (x[j] - x0) / h
        idx = int(np.floor(u))
        if idx < 0 or idx >= n - 1:
            out[j] = 0.0
        else:
            dx = x[j] - (x0 + idx * h)
            out[j] = ((C[0, idx] * dx + C[1, idx]) * dx + C[2, idx]) * dx + C[3, idx]
    return out


@njit(cache=True, fastmath=True)
def _eval_cs_d(x, x0, h, n, C, out):
    for j in range(x.shape[0]):
        u = (x[j] - x0) / h
        idx = int(np.floor(u))
        if idx < 0 or idx >= n - 1:
            out[j] = 0.0
        else:
            dx = x[j] - (x0 + idx * h)
            out[j] = (3.0 * C[0, idx] * dx + 2.0 * C[1, idx]) * dx + C[2, idx]
    return out


def _cascade_order(rhs_fn, order, n_iter, n_grid, support):
    """σ_n на равномерной сетке: каскад (Симпсон×order + кубическая eval_psi)."""
    if not _HAVE_SCIPY:
        raise ImportError("FastAF требует scipy (CubicSpline, cumulative_simpson)")
    left, right = support
    x = np.linspace(left, right, n_grid)
    s = np.where((x > left) & (x < right), 1.0 / (right - left), 0.0)
    for _ in range(n_iter):
        cs = CubicSpline(x, s, extrapolate=False)
        ev = lambda z: np.nan_to_num(cs(z))
        cur = np.asarray(rhs_fn(ev, x), dtype=float)
        for _o in range(order):
            cur = cumulative_simpson(cur, x=x, initial=0.0)
        integ = np.trapezoid(cur, x)
        s = cur / integ if abs(integ) > 1e-14 else cur
    return x, s


class FastAF:
    """Образующая АФ из ФДУ: O(1)-индексация + Хорнер, ~нс/точку.

    Пример:
        F = FastAF.from_rhs(*FastAF.fde_upm(3))
        y = F(np.linspace(-1, 1, 1000))
    """

    def __init__(self, x, vals, support):
        cs = CubicSpline(x, vals)
        self.left, self.right = support
        self.x0, self.h, self.n = float(x[0]), float(x[1] - x[0]), len(x)
        self.C = np.ascontiguousarray(cs.c)              # (4, n-1)

    def __call__(self, x):
        x = np.ascontiguousarray(np.asarray(x, dtype=float).ravel())
        if HAVE_NUMBA:
            out = np.empty_like(x)
            return _eval_cs(x, self.x0, self.h, self.n, self.C, out)
        u = (x - self.x0) / self.h
        idx = np.clip(np.floor(u).astype(np.intp), 0, self.n - 2)
        dx = x - (self.x0 + idx * self.h)
        y = ((self.C[0, idx] * dx + self.C[1, idx]) * dx + self.C[2, idx]) * dx + self.C[3, idx]
        return np.where((u >= 0) & (u < self.n - 1), y, 0.0)

    def deriv(self, x):
        """Производная АФ (для Ритца/Галёркина): тот же кубик, продифференцирован."""
        x = np.ascontiguousarray(np.asarray(x, dtype=float).ravel())
        if HAVE_NUMBA:
            out = np.empty_like(x)
            return _eval_cs_d(x, self.x0, self.h, self.n, self.C, out)
        u = (x - self.x0) / self.h
        idx = np.clip(np.floor(u).astype(np.intp), 0, self.n - 2)
        dx = x - (self.x0 + idx * self.h)
        y = (3.0 * self.C[0, idx] * dx + 2.0 * self.C[1, idx]) * dx + self.C[2, idx]
        return np.where((u >= 0) & (u < self.n - 1), y, 0.0)

    @classmethod
    def from_rhs(cls, rhs_fn, order, support, n_iter=10, n_grid=16385):
        x, s = _cascade_order(rhs_fn, order, n_iter, n_grid, support)
        return cls(x, s, support)

    # ── ФДУ книжных семейств: (rhs_fn, order, support) ─────────────
    @staticmethod
    def fde_up():
        return (lambda ev, x: 2.0 * (ev(2 * x + 1) - ev(2 * x - 1))), 1, (-1.0, 1.0)

    @staticmethod
    def fde_upm(m):
        a = 2.0 * m

        def R(ev, x):
            out = np.zeros_like(x)
            for k in range(1, m + 1):
                out += ev(a * x + (2 * m - 2 * k + 1))
            for k in range(1, m + 1):
                out -= ev(a * x - (2 * k - 1))
            return 2.0 * out
        return R, 1, (-1.0, 1.0)

    @staticmethod
    def fde_ha(a):
        a = float(a)
        R = lambda ev, x: (a * a / 2.0) * (ev(a * x + 1) - ev(a * x - 1))
        return R, 1, (-1.0 / (a - 1), 1.0 / (a - 1))

    @staticmethod
    def fde_fupn(N):
        poly = np.array([1.0, -1.0])
        for _ in range(N + 1):
            poly = np.convolve(poly, [1.0, 1.0])
        d = len(poly) - 1
        terms = [(2.0, d / 2.0 - k, float(poly[k])) for k in range(d + 1) if abs(poly[k]) > 1e-15]

        def R(ev, x):
            out = np.zeros_like(x)
            for ak, bk, ck in terms:
                out += ck * ev(ak * x + bk)
            return out
        return R, 1, (-(N + 2) / 2.0, (N + 2) / 2.0)

    @staticmethod
    def fde_chan(a, n):
        from math import comb
        coef = (a ** (n + 1)) / (2.0 ** n)
        cc = [(((-1) ** k) * comb(n, k), float(n - 2 * k)) for k in range(n + 1)]

        def R(ev, x):
            out = np.zeros_like(x)
            for ck, sh in cc:
                out += ck * ev(a * x + sh)
            return coef * out
        return R, n, (-n / (a - 1.0), n / (a - 1.0))

    @staticmethod
    def fde_pim(m):
        a = 2.0 * m * m / (3.0 * m - 2.0)
        am = 2.0 * m

        def R(ev, x):
            out = ev(am * x + (2 * m - 1))
            for k in range(2, 2 * m):
                out += ((-1.0) ** k) * ev(am * x + (2 * m - 2 * k + 1))
            out -= ev(am * x - (2 * m - 1))
            return (a / 2.0) * out
        return R, 1, (-1.0, 1.0)
