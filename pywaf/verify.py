"""Verification module for atomic functions.

Provides three independent methods to verify correctness of AF computations:

1. Complex-step derivative:  f'(x) = Im(f(x + i*h)) / h
   — Machine-precision derivative without subtraction cancellation.

2. FDE integration:  f(x+d) - f(x-d) = int_{x-d}^{x+d} rhs(f,s) ds
   — Verifies the FDE by integrating both sides (Gauss-Legendre quadrature).

3. Normalization, boundary, kernel-vs-iterative checks.

Reference: af_cheb.html (d:/myStack/afs/stack/html/)
"""

import numpy as np
from .kernel import AtomicKernel as AK
from . import iterative as IT


# ── Gauss-Legendre 16-point quadrature ────────────────────────

_gl_n = 16
_GL_X, _GL_W = np.polynomial.legendre.leggauss(_gl_n)


def _gl_integrate(fn, a, b):
    """Gauss-Legendre quadrature of fn over [a, b]."""
    mid = (a + b) / 2
    hh = (b - a) / 2
    values = np.asarray([fn(mid + hh * xi) for xi in _GL_X])
    if values.ndim != 1 or values.shape[0] != _gl_n:
        raise ValueError('integrand must return one scalar per quadrature node')
    return hh * np.dot(_GL_W, values)


def _s(f, x):
    """Call f(x) and return scalar. Works for both scalar and array-returning f."""
    r = f(np.atleast_1d(np.asarray(x, dtype=float)))
    r = np.asarray(r)
    if r.size != 1:
        raise ValueError('verification function must return one value per scalar input')
    return float(r.reshape(-1)[0])


# ── Complex-step derivative ───────────────────────────────────

def complex_step_deriv(f, x, h=1e-20):
    """Compute f'(x) via complex step: Im(f(x + i*h)) / h.

    Requires f to accept complex arguments.
    Returns real array of derivative values.
    """
    x = np.atleast_1d(np.asarray(x, dtype=float))
    z = x + 1j * h
    return np.imag(f(z)) / h


# ── FDE verification (1st order) ──────────────────────────────

def verify_fde_order1(f, rhs_fn, support, n_test=200, delta=1e-4):
    """Verify 1st-order FDE: y'(x) = rhs(f, x) via integration.

    LHS = f(x+d) - f(x-d)
    RHS = integral of rhs(f, s) from x-d to x+d
    """
    left, right = support
    L = right - left
    margin = L * 0.06
    x_test = np.linspace(left + margin, right - margin, n_test)
    errors = np.zeros(n_test)

    for i, x in enumerate(x_test):
        lhs = _s(f, x + delta) - _s(f, x - delta)
        rhs_val = _gl_integrate(lambda s: rhs_fn(f, s), x - delta, x + delta)
        errors[i] = abs(lhs - rhs_val)

    return np.max(errors), errors, x_test


def verify_fde_order2(f, rhs_fn, kappa_sq, support, n_test=200, delta=5e-3):
    """Verify 2nd-order FDE: y''(x) + k²y(x) = rhs(f, x).

    f(x+d) - 2f(x) + f(x-d) = int_0^d (d-s)[rhs_total(f,x+s) + rhs_total(f,x-s)] ds
    where rhs_total = rhs - k²f (i.e. y'' = rhs_total).
    """
    left, right = support
    L = right - left
    margin = L * 0.06
    x_test = np.linspace(left + margin, right - margin, n_test)
    errors = np.zeros(n_test)

    for i, x in enumerate(x_test):
        lhs = _s(f, x + delta) - 2 * _s(f, x) + _s(f, x - delta)

        def full_rhs(s, _x=x):
            return (delta - s) * (
                (rhs_fn(f, _x + s) - kappa_sq * _s(f, _x + s)) +
                (rhs_fn(f, _x - s) - kappa_sq * _s(f, _x - s)))

        rhs_val = _gl_integrate(full_rhs, 0, delta)
        errors[i] = abs(lhs - rhs_val)

    return np.max(errors), errors, x_test


# ── Normalization check ───────────────────────────────────────

def verify_normalization(f, support, n_pts=2000):
    """Check that integral of f over support ≈ 1."""
    left, right = support
    x = np.linspace(left, right, n_pts)
    y = f(x)
    integral = np.trapezoid(y, x)
    return abs(integral - 1.0), integral


# ── Boundary check ────────────────────────────────────────────

def verify_boundary(f, support):
    """Check that f(left) ≈ 0 and f(right) ≈ 0."""
    left, right = support
    fl = abs(_s(f, left))
    fr = abs(_s(f, right))
    return max(fl, fr), fl, fr


# ── Kernel vs Iterative ──────────────────────────────────────

def verify_kernel_vs_iter(kernel_fn, iter_fn, support, n_pts=500):
    """Compare kernel (Fourier) and iterative computations."""
    left, right = support
    x = np.linspace(left + 0.05 * (right - left),
                    right - 0.05 * (right - left), n_pts)
    y_kernel = kernel_fn(x)
    y_iter, _ = iter_fn(x)
    diff = np.max(np.abs(y_kernel - y_iter))
    return diff, y_kernel, y_iter


# ── Complex-step FDE verification ─────────────────────────────

def verify_fde_complex_step(f, rhs_fn, support, n_test=200, h=1e-20):
    """Verify 1st-order FDE using complex-step derivative.

    Compares Im(f(x+ih))/h with rhs(f, x).
    """
    left, right = support
    L = right - left
    margin = L * 0.06
    x_test = np.linspace(left + margin, right - margin, n_test)
    errors = np.zeros(n_test)

    for i, x in enumerate(x_test):
        deriv = np.imag(f(np.atleast_1d(x + 1j * h)))[0] / h
        rhs_val = rhs_fn(f, x)
        errors[i] = abs(deriv - rhs_val)

    return np.max(errors), errors, x_test


# ── RHS definitions for each AF family ───────────────────────

def _rhs_up(f, x):
    return 2 * (_s(f, 2 * x + 1) - _s(f, 2 * x - 1))


def _rhs_upm(f, x, m=2):
    s = 0.0
    for k in range(1, m + 1):
        s += _s(f, 2*m*x + 2*m - 2*k + 1) - _s(f, 2*m*x - (2*k - 1))
    return 2 * s


def _rhs_ha(f, x, a=3):
    c = a ** 2 / 2
    return c * (_s(f, a*x + 1) - _s(f, a*x - 1))


def _rhs_eupa(f, x, a=2.0):
    w = np.log(a)
    shw2 = np.sinh(w / 2)
    ac = w * np.exp(-w / 2) / shw2
    bc = ac * np.exp(w)
    return w * _s(f, x) + ac * _s(f, 2*x + 1) - bc * _s(f, 2*x - 1)


def _rhs_gkh(f, x, kappa=3.0, h=1.0):
    arg = 2 * kappa * h / 3
    cos_arg = np.cos(arg)
    a_c = 1.5 * kappa ** 2 / (1 - cos_arg)
    b_c = 2 * a_c * cos_arg
    return a_c * _s(f, 3*x + 2*h) - b_c * _s(f, 3*x) + a_c * _s(f, 3*x - 2*h)


def _rhs_la(f, x):
    return _s(f, 2*x + np.pi) + _s(f, 2*x - np.pi)


# ── Master verification function ──────────────────────────────

def verify_all(verbose=True):
    """Run all verification checks on implemented AF families.

    Returns dict of results.
    """
    results = {}

    def _log(msg):
        if verbose:
            print(msg)

    _log("=" * 60)
    _log("PyWAF Verification Suite")
    _log("=" * 60)

    families = [
        {
            'name': 'up',
            'kernel': lambda x: AK.up(x),
            'iter': lambda x: IT.up(x),
            'support': (-1, 1),
            'rhs': _rhs_up,
            'order': 1,
        },
        {
            'name': 'upm(m=2)',
            'kernel': lambda x: AK.upm(x, m=2),
            'iter': lambda x: IT.upm(x, m=2),
            'support': (-1, 1),
            'rhs': lambda f, x: _rhs_upm(f, x, m=2),
            'order': 1,
        },
        {
            'name': 'ha(a=3)',
            'kernel': lambda x: AK.ha(x, a=3),
            'iter': lambda x: IT.ha(x, a=3),
            'support': (-0.5, 0.5),
            'rhs': lambda f, x: _rhs_ha(f, x, a=3),
            'order': 1,
        },
        {
            'name': 'fupn(n=1)',
            'kernel': lambda x: AK.fupn(x, n=1),
            'iter': lambda x: IT.fupn(x, n=1),
            'support': (-1.5, 1.5),
            'order': 1,
        },
        {
            'name': 'eupa(a=2)',
            'kernel': lambda x: AK.eupa(x, a=2.0),
            'iter': lambda x: IT.eupa(x, a=2.0),
            'support': (-1, 1),
            'rhs': _rhs_eupa,
            'order': 1,
        },
        {
            'name': 'hupa(a=2)',
            'kernel': lambda x: AK.hupa(x, a=2.0),
            'iter': lambda x: IT.hupa(x, a=2.0),
            'support': (-2, 2),
            'order': None,
        },
        {
            'name': 'tupa(a=.5)',
            'kernel': lambda x: AK.tupa(x, a=0.5).real,
            'iter': None,
            'support': (-1, 1),
            'order': None,
        },
        {
            'name': 'scupa(a=.5)',
            'kernel': lambda x: AK.scupa(x, a=0.5),
            'iter': lambda x: IT.scupa(x, a=0.5),
            'support': (-2, 2),
            'order': None,
        },
        {
            'name': 'ftr(N=2)',
            'kernel': lambda x: AK.ftr(x, N=2).real,
            'iter': None,
            'support': (-2, 2),
            'order': None,
        },
        {
            'name': 'ftr(N=3)',
            'kernel': lambda x: AK.ftr(x, N=3).real,
            'iter': None,
            'support': (-3, 3),
            'order': None,
        },
        {
            'name': 'fsc(N=2)',
            'kernel': lambda x: AK.fsc(x, N=2),
            'iter': None,
            'support': (-3, 3),
            'order': None,
        },
        {
            'name': 'fsc(N=3)',
            'kernel': lambda x: AK.fsc(x, N=3),
            'iter': None,
            'support': (-5, 5),
            'order': None,
        },
    ]

    for fam in families:
        name = fam['name']
        _log(f"\n--- {name} ---")
        f_kernel = fam['kernel']
        supp = fam['support']

        # Normalization
        norm_err, norm_val = verify_normalization(f_kernel, supp)
        _log(f"  Norm:     |int-1| = {norm_err:.2e}  (int={norm_val:.10f})")

        # Boundary
        bnd_err, bl, br = verify_boundary(f_kernel, supp)
        _log(f"  Boundary: max={bnd_err:.2e}  f(L)={bl:.2e} f(R)={br:.2e}")

        # FDE integration
        fde_err = float('nan')
        if fam.get('rhs') and fam['order'] == 1:
            fde_err, _, _ = verify_fde_order1(f_kernel, fam['rhs'], supp)
            _log(f"  FDE(int): max = {fde_err:.2e}")

        # Kernel vs Iterative
        ki_err = float('nan')
        if fam.get('iter'):
            ki_err, _, _ = verify_kernel_vs_iter(f_kernel, fam['iter'], supp)
            _log(f"  K vs I:   max = {ki_err:.2e}")

        results[name] = {'norm': norm_err, 'bnd': bnd_err,
                         'fde': fde_err, 'ki': ki_err}

    # ── Iterative-only families ──
    _log("\n--- g_{k,h}(x, k=3, h=1) [iterative only] ---")
    from scipy.interpolate import CubicSpline
    grid = np.linspace(-1, 1, 8193)
    gkh_values, _ = IT.gkh(grid, kappa=3.0, h=1.0)
    gkh_spline = CubicSpline(grid, gkh_values, extrapolate=False)
    f_gkh_fn = lambda x: np.nan_to_num(gkh_spline(x))
    norm_err, norm_val = verify_normalization(f_gkh_fn, (-1, 1))
    bnd_err, bl, br = verify_boundary(f_gkh_fn, (-1, 1))
    fde_err, _, _ = verify_fde_order2(
        f_gkh_fn, lambda f, x: _rhs_gkh(f, x, kappa=3.0, h=1.0),
        9.0, (-1, 1))
    _log(f"  Norm:     |int-1| = {norm_err:.2e}  (int={norm_val:.10f})")
    _log(f"  Boundary: max={bnd_err:.2e}")
    _log(f"  FDE(int): max = {fde_err:.2e}")
    results['gkh'] = {'norm': norm_err, 'bnd': bnd_err, 'fde': fde_err}

    _log("\n--- la(x) [iterative only] ---")
    grid = np.linspace(-np.pi, np.pi, 8193)
    la_values, _ = IT.la_func(grid)
    la_spline = CubicSpline(grid, la_values, extrapolate=False)
    f_la_fn = lambda x: np.nan_to_num(la_spline(x))
    norm_err, norm_val = verify_normalization(f_la_fn, (-np.pi, np.pi))
    bnd_err, bl, br = verify_boundary(f_la_fn, (-np.pi, np.pi))
    fde_err, _, _ = verify_fde_order2(
        f_la_fn, _rhs_la, 1.0, (-np.pi, np.pi))
    _log(f"  Norm:     |int-1| = {norm_err:.2e}  (int={norm_val:.10f})")
    _log(f"  Boundary: max={bnd_err:.2e}")
    _log(f"  FDE(int): max = {fde_err:.2e}")
    results['la'] = {'norm': norm_err, 'bnd': bnd_err, 'fde': fde_err}

    # ── Summary ──
    _log("\n" + "=" * 60)
    _log(f"{'Family':<14} {'Norm':>10} {'Boundary':>10} {'FDE':>10} {'K vs I':>10}")
    _log("-" * 60)
    for name, r in results.items():
        norm = f"{r.get('norm', float('nan')):.1e}"
        bnd = f"{r.get('bnd', float('nan')):.1e}"
        fde_v = r.get('fde', float('nan'))
        fde = f"{fde_v:.1e}" if not np.isnan(fde_v) else "---"
        ki_v = r.get('ki', float('nan'))
        ki = f"{ki_v:.1e}" if not np.isnan(ki_v) else "---"
        _log(f"{name:<14} {norm:>10} {bnd:>10} {fde:>10} {ki:>10}")
    _log("=" * 60)

    return results
