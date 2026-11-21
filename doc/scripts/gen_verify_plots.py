"""Generate residual plots for all AF families."""
import sys, os
sys.path.insert(0, 'd:/myStack/afs/pywaf-1.0.0')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.integrate import quad
from math import comb
from pywaf.kernel import AtomicKernel as AK

matplotlib.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm'})
FLOOR = 1e-16
log10e = lambda e: np.log10(np.maximum(e, FLOOR))
_idx = np.arange(1, 101, dtype=float)

os.chdir('d:/myStack/afs/pywaf-1.0.0/doc')


def make_plot(xs, eps_fd, eps_cs, eps_int, fname):
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    v_fd  = log10e(eps_fd)
    v_cs  = log10e(eps_cs)
    v_int = log10e(eps_int)
    ax.plot(xs, v_cs,  color='#e67e22', ls='-',  lw=1.2, label='CS')
    ax.plot(xs, v_int, color='#c0392b', ls='-',  lw=1.5, label='ИТ')
    ax.plot(xs, v_fd,  color='#2c3e50', ls='--', lw=1,   label='КР', zorder=3)
    ax.set_xlabel(r'$x$')
    ax.set_ylabel(r'$\lg|\varepsilon|$')
    all_vals = np.concatenate([v_fd, v_cs, v_int])
    ymin_data = np.nanmin(all_vals)
    ymax_data = np.nanmax(all_vals)
    ax.set_ylim(ymin_data - 0.5, ymax_data + 0.5)
    ax.legend(fontsize=8, loc='center left', ncol=1,
              bbox_to_anchor=(1.01, 0.5), bbox_transform=ax.transAxes)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(fname, bbox_inches='tight')
    plt.close()
    print(f"  {fname}: KR={eps_fd.max():.1e}  CS={eps_cs.max():.1e}  IT={eps_int.max():.1e}")
    # save .dat for TikZ
    dat = fname.replace('.pdf', '.dat')
    np.savetxt(dat, np.column_stack([xs, v_cs, v_int, v_fd]),
               header='x lg_cs lg_it lg_kr', comments='# ')


def verify1(f_s, f_c, rhs_s, xlims, h_fd=1e-7, h_cs=1e-20, delta=1e-4, N=200):
    """Three-method verification for a 1st-order FDE."""
    lo, hi = xlims
    xs = np.linspace(lo, hi, N)
    eps_fd = np.empty(N); eps_cs = np.empty(N); eps_int = np.empty(N)
    for i, x in enumerate(xs):
        rv = rhs_s(x)
        eps_fd[i]  = abs((f_s(x+h_fd) - f_s(x-h_fd)) / (2*h_fd) - rv)
        eps_cs[i]  = abs(f_c(x + 1j*h_cs).imag / h_cs - rv)
        lhs = f_s(x+delta) - f_s(x-delta)
        Ig, _ = quad(rhs_s, x-delta, x+delta, limit=32)
        eps_int[i] = abs(lhs - Ig)
    return xs, eps_fd, eps_cs, eps_int


def verify2(f_s, f_c, rhs_s, xlims, h_fd=1e-4, h_cs=1e-10, delta=5e-3, N=200):
    """Three-method verification for a 2nd-order FDE."""
    lo, hi = xlims
    xs = np.linspace(lo, hi, N)
    eps_fd = np.empty(N); eps_cs = np.empty(N); eps_int = np.empty(N)
    for i, x in enumerate(xs):
        rv = rhs_s(x)
        eps_fd[i]  = abs((f_s(x+h_fd) - 2*f_s(x) + f_s(x-h_fd)) / h_fd**2 - rv)
        # 2nd-order CS: f''(x) ≈ 2*(Re[f(x+ih)] - f(x)) / h^2
        eps_cs[i]  = abs(2*(f_c(x + 1j*h_cs).real - f_s(x)) / h_cs**2 - rv)
        lhs = f_s(x+delta) - 2*f_s(x) + f_s(x-delta)
        Ig, _ = quad(lambda s: (delta-s)*(rhs_s(x+s)+rhs_s(x-s)), 0, delta, limit=32)
        eps_int[i] = abs(lhs - Ig)
    return xs, eps_fd, eps_cs, eps_int


# ── §3.3  up(x) ──────────────────────────────────────────────────────────────
print("3.3 up(x)...")
_ft_up = np.array(AK.ft_up(np.pi * _idx)).flatten()

def up_s(x):
    if abs(x) > 1.0: return 0.0
    return float(0.5 + np.sum(_ft_up * np.cos(np.pi * _idx * x)))

def up_c(z):
    return complex(0.5 + np.sum(_ft_up * np.cos(np.pi * _idx * z)))

def rhs_up(x):
    return 2*(up_s(2*x+1) - up_s(2*x-1))

xs, efd, ecs, eit = verify1(up_s, up_c, rhs_up, (-0.85, 0.85))
make_plot(xs, efd, ecs, eit, 'verify_up.pdf')


# ── §3.4  up_m(x), m=2 ───────────────────────────────────────────────────────
print("3.4 up_m(x), m=2...")
m = 2
_ft_upm = np.array(AK.ft_upm(np.pi * _idx, m=m)).flatten()

def upm_s(x):
    if abs(x) > 1.0: return 0.0
    return float(0.5 + np.sum(_ft_upm * np.cos(np.pi * _idx * x)))

def upm_c(z):
    return complex(0.5 + np.sum(_ft_upm * np.cos(np.pi * _idx * z)))

def rhs_upm(x):
    return 2*sum(upm_s(2*m*x + 2*m - 2*k + 1) - upm_s(2*m*x - 2*k + 1)
                 for k in range(1, m+1))

xs, efd, ecs, eit = verify1(upm_s, upm_c, rhs_upm, (-0.85, 0.85))
make_plot(xs, efd, ecs, eit, 'verify_upm.pdf')


# ── §3.5  h_a(x), a=2 ────────────────────────────────────────────────────────
print("3.5 h_a(x), a=2...")
a_ha = 2; mlt_ha = a_ha - 1
L_ha = 1.0 / mlt_ha
_ft_ha = np.array(AK.ft_ha(mlt_ha * np.pi * _idx, a=a_ha)).flatten()

def ha_s(x):
    if abs(x) > L_ha: return 0.0
    return mlt_ha * float(0.5 + np.sum(_ft_ha * np.cos(np.pi * mlt_ha * _idx * x)))

def ha_c(z):
    return mlt_ha * complex(0.5 + np.sum(_ft_ha * np.cos(np.pi * mlt_ha * _idx * z)))

def rhs_ha(x):
    return (a_ha**2 / 2) * (ha_s(a_ha*x + 1) - ha_s(a_ha*x - 1))

xs, efd, ecs, eit = verify1(ha_s, ha_c, rhs_ha, (-0.82*L_ha, 0.82*L_ha))
make_plot(xs, efd, ecs, eit, 'verify_ha.pdf')


# ── §3.6  xi_n(x), n=1 ───────────────────────────────────────────────────────
print("3.6 xi_n(x), n=1...")
n_xi = 1
_ft_xi = np.array(AK.ft_xin(np.pi * _idx, n=n_xi)).flatten()

def xin_s(x):
    if abs(x) > 1.0: return 0.0
    return float(0.5 + np.sum(_ft_xi * np.cos(np.pi * _idx * x)))

def xin_c(z):
    return complex(0.5 + np.sum(_ft_xi * np.cos(np.pi * _idx * z)))

def rhs_xin(x):
    c = ((n_xi+1)**(n_xi+1)) / (2**n_xi)
    return c * sum(comb(n_xi, k)*(-1)**k * xin_s((n_xi+1)*x + n_xi - 2*k)
                   for k in range(n_xi+1))

xs, efd, ecs, eit = verify1(xin_s, xin_c, rhs_xin, (-0.85, 0.85))
make_plot(xs, efd, ecs, eit, 'verify_xin.pdf')


# ── §3.11  eup_a(x), a=2 ─────────────────────────────────────────────────────
# eup_a FDE: y'/ln(a) - y = 2*[y(2x+1) - a*y(2x-1)]/(a-1)
# (factor 2 confirmed numerically)
print("3.11 eup_a(x), a=2...")
a_eu = 2.0; lga_eu = np.log(a_eu)
_ft_eu = np.array(AK.ft_eupa(np.pi * _idx, a=a_eu)).flatten()   # complex

def eupa_s(x):
    if abs(x) > 1.0: return 0.0
    ph = np.pi * _idx * x
    return float(0.5 + np.sum(_ft_eu.real*np.cos(ph) - _ft_eu.imag*np.sin(ph)))

def eupa_c(z):
    ph = np.pi * _idx * z
    return complex(0.5 + np.sum(_ft_eu.real*np.cos(ph) - _ft_eu.imag*np.sin(ph)))

# RHS: y'= ln(a)*y + 2*ln(a)/(a-1)*[y(2x+1)-a*y(2x-1)]
def rhs_eupa(x):
    return lga_eu*eupa_s(x) + 2*lga_eu/(a_eu-1)*(eupa_s(2*x+1) - a_eu*eupa_s(2*x-1))

xs, efd, ecs, eit = verify1(eupa_s, eupa_c, rhs_eupa, (-0.85, 0.85))
make_plot(xs, efd, ecs, eit, 'verify_eupa.pdf')


# ── §3.12  hup_a(x), a=2 ─────────────────────────────────────────────────────
# hup_a = eup_a * eup_a; use Fourier derivative as reference and compare
# three numerical methods against it (derivative accuracy check)
print("3.12 hup_a(x), a=2...")
a_hu = 2.0; om_hu = np.log(a_hu)
L_hu = 2.0; mlt_hu = 0.5
_ft_hu = np.array(AK.ft_hupa(mlt_hu * np.pi * _idx, a=a_hu)).flatten()

def hupa_s(x):
    if abs(x) > L_hu: return 0.0
    return mlt_hu * float(0.5 + np.sum(_ft_hu * np.cos(np.pi * mlt_hu * _idx * x)))

def hupa_d(x):
    """Exact derivative from Fourier series."""
    if abs(x) > L_hu: return 0.0
    return -np.pi * mlt_hu**2 * float(
        np.sum(_idx * _ft_hu * np.sin(np.pi * mlt_hu * _idx * x)))

def hupa_c(z):
    return mlt_hu * complex(0.5 + np.sum(_ft_hu * np.cos(np.pi * mlt_hu * _idx * z)))

# Use Fourier derivative as "exact" reference; show accuracy of KR, CS, IT
# vs this reference (derivative estimation accuracy, not FDE residual)
xs2 = np.linspace(-0.80*L_hu, 0.80*L_hu, 200)
eps_fd2 = np.empty(200); eps_cs2 = np.empty(200); eps_it2 = np.empty(200)
h_fd2, h_cs2, delta2 = 1e-7, 1e-20, 1e-4
for i, x in enumerate(xs2):
    dref = hupa_d(x)
    eps_fd2[i] = abs((hupa_s(x+h_fd2)-hupa_s(x-h_fd2))/(2*h_fd2) - dref)
    eps_cs2[i] = abs(hupa_c(x+1j*h_cs2).imag/h_cs2 - dref)
    lhs = hupa_s(x+delta2) - hupa_s(x-delta2)
    Ig, _ = quad(hupa_d, x-delta2, x+delta2, limit=32)
    eps_it2[i] = abs(lhs - Ig)
make_plot(xs2, eps_fd2, eps_cs2, eps_it2, 'verify_hupa.pdf')


# ── §3.13  tup_a(x), a=0.5  — точность вычисления производной ───────────────
# tup_a комплекснозначная; Re-часть нечётная по x, Im-часть чётная.
# Используем Фурье-производную Re[tup_a] как эталон.
print("3.13 tup_a(x), a=0.5 (Re-part derivative accuracy)...")
a_tu = 0.5
_fp_tu = np.array(AK.ft_tupa( np.pi*_idx, a=a_tu)).flatten()
_fn_tu = np.array(AK.ft_tupa(-np.pi*_idx, a=a_tu)).flatten()
_cc_tu = (_fp_tu + _fn_tu) / 2   # cos coeff (Re part)

def retup_s(x):
    if abs(x) > 1.0: return 0.0
    return float(0.5 + np.sum(_cc_tu * np.cos(np.pi * _idx * x)))

def retup_d(x):
    """Точная производная Re[tup_a] из ряда Фурье."""
    if abs(x) > 1.0: return 0.0
    return float(-np.pi * np.sum(_idx * _cc_tu * np.sin(np.pi * _idx * x)))

def retup_c(z):
    return complex(0.5 + np.sum(_cc_tu * np.cos(np.pi * _idx * z)))

xs_tu = np.linspace(-0.85, 0.85, 200)
e_fd_tu = np.empty(200); e_cs_tu = np.empty(200); e_it_tu = np.empty(200)
h_fd_tu, h_cs_tu, d_tu = 1e-7, 1e-20, 1e-4
for i, x in enumerate(xs_tu):
    dref = retup_d(x)
    e_fd_tu[i] = abs((retup_s(x+h_fd_tu)-retup_s(x-h_fd_tu))/(2*h_fd_tu) - dref)
    e_cs_tu[i] = abs(retup_c(x+1j*h_cs_tu).imag/h_cs_tu - dref)
    lhs = retup_s(x+d_tu) - retup_s(x-d_tu)
    Ig, _ = quad(retup_d, x-d_tu, x+d_tu, limit=32)
    e_it_tu[i] = abs(lhs - Ig)
make_plot(xs_tu, e_fd_tu, e_cs_tu, e_it_tu, 'verify_tupa.pdf')


# ── §3.14  scup_a(x), a=0.5  — точность вычисления 2-й производной ──────────
# scup_a вещественная симметричная; сравниваем три метода вычисления y'' с Фурье-эталоном.
print("3.14 scup_a(x), a=0.5 (2nd derivative accuracy)...")
a_sc = 0.5
L_sc = 2.0; mlt_sc = 0.5
_ft_sc = np.array(AK.ft_scupa(mlt_sc * np.pi * _idx, a=a_sc)).flatten().real

def scupa_s(x):
    if abs(x) > L_sc: return 0.0
    return mlt_sc * float(0.5 + np.sum(_ft_sc * np.cos(np.pi * mlt_sc * _idx * x)))

def scupa_d2(x):
    """Точная 2-я производная из ряда Фурье.
    f(x)=mlt*sum ft*cos(pi*mlt*k*x)  =>  f''=-pi^2*mlt^3*sum(k^2*ft*cos(...))"""
    if abs(x) > L_sc: return 0.0
    return -(np.pi**2 * mlt_sc**3) * float(
        np.sum(_idx**2 * _ft_sc * np.cos(np.pi * mlt_sc * _idx * x)))

def scupa_c(z):
    return mlt_sc * complex(0.5 + np.sum(_ft_sc * np.cos(np.pi * mlt_sc * _idx * z)))

xs_sc = np.linspace(-0.82*L_sc, 0.82*L_sc, 200)
e_fd_sc = np.empty(200); e_cs_sc = np.empty(200); e_it_sc = np.empty(200)
h_fd_sc, h_cs_sc, d_sc = 1e-4, 1e-4, 5e-3
for i, x in enumerate(xs_sc):
    dref = scupa_d2(x)
    e_fd_sc[i] = abs((scupa_s(x+h_fd_sc)-2*scupa_s(x)+scupa_s(x-h_fd_sc))/h_fd_sc**2 - dref)
    # CS 2nd order: f''≈2*(f(x)-Re[f(x+ih)])/h^2, optimal h~1e-4
    e_cs_sc[i] = abs(2*(scupa_s(x) - scupa_c(x+1j*h_cs_sc).real)/h_cs_sc**2 - dref)
    lhs = scupa_s(x+d_sc) - 2*scupa_s(x) + scupa_s(x-d_sc)
    Ig, _ = quad(lambda s: (d_sc-s)*(scupa_d2(x+s)+scupa_d2(x-s)), 0, d_sc, limit=32)
    e_it_sc[i] = abs(lhs - Ig)
make_plot(xs_sc, e_fd_sc, e_cs_sc, e_it_sc, 'verify_scupa.pdf')


def make_plot2(xs, eps_fd, eps_int, fname):
    """Plot for functions without CS (iterative computation)."""
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    v_fd  = log10e(eps_fd)
    v_int = log10e(eps_int)
    ax.plot(xs, v_fd,  color='#888888', ls='--', lw=1,   label='КР')
    ax.plot(xs, v_int, color='#c0392b', ls='-',  lw=1.5, label='ИТ')
    ax.set_xlabel(r'$x$')
    ax.set_ylabel(r'$\lg|\varepsilon|$')
    all_vals = np.concatenate([v_fd, v_int])
    ymin_data = np.nanmin(all_vals)
    ymax_data = np.nanmax(all_vals)
    ax.set_ylim(ymin_data - 0.5, ymax_data + 0.5)
    ax.legend(fontsize=8, loc='center left', ncol=1,
              bbox_to_anchor=(1.01, 0.5), bbox_transform=ax.transAxes)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(fname, bbox_inches='tight')
    plt.close()
    print(f"  {fname}: KR={eps_fd.max():.1e}  IT={eps_int.max():.1e}")
    # save .dat for TikZ (2-method variant: no CS column)
    dat = fname.replace('.pdf', '.dat')
    np.savetxt(dat, np.column_stack([xs, v_fd, v_int]),
               header='x lg_kr lg_it', comments='# ')


# ── §3.17  g_{kappa,h}(x), kappa=3, h=1 ─────────────────────────────────────
print("3.17 g_{kappa,h}(x), kappa=3, h=1...")
from pywaf.iterative import gkh as gkh_func

kap, hh = 3.0, 1.0
arg_c = 2 * kap * hh / 3
a_c = 1.5 * kap**2 / (1 - np.cos(arg_c))
b_c = 2 * a_c * np.cos(arg_c)

_xs_gkh = np.linspace(-0.85*hh, 0.85*hh, 500)
_ys_gkh, _dy_gkh = gkh_func(_xs_gkh, kappa=kap, h=hh)

from scipy.interpolate import interp1d, BarycentricInterpolator
_f_gkh  = interp1d(_xs_gkh, _ys_gkh,  kind='cubic', fill_value=0.0, bounds_error=False)
_df_gkh = interp1d(_xs_gkh, _dy_gkh, kind='cubic', fill_value=0.0, bounds_error=False)

def rhs_gkh(x):
    return a_c*_f_gkh(3*x+2*hh) - b_c*_f_gkh(3*x) + a_c*_f_gkh(3*x-2*hh) - kap**2*_f_gkh(x)

xs_g  = np.linspace(-0.82*hh, 0.82*hh, 200)
h_fd_g, d_g = 1e-4, 5e-3
eps_fd_g  = np.empty(200); eps_it_g = np.empty(200)
for i, x in enumerate(xs_g):
    dref = rhs_gkh(x)
    eps_fd_g[i] = abs((_f_gkh(x+h_fd_g)-2*_f_gkh(x)+_f_gkh(x-h_fd_g))/h_fd_g**2 - dref)
    lhs = _f_gkh(x+d_g) - 2*_f_gkh(x) + _f_gkh(x-d_g)
    Ig, _ = quad(lambda s: (d_g-s)*(rhs_gkh(x+s)+rhs_gkh(x-s)), 0, d_g, limit=32)
    eps_it_g[i] = abs(lhs - Ig)
make_plot2(xs_g, eps_fd_g, eps_it_g, 'verify_gkh.pdf')


# ── §3.18  la(x) ──────────────────────────────────────────────────────────────
print("3.18 la(x)...")
from pywaf.iterative import la_func

_xs_la = np.linspace(-0.85*np.pi, 0.85*np.pi, 600)
_ys_la, _dy_la = la_func(_xs_la)

_f_la  = interp1d(_xs_la, _ys_la,  kind='cubic', fill_value=0.0, bounds_error=False)

def rhs_la(x):
    return _f_la(2*x + np.pi) + _f_la(2*x - np.pi) - _f_la(x)

xs_la  = np.linspace(-0.82*np.pi, 0.82*np.pi, 200)
h_fd_la, h_cs_la, d_la = 1e-4, 1e-4, 5e-3
eps_fd_la  = np.empty(200); eps_cs_la = np.empty(200); eps_it_la = np.empty(200)

# Local barycentric surrogate for CS evaluation at complex arguments.
# Iterative la_func discards imaginary part of x, so direct CS on la_func is unavailable.
def la_cs_d2(x, h=1e-4, half_window=36):
    j = int(np.searchsorted(_xs_la, x))
    i0 = max(0, j - half_window)
    i1 = min(_xs_la.size, j + half_window + 1)
    bi = BarycentricInterpolator(_xs_la[i0:i1], _ys_la[i0:i1])
    fx = float(np.real(bi(x)))
    fxh = float(np.real(bi(x + 1j*h)))
    return 2.0 * (fx - fxh) / (h*h)

for i, x in enumerate(xs_la):
    dref = rhs_la(x)
    eps_fd_la[i] = abs((_f_la(x+h_fd_la)-2*_f_la(x)+_f_la(x-h_fd_la))/h_fd_la**2 - dref)
    eps_cs_la[i] = abs(la_cs_d2(x, h_cs_la) - dref)
    lhs = _f_la(x+d_la) - 2*_f_la(x) + _f_la(x-d_la)
    Ig, _ = quad(lambda s: (d_la-s)*(rhs_la(x+s)+rhs_la(x-s)), 0, d_la, limit=32)
    eps_it_la[i] = abs(lhs - Ig)
make_plot(xs_la, eps_fd_la, eps_cs_la, eps_it_la, 'verify_la.pdf')


# ── §3.8  ch_{a,n}(x), a=2, n=2  — замкнутое ФДУ 2-го порядка ───────────────
# Сравниваем три метода вычисления y''(x) с Фурье-эталоном chan_d2.
# ФДУ: y''(x) = (a²/2)^n * Σ_{k=0}^{n} C(n,k)(-1)^(n-k) * y(a*x + 2k - n)
# При a=2,n=2: y''(x) = 4 * [y(2x+2) - 2*y(2x) + y(2x-2)]
print("3.8 ch_{a,n}(x), a=2, n=2...")
a_ch, n_ch = 2, 2
L_ch = n_ch / (a_ch - 1)   # = 2.0
mlt_ch = 1.0 / (2 * L_ch)  # = 0.25
_ft_ch = np.array(AK.ft_chan(mlt_ch * np.pi * _idx, a=a_ch, n=n_ch)).flatten().real

def chan_s(x):
    if abs(x) > L_ch: return 0.0
    return mlt_ch * float(0.5 + np.sum(_ft_ch * np.cos(np.pi * mlt_ch * _idx * x)))

def chan_d2(x):
    """Exact 2nd derivative from Fourier series: f(x)=A*Σc_k cos(ω_k x) → f''=-A*Σω_k² c_k cos(ω_k x)"""
    if abs(x) > L_ch: return 0.0
    omega = np.pi * mlt_ch * _idx
    return -mlt_ch * float(np.sum(omega**2 * _ft_ch * np.cos(omega * x)))

def chan_c(z):
    return mlt_ch * complex(0.5 + np.sum(_ft_ch * np.cos(np.pi * mlt_ch * _idx * z)))

xs_ch = np.linspace(-0.82*L_ch, 0.82*L_ch, 200)
e_fd_ch = np.empty(200); e_cs_ch = np.empty(200); e_it_ch = np.empty(200)
h_fd_ch, h_cs_ch, d_ch = 1e-4, 1e-4, 5e-3
for i, x in enumerate(xs_ch):
    d2ref = chan_d2(x)
    e_fd_ch[i] = abs((chan_s(x+h_fd_ch) - 2*chan_s(x) + chan_s(x-h_fd_ch)) / h_fd_ch**2 - d2ref)
    # CS 2nd order: Re[f(x+ih)] = f(x) - h²/2*f''(x) + O(h⁴)  →  f''≈2*(f(x)-Re[f(x+ih)])/h²
    e_cs_ch[i] = abs(2*(chan_s(x) - chan_c(x + 1j*h_cs_ch).real) / h_cs_ch**2 - d2ref)
    lhs = chan_s(x+d_ch) - 2*chan_s(x) + chan_s(x-d_ch)
    Ig, _ = quad(lambda s: (d_ch-s)*(chan_d2(x+s)+chan_d2(x-s)), 0, d_ch, limit=32)
    e_it_ch[i] = abs(lhs - Ig)
make_plot(xs_ch, e_fd_ch, e_cs_ch, e_it_ch, 'verify_chan.pdf')


# ── §3.7  fup_n(x), n=2  — замкнутое ФДУ порядка n+1=3 ──────────────────────
# Сравниваем три метода вычисления y'''(x) с Фурье-эталоном fupn_d3.
# Замкнутое ФДУ: fup_n^(n+1)(x) = 2^(n+1) Σ_{k=0}^{n+1} (-1)^k C(n+1,k) fup_n(2x + (n+2)/2 - k)
print("3.7 fup_n(x), n=2...")
n_fu = 2
L_fu = (n_fu + 2) / 2.0  # = 2.0
mlt_fu = 1.0 / (2 * L_fu)  # = 0.25
_ft_fu = np.array(AK.ft_fupn(mlt_fu * np.pi * _idx, n=n_fu)).flatten().real

def fupn_s(x):
    if abs(x) > L_fu: return 0.0
    return mlt_fu * float(0.5 + np.sum(_ft_fu * np.cos(np.pi * mlt_fu * _idx * x)))

def fupn_d3(x):
    """Exact 3rd derivative from Fourier series: sin-series."""
    if abs(x) > L_fu: return 0.0
    omega = np.pi * mlt_fu * _idx
    return mlt_fu * float(np.sum(omega**3 * _ft_fu * np.sin(omega * x)))

def fupn_c(z):
    return mlt_fu * complex(0.5 + np.sum(_ft_fu * np.cos(np.pi * mlt_fu * _idx * z)))

xs_fu = np.linspace(-0.80*L_fu, 0.80*L_fu, 200)
e_fd_fu = np.empty(200); e_it_fu = np.empty(200)
h_fd_fu, d_fu = 1e-4, 5e-3
for i, x in enumerate(xs_fu):
    d3ref = fupn_d3(x)
    # 3rd FD: [f(x+2h) - 2f(x+h) + 2f(x-h) - f(x-2h)] / (2h³)
    fd3_val = (fupn_s(x+2*h_fd_fu) - 2*fupn_s(x+h_fd_fu) + 2*fupn_s(x-h_fd_fu) - fupn_s(x-2*h_fd_fu)) / (2*h_fd_fu**3)
    e_fd_fu[i] = abs(fd3_val - d3ref)
    # IT 3rd order: f(x+δ) - f(x-δ) - 2δf'(x) = ∫₀^δ (δ-s)²/2 * [f'''(x+s)+f'''(x-s)] ds
    fp_ref = -mlt_fu * float(np.sum(np.pi * mlt_fu * _idx * _ft_fu * np.sin(np.pi * mlt_fu * _idx * x)))
    lhs = fupn_s(x+d_fu) - fupn_s(x-d_fu) - 2*d_fu*fp_ref
    Ig, _ = quad(lambda s: 0.5*(d_fu-s)**2 * (fupn_d3(x+s) + fupn_d3(x-s)), 0, d_fu, limit=32)
    e_it_fu[i] = abs(lhs - Ig)
make_plot2(xs_fu, e_fd_fu, e_it_fu, 'verify_fupn.pdf')


# ── §3.9  fip_{a,n}(x), a=2, n=2  — замкнутое ФДУ порядка n=2 ────────────────
# Сравниваем три метода вычисления y''(x) с Фурье-эталоном fipan_d2.
# Замкнутое ФДУ: fip_{a,n}^(n)(x) = Σ_{j=0}^{n} C(n,j)(-1)^j * h_a(x + n/2 - j)
# При a=2, n=2: fip_{2,2}''(x) = h_2(x+1) - 2*h_2(x) + h_2(x-1)
print("3.9 fip_{a,n}(x), a=2, n=2...")
a_fi, n_fi = 2, 2
l_fi = n_fi + 2.0 / (a_fi - 1)   # = 4.0
L_fi = l_fi / 2.0                  # = 2.0
mlt_fi = 1.0 / (2 * L_fi)         # = 0.25
_ft_fi = np.array(AK.ft_fipan(mlt_fi * np.pi * _idx, a=a_fi, n=n_fi)).flatten().real

def fipan_s(x):
    if abs(x) > L_fi: return 0.0
    return mlt_fi * float(0.5 + np.sum(_ft_fi * np.cos(np.pi * mlt_fi * _idx * x)))

def fipan_d2(x):
    """Exact 2nd derivative from Fourier series."""
    if abs(x) > L_fi: return 0.0
    omega = np.pi * mlt_fi * _idx
    return -mlt_fi * float(np.sum(omega**2 * _ft_fi * np.cos(omega * x)))

def fipan_c(z):
    return mlt_fi * complex(0.5 + np.sum(_ft_fi * np.cos(np.pi * mlt_fi * _idx * z)))

xs_fi = np.linspace(-0.82*L_fi, 0.82*L_fi, 200)
e_fd_fi = np.empty(200); e_cs_fi = np.empty(200); e_it_fi = np.empty(200)
h_fd_fi, h_cs_fi, d_fi = 1e-4, 1e-4, 5e-3
for i, x in enumerate(xs_fi):
    d2ref = fipan_d2(x)
    e_fd_fi[i] = abs((fipan_s(x+h_fd_fi) - 2*fipan_s(x) + fipan_s(x-h_fd_fi)) / h_fd_fi**2 - d2ref)
    # CS 2nd order: f'' ≈ 2*(f(x) - Re[f(x+ih)]) / h²
    e_cs_fi[i] = abs(2*(fipan_s(x) - fipan_c(x + 1j*h_cs_fi).real) / h_cs_fi**2 - d2ref)
    lhs = fipan_s(x+d_fi) - 2*fipan_s(x) + fipan_s(x-d_fi)
    Ig, _ = quad(lambda s: (d_fi-s)*(fipan_d2(x+s)+fipan_d2(x-s)), 0, d_fi, limit=32)
    e_it_fi[i] = abs(lhs - Ig)
make_plot(xs_fi, e_fd_fi, e_cs_fi, e_it_fi, 'verify_fipan.pdf')


print("\nAll done.")
