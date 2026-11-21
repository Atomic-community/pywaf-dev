"""Shared utilities for window optimisation examples.

Uses pywaf library for atomic function computation.
"""
import sys
import numpy as np
from numpy.linalg import solve, eig
from pathlib import Path

# Add pywaf to path
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from pywaf.kernel import AtomicKernel as AK
from pywaf import FDEIteration, polynomial

FIGURES_DIR = Path(__file__).resolve().parent.parent / "figures"
FIGURES_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Atomic function wrappers: (phi_func, ft_func, support, label)
# ---------------------------------------------------------------------------

def make_af_up():
    phi = lambda x: AK.up(x, nsum=200, nprod=12)
    ft = lambda t: AK.ft_up(t, nprod=12)
    return phi, ft, (-1.0, 1.0), r"$\mathrm{up}(x)$"


def make_af_ha(a=1.5):
    half = 1.0 / (a - 1.0)
    phi = lambda x: AK.ha(x, a=a, nsum=200, nprod=12)
    ft = lambda t: AK.ft_ha(t, a=a, nprod=12)
    return phi, ft, (-half, half), rf"$h_{{{a}}}(x)$"


def make_af_fup1():
    n = 1
    half = (n + 2) / 2.0
    phi = lambda x: AK.fupn(x, n=n, nsum=200, nprod=12)
    ft = lambda t: AK.ft_fupn(t, n=n, nprod=12)
    return phi, ft, (-half, half), r"$\mathrm{fup}_1(x)$"


# ---------------------------------------------------------------------------
# Moment computation
# ---------------------------------------------------------------------------

def compute_moments(phi, support, max_order, npts=16001):
    """Compute mu_k = int x^k phi(x) dx, k = 0 .. max_order."""
    left, right = support
    x = np.linspace(left, right, npts)
    y = np.asarray(phi(x), dtype=float)
    mu = np.zeros(max_order + 1)
    for k in range(max_order + 1):
        mu[k] = np.trapezoid(x**k * y, x)
    return mu


# ---------------------------------------------------------------------------
# Gram matrix and cost vector for ENBW (J1)
# ---------------------------------------------------------------------------

def enbw_gram_and_cost(phi, support, N, npts=16001):
    """Build Gram matrix G and cost vector c for ENBW minimisation.

    W(t) = sum_{j=0}^N alpha_j phi^{(2j)}(t).
    Using Parseval:
        G_{jk} = int phi^{(2j)} phi^{(2k)} dt  (via moments of phi*phi convolution)
    and  c_j = int phi^{(2j)} dt = (-1)^j mu_{2j}...

    Actually, we compute numerically for robustness.
    """
    left, right = support
    x = np.linspace(left, right, npts)
    phi_vals = np.asarray(phi(x), dtype=float)
    dx = x[1] - x[0]

    # Compute derivatives via Fourier (spectral differentiation)
    # phi^{(2j)} has FT: (i omega)^{2j} phi_hat = (-1)^j omega^{2j} phi_hat
    # In the cosine-series framework, we compute numerically
    derivs = [phi_vals.copy()]  # j=0: phi itself
    for j in range(1, N + 1):
        # Second derivative via finite differences (repeated)
        d = derivs[-1].copy()
        # Use 2nd order central differences twice (for 2nd deriv)
        d2 = np.zeros_like(d)
        d2[1:-1] = (d[2:] - 2*d[1:-1] + d[:-2]) / dx**2
        d2[0] = d2[1]
        d2[-1] = d2[-2]
        derivs.append(d2)

    # Gram matrix G_{jk} = int derivs[j] * derivs[k] dx
    G = np.zeros((N + 1, N + 1))
    for j in range(N + 1):
        for k in range(j, N + 1):
            G[j, k] = np.trapezoid(derivs[j] * derivs[k], x)
            G[k, j] = G[j, k]

    # Cost vector c_j = int derivs[j] dx
    c = np.zeros(N + 1)
    for j in range(N + 1):
        c[j] = np.trapezoid(derivs[j], x)

    return G, c, x, derivs


def enbw_optimal_alpha(G, c):
    """Solve min alpha^T G alpha  s.t. alpha^T c = 1.

    Solution: alpha* = G^{-1} c / (c^T G^{-1} c).
    Optimal J1* = 1 / (c^T G^{-1} c).
    """
    Ginv_c = solve(G, c)
    denom = c @ Ginv_c
    alpha = Ginv_c / denom
    J1_opt = 1.0 / denom
    return alpha, J1_opt


def build_window(alpha, derivs):
    """Build W(t) = sum_j alpha_j derivs[j](t)."""
    W = np.zeros_like(derivs[0])
    for j, a in enumerate(alpha):
        W += a * derivs[j]
    return W


# ---------------------------------------------------------------------------
# Spectral computation
# ---------------------------------------------------------------------------

def window_spectrum_db(W, x, omega_max=50.0, n_omega=4000):
    """Compute |W_tilde(omega)| in dB via numerical FT."""
    omega = np.linspace(0, omega_max, n_omega)
    dx = x[1] - x[0]
    # W_tilde(omega) = int W(t) cos(omega t) dt  (W is even by construction)
    # Use matrix multiplication for speed
    cos_matrix = np.cos(np.outer(omega, x))
    W_tilde = cos_matrix @ W * dx
    W_tilde_db = 20 * np.log10(np.abs(W_tilde) / np.abs(W_tilde[0]) + 1e-300)
    return omega, W_tilde, W_tilde_db


# ---------------------------------------------------------------------------
# Spectral derivatives via Fourier domain
# ---------------------------------------------------------------------------

def compute_derivs_fourier(ft_func, support, N, npts=16001, nsum=300):
    """Compute phi and its even derivatives via Fourier series.

    More accurate than finite differences for higher derivatives.
    phi^{(2j)}(x) has Fourier coefficients: (-1)^j (pi*k*mlt)^{2j} * ft(pi*k*mlt)
    where mlt = 2/|support|.
    """
    left, right = support
    L = right - left
    mlt = 2.0 / L
    x = np.linspace(left, right, npts)

    idx = np.arange(1, nsum + 1)
    ft_coeffs = ft_func(mlt * np.pi * idx)

    derivs = []
    for j in range(N + 1):
        # Fourier coefficients for phi^{(2j)}
        freq = mlt * np.pi * idx
        c_j = ft_coeffs * ((-1)**j) * freq**(2*j)
        vals = mlt * (0.5 * ((-1)**j * (mlt * np.pi * 0)**( 2*j) if j == 0 else 0)
                      + np.sum(c_j * np.cos(mlt * np.pi * np.multiply.outer(x, idx)),
                               axis=1))
        # For j=0, the DC term is mlt * 0.5
        if j == 0:
            vals = mlt * (0.5 + np.sum(ft_coeffs * np.cos(
                mlt * np.pi * np.multiply.outer(x, idx)), axis=1))
        derivs.append(vals)

    # Zero out outside support
    mask = (x >= left) & (x <= right)
    for j in range(N + 1):
        derivs[j] = np.where(mask, derivs[j], 0.0)

    return x, derivs


def compute_derivs_fourier_v2(ft_func, support, N, npts=16001, nsum=300):
    """Compute phi^{(2j)} via Fourier series — correct formulation.

    For a function with support [left, right] and L = right - left,
    mlt = 2/L, the Fourier series on this support is:
        phi(x) = mlt * (1/2 + sum_{k=1}^{nsum} ft(mlt*pi*k) * cos(mlt*pi*k*x))

    The 2j-th derivative:
        phi^{(2j)}(x) = mlt * sum_{k=1}^{nsum} ft(mlt*pi*k) * (-1)^j * (mlt*pi*k)^{2j}
                         * cos(mlt*pi*k*x)
    (the DC term 1/2 vanishes under differentiation for j>=1)
    """
    left, right = support
    L = right - left
    mlt = 2.0 / L
    x = np.linspace(left, right, npts)

    idx = np.arange(1, nsum + 1, dtype=float)
    freq = mlt * np.pi * idx  # omega_k
    ft_coeffs = np.asarray(ft_func(freq), dtype=float)

    cos_mat = np.cos(np.outer(x, freq) * mlt * np.pi / freq[0] * idx[0])
    # Simpler: cos(mlt * pi * k * x) for each k
    cos_mat = np.cos(np.outer(x, freq))  # shape (npts, nsum)

    derivs = []
    for j in range(N + 1):
        spectral_coeffs = ft_coeffs * ((-1)**j) * freq**(2*j)
        vals = mlt * np.sum(spectral_coeffs[None, :] * cos_mat, axis=1)
        if j == 0:
            vals += mlt * 0.5  # DC term
        derivs.append(vals)

    # Zero outside support
    mask = (x >= left) & (x <= right)
    for d in derivs:
        d[~mask] = 0.0

    return x, derivs


# ---------------------------------------------------------------------------
# Derivatives of sigma_n via FDE structure (no finite differences!)
# ---------------------------------------------------------------------------

def _interp_zero(xg, yg, z):
    """Interpolate yg(xg) at points z, zero outside support."""
    return np.interp(z, xg, yg, left=0.0, right=0.0)


def sigma_up_derivs_fde(n_iter, N_deriv, npts=16001, n_grid=16385):
    """Compute sigma_n for up(x) and its even derivatives via FDE.

    up(x) satisfies: y'(x) = 2(y(2x+1) - y(2x-1))

    Therefore:
      y'(x)  = 2 [ y(2x+1) - y(2x-1) ]
      y''(x) = 4 [ y'(2x+1) - y'(2x-1) ]
             = 8 [ y(4x+3) - y(4x+1) - y(4x-1) + y(4x-3) ]

    In general, y^{(k)}(x) is a linear combination of shifted/scaled y(x):
      y^{(k)}(x) = sum_j  w_j * y(2^k * x + s_j)

    We build this recursively: given the representation of y^{(k)},
    apply the FDE to get y^{(k+1)}.

    For even derivatives y^{(2j)}, we apply this 2j times.
    """
    support = (-1.0, 1.0)
    x_out = np.linspace(-1, 1, npts)

    # Build sigma_n on a fine grid through the shared FDE iteration.
    xg = np.linspace(-1, 1, n_grid)
    sigma = FDEIteration(polynomial.upm_spec(1), n_grid=n_grid).evaluate(xg, n=n_iter)

    # Representation: y^{(k)}(x) = sum_j w_j * phi(a_j * x + b_j)
    # Start: y^{(0)}(x) = 1 * phi(1*x + 0)
    # FDE: y'(x) = 2*phi(2x+1) - 2*phi(2x-1)
    # So if y^{(k)}(x) = sum w_j phi(a_j x + b_j),
    # then y^{(k+1)}(x) = sum w_j * a_j * [2*phi(2*a_j*x + 2*b_j + 1)
    #                                       - 2*phi(2*a_j*x + 2*b_j - 1)]

    derivs = []

    # k=0: phi itself
    # representation: [(scale=1, shift=0, weight=1)]
    rep = [(1.0, 0.0, 1.0)]  # (a, b, w): w * phi(a*x + b)

    for order in range(2 * N_deriv + 1):
        if order % 2 == 0:
            # This is an even derivative, compute and store
            vals = np.zeros(npts)
            for a_j, b_j, w_j in rep:
                vals += w_j * _interp_zero(xg, sigma, a_j * x_out + b_j)
            derivs.append(vals)

        # Apply FDE to get next derivative:
        # y^{(k+1)}(x) = sum w_j * a_j * [2*phi(2*a_j*x + 2*b_j + 1)
        #                                  - 2*phi(2*a_j*x + 2*b_j - 1)]
        new_rep = []
        for a_j, b_j, w_j in rep:
            new_rep.append((2*a_j, 2*b_j + 1, 2*w_j*a_j))
            new_rep.append((2*a_j, 2*b_j - 1, -2*w_j*a_j))
        rep = new_rep

        # Merge terms with same (a, b) to keep representation compact
        merged = {}
        for a_j, b_j, w_j in rep:
            key = (a_j, b_j)
            merged[key] = merged.get(key, 0.0) + w_j
        rep = [(a, b, w) for (a, b), w in merged.items() if abs(w) > 1e-15]

    return x_out, derivs


def sigma_ha_derivs_fde(n_iter, N_deriv, a=1.5, npts=16001, n_grid=16385):
    """Compute sigma_n for h_a(x) and its even derivatives via FDE.

    h_a(x) satisfies: y'(x) = (a^2/2) [y(ax+1) - y(ax-1)]
    """
    half = 1.0 / (a - 1.0)
    support = (-half, half)
    x_out = np.linspace(-half, half, npts)

    xg = np.linspace(-half, half, n_grid)
    a_int = int(round(a))
    if abs(a - a_int) > 0.01:
        # For non-integer a, supply the custom RHS through FamilySpec.
        coef = 0.5 * (a ** 2)
        def rhs(eval_psi, x):
            return coef * (eval_psi(a * x + 1.0) - eval_psi(a * x - 1.0))
        spec = polynomial.FamilySpec(
            spectrum=None, support=support, normalization='area', area=1.0,
            fde_rhs=rhs, fde_order=1)
        sigma = FDEIteration(spec, n_grid=n_grid).evaluate(xg, n=n_iter)
    else:
        spec = polynomial.chan_spec(a_int, 1)
        sigma = FDEIteration(spec, n_grid=n_grid).evaluate(xg, n=n_iter)

    coef = 0.5 * a**2

    # Representation: y^{(k)}(x) = sum w_j * phi(a_j*x + b_j)
    rep = [(1.0, 0.0, 1.0)]

    derivs = []
    for order in range(2 * N_deriv + 1):
        if order % 2 == 0:
            vals = np.zeros(npts)
            for a_j, b_j, w_j in rep:
                vals += w_j * _interp_zero(xg, sigma, a_j * x_out + b_j)
            derivs.append(vals)

        # Apply FDE: y'(x) = coef * [y(a*x+1) - y(a*x-1)]
        new_rep = []
        for a_j, b_j, w_j in rep:
            new_rep.append((a*a_j, a*b_j + 1, coef*w_j*a_j))
            new_rep.append((a*a_j, a*b_j - 1, -coef*w_j*a_j))
        rep = new_rep

        merged = {}
        for a_j, b_j, w_j in rep:
            key = (round(a_j, 10), round(b_j, 10))
            merged[key] = merged.get(key, 0.0) + w_j
        rep = [(a, b, w) for (a, b), w in merged.items() if abs(w) > 1e-15]

    return x_out, derivs


def sigma_fupn_derivs_fde(n_iter, N_deriv, n_param=1, npts=16001, n_grid=16385):
    """Compute sigma_n for fup_n(x) and its even derivatives via FDE.

    fup_n(x) satisfies a first-order FDE derived from
    polynomial (z-1)(z+1)^{n+1}.
    """
    half = (n_param + 2) / 2.0
    support = (-half, half)
    x_out = np.linspace(-half, half, npts)

    xg = np.linspace(-half, half, n_grid)
    spec = polynomial.fupn_spec(n_param)
    sigma = FDEIteration(spec, n_grid=n_grid).evaluate(xg, n=n_iter)

    # Build FDE terms from polynomial (z-1)(z+1)^{n+1}
    poly = np.array([1.0, -1.0], dtype=float)
    for _ in range(n_param + 1):
        poly = np.convolve(poly, [1.0, 1.0])
    d = len(poly) - 1
    fde_terms = []  # (shift, coeff) for y'(x) = sum c_k y(2x + b_k)
    for k in range(d + 1):
        if abs(poly[k]) > 1e-15:
            fde_terms.append((d/2.0 - k, float(poly[k])))

    # Representation
    rep = [(1.0, 0.0, 1.0)]
    derivs = []

    for order in range(2 * N_deriv + 1):
        if order % 2 == 0:
            vals = np.zeros(npts)
            for a_j, b_j, w_j in rep:
                vals += w_j * _interp_zero(xg, sigma, a_j * x_out + b_j)
            derivs.append(vals)

        # Apply FDE: y'(x) = sum_k c_k y(2x + s_k)
        new_rep = []
        for a_j, b_j, w_j in rep:
            for s_k, c_k in fde_terms:
                new_rep.append((2*a_j, 2*b_j + s_k, c_k*w_j*a_j))
        rep = new_rep

        merged = {}
        for a_j, b_j, w_j in rep:
            key = (round(a_j, 10), round(b_j, 10))
            merged[key] = merged.get(key, 0.0) + w_j
        rep = [(a, b, w) for (a, b), w in merged.items() if abs(w) > 1e-15]

    return x_out, derivs
