"""Iterative algorithm for computing atomic functions.

Implements the "extension + cumulative summation" method from:
  Ya.Yu. Konovalov, "Iterative Algorithms for Numerical Solution of
  Differential Equations with Linearly Transformed Argument" (2011).

This algorithm solves equations of the form
    y^(s)(x) = sum_k  c_k * y(a_k * x + b_k),   a_k > 1
by iterating: extend the sequence according to the RHS coefficients,
then apply cumulative summation (= numerical integration).

The derivative is obtained "for free": the sequence BEFORE the final
cumsum is the discrete derivative (since cumsum = integration).
"""

from fractions import Fraction
from math import lcm
from numbers import Integral

import numpy as np

from .fde import FDESpec, _unset_normalization, _normalization


# ── Private helpers ──────────────────────────────────────────────

_max_auto_length = 10_000_000


def _auto_n_iter(growth_factor, L0, max_len=_max_auto_length):
    """Compute number of iterations to stay under max_len elements."""
    import math
    n = int(math.log(max_len / L0) / math.log(growth_factor))
    return min(n, 22)


def _compute_L0_and_shifts(terms, support):
    """Compute initial sequence length and base shifts for single-scale case.

    For term c_k * y(a*x + b_k) on support [left, right] with width W:
        raw_shift_k = (b_max - b_k) / W
        L0 = smallest int such that raw_shift_k * L0 is integer for all k
        base_shift_k = round(raw_shift_k * L0)
    """
    W = support[1] - support[0]
    b_values = [b for _, b, _ in terms]
    b_max = max(b_values)

    raw_shifts = [(b_max - b) / W for b in b_values]

    # Find minimal L0 such that all raw_shifts * L0 are (close to) integers
    # Try L0 = 1, 2, ... up to some reasonable limit
    for L0 in range(1, 100):
        if all(abs(rs * L0 - round(rs * L0)) < 1e-9 for rs in raw_shifts):
            break
    else:
        L0 = 1  # fallback

    base_shifts = [round(rs * L0) for rs in raw_shifts]
    coeffs = [c for _, _, c in terms]
    return L0, base_shifts, coeffs


def _seq_to_functions(seq, deriv_seq, support, x_out, normalize='area'):
    """Interpolate seq and deriv_seq onto x_out with normalization.

    Uses np.interp (numpy only, no scipy).
    """
    left, right = support
    n = len(seq)
    dx = (right - left) / n
    integral = np.sum(seq) * dx if normalize == 'area' else 0

    x_seq = np.linspace(left, right, n, endpoint=False) + dx / 2

    if abs(integral) > 1e-15:
        seq_n = seq / integral
        deriv_n = deriv_seq / (dx * integral)
    else:
        seq_n = seq
        deriv_n = deriv_seq / dx

    y = np.interp(x_out, x_seq, seq_n)
    dy = np.interp(x_out, x_seq, deriv_n)

    mask = (x_out < left) | (x_out > right)
    y[mask] = 0.0
    dy[mask] = 0.0
    return y, dy


# ── Single-scale iteration ──────────────────────────────────────

def _iterate_single_classic(terms, support, n_iter, x_out):
    """Original iteration loop: per-step allocation."""
    a = terms[0][0]
    L0, base_shifts, coeffs = _compute_L0_and_shifts(terms, support)

    if n_iter is None:
        n_iter = _auto_n_iter(a, L0)

    seq = np.zeros(L0, dtype=np.float64)
    seq[0] = 1.0

    deriv_seq = None
    for step in range(n_iter):
        L = len(seq)
        new_L = a * L
        new_seq = np.zeros(new_L, dtype=np.float64)

        scale_factor = L // L0
        for c, bs in zip(coeffs, base_shifts):
            start = bs * scale_factor
            end = start + L
            if end <= new_L:
                new_seq[start:end] += c * seq
            else:
                n_fit = new_L - start
                if n_fit > 0:
                    new_seq[start:new_L] += c * seq[:n_fit]

        if step == n_iter - 1:
            deriv_seq = new_seq.copy()
        seq = np.cumsum(new_seq)

    if x_out is not None:
        return _seq_to_functions(seq, deriv_seq, support, x_out)
    return seq, deriv_seq, support


def _iterate_single_pingpong(terms, support, n_iter, x_out):
    """Ping-pong iteration: two pre-allocated buffers, in-place cumsum.

    Numerically identical to _iterate_single_classic but avoids per-step
    array allocation: one np.zeros at the start, then zero allocations
    until the final deriv_seq copy.
    """
    a = terms[0][0]
    L0, base_shifts, coeffs = _compute_L0_and_shifts(terms, support)

    if n_iter is None:
        n_iter = _auto_n_iter(a, L0)

    L_final = a ** n_iter * L0
    buf = np.zeros((2, L_final), dtype=np.float64)
    buf[0, 0] = 1.0

    L = L0
    deriv_seq = None
    for step in range(n_iter):
        s, d = step % 2, (step + 1) % 2
        new_L = a * L
        buf[d, :new_L] = 0.0

        sf = L // L0
        for c, bs in zip(coeffs, base_shifts):
            start = bs * sf
            end = start + L
            if end <= new_L:
                buf[d, start:end] += c * buf[s, :L]
            else:
                n_fit = new_L - start
                if n_fit > 0:
                    buf[d, start:new_L] += c * buf[s, :n_fit]

        if step == n_iter - 1:
            deriv_seq = buf[d, :new_L].copy()

        np.cumsum(buf[d, :new_L], out=buf[d, :new_L])
        L = new_L

    seq = buf[n_iter % 2, :L]

    if x_out is not None:
        return _seq_to_functions(seq, deriv_seq, support, x_out)
    return seq.copy(), deriv_seq, support


def _iterate_single(terms, support, n_iter, x_out, method='pingpong'):
    """Dispatch to the selected single-scale iteration method."""
    if method == 'classic':
        return _iterate_single_classic(terms, support, n_iter, x_out)
    return _iterate_single_pingpong(terms, support, n_iter, x_out)


# ── Mixed-scale iteration ───────────────────────────────────────

def _iterate_lattice(spec, n_iter, x_out, normalize):
    """Place each term at its physical offset on the refined grid."""
    scales = [int(a) for a, _, _ in spec.terms]
    if any(a != scale for (a, _, _), scale in zip(spec.terms, scales)):
        raise ValueError('iterate_af requires integer scales; use FastAF.from_fde for real scales')
    growth = lcm(*scales)
    left, right = (Fraction(str(x)) for x in spec.support)
    width = right-left
    offsets = [
        ((left-Fraction(str(shift)))/scale-left)*growth/width
        for (_, shift, _), scale in zip(spec.terms, scales)
    ]
    initial_length = lcm(*(offset.denominator for offset in offsets))
    if growth*initial_length > _max_auto_length:
        raise ValueError('The initial refinement grid is too large; use exact Fraction coordinates or FastAF.from_fde')
    placements = [
        (int(offset*initial_length), growth//scale, float(coefficient))
        for offset, scale, (_, _, coefficient) in zip(offsets, scales, spec.terms)
    ]
    if n_iter is None:
        n_iter = _auto_n_iter(growth, initial_length)
    if not isinstance(n_iter, Integral) or n_iter < (1 if x_out is not None else 0):
        raise ValueError('n_iter must be a nonnegative integer and at least one for an output grid')

    seq = np.zeros(initial_length)
    seq[0] = 1.0
    derivative = None
    if spec.kappa_sq:
        from ._helmholtz import inverse_helmholtz_cells

        kappa = np.sqrt(float(spec.kappa_sq))
    for step in range(n_iter):
        length = len(seq)
        rhs = np.zeros(growth*length)
        for offset, repeat, coefficient in placements:
            start = offset*(length//initial_length)
            first = max(0, start)
            last = min(len(rhs), start+repeat*length)
            if first < last:
                samples = np.repeat(seq, repeat) if repeat > 1 else seq
                rhs[first:last] += coefficient*samples[first-start:last-start]

        if spec.kappa_sq:
            spacing = float(width)/len(rhs)
            seq, derivative = inverse_helmholtz_cells(rhs, spacing, kappa)
            if normalize == 'area':
                mass = np.sum(seq)*spacing
                if mass:
                    seq /= mass
                    derivative /= mass
            continue

        # The sequence before the last integration represents the first derivative.
        if normalize is None and x_out is not None:
            # Include the physical grid step for every integration. The
            # raw integer sequence mode omits these common factors.
            rhs *= (float(width)/len(rhs))**spec.order
        for _ in range(spec.order-1):
            np.cumsum(rhs, out=rhs)
        if step == n_iter-1:
            derivative = rhs.copy()
        np.cumsum(rhs, out=rhs)
        seq = rhs

    if x_out is None:
        return seq, derivative, spec.support
    support = tuple(map(float, spec.support))
    if spec.kappa_sq:
        derivative *= float(width)/len(seq)
    return _seq_to_functions(seq, derivative, support, x_out, normalize)


def _iterate_mixed_direct(growth_factor, sections, support, n_iter, x_out):
    """Low-level mixed-scale iteration with explicit (repeat, coeff) sections.

    Parameters
    ----------
    growth_factor : int
        Sequence length multiplier per iteration.
    sections : list of (int, float)
        Each (repeat, coeff): elements are repeated `repeat` times and
        multiplied by `coeff`. Sub-arrays are concatenated in order.
    """
    if n_iter is None:
        n_iter = _auto_n_iter(growth_factor, 1)

    seq = np.array([1.0], dtype=np.float64)
    deriv_seq = None

    for step in range(n_iter):
        L = len(seq)
        new_L = growth_factor * L
        new_seq = np.zeros(new_L, dtype=np.float64)

        pos = 0
        for repeat, coeff in sections:
            for i in range(L):
                new_seq[pos + i * repeat:pos + i * repeat + repeat] += coeff * seq[i]
            pos += repeat * L

        if step == n_iter - 1:
            deriv_seq = new_seq.copy()
        seq = np.cumsum(new_seq)

    if x_out is not None:
        return _seq_to_functions(seq, deriv_seq, support, x_out)
    return seq, deriv_seq, support


# ── Public generic function ─────────────────────────────────────

def iterate_af(terms, support=None, n_iter=None, x_out=None, *, normalize=_unset_normalization):
    """Compute a normalized profile by the discrete FDE cascade.

    Parameters
    ----------
    terms : FDESpec or iterable of (int, real, real)
        The legacy triple form describes a first-order equation.
        Scales must be integers. Fraction endpoints and shifts specify
        exact grid geometry; floats use their decimal spelling.
    support : (real, real) or None
        Support interval [left, right] for the legacy triple form.
    n_iter : int or None
        Number of iterations. Auto-computed if None.
    x_out : ndarray or None
        Output grid. If None, returns raw (seq, deriv_seq, support).
    normalize : 'area' or None
        Required for symbolic FDEs. None gives the unscaled cascade.
        Raw sequences require None. Pure derivative equations omit the
        integration factors, while D² + kappa² returns midpoint values and slopes.

    Returns
    -------
    If x_out is given: (y, dy) — function and derivative on x_out.
    If x_out is None: (seq, deriv_seq, support).
    """
    if isinstance(terms, FDESpec):
        if support is not None:
            raise TypeError('support is already specified by the FDESpec')
        spec = terms
    else:
        if support is None:
            raise TypeError('support is required when passing term triples')
        spec = FDESpec(terms, support)
    if not (spec.is_pure_derivative or spec.is_helmholtz):
        raise ValueError('The discrete cascade supports only D**r and D**2+kappa**2')
    normalize = _normalization(spec, normalize, 'area' if x_out is not None else None)
    if x_out is None and normalize == 'area':
        raise ValueError("Use an output grid with normalize='area'")
    if x_out is not None:
        x_out = np.atleast_1d(np.asarray(x_out, dtype=float))
    return _iterate_lattice(spec, n_iter, x_out, normalize)


# ── Convenience wrappers ────────────────────────────────────────

def up(x_out, n_iter=22):
    """up(x): y' = 2(y(2x+1) - y(2x-1)).  Support [-1, 1]."""
    x_out = np.atleast_1d(np.asarray(x_out, dtype=float))
    return _iterate_single(
        [(2, 1, 1.0), (2, -1, -1.0)], (-1.0, 1.0), n_iter, x_out)


def upm(x_out, m=1, n_iter=None):
    """up_m(x).  Support [-1, 1].

    y' = 2 * sum_{k=1}^{m} [y(2mx + 2m-2k+1) - y(2mx - (2k-1))].
    """
    x_out = np.atleast_1d(np.asarray(x_out, dtype=float))
    a = 2 * m
    terms = []
    for k in range(1, m + 1):
        terms.append((a, 2 * m - 2 * k + 1, 1.0))
    for k in range(1, m + 1):
        terms.append((a, -(2 * k - 1), -1.0))
    return _iterate_single(terms, (-1.0, 1.0), n_iter, x_out)


def ha(x_out, a=3, n_iter=None):
    """h_a(x): y' = (a^2/2)(y(ax+1) - y(ax-1)).  Support [-1/(a-1), 1/(a-1)]."""
    x_out = np.atleast_1d(np.asarray(x_out, dtype=float))
    a_int = int(a)
    if a_int != a or a_int <= 1:
        raise ValueError("integer dilation greater than one required; use solve_fde for real scales")
    supp = 1.0 / (a - 1)
    return _iterate_single(
        [(a_int, 1, 1.0), (a_int, -1, -1.0)], (-supp, supp), n_iter, x_out)


def fupn(x_out, n=1, n_iter=None):
    """fup_n(x).  Support [-(n+2)/2, (n+2)/2].

    First-order equation: y'(x) = K * sum c_k y(2x + b_k)
    where the c_k come from polynomial (z-1)(z+1)^{n+1} of degree d = n+2,
    and the physical shifts are b_k = d/2 - k  (k = 0, 1, ..., d).
    """
    x_out = np.atleast_1d(np.asarray(x_out, dtype=float))
    half_supp = (n + 2) / 2.0

    # Build polynomial (z-1)(z+1)^{n+1} in descending power order.
    poly = np.array([1, -1], dtype=float)
    for _ in range(n + 1):
        poly = np.convolve(poly, [1, 1])
    # poly has degree d = n+2, length d+1 = n+3.
    d = len(poly) - 1

    # Physical shifts: b_k = d/2 - k for k = 0..d.
    terms = [(2, d / 2.0 - k, float(poly[k]))
             for k in range(d + 1) if abs(poly[k]) > 1e-15]

    return _iterate_single(terms, (-half_supp, half_supp), n_iter, x_out)


def eq17(x_out, n_iter=None):
    """Eq.(17): y' = (9/4)(3y(3x) - 2y(3x-1) - y(3x-2)).  Support [0, 1]."""
    x_out = np.atleast_1d(np.asarray(x_out, dtype=float))
    return _iterate_single(
        [(3, 0, 3.0), (3, -1, -2.0), (3, -2, -1.0)],
        (0.0, 1.0), n_iter, x_out)


def eq21(x_out, n_iter=None):
    """Eq.(21): f'=a(2f(5x/3) - 3f(5x/2 - 15/2)).  Support [0, 5].

    Growth factor 5.
    Section 1: each element repeated 3 times, coeff +2 (length 3L).
    Section 2: each element repeated 2 times, coeff -3 (length 2L).
    """
    x_out = np.atleast_1d(np.asarray(x_out, dtype=float))
    if n_iter is None:
        n_iter = min(9, int(np.log(1e7) / np.log(5)))
    return _iterate_mixed_direct(
        5, [(3, 2.0), (2, -3.0)], (0.0, 5.0), n_iter, x_out)


# ── Higher-order single-scale iteration ────────────────────────

def _iterate_single_higher_order(terms, support, n_cumsums, n_iter, x_out):
    """Single-scale iteration with multiple cumulative summations per level.

    Generalises _iterate_single_classic for n-th order FDEs where
    y^{(n)} = sum c_k y(a*x + b_k).  Each iteration level performs
    one extension step followed by *n_cumsums* cumulative summations
    (as opposed to 1 for first-order equations).

    The derivative sequence is captured before the *last* cumsum of
    the final level, so that the returned dy corresponds to the first
    derivative of y.
    """
    a = terms[0][0]
    L0, base_shifts, coeffs = _compute_L0_and_shifts(terms, support)

    if n_iter is None:
        n_iter = _auto_n_iter(a, L0)

    seq = np.zeros(L0, dtype=np.float64)
    seq[0] = 1.0

    deriv_seq = None
    for step in range(n_iter):
        L = len(seq)
        new_L = a * L
        new_seq = np.zeros(new_L, dtype=np.float64)

        scale_factor = L // L0
        for c, bs in zip(coeffs, base_shifts):
            start = bs * scale_factor
            end = start + L
            if end <= new_L:
                new_seq[start:end] += c * seq
            else:
                n_fit = new_L - start
                if n_fit > 0:
                    new_seq[start:new_L] += c * seq[:n_fit]

        # Apply n_cumsums cumulative summations
        for cs_idx in range(n_cumsums):
            if step == n_iter - 1 and cs_idx == n_cumsums - 1:
                deriv_seq = new_seq.copy()
            new_seq = np.cumsum(new_seq)

        seq = new_seq

    if x_out is not None:
        return _seq_to_functions(seq, deriv_seq, support, x_out)
    return seq, deriv_seq, support


# ── 2nd-order trigonometric iteration ──────────────────────────

def _iterate_trig_order2(kappa_sq, terms, support, n_iter, x_out,
                         init_fn=None):
    """Iteration for 2nd-order trigonometric FDEs.

    Solves  y''(x) + kappa^2 y(x) = sum c_k y(a*x + b_k)
    by iterating:
        1. Compute residual r(x) = -kappa^2 * y(x) + sum c_k y(a*x + b_k)
           (this is y''(x))
        2. First cumulative summation:  y'(x) = cumsum(r)
        3. Second cumulative summation: y(x) = cumsum(y')
        4. Boundary correction & normalisation

    Parameters
    ----------
    kappa_sq : float
        kappa^2 in the LHS operator y'' + kappa^2 y.
    terms : list of (int, float, float)
        RHS terms (a_k, b_k, c_k).
    init_fn : callable or None
        Initial guess f(x).  If None, uses cos(kappa*x) * hat.
    """
    left, right = support
    W = right - left

    if n_iter is None:
        n_iter = 12

    # Initial grid
    N = 16
    x_grid = np.linspace(left, right, N + 1)

    # Initial approximation
    kappa = np.sqrt(kappa_sq)
    if init_fn is not None:
        seq = np.array([init_fn(xi) for xi in x_grid])
    else:
        seq = np.cos(kappa * x_grid) * np.maximum(0, 1 - np.abs(
            (x_grid - (left + right) / 2) / (W / 2)))

    # Normalise initial
    integral = np.trapezoid(seq, x_grid)
    if abs(integral) > 1e-15:
        seq /= integral

    deriv_seq = None
    for step in range(n_iter):
        N2 = 2 * N
        h2 = W / N2
        x2 = np.linspace(left, right, N2 + 1)

        # Interpolate current y onto finer grid
        y_interp = np.interp(x2, x_grid, seq)

        # Evaluate RHS:  sum c_k y(a*x + b_k)
        rhs = np.zeros(N2 + 1)
        for a_k, b_k, c_k in terms:
            arg = a_k * x2 + b_k
            rhs += c_k * np.interp(arg, x_grid, seq, left=0.0, right=0.0)

        # y'' = -kappa^2 * y + RHS
        ypp = -kappa_sq * y_interp + rhs

        # First integration (Simpson-like via cumulative trapezoid): y'
        yp = np.zeros(N2 + 1)
        for j in range(1, N2 + 1):
            yp[j] = yp[j - 1] + h2 * (ypp[j - 1] + ypp[j]) / 2

        # Second integration: y
        y_new = np.zeros(N2 + 1)
        for j in range(1, N2 + 1):
            y_new[j] = y_new[j - 1] + h2 * (yp[j - 1] + yp[j]) / 2

        # Boundary correction: subtract linear trend so y(left)=y(right)=0
        drift = y_new[-1]
        for j in range(N2 + 1):
            y_new[j] -= drift * j / N2

        # Normalise
        integral = np.trapezoid(y_new, x2)
        if abs(integral) > 1e-15:
            y_new /= integral

        if step == n_iter - 1:
            deriv_seq = yp / integral if abs(integral) > 1e-15 else yp

        seq = y_new
        x_grid = x2
        N = N2

    if x_out is not None:
        x_out = np.atleast_1d(np.asarray(x_out, dtype=float))
        y = np.interp(x_out, x_grid, seq)
        dy = np.interp(x_out, x_grid, deriv_seq)
        mask = (x_out < left) | (x_out > right)
        y[mask] = 0.0
        dy[mask] = 0.0
        return y, dy
    return seq, deriv_seq, support


# ── Convenience wrappers: new families ─────────────────────────

def chan(x_out, a=3, n=2, n_iter=None):
    """ch_{a,n}(x): n-fold self-convolution of h_a(x).

    FDE: y^{(n)}(x) = (a^{n+1}/2^n) sum_{k=0}^{n} C(n,k)(-1)^k y(ax + n-2k)
    Support: [-n/(a-1), n/(a-1)].
    """
    from math import comb
    x_out = np.atleast_1d(np.asarray(x_out, dtype=float))
    a_int = int(a)
    if a_int != a or a_int <= 1:
        raise ValueError("integer dilation greater than one required; use solve_fde for real scales")
    supp_half = n / (a - 1.0)

    terms = [(a_int, float(n - 2 * k), float((-1)**k * comb(n, k)))
             for k in range(n + 1)]

    return _iterate_single_higher_order(
        terms, (-supp_half, supp_half), n, n_iter, x_out)


def fipan(x_out, a=3, n=1, n_iter=None):
    """fip_{a,n}(x) = h_a(x) * Theta_{n-1}(x).

    Computed by iterating h_a on a dense grid, then convolving with
    the B-spline Theta_{n-1}(x). For a=2 this reduces to fup_n and
    is handled via the polynomial approach.
    Support: [-l/2, l/2] where l = n + 2/(a-1).
    """
    x_out = np.atleast_1d(np.asarray(x_out, dtype=float))
    a_int = int(a)
    if a_int != a or a_int <= 1:
        raise ValueError("integer dilation greater than one required; use solve_fde for real scales")

    if a_int == 2:
        # For a=2, fip_{2,n} = fup_n, use direct polynomial method
        return fupn(x_out, n=n, n_iter=n_iter)

    # Compute h_a on a dense internal grid
    ha_half = 1.0 / (a - 1)
    n_grid = 4000
    x_ha = np.linspace(-ha_half, ha_half, n_grid)
    y_ha, dy_ha = ha(x_ha, a=a, n_iter=n_iter)
    dx = x_ha[1] - x_ha[0]

    # Convolve h_a with Theta_{n-1} = Theta_0 * ... * Theta_0 (n times)
    # Theta_0 = chi_{[-1/2, 1/2]}: rectangular kernel of width 1
    n_rect = max(1, int(round(1.0 / dx)))   # samples for one Theta_0
    rect = np.ones(n_rect) * dx             # discrete rectangular kernel

    conv = y_ha.copy()
    conv_deriv = dy_ha.copy()
    for _ in range(n):
        conv = np.convolve(conv, rect, mode='full')
        conv_deriv = np.convolve(conv_deriv, rect, mode='full')

    # Output grid spans h_a support + n * (Theta_0 half-width)
    x_conv = np.linspace(-ha_half - n / 2.0,
                         ha_half + n / 2.0, len(conv))

    # Interpolate onto output points
    y_out = np.interp(x_out, x_conv, conv, left=0.0, right=0.0)
    dy_out = np.interp(x_out, x_conv, conv_deriv, left=0.0, right=0.0)

    return y_out, dy_out


def gkh(x_out, kappa=3.0, h=1.0, n_iter=None):
    """g_{kappa,h}(x): trigonometric atomic function.

    FDE: y'' + kappa^2 y = a g(3x+2h) - b g(3x) + a g(3x-2h)
    where a = (3/2) kappa^2 / (1 - cos(2 kappa h / 3)),
          b = 2a cos(2 kappa h / 3).
    Support: [-h, h].  Scale factor 3.
    """
    x_out = np.atleast_1d(np.asarray(x_out, dtype=float))
    kappa_sq = kappa ** 2
    arg = 2 * kappa * h / 3
    cos_arg = np.cos(arg)
    a_coeff = 1.5 * kappa_sq / (1 - cos_arg)
    b_coeff = 2 * a_coeff * cos_arg

    terms = [(3, 2 * h, a_coeff),
             (3, 0.0, -b_coeff),
             (3, -2 * h, a_coeff)]

    return _iterate_trig_order2(
        kappa_sq, terms, (-h, h), n_iter, x_out)


def la_func(x_out, n_iter=None):
    """la(x): trigonometric atomic function.

    FDE: y''(x) + y(x) = y(2x + pi) + y(2x - pi).
    Support: [-pi, pi].  Scale factor 2.
    """
    x_out = np.atleast_1d(np.asarray(x_out, dtype=float))

    terms = [(2, np.pi, 1.0),
             (2, -np.pi, 1.0)]

    return _iterate_trig_order2(
        1.0, terms, (-np.pi, np.pi), n_iter, x_out)


# ── 1st-order exponential iteration ─────────────────────────

def _iterate_exp_order1(lambda_coeff, terms, support, n_iter, x_out,
                        init_fn=None):
    """Iteration for 1st-order exponential FDEs.

    Solves  y'(x) = lambda*y(x) + sum c_k y(a_k*x + b_k)
    by iterating:
        1. Compute RHS = lambda*y(x) + sum c_k y(a_k*x + b_k)  (= y')
        2. Integrate via cumulative trapezoid: y_new = cumtrapz(RHS)
        3. Boundary correction & normalisation

    Parameters
    ----------
    lambda_coeff : float
        Coefficient of y(x) on the RHS (e.g. ln(a) for eup_a).
    terms : list of (int, float, float)
        RHS terms (a_k, b_k, c_k).
    init_fn : callable or None
        Initial guess f(x).  If None, uses exp(lambda*x/2) * hat.
    """
    left, right = support
    W = right - left

    if n_iter is None:
        n_iter = 14

    N = 16
    x_grid = np.linspace(left, right, N + 1)

    if init_fn is not None:
        seq = np.array([init_fn(xi) for xi in x_grid])
    else:
        seq = np.exp(lambda_coeff * x_grid / 2) * np.maximum(0, 1 - np.abs(
            (x_grid - (left + right) / 2) / (W / 2)))

    integral = np.trapezoid(seq, x_grid)
    if abs(integral) > 1e-15:
        seq /= integral

    deriv_seq = None
    for step in range(n_iter):
        N2 = 2 * N
        h2 = W / N2
        x2 = np.linspace(left, right, N2 + 1)

        y_interp = np.interp(x2, x_grid, seq)

        # RHS = lambda*y(x) + sum c_k y(a_k*x + b_k)
        rhs = lambda_coeff * y_interp
        for a_k, b_k, c_k in terms:
            arg = a_k * x2 + b_k
            rhs += c_k * np.interp(arg, x_grid, seq, left=0.0, right=0.0)

        # Integration: y = cumulative integral of rhs (= y')
        y_new = np.zeros(N2 + 1)
        for j in range(1, N2 + 1):
            y_new[j] = y_new[j - 1] + h2 * (rhs[j - 1] + rhs[j]) / 2

        # Normalise
        integral = np.trapezoid(y_new, x2)
        if abs(integral) > 1e-15:
            y_new /= integral

        if step == n_iter - 1:
            deriv_seq = rhs / integral if abs(integral) > 1e-15 else rhs

        seq = y_new
        x_grid = x2
        N = N2

    if x_out is not None:
        x_out = np.atleast_1d(np.asarray(x_out, dtype=float))
        y = np.interp(x_out, x_grid, seq)
        dy = np.interp(x_out, x_grid, deriv_seq)
        mask = (x_out < left) | (x_out > right)
        y[mask] = 0.0
        dy[mask] = 0.0
        return y, dy
    return seq, deriv_seq, support


# ── Exponential AF wrappers ──────────────────────────────────

def eupa(x_out, a=2.0, n_iter=None):
    """eup_a(x): exponential atomic function.

    FDE: y'/ln(a) - y = [y(2x+1) - a*y(2x-1)] / (a-1)
    Rearranged: y' = w*y + ac*y(2x+1) - bc*y(2x-1)
    where w = ln(a), ac = w*exp(-w/2)/sinh(w/2), bc = ac*exp(w).
    Support [-1, 1].
    """
    x_out = np.atleast_1d(np.asarray(x_out, dtype=float))
    if not np.isfinite(a) or a <= 1:
        raise ValueError('a must be finite and greater than one')
    if a == 1:
        return up(x_out, n_iter=18 if n_iter is None else n_iter)
    w = np.log(a)
    shw2 = np.sinh(w / 2)
    ac = w * np.exp(-w / 2) / shw2
    bc = ac * np.exp(w)

    terms = [(2, 1, ac), (2, -1, -bc)]

    return _iterate_exp_order1(
        w, terms, (-1.0, 1.0), n_iter, x_out,
        init_fn=lambda xi: max(0, 1 - abs(xi)) * np.exp(w * xi / 2))


def hupa(x_out, a=2.0, n_iter=None):
    """hup_a(x) = eup_a * eup_a(-x). Support [-2, 2]."""
    x_out = np.atleast_1d(np.asarray(x_out, dtype=float))
    if not np.isfinite(a) or a <= 1:
        raise ValueError('a must be finite and greater than one')

    n_grid = 4000
    x_ea = np.linspace(-1, 1, n_grid)
    y_ea, dy_ea = eupa(x_ea, a=a, n_iter=n_iter)
    dx = x_ea[1] - x_ea[0]

    reflected = y_ea[::-1] * dx
    conv = np.convolve(y_ea, reflected, mode='full')
    conv_deriv = np.convolve(dy_ea, reflected, mode='full')

    x_conv = np.linspace(-2, 2, len(conv))

    y_out = np.interp(x_out, x_conv, conv, left=0.0, right=0.0)
    dy_out = np.interp(x_out, x_conv, conv_deriv, left=0.0, right=0.0)

    return y_out, dy_out


def scupa(x_out, a=0.5, n_iter=None):
    """scup_a(x): harmonic atomic function.

    FDE: y''/(4*pi^2*a^2) + y = [y(2x+2) - 2*cos(2*pi*a)*y(2x) + y(2x-2)]
                                 / (1 - cos(2*pi*a))
    Rearranged: y'' + kappa^2*y = c*[y(2x+2) - 2*cos(2*pi*a)*y(2x) + y(2x-2)]
    where kappa = 2*pi*a, c = kappa^2 / (1 - cos(2*pi*a)).
    Support [-2, 2].
    """
    x_out = np.atleast_1d(np.asarray(x_out, dtype=float))
    kappa = 2 * np.pi * a
    kappa_sq = kappa ** 2
    cos2pa = np.cos(2 * np.pi * a)
    c = 2 / np.sinc(a)**2

    terms = [(2, 2.0, c),
             (2, 0.0, -2*c*cos2pa),
             (2, -2.0, c)]

    return _iterate_trig_order2(
        kappa_sq, terms, (-2.0, 2.0), n_iter, x_out)
