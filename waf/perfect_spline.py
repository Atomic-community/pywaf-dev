import numpy as np

from .kernel import AtomicKernel as AK


def _cumtrapz_left(x, y):
    """Cumulative trapezoidal integral from x[0] to x[i]."""
    out = np.zeros_like(y, dtype=float)
    dx = np.diff(x)
    out[1:] = np.cumsum(0.5 * (y[1:] + y[:-1]) * dx)
    return out


def _indicator_sigma0(x, support):
    left, right = support
    y = np.zeros_like(x, dtype=float)
    mask = (x > left) & (x < right)
    if right <= left:
        return y
    y[mask] = 1.0 / (right - left)
    return y


def sigma_from_rhs(x_out, n, rhs_fn, support=(-1.0, 1.0),
                   sigma0="indicator", n_grid=4097, normalise=True):
    """Construct perfect spline sequence by repeated operator integration.

    Builds sigma_n = L_R^n sigma_0, where
        L_R[psi](x) = int_{support[0]}^x R[psi](t) dt

    Parameters
    ----------
    x_out : array-like
        Points where sigma_n is returned.
    n : int
        Iteration index (n >= 0).
    rhs_fn : callable
        Signature rhs_fn(eval_psi, x) -> ndarray, where eval_psi(z)
        evaluates current psi at points z with zero continuation
        outside support.
    support : tuple(float, float)
        Support interval.
    sigma0 : "indicator" or callable
        Initial function on support.
    n_grid : int
        Internal uniform grid size for iterations.
    normalise : bool
        Renormalise integral of each iterate to 1.
    """
    if n < 0:
        raise ValueError("n must be >= 0")
    if n_grid < 5:
        raise ValueError("n_grid must be >= 5")

    left, right = support
    if not right > left:
        raise ValueError("support must satisfy left < right")

    x_out = np.atleast_1d(np.asarray(x_out, dtype=float))
    xg = np.linspace(left, right, int(n_grid))

    if sigma0 == "indicator":
        sigma = _indicator_sigma0(xg, support)
    elif callable(sigma0):
        sigma = np.asarray(sigma0(xg), dtype=float)
    else:
        raise ValueError('sigma0 must be "indicator" or callable')

    for _ in range(n):
        def eval_psi(z):
            z = np.asarray(z, dtype=float)
            return np.interp(z, xg, sigma, left=0.0, right=0.0)

        rhs = np.asarray(rhs_fn(eval_psi, xg), dtype=float)
        sigma = _cumtrapz_left(xg, rhs)

        if normalise:
            integ = np.trapezoid(sigma, xg)
            if abs(integ) > 1e-15:
                sigma = sigma / integ

    y = np.interp(x_out, xg, sigma, left=0.0, right=0.0)
    return y


def sigma_from_rhs_order(x_out, n, rhs_fn, order=1, support=(-1.0, 1.0),
                         sigma0="indicator", n_grid=4097, normalise=True):
    """Perfect spline sequence with ``order`` cumulative integrations.

    Builds sigma_n = (L_R^{order})^n sigma_0, where one iteration step is:
        rhs = R[sigma], then ``order`` cumulative trapezoidal integrations.
    """
    if order < 1:
        raise ValueError("order must be >= 1")
    if n < 0:
        raise ValueError("n must be >= 0")
    if n_grid < 5:
        raise ValueError("n_grid must be >= 5")

    left, right = support
    if not right > left:
        raise ValueError("support must satisfy left < right")

    x_out = np.atleast_1d(np.asarray(x_out, dtype=float))
    xg = np.linspace(left, right, int(n_grid))

    if sigma0 == "indicator":
        sigma = _indicator_sigma0(xg, support)
    elif callable(sigma0):
        sigma = np.asarray(sigma0(xg), dtype=float)
    else:
        raise ValueError('sigma0 must be "indicator" or callable')

    for _ in range(n):
        def eval_psi(z):
            z = np.asarray(z, dtype=float)
            return np.interp(z, xg, sigma, left=0.0, right=0.0)

        cur = np.asarray(rhs_fn(eval_psi, xg), dtype=float)
        for _ in range(order):
            cur = _cumtrapz_left(xg, cur)
        sigma = cur

        if normalise:
            integ = np.trapezoid(sigma, xg)
            if abs(integ) > 1e-15:
                sigma = sigma / integ

    y = np.interp(x_out, xg, sigma, left=0.0, right=0.0)
    return y


def sigma_up(x_out, n=1, n_grid=4097):
    """Perfect spline sigma_n for up-family: sigma_n = L^n sigma_0."""

    def rhs_up(eval_psi, x):
        return 2.0 * (eval_psi(2.0 * x + 1.0) - eval_psi(2.0 * x - 1.0))

    return sigma_from_rhs(
        x_out=x_out,
        n=n,
        rhs_fn=rhs_up,
        support=(-1.0, 1.0),
        sigma0="indicator",
        n_grid=n_grid,
        normalise=True,
    )


def sigma_upm(x_out, n=1, m=2, n_grid=4097):
    """Perfect splines for up_m family (first-order FDE)."""
    a = 2.0 * m

    def rhs_upm(eval_psi, x):
        out = np.zeros_like(x, dtype=float)
        for k in range(1, m + 1):
            out += eval_psi(a * x + (2.0 * m - 2.0 * k + 1.0))
        for k in range(1, m + 1):
            out -= eval_psi(a * x - (2.0 * k - 1.0))
        return 2.0 * out

    return sigma_from_rhs(
        x_out=x_out,
        n=n,
        rhs_fn=rhs_upm,
        support=(-1.0, 1.0),
        sigma0="indicator",
        n_grid=n_grid,
        normalise=True,
    )


def sigma_ha(x_out, n=1, a=3, n_grid=4097):
    """Perfect splines for h_a family (first-order FDE)."""
    half = 1.0 / (a - 1.0)
    coef = 0.5 * (a ** 2)

    def rhs_ha(eval_psi, x):
        return coef * (eval_psi(a * x + 1.0) - eval_psi(a * x - 1.0))

    return sigma_from_rhs(
        x_out=x_out,
        n=n,
        rhs_fn=rhs_ha,
        support=(-half, half),
        sigma0="indicator",
        n_grid=n_grid,
        normalise=True,
    )


def sigma_fupn(x_out, n=1, n_param=2, n_grid=4097):
    """Perfect splines for fup_n family (first-order FDE)."""
    # Polynomial (z-1)(z+1)^(n_param+1), descending powers.
    poly = np.array([1.0, -1.0], dtype=float)
    for _ in range(n_param + 1):
        poly = np.convolve(poly, [1.0, 1.0])
    d = len(poly) - 1
    terms = [(2.0, d / 2.0 - k, float(poly[k]))
             for k in range(d + 1) if abs(poly[k]) > 1e-15]

    half = (n_param + 2.0) / 2.0

    def rhs_fupn(eval_psi, x):
        out = np.zeros_like(x, dtype=float)
        for a_k, b_k, c_k in terms:
            out += c_k * eval_psi(a_k * x + b_k)
        return out

    return sigma_from_rhs(
        x_out=x_out,
        n=n,
        rhs_fn=rhs_fupn,
        support=(-half, half),
        sigma0="indicator",
        n_grid=n_grid,
        normalise=True,
    )


def sigma_chan(x_out, n=1, a=3, order_n=2, n_grid=4097):
    """Perfect splines for ch_{a,order_n} family (order_n-th order FDE)."""
    from math import comb

    half = order_n / (a - 1.0)
    coef = (a ** (order_n + 1)) / (2.0 ** order_n)
    coeffs = [(((-1) ** k) * comb(order_n, k), float(order_n - 2 * k))
              for k in range(order_n + 1)]

    def rhs_chan(eval_psi, x):
        out = np.zeros_like(x, dtype=float)
        for ck, shift in coeffs:
            out += ck * eval_psi(a * x + shift)
        return coef * out

    return sigma_from_rhs_order(
        x_out=x_out,
        n=n,
        rhs_fn=rhs_chan,
        order=order_n,
        support=(-half, half),
        sigma0="indicator",
        n_grid=n_grid,
        normalise=True,
    )


def sigma_up_convergence(x_out, n_values, n_grid=4097, up_kwargs=None):
    """Return sigma_n and max error to up(x) for selected n values."""
    if up_kwargs is None:
        up_kwargs = {}

    x_out = np.atleast_1d(np.asarray(x_out, dtype=float))
    y_up = AK.up(x_out, **up_kwargs)
    out = []
    for n in n_values:
        y_sigma = sigma_up(x_out, n=int(n), n_grid=n_grid)
        err = float(np.max(np.abs(y_sigma - y_up)))
        out.append((int(n), y_sigma, err))
    return out
