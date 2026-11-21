import math
import numpy as np

from ._exact_decomposition import exact, _reciprocal_moment_series
from ._exppoly import ExpPoly, cos, exp, sin
from ._generalized_taylor import GeneralizedTaylorSeries, generalized_taylor


def moments(phi, max_order, support, n_points=8001):
    """Numerical moments mu_k = int x^k phi(x) dx, k=0..max_order."""
    if max_order < 0:
        raise ValueError("max_order must be >= 0")
    left, right = support
    if not right > left:
        raise ValueError("support must satisfy left < right")
    x = np.linspace(left, right, int(n_points))
    y = np.asarray(phi(x), dtype=float)
    mu = np.zeros(max_order + 1, dtype=float)
    for k in range(max_order + 1):
        mu[k] = np.trapezoid((x ** k) * y, x)
    return mu


def appell_polynomial_coeffs(mu, degree):
    """Appell polynomial coefficients from moments (ascending powers).

    Uses generating function:
        sum A_n(x) t^n/n! = exp(tx) / M(t),
        M(t) = sum mu_n t^n / n!
    """
    if degree < 0:
        raise ValueError("degree must be >= 0")
    mu = np.asarray(mu, dtype=float)
    if len(mu) < degree + 1:
        raise ValueError("mu must contain moments up to requested degree")
    if abs(mu[0]) < 1e-15:
        raise ValueError("mu[0] must be non-zero")

    q = _reciprocal_moment_series(mu[:degree + 1])

    nfac = float(math.factorial(degree))
    coeffs = np.zeros(degree + 1, dtype=float)  # ascending in x
    for r in range(degree + 1):
        coeffs[r] = nfac * q[degree - r] / math.factorial(r)
    return coeffs


def eval_poly_asc(coeffs, x):
    """Evaluate polynomial with ascending coefficients."""
    coeffs = np.asarray(coeffs)
    x = np.asarray(x)
    y = np.zeros_like(x, dtype=float)
    p = np.ones_like(x, dtype=float)
    for a in coeffs:
        y += a * p
        p *= x
    return y


def shift_matrix(phi, x, h, k_values):
    """Matrix A_ij = phi(x_i - k_j*h)."""
    x = np.atleast_1d(np.asarray(x, dtype=float))
    k_values = np.asarray(k_values, dtype=float)
    return np.column_stack([np.asarray(phi(x - k * h), dtype=float) for k in k_values])


def decompose_function_by_shifts(func, phi, h, interval, k_min, k_max,
                                 n_samples=4001, ridge=0.0):
    """Approximate f(x) by sum_k c_k phi(x-kh) on interval via least squares."""
    if k_max < k_min:
        raise ValueError("k_max must be >= k_min")
    left, right = interval
    if not right > left:
        raise ValueError("interval must satisfy left < right")
    if h <= 0:
        raise ValueError("h must be > 0")

    x = np.linspace(left, right, int(n_samples))
    y = np.asarray(func(x))
    if y.shape != x.shape:
        raise ValueError('func must return one value per sample')
    complex_target = np.iscomplexobj(y)
    dtype = complex if complex_target else float
    y = y.astype(dtype, copy=False)

    k_values = np.arange(int(k_min), int(k_max) + 1, dtype=float)
    A = shift_matrix(phi, x, h, k_values)

    if ridge > 0:
        m = A.shape[1]
        A_aug = np.vstack([A, np.sqrt(ridge) * np.eye(m)])
        y_aug = np.concatenate([y, np.zeros(m, dtype=dtype)])
        coeffs, *_ = np.linalg.lstsq(A_aug, y_aug, rcond=None)
    else:
        coeffs, *_ = np.linalg.lstsq(A, y, rcond=None)

    recon = A @ coeffs
    err = recon - y

    return {
        "k": k_values.astype(int),
        "coeffs": coeffs,
        "x": x,
        "target": y,
        "recon": recon,
        "max_abs_error": float(np.max(np.abs(err))),
        "l2_error": float(np.sqrt(np.mean(np.abs(err) ** 2))),
    }


def decompose_polynomial_by_shifts(degree, phi, h, interval, k_min, k_max,
                                   n_samples=4001, ridge=0.0):
    """Least-squares decomposition of x^degree by basis shifts."""
    if degree < 0:
        raise ValueError("degree must be >= 0")

    def poly_fn(x):
        return x ** degree

    return decompose_function_by_shifts(
        func=poly_fn,
        phi=phi,
        h=h,
        interval=interval,
        k_min=k_min,
        k_max=k_max,
        n_samples=n_samples,
        ridge=ridge,
    )
