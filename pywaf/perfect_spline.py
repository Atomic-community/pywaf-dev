"""Convergence diagnostics for perfect splines computed by ``FDEIteration``."""

import numpy as np

from .fde_iteration import FDEIteration
from . import polynomial


def convergence(spec, x_out, n_values, *, reference=None,
                n_grid=4097, nsum=100, nprod=10):
    """Return ``(n, values, max_error)`` for iterates of any canonical family.

    If no reference is supplied, the family's spectrum is used for a Fourier
    reference. A custom callable is useful when an independent reference exists.
    """
    x_out = np.atleast_1d(np.asarray(x_out, dtype=float))
    if reference is None:
        if spec.spectrum is None:
            raise ValueError('A spectrum or reference callable is required')
        reference = polynomial.evaluate(
            x_out, spec, method='fourier', nsum=nsum, nprod=nprod,
        )
    elif callable(reference):
        reference = np.asarray(reference(x_out), dtype=float)
    else:
        reference = np.asarray(reference, dtype=float)
    if reference.shape != x_out.shape:
        raise ValueError('reference must have the same shape as x_out')

    process = FDEIteration(spec, n_grid=n_grid)
    out = []
    for n in n_values:
        values = process.evaluate(x_out, n=int(n))
        error = float(np.max(np.abs(values-reference)))
        out.append((int(n), values, error))
    return out
