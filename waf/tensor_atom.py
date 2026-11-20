"""Tensor products of one-dimensional atomic functions."""

import numpy as np

from .dyadic import _integer, fupn_dyadic, upm_dyadic
from .kernel import AtomicKernel


class TensorAtom:
    """Tensor product with one factor per coordinate axis.

    Use ``"up"`` for an up factor and ``("fup", n)`` for a factor fup_n
    with nonnegative integer n. For example, ``TensorAtom("up", ("fup", 2))``
    represents ``up(x) * fup_2(y)``.
    """

    def __init__(self, *factors):
        if not factors:
            raise ValueError('at least one factor is required')
        orders = []
        for factor in factors:
            if isinstance(factor, str) and factor == 'up':
                orders.append(0)
            elif (isinstance(factor, tuple) and len(factor) == 2
                  and isinstance(factor[0], str) and factor[0] == 'fup'):
                orders.append(_integer(factor[1], 'fup order', 0))
            else:
                raise ValueError('each factor must be "up" or ("fup", n)')
        self._orders = tuple(orders)

    @property
    def ndim(self):
        """Number of coordinate axes."""
        return len(self._orders)

    def _per_axis(self, values, name):
        try:
            values = tuple(values)
        except TypeError as error:
            raise ValueError(f'{name} must contain one entry per axis') from error
        if len(values) != self.ndim:
            raise ValueError(f'{name} must contain one entry per axis')
        return values

    def __call__(self, points, *, derivative=None):
        """Evaluate at a point or a batch with shape ``(..., ndim)``.

        A single point returns a float. A batch returns an array with the
        leading shape of ``points``. Pass a tuple of nonnegative derivative
        orders, one per axis, to evaluate a mixed partial derivative.
        """
        points = np.asarray(points, dtype=object)
        if points.ndim == 0 or points.shape[-1] != self.ndim:
            raise ValueError(f'points must have shape (..., {self.ndim})')
        if derivative is None:
            derivative = (0,) * self.ndim
        derivative = tuple(_integer(order, 'derivative order', 0)
                           for order in self._per_axis(derivative, 'derivative'))

        values = np.ones(points.shape[:-1], dtype=object)
        for axis, (n, order) in enumerate(zip(self._orders, derivative)):
            samples, _ = AtomicKernel.fipan_controlled(
                points[..., axis], n=n, derivative=order, rational=True,
            )
            values *= samples
        values = values.astype(float)
        return values.item() if values.ndim == 0 else values

    def dyadic_grid(self, numerators, levels, *, exact=False):
        """Evaluate on the Cartesian product of the axes k / 2**level.

        Supply one integer or iterable of integers and one level per axis.
        A scalar numerator denotes an axis of length one. The result is an
        ndarray in axis order, with Fraction entries when ``exact=True``.
        """
        numerators = self._per_axis(numerators, 'numerators')
        levels = self._per_axis(levels, 'levels')
        dtype = object if exact else float
        axes = []
        for n, nodes, level in zip(self._orders, numerators, levels):
            if n == 0:
                samples = upm_dyadic(nodes, level, exact=exact)
            else:
                samples = fupn_dyadic(nodes, level, n=n, exact=exact)
            axes.append(np.array(samples, dtype=dtype, ndmin=1))

        values = axes[0]
        for axis in axes[1:]:
            values = np.multiply.outer(values, axis)
        return values
