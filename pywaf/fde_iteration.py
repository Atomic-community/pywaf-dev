"""Stateful iteration of functional differential equations."""

import numpy as np

from .fde import FDESpec, _normalization, _unset_normalization
from .fast_af import FastAF


class FDEIteration:
    """Reusable iteration of an FDE with cached sequences and evaluators.

    The input can be a numeric/symbolic ``FDESpec`` or a ``FamilySpec`` from a
    canonical family. The two iteration backends are the discrete algorithm in
    ``iterative`` and the spline cascade in ``FastAF``.
    """

    def __init__(self, spec, *, n_grid=16385,
                 quadrature='simpson', quadrature_order=4,
                 interpolation='cubic', normalize=_unset_normalization, initial=None):
        if interpolation != 'cubic':
            raise ValueError("Only cubic interpolation is currently implemented")
        if isinstance(spec, FDESpec) and not (spec.is_pure_derivative or spec.is_helmholtz):
            raise ValueError('This iteration requires the operator backend')
        normalize = _normalization(spec, normalize, 'area')
        if normalize not in ('area', None):
            raise ValueError("normalize must be 'area' or None")
        if n_grid < 3 or int(n_grid) != n_grid:
            raise ValueError('n_grid must be an integer of at least three')
        if quadrature not in ('simpson', 'gauss'):
            raise ValueError("quadrature must be 'simpson' or 'gauss'")

        self.spec = spec
        self.n_grid = int(n_grid)
        self.quadrature = quadrature
        self.quadrature_order = quadrature_order
        self.interpolation = interpolation
        self.normalize = normalize
        self.initial = initial
        self._splines = {}
        self._representations = {}

        if isinstance(spec, FDESpec):
            if not (spec.is_pure_derivative or spec.is_helmholtz):
                raise ValueError('This iteration supports only D**r and D**2+kappa**2; use the operator backend')
            self.terms = spec.terms
            self.support = spec.support
            self.order = spec.order
            self.kappa_sq = spec.kappa_sq
            self._rhs = spec.rhs
        else:
            self.terms = spec.fde_terms
            self.support = spec.support
            self.order = spec.fde_order
            self.kappa_sq = 0
            self._rhs = spec.fde_rhs
            if self._rhs is None and self.terms is not None:
                self._rhs = FDESpec(self.terms, self.support,
                                    order=self.order, kappa_sq=self.kappa_sq).rhs
        if self._rhs is None:
            raise ValueError('The FDE iteration requires an RHS; terms are needed only by the iterative backend')

    def _grid(self):
        return np.linspace(float(self.support[0]), float(self.support[1]), self.n_grid)

    def perfect_splines(self, n, *, method='iterative'):
        """Return ``(values, first_derivative, support)`` for iterate ``sigma_n``."""
        if n < 0 or int(n) != n:
            raise ValueError('n must be a nonnegative integer')
        n = int(n)
        key = n, method, self.n_grid, self.quadrature, self.quadrature_order, self.normalize, id(self.initial)
        if key in self._splines:
            values, derivative, support = self._splines[key]
            return values.copy(), derivative.copy(), support

        if method == 'iterative':
            if self.terms is None:
                raise ValueError('The iterative backend requires FDE terms')
            if self.initial is not None:
                raise ValueError('A custom initial function is supported only by the cascade backend')
            from . import iterative
            values, derivative = iterative.iterate_af(
                self.spec if isinstance(self.spec, FDESpec) else FDESpec(
                    self.terms, self.support, order=self.order, kappa_sq=self.kappa_sq),
                n_iter=n,
                x_out=self._grid(),
                normalize=self.normalize,
            )
            result = values, derivative, self.support
        elif method == 'cascade':
            representation = self.fast_representation(n, method='cascade')
            grid = self._grid()
            result = representation(grid), representation.derivative(grid, 1), self.support
        else:
            raise ValueError("method must be 'iterative' or 'cascade'")
        self._splines[key] = (result[0].copy(), result[1].copy(), result[2])
        return result[0].copy(), result[1].copy(), result[2]

    def fast_representation(self, n, *, method='cascade'):
        """Return a cached ``FastAF`` evaluator for the selected iterate."""
        if n < 0 or int(n) != n:
            raise ValueError('n must be a nonnegative integer')
        n = int(n)
        key = n, method, self.n_grid, self.quadrature, self.quadrature_order, self.normalize, id(self.initial)
        if key in self._representations:
            return self._representations[key]

        if method == 'cascade':
            previous = self.fast_representation(n-1, method=method) if n else None
            seed = previous if previous is not None else self.initial
            steps = 1 if previous is not None else 0
            if isinstance(self.spec, FDESpec):
                representation = FastAF.from_fde(
                    self.spec, n_iter=steps, n_grid=self.n_grid,
                    normalize=self.normalize, quadrature=self.quadrature,
                    quadrature_order=self.quadrature_order, initial=seed)
            else:
                representation = FastAF.from_rhs(
                    self._rhs, self.order, self.support, n_iter=steps,
                    n_grid=self.n_grid, normalize=self.normalize,
                    quadrature=self.quadrature, quadrature_order=self.quadrature_order,
                    initial=seed, fde_terms=self.terms)
            if previous is not None:
                representation._previous = previous
        elif method == 'iterative':
            values, _, _ = self.perfect_splines(n, method='iterative')
            representation = FastAF(
                self._grid(), values, self.support,
                fde_terms=self.terms, fde_order=self.order, kappa_sq=self.kappa_sq,
                normalization=self.normalize, use_fde_derivatives=False)
        else:
            raise ValueError("method must be 'cascade' or 'iterative'")
        self._representations[key] = representation
        return representation

    def evaluate(self, x, n=10, *, derivative=0, method='cascade'):
        """Evaluate the selected iterate or an arbitrary-order derivative."""
        if method == 'iterative' and derivative == 1:
            _, slopes, _ = self.perfect_splines(n, method=method)
            points = np.asarray(x, dtype=float)
            result = np.interp(points.reshape(-1), self._grid(), slopes, left=0, right=0).reshape(points.shape)
            return result.item() if points.ndim == 0 else result
        representation = self.fast_representation(n, method=method)
        return representation.derivative(x, derivative)
