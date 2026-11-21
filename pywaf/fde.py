"""Describe linear functional differential equations and evaluate solutions."""

from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite
from numbers import Integral, Real
from types import MappingProxyType

import numpy as np

from ._fde_evaluation import advanced_pantograph_controlled, reflected_dyadic_bvp
from ._wrapped_dyadic import wrapped_dyadic_bvp, wrapped_dyadic_parameter


_unset_normalization = object()


def _normalization(spec, mode, default):
    if mode is _unset_normalization:
        if isinstance(spec, FDE):
            raise TypeError("Choose normalize='area' or normalize=None for a symbolic FDE")
        return default
    if mode not in ('area', None):
        raise ValueError("normalize must be 'area' or None")
    return mode


@dataclass(frozen=True)
class FDESpec:
    """Describe ``P(D)y = sum c*y(a*x+b)`` on a compact support.

    ``operator`` maps derivative orders to constant coefficients. Its leading
    coefficient is normalized to one. The simple cascades accept pure powers
    of D and D²+kappa²; other operators require the operator-matched backend.
    """

    terms: tuple[tuple[Real, Real, Real], ...]
    support: tuple[Real, Real]
    order: int = 1
    kappa_sq: Real = 0
    operator: Mapping[int, Real] | None = None

    def __post_init__(self):
        support = tuple(self.support)
        terms = tuple(tuple(term) for term in self.terms)
        if len(support) != 2 or not all(isinstance(x, Real) and isfinite(x) for x in support):
            raise ValueError('support must contain two finite real endpoints')
        if not support[0] < support[1]:
            raise ValueError('support endpoints must be increasing')
        if (not isinstance(self.order, Integral) or isinstance(self.order, bool) or self.order < 1):
            raise ValueError('order must be a positive integer')
        if not isinstance(self.kappa_sq, Real) or not isfinite(self.kappa_sq) or self.kappa_sq < 0:
            raise ValueError('kappa_sq must be a finite nonnegative real number')
        if self.kappa_sq and self.order != 2:
            raise ValueError('A nonzero kappa_sq requires a second-order equation')
        if not terms or any(len(term) != 3 for term in terms):
            raise ValueError('terms must contain (scale, shift, coefficient) triples')
        if any(not isinstance(x, Real) or not isfinite(x) for term in terms for x in term):
            raise ValueError('terms must contain finite real numbers')
        if any(a <= 1 for a, _, _ in terms):
            raise ValueError('term scales must be greater than 1')

        if self.operator is None:
            operator = {self.order: 1}
            if self.kappa_sq:
                operator[0] = self.kappa_sq
        else:
            operator = dict(self.operator)
        if any(not isinstance(k, Integral) or isinstance(k, bool) or k < 0 for k in operator):
            raise ValueError('operator orders must be nonnegative integers')
        if any(not isinstance(v, Real) or not isfinite(v) for v in operator.values()):
            raise ValueError('operator coefficients must be finite real numbers')
        operator = {int(k): v for k, v in operator.items() if v}
        if operator.get(self.order) != 1 or max(operator) != self.order:
            raise ValueError('operator must have unit leading coefficient at the specified order')
        helmholtz = (self.order == 2 and set(operator) <= {0, 2}
                     and operator.get(0, 0) >= 0)
        if self.kappa_sq and operator.get(0, 0) != self.kappa_sq:
            raise ValueError('kappa_sq is inconsistent with the differential operator')
        object.__setattr__(self, 'kappa_sq', operator.get(0, 0) if helmholtz else 0)
        object.__setattr__(self, 'operator', MappingProxyType(operator))
        object.__setattr__(self, 'terms', terms)
        object.__setattr__(self, 'support', support)

    @property
    def fde_operator(self):
        return self.operator

    @property
    def is_pure_derivative(self):
        return dict(self.operator) == {self.order: 1}

    @property
    def is_helmholtz(self):
        return (self.order == 2 and set(self.operator) <= {0, 2}
                and self.operator.get(0, 0) == self.kappa_sq)

    def rhs(self, evaluate, x):
        """Evaluate the specified right-hand side with a zero-extended callable."""
        x = np.asarray(x, dtype=float)
        return sum(float(c)*evaluate(float(a)*x+float(b)) for a, b, c in self.terms)


class FDE(FDESpec):
    """A linear FDE compiled from a symbolic equation."""

    @classmethod
    def from_equation(cls, equation, *, support):
        """Compile a constant-coefficient operator equation with affine shifts.

        The left-hand side is normalized by its leading derivative coefficient.
        Rational coefficients, scales and shifts are kept exact.
        """
        try:
            from sympy import Add, Derivative, Eq, Poly, Symbol, expand_mul, sympify
            from sympy.core.function import AppliedUndef
            from sympy.polys.polyerrors import PolynomialError
        except ImportError as error:
            raise ImportError('Install pywaf[symbolic] to use FDE.from_equation.') from error

        def real_number(expr):
            if not (expr.is_number and expr.is_real and expr.is_finite):
                raise ValueError('FDE constants must be finite real numbers')
            return Fraction(int(expr.p), int(expr.q)) if expr.is_Rational else float(expr)

        if not isinstance(equation, Eq):
            raise TypeError('equation must be a SymPy Eq')
        function = None
        x = None
        operator = {}
        for term in Add.make_args(expand_mul(equation.lhs)):
            derivatives = term.atoms(Derivative)
            if derivatives:
                if len(derivatives) != 1:
                    raise ValueError('Each left-hand term must contain one derivative')
                derivative, = derivatives
                current = derivative.expr
                order = int(derivative.variable_count[0][1])
                if len(derivative.variable_count) != 1:
                    raise ValueError('Differentiate with respect to one variable')
                target = derivative
            else:
                calls = term.atoms(AppliedUndef)
                if len(calls) != 1:
                    raise ValueError('Each left-hand term must contain y(x) or its derivative')
                current, = calls
                order = 0
                target = current
            if (not isinstance(current, AppliedUndef) or len(current.args) != 1
                    or not isinstance(current.args[0], Symbol)):
                raise ValueError('The left-hand side must contain derivatives of y(x)')
            if function is None:
                function, x = current, current.args[0]
            elif current != function:
                raise ValueError('The left-hand side must use one unknown function')
            if order and derivative.variable_count[0][0] != x:
                raise ValueError('Differentiate with respect to the argument of y')
            coefficient = term.coeff(target)
            if not coefficient or term != coefficient*target:
                raise ValueError('The left-hand side must be linear with constant coefficients')
            operator[order] = operator.get(order, 0)+real_number(coefficient)

        order = max(operator)
        coefficient = operator[order]
        if not coefficient:
            raise ValueError('The leading operator coefficient must be nonzero')
        operator = {k: value/coefficient for k, value in operator.items() if value}

        terms = []
        for term in Add.make_args(expand_mul(equation.rhs)):
            calls = term.atoms(AppliedUndef)
            if len(calls) != 1:
                raise ValueError('The right-hand side must be a linear combination of calls to y')
            call, = calls
            weight = term.coeff(call)
            if call.func != function.func or len(call.args) != 1 or not weight or term != weight*call:
                raise ValueError('The right-hand side must be a linear combination of calls to y')
            try:
                argument = Poly(call.args[0], x)
            except PolynomialError as error:
                raise ValueError('Each argument of y must be affine in x') from error
            if argument.degree() > 1:
                raise ValueError('Each argument of y must be affine in x')
            terms.append((real_number(argument.nth(1)), real_number(argument.nth(0)),
                          real_number(weight/coefficient)))
        endpoints = tuple(real_number(sympify(value, strict=True)) for value in support)
        kappa_sq = (operator.get(0, 0) if order == 2 and set(operator) <= {0, 2}
                    and operator.get(0, 0) >= 0 else 0)
        return cls(terms, endpoints, order=order, kappa_sq=kappa_sq, operator=operator)


def solve_fde(spec, x, *, method='auto', derivative=0, normalization=_unset_normalization,
              n_iter=10, n_grid=16385, quadrature='simpson', quadrature_order=8,
              initial=None, nsum=100, nprod=10, precision=60):
    """Evaluate a supported FDE or canonical family through one public entry.

    ``method='auto'`` selects a simple cascade, an operator-matched cascade,
    or Fourier evaluation according to the registered mathematical definition.
    Repeated simple iterations belong in ``FDEIteration``.
    """
    from .polynomial import FamilySpec

    if not isinstance(spec, (FDESpec, FamilySpec)):
        raise TypeError('spec must be an FDESpec or FamilySpec')
    if method == 'auto':
        if isinstance(spec, FDESpec):
            method = ('cascade' if spec.is_pure_derivative or spec.is_helmholtz
                      else 'operator')
        else:
            method = 'cascade' if spec.fde_rhs is not None else 'fourier'
    if method == 'fourier':
        normalization = _normalization(spec, normalization, 'area')
        if not isinstance(spec, FamilySpec):
            raise ValueError('The Fourier backend requires a FamilySpec with a registered spectrum')
        from .polynomial import evaluate

        values = evaluate(x, spec, method='fourier', derivative=derivative,
                          nsum=nsum, nprod=nprod)
        return values/spec.area if normalization == 'area' else values
    if method not in ('cascade', 'iterative', 'operator'):
        raise ValueError("method must be 'auto', 'cascade', 'iterative', 'operator', or 'fourier'")

    normalization = _normalization(spec, normalization, 'area')
    if method == 'operator':
        if not isinstance(spec, FDESpec):
            raise ValueError('The operator backend requires an FDESpec')
        from .operator_atom import OperatorAtom

        atom = OperatorAtom.from_fde(spec, method='cascade', precision=precision)
        values = atom.derivative(x, derivative)
        return values if normalization is None else values/atom.h

    from .fde_iteration import FDEIteration

    process = FDEIteration(
        spec, n_grid=n_grid, quadrature=quadrature,
        quadrature_order=quadrature_order, normalize=normalization, initial=initial,
    )
    return process.evaluate(x, n=n_iter, derivative=derivative, method=method)
