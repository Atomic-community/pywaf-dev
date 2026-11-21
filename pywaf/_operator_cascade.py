"""Spatial refinement of an operator atom on a uniform grid."""

import math
from collections import OrderedDict
from fractions import Fraction
from functools import cached_property

import numpy as np

from ._operator_controlled import (
    _FourierProduct, _bits, _context_lock, _tilted_weights, acb, arb, ctx,
    evaluate_polynomial, fmpq,
)


def _as_ball(value):
    return arb(fmpq(value.numerator, value.denominator))


# The eight nodes are -3,...,4 relative to the grid cell's left endpoint.
_offsets = tuple(range(-3, 5))
_denominators = [(-1)**(7-j) * math.factorial(j) * math.factorial(7-j) for j in range(8)]


def _stencil(fraction):
    factors = [fraction-offset for offset in _offsets]
    prefix = [arb(1)]
    for factor in factors:
        prefix.append(prefix[-1]*factor)
    suffix = arb(1)
    weights = [None] * 8
    for j in range(7, -1, -1):
        weights[j] = prefix[j]*suffix/_denominators[j]
        suffix *= factors[j]
    return weights


class _FirstKernel:
    """Green inverse of the first mask, a convolution of exponential boxes."""

    def __init__(self, roots, h, order, sign):
        roots = [(sign*acb(root), m) for root, m in roots.items()]
        self.h = h
        self.radius = order*h/2
        self.mask = [acb(1)]
        self.terms = []
        for j, (root, m) in enumerate(roots):
            z = root*h/2
            norm = h*(acb(0, 1)*z).sinc()
            left = (-z).exp()/norm
            right = -z.exp()/norm
            for _ in range(m):
                extended = [acb(0)] * (len(self.mask)+1)
                for k, value in enumerate(self.mask):
                    extended[k] += left*value
                    extended[k+1] += right*value
                self.mask = extended
            # Taylor coefficients of prod_{s != root}(root-s+t)^(-m_s).
            # They are the partial fractions of the causal Green function.
            series = [acb(1)] + [acb(0)]*(m-1)
            for k, (other, multiplicity) in enumerate(roots):
                if k == j:
                    continue
                delta = root-other
                factor = [delta**(-multiplicity)]
                for r in range(1, m):
                    factor.append(-factor[-1]*(multiplicity+r-1)/(r*delta))
                series = [sum(series[r]*factor[n-r] for r in range(n+1)) for n in range(m)]
            polynomial = [c/math.factorial(r) for r, c in enumerate(reversed(series))]
            self.terms.append((root, polynomial))

    def sample(self, x):
        value = acb(0)
        for j, weight in enumerate(self.mask):
            t = x+self.radius-j*self.h
            if t < 0:
                break
            green = sum((root*t).exp()*evaluate_polynomial(polynomial, t)
                        for root, polynomial in self.terms)
            if len(self.mask) == 2 and t.is_zero():
                green /= 2
            value += weight*green
        return value.real.mid()


def _compressed(values, scale, width):
    deposit = [arb(0)] * (2*width+1)
    center = len(values)//2
    for j, value in enumerate(values, -center):
        if value.is_zero():
            continue
        scaled = j*scale
        left = math.floor(float(scaled))
        if scaled == left:
            deposit[left+width] += value
        else:
            for offset, weight in zip(_offsets, _stencil(scaled-left)):
                deposit[left+offset+width] += value*weight
    return deposit


def _convolve(left, right, width):
    size = 1 << (len(left)+len(right)-2).bit_length()
    f = acb.dft(left + [arb(0)]*(size-len(left)))
    g = acb.dft(right + [arb(0)]*(size-len(right)))
    product = acb.dft([a*b for a, b in zip(f, g)], inverse=True)
    center = (len(left)+len(right)-2)//2
    return [value.real.mid() for value in product[center-width:center+width+1]]


class _CascadeTilt:
    def __init__(self, cascade, root):
        self.cascade = cascade
        self.root = acb(root)
        self.degree = cascade.atom.roots[root]-1
        self.normalizer, self.reciprocal = _tilted_weights(cascade.model, self.root, self.degree)
        self.phases = OrderedDict()

    def moments(self, phase):
        if phase not in self.phases:
            h = self.cascade.spacing
            radius = self.cascade.window
            first = math.ceil((-radius-phase)/h)
            last = math.floor((radius-phase)/h)
            moments = [acb(0)] * (self.degree+1)
            for k in range(first, last+1):
                coordinate = phase+k*h
                density = self.cascade.sample(coordinate)
                t = _as_ball(coordinate)
                term = (-self.root*t).exp()*density
                for r in range(len(moments)):
                    moments[r] += (-t)**r*term
            self.phases[phase] = [_as_ball(h)*m/self.normalizer for m in moments]
            if len(self.phases) > 512:
                self.phases.popitem(last=False)
        self.phases.move_to_end(phase)
        return self.phases[phase]


class OperatorCascade:
    """Degree-seven cascade with Arb midpoints as numerical grid samples."""

    # The numerical method has independent spatial discretization errors.
    check_reproduction = False

    def __init__(self, atom, precision):
        self.atom = atom
        self.bits = _bits(precision)
        self.spacing = Fraction.from_float(atom.h)
        self.step = Fraction.from_float(atom._cascade_step)
        dilation = Fraction.from_float(atom.a)
        self.radius = self.spacing*atom.order*dilation/(2*(dilation-1))
        self.grids = {}
        if atom._cascade_window is None:
            with _context_lock, ctx.workprec(self.bits):
                self.window = self._tail_window()
        else:
            self.window = min(self.radius, Fraction.from_float(atom._cascade_window))

    def _tail_window(self):
        h = _as_ball(self.spacing)
        roots = self.atom.roots
        i = acb(0, 1)
        # A conjugate pair has density proportional to
        # exp(Re(root)*x) * sin(Im(root)*(h-|x|))/Im(root), for |x| < h.
        if any(not abs(arb(root.imag))*h <= arb.pi() for root in roots):
            return self.radius
        first = min(roots, key=lambda root: (abs(root.imag), abs(root.real)))
        group_size = 2 if first.imag else 1
        mean = (i*self.model.series(acb(0), 1)[1]).real
        log_radius = max(arb(1), _as_ball(self.radius).upper()).log()
        log_budget = (arb(2)/arb(self.atom._cascade_tail_tol)).log()
        # Try several positive Chernoff parameters near the Gaussian scale.
        # Every candidate is a bound, so the search need not find the optimum.
        scale = (24*log_budget*(1-self.model.ratio**2)/self.atom.order).sqrt()/h
        parameters = [(scale*multiple).mid() for multiple in (0.5, 0.75, 1, 1.5, 2)]
        radius = _as_ball(self.spacing*self.atom.order/2).upper()
        for root, multiplicity in roots.items():
            if root.imag < 0:
                continue
            norm = self.model.value(-i*acb(root)).abs_lower()
            if not norm > 0:
                return self.radius
            allowance = log_budget + (multiplicity-1)*log_radius - norm.log()
            for sign in (-1, 1):
                candidates = []
                for parameter in parameters:
                    t = -arb(root.real) + sign*parameter
                    mgf = self.model.value(i*t).real
                    if not mgf > 0:
                        continue
                    # The centered log-MGF has nonnegative independent
                    # increments. This bounds every finite prefix as well.
                    prefix_log = mgf.log() - min(arb(0), (t*mean).lower())
                    # The lattice periodization of the first tilted group
                    # has at most group_size+1 terms, each bounded in height.
                    center = (acb(first)+t)*h/2
                    log_lattice = (arb(group_size+1).log() + group_size *
                                   (abs(center.real) - (i*center).sinc().abs_lower().log()))
                    bound = (allowance + prefix_log + log_lattice)/parameter
                    if bound.is_finite():
                        candidates.append(bound.upper())
                if not candidates:
                    return self.radius
                radius = max(radius, min(candidates))
        if radius >= _as_ball(self.radius).lower():
            return self.radius
        # Round outward and leave room for the interpolation stencil.
        nodes = int((radius/_as_ball(self.step)).upper().ceil().unique_fmpz()) + 4
        return min(self.radius, nodes*self.step)

    @cached_property
    def model(self):
        # The weights are determined by the same analytic tilted moments in
        # both methods; the cascade builds the samples independently.
        return _FourierProduct(self.atom, min(arb("1e-34"), arb(2)**(-(self.bits-16))))

    @cached_property
    def values(self):
        dx = _as_ball(self.step)
        h = _as_ball(self.spacing)
        limit = math.ceil(self.window/self.step)
        width = math.ceil(self.atom.order*self.spacing/(2*self.step))
        left = _FirstKernel(self.atom.roots, h, self.atom.order, 1)
        right = _FirstKernel(self.atom.roots, h, self.atom.order, -1)
        values = [left.sample(j*dx) if j <= 0 else right.sample(-j*dx)
                  for j in range(-width, width+1)]
        values = self._normalize(values, dx)
        scale = 1/arb(self.atom.a)
        # Fix the scale of the final block independently of arithmetic precision.
        while scale > arb(2)**-50:
            extent = math.ceil(float(scale*width))+4
            deposit = _compressed(values, scale, extent)
            width = min(limit, width+extent)
            values = _convolve(values, deposit, width)
            values = self._normalize(values, dx)
            scale *= scale
        return values

    @staticmethod
    def _normalize(values, dx):
        area = dx*sum(values)
        if not area.is_finite() or area.contains(0):
            raise ArithmeticError("cascade grid cannot resolve the atom; reduce cascade_step")
        return [(value/area).mid() for value in values]

    def grid(self, root):
        if root not in self.grids:
            self.grids[root] = _CascadeTilt(self, root)
        return self.grids[root]

    def shift_indices(self, interval):
        # The numerical window includes its endpoints.
        left, right = map(Fraction.from_float, interval)
        first = math.ceil((left-self.window)/self.spacing)
        last = math.floor((right+self.window)/self.spacing)
        return np.arange(first, last+1)

    def sample(self, x):
        if abs(x) >= self.radius or abs(x) > self.window:
            return arb(0)
        values = self.values
        coordinate = x/self.step
        center = len(values)//2
        j = math.floor(coordinate)
        if coordinate == j:
            return values[j+center]
        weights = _stencil(_as_ball(coordinate-j))
        return sum((w*values[j+offset+center] for offset, w in zip(_offsets, weights)
                    if -center <= j+offset <= center), arb(0))

    def __call__(self, x):
        points = np.asarray(x, dtype=float)
        output = np.zeros(points.shape)
        with _context_lock, ctx.workprec(self.bits):
            h = _as_ball(self.spacing)
            for j in np.ndindex(points.shape):
                if math.isfinite(points[j]):
                    output[j] = float(h*self.sample(Fraction.from_float(float(points[j]))))
        return output[()] if output.ndim == 0 else output
