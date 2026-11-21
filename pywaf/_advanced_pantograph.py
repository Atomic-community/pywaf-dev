"""Bounded evaluation of the advanced pantograph via Yoneda's series."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from fractions import Fraction

import numpy as np

from ._ch_controlled import _as_fraction
from ._fourier_controlled import (
    _ball, _cached_series, _context_lock, _rounded_value, _sum_series, acb, arb, ctx,
)
from .dyadic import _integer


def _kernel(p):
    # Decimal spellings make published step kernels such as 0.9, 1.25
    # usable without introducing a small error in the unit integral.
    def exact(value):
        return _as_fraction(str(value) if isinstance(value, (float, np.floating)) else value, 'p')

    steps = tuple((exact(end), exact(height)) for end, height in p)
    if not steps or steps[0][1] != 1:
        raise ValueError('p must begin at zero with height one')
    left = Fraction(0)
    mass = Fraction(0)
    for right, height in steps:
        if right <= left:
            raise ValueError('The right endpoints of p must be positive and strictly increasing')
        mass += (right-left)*height
        left = right
    if mass != 1:
        raise ValueError('p must have integral one')
    return steps


def _jumps(steps):
    return [(edge, next_height-height)
            for (edge, height), (_, next_height) in zip(steps, (*steps[1:], (0, 0)))
            if next_height != height]


def _shifts(dilation, jumps, cutoff, max_shifts):
    weights = {Fraction(0): Fraction(1)}
    power = Fraction(1)
    levels = 0
    while power*jumps[0][0] < cutoff:
        if levels == max_shifts:
            raise ArithmeticError('Yoneda refinement exceeds max_shifts levels')
        expanded = defaultdict(Fraction, weights)
        for edge, jump in jumps:
            offset = power*edge
            for shift, weight in weights.items():
                node = shift+offset
                if node < cutoff:
                    expanded[node] += weight*jump
        weights = {shift: weight for shift, weight in expanded.items() if weight}
        if len(weights) > max_shifts:
            raise ArithmeticError('Yoneda refinement exceeds max_shifts translates')
        power *= dilation
        levels += 1
    return weights


class _StepAtom:
    # Use the general real Fourier series path on a period of 2*radius.
    trig = False
    paired = False

    def __init__(self, dilation, steps, jumps):
        self.parameter = (dilation, steps)
        self.dilation = _ball(dilation)
        self.edge = _ball(steps[-1][0])
        self.radius = _ball(steps[-1][0]/(dilation-1))/2
        intervals = [(left, right, height)
                     for left, (right, height) in zip((0, *(e for e, _ in steps[:-1])), steps)]
        mean = sum(height*(right**2-left**2)/2 for left, right, height in intervals)
        second = sum(abs(height)*((right-mean)**3-(left-mean)**3)/3
                     for left, right, height in intervals)
        self.mean_tail = _ball(mean/(dilation-1))
        self.second_tail = _ball(second/(2*(dilation**2-1)))
        self.mass = _ball(sum(abs(height)*(right-left) for left, right, height in intervals))
        self.variation = _ball(steps[-1][0]*(1+sum(abs(jump) for _, jump in jumps)))
        self.intervals = [(_ball(height*(right-left)), _ball((right-left)/2), _ball((left+right)/2))
                          for left, right, height in intervals if height]

    def fourier_tail(self, count, order):
        omega = arb.pi()*count/self.radius
        threshold = self.edge*omega
        log_dilation = self.dilation.log()
        growth = self.mass.log()/log_dilation
        if not threshold >= self.dilation:
            return arb('inf')
        # Write t = edge*|omega|. The first m product factors are
        # bounded by variation*dilation**j/t. Through ceil(log(t)/log(dilation))
        # the remaining factors cost mass each. Beyond that level the
        # product is bounded by exp(mass/(dilation-1)).
        log_threshold = threshold.log()
        constant = (growth*log_threshold+self.mass.log()+self.mass/(self.dilation-1)
                    + order*omega.log()+(arb(count)/self.radius).log())
        log_ratio = (self.variation/self.mass).log()-log_threshold
        best = arb('inf')
        power = self.dilation
        m = 1
        while power <= threshold:
            decay = m-growth-order-1
            if decay > 0:
                bound = (constant+m*log_ratio+(m*(m+1)//2)*log_dilation-decay.log()).exp().upper()
                if bound >= best:
                    # The logarithm of the majorant is convex in m.
                    break
                best = bound
            m += 1
            power *= self.dilation
        return best

    def coefficient(self, frequency, weight, allowance):
        scale = frequency
        product = acb(1)
        for _ in range(4096):
            exponent = self.second_tail*scale**2
            if exponent < 1:
                error = (product.abs_upper()*exponent.expm1()*weight).upper()
                if error <= allowance:
                    return product*acb(0, -self.mean_tail*scale).exp(), error
            scale /= self.dilation
            product *= sum(mass*(width*scale).sinc()*acb(0, -center*scale).exp()
                           for mass, width, center in self.intervals)
        raise ArithmeticError('Could not bound the Yoneda atom product tail at atol')


def advanced_pantograph_controlled(x, lam, p, *, derivative, atol, max_terms, max_shifts):
    dilation = _as_fraction(lam, 'lam')
    if dilation <= 1:
        raise ValueError('lam must be greater than 1')
    steps = _kernel(p)
    jumps = _jumps(steps)
    order = _integer(derivative, 'derivative', 0)
    max_terms = _integer(max_terms, 'max_terms', 1)
    max_shifts = _integer(max_shifts, 'max_shifts', 1)
    atol = _as_fraction(atol, 'atol')
    if atol <= 0:
        raise ValueError('atol must be positive')

    x = np.asarray(x, dtype=object)
    points = [_as_fraction(point, 'x') for point in x.flat]
    active = {point for point in points if point > 0}
    results = {}
    if active:
        weights = _shifts(dilation, jumps, max(active), max_shifts)
        shifts = sorted(weights)
        support = steps[-1][0]/(dilation-1)
        stencils = {
            x: [(x-shift, weights[shift])
                for shift in shifts[bisect_right(shifts, x-support):bisect_left(shifts, x)]]
            for x in active
        }
        masses = {point: sum(abs(weight) for _, weight in stencil)
                  for point, stencil in stencils.items()}
        mass = max(masses.values())
        if mass:
            budget = atol/mass
            bits = max(96, budget.denominator.bit_length()-budget.numerator.bit_length()+64+8*order)
            with _context_lock, ctx.workprec(bits):
                model = _StepAtom(dilation, steps, jumps)
                terms, tail = _cached_series(model, order, _ball(budget), max_terms, 0)
                nodes = {node for stencil in stencils.values() for node, _ in stencil}
                samples = _sum_series(nodes, terms, order, model, _ball(budget))
                for point, stencil in stencils.items():
                    value = sum((_ball(weight)*samples[node] for node, weight in stencil), arb(0))
                    results[point] = _rounded_value(value, _ball(masses[point])*tail, _ball(atol))

    values = np.empty(x.size)
    bounds = np.empty(x.size)
    for i, point in enumerate(points):
        values[i], bounds[i] = results.get(point, (0., 0.))
    if x.ndim == 0:
        return values.item(), bounds.item()
    return values.reshape(x.shape), bounds.reshape(x.shape)
