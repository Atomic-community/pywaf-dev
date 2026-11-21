"""Fourier evaluation of weighted dyadic convolutions with ball arithmetic."""

from collections import OrderedDict
from math import inf, isfinite, nextafter
from threading import RLock

import numpy as np

from ._ch_controlled import _as_fraction
from .dyadic import _integer

try:
    from flint import acb, acb_poly, arb, ctx, fmpq
except ImportError as error:
    raise ImportError("Install pywaf[certified] for controlled Fourier evaluation.") from error


_context_lock = RLock()
_series_cache = OrderedDict()
_max_cached_series = 8
_max_cached_modes = 8192
_max_cached_precision = 512


def _ball(value):
    return arb(fmpq(value.numerator, value.denominator))


class _WeightedBoxes:
    def __init__(self, parameter, trig, paired):
        self.parameter = parameter
        parameter = _ball(parameter)
        self.trig = trig
        self.paired = paired
        self.radius = 2 if paired else 1
        self.shift = arb.pi()*parameter if trig else parameter.log()/2
        if trig:
            self.norm = self.shift.sinc()
            self.mass = (1/self.norm).abs_upper()
            self.sinc_envelope = self.mass
        else:
            self.norm = acb(0, self.shift).sinc().real
            self.mass = arb(1)
            self.sinc_envelope = self.shift.cosh()/self.norm
        if not self.norm.is_finite() or self.norm.contains(0):
            raise ArithmeticError('The working precision cannot resolve the box normalization')
        # Near zero the uncentered estimate avoids cancellation in the mean.
        self.centered = paired or self.shift.is_zero() or self.shift.abs_lower() > arb('1e-5')
        self.mean = acb(0)
        if self.centered and not paired and not self.shift.is_zero():
            if trig:
                self.mean = acb(0, 1/self.shift-self.shift.cot())
            else:
                self.mean = acb(self.shift.cosh()/self.shift.sinh()-1/self.shift)
        self.centered_tail = self.mass**self.radius * (self.radius+self.mean.abs_upper())**2 / 6
        self.imaginary_mean = self.mean.imag

    def factor(self, frequency):
        if self.trig:
            left = (frequency-self.shift).sinc()/self.norm
            if self.paired:
                return left*((frequency+self.shift).sinc()/self.norm)
            return left
        factor = acb(frequency, self.shift).sinc()/self.norm
        if self.paired:
            # Use conjugation for the reflected real box.
            return factor.real**2+factor.imag**2
        return factor

    def fourier_tail(self, count, order):
        """Bound the sum over the omitted positive and negative harmonics."""
        q = self.radius
        step = arb.pi()/q
        threshold = count*step
        log2 = arb(2).log()
        growth = q*self.mass.log()/log2
        # At the first m levels use the analytic sine numerator bound
        # and retain the shift in the denominator. Up to ceil(log2(t))
        # the other factors cost A each. The remaining product is
        # bounded by exp(q*A) by |factor(t)-1| <= A*|t|.
        log_threshold = threshold.log()
        constant = growth*log_threshold + q*(self.mass.log()+self.mass)
        log_ratio = (self.sinc_envelope/self.mass).log()-log_threshold
        shift_penalty = arb(0)
        bounds = []
        for m in range(1, count.bit_length()+2):
            if not arb(2**m) <= threshold:
                break
            if self.trig:
                gap = 1-self.shift*2**m/threshold
                if not gap > 0:
                    break
                shift_penalty -= gap.log()
            power = q*m-growth-order-1
            if power > 0:
                log_bound = (constant + q*(m*log_ratio + (m*(m+1)//2)*log2 + shift_penalty)
                             + order*log_threshold + (arb(count)/q).log()-power.log())
                bounds.append(log_bound.exp().upper())
        return min(bounds, default=arb('inf'))

    def coefficient(self, frequency, weight, allowance):
        """Compute a coefficient and bound the error after multiplication by weight."""
        scale = frequency
        product = arb(1) if self.trig or self.paired else acb(1)
        for _ in range(4096):
            # The omitted arguments are scale/2, scale/4, ...
            distance = abs(scale)
            if self.centered:
                # Subtract the first moment using exp(-i*mean*scale).
                # Taylor's integral remainder for exp bounds each centered factor.
                exponent = (self.centered_tail * distance**2
                            * (abs(self.imaginary_mean)*distance).exp())
            else:
                exponent = self.mass*distance
            if exponent < 1:
                amplitude = acb(product).abs_upper()
                if not self.imaginary_mean.is_zero():
                    amplitude *= (self.imaginary_mean*scale).exp()
                tail = (amplitude * exponent.expm1() * weight).upper()
                if tail <= allowance:
                    if self.centered and not self.mean.is_zero():
                        product = acb(product) * (-acb(0, scale)*self.mean).exp()
                    return product, tail
            scale /= 2
            product *= self.factor(scale)
        raise ArithmeticError('Could not bound the product tail at this working precision')


def _lacunary_series(boxes, order, tolerance, max_terms, first):
    # For a=p/2 with p odd, the first sinc factor vanishes at every odd
    # harmonic except +p. The product identity F(2t)=factor(t)*F(t)
    # leaves only the positive harmonics p, 2p, 4p, ...
    phase = acb(0, 1)**(order % 4)
    step = arb.pi()
    product_error = arb(0)
    terms = []
    k = first
    while k <= max_terms:
        index = len(terms)+1
        omega = step*k
        weight = omega**order
        coefficient, error = boxes.coefficient(omega, weight, tolerance/(8*index*(index+1)))
        weighted = coefficient*weight
        terms.append((omega, acb(weighted)*phase, None))
        product_error += error
        # At every subsequent doubling the derivative-weighted magnitude
        # contracts by at most ratio. The first ratio is the largest.
        ratio = (2**order * boxes.mass/(omega-boxes.shift)).upper()
        if ratio < 1:
            tail = ((weighted.abs_upper()+error)*ratio/(2*(1-ratio))).upper()
            if tail <= tolerance/8:
                return terms, (tail+product_error/2).upper()
        k *= 2
    raise ArithmeticError('Fourier tail exceeds atol within max_terms')


def _term_count(boxes, order, tolerance, max_terms):
    count = min(32, max_terms)
    lower = 0
    tail = boxes.fourier_tail(count, order)
    while count < max_terms and not tail <= tolerance/8:
        lower = count
        count = min(2*count, max_terms)
        tail = boxes.fourier_tail(count, order)
    if not tail <= tolerance/8:
        return None
    while count-lower > 16:
        midpoint = (lower+count)//2
        candidate = boxes.fourier_tail(midpoint, order)
        if candidate <= tolerance/8:
            count, tail = midpoint, candidate
        else:
            lower = midpoint
    return count, tail


def _series(boxes, order, tolerance, max_terms, half_integer):
    if half_integer and not boxes.paired:
        return _lacunary_series(boxes, order, tolerance, max_terms, half_integer)
    limit = _term_count(boxes, order, tolerance, max_terms)
    if limit is None:
        raise ArithmeticError('Fourier tail exceeds atol within max_terms')
    count, tail = limit
    radius = boxes.radius

    phase = acb(0, 1)**(order % 4)
    step = arb.pi()/radius
    complex_result = boxes.trig and not boxes.paired
    product_error = arb(0)
    terms = []
    # For paired half-integer trig boxes every nonzero even mode has
    # a level with both sinc arguments integral and at least one nonzero.
    for k in range(1, count+1, 2 if half_integer else 1):
        omega = step*k
        weight = omega**order
        allowance = tolerance*radius/(8*k*(k+1))
        positive, error = boxes.coefficient(omega, weight, allowance)
        product_error += error
        if complex_result:
            negative, error = boxes.coefficient(-omega, weight, allowance)
            product_error += error
            # The spectrum of a Hermitian function is real. Pair the modes
            # before summing so the two trig sums use only real arithmetic.
            positive = acb(positive).real*weight
            negative = acb(negative).real*weight*((-1)**order)
            terms.append((omega, positive+negative, positive-negative))
        else:
            product_error += error
            terms.append((omega, acb(positive)*weight*phase, None))
    return terms, (tail + product_error/(2*radius)).upper()


def _cached_series(boxes, order, tolerance, max_terms, half_integer):
    """Reuse the certified coefficients and truncation bound under the context lock."""
    if ctx.prec > _max_cached_precision:
        return _series(boxes, order, tolerance, max_terms, half_integer)

    # Key the effective series tolerance by its exact binary lower bound.
    # For an FDE-reduced derivative this includes the stencil's error budget.
    tolerance = tolerance.lower()
    key = (boxes.parameter, boxes.trig, boxes.paired, order, tolerance.man_exp(),
           max_terms, half_integer, ctx.prec)
    cached = _series_cache.get(key)
    if cached is not None:
        _series_cache.move_to_end(key)
        return cached

    terms, bound = _series(boxes, order, tolerance, max_terms, half_integer)
    if len(terms) <= _max_cached_modes:
        cached = tuple(terms), bound
        _series_cache[key] = cached
        if len(_series_cache) > _max_cached_series:
            _series_cache.popitem(last=False)
        return cached
    return terms, bound


def _sum_tup_modes(coordinate, terms, phase):
    real, imag = arb(0), arb(0)
    for omega, cosine, sine in terms:
        sin_angle, cos_angle = (omega*coordinate).sin_cos()
        real += cosine*cos_angle
        imag += sine*sin_angle
    return acb(real, imag)*phase


def _sum_tup_blocks(points, terms, order, phase):
    """Evaluate short Laurent polynomial blocks at all requested coordinates."""
    points = tuple(points)
    angles = [acb(0, arb.pi()*_ball(point)) for point in points]
    waves = [angle.exp() for angle in angles]
    # Recover the signed Fourier modes from their cosine/sine pairing.
    coefficients = [(cosine-sine)/2 for _, cosine, sine in reversed(terms)]
    coefficients.append(0)
    coefficients.extend((cosine+sine)/2 for _, cosine, sine in terms)
    totals = [acb(0) for _ in points]
    # Short blocks limit the growth of rectangular ball radii. Combine a
    # few blocks at a time so the same phase serves several polynomials.
    block_size = 16
    group_size = 8*block_size
    block_phases = [(angle*block_size).exp() for angle in angles]
    for group in range(0, len(coefficients), group_size):
        end = min(group+group_size, len(coefficients))
        partial = [acb(0) for _ in points]
        for start in reversed(range(group, end, block_size)):
            polynomial = acb_poly(coefficients[start:start+block_size])
            values = polynomial.evaluate(waves, algorithm='iter')
            partial = [acc*factor+value for acc, factor, value in zip(partial, block_phases, values)]
        shift = group-len(terms)
        for i, value in enumerate(partial):
            totals[i] += value*(angles[i]*shift).exp()
    return {point: (total*phase+(order == 0))/2 for point, total in zip(points, totals)}


def _sum_series(points, terms, order, boxes, tolerance):
    complex_result = boxes.trig and not boxes.paired
    odd = order % 2
    paired_modes = complex_result and terms[0][2] is not None
    phase = acb(0, 1)**(order % 4) if paired_modes else None
    blocks = _sum_tup_blocks(points, terms, order, phase) if paired_modes and len(points) >= 8 else {}
    results = {}
    for point in points:
        value = blocks.get(point)
        if value is None or not value.real.rad()+value.imag.rad() <= tolerance/8:
            coordinate = _ball(point)
            if paired_modes:
                total = _sum_tup_modes(coordinate, terms, phase)
            else:
                total = acb(0) if complex_result else arb(0)
                for omega, positive, _ in terms:
                    angle = omega*coordinate
                    if complex_result:
                        total += acb(0, angle).exp()*positive
                    elif boxes.paired:
                        total += -2*angle.sin()*positive.imag if odd else 2*angle.cos()*positive.real
                    else:
                        total += 2*(acb(0, angle).exp()*positive).real
            value = (total+(order == 0))/(2*boxes.radius)
        if complex_result and not point:  # Hermitian symmetry at zero.
            value = acb(0, value.imag) if odd else acb(value.real)
        results[point] = value
    return results


def _tup_from_values(points, boxes, order, tolerance, max_terms):
    """Try lowering the derivative through its first-order FDE."""
    diagonal = acb(0, 2*boxes.shift)
    left = acb(0, -boxes.shift).exp()/boxes.norm
    right = -acb(0, boxes.shift).exp()/boxes.norm
    shift_bound = max(left.abs_upper(), right.abs_upper())
    weight_bound = arb(1)
    for level in range(1, order+1):
        # The shifted arguments are two units apart. At most one lies
        # inside the support, and derivatives vanish at the endpoints.
        weight_bound *= diagonal.abs_upper()+2**level*shift_bound
    value_tolerance = tolerance/weight_bound
    value_limit = _term_count(boxes, 0, value_tolerance, max_terms)
    if value_limit is None:
        return None
    value_count, _ = value_limit
    direct = _term_count(boxes, order, tolerance, max_terms)
    if direct is not None and value_count >= direct[0]:
        return None
    stencils = {}
    for point in points:
        stencil = {point: acb(1)}
        # f^(j)(x) = 2i*theta*f^(j-1)(x) + 2^j*c(x)*f^(j-1)(2*x +/- 1).
        for level in range(order, 0, -1):
            updated = {}
            for node, weight in stencil.items():
                updated[node] = updated.get(node, 0)+diagonal*weight
                if node:
                    shifted, coefficient = (2*node-1, right) if node > 0 else (2*node+1, left)
                    updated[shifted] = updated.get(shifted, 0)+2**level*coefficient*weight
            stencil = updated
        stencils[point] = stencil
    nodes = {abs(node) for stencil in stencils.values() for node in stencil}

    if direct is not None:
        direct_count, _ = direct
        # Work grows with both the dyadic product depth and the number
        # of coordinates where each retained harmonic is evaluated.
        if value_count*(2*value_count.bit_length()+len(nodes)) >= (
            direct_count*(2*direct_count.bit_length()+len(points))
        ):
            return None

    terms, truncation = _cached_series(boxes, 0, value_tolerance, max_terms, 0)
    samples = _sum_series(nodes, terms, 0, boxes, value_tolerance)
    results = {}
    for point, stencil in stencils.items():
        value = acb(0)
        mass = arb(0)
        for node, weight in stencil.items():
            sample = samples[abs(node)]
            value += weight*(sample.conjugate() if node < 0 else sample)
            mass += weight.abs_upper()
        # Bound the omitted terms after applying the same stencil. The
        # ball for value already includes arithmetic in the finite sums.
        results[point] = value, mass*truncation
    return results


def _evaluate(points, boxes, order, tolerance, max_terms, complex_result, half_integer):
    values = None
    if complex_result and not half_integer and order:
        values = _tup_from_values(points, boxes, order, tolerance, max_terms)
    if values is None:
        terms, truncation = _cached_series(boxes, order, tolerance, max_terms, half_integer)
        values = {point: (value, truncation)
                  for point, value in _sum_series(points, terms, order, boxes, tolerance).items()}

    results = {}
    for point, (value, truncation) in values.items():
        if complex_result and not point:
            value = acb(0, value.imag) if order % 2 else acb(value.real)
        results[point] = _rounded_value(value, truncation, tolerance, complex_result)
    return results


def _rounded_value(value, truncation, tolerance, complex_result=False):
    if complex_result:
        rounded = complex(float(value.real.mid()), float(value.imag.mid()))
    else:
        rounded = float(value.mid())
    if not (isfinite(rounded.real) and isfinite(rounded.imag)):
        raise ValueError('The result overflows the float output')
    error = (acb(value-rounded).abs_upper()+truncation).upper()
    bound = float(error)
    if isfinite(bound) and arb(bound) < error:
        bound = nextafter(bound, inf)
    if not isfinite(bound) or not arb(bound) <= tolerance:
        raise ValueError('The float result cannot be certified at atol')
    return rounded, bound


def controlled_fourier(x, a, *, trig, paired, derivative, atol, max_terms):
    a = _as_fraction(a, 'a')
    if (trig and (a < 0 or (a > 0 and a.denominator == 1))) or (not trig and a <= 0):
        raise ValueError('a must be nonnegative and not a positive integer' if trig else 'a must be positive')
    order = _integer(derivative, 'derivative', 0)
    max_terms = _integer(max_terms, 'max_terms', 1)
    atol = _as_fraction(atol, 'atol')
    if atol <= 0:
        raise ValueError('atol must be positive')
    x = np.asarray(x, dtype=object)
    points = [_as_fraction(point, 'x') for point in x.flat]
    complex_result = trig and not paired
    symmetric = complex_result or paired
    radius = 2 if paired else 1
    active = {abs(point) if symmetric else point for point in points
              if abs(point) < radius and not (paired and order % 2 and point == 0)}
    zero = 0j if complex_result else 0.0
    results = {}
    if active:
        bits = max(96, atol.denominator.bit_length()-atol.numerator.bit_length()+64+8*order)
        half_integer = a.numerator if trig and a.denominator == 2 else 0
        with _context_lock, ctx.workprec(bits):
            boxes = _WeightedBoxes(a, trig, paired)
            results = _evaluate(active, boxes, order, _ball(atol), max_terms, complex_result, half_integer)
    values = np.empty(x.size, dtype=complex if complex_result else float)
    bounds = np.empty(x.size)
    for i, point in enumerate(points):
        value, bound = results.get(abs(point) if symmetric else point, (zero, 0.0))
        if point < 0 and symmetric:
            value = value.conjugate()*((-1)**order)
        values[i], bounds[i] = value, bound
    if x.ndim == 0:
        return values.item(), bounds.item()
    return values.reshape(x.shape), bounds.reshape(x.shape)
