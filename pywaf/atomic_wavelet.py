"""Compact complex wavelets defined by an arbitrary generating function."""
from functools import lru_cache
from operator import index

import numpy as np
from scipy.integrate import quad


def _real_scalar(value, name):
    if not np.isscalar(value) or not np.isrealobj(value):
        raise ValueError(f'{name} must be a finite real scalar')
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'{name} must be a finite real scalar') from exc
    if not np.isfinite(result):
        raise ValueError(f'{name} must be a finite real scalar')
    return result


def _coordinates(value):
    if np.iscomplexobj(value):
        raise ValueError('coordinates must be finite and real')
    result = np.asarray(value, dtype=float)
    if not np.isfinite(result).all():
        raise ValueError('coordinates must be finite and real')
    return result


def _metadata_support(generator):
    support = getattr(generator, 'interval', None)
    if support is None:
        support = getattr(generator, 'support', None)
    if support is None and hasattr(generator, 'left') and hasattr(generator, 'right'):
        support = generator.left, generator.right
    if support is not None and np.isscalar(support):
        radius = _real_scalar(support, 'support radius')
        return -radius, radius
    return support


def _values(callback, points):
    """Call vectorized generators on 1-D arrays, restoring the input shape."""
    if points.size == 0:
        return np.empty(points.shape, dtype=complex)
    samples = np.asarray(callback(points.reshape(-1)), dtype=complex)
    if samples.size == 1:
        samples = np.full(points.shape, samples.item(), dtype=complex)
    elif samples.size == points.size:
        samples = samples.reshape(points.shape)
    else:
        raise ValueError('generator and spectrum must return one value per coordinate')
    if not np.isfinite(samples).all():
        raise ValueError('generator and spectrum must return finite values')
    return samples


class _Generator:
    def __init__(self, profile, spectrum, support, epsabs, epsrel, limit):
        if not callable(profile):
            raise TypeError('generator must be callable')
        if spectrum is not None and not callable(spectrum):
            raise TypeError('spectrum must be callable or None')
        self.profile, self.spectrum, self.support = profile, spectrum, support
        self.epsabs, self.epsrel, self.limit = epsabs, epsrel, limit
        self._cached_fourier = lru_cache(maxsize=512)(self._numerical_fourier)

    def sample(self, points):
        inside = (points >= self.support[0]) & (points <= self.support[1])
        result = np.zeros(points.shape, dtype=complex)
        if inside.any():
            result[inside] = _values(self.profile, points[inside])
        return result

    def integrate(self, function, *, weight=None, frequency=None):
        options = dict(epsabs=self.epsabs, epsrel=self.epsrel,
                       limit=self.limit, full_output=1)
        if weight is not None:
            options.update(weight=weight, wvar=frequency)
        result = quad(function, *self.support, **options)
        if len(result) != 3:
            raise ArithmeticError('generator quadrature did not converge: ' + result[3])
        if not np.isfinite(result[:2]).all():
            raise ArithmeticError('generator quadrature returned a nonfinite result')
        return result[0], result[1]

    def _numerical_fourier(self, frequency):
        def real(t):
            return float(_values(self.profile, np.array([t]))[0].real)

        def imag(t):
            return float(_values(self.profile, np.array([t]))[0].imag)

        if frequency == 0:
            u, eu = self.integrate(real)
            v, ev = self.integrate(imag)
            result, error = u+1j*v, eu+ev
        else:
            uc, euc = self.integrate(real, weight='cos', frequency=frequency)
            us, eus = self.integrate(real, weight='sin', frequency=frequency)
            vc, evc = self.integrate(imag, weight='cos', frequency=frequency)
            vs, evs = self.integrate(imag, weight='sin', frequency=frequency)
            result, error = uc+vs+1j*(vc-us), euc+eus+evc+evs
        return result, error

    def fourier(self, points):
        if self.spectrum is not None:
            return _values(self.spectrum, points)
        return np.array([self._cached_fourier(float(w))[0]
                         for w in points.reshape(-1)], dtype=complex).reshape(points.shape)

    def area(self):
        if self.spectrum is not None:
            return complex(self.fourier(np.array(0.))), 0.
        return self._cached_fourier(0.)


class AtomicWavelet:
    r"""Build a complex wavelet from any finite real or complex generator F.

    With the default correction generator G=F, the mother is

        psi(t) = F(t) * [exp(i*eta*t) - F_hat(-eta)/F_hat(0)].

    F need not be even or have unit area. ``spectrum`` is its forward Fourier
    transform integral(F(t)*exp(-i*omega*t), dt), without 1/(2*pi). If omitted,
    adaptive oscillatory quadrature on ``support`` is used and cached.
    Callbacks take 1-D arrays; scalar constant callbacks are also accepted.

    For a zero-area F, supply a nonzero-area ``correction_generator=G``
    (and optionally ``correction_spectrum``). Then the mother is

        psi(t) = F(t)*exp(i*eta*t) - F_hat(-eta)/G_hat(0) * G(t).

    ``support`` is a finite interval containing both generators, extended by
    zero outside it. It may be inferred from generator.interval, .support,
    or .left/.right. A positive radius means the symmetric interval [-r,r].
    A supplied spectrum must describe the same zero-extended generator.

    Calling the object, or psi(x), returns
        psi((x-shift)/scale) / sqrt(scale),
    with positive scale. psi_f(omega), also available as spectrum(omega),
    includes the dilation and translation. Scalars and array shapes are
    preserved. ``normalization='l2'`` additionally normalizes the mother
    to unit energy, using one spatial quadrature at construction. Default
    None preserves its amplitude; scale alone preserves the mother's energy.

    Zero mean is exact in the mathematical construction and approximate to
    the accuracy of the supplied generator/spectrum or quadrature. This
    complex wavelet is not in general strictly analytic or orthogonal.
    """

    def __init__(self, generator, eta, *, spectrum=None, support=None,
                 correction_generator=None, correction_spectrum=None,
                 scale=1.0, shift=0.0, normalization=None,
                 epsabs=1e-11, epsrel=1e-10, limit=200):
        self._eta = _real_scalar(eta, 'eta')
        self._scale = _real_scalar(scale, 'scale')
        self._shift = _real_scalar(shift, 'shift')
        epsabs = _real_scalar(epsabs, 'epsabs')
        epsrel = _real_scalar(epsrel, 'epsrel')
        limit = index(limit)
        if self._eta == 0:
            raise ValueError('eta must be nonzero')
        if self._scale <= 0:
            raise ValueError('scale must be positive')
        if epsabs <= 0 or epsrel <= 0 or limit < 1:
            raise ValueError('quadrature tolerances and limit must be positive')
        if normalization not in (None, 'l2'):
            raise ValueError("normalization must be None or 'l2'")
        if support is None:
            support = _metadata_support(generator)
            if correction_generator is not None:
                other_support = _metadata_support(correction_generator)
                if support is None or other_support is None:
                    raise ValueError('support must be supplied when both generators '
                                     'do not provide interval metadata')
                support = min(support[0], other_support[0]), max(support[1], other_support[1])
        if support is None:
            raise ValueError('support must be supplied for a generator without interval metadata')
        if np.isscalar(support):
            radius = _real_scalar(support, 'support radius')
            support = -radius, radius
        try:
            left, right = support
            left = _real_scalar(left, 'left support endpoint')
            right = _real_scalar(right, 'right support endpoint')
        except (TypeError, ValueError) as exc:
            raise ValueError('support must have two finite increasing endpoints') from exc
        if left >= right or not np.isfinite(right-left):
            raise ValueError('support must have two finite increasing endpoints')
        self._generator_support = left, right
        physical = self._shift + self._scale*np.asarray([left, right])
        if not np.isfinite(physical).all() or physical[0] >= physical[1]:
            raise ValueError('scaled support must have two distinct finite endpoints')
        self._support = tuple(physical)
        self._generator = _Generator(generator, spectrum, (left,right), epsabs, epsrel, limit)
        if correction_generator is None:
            if correction_spectrum is not None:
                raise ValueError('correction_spectrum requires correction_generator')
            self._mean_generator = self._generator
        else:
            self._mean_generator = _Generator(correction_generator, correction_spectrum,
                                              (left,right), epsabs, epsrel, limit)
        self._area, area_error = self._mean_generator.area()
        if abs(self._area) <= 10*area_error:
            raise ValueError('correction generator has zero or unresolved area; '
                             'supply a nonzero-area correction_generator')
        self._correction = complex(self._generator.fourier(np.array(-self._eta))) / self._area
        if not np.isfinite(self._correction):
            raise ValueError('mean correction is not finite')
        self._divisor = 1.
        if normalization == 'l2':
            energy, error = self._generator.integrate(
                lambda t: float(abs(self._mother(np.array(t)))**2))
            if energy <= 10*error:
                raise ValueError('wavelet has zero or unresolved energy')
            self._divisor = np.sqrt(energy)

    @classmethod
    def from_generator(cls, generator, eta, **kwargs):
        """Construct from a generating function and optional Fourier data."""
        return cls(generator, eta, **kwargs)

    @classmethod
    def from_spec(cls, spec, eta, *, nsum=100, nprod=32, **kwargs):
        """Construct from a polynomial FamilySpec, including f_nm_spec.

        The profile uses polynomial.evaluate's Fourier backend, and support
        and spectrum come from the same family definition. For other real,
        complex or asymmetric generators, use from_generator instead.
        """
        from .polynomial import FamilySpec, evaluate
        if not isinstance(spec, FamilySpec):
            raise TypeError('spec must be a FamilySpec')
        return cls(lambda t: evaluate(t, spec, nsum=nsum, nprod=nprod), eta,
                   spectrum=lambda w: spec.spectrum(w, nprod),
                   support=spec.support, **kwargs)

    @property
    def correction(self):
        """The mean-correction coefficient F_hat(-eta)/G_hat(0)."""
        return self._correction

    @property
    def generator_support(self):
        """Common support interval in the mother's coordinate."""
        return self._generator_support

    @property
    def support(self):
        """Support bounds after dilation and translation."""
        return self._support

    def _mother(self, points):
        f = self._generator.sample(points)
        if self._mean_generator is self._generator:
            return f*(np.expm1(1j*self._eta*points)+(1-self._correction))
        return f*np.exp(1j*self._eta*points)-self._correction*self._mean_generator.sample(points)

    def psi(self, x):
        """Evaluate the scaled, translated complex wavelet."""
        points = _coordinates(x)
        inside = (points >= self._support[0]) & (points <= self._support[1])
        values = np.zeros(points.shape, dtype=complex)
        if inside.any():
            values[inside] = self._mother((points[inside]-self._shift)/self._scale) / (
                np.sqrt(self._scale)*self._divisor)
        return values.item() if points.ndim == 0 else values

    __call__ = psi

    def psi_f(self, omega):
        """Forward Fourier transform, in angular frequency, with no 1/(2*pi)."""
        points = _coordinates(omega)
        w = self._scale*points
        values = np.sqrt(self._scale)*np.exp(-1j*points*self._shift) * (
            self._generator.fourier(w-self._eta)
            - self._correction*self._mean_generator.fourier(w)) / self._divisor
        return values.item() if points.ndim == 0 else values

    spectrum = psi_f
