from operator import index as _index

import numpy as np
from scipy.integrate import quad as _quad

from .kernel import AtomicKernel as atom

window_list = ['up', 'upm', 'ha',
               'xin', 'fupn', 'chan', 'fipan', 'fpmn',
               'eupa', 'hupa', 'tupa', 'scupa',
               'ftr', 'fsc']


class Window:
    """A real window obtained from a vectorized profile on a closed interval.

    Calls return zero outside the interval, a float for scalar coordinates,
    and an array of the input shape otherwise. The profile receives a 1-D
    array of in-interval coordinates and returns one value per coordinate.

    ``normalize_continuous='area'`` scales the integral to one using adaptive
    quadrature. ``'center'`` scales the value at the interval midpoint to one.
    Either scale is computed once when the window is constructed.
    """

    def __init__(self, profile, interval, *, normalize_continuous=None):
        if not callable(profile):
            raise TypeError('profile must be callable')
        left, right = map(float, interval)
        if not left < right or not np.isfinite((left, right, right - left)).all():
            raise ValueError('interval must have increasing finite endpoints and finite width')
        if normalize_continuous not in (None, 'area', 'center'):
            raise ValueError("normalize_continuous must be None, 'area', or 'center'")

        self._profile = profile
        self._interval = left, right
        self.normalization = normalize_continuous
        self._divisor = 1.0
        if normalize_continuous == 'area':
            area, _ = _quad(self, left, right)
            self._divisor = self._normalization_divisor(area, 'continuous area')
        elif normalize_continuous == 'center':
            center = self(left + (right - left) / 2)
            self._divisor = self._normalization_divisor(center, 'window center')

    @property
    def interval(self):
        """Return the closed interval used for evaluation and sampling."""
        return self._interval

    @staticmethod
    def _normalization_divisor(value, name):
        if not np.isfinite(value) or value == 0:
            raise ValueError(f'{name} must be finite and nonzero to normalize')
        return value

    def __call__(self, x):
        points = np.asarray(x, dtype=float)
        left, right = self.interval
        inside = (left <= points) & (points <= right)
        values = np.zeros_like(points)
        if inside.any():
            samples = np.asarray(self._profile(points[inside]))
            if np.iscomplexobj(samples):
                raise ValueError('profile must return real values')
            values[inside] = np.asarray(samples, dtype=float) / self._divisor
        return values.item() if points.ndim == 0 else values

    def sample(self, npt, *, normalize_samples=None):
        """Sample a uniform endpoint-inclusive grid in physical coordinates.

        ``'area'`` sets the trapezoidal integral to one and needs at least
        two points. ``'max'`` sets the positive sample maximum to one.
        With ``None``, return the sampled window directly.
        """
        if normalize_samples not in (None, 'area', 'max'):
            raise ValueError("normalize_samples must be None, 'area', or 'max'")
        npt = _index(npt)
        if npt < 1:
            raise ValueError('npt must be positive')
        if normalize_samples == 'area' and npt < 2:
            raise ValueError('sample area normalization requires at least two points')

        grid = np.linspace(*self.interval, npt)
        values = self(grid)
        if normalize_samples == 'area':
            area = self._normalization_divisor(np.trapezoid(values, x=grid), 'sample area')
            return values / area
        if normalize_samples == 'max':
            peak = self._normalization_divisor(np.max(values), 'sample maximum')
            if peak < 0:
                raise ValueError('sample maximum must be positive to normalize')
            return values / peak
        return values


def normalize(window, mode, npt):
    match mode:
        case 'max':
            return window/np.max(window)
        case 'area':
            return window/np.trapezoid(window, dx=2./(npt-1))
        case _:
            raise ValueError("mode must be 'max' or 'area'")


def up(npt, mode='max'):
    t = np.linspace(-1, 1, npt)
    window = atom.up(t)
    return normalize(window, mode, npt)


def sample_up_window(npt, mode='max') -> np.ndarray:
    """Return npt normalized up-window samples on a uniform grid in [-1, 1]."""
    return up(npt, mode=mode)


def upm(npt, m=2, mode='max'):
    t = np.linspace(-1, 1, npt)
    window = atom.upm(t, m)
    return normalize(window, mode, npt)


def ha(npt, a=2, mode='max'):
    t = np.linspace(-1/(a-1), 1/(a-1), npt)
    window = atom.ha(t, a)
    return normalize(window, mode, npt)


def xin(npt, n=2, mode='max'):
    t = np.linspace(-1, 1, npt)
    window = atom.xin(t, n)
    return normalize(window, mode, npt)


def fupn(npt, n=0, mode='max'):
    t = np.linspace(-(n+2)/2, (n+2)/2, npt)
    window = atom.fupn(t, n)
    return normalize(window, mode, npt)


def chan(npt, a=2, n=2, mode='max'):
    t = np.linspace(-n/(a-1), n/(a-1), npt)
    window = atom.chan(t, a, n)
    return normalize(window, mode, npt)


def fipan(npt, a=2, n=2, mode='max'):
    l = n+2/(a-1)
    t = np.linspace(-l/2, l/2, npt)
    window = atom.fipan(t, a, n)
    return normalize(window, mode, npt)


def fpmn(npt, m=2, n=2, mode='max'):
    t = np.linspace(-(n+2)/2, (n+2)/2, npt)
    window = atom.fpmn(t, m, n)
    return normalize(window, mode, npt)


def eupa(npt, a=2.0, mode='max'):
    t = np.linspace(-1, 1, npt)
    window = atom.eupa(t, a)
    return normalize(window, mode, npt)


def hupa(npt, a=2.0, mode='max'):
    t = np.linspace(-2, 2, npt)
    window = atom.hupa(t, a)
    return normalize(window, mode, npt)


def tupa(npt, a=0.5, mode='max'):
    t = np.linspace(-1, 1, npt)
    window = atom.tupa(t, a).real
    return normalize(window, mode, npt)


def scupa(npt, a=0.5, mode='max'):
    t = np.linspace(-2, 2, npt)
    window = atom.scupa(t, a)
    return normalize(window, mode, npt)


def ftr(npt, N=2, mode='max'):
    t = np.linspace(-N, N, npt)
    window = atom.ftr(t, N).real
    return normalize(window, mode, npt)


def fsc(npt, N=2, mode='max'):
    t = np.linspace(-(2*N-1), 2*N-1, npt)
    window = atom.fsc(t, N)
    return normalize(window, mode, npt)
