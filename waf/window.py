import numpy as np
from .kernel import AtomicKernel as atom

window_list = ['up', 'upm', 'ha',
               'xin', 'fupn', 'chan', 'fipan', 'fpmn',
               'eupa', 'hupa', 'tupa', 'scupa',
               'ftr', 'fsc']


def normalize(window, mode, npt):
    match mode:
        case 'max':
            return window/np.max(window)
        case 'area':
            return window/np.trapz(window, dx=2./(npt-1))


def up(npt, mode='max'):
    t = np.linspace(-1, 1, npt)
    window = atom.up(t)
    return normalize(window, mode, npt)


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
