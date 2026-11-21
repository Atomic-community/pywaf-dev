from fractions import Fraction as Q

import numpy as np
import pytest

from pywaf import (AtomicKernel as AK, FDESpec, FastAF, OperatorAtom,
                   ModifiedWavelet, decompose, polynomial as p, solve_fde, iterative)
from pywaf._exppoly import ExpPoly


@pytest.mark.parametrize('rational', [False, True])
def test_numpy_integer_certification(rational):
    value, bound = AK.chan_controlled(Q(1, 1024), a=np.int64(2), n=1,
                                    derivative=10, atol=2**-40, rational=rational)
    assert value == -(2**55)
    assert bound == 0


def test_iterative_family_order_all_entry_points():
    family = p.chan_spec(3, 2)
    for order in (0, 1):
        value, error = AK.chan_controlled(.22, 3, 2, derivative=order)
        actual = p.evaluate(.22, family, method='iterative', n_iter=9, derivative=order)
        assert abs(actual-value) < .01+error


@pytest.mark.parametrize('n,target', [(0, Q(67,72)), (1,Q(1)), (2,Q(5,9))])
def test_capital_fup_cascade(n, target):
    value = solve_fde(p.Fup_n_spec(n), .25, n_iter=14, n_grid=4097)
    assert abs(value-float(target)) < 2e-4


@pytest.mark.parametrize('n', [0, 1, 2, 3])
def test_fup_mask_and_derivatives(n):
    family = p.fupn_spec(n)
    fn = lambda x: p.evaluate(x, family, nsum=600, nprod=40)
    d1, _ = AK.fipan_controlled(.25, 2, n, derivative=1)
    assert abs(family.fde_rhs(fn, np.array(.25))-d1) < 1e-9
    fast = FastAF.from_rhs(*family.fde(), n_iter=18, n_grid=4097,
                           fde_terms=family.fde_terms)
    d2, _ = AK.fipan_controlled(.25, 2, n, derivative=2)
    assert abs(fast.derivative(.25, 2)-d2) < 1e-5


def test_normalized_derivative_consistency():
    spec = FDESpec(((2,1,1),(2,-1,-1)), (-1,1))
    fn = FastAF.from_fde(spec, n_iter=20, n_grid=4097)
    assert abs(fn.derivative(.25,2)+8) < 1e-5
    finite_difference = (fn.derivative(.2505,1)-fn.derivative(.2495,1))/.001
    assert abs(fn.derivative(.25,2)-finite_difference) < 1e-5


def test_family_unnormalized_cascade():
    family = p.upm_spec(1)
    spec = FDESpec(family.fde_terms, family.support)
    kwargs = dict(n_iter=1, n_grid=257, initial=lambda x: np.full_like(x,7.),
                  normalization=None)
    assert solve_fde(family, 0, **kwargs) == solve_fde(spec, 0, **kwargs)


@pytest.mark.parametrize('fn', [iterative.ha, iterative.chan, iterative.fipan])
def test_noninteger_discrete_dilation(fn):
    with pytest.raises(ValueError, match='integer dilation'):
        fn([-.2,.2], a=2.5, n_iter=8)


def test_reject_mode_outside_kernel():
    for h, interval in [(1.,(1e15,1e15+1)), (1e15,(0,1e15))]:
        for precision in (None, 50):
            with pytest.raises(ValueError, match='outside'):
                decompose.exact(ExpPoly({1e-15:(1,)}), interval,
                                basis=OperatorAtom({0:1}, h=h), precision=precision)


def test_operator_rejects_imbalanced_mask_and_wrong_support():
    pytest.importorskip('sympy')
    with pytest.raises(ValueError, match='mask'):
        OperatorAtom.from_fde(FDESpec(((2,1,2),(2,-1,-1.9999999)),(-1,1)))
    atom = OperatorAtom({1:1}, h=1e-12)
    terms = tuple((2,float(-t),float(c)) for t,c in zip(atom._offsets,atom._mask))
    spec = FDESpec(terms,(-1e-14,1e-14),operator={1:1,0:-1})
    with pytest.raises(ValueError, match='support'):
        OperatorAtom.from_fde(spec)


def test_large_dilation_plateau():
    atom = OperatorAtom({0:1}, a=1024)
    assert abs(atom(.4995)-1) < 1e-10
    assert abs(atom.derivative(.4995,1)) < 1e-10


def test_modified_wavelet_real_spectrum():
    for m in (1,2,3):
        wavelet = ModifiedWavelet(m)
        w = np.linspace(.1, 9, 51)
        np.testing.assert_allclose(wavelet.psi_f(-w), wavelet.psi_f(w).conj(), atol=1e-14)


def test_operator_certificate_for_stored_step():
    flint = pytest.importorskip('flint')
    atom = OperatorAtom({0:1}, h=Q(1,3))
    w = 6*np.pi
    value, bound = atom.fourier_controlled(w, atol=1e-27, precision=70)
    with flint.ctx.workprec(260):
        argument = flint.arb(w)*flint.arb(atom.h)
        reference = flint.arb(1)
        for j in range(1,151):
            reference *= (argument/2**j).sinc()
        reference += flint.arb(0,(argument**2/(18*2**300)).abs_upper())
        assert abs(reference-flint.arb(value.real)) <= flint.arb(bound)


@pytest.mark.parametrize('n', [0,1,2,3,4])
def test_capital_fup_mask_fourier_identity(n):
    family = p.Fup_n_spec(n)
    w = np.linspace(.1, 8, 31)
    lhs = 1j*w*family.spectrum(w, 60)
    rhs = sum(c/a*np.exp(1j*w*b/a)*family.spectrum(w/a,60)
              for a,b,c in family.fde_terms)
    np.testing.assert_allclose(lhs,rhs,atol=1e-12,rtol=1e-12)
