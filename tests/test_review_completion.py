from dataclasses import replace
from fractions import Fraction as Q
import numpy as np
import pytest
from pywaf import AtomicKernel as K, FastAF, FDEIteration, FDESpec, OperatorAtom, polynomial as p, decompose, solve_fde, GenWavelet, Wavelet


def test_finite_iterate_derivatives_use_previous_profile():
    family = p.upm_spec(1)
    process = FDEIteration(family, normalize=None, n_grid=1025,
                           initial=lambda x: (1-x*x)**2)
    assert process.evaluate(.25, n=0, derivative=2) == pytest.approx(-3.25, abs=2e-5)
    assert process.evaluate(.25, n=1, derivative=2) == pytest.approx(-6., abs=1e-3)


def test_small_initial_amplitude_is_normalized():
    family = p.upm_spec(1)
    spec = FDESpec(family.fde_terms, family.support)
    fn = FastAF.from_fde(spec, n_iter=5, n_grid=1025, normalize='area',
                         initial=lambda x: 1e-16*(1-x*x)**2)
    x = np.linspace(-1,1,4097)
    assert np.trapezoid(fn(x),x) == pytest.approx(1.,abs=1e-7)


def test_translated_moment_multiplier():
    family = p.chan_spec(2,3)
    results=[]
    multipliers=[]
    for shift in (0,2**20):
        spec=FDESpec(tuple((a,b+(1-a)*shift,c) for a,b,c in family.fde_terms),
                     tuple(v+shift for v in family.support),order=3)
        fn=FastAF.from_fde(spec,n_iter=16,n_grid=2049)
        results.append(fn.derivative(.25+shift,3))
        multipliers.append(fn.fde_multiplier)
    assert results[0] == pytest.approx(results[1],abs=1e-5)
    assert multipliers[0] == pytest.approx(1.,abs=1e-8)
    assert multipliers[1] == pytest.approx(multipliers[0],abs=1e-8)


def test_complex_fit_retains_target():
    fit=decompose.decompose_function_by_shifts(lambda x:1j*K.up(x),K.up,1,(-1,1),0,0,n_samples=33)
    assert fit['coeffs'][0] == pytest.approx(1j)
    assert fit['max_abs_error'] < 1e-12


def test_dimensionless_gkh_and_divergent_hl():
    from pywaf.trigonometric import ft_gkh
    assert ft_gkh(0,1e-8,1e8,20)[0] == pytest.approx(1.)
    with pytest.raises(ValueError):p.ft_h_l(1,(1,))
    assert np.isfinite(p.ft_y_r(1,(1,))).all()


def test_two_first_derivative_entry_points_agree():
    process=FDEIteration(p.upm_spec(1),n_grid=65)
    _,slopes,_=process.perfect_splines(2,method='iterative')
    assert process.evaluate(.5,n=2,derivative=1,method='iterative') == slopes[48]


def test_terms_only_family_and_mass():
    base=p.upm_spec(1)
    terms=replace(base,fde_rhs=None)
    assert solve_fde(terms,0,method='iterative',n_iter=4) == p.evaluate(0,terms,method='iterative',n_iter=4)
    twice=replace(base,area=2.,spectrum=lambda w,d:2*base.spectrum(w,d))
    assert solve_fde(twice,0,method='fourier',normalization=None,nsum=300,nprod=40) == pytest.approx(2.,abs=1e-8)
    assert solve_fde(twice,0,method='fourier',normalization='area',nsum=300,nprod=40) == pytest.approx(1.,abs=1e-8)


def test_operator_mask_and_scaled_derivative():
    pytest.importorskip('sympy')
    spec=FDESpec(((2,1,2),(2,-1,-2+Q(1,10**14))),(-1,1))
    with pytest.raises(ValueError):OperatorAtom.from_fde(spec)
    atom=OperatorAtom({0:5},a=1024)
    assert atom.derivative(.1*atom.support[1],1) == pytest.approx(-.29713430986107825,abs=1e-12)


def test_controlled_operator_types_and_work_guard():
    pytest.importorskip('flint')
    atom=OperatorAtom({0:1})
    assert atom.fourier_controlled(np.int64(1))[0] == atom.fourier_controlled(1)[0]
    atom.fourier_controlled(Q(3,10),atol=Q(1,10**12))
    with pytest.raises((ArithmeticError,ValueError)):
        OperatorAtom({0:1},a=np.nextafter(1.,2.)).fourier_controlled(20)


def test_wavelet_period_and_shared_orders():
    assert Wavelet('up').H(np.array([4*np.pi]))[0] == pytest.approx(1.,abs=1e-8)
    from pywaf.genwavelet import _fupn_ar as left
    from pywaf.wavelet import _fupn_ar as right
    assert left is right
    assert set(range(2,17)) <= set(left)


def test_cascade_continues_cached_predecessor():
    base=p.upm_spec(1)
    calls=[]
    def rhs(f,x):
        calls.append(1)
        return base.fde_rhs(f,x)
    process=FDEIteration(replace(base,fde_rhs=rhs),n_grid=65)
    for n in range(1,7):process.evaluate(.25,n)
    assert len(calls) == 6


@pytest.mark.parametrize('name', ['ft_up','ft_upm','ft_fpmn','ft_chan','ft_eupa','ft_hupa','ft_tupa'])
@pytest.mark.parametrize('depth', [2,5])
def test_each_spectrum_preserves_coordinate_axes(name,depth):
    fn=getattr(K,name)
    x=np.array([[0.,1.],[2.,3.]])
    expected=np.array([np.asarray(fn(float(t),nprod=depth)).item() for t in x.flat]).reshape(x.shape)
    np.testing.assert_allclose(fn(x,nprod=depth),expected,atol=1e-14,rtol=1e-14)
