import numpy as np
import pytest
from scipy.integrate import simpson
from pywaf import AtomicKernel as AF, AtomicWavelet, Window
from pywaf import polynomial as p


@pytest.mark.parametrize('spec',[
    p.upm_spec(1),p.upm_spec(3),p.chan_spec(4,1),p.chan_spec(3,2),
    p.fupn_spec(2),p.fipan_spec(3,2),p.fpmn_spec(2,2),
    p.f_nm_spec(p.upm_spec(3),3,2),
])
def test_polynomial_generators_and_generalized_f_nm(spec):
    wavelet=AtomicWavelet.from_spec(spec,eta=3.2,nsum=256)
    x=np.linspace(*map(float,spec.support),8193)
    z=wavelet(x)
    assert abs(simpson(z,x=x))<2e-10
    omega=np.array([-5.,-1.,0.,2.,4.])
    numerical=simpson(z[:,None]*np.exp(-1j*x[:,None]*omega),x=x,axis=0)
    np.testing.assert_allclose(wavelet.psi_f(omega),numerical,atol=3e-10,rtol=2e-9)


@pytest.mark.parametrize('kind',['eupa','tupa','hupa','scupa'])
def test_exponential_asymmetric_and_complex_generators(kind):
    parameter=2. if kind in ('eupa','hupa') else .3
    radius=2 if kind in ('hupa','scupa') else 1
    generator=lambda x:getattr(AF,kind)(x,a=parameter,nsum=256,nprod=32)
    spectrum=lambda w:getattr(AF,'ft_'+kind)(w,a=parameter,nprod=32)
    wavelet=AtomicWavelet.from_generator(generator,eta=2.1,spectrum=spectrum,support=(-radius,radius))
    x=np.linspace(-radius,radius,8193)
    z=wavelet(x)
    assert abs(simpson(z,x=x))<1e-9
    omega=np.array([-3.,0.,1.2,5.])
    numerical=simpson(z[:,None]*np.exp(-1j*x[:,None]*omega),x=x,axis=0)
    np.testing.assert_allclose(wavelet.spectrum(omega),numerical,atol=1e-9,rtol=2e-8)
    np.testing.assert_allclose(wavelet.correction,spectrum(-2.1)/spectrum(0),atol=1e-14)


def shifted_complex_generator():
    # Non-even complex AF, nonunit complex area, translated away from zero.
    amplitude=2+3j
    k=.7
    offset=.4
    profile=lambda x:amplitude*np.exp(1j*k*x)*AF.up(x-offset,nsum=256,nprod=32)
    spectrum=lambda w:amplitude*np.exp(-1j*(w-k)*offset)*AF.ft_up(w-k,nprod=32)
    return profile,spectrum,(-.6,1.4)


def test_complex_unnormalized_and_asymmetric_quadrature_matches_spectrum():
    profile,spectrum,support=shifted_complex_generator()
    analytical=AtomicWavelet(profile,2.4,spectrum=spectrum,support=support,scale=.7,shift=-1.2)
    quadrature=AtomicWavelet(profile,2.4,support=support,scale=.7,shift=-1.2)
    x=np.linspace(*analytical.support,8193)
    np.testing.assert_allclose(quadrature(x),analytical(x),atol=3e-10)
    assert abs(simpson(quadrature(x),x=x))<1e-9
    omega=np.array([[-4.,0.],[1.2,5.]])
    np.testing.assert_allclose(quadrature.psi_f(omega),analytical.psi_f(omega),atol=4e-10)
    numerical=simpson(analytical(x)[:,None]*np.exp(-1j*x[:,None]*omega.ravel()),x=x,axis=0)
    np.testing.assert_allclose(analytical.psi_f(omega).ravel(),numerical,atol=4e-10)
    # This generator is not even, so using +eta in the correction is wrong.
    assert abs(analytical.correction-spectrum(2.4)/spectrum(0))>.1


def test_area_normalization_is_not_required():
    x=np.linspace(-1,1,401)
    base=AtomicWavelet(AF.up,3.1,spectrum=lambda w:AF.ft_up(w),support=1)
    factor=-5+2j
    scaled=AtomicWavelet(lambda t:factor*AF.up(t),3.1,
        spectrum=lambda w:factor*AF.ft_up(w),support=1)
    np.testing.assert_allclose(scaled(x),factor*base(x),atol=1e-14)
    np.testing.assert_allclose(scaled.correction,base.correction,atol=1e-14)


def test_zero_area_generator_with_separate_mean_generator():
    # Derivative of up is a zero-area atomic generator.
    generator=lambda x:AF.up_deriv(x,nsum=256,nprod=32)
    spectrum=lambda w:1j*w*AF.ft_up(w,nprod=32)
    with pytest.raises(ValueError,match='zero or unresolved area'):
        AtomicWavelet(generator,2.7,spectrum=spectrum,support=1)
    wavelet=AtomicWavelet(generator,2.7,spectrum=spectrum,support=1,
        correction_generator=lambda x:AF.up(x,nsum=256,nprod=32),
        correction_spectrum=lambda w:AF.ft_up(w,nprod=32))
    x=np.linspace(-1,1,16385)
    z=wavelet(x)
    assert abs(simpson(z,x=x))<3e-10
    omega=np.array([-3.,0.,1.])
    np.testing.assert_allclose(wavelet.psi_f(omega),
        simpson(z[:,None]*np.exp(-1j*x[:,None]*omega),x=x,axis=0),atol=3e-9)


def test_unit_energy_and_dilation():
    spec=p.f_nm_spec(p.upm_spec(2),3,2)
    wavelet=AtomicWavelet.from_spec(spec,3.3,scale=1.7,shift=-.4,normalization='l2',nsum=256)
    x=np.linspace(*wavelet.support,8193)
    np.testing.assert_allclose(simpson(abs(wavelet(x))**2,x=x),1,atol=3e-10)
    base=AtomicWavelet.from_spec(spec,3.3,nsum=256)
    scaled=AtomicWavelet.from_spec(spec,3.3,scale=.4,shift=1.5,nsum=256)
    t=np.linspace(*base.support,8193)
    y=t*.4+1.5
    np.testing.assert_allclose(simpson(abs(base(t))**2,x=t),simpson(abs(scaled(y))**2,x=y),rtol=1e-12)


def test_shape_support_inference_and_empty_inputs():
    generator=Window(lambda x:AF.ha(x,a=3),(-.5,.5))
    wavelet=AtomicWavelet(generator,2.2)
    assert wavelet.generator_support==(-.5,.5)
    assert isinstance(wavelet(0.),complex)
    assert isinstance(wavelet.psi_f(0.),complex)
    assert wavelet(np.zeros((2,3))).shape==(2,3)
    assert wavelet.psi_f(np.zeros((2,3))).shape==(2,3)
    assert wavelet([]).shape==(0,)
    assert wavelet.psi_f([]).shape==(0,)
    assert np.all(wavelet(np.array([-1e308,1e308]))==0)


def test_quadrature_spectrum_is_cached():
    calls=[]
    def generator(x):
        calls.append(len(x))
        return np.ones_like(x)
    wavelet=AtomicWavelet(generator,2.,support=1)
    wavelet.psi_f([1.,2.,3.])
    count=len(calls)
    wavelet.psi_f([1.,2.,3.])
    assert len(calls)==count


def test_two_window_supports_are_combined():
    f=Window(lambda x:x,(-1,1))
    g=Window(lambda x:1.,(-2,2))
    wavelet=AtomicWavelet(f,2.,correction_generator=g)
    assert wavelet.generator_support==(-2,2)
    assert abs(wavelet.psi_f(0))<1e-13
    assert wavelet(1.5)!=0
    with pytest.raises(ValueError,match='interval metadata'):
        AtomicWavelet(f,2.,correction_generator=lambda x:1.)


@pytest.mark.parametrize('kwargs',[
    {'eta':0},{'eta':np.nan},{'scale':0},{'shift':1j},{'support':None},
    {'support':(1,0)},{'support':(-np.inf,1)}, {'support':-1},
    {'normalization':'max'}, {'epsabs':0}, {'limit':0},
    {'correction_spectrum':lambda w:1.},
])
def test_invalid_parameters(kwargs):
    params=dict(eta=2.,support=1);params.update(kwargs)
    with pytest.raises(ValueError):AtomicWavelet(AF.up,**params)


def test_bad_callbacks_and_zero_area_fail_explicitly():
    with pytest.raises(ValueError,match='zero or unresolved area'):
        AtomicWavelet(lambda x:x,2.,support=1)
    with pytest.raises(ValueError,match='finite values'):
        AtomicWavelet(AF.up,2.,support=1,spectrum=lambda w:np.nan)
    with pytest.raises(ValueError,match='one value'):
        AtomicWavelet(AF.up,2.,support=1,spectrum=lambda w:np.ones(3))
    with pytest.raises(TypeError):AtomicWavelet.from_spec(object(),2.)
