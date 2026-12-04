import numpy as np
import pytest
from scipy.integrate import simpson
from pywaf import AtomicKernel as AF


@pytest.mark.parametrize('a', [1.5, 2, 4])
@pytest.mark.parametrize('eta', [.5, 2*np.pi, -4.0])
def test_spatial_zero_mean(a, eta):
    x = np.linspace(-1/(a-1), 1/(a-1), 8193)
    psi = AF.ha_wavelet(x, eta, a=a, nsum=256)
    assert abs(simpson(psi, x=x)) < 3e-10
    assert AF.ft_ha_wavelet(0, eta, a=a) == 0


@pytest.mark.parametrize('a', [2, 4])
def test_spectrum_against_spatial_quadrature(a):
    scale, shift, eta = 1.7, -.35, 3.2
    radius = scale/(a-1)
    x = np.linspace(shift-radius, shift+radius, 16385)
    psi = AF.ha_wavelet(x, eta, a=a, scale=scale, shift=shift, nsum=256)
    omega = np.array([-9., -3., -.5, 0., .7, 2.3, 8.])
    numerical = simpson(psi[:,None]*np.exp(-1j*x[:,None]*omega), x=x, axis=0)
    np.testing.assert_allclose(AF.ft_ha_wavelet(omega, eta, a=a, scale=scale, shift=shift), numerical, atol=2e-10, rtol=2e-9)


def test_dilation_preserves_energy():
    x = np.linspace(-1,1,8193)
    base = AF.ha_wavelet(x,2*np.pi,nsum=256)
    for scale,shift in [(.3,2.),(3.,-4.)]:
        y=scale*x+shift
        dilated=AF.ha_wavelet(y,2*np.pi,scale=scale,shift=shift,nsum=256)
        np.testing.assert_allclose(simpson(abs(dilated)**2,x=y),simpson(abs(base)**2,x=x),rtol=1e-12)


def test_symmetry_support_shapes_and_conjugation():
    x = np.linspace(-.6,.6,301).reshape(7,43)
    z=AF.ha_wavelet(x,4,a=4)
    assert z.shape==x.shape
    assert isinstance(AF.ha_wavelet(0.,4,a=4),complex)
    assert np.all(z[abs(x)>1/3]==0)
    np.testing.assert_allclose(AF.ha_wavelet(-x,4,a=4),z.conj(),atol=1e-14)
    np.testing.assert_allclose(AF.ha_wavelet(x,-4,a=4),z.conj(),atol=1e-14)
    assert AF.ft_ha_wavelet(x,4,a=4).shape==x.shape


def test_generic_up_constructor_agrees():
    x=np.linspace(-1,1,401)
    # Match the truncation parameters: generic complex_wavelet defaults to
    # up's legacy nprod=10, whereas ha_wavelet uses nprod=32.
    window=lambda t:AF.up(t,nsum=256,nprod=32)
    np.testing.assert_allclose(AF.ha_wavelet(x,3.7,nsum=256),AF.complex_wavelet(x,3.7,window=window),atol=2e-10)


@pytest.mark.parametrize('kwargs',[{'a':1},{'a':np.inf},{'eta':0},{'eta':np.nan},
    {'scale':0},{'scale':-1},{'shift':np.inf},{'a':[2]}, {'eta':2j}])
def test_invalid_parameters(kwargs):
    params=dict(eta=3.);params.update(kwargs)
    with pytest.raises(ValueError):AF.ha_wavelet(0,**params)
    with pytest.raises(ValueError):AF.ft_ha_wavelet(0,**params)
