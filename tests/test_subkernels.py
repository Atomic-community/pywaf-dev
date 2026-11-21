import numpy as np
import pytest

from pywaf import AtomicKernel, composite, exponential, trigonometric


@pytest.mark.parametrize('name,module', [
    ('eupa', exponential),
    ('hupa', exponential),
    ('tupa', trigonometric),
    ('scupa', trigonometric),
    ('gkh', trigonometric),
    ('ftr', composite),
    ('fsc', composite),
])
def test_subkernel_evaluation_matches_facade_and_preserves_shape(name, module):
    facade = getattr(AtomicKernel, name)
    direct = getattr(module, name)
    points = np.array([[-0.4, 0.0], [0.4, 4.0]])
    options = {'gkh': {'kappa': 3.0, 'h': 1.0}}.get(name, {})
    values = facade(points, nsum=80, nprod=15, **options)
    expected = direct(points, nsum=80, nprod=15, **options)
    np.testing.assert_array_equal(values, expected)
    assert values.shape == points.shape
    assert np.isscalar(facade(0.2, nsum=80, nprod=15, **options))
    assert values[1, 1] == 0
    first = facade(points, nsum=80, nprod=15, derivative=1, **options)
    legacy = getattr(AtomicKernel, name+'_deriv')(points, nsum=80, nprod=15, **options)
    np.testing.assert_array_equal(first, legacy)


@pytest.mark.parametrize('name,controlled', [
    ('eupa', AtomicKernel.eupa_controlled),
    ('hupa', AtomicKernel.hupa_controlled),
    ('tupa', AtomicKernel.tupa_controlled),
    ('scupa', AtomicKernel.scupa_controlled),
])
def test_subkernel_higher_derivatives_match_controlled(name, controlled):
    pytest.importorskip('flint')
    points = np.array([-0.3, 0.2])
    values = getattr(AtomicKernel, name)(points, derivative=2, nsum=400, nprod=40)
    expected, bounds = controlled(points, derivative=2, atol=1e-12)
    np.testing.assert_allclose(values, expected, atol=1e-6, rtol=0)
    assert np.all(bounds <= 1e-12)
