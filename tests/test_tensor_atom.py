from fractions import Fraction
from itertools import product

import numpy as np
import pytest

from pywaf import AtomicKernel, TensorAtom


def test_up_tensor_exact_grid():
    atom = TensorAtom('up', 'up')
    grid = atom.dyadic_grid(([1, 0], [1, 4, 5]), (2, 2), exact=True)

    assert grid.shape == (2, 3)
    assert grid.tolist() == [
        [Fraction(4489, 5184), Fraction(0), Fraction(0)],
        [Fraction(67, 72), Fraction(0), Fraction(0)],
    ]
    assert all(isinstance(value, Fraction) for value in grid.flat)
    numeric = atom.dyadic_grid(([1, 0], [1, 4, 5]), (2, 2))
    np.testing.assert_allclose(numeric, grid.astype(float), atol=2e-16, rtol=0)


def test_fup_tensor_exact_grid_with_per_axis_levels():
    atom = TensorAtom(('fup', 1), ('fup', 2))
    grid = atom.dyadic_grid(([1, -1], [1, 0, 4]), (2, 1), exact=True)

    assert grid.shape == (2, 3)
    assert grid[0, 0] == Fraction(7597, 20736)
    assert np.array_equal(grid[0], grid[1])
    assert grid[0, 2] == Fraction(0)


@pytest.mark.parametrize('order', [(0, 0), (1, 0), (1, 1), (2, 1)])
def test_up_tensor_mixed_derivatives_from_exact_fde(order):
    def exact_up(k, d):
        if d == 0:
            return AtomicKernel.upm_dyadic(k, level=3, exact=True)
        return 2**d * (exact_up(2*k + 8, d - 1) - exact_up(2*k - 8, d - 1))

    atom = TensorAtom('up', 'up')
    nodes = [(2, -3), (3, 2), (0, 3), (2, 8)]
    expected = [float(exact_up(x, order[0]) * exact_up(y, order[1])) for x, y in nodes]

    values = atom(np.array(nodes) / 8, derivative=order)
    np.testing.assert_allclose(values, expected, atol=1e-11, rtol=0)
    assert values[-1] == 0.0


def test_fup_tensor_mixed_derivative_uses_each_axis_order():
    atom = TensorAtom(('fup', 1), ('fup', 2))
    # Differentiation of the last box convolution takes a centered difference.
    dx = (AtomicKernel.upm_dyadic(3, 2, exact=True)
          - AtomicKernel.upm_dyadic(-1, 2, exact=True))
    dy = (AtomicKernel.fupn_dyadic(4, 2, n=1, exact=True)
          - AtomicKernel.fupn_dyadic(0, 2, n=1, exact=True))

    value = atom((Fraction(1, 4), Fraction(1, 2)), derivative=(1, 1))
    assert isinstance(value, float)
    assert value == pytest.approx(float(dx * dy), abs=1e-11, rel=0)


def test_tensor_batch_shape_and_axis_permutation():
    atom = TensorAtom('up', ('fup', 1), ('fup', 2))
    permuted_atom = TensorAtom(('fup', 2), 'up', ('fup', 1))
    grid = atom.dyadic_grid(([1, 0], [0], [1, 0, 4]), (2, 1, 1), exact=True)
    points = np.array(list(product([.25, 0], [0], [.5, 0, 2]))).reshape(2, 1, 3, 3)
    values = atom(points)

    assert atom.ndim == 3
    assert values.shape == (2, 1, 3)
    assert np.all(values[..., -1] == 0.0)
    np.testing.assert_allclose(values, grid.astype(float), atol=1e-11, rtol=0)
    np.testing.assert_allclose(values, permuted_atom(points[..., [2, 0, 1]]),
                               atol=1e-15, rtol=0)


def test_tensor_scalar_axis_and_empty_batches():
    atom = TensorAtom(('fup', 0), 'up')
    assert atom.dyadic_grid((1, 1), (2, 2), exact=True).tolist() == [[Fraction(4489, 5184)]]
    assert atom.dyadic_grid(([], [1, 2]), (2, 2), exact=True).shape == (0, 2)
    assert atom(np.empty((0, 2))).shape == (0,)


@pytest.mark.parametrize('factors', [(), ('unknown',), (('fup', -1),), (('fup', True),)])
def test_tensor_rejects_invalid_factors(factors):
    with pytest.raises(ValueError):
        TensorAtom(*factors)


def test_tensor_rejects_invalid_points_derivatives_and_grids():
    atom = TensorAtom('up', ('fup', 1))
    with pytest.raises(ValueError, match='points must have shape'):
        atom([.25])
    with pytest.raises(ValueError, match='one entry per axis'):
        atom([.25, .25], derivative=(1,))
    with pytest.raises(ValueError, match='derivative order'):
        atom([.25, .25], derivative=(1, -1))
    with pytest.raises(ValueError, match='levels must contain one entry per axis'):
        atom.dyadic_grid(([0], [0]), (2,))
    with pytest.raises(ValueError, match='numerators must be integers'):
        atom.dyadic_grid(([0], [0.5]), (2, 2), exact=True)
    with pytest.raises(ValueError, match='level must be an integer'):
        atom.dyadic_grid(([0], [0]), (2, -1), exact=True)
