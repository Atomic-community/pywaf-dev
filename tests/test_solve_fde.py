import numpy as np
import pytest

from pywaf import FDE, FDESpec, FDEIteration, OperatorAtom, polynomial, solve_fde


def _up_spec():
    return FDESpec(((2, 1, 2.0), (2, -1, -2.0)), (-1, 1))


@pytest.mark.parametrize('method', ['auto', 'cascade', 'iterative'])
def test_solve_fde_uses_uniform_shape_and_method_contract(method):
    points = np.array([[-0.5, 0.0], [0.5, 2.0]])
    values = solve_fde(_up_spec(), points, method=method, n_iter=10, n_grid=257)
    scalar = solve_fde(_up_spec(), 0.2, method=method, n_iter=10, n_grid=257)
    assert values.shape == points.shape
    assert np.isscalar(scalar)
    assert values[1, 1] == 0
    reference = FDEIteration(_up_spec(), n_grid=257).evaluate(
        points, n=10, method='cascade' if method == 'auto' else method,
    )
    np.testing.assert_array_equal(values, reference)


def test_solve_fde_auto_selects_fourier_when_no_rhs_is_registered():
    spec = polynomial.fipan_spec(2.5, 2)
    points = np.linspace(-0.4, 0.4, 9)
    automatic = solve_fde(spec, points, nsum=200, nprod=30)
    explicit = solve_fde(spec, points, method='fourier', nsum=200, nprod=30)
    np.testing.assert_array_equal(automatic, explicit)


def test_solve_fde_auto_uses_cascade_for_a_canonical_family():
    spec = polynomial.upm_spec(1)
    points = np.linspace(-0.5, 0.5, 9)
    automatic = solve_fde(spec, points, n_iter=8, n_grid=257)
    cascade = solve_fde(spec, points, method='cascade', n_iter=8, n_grid=257)
    np.testing.assert_array_equal(automatic, cascade)


def test_solve_fde_requires_explicit_normalization_for_symbolic_equations():
    sympy = pytest.importorskip('sympy')
    x, y = sympy.Symbol('x'), sympy.Function('y')
    equation = sympy.Eq(y(x).diff(x), 2*(y(2*x+1)-y(2*x-1)))
    spec = FDE.from_equation(equation, support=(-1, 1))
    with pytest.raises(TypeError, match='normalization|normalize'):
        solve_fde(spec, 0)
    value = solve_fde(spec, 0, normalization='area', n_grid=257)
    assert np.isscalar(value)
    assert value > 0


def test_solve_fde_rejects_inapplicable_methods_and_invalid_input():
    with pytest.raises(ValueError, match='FamilySpec'):
        solve_fde(_up_spec(), 0, method='fourier')
    with pytest.raises(ValueError, match='method'):
        solve_fde(_up_spec(), 0, method='unknown')
    with pytest.raises(ValueError, match='derivative'):
        solve_fde(_up_spec(), 0, derivative=-1)
    with pytest.raises(TypeError, match='spec'):
        solve_fde(object(), 0)


def _symbolic_operator_spec():
    sympy = pytest.importorskip('sympy')
    x, y, d = sympy.Symbol('x'), sympy.Function('y'), sympy.Symbol('D')
    reference = OperatorAtom.from_operator(d**2-1, h=0.5, a=2)
    terms = tuple((reference.a, float(-offset), float(coefficient))
                  for offset, coefficient in zip(reference._offsets, reference._mask))
    rhs = sum(sympy.Float(coefficient)*y(reference.a*x+shift)
              for _, shift, coefficient in terms)
    spec = FDE.from_equation(
        sympy.Eq(y(x).diff(x, 2)-y(x), rhs), support=reference.support,
    )
    return spec, reference


def test_general_operator_is_compiled_and_solved_by_matched_mask():
    spec, reference = _symbolic_operator_spec()
    assert dict(spec.operator) == {0: -1.0, 2: 1}
    points = np.array([-0.4, 0.0, 0.4])
    automatic = solve_fde(spec, points, normalization='area')
    explicit = solve_fde(spec, points, method='operator', normalization='area')
    np.testing.assert_array_equal(automatic, explicit)
    np.testing.assert_allclose(automatic, reference(points)/reference.h, atol=2e-3, rtol=0)
    derivative = solve_fde(spec, points, derivative=1, normalization='area')
    np.testing.assert_allclose(derivative, reference.derivative(points, 1)/reference.h,
                               atol=2e-3, rtol=0)
    raw = solve_fde(spec, points, method='operator', normalization=None)
    np.testing.assert_allclose(raw, reference(points), atol=2e-3, rtol=0)


def test_operator_backend_rejects_an_independent_unmatched_rhs():
    spec, _ = _symbolic_operator_spec()
    terms = list(spec.terms)
    scale, shift, coefficient = terms[0]
    terms[0] = scale, shift, coefficient+1
    mismatched = FDESpec(tuple(terms), spec.support, order=2, operator=spec.operator)
    with pytest.raises(ValueError, match='mask'):
        solve_fde(mismatched, 0, method='operator')
    with pytest.raises(ValueError, match='operator backend'):
        FDEIteration(mismatched)
