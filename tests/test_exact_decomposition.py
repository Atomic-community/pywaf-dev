from fractions import Fraction

import numpy as np
import pytest

from pywaf import OperatorAtom, decompose
from pywaf.decompose import ExpPoly, cos, exp, sin


def test_product_and_derivative_reuse_atomic_basis():
    x = ExpPoly.variable()
    p = 1 - x/2 + x**2
    trig = 1 + cos(x) + sin(2*x)/2
    f = p * exp(x) * trig
    df = f.derivative()
    points = np.linspace(-1, 1, 71)
    p_expected = 1 - points/2 + points**2
    trig_expected = 1 + np.cos(points) + np.sin(2*points)/2
    expected = np.exp(points) * p_expected * trig_expected
    expected_derivative = np.exp(points) * (
        (p_expected + 2*points - 0.5) * trig_expected
        + p_expected * (np.cos(2*points) - np.sin(points))
    )
    np.testing.assert_allclose(f(points), expected, atol=1e-14, rtol=0)
    np.testing.assert_allclose(df(points), expected_derivative, atol=1e-14, rtol=0)

    expansion = decompose.exact(f, interval=(-1, 1))
    derivative = decompose.exact(df, basis=expansion.basis)
    assert derivative.basis is expansion.basis
    assert derivative.interval == expansion.interval == (-1, 1)
    np.testing.assert_array_equal(derivative.k, np.arange(-15, 16))
    np.testing.assert_allclose(expansion(points), expected, atol=5e-11, rtol=0)
    np.testing.assert_allclose(derivative(points), expected_derivative, atol=5e-11, rtol=0)
    direct = derivative.basis(points[:, None] - derivative.k) @ derivative.coeffs
    np.testing.assert_allclose(direct, expected_derivative, atol=5e-11, rtol=0)


def test_exact_handles_complex_and_zero_expressions():
    x = ExpPoly.variable()
    f = exp(x + 1j*x)
    expansion = decompose.exact(f, interval=(-2.5, 0.5))
    point = -2.25
    np.testing.assert_allclose(expansion(point), np.exp((1+1j)*point), atol=1e-12, rtol=0)
    zero = decompose.exact(f-f, basis=expansion.basis)
    assert zero(point) == 0
    with pytest.raises(ValueError, match="expansion interval"):
        expansion(1)


def test_exact_checks_expression_and_reused_basis():
    x = ExpPoly.variable()
    result = decompose.exact(x, interval=(-1, 1))
    for incompatible in (x**2, exp(x), cos(x)):
        with pytest.raises(ValueError, match="does not cover"):
            decompose.exact(incompatible, basis=result.basis)
    for unsupported in (sin(x/2), 1 + exp(x)):
        with pytest.raises(ValueError, match="common real sigma and integer j"):
            decompose.exact(unsupported, interval=(-1, 1))
    with pytest.raises(ValueError, match="affine"):
        exp(x**2)


@pytest.mark.parametrize(("family", "radius"), [("tup", 1), ("scup", 2)])
def test_harmonic_families_reconstruct_product_and_derivative(family, radius):
    x = ExpPoly.variable()
    f = (1 + cos(x)) * sin(x)
    df = f.derivative()
    points = np.linspace(-np.pi, np.pi, 83)
    result = decompose.exact(f, interval=(-np.pi, np.pi), family=family)
    derivative = decompose.exact(df, basis=result.basis)

    assert derivative.basis is result.basis
    assert set(result.components) == {-2, -1, 1, 2}
    first = derivative.components[1]
    assert first.basis.support == (-radius, radius)
    assert np.iscomplexobj(first.basis(0.25)) == (family == "tup")
    np.testing.assert_allclose(result(points), f(points), atol=5e-12, rtol=0)
    np.testing.assert_allclose(derivative(points), df(points), atol=5e-12, rtol=0)
    direct = first.basis(points[:, None] - first.k) @ first.coeffs
    np.testing.assert_allclose(direct, np.exp(1j*points)/2, atol=5e-12, rtol=0)


@pytest.mark.parametrize("family", ["tup", "scup"])
def test_harmonic_families_handle_degree_tilt_and_zero_mode(family):
    x = ExpPoly.variable()
    f = exp(x) * (1 + x * exp(-1j*x))
    result = decompose.exact(f, interval=(-1, 1), family=family)
    assert result.components[0].basis.support == (-1, 1)
    points = np.linspace(-1, 1, 35)
    np.testing.assert_allclose(result(points), f(points), atol=5e-12, rtol=0)
    with pytest.raises(ValueError, match="family does not match"):
        decompose.exact(f, basis=result.basis, family="combined")
    with pytest.raises(ValueError, match="does not cover"):
        decompose.exact(x**2*f, basis=result.basis)
    assert decompose.exact(f-f, basis=result.basis)(0) == 0


@pytest.mark.parametrize(("order", "dilation", "radius"), [
    (4, 2, 2), (8, 2, 4), (8, 3, 3), (8, Fraction(3, 2), 6),
])
def test_operator_atom_reproduces_all_real_modes(order, dilation, radius):
    sp = pytest.importorskip("sympy")
    D = sp.Symbol("D")
    if order == 4:
        operator = D**4 + 1
    else:
        operator = D**2 * (D + sp.Rational(1, 2))**2 * ((D - sp.Rational(1, 3))**2 + 1)**2
    atom = OperatorAtom.from_operator(sp.Poly(operator, D), h=0.5, a=dilation)
    assert atom.order == order and atom.support == (-radius, radius)
    assert atom.a == dilation and atom.h == 0.5
    assert set(atom.roots.values()) == ({1} if order == 4 else {2})
    points = np.linspace(*atom.support, 75)
    lhs = atom.lhs(points)
    np.testing.assert_allclose(atom.rhs(points), lhs, atol=1e-12*np.max(abs(lhs)), rtol=0)

    modes = atom.modes()
    assert len(modes) == order
    points = np.linspace(-1, 1, 71)
    for mode in modes:
        expn = decompose.exact(mode, interval=(-1, 1), basis=atom)
        assert expn.basis is atom and expn.h == 0.5
        np.testing.assert_array_equal(expn.k, np.arange(-2*radius-1, 2*radius+2))
        assert np.isrealobj(expn.coeffs)
        np.testing.assert_allclose(expn(points), mode(points), atol=1e-11, rtol=0)
        direct_sum = atom(points[:, None] - expn.h*expn.k) @ expn.coeffs
        np.testing.assert_allclose(direct_sum, mode(points), atol=1e-11, rtol=0)


@pytest.mark.parametrize("dilation", [0, 1, np.nan, np.inf])
def test_operator_atom_requires_finite_dilation_greater_than_one(dilation):
    with pytest.raises(ValueError, match="finite and greater than one"):
        OperatorAtom({0: 1}, a=dilation)


def test_operator_atom_rejects_modes_outside_kernel_and_singular_modes():
    x = ExpPoly.variable()
    atom = OperatorAtom({0: 2}, h=0.5)
    with pytest.raises(ValueError, match="outside the operator's kernel"):
        decompose.exact(x**2, interval=(-1, 1), basis=atom)
    with pytest.raises(ValueError, match="outside the operator's kernel"):
        decompose.exact(exp(x), interval=(-1, 1), basis=atom)
    with pytest.raises(ValueError, match="interval is required"):
        decompose.exact(x, basis=atom)
    resonance = OperatorAtom({1j*np.pi: 1, -1j*np.pi: 1})
    with pytest.raises(ValueError, match="singular numerical normalizer"):
        decompose.exact(resonance.modes()[0], interval=(-1, 1), basis=resonance)


@pytest.mark.parametrize(("a", "cutoff"), [(1.01, 4.5), (1.001, 2.5)])
def test_controlled_operator_modes_near_unit_dilation(a, cutoff):
    pytest.importorskip("flint")
    root = 1/3 + 1j
    atom = OperatorAtom({0: 2, -0.5: 2, root: 2, root.conjugate(): 2}, h=0.5, a=a)
    points = np.linspace(-1, 1, 17)
    p = points
    expected = [np.ones_like(p), p, np.exp(-p/2), p*np.exp(-p/2),
                np.exp(p/3)*np.cos(p), np.exp(p/3)*np.sin(p),
                p*np.exp(p/3)*np.cos(p), p*np.exp(p/3)*np.sin(p)]

    value, bound = atom.fourier_controlled(-1j * root, atol=1e-13)
    assert 0 < bound < abs(value)
    if a == 1.001:
        assert 1e-19 < abs(value) < 1e-16
        assert np.isfinite(atom(0.0))
    for mode, target in zip(atom.modes(), expected):
        expansion = decompose.exact(mode, interval=(-1, 1), basis=atom,
                                    precision=60, fourier_cutoff=cutoff)
        assert expansion.basis is atom and expansion.h == 0.5
        np.testing.assert_allclose(expansion(points), target, atol=1e-12, rtol=0)
    assert expansion.coeffs.dtype == object


def test_controlled_operator_fourier_respects_refinement_and_rejects_short_cutoff():
    pytest.importorskip("flint")
    root = 1/3 + 1j
    roots = np.repeat([0, -0.5, root, root.conjugate()], 2)
    atom = OperatorAtom({0: 2, -0.5: 2, root: 2, root.conjugate(): 2}, h=0.5, a=1.001)
    frequency = np.array([0, 1, -1j*root, -1j*root + 2*np.pi/atom.h])
    values, bounds = atom.fourier_controlled(frequency)
    stepped, stepped_bounds = atom.fourier_controlled(frequency/atom.a)
    factor = np.prod(np.sinc(atom.h*(frequency[:, None] + 1j*roots)/(2*np.pi)) /
                     np.sinc(1j*atom.h*roots/(2*np.pi)), axis=1)
    np.testing.assert_allclose(values, factor*stepped, atol=2e-15, rtol=0)
    assert abs(values[-1]) < 1e-18
    assert np.all(bounds < 1e-13) and np.all(stepped_bounds < 1e-13)

    mode = atom.modes()[-2]
    short = decompose.exact(mode, interval=(-1, 1), basis=atom,
                            precision=60, fourier_cutoff=2)
    with pytest.raises(ArithmeticError, match="increase precision or fourier_cutoff"):
        short(0.375)


@pytest.mark.parametrize(("a", "radius_range"), [(1.01, (30, 40)), (1.001, (150, 165))])
def test_operator_cascade_reproduces_eight_modes(a, radius_range):
    flint = pytest.importorskip("flint")
    root = 1/3 + 1j
    atom = OperatorAtom({0: 2, -0.5: 2, root: 2, root.conjugate(): 2},
                        h=0.5, a=a, method="cascade", precision=60,
                        cascade_step=1/64, cascade_tail_tol=1e-20)
    # Include points off the cascade mesh and an arbitrary array shape.
    points = np.r_[np.linspace(-1, 1, 33), 0.023].reshape(2, 17)
    assert atom.method == "cascade"
    window = atom.cascade_window
    assert radius_range[0] < window < radius_range[1] < atom.support[1]
    assert atom(0.0) > 0 and atom(window + 1) == 0
    for mode in atom.modes():
        fit = decompose.exact(mode, (-1, 1), basis=atom)
        assert fit.basis is atom and fit.coeffs.dtype == object
        assert window + 1 - fit.h < fit.h*fit.k[-1] <= window + 1
        np.testing.assert_allclose(fit(points), mode(points), atol=8e-15, rtol=0)
    # Directly accumulate the finite sum without losing precision in the
    # exponentially weighted samples.
    x = float(points[-1, -1])
    backend = atom._cascade_backend()
    with flint.ctx.workprec(backend.bits):
        phase = Fraction.from_float(x)
        total = sum(weight*backend.sample(phase-int(k)*backend.spacing)
                    for weight, k in zip(fit.coeffs, fit.k))
        np.testing.assert_allclose(fit(x), float(total*fit.h), atol=8e-15, rtol=0)


def test_operator_cascade_configuration():
    pytest.importorskip("flint")
    sp = pytest.importorskip("sympy")
    D = sp.Symbol("D")
    atom = OperatorAtom.from_operator(D**2, method="cascade", precision=40)
    mode = atom.modes()[0]
    fit = decompose.exact(mode, (-1, 1), basis=atom, precision=45)
    np.testing.assert_allclose(fit([0, 0.123]), 1, atol=2e-13, rtol=0)
    with pytest.raises(ValueError, match="fourier_cutoff"):
        decompose.exact(mode, (-1, 1), basis=atom, fourier_cutoff=6)
    with pytest.raises(ValueError, match="precision"):
        OperatorAtom({0: 1}, method="cascade", precision=8)
    with pytest.raises(ValueError, match="cascade_step"):
        OperatorAtom({0: 1}, method="cascade", cascade_step=0)
    with pytest.raises(ValueError, match="cascade_tail_tol"):
        OperatorAtom({0: 1}, method="cascade", cascade_tail_tol=0)
    with pytest.raises(ValueError, match="choose either"):
        OperatorAtom({0: 1}, method="cascade", cascade_window=2, cascade_tail_tol=1e-20)


def test_cascade_tail_selection_preserves_manual_and_signed_kernel_windows():
    pytest.importorskip("flint")
    signed = OperatorAtom({7j: 1, -7j: 1}, method="cascade", h=0.5, a=1.1)
    assert signed.cascade_window == pytest.approx(signed.support[1])
    manual = OperatorAtom({7j: 1, -7j: 1}, method="cascade", h=0.5, a=1.1,
                          cascade_window=2)
    assert manual.cascade_window == 2
    base = OperatorAtom({0: 2}, method="cascade", a=1.01)
    tighter = OperatorAtom({0: 2}, method="cascade", a=1.01, cascade_tail_tol=1e-26)
    assert base.cascade_window < tighter.cascade_window < base.support[1]
