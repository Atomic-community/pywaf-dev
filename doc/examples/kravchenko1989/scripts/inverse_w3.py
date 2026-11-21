"""Fit the W3 table row and recover example parameters of the quadratic J.

The spectral convolution uses the 1/(2*pi) inverse Fourier convention.
Writing K_j(u) for the integral of the j-th normalized spectrum from 0 to u,
the bias term integrates (sign(u)/2 - K(u) @ coefficients)**2. The noise
term is (M2/M1) times the squared L2 norm of the window.
"""

import numpy as np
from scipy.integrate import cumulative_simpson, simpson
from scipy.interpolate import CubicSpline
from scipy.linalg import null_space
from scipy.optimize import brentq, least_squares, minimize_scalar

from repro1989_utils import make_article_h15_kernel, max_sidelobe_level_db
from reproduce_windows_1989 import build_w3


SCALES = np.array([1.0, 1e-2, 1e-4, 1e-7])


def spectral_basis(omega, kernel):
    return kernel.ft(omega)[:, None] * (-omega[:, None]**2)**np.arange(4) * SCALES


def table_shapes(kernel, omega):
    # Width is the full width in bins and PAM is the loss at half a bin.
    frequencies = np.pi / 2 * np.array([1.0, 2.35])
    basis = spectral_basis(frequencies, kernel)
    amplitudes = 10**(-np.array([1.05, 6.0]) / 20)
    constant, slope = np.linalg.solve(
        basis[:, 1:3], np.column_stack((amplitudes - basis[:, 0], -basis[:, 3])),
    ).T
    sampled = spectral_basis(omega, kernel)
    base = sampled @ np.r_[1, constant, 0]
    direction = sampled @ np.r_[0, slope, 1]

    def sidelobe(sixth):
        return max_sidelobe_level_db(omega, base + sixth * direction)

    left, right = 0.3, 0.9
    best = minimize_scalar(sidelobe, bounds=(left, right), method="bounded")
    shapes = []
    for bracket in [(left, best.x), (best.x, right)]:
        sixth = brentq(lambda value: sidelobe(value) + 61, *bracket)
        shapes.append(np.r_[1, constant + sixth * slope, sixth])
    return shapes, best.fun


def interval_moments(primitive, band, frequency):
    # For even integrands over [-band-frequency, band-frequency], use
    # the odd extension of the primitive starting at zero.
    endpoints = (band + frequency, band - frequency)
    return sum(np.sign(end) * (primitive(abs(end)) - primitive(0)) for end in endpoints)


def quadratic_terms(kernel, omega):
    spectra = spectral_basis(omega, kernel)
    center = simpson(spectra, x=omega, axis=0) / np.pi
    energy = simpson(spectra[:, :, None] * spectra[:, None, :], x=omega, axis=0) / np.pi
    kernels = cumulative_simpson(spectra, x=omega, axis=0, initial=0) / (2*np.pi)
    bias = CubicSpline(omega, kernels[:, :, None] * kernels[:, None, :]).antiderivative()
    linear = CubicSpline(omega, kernels / 2).antiderivative()
    return center, energy, bias, linear


def recover_parameters(shape, terms, *, normalize_inside=False):
    center, energy, bias, linear = terms
    shape = shape / (center @ shape)
    tangent = null_space(center[None, :]).T if normalize_inside else None

    def linear_fit(parameters):
        gram = interval_moments(bias, *parameters)
        rhs = interval_moments(linear, *parameters)
        signal_column = gram @ shape
        noise_column = energy @ shape
        if normalize_inside:
            design = (tangent @ noise_column)[:, None]
            target = tangent @ (rhs - signal_column)
        else:
            design = np.column_stack((signal_column, noise_column))
            target = rhs
        weights = np.linalg.lstsq(design, target, rcond=None)[0]
        return design @ weights - target, weights

    seed = (10.15, 16.8) if normalize_inside else (2.94, 4.84)
    solution = least_squares(lambda p: linear_fit(p)[0], seed, gtol=1e-15, ftol=1e-15, xtol=1e-15)
    residual, weights = linear_fit(solution.x)
    band, frequency = solution.x
    rho = weights[0] if normalize_inside else weights[1] / weights[0]
    assert band > 0 and rho > 0 and np.max(np.abs(residual)) < 1e-10

    gram = interval_moments(bias, band, frequency) + rho * energy
    rhs = interval_moments(linear, band, frequency)
    assert np.linalg.eigvalsh(gram)[0] > 0
    coefficients = np.linalg.solve(gram, rhs)
    if normalize_inside:
        correction = np.linalg.solve(gram, center)
        coefficients += (1 - center @ coefficients) / (center @ correction) * correction
    forward_shape = coefficients / coefficients[0]
    np.testing.assert_allclose(forward_shape, shape / shape[0], rtol=2e-7, atol=1e-10)
    return band, frequency, rho, forward_shape * SCALES


def main():
    kernel = make_article_h15_kernel(nprod=40)
    shapes, minimum = table_shapes(kernel, np.linspace(0, 160, 160001))
    terms = quadratic_terms(kernel, np.linspace(0, 160, 32001))
    print(f"Best sidelobe in the bracket with width and PAM fixed: {minimum:.6f} dB")
    for number, shape in enumerate(shapes, start=1):
        print(f"Shape {number}")
        for inside in (False, True):
            band, frequency, rho, coefficients = recover_parameters(shape, terms, normalize_inside=inside)
            print(f"  center constraint during minimization: {inside}")
            print(f"  a={band:.9f}, lambda={frequency:.9f}, M2/M1={rho:.10g}")
            print("  c2,c4,c6:", " ".join(f"{coefficient:.11g}" for coefficient in coefficients[1:]))
            result = build_w3(kernel, np.linspace(-1, 1, 4001), coefficients[1:])
            assert result.window(0) == 1 and result.verification["transform_rel_max"] < 1e-9
            metrics = [result.metrics[key] for key in ("sll_db", "bw6_bins", "pam_db")]
            np.testing.assert_allclose(metrics, [-61, 2.35, 1.05], rtol=0, atol=1e-3)
            print("  SLL, width, PAM:", " ".join(f"{value:.6f}" for value in metrics))


if __name__ == "__main__":
    main()
