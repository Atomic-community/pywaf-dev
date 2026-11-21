"""Numerical search for W3 minima at frequencies in the signal band."""

import numpy as np
from scipy.integrate import cumulative_simpson, simpson
from scipy.interpolate import CubicSpline
from scipy.linalg import null_space
from scipy.optimize import differential_evolution, minimize

from inverse_w3 import SCALES, spectral_basis
from repro1989_utils import bandwidth_at_level_db, make_article_h15_kernel
from reproduce_windows_1989 import build_w3


TARGET = np.array([-61, 2.35, 1.05])
ROUNDING = np.array([0.5, 0.005, 0.005])


class InBandSearch:
    def __init__(self, kernel, normalize_inside, step=0.02):
        omega = np.linspace(0, 320, 64001)
        spectra = spectral_basis(omega, kernel)
        center = simpson(spectra, x=omega, axis=0) / np.pi
        energy = simpson(spectra[:, :, None] * spectra[:, None, :], x=omega, axis=0) / np.pi
        kernels = cumulative_simpson(spectra, x=omega, axis=0, initial=0) / (2*np.pi)

        if normalize_inside:
            self.origin = center / (center @ center)
            self.directions = null_space(center[None, :])
        else:
            self.origin = np.zeros_like(center)
            self.directions = np.eye(len(center))
        # Integrate directly in the feasible subspace to avoid subtracting
        # large, almost equal moments when the constrained bias saturates.
        projected = kernels @ self.directions
        residual = 0.5 - kernels @ self.origin
        self.bias = CubicSpline(omega, projected[:, :, None] * projected[:, None, :]).antiderivative()
        self.linear = CubicSpline(omega, residual[:, None] * projected).antiderivative()
        self.energy = self.directions.T @ energy @ self.directions
        self.energy_offset = self.directions.T @ energy @ self.origin
        self.omega = np.linspace(0, 160, round(160 / step) + 1)
        self.spectra = spectral_basis(self.omega, kernel)
        self.half_bin, self.width_edge = spectral_basis(np.pi / 2 * np.array([1, 2.35]), kernel)

    def shape(self, parameters):
        band, fraction, log_rho = parameters
        low, high = band * (1 - fraction), band * (1 + fraction)
        rho = 10**log_rho
        matrix = self.bias(low) + self.bias(high) - 2*self.bias(0) + rho*self.energy
        rhs = self.linear(low) + self.linear(high) - 2*self.linear(0) - rho*self.energy_offset
        coefficients = self.origin + self.directions @ np.linalg.solve(matrix, rhs)
        return coefficients / coefficients[0]

    def metrics(self, parameters):
        shape = self.shape(parameters)
        spectrum = self.spectra @ shape
        # A pair of close zeros can lie between adjacent frequency samples.
        # Find the first null of H(omega) P(omega**2) from the polynomial.
        roots = np.polynomial.polynomial.polyroots(shape * SCALES * np.array([1, -1, 1, -1]))
        positive = roots.real[(abs(roots.imag) < 1e-10) & (roots.real > 0)]
        first_null = min(3*np.pi, np.sqrt(positive.min(initial=np.inf)))
        after_null = np.searchsorted(self.omega, first_null, side="right")
        return np.array([
            20*np.log10(np.max(abs(spectrum[after_null:]))),
            bandwidth_at_level_db(self.omega, abs(spectrum), -6),
            -20*np.log10(abs(self.half_bin @ shape)),
        ])

    def fixed_edges(self, parameters):
        return np.array([self.half_bin, self.width_edge]) @ self.shape(parameters) - 10**(-np.array([1.05, 6])/20)

    def rounding_distance(self, parameters):
        return np.max(abs(self.metrics(parameters) - TARGET) / ROUNDING)


def global_search(model):
    candidates = [[3.5843, 0.99717, 0.83074], [3.8184, 0.82353, 1.5952],
                  [6.8032, 0.1196, 7.0], [6.85117, 0.11549, 7.0]]
    for max_band in (8, 24, 80, 160):
        bounds = [(0.02, max_band), (0, 1), (-12, 8)]
        for seed in (3, 23, 171):
            fit = differential_evolution(model.rounding_distance, bounds, seed=seed, popsize=20, maxiter=170)
            candidates.append(fit.x)
    bounds = [(0.02, 160), (0, 1), (-12, 8), (0, None)]

    def errors(p):
        delta = (model.metrics(p[:3]) - TARGET) / ROUNDING
        return np.r_[p[-1] + delta, p[-1] - delta]

    local = []
    for start in sorted(candidates, key=model.rounding_distance)[:8]:
        p = np.r_[start, model.rounding_distance(start)]
        fit = minimize(lambda x: x[-1], p, method="SLSQP", bounds=bounds,
                       constraints={"type": "ineq", "fun": errors}, options={"maxiter": 120})
        local.append(fit.x[:3])
    return sorted(candidates + local, key=model.rounding_distance)


def fixed_width_and_pam(model, starts):
    fits = (
        minimize(lambda p: model.metrics(p)[0], start, method="SLSQP",
                 bounds=[(0.02, 160), (0, 1), (-12, 8)],
                 constraints={"type": "eq", "fun": model.fixed_edges},
                 options={"ftol": 1e-10, "maxiter": 140})
        for start in starts
    )
    valid = [fit.x for fit in fits if np.max(abs(model.fixed_edges(fit.x))) < 1e-8]
    return min(valid, key=lambda p: model.metrics(p)[0])


def main():
    kernel = make_article_h15_kernel(nprod=40)
    for normalize_inside in (False, True):
        search = InBandSearch(kernel, normalize_inside)
        candidates = global_search(search)
        starts = candidates + [[a, fraction, rho] for a in (2.5, 4, 7, 10, 20, 50)
                              for fraction in (0, 0.5, 1) for rho in (0, 3, 7)]
        fixed = fixed_width_and_pam(search, starts)
        refined = InBandSearch(kernel, normalize_inside, step=0.002)
        print(f"Center constraint during minimization: {normalize_inside}", flush=True)
        for label, p in [("Rounding distance", candidates[0]), ("Fixed width and PAM", fixed)]:
            shape = search.shape(p) * SCALES
            result = build_w3(kernel, np.linspace(-1, 1, 4001), shape[1:])
            metrics = refined.metrics(p)
            assert result.window(0) == 1 and result.verification["transform_rel_max"] < 1e-9
            a, fraction, log_rho = p
            print(label, f"a={a:.8g}, lambda={a*fraction:.8g}, rho={10**log_rho:.8g}", metrics,
                  "distance", np.max(abs(metrics - TARGET) / ROUNDING), flush=True)


if __name__ == "__main__":
    main()
