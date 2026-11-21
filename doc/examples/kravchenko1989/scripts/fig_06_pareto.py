"""Example 6: Pareto front J1 (ENBW) vs J3 (max sidelobe).

For up(x) with N=1,2,3, traces the Pareto front by varying the weight mu
in the mixed objective J5 = (1-mu)*J1 + mu*J3.

Output: figures/fig_06_pareto.pdf
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize

from utils import (make_af_up, compute_derivs_fourier_v2,
                   enbw_optimal_alpha, build_window, FIGURES_DIR)

plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.3})

NPTS = 12001


def compute_J1_J3(alpha, x, derivs, omega, basis_spectra, sidelobe_mask):
    W = build_window(alpha, derivs)
    spec = alpha @ basis_spectra
    dc = abs(spec[0])
    if dc < 1e-15:
        return 1e10, 1e10
    J3 = np.max(np.abs(spec[sidelobe_mask])) / dc
    # J1 = ||W||^2 / (int W)^2
    intW = np.trapezoid(W, x)
    normW2 = np.trapezoid(W**2, x)
    J1 = normW2 / intW**2 if abs(intW) > 1e-15 else 1e10
    return J1, J3


def trace_pareto(N, ft_func, supp, n_mu=25):
    x, derivs = compute_derivs_fourier_v2(ft_func, supp, N, npts=NPTS, nsum=400)
    dx = x[1] - x[0]

    omega_max = 60.0
    n_omega = 6000
    omega = np.linspace(0, omega_max, n_omega)
    cos_mat = np.cos(np.outer(omega, x)) * dx
    basis_spectra = np.array([cos_mat @ derivs[j] for j in range(N+1)])

    phi_spec = np.abs(basis_spectra[0])
    omega_0_idx = max(int(3.0 / omega_max * n_omega), 1)
    for i in range(1, n_omega - 1):
        if phi_spec[i] < phi_spec[i-1] and phi_spec[i] < phi_spec[i+1]:
            omega_0_idx = i
            break
    sidelobe_mask = np.arange(n_omega) > omega_0_idx

    # ENBW optimal as reference
    G = np.zeros((N+1, N+1))
    c = np.zeros(N+1)
    for j in range(N+1):
        c[j] = np.trapezoid(derivs[j], x)
        for k in range(j, N+1):
            G[j, k] = np.trapezoid(derivs[j]*derivs[k], x)
            G[k, j] = G[j, k]
    alpha0, _ = enbw_optimal_alpha(G, c)

    mu_values = np.linspace(0, 1, n_mu)
    pareto = []
    alpha_prev = alpha0.copy()

    for mu in mu_values:
        def objective(alpha):
            spec = alpha @ basis_spectra
            dc = abs(spec[0])
            if dc < 1e-15:
                return 1e10
            J3 = np.max(np.abs(spec[sidelobe_mask])) / dc
            W = build_window(alpha, derivs)
            intW = np.trapezoid(W, x)
            normW2 = np.trapezoid(W**2, x)
            J1 = normW2 / intW**2 if abs(intW) > 1e-15 else 1e10
            return (1 - mu) * J1 + mu * J3

        def constraint_dc(alpha):
            spec = alpha @ basis_spectra
            return spec[0] - 1.0

        res = minimize(objective, alpha_prev, method="SLSQP",
                       constraints=[{"type": "eq", "fun": constraint_dc}],
                       options={"maxiter": 300, "ftol": 1e-12})
        alpha_opt = res.x
        alpha_prev = alpha_opt.copy()

        J1, J3 = compute_J1_J3(alpha_opt, x, derivs, omega, basis_spectra, sidelobe_mask)
        pareto.append((J1, J3))

    return pareto


def main():
    _, ft_up, supp, _ = make_af_up()

    fig, ax = plt.subplots(figsize=(7, 5))
    for N in [1, 2, 3]:
        print(f"Tracing Pareto front for N={N}...")
        pareto = trace_pareto(N, ft_up, supp, n_mu=25)
        J1s, J3s = zip(*pareto)
        J3_db = [20*np.log10(j3 + 1e-300) for j3 in J3s]
        ax.plot(J1s, J3_db, "o-", markersize=3, label=f"$N={N}$")

    ax.set_xlabel(r"$J_1$ (ENBW)")
    ax.set_ylabel(r"$J_3$ (max sidelobe), dB")
    ax.set_title(r"Pareto front: ENBW vs sidelobe level, $\mathrm{up}(x)$")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_06_pareto.pdf")
    plt.close(fig)
    print("Saved fig_06_pareto.pdf")


if __name__ == "__main__":
    main()
