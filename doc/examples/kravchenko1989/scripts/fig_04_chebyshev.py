"""Example 4: Chebyshev (minimax) sidelobe minimisation.

For fup_1(x) with N=2, minimise J3 = max_{|omega|>omega_0} |W~(omega)/W~(0)|
numerically via scipy.optimize.minimize.

Outputs:
  figures/fig_04a_window.pdf   — optimal Chebyshev window vs ENBW window
  figures/fig_04b_spectrum.pdf — their spectra showing equioscillation
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize

from utils import (make_af_fup1, compute_derivs_fourier_v2,
                   enbw_optimal_alpha, build_window,
                   window_spectrum_db, FIGURES_DIR)

plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.3})

N_DERIV = 2
NPTS = 12001


def main():
    _, ft_fup1, supp, label = make_af_fup1()
    x, derivs = compute_derivs_fourier_v2(ft_fup1, supp, N_DERIV, npts=NPTS, nsum=400)
    dx = x[1] - x[0]

    # Precompute spectra of basis functions
    omega_max = 60.0
    n_omega = 6000
    omega = np.linspace(0, omega_max, n_omega)
    cos_mat = np.cos(np.outer(omega, x)) * dx  # (n_omega, npts)

    basis_spectra = []
    for j in range(N_DERIV + 1):
        spec = cos_mat @ derivs[j]
        basis_spectra.append(spec)
    basis_spectra = np.array(basis_spectra)  # (N+1, n_omega)

    # Find main lobe boundary (first null of phi spectrum)
    phi_spec = np.abs(basis_spectra[0])
    # Find first minimum after peak
    omega_0_idx = 1
    for i in range(1, n_omega - 1):
        if phi_spec[i] < phi_spec[i-1] and phi_spec[i] < phi_spec[i+1]:
            omega_0_idx = i
            break
    omega_0_idx = max(omega_0_idx, int(3.0 / omega_max * n_omega))  # at least omega=3

    sidelobe_mask = np.arange(n_omega) > omega_0_idx

    def W_spectrum(alpha):
        return alpha @ basis_spectra

    def J3(alpha):
        spec = W_spectrum(alpha)
        dc = abs(spec[0])
        if dc < 1e-15:
            return 1e10
        return np.max(np.abs(spec[sidelobe_mask])) / dc

    # ENBW solution as starting point
    G = np.zeros((N_DERIV+1, N_DERIV+1))
    c = np.zeros(N_DERIV+1)
    for j in range(N_DERIV+1):
        c[j] = np.trapezoid(derivs[j], x)
        for k in range(j, N_DERIV+1):
            G[j, k] = np.trapezoid(derivs[j]*derivs[k], x)
            G[k, j] = G[j, k]
    alpha_enbw, J1_enbw = enbw_optimal_alpha(G, c)
    W_enbw = build_window(alpha_enbw, derivs)

    # Minimax optimisation with constraint W~(0) = 1
    def objective(alpha):
        return J3(alpha)

    def constraint_dc(alpha):
        spec = W_spectrum(alpha)
        return spec[0] - 1.0

    from scipy.optimize import minimize
    result = minimize(objective, alpha_enbw,
                      method="SLSQP",
                      constraints=[{"type": "eq", "fun": constraint_dc}],
                      options={"maxiter": 500, "ftol": 1e-12})

    alpha_cheb = result.x
    J3_cheb = result.fun
    W_cheb = build_window(alpha_cheb, derivs)
    J3_enbw_val = J3(alpha_enbw)

    print(f"ENBW:      alpha = {alpha_enbw}, J3 = {20*np.log10(J3_enbw_val+1e-300):.1f} dB")
    print(f"Chebyshev: alpha = {alpha_cheb}, J3 = {20*np.log10(J3_cheb+1e-300):.1f} dB")

    # --- Fig 4a: Windows ---
    fig, ax = plt.subplots(figsize=(7, 4.5))
    idx0 = len(x) // 2
    ax.plot(x, W_enbw / W_enbw[idx0], label="ENBW optimal")
    ax.plot(x, W_cheb / W_cheb[idx0], label="Chebyshev optimal")
    ax.set_xlabel("$t$")
    ax.set_ylabel("$W^*(t)$")
    ax.set_title(r"$\mathrm{fup}_1(x)$, $N=2$: ENBW vs Chebyshev")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_04a_window.pdf")
    plt.close(fig)

    # --- Fig 4b: Spectra ---
    fig, ax = plt.subplots(figsize=(8, 5))
    omega_e, _, db_enbw = window_spectrum_db(W_enbw, x, omega_max=60, n_omega=6000)
    omega_c, _, db_cheb = window_spectrum_db(W_cheb, x, omega_max=60, n_omega=6000)
    ax.plot(omega_e, db_enbw, label="ENBW optimal")
    ax.plot(omega_c, db_cheb, label="Chebyshev optimal")
    ax.axhline(20*np.log10(J3_cheb + 1e-300), ls=":", color="C1", alpha=0.5,
               label=f"Cheb. level = {20*np.log10(J3_cheb+1e-300):.1f} dB")
    ax.set_xlabel(r"$\omega$")
    ax.set_ylabel(r"$|\widetilde{W}(\omega)|$, dB")
    ax.set_title(r"Spectra: ENBW vs Chebyshev, $\mathrm{fup}_1$, $N=2$")
    ax.set_ylim(-120, 5)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_04b_spectrum.pdf")
    plt.close(fig)

    print("Saved fig_04a_window.pdf, fig_04b_spectrum.pdf")


if __name__ == "__main__":
    main()
