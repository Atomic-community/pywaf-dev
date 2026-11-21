"""Example 5: Energy concentration (Slepian-type) — eigenvalue problem.

For up(x) with N=2 and Omega = pi, 2pi, 4pi:
maximise J4(W) = int_{-Omega}^{Omega} |W~|^2 / int |W~|^2
via generalised eigenvalue problem B alpha = lambda G alpha.

Outputs:
  figures/fig_05a_windows.pdf      — optimal windows for three Omega
  figures/fig_05b_concentration.pdf — lambda_max vs Omega curve
  Table 2 printed to stdout
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.linalg import eigh

from utils import (make_af_up, compute_derivs_fourier_v2,
                   build_window, FIGURES_DIR)

plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.3})

N_DERIV = 2
NPTS = 12001


def build_matrices(x, derivs, Omega):
    """Build G (full L2 Gram) and B (band-limited Gram)."""
    N = len(derivs) - 1
    dx = x[1] - x[0]

    # G_{jk} = int derivs[j]*derivs[k] dx  (total energy, Parseval)
    G = np.zeros((N+1, N+1))
    for j in range(N+1):
        for k in range(j, N+1):
            G[j, k] = np.trapezoid(derivs[j] * derivs[k], x)
            G[k, j] = G[j, k]

    # B_{jk} = (1/2pi) int_{-Omega}^{Omega} Wj~(w) Wk~(w)* dw
    # where Wj~(w) = FT of derivs[j]
    # Compute via numerical quadrature in frequency domain
    n_omega = 4000
    omega = np.linspace(0, Omega, n_omega)
    d_omega = omega[1] - omega[0]

    # Spectra of basis functions
    cos_mat = np.cos(np.outer(omega, x)) * dx
    specs = []
    for j in range(N+1):
        specs.append(cos_mat @ derivs[j])
    specs = np.array(specs)  # (N+1, n_omega)

    B = np.zeros((N+1, N+1))
    for j in range(N+1):
        for k in range(j, N+1):
            # Factor 2 for symmetric integration [-Omega, Omega]
            B[j, k] = 2.0 / (2*np.pi) * np.trapezoid(specs[j] * specs[k], omega)
            B[k, j] = B[j, k]

    return G, B


def main():
    _, ft_up, supp, _ = make_af_up()
    x, derivs = compute_derivs_fourier_v2(ft_up, supp, N_DERIV, npts=NPTS, nsum=400)

    Omegas_main = [np.pi, 2*np.pi, 4*np.pi]
    labels_main = [r"$\Omega = \pi$", r"$\Omega = 2\pi$", r"$\Omega = 4\pi$"]

    print("Table 2: Optimal concentration lambda_max")
    print(f"{'Omega':>10s}  {'lambda_max':>12s}")
    print("-" * 26)

    opt_windows = {}
    for Om, lab in zip(Omegas_main, labels_main):
        G, B = build_matrices(x, derivs, Om)
        # Solve generalised eigenvalue problem B alpha = lambda G alpha
        eigvals, eigvecs = eigh(B, G)
        lam_max = eigvals[-1]
        alpha_opt = eigvecs[:, -1]
        # Normalise so W(0)=1 (or integral=1)
        W = build_window(alpha_opt, derivs)
        idx0 = len(x) // 2
        if abs(W[idx0]) > 1e-10:
            alpha_opt = alpha_opt / W[idx0]
            W = W / W[idx0]
        opt_windows[Om] = (W, lam_max, alpha_opt)
        print(f"{Om/np.pi:>8.1f}pi  {lam_max:>12.8f}")

    # --- Fig 5a: Windows ---
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for Om, lab in zip(Omegas_main, labels_main):
        W, lam, _ = opt_windows[Om]
        ax.plot(x, W, label=f"{lab}, $\\lambda_{{\\max}}={lam:.4f}$")
    ax.set_xlabel("$t$")
    ax.set_ylabel("$W^*(t)$")
    ax.set_title(r"Energy-concentration optimal windows, $\mathrm{up}(x)$, $N=2$")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_05a_windows.pdf")
    plt.close(fig)

    # --- Fig 5b: lambda_max vs Omega ---
    Omegas_scan = np.linspace(0.5, 15, 60)
    lam_vals = []
    for Om in Omegas_scan:
        G, B = build_matrices(x, derivs, Om)
        eigvals, _ = eigh(B, G)
        lam_vals.append(eigvals[-1])

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(Omegas_scan / np.pi, lam_vals, "C0-")
    ax.set_xlabel(r"$\Omega / \pi$")
    ax.set_ylabel(r"$\lambda_{\max}$")
    ax.set_title(r"Optimal energy concentration vs bandwidth, $\mathrm{up}(x)$, $N=2$")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_05b_concentration.pdf")
    plt.close(fig)

    print("Saved fig_05a_windows.pdf, fig_05b_concentration.pdf")


if __name__ == "__main__":
    main()
