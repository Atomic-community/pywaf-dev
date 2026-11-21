"""Example 1: Optimal ENBW windows for three atomic functions.

Computes optimal alpha_j minimising J1(W) = ||W||^2 / (int W)^2
for W(t) = sum_{j=0}^N alpha_j phi^{(2j)}(t), with phi = up, h_{1.5}, fup_1.

Outputs:
  figures/fig_01a_windows.pdf   — optimal windows W*(t) at N=2
  figures/fig_01b_spectra.pdf   — their spectra |W~(omega)| in dB
  Table 1 printed to stdout     — J1* for all (phi, N) combinations
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from utils import (make_af_up, make_af_ha, make_af_fup1,
                   compute_derivs_fourier_v2, enbw_optimal_alpha,
                   build_window, window_spectrum_db, FIGURES_DIR)

plt.rcParams.update({
    "font.size": 11,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.figsize": (7, 4.5),
})


def run_enbw(ft_func, support, N, npts=16001, nsum=300):
    """Compute Gram matrix, optimal alpha, J1*, window, and spectrum."""
    x, derivs = compute_derivs_fourier_v2(ft_func, support, N, npts, nsum)
    dx = x[1] - x[0]

    # Gram matrix G_{jk} = int derivs[j] * derivs[k] dx
    G = np.zeros((N + 1, N + 1))
    for j in range(N + 1):
        for k in range(j, N + 1):
            G[j, k] = np.trapezoid(derivs[j] * derivs[k], x)
            G[k, j] = G[j, k]

    # Cost vector c_j = int derivs[j] dx
    c = np.zeros(N + 1)
    for j in range(N + 1):
        c[j] = np.trapezoid(derivs[j], x)

    alpha, J1 = enbw_optimal_alpha(G, c)
    W = build_window(alpha, derivs)
    return x, W, alpha, J1


def main():
    afs = [
        ("up", *make_af_up()),
        ("h_{1.5}", *make_af_ha(1.5)),
        ("fup_1", *make_af_fup1()),
    ]

    # --- Table 1: J1* for all (phi, N) ---
    print("Table 1: Optimal ENBW  J1*")
    print(f"{'AF':>10s}", end="")
    for N in range(4):
        print(f"  N={N:d}      ", end="")
    print()
    print("-" * 60)

    results_N2 = {}
    for name, phi, ft, supp, label in afs:
        print(f"{name:>10s}", end="")
        for N in range(4):
            x, W, alpha, J1 = run_enbw(ft, supp, N)
            print(f"  {J1:.6f}", end="")
            if N == 2:
                results_N2[name] = (x, W, alpha, J1, supp, label)
        print()

    # --- Fig 1a: Windows at N=2 ---
    fig, ax = plt.subplots()
    for name in ["up", "h_{1.5}", "fup_1"]:
        x, W, alpha, J1, supp, label = results_N2[name]
        # Normalise W so W(0) ~ 1
        idx0 = len(x) // 2
        W_norm = W / W[idx0] if abs(W[idx0]) > 1e-10 else W
        ax.plot(x, W_norm, label=f"{label}, $J_1^*={J1:.4f}$")
    ax.set_xlabel("$t$")
    ax.set_ylabel("$W^*(t)$")
    ax.set_title("Optimal ENBW windows, $N=2$")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_01a_windows.pdf")
    plt.close(fig)
    print(f"\nSaved {FIGURES_DIR / 'fig_01a_windows.pdf'}")

    # --- Fig 1b: Spectra ---
    fig, ax = plt.subplots()
    for name in ["up", "h_{1.5}", "fup_1"]:
        x, W, alpha, J1, supp, label = results_N2[name]
        omega, _, W_db = window_spectrum_db(W, x, omega_max=60, n_omega=6000)
        ax.plot(omega, W_db, label=label)
    ax.set_xlabel(r"$\omega$")
    ax.set_ylabel(r"$|{\widetilde W}^*(\omega)|$, dB")
    ax.set_title("Spectra of optimal ENBW windows, $N=2$")
    ax.set_ylim(-120, 5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_01b_spectra.pdf")
    plt.close(fig)
    print(f"Saved {FIGURES_DIR / 'fig_01b_spectra.pdf'}")


if __name__ == "__main__":
    main()
