"""Example 2: Convergence sigma_n -> AF for ENBW optimisation.

For up(x) with N=2, computes optimal ENBW window on perfect splines sigma_n
at n=4,6,...,20 using FDE-based derivatives (no finite differences).

Outputs:
  figures/fig_02a_windows.pdf     — W*_n(t) overlaid for several n
  figures/fig_02b_convergence.pdf — log|J1(W*_n) - J1(W*)| vs n
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from utils import (make_af_up, compute_derivs_fourier_v2,
                   sigma_up_derivs_fde,
                   enbw_optimal_alpha, build_window, FIGURES_DIR)

plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.3})

N_DERIV = 2
NPTS = 8001
N_GRID = 65537  # fine grid for sigma_n interpolation


def gram_and_cost(x, derivs):
    N = len(derivs) - 1
    G = np.zeros((N+1, N+1))
    c = np.zeros(N+1)
    for j in range(N+1):
        c[j] = np.trapezoid(derivs[j], x)
        for k in range(j, N+1):
            G[j, k] = np.trapezoid(derivs[j] * derivs[k], x)
            G[k, j] = G[j, k]
    return G, c


def main():
    # AF limit (via Fourier series — exact)
    _, ft_up, supp, _ = make_af_up()
    x_af, derivs_af = compute_derivs_fourier_v2(ft_up, supp, N_DERIV,
                                                  npts=NPTS, nsum=400)
    G_af, c_af = gram_and_cost(x_af, derivs_af)
    alpha_af, J1_af = enbw_optimal_alpha(G_af, c_af)
    W_af = build_window(alpha_af, derivs_af)
    print(f"AF limit: J1* = {J1_af:.10f}")
    print(f"  alpha* = {alpha_af}")
    print(f"  (note: alpha_1 ~ 5/64 = {5/64:.10f}, "
          f"alpha_2 ~ 1/4096 = {1/4096:.10f})")
    print()

    n_values = list(range(4, 22, 2))
    J1_vals = []
    windows = {}

    for n in n_values:
        # FDE-based derivatives of sigma_n
        x_s, derivs_s = sigma_up_derivs_fde(n_iter=n, N_deriv=N_DERIV,
                                             npts=NPTS, n_grid=N_GRID)
        G_s, c_s = gram_and_cost(x_s, derivs_s)
        try:
            alpha_s, J1_s = enbw_optimal_alpha(G_s, c_s)
        except np.linalg.LinAlgError:
            J1_s = np.nan
            alpha_s = np.full(N_DERIV + 1, np.nan)
        J1_vals.append(J1_s)
        W_s = build_window(alpha_s, derivs_s)
        windows[n] = (x_s, W_s)
        err = abs(J1_s - J1_af)
        print(f"  n={n:2d}: J1 = {J1_s:.10f}, |J1-J1*| = {err:.2e}, "
              f"alpha = [{alpha_s[0]:.6f}, {alpha_s[1]:.8f}, {alpha_s[2]:.10f}]")

    # --- Fig 2a: Windows ---
    fig, ax = plt.subplots(figsize=(7, 4.5))
    show_n = [4, 8, 12, 20]
    for n in show_n:
        if n in windows:
            x_s, W_s = windows[n]
            idx0 = len(x_s) // 2
            W_n = W_s / W_s[idx0] if abs(W_s[idx0]) > 1e-10 else W_s
            ax.plot(x_s, W_n, label=rf"$\sigma_{{{n}}}$", alpha=0.7)
    idx0 = len(x_af) // 2
    W_af_n = W_af / W_af[idx0] if abs(W_af[idx0]) > 1e-10 else W_af
    ax.plot(x_af, W_af_n, "k--", lw=2, label=r"$\mathrm{up}(x)$ limit")
    ax.set_xlabel("$t$")
    ax.set_ylabel("$W^*_n(t)$")
    ax.set_title(r"Convergence $\sigma_n \to \mathrm{up}$, $N=2$ (FDE derivatives)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_02a_windows.pdf")
    plt.close(fig)
    print(f"\nSaved fig_02a_windows.pdf")

    # --- Fig 2b: Convergence rate ---
    errors = [abs(J1 - J1_af) for J1 in J1_vals]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    valid = [(n, e) for n, e in zip(n_values, errors) if e > 1e-15]
    if valid:
        ns, es = zip(*valid)
        ax.semilogy(ns, es, "o-", color="C0", label="numerical")
        # Reference slope O(2^{-n})
        ns_arr = np.array(ns)
        ref = es[0] * 2.0**(-(ns_arr - ns_arr[0]))
        ax.semilogy(ns_arr, ref, "k--", alpha=0.4, label=r"$O(2^{-n})$ reference")
    ax.set_xlabel("$n$ (perfect spline order)")
    ax.set_ylabel(r"$|J_1(W^*_n) - J_1(W^*)|$")
    ax.set_title(r"Convergence rate of ENBW, $\mathrm{up}(x)$, $N=2$")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_02b_convergence.pdf")
    plt.close(fig)
    print(f"Saved fig_02b_convergence.pdf")


if __name__ == "__main__":
    main()
