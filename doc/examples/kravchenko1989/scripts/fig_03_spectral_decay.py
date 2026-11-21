"""Example 3: Spectral decay rates — AF vs perfect splines sigma_n.

For up(x) window with N=1, computes |W~(omega)| for AF and sigma_n
at n=4,8,12,20 using FDE-based derivatives.

Output: figures/fig_03_spectral_decay.pdf
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from utils import (make_af_up, compute_derivs_fourier_v2,
                   sigma_up_derivs_fde,
                   enbw_optimal_alpha, build_window,
                   window_spectrum_db, FIGURES_DIR)

plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.3})

N_DERIV = 1
NPTS = 8001


def gram_cost_opt(x, derivs):
    N = len(derivs) - 1
    G = np.zeros((N+1, N+1))
    c = np.zeros(N+1)
    for j in range(N+1):
        c[j] = np.trapezoid(derivs[j], x)
        for k in range(j, N+1):
            G[j, k] = np.trapezoid(derivs[j] * derivs[k], x)
            G[k, j] = G[j, k]
    alpha, J1 = enbw_optimal_alpha(G, c)
    return alpha, J1


def main():
    # AF limit
    _, ft_up, supp, _ = make_af_up()
    x_af, derivs_af = compute_derivs_fourier_v2(ft_up, supp, N_DERIV,
                                                  npts=NPTS, nsum=400)
    alpha_af, _ = gram_cost_opt(x_af, derivs_af)
    W_af = build_window(alpha_af, derivs_af)

    fig, ax = plt.subplots(figsize=(8, 5))

    # AF spectrum
    omega, _, W_db = window_spectrum_db(W_af, x_af, omega_max=80, n_omega=8000)
    ax.plot(omega[1:], W_db[1:], "k-", lw=2, label=r"$\mathrm{up}(x)$ (AF)")

    # sigma_n spectra via FDE derivatives
    colors = {4: "C1", 8: "C2", 12: "C3", 20: "C4"}
    for n_iter in [4, 8, 12, 20]:
        x_s, derivs_s = sigma_up_derivs_fde(n_iter=n_iter, N_deriv=N_DERIV,
                                              npts=NPTS, n_grid=65537)
        alpha_s, _ = gram_cost_opt(x_s, derivs_s)
        W_s = build_window(alpha_s, derivs_s)
        omega_s, _, W_db_s = window_spectrum_db(W_s, x_s, omega_max=80, n_omega=8000)
        decay_rate = n_iter - 2 * N_DERIV
        ax.plot(omega_s[1:], W_db_s[1:], alpha=0.7, color=colors[n_iter],
                label=rf"$\sigma_{{{n_iter}}}$, decay $\sim\omega^{{-{decay_rate}}}$")

    # Asymptotic slope guides
    for n_iter in [4, 8, 12, 20]:
        slope = -(n_iter - 2 * N_DERIV)
        om = np.array([5, 80])
        ref_db = slope * 20 * np.log10(om / om[0])
        ax.plot(om, ref_db - 30, "--", color=colors[n_iter], alpha=0.4, lw=1)

    ax.set_xlabel(r"$\omega$")
    ax.set_ylabel(r"$|\widetilde{W}(\omega)|$, dB")
    ax.set_title(r"Spectral decay: AF vs $\sigma_n$ (FDE derivatives), $N=1$")
    ax.set_xlim(1, 80)
    ax.set_ylim(-250, 5)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_03_spectral_decay.pdf")
    plt.close(fig)
    print("Saved fig_03_spectral_decay.pdf")


if __name__ == "__main__":
    main()
