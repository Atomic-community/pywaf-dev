"""Example 7: Comparison of AF windows with classical windows.

Computes ENBW (J1) and max sidelobe level (J3) for:
  - Classical: Hann, Hamming, Blackman, Kaiser(beta=8)
  - AF optimal: up N=2, fup_1 N=2, h_{1.5} N=2

Outputs:
  figures/fig_07_comparison.pdf — scatter plot (ENBW, sidelobe dB)
  Table 3 printed to stdout
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from utils import (make_af_up, make_af_ha, make_af_fup1,
                   compute_derivs_fourier_v2, enbw_optimal_alpha,
                   build_window, FIGURES_DIR)

plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.3})

NPTS = 12001
N_DERIV = 2


def compute_metrics(W, x, omega_max=80.0, n_omega=8000):
    """Compute J1 (ENBW) and J3 (max sidelobe in dB) for a window."""
    dx = x[1] - x[0]
    intW = np.trapezoid(W, x)
    normW2 = np.trapezoid(W**2, x)
    J1 = normW2 / intW**2 if abs(intW) > 1e-15 else np.inf

    # Spectrum
    omega = np.linspace(0, omega_max, n_omega)
    cos_mat = np.cos(np.outer(omega, x)) * dx
    spec = cos_mat @ W
    dc = abs(spec[0])

    # Find main lobe boundary (first local min)
    abs_spec = np.abs(spec)
    omega_0_idx = 1
    for i in range(2, n_omega - 1):
        if abs_spec[i] < abs_spec[i-1] and abs_spec[i] < abs_spec[i+1]:
            omega_0_idx = i
            break

    if omega_0_idx < n_omega - 2:
        J3 = np.max(abs_spec[omega_0_idx:]) / dc if dc > 1e-15 else np.inf
    else:
        J3 = 0.0

    J3_db = 20 * np.log10(J3 + 1e-300)
    return J1, J3_db


def classical_windows(npts):
    """Generate classical windows on [-1, 1]."""
    x = np.linspace(-1, 1, npts)
    t01 = (x + 1) / 2  # map to [0, 1]

    windows = {}
    # Hann
    windows["Hann"] = 0.5 * (1 - np.cos(2*np.pi*t01))
    # Hamming
    windows["Hamming"] = 0.54 - 0.46 * np.cos(2*np.pi*t01)
    # Blackman
    windows["Blackman"] = (0.42 - 0.5*np.cos(2*np.pi*t01)
                           + 0.08*np.cos(4*np.pi*t01))
    # Kaiser beta=8
    from scipy.signal import windows as sigwin
    windows["Kaiser(8)"] = sigwin.kaiser(npts, beta=8)

    return x, windows


def af_optimal_window(ft_func, supp, N, npts=NPTS):
    x, derivs = compute_derivs_fourier_v2(ft_func, supp, N, npts=npts, nsum=400)
    G = np.zeros((N+1, N+1))
    c = np.zeros(N+1)
    for j in range(N+1):
        c[j] = np.trapezoid(derivs[j], x)
        for k in range(j, N+1):
            G[j, k] = np.trapezoid(derivs[j]*derivs[k], x)
            G[k, j] = G[j, k]
    alpha, J1 = enbw_optimal_alpha(G, c)
    W = build_window(alpha, derivs)
    # Normalise peak to 1
    idx0 = len(x) // 2
    if abs(W[idx0]) > 1e-10:
        W = W / W[idx0]
    return x, W


def main():
    # Classical windows
    x_cl, cl_windows = classical_windows(NPTS)

    # AF windows
    af_specs = [
        (r"$\mathrm{up}$, $N$=2", *make_af_up()),
        (r"$h_{1.5}$, $N$=2", *make_af_ha(1.5)),
        (r"$\mathrm{fup}_1$, $N$=2", *make_af_fup1()),
    ]

    results = []

    print("Table 3: Window comparison")
    print(f"{'Window':>20s}  {'ENBW':>8s}  {'Sidelobe dB':>12s}")
    print("-" * 44)

    # Classical
    for name, W in cl_windows.items():
        J1, J3_db = compute_metrics(W, x_cl)
        results.append((name, J1, J3_db, "classical"))
        print(f"{name:>20s}  {J1:>8.4f}  {J3_db:>12.1f}")

    # AF
    for name, phi, ft, supp, label in af_specs:
        x_af, W_af = af_optimal_window(ft, supp, N_DERIV)
        J1, J3_db = compute_metrics(W_af, x_af)
        results.append((name, J1, J3_db, "af"))
        print(f"{name:>20s}  {J1:>8.4f}  {J3_db:>12.1f}")

    # --- Fig 7: Scatter plot ---
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, J1, J3_db, kind in results:
        marker = "o" if kind == "classical" else "*"
        size = 80 if kind == "classical" else 150
        color = "C0" if kind == "classical" else "C3"
        ax.scatter(J1, J3_db, marker=marker, s=size, color=color, zorder=5)
        ax.annotate(name, (J1, J3_db), fontsize=8,
                    textcoords="offset points", xytext=(5, 5))

    # Legend
    ax.scatter([], [], marker="o", s=80, color="C0", label="Classical")
    ax.scatter([], [], marker="*", s=150, color="C3", label="AF optimal")
    ax.set_xlabel(r"ENBW ($J_1$)")
    ax.set_ylabel("Max sidelobe level, dB ($J_3$)")
    ax.set_title("Window comparison: AF vs classical")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_07_comparison.pdf")
    plt.close(fig)
    print("\nSaved fig_07_comparison.pdf")


if __name__ == "__main__":
    main()
