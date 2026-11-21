"""Reproduce the atomic windows from Kravchenko 1989.

Outputs:
- generated profile/spectrum CSVs
- metric summaries
- kernel comparison diagnostics
- a short research note
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from repro1989_utils import (
    AK,
    EvenCompactKernel,
    bandwidth_at_level_db,
    coherent_gain,
    cosine_series_coefficients,
    ensure_generated_dir,
    equivalent_noise_bandwidth,
    make_article_fup1_kernel,
    make_article_h15_kernel,
    max_conversion_loss_db,
    max_sidelobe_level_db,
    maybe_make_plots,
    numerical_even_transform,
    save_profile_csv,
    save_spectrum_csv,
    spurious_amplitude_modulation_db,
    write_csv,
    write_json,
    write_markdown,
)
from pywaf.window import Window


NSUM = 1800
NPROD = 18
W3_PRINTED = (1.790509e-2, 9.326176e-5, 1.190702e-7)
GRID_POINTS = 4001
OMEGA_POINTS = 20001
OMEGA_MAX = 80.0
VERIFY_OMEGA_POINTS = 4001

PUBLISHED = {
    "W1": {"sll_db": -51.0, "bw6_bins": 2.54, "pam_db": 0.84, "cg": 0.55, "mcl_db": 1.74},
    "W2": {"sll_db": -51.0, "bw6_bins": 2.35, "pam_db": 1.07},
    "W3": {"sll_db": -61.0, "bw6_bins": 2.35, "pam_db": 1.05},
}


@dataclass
class WindowResult:
    name: str
    window: Window
    x: np.ndarray
    y: np.ndarray
    omega: np.ndarray
    response: np.ndarray
    metrics: dict[str, float]
    metadata: dict[str, float | str]
    verification: dict[str, float]


def article_h15_proxy(x: np.ndarray) -> np.ndarray:
    return 2.0 * AK.ha(2.0 * np.asarray(x, dtype=float), a=1.5, nsum=500, nprod=NPROD)


def article_fup1_proxy_up(x: np.ndarray) -> np.ndarray:
    return 2.0 * AK.up(2.0 * np.asarray(x, dtype=float), nsum=500, nprod=NPROD)


def article_fup1_proxy_fup(x: np.ndarray) -> np.ndarray:
    return 2.0 * AK.fupn(2.0 * np.asarray(x, dtype=float), n=1, nsum=500, nprod=NPROD)


def build_window_result(
    name: str,
    x: np.ndarray,
    window: Window,
    analytic_ft,
    metadata: dict[str, float | str],
) -> WindowResult:
    y = window.sample(x.size)
    omega = np.linspace(0.0, OMEGA_MAX, OMEGA_POINTS)
    response = analytic_ft(omega)

    amp = np.abs(response) / abs(float(response[0]))
    metrics = {
        "cg": coherent_gain(x, y),
        "enbw": equivalent_noise_bandwidth(x, y),
        "pam_db": spurious_amplitude_modulation_db(analytic_ft),
        "bw6_bins": bandwidth_at_level_db(omega, amp, level_db=-6.0),
        "sll_db": max_sidelobe_level_db(omega, response),
    }
    metrics["mcl_db"] = max_conversion_loss_db(metrics["enbw"], metrics["pam_db"])

    omega_verify = np.linspace(0.0, OMEGA_MAX, VERIFY_OMEGA_POINTS)
    response_numeric = numerical_even_transform(x, y, omega_verify)
    response_analytic = analytic_ft(omega_verify)
    abs_err = np.max(np.abs(response_numeric - response_analytic))
    abs_ref = np.max(np.abs(response_analytic))
    verification = {
        "transform_abs_max": float(abs_err),
        "transform_rel_max": float(abs_err / max(abs_ref, 1e-300)),
    }
    return WindowResult(name, window, x, y, omega, response, metrics, metadata, verification)


def _centered_window(profile):
    window = Window(profile, (-1, 1), normalize_continuous="center")
    factor = 1.0 / profile(np.array([0.0]))[0]
    return window, factor


def build_w1(kernel: EvenCompactKernel, x: np.ndarray) -> WindowResult:
    def profile(points):
        return kernel.evaluate(points, nsum=NSUM) + kernel.evaluate(points, order=2, nsum=NSUM) / 121

    window, gamma = _centered_window(profile)

    def analytic_ft(omega):
        return gamma * kernel.ft(omega) * (1 - omega**2 / 121)

    metadata = {"gamma": gamma, "formula": "gamma*(h + h''/121)"}
    return build_window_result("W1", x, window, analytic_ft, metadata)


def build_w3(kernel: EvenCompactKernel, x: np.ndarray, coefficients=W3_PRINTED) -> WindowResult:
    c2, c4, c6 = coefficients
    terms = ((0, 1.0), (2, c2), (4, c4), (6, c6))

    def profile(points):
        return sum(c * kernel.evaluate(points, order=order, nsum=NSUM) for order, c in terms)

    window, gamma = _centered_window(profile)

    def analytic_ft(omega):
        return gamma * kernel.ft(omega) * (1 - c2*omega**2 + c4*omega**4 - c6*omega**6)

    metadata = {
        "gamma": gamma,
        "formula": "gamma*(h + c2*h'' + c4*h^(4) + c6*h^(6))",
        "c2": c2,
        "c4": c4,
        "c6": c6,
    }
    return build_window_result("W3", x, window, analytic_ft, metadata)


def build_w2_candidate(
    name: str,
    kernel: EvenCompactKernel,
    x: np.ndarray,
    coeff: float,
    derivative_mode: str,
) -> WindowResult:
    scale = 0.75
    if derivative_mode == "literal":
        derivative_coeff = coeff
    elif derivative_mode == "chainrule":
        derivative_coeff = coeff * scale**2
    else:
        raise ValueError(f"unsupported derivative mode: {derivative_mode}")

    def profile(points):
        arg = scale * points
        return kernel.evaluate(arg, nsum=NSUM) + derivative_coeff * kernel.evaluate(arg, order=2, nsum=NSUM)

    window, alpha = _centered_window(profile)

    def analytic_ft(omega):
        frequency = omega / scale
        return alpha / scale * kernel.ft(frequency) * (1 - derivative_coeff * frequency**2)

    metadata = {"alpha": alpha, "coeff": coeff, "derivative_mode": derivative_mode, "kernel": kernel.name}
    return build_window_result(name, x, window, analytic_ft, metadata)


def make_kernel_checks(h_kernel: EvenCompactKernel, f_kernel: EvenCompactKernel) -> dict[str, float]:
    x_h = np.linspace(-1.0, 1.0, 2001)
    x_f = np.linspace(-0.5, 0.5, 2001)

    h_article = h_kernel.evaluate(x_h, order=0, nsum=NSUM)
    h_proxy = article_h15_proxy(x_h)

    f_article = f_kernel.evaluate(x_f, order=0, nsum=NSUM)
    f_proxy_up = article_fup1_proxy_up(x_f)
    f_proxy_fup = article_fup1_proxy_fup(x_f)

    return {
        "h15_vs_2ha2x_max_abs": float(np.max(np.abs(h_article - h_proxy))),
        "Fup1_vs_2up2x_max_abs": float(np.max(np.abs(f_article - f_proxy_up))),
        "Fup1_vs_2fup12x_max_abs": float(np.max(np.abs(f_article - f_proxy_fup))),
    }


def metrics_row(result: WindowResult) -> dict[str, object]:
    row: dict[str, object] = {"window": result.name}
    for key, value in result.metrics.items():
        row[key] = value
    for key, value in result.verification.items():
        row[key] = value
    for key, value in result.metadata.items():
        row[f"meta_{key}"] = value

    published = PUBLISHED.get(result.name, {})
    for key, value in published.items():
        row[f"paper_{key}"] = value
        row[f"delta_{key}"] = result.metrics.get(key, math.nan) - value
    return row


def candidate_distance(result: WindowResult) -> float:
    """Distance to the paper row for W2 using the three published metrics."""
    paper = PUBLISHED["W2"]
    return (
        abs(result.metrics["sll_db"] - paper["sll_db"])
        + 10.0 * abs(result.metrics["bw6_bins"] - paper["bw6_bins"])
        + 10.0 * abs(result.metrics["pam_db"] - paper["pam_db"])
    )


def best_w3_simple_edit(kernel: EvenCompactKernel, result: WindowResult) -> float:
    """Test one sign change or one misplaced decimal point at a time."""
    squared_frequency = result.omega**2
    spectrum = kernel.ft(result.omega)
    terms = (result.metadata[key] * (-squared_frequency)**order
             for order, key in enumerate(("c2", "c4", "c6"), start=1))
    return min(
        max_sidelobe_level_db(result.omega,
                              result.response + (factor - 1)*term*spectrum*result.metadata["gamma"])
        for term in terms for factor in (-1, 0.1, 10)
    )


def build_note(
    kernel_checks: dict[str, float],
    results: list[WindowResult],
    w2_candidates: list[WindowResult],
    plot_files: list[str],
    w3_simple_edit_sll: float,
) -> str:
    result_map = {result.name: result for result in results}
    w1_coeffs = cosine_series_coefficients(result_map["W1"].x, result_map["W1"].y, max_harmonic=5)
    best_w2 = min(w2_candidates, key=candidate_distance)

    lines: list[str] = []
    lines.append("# Kravchenko 1989 numerical reproduction")
    lines.append("")
    lines.append(
        "The three printed profiles are sampled through `pywaf.window.Window` with continuous "
        "center normalization. The spectrum is scaled to its zero-frequency value for the "
        "sidelobe and bandwidth measurements."
    )
    lines.append("")
    lines.append("## Kernel checks")
    lines.append(
        f"- The printed Fourier-product for `h_{{1,5}}` matches modern `2*h_{{1.5}}(2x)` "
        f"with max abs difference {kernel_checks['h15_vs_2ha2x_max_abs']:.3e}."
    )
    lines.append(
        f"- The printed Fourier-product for `Fup_1` matches modern `2*up(2x)` "
        f"with max abs difference {kernel_checks['Fup1_vs_2up2x_max_abs']:.3e}."
    )
    lines.append(
        f"- The same `Fup_1` does not match `2*fup_1(2x)`; the max abs difference on the common support is "
        f"{kernel_checks['Fup1_vs_2fup12x_max_abs']:.3e}."
    )
    lines.append("")
    lines.append("## Window metrics")
    lines.append("")
    lines.append("| Window | SLL calc | SLL paper | 6 dB calc | 6 dB paper | PAM calc | PAM paper | CG calc | MCL calc |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name in ("W1", "W2", "W3"):
        result = result_map[name]
        paper = PUBLISHED[name]
        lines.append(
            f"| {name} | {result.metrics['sll_db']:.2f} | {paper.get('sll_db', math.nan):.2f} | "
            f"{result.metrics['bw6_bins']:.2f} | {paper.get('bw6_bins', math.nan):.2f} | "
            f"{result.metrics['pam_db']:.2f} | {paper.get('pam_db', math.nan):.2f} | "
            f"{result.metrics['cg']:.3f} | {result.metrics['mcl_db']:.2f} |"
        )
    lines.append("")
    lines.append("## Observations")
    lines.append(
        f"- `W1` reproduces the published sidelobe level and the 6 dB width well "
        f"(`SLL = {result_map['W1'].metrics['sll_db']:.2f} dB`, `6 dB = {result_map['W1'].metrics['bw6_bins']:.2f}`), "
        f"but its coherent gain is only `{result_map['W1'].metrics['cg']:.3f}` under the literal formula."
    )
    lines.append(
        f"- The same literal `W1` reconstruction gives `gamma = {result_map['W1'].metadata['gamma']:.6f}`, "
        "whereas the paper prints `gamma = 1.0696`; this mismatch is now explicit rather than hidden."
    )
    lines.append(
        f"- The linear reading of the `W3` formula remains noticeably weaker than the paper row "
        f"(`SLL = {result_map['W3'].metrics['sll_db']:.2f} dB` versus `-61 dB`). "
        "The duplicated `h` at the start of the printed formula is read as a typographical error, "
        "following the linear derivative ansatz on page 79. A constant normalization cannot change SLL."
    )
    lines.append(
        f"- For `W3`, changing the sign or shifting the decimal point in one derivative "
        f"coefficient at a time gives at best {w3_simple_edit_sll:.2f} dB."
    )
    lines.append(
        f"- For `W2`, the best match among the tested variants is `{best_w2.name}` "
        f"(coeff = {best_w2.metadata['coeff']}, mode = {best_w2.metadata['derivative_mode']})."
    )
    lines.append(
        f"- Squaring the first sinc factor gives the scaled modern `2*fup_1(2x)`. "
        f"After the argument scaling by `3/4`, its half-support is one and its metrics are "
        f"(`SLL = {best_w2.metrics['sll_db']:.2f} dB`, `6 dB = {best_w2.metrics['bw6_bins']:.2f}`, "
        f"`PAM = {best_w2.metrics['pam_db']:.2f} dB`)."
    )
    lines.append(
        "- The printed line for `alpha` in the scan is inconsistent with the `0.0036` coefficient; "
        "the runner therefore keeps the literal time-domain formula and records the ambiguity instead of fitting it away."
    )
    lines.append(
        "- For the printed product, `Fup_1''(0)` vanishes and both derivative coefficients give "
        "the same `alpha = 0.5`. The coefficient change still affects the spectrum."
    )
    lines.append("")
    lines.append("## W2 candidates")
    lines.append("")
    lines.append("| Candidate | coeff | mode | SLL | 6 dB | PAM | alpha |")
    lines.append("| --- | ---: | --- | ---: | ---: | ---: | ---: |")
    for candidate in w2_candidates:
        lines.append(
            f"| {candidate.name} | {candidate.metadata['coeff']:.4f} | {candidate.metadata['derivative_mode']} | "
            f"{candidate.metrics['sll_db']:.2f} | {candidate.metrics['bw6_bins']:.2f} | "
            f"{candidate.metrics['pam_db']:.2f} | {candidate.metadata['alpha']:.6f} |"
        )
    lines.append("")
    lines.append("## W1 cosine series")
    lines.append("")
    lines.append(
        f"- Literal reproduction gives `c0 = {w1_coeffs['c0']:.4f}`, "
        f"`c1 = {w1_coeffs['c1']:.4f}`, `c2 = {w1_coeffs['c2']:.4f}`, "
        f"`c4 = {w1_coeffs['c4']:.4f}`, `c5 = {w1_coeffs['c5']:.5f}`."
    )
    lines.append(
        "- In the printed cosine approximation, changing `c4` from `0.0135` to `0.00135` "
        "moves the value at zero from `1.01218` to `1.00003`. It also brings `c4/c1` "
        "close to the ratio from the exact formula. The absolute coefficients still differ."
    )
    lines.append("")
    lines.append("## Context")
    lines.append(
        "- The `h_{1.5}` line connects directly to the later `h_{1.5}` and `ch_{a,n}` window family studied in `konovalov2015`."
    )
    lines.append(
        "- The older `Fup_n` notation remains consistent with the `Fup_0(x)=up(x)` convention used in `gorshkov1991`, "
        "and is not interchangeable with modern unit-area `fup_n(x)`."
    )
    if plot_files:
        lines.append("")
        lines.append("## Generated figures")
        for filename in plot_files:
            lines.append(f"- `{filename}`")
    lines.append("")
    lines.append("## Verification")
    for result in [*results, best_w2]:
        lines.append(
            f"- {result.name}: direct cosine transform vs analytic spectrum `max rel error = "
            f"{result.verification['transform_rel_max']:.3e}`."
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    out_dir = ensure_generated_dir()

    h_kernel = make_article_h15_kernel(nprod=NPROD)
    f_kernel = make_article_fup1_kernel(nprod=NPROD)
    squared_f_kernel = EvenCompactKernel(
        name="article_Fup1_squared",
        half_support=0.75,
        ft=lambda omega: AK.ft_fupn(0.5 * omega, n=1, nprod=NPROD),
    )
    kernel_checks = make_kernel_checks(h_kernel, f_kernel)
    write_json(out_dir / "kernel_checks.json", kernel_checks)

    x = np.linspace(-1.0, 1.0, GRID_POINTS)

    w1 = build_w1(h_kernel, x)
    w3 = build_w3(h_kernel, x)
    w2 = build_w2_candidate("W2", f_kernel, x, coeff=0.0036, derivative_mode="literal")

    main_results = [w1, w2, w3]

    candidate_specs = [
        ("W2_literal_0p0036", 0.0036, "literal"),
        ("W2_chainrule_0p0036", 0.0036, "chainrule"),
        ("W2_literal_0p0360", 0.0360, "literal"),
        ("W2_chainrule_0p0360", 0.0360, "chainrule"),
    ]
    w2_candidates = [build_w2_candidate(name, f_kernel, x, coeff, mode) for name, coeff, mode in candidate_specs]
    w2_candidates.extend(
        build_w2_candidate(f"W2_squared_{mode}_{coeff:.4f}", squared_f_kernel, x, coeff, mode)
        for _, coeff, mode in candidate_specs
    )

    summary_rows = [metrics_row(result) for result in main_results]
    summary_fields: list[str] = []
    for row in summary_rows:
        for key in row:
            if key not in summary_fields:
                summary_fields.append(key)
    write_csv(out_dir / "metrics_summary.csv", summary_fields, summary_rows)

    candidate_rows = []
    for candidate in w2_candidates:
        row = metrics_row(candidate)
        row["distance_to_paper"] = candidate_distance(candidate)
        candidate_rows.append(row)
    candidate_fields: list[str] = []
    for row in candidate_rows:
        for key in row:
            if key not in candidate_fields:
                candidate_fields.append(key)
    write_csv(out_dir / "w2_candidates.csv", candidate_fields, candidate_rows)

    for result in main_results:
        save_profile_csv(out_dir / f"{result.name.lower()}_profile.csv", result.x, result.y)
        save_spectrum_csv(out_dir / f"{result.name.lower()}_spectrum.csv", result.omega, result.response)

    plot_payload = []
    for result in main_results:
        plot_payload.append(
            {
                "name": result.name,
                "x": result.x,
                "y": result.y,
                "bins": 2.0 * result.omega / np.pi,
                "db": 20.0
                * np.log10(np.maximum(np.abs(result.response) / abs(float(result.response[0])), 1e-300)),
            }
        )
    plot_files = maybe_make_plots(plot_payload, out_dir)

    note = build_note(kernel_checks, main_results, w2_candidates, plot_files, best_w3_simple_edit(h_kernel, w3))
    write_markdown(out_dir / "research_note.md", note)

    print(f"Wrote outputs to {out_dir}")


if __name__ == "__main__":
    main()
