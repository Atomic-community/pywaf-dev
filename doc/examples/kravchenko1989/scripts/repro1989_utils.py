"""Utilities for numerical reproduction of the 1989 atomic windows.

The module keeps the implementation independent from the already existing
ENBW/Pareto scripts in this directory.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
GENERATED_DIR = PROJECT_ROOT / "generated"

PYWAF_ROOT = Path(__file__).resolve().parents[4]
if str(PYWAF_ROOT) not in sys.path:
    sys.path.insert(0, str(PYWAF_ROOT))

from pywaf.kernel import AtomicKernel as AK  # noqa: E402


def ensure_generated_dir() -> Path:
    GENERATED_DIR.mkdir(exist_ok=True)
    return GENERATED_DIR


@dataclass(frozen=True)
class EvenCompactKernel:
    """Even compactly supported kernel reconstructed from its Fourier transform."""

    name: str
    half_support: float
    ft: Callable[[np.ndarray], np.ndarray]

    def evaluate(self, x: np.ndarray, order: int = 0, nsum: int = 1800) -> np.ndarray:
        """Evaluate an even derivative of the kernel by cosine series."""
        if order < 0 or order % 2 != 0:
            raise ValueError("only even non-negative derivative orders are supported")

        x = np.asarray(x, dtype=float)
        out = np.zeros_like(x)
        inside = np.abs(x) <= self.half_support + 1e-14
        if not np.any(inside):
            return out

        scale = 1.0 / self.half_support
        k = np.arange(1, nsum + 1, dtype=float)
        freq = scale * np.pi * k
        coeff = np.asarray(self.ft(freq), dtype=float)
        if order:
            coeff = coeff * ((-1) ** (order // 2)) * np.power(freq, order)

        cos_matrix = np.cos(np.outer(x[inside], freq))
        out[inside] = scale * (cos_matrix @ coeff)
        if order == 0:
            out[inside] += 0.5 * scale
        return out


def make_article_h15_kernel(nprod: int = 18) -> EvenCompactKernel:
    """Kernel from the Fourier-product printed for h_{1,5}(t) in the 1989 note."""

    return EvenCompactKernel(
        name="article_h15",
        half_support=1.0,
        ft=lambda omega: AK.ft_ha(0.5 * np.asarray(omega, dtype=float), a=1.5, nprod=nprod),
    )


def make_article_fup1_kernel(nprod: int = 18) -> EvenCompactKernel:
    """Kernel from the Fourier-product printed for Fup_1(t) in the 1989 note.

    In modern pywaf notation this kernel is the scaled up-function 2*up(2x),
    not modern fup_1(x).
    """

    return EvenCompactKernel(
        name="article_Fup1",
        half_support=0.5,
        ft=lambda omega: AK.ft_up(0.5 * np.asarray(omega, dtype=float), nprod=nprod),
    )


def trapz_weights(x: np.ndarray) -> np.ndarray:
    """Trapezoidal weights for a uniform grid."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or x.size < 2:
        raise ValueError("x must be a 1D grid with at least two nodes")
    dx = x[1] - x[0]
    w = np.full_like(x, dx)
    w[0] = 0.5 * dx
    w[-1] = 0.5 * dx
    return w


def numerical_even_transform(
    x: np.ndarray,
    y: np.ndarray,
    omega: np.ndarray,
    block_size: int = 512,
) -> np.ndarray:
    """Numerical cosine transform int y(x) cos(omega x) dx for even windows."""

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    omega = np.asarray(omega, dtype=float)

    weights = trapz_weights(x) * y
    out = np.empty_like(omega)
    for start in range(0, omega.size, block_size):
        chunk = omega[start : start + block_size]
        out[start : start + block_size] = np.cos(np.outer(chunk, x)) @ weights
    return out


def coherent_gain(x: np.ndarray, y: np.ndarray) -> float:
    return 0.5 * float(np.trapezoid(y, x))


def equivalent_noise_bandwidth(x: np.ndarray, y: np.ndarray) -> float:
    integral = float(np.trapezoid(y, x))
    return 2.0 * float(np.trapezoid(y * y, x)) / (integral * integral)


def interpolate_value(x: np.ndarray, y: np.ndarray, x0: float) -> float:
    return float(np.interp(x0, x, y))


def bandwidth_at_level_db(omega: np.ndarray, amplitude: np.ndarray, level_db: float) -> float:
    """Return the full main-lobe width in Harris-style bin units."""

    target = 10.0 ** (level_db / 20.0)
    below = np.flatnonzero(amplitude <= target)
    if below.size == 0 or below[0] == 0:
        return math.nan
    idx = int(below[0])
    a1 = float(amplitude[idx - 1])
    a2 = float(amplitude[idx])
    o1 = float(omega[idx - 1])
    o2 = float(omega[idx])
    omega_cross = o1 + (target - a1) * (o2 - o1) / (a2 - a1)
    return 2.0 * omega_cross / np.pi


def max_sidelobe_level_db(omega: np.ndarray, response: np.ndarray) -> float:
    """Maximum sidelobe level after the first real zero crossing."""

    real_response = np.real(response)
    sign = np.sign(real_response)
    sign[sign == 0.0] = 1.0
    zero_crossings = np.flatnonzero(sign[:-1] * sign[1:] < 0.0)
    if zero_crossings.size == 0:
        return math.nan
    start = int(zero_crossings[0] + 1)
    peak = float(np.max(np.abs(response[start:]))) / abs(float(response[0]))
    return 20.0 * math.log10(peak)


def spurious_amplitude_modulation_db(analytic_ft: Callable[[np.ndarray], np.ndarray]) -> float:
    dc = float(np.asarray(analytic_ft(np.array([0.0])))[0])
    half_bin = float(np.asarray(analytic_ft(np.array([0.5 * np.pi])))[0])
    return -20.0 * math.log10(abs(half_bin / dc))


def max_conversion_loss_db(enbw: float, pam_db: float) -> float:
    return pam_db + 10.0 * math.log10(enbw)


def cosine_series_coefficients(x: np.ndarray, y: np.ndarray, max_harmonic: int) -> dict[str, float]:
    """Return coefficients of c0 + sum ck cos(k pi x) on [-1, 1]."""

    coeffs: dict[str, float] = {}
    coeffs["c0"] = 0.5 * float(np.trapezoid(y, x))
    for k in range(1, max_harmonic + 1):
        coeffs[f"c{k}"] = float(np.trapezoid(y * np.cos(k * np.pi * x), x))
    return coeffs


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)


def write_markdown(path: Path, text: str) -> None:
    path.parent.mkdir(exist_ok=True)
    path.write_text(text, encoding="utf-8")


def save_profile_csv(path: Path, x: np.ndarray, y: np.ndarray) -> None:
    rows = [{"x": float(xi), "value": float(yi)} for xi, yi in zip(x, y)]
    write_csv(path, ["x", "value"], rows)


def save_spectrum_csv(path: Path, omega: np.ndarray, response: np.ndarray) -> None:
    dc = abs(float(response[0]))
    rows = []
    for om, val in zip(omega, response):
        amp = abs(float(val)) / dc
        rows.append(
            {
                "omega": float(om),
                "bins": float(2.0 * om / np.pi),
                "response": float(val),
                "amplitude": amp,
                "db": 20.0 * math.log10(max(amp, 1e-300)),
            }
        )
    write_csv(path, ["omega", "bins", "response", "amplitude", "db"], rows)


def maybe_make_plots(results: list[dict[str, object]], out_dir: Path) -> list[str]:
    """Create PDF figures when matplotlib is available."""

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return []

    out_paths: list[str] = []
    plt.rcParams.update(
        {
            "figure.figsize": (8.0, 4.8),
            "font.size": 10,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "savefig.bbox": "tight",
        }
    )

    fig, ax = plt.subplots()
    for result in results:
        ax.plot(result["x"], result["y"], label=result["name"])
    ax.set_xlabel("t")
    ax.set_ylabel("W(t)")
    ax.set_title("Kravchenko 1989 windows")
    ax.legend()
    path_profiles = out_dir / "windows_1989_profiles.pdf"
    fig.savefig(path_profiles)
    plt.close(fig)
    out_paths.append(path_profiles.name)

    fig, ax = plt.subplots()
    for result in results:
        ax.plot(result["bins"], result["db"], label=result["name"])
    ax.set_xlim(0.0, 12.0)
    ax.set_ylim(-120.0, 3.0)
    ax.set_xlabel("Frequency, bins")
    ax.set_ylabel("Magnitude, dB")
    ax.set_title("Kravchenko 1989 spectra")
    ax.legend()
    path_spectra = out_dir / "windows_1989_spectra.pdf"
    fig.savefig(path_spectra)
    plt.close(fig)
    out_paths.append(path_spectra.name)
    return out_paths
