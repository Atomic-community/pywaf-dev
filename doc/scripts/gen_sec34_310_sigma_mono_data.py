#!/usr/bin/env python3
"""Generate perfect-spline and monomial-decomposition data for sections 3.4-3.10."""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from pywaf.kernel import AtomicKernel as AK
from pywaf import FDEIteration, polynomial
from pywaf import decompose as dc


def save(path, header, *cols):
    data = np.column_stack(cols)
    with open(path, "w", encoding="utf-8") as f:
        f.write("# " + header + "\n")
        for row in data:
            f.write("  ".join(f"{v: .8e}" for v in row) + "\n")


def make_sigma_data(out_dir, key, x, sigma_fn, target_fn):
    s0 = sigma_fn(x, n=0)
    s1 = sigma_fn(x, n=1)
    s2 = sigma_fn(x, n=2)
    s3 = sigma_fn(x, n=3)
    s4 = sigma_fn(x, n=4)
    tgt = target_fn(x)
    save(
        os.path.join(out_dir, f"sigma_{key}.dat"),
        "x sigma0 sigma1 sigma2 sigma3 sigma4 target",
        x, s0, s1, s2, s3, s4, tgt,
    )


def make_mono_data(out_dir, key, phi):
    x = np.linspace(0.0, 1.0, 301)
    cols = [x]
    hdr = ["x"]
    for m in range(5):
        res = dc.decompose_polynomial_by_shifts(
            degree=m,
            phi=phi,
            h=0.25,
            interval=(0.0, 1.0),
            k_min=-14,
            k_max=14,
            n_samples=301,
            ridge=1e-9,
        )
        err = np.asarray(res["recon"]) - (x ** m if m > 0 else np.ones_like(x))
        cols.append(err)
        hdr.append(f"err{m}")
    save(os.path.join(out_dir, f"monoerr_{key}.dat"), " ".join(hdr), *cols)


def make_mono_basis_and_coeffs(out_dir, key, phi):
    """Create basis-plot data and explicit coefficient table for x^0..x^4."""
    x = np.linspace(0.0, 1.0, 301)
    k_vals = np.arange(-10, 11, dtype=float)
    h = 0.25

    coeff_rows = []
    for m in range(5):
        res = dc.decompose_polynomial_by_shifts(
            degree=m,
            phi=phi,
            h=h,
            interval=(0.0, 1.0),
            k_min=int(k_vals[0]),
            k_max=int(k_vals[-1]),
            n_samples=301,
            ridge=1e-9,
        )
        c = np.asarray(res["coeffs"], dtype=float)
        k = np.asarray(res["k"], dtype=int)

        # Keep 7 largest terms for basis illustration
        idx_top = np.argsort(np.abs(c))[::-1][:7]
        idx_top = idx_top[np.argsort(k[idx_top])]
        basis = []
        for idx in idx_top:
            basis.append(c[idx] * phi(x - k[idx] * h))
            coeff_rows.append((m, int(k[idx]), float(c[idx])))

        target = x ** m if m > 0 else np.ones_like(x)
        recon = np.asarray(res["recon"], dtype=float)
        mb = max(float(np.max(np.abs(b))) for b in basis) if basis else 1.0
        mt = float(np.max(np.abs(target)))
        scale = 0.45 * mt / mb if mb > 1e-15 else 1.0

        cols = [x]
        hdr = ["x"]
        for i, b in enumerate(basis, start=1):
            cols.append(b)
            hdr.append(f"b{i}")
        cols.extend([recon, target, np.full_like(x, scale)])
        hdr.extend(["recon", "target", "scale"])
        save(
            os.path.join(out_dir, f"mono_basis_{key}_m{m}.dat"),
            " ".join(hdr),
            *cols,
        )

    # Save 7-term explicit coefficients used in basis illustrations.
    coeff_path = os.path.join(out_dir, f"mono_coeffs_{key}.dat")
    with open(coeff_path, "w", encoding="utf-8") as f:
        f.write("# m k coeff\n")
        for m, kk, cc in coeff_rows:
            f.write(f"{m:2d} {kk:3d} {cc: .12e}\n")


def main():
    out_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    os.makedirs(out_dir, exist_ok=True)

    def evaluate_family(spec, x, n):
        return FDEIteration(spec, n_grid=4097).evaluate(x, n=n)

    x_unit = np.linspace(-1.2, 1.2, 601)
    x_fup2 = np.linspace(-2.6, 2.6, 801)
    x_fip32 = np.linspace(-1.7, 1.7, 701)
    x_fpm22 = np.linspace(-2.2, 2.2, 701)

    # 3.4 up_m
    make_sigma_data(
        out_dir, "upm", x_unit,
        sigma_fn=lambda xx, n: evaluate_family(polynomial.upm_spec(2), xx, n),
        target_fn=lambda xx: AK.upm(xx, m=2),
    )
    make_mono_data(out_dir, "upm", lambda z: AK.upm(np.asarray(z), m=2))
    make_mono_basis_and_coeffs(out_dir, "upm", lambda z: AK.upm(np.asarray(z), m=2))

    # 3.5 h_a
    make_sigma_data(
        out_dir, "ha", x_unit,
        sigma_fn=lambda xx, n: evaluate_family(polynomial.chan_spec(3, 1), xx, n),
        target_fn=lambda xx: AK.ha(xx, a=3),
    )
    make_mono_data(out_dir, "ha", lambda z: AK.ha(np.asarray(z), a=3))
    make_mono_basis_and_coeffs(out_dir, "ha", lambda z: AK.ha(np.asarray(z), a=3))

    # 3.6 Xi_n (here n=2)
    make_sigma_data(
        out_dir, "xin", x_unit,
        sigma_fn=lambda xx, n: evaluate_family(polynomial.chan_spec(3, 2), xx, n),
        target_fn=lambda xx: AK.xin(xx, n=2),
    )
    make_mono_data(out_dir, "xin", lambda z: AK.xin(np.asarray(z), n=2))

    # 3.7 fup_n (here n=2)
    make_sigma_data(
        out_dir, "fupn", x_fup2,
        sigma_fn=lambda xx, n: evaluate_family(polynomial.fupn_spec(2), xx, n),
        target_fn=lambda xx: AK.fupn(xx, n=2),
    )
    make_mono_data(out_dir, "fupn", lambda z: AK.fupn(np.asarray(z), n=2))

    # 3.8 ch_{a,n} (a=3, n=2)
    make_sigma_data(
        out_dir, "chan", x_unit,
        sigma_fn=lambda xx, n: evaluate_family(polynomial.chan_spec(3, 2), xx, n),
        target_fn=lambda xx: AK.chan(xx, a=3, n=2),
    )
    make_mono_data(out_dir, "chan", lambda z: AK.chan(np.asarray(z), a=3, n=2))

    # 3.9 fip_{a,n}: use the h_a iteration as the generating operator (a=3)
    make_sigma_data(
        out_dir, "fipan", x_fip32,
        sigma_fn=lambda xx, n: evaluate_family(polynomial.chan_spec(3, 1), xx, n),
        target_fn=lambda xx: AK.fipan(xx, a=3, n=2),
    )
    make_mono_data(out_dir, "fipan", lambda z: AK.fipan(np.asarray(z), a=3, n=2))

    # 3.10 fp_{m,n}: use the up_m iteration as the generating operator (m=2)
    make_sigma_data(
        out_dir, "fpmn", x_fpm22,
        sigma_fn=lambda xx, n: evaluate_family(polynomial.upm_spec(2), xx, n),
        target_fn=lambda xx: AK.fpmn(xx, m=2, n=2),
    )
    make_mono_data(out_dir, "fpmn", lambda z: AK.fpmn(np.asarray(z), m=2, n=2))


if __name__ == "__main__":
    main()
