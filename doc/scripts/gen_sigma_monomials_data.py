#!/usr/bin/env python3
"""Generate data for perfect splines and monomial decompositions."""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from pywaf.kernel import AtomicKernel as AK
from pywaf import FDEIteration, polynomial


def save(path, header, *cols):
    data = np.column_stack(cols)
    with open(path, "w", encoding="utf-8") as f:
        f.write("# " + header + "\n")
        for row in data:
            f.write("  ".join(f"{v: .8e}" for v in row) + "\n")


def coeff_up_monomial(m, k):
    if m == 0:
        return np.ones_like(k, dtype=float)
    if m == 1:
        return k / 4.0
    if m == 2:
        return k ** 2 / 64.0 - 1.0 / 36.0
    if m == 3:
        return k ** 3 / 4096.0 - k / 192.0
    if m == 4:
        return k ** 4 / 1048576.0 - k ** 2 / 6144.0 + 31.0 / 10800.0
    raise ValueError("m must be in [0,4]")


def main():
    out_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    os.makedirs(out_dir, exist_ok=True)

    # Perfect splines sigma_n and limit up
    x_sigma = np.linspace(-1.2, 1.2, 1601)
    process = FDEIteration(polynomial.upm_spec(1), n_grid=4097)
    s0 = process.evaluate(x_sigma, n=0)
    s1 = process.evaluate(x_sigma, n=1)
    s2 = process.evaluate(x_sigma, n=2)
    s3 = process.evaluate(x_sigma, n=3)
    s4 = process.evaluate(x_sigma, n=4)
    up = AK.up(x_sigma)
    save(
        os.path.join(out_dir, "sigma_splines.dat"),
        "x sigma0 sigma1 sigma2 sigma3 sigma4 up",
        x_sigma, s0, s1, s2, s3, s4, up,
    )

    # Monomial decompositions x^0..x^4 via explicit formulas
    x = np.linspace(-1.0, 1.0, 1601)
    cols = [x]
    hdr = ["x"]
    for m in range(5):
        h = 2.0 ** (-m)
        k_max = max(3, 2 ** (m + 1) - 1)
        ks = np.arange(-k_max, k_max + 1, dtype=float)
        c = coeff_up_monomial(m, ks)

        rec = np.zeros_like(x)
        for kk, cc in zip(ks, c):
            rec += cc * AK.up(x - kk * h)

        tgt = x ** m if m > 0 else np.ones_like(x)
        err = rec - tgt
        cols.extend([tgt, rec, err])
        hdr.extend([f"x{m}", f"rec{m}", f"err{m}"])

    save(
        os.path.join(out_dir, "up_monomials.dat"),
        " ".join(hdr),
        *cols,
    )

    # Basis illustrations: selected central shifts + full reconstruction
    for m in range(5):
        h = 2.0 ** (-m)
        k_max = max(3, 2 ** (m + 1) - 1)
        ks = np.arange(-k_max, k_max + 1, dtype=float)
        c = coeff_up_monomial(m, ks)

        target = x ** m if m > 0 else np.ones_like(x)
        recon = np.zeros_like(x)
        for kk, cc in zip(ks, c):
            recon += cc * AK.up(x - kk * h)

        # Up to 9 central basis functions for readability
        nsel = min(9, len(ks))
        center = len(ks) // 2
        lo = center - nsel // 2
        hi = lo + nsel
        ks_sel = ks[lo:hi]
        c_sel = c[lo:hi]

        cols_m = [x]
        hdr_m = ["x"]
        for idx, (kk, cc) in enumerate(zip(ks_sel, c_sel), start=1):
            basis = cc * AK.up(x - kk * h)
            cols_m.append(basis)
            hdr_m.append(f"b{idx}")

        cols_m.extend([recon, target])
        hdr_m.extend(["recon", "target"])
        save(
            os.path.join(out_dir, f"up_mono_basis_m{m}.dat"),
            " ".join(hdr_m),
            *cols_m,
        )


if __name__ == "__main__":
    main()
