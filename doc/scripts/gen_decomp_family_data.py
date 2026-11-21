#!/usr/bin/env python3
"""Generate decomposition-illustration data for multiple AF families."""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from pywaf.kernel import AtomicKernel as AK
from pywaf import decompose as dc
from pywaf import iterative as IT


def save(path, header, *cols):
    data = np.column_stack(cols)
    with open(path, "w", encoding="utf-8") as f:
        f.write("# " + header + "\n")
        for row in data:
            f.write("  ".join(f"{v: .8e}" for v in row) + "\n")


def main():
    out_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    os.makedirs(out_dir, exist_ok=True)

    families = {
        "upm": lambda z: AK.upm(z, m=2),
        "ha": lambda z: AK.ha(z, a=3),
        "xin": lambda z: AK.xin(z, n=2),
        "fupn": lambda z: AK.fupn(z, n=2),
        "chan": lambda z: AK.chan(z, a=3, n=2),
        "fipan": lambda z: AK.fipan(z, a=3, n=2),
        "fpmn": lambda z: AK.fpmn(z, m=2, n=2),
        "eupa": lambda z: AK.eupa(z, a=2).real,
        "hupa": lambda z: AK.hupa(z, a=2),
        "tupa": lambda z: AK.tupa(z, a=0.5).real,
        "scupa": lambda z: AK.scupa(z, a=0.5),
        "ftr": lambda z: AK.ftr(z, N=3).real,
        "fsc": lambda z: AK.fsc(z, N=3),
        "gkh": lambda z: AK.gkh(np.asarray(z), kappa=3.0, h=1.0),
        "la": lambda z: IT.la_func(np.asarray(z), n_iter=9)[0],
    }

    x = np.linspace(0.0, 1.0, 301)
    target = np.exp(x)
    target_max = float(np.max(np.abs(target)))

    for name, phi in families.items():
        res = dc.decompose_function_by_shifts(
            func=np.exp,
            phi=phi,
            h=0.25,
            interval=(0.0, 1.0),
            k_min=-10,
            k_max=10,
            n_samples=301,
            ridge=1e-8,
        )

        k = res["k"]
        c = res["coeffs"]
        idx_top = np.argsort(np.abs(c))[::-1][:7]
        idx_top = idx_top[np.argsort(k[idx_top])]

        basis_cols = []
        for idx in idx_top:
            kk = k[idx]
            cc = c[idx]
            basis_cols.append(cc * phi(x - kk * 0.25))

        mb = max(float(np.max(np.abs(b))) for b in basis_cols) if basis_cols else 1.0
        scale = 0.45 * target_max / mb if mb > 1e-15 else 1.0

        cols = [x]
        header = ["x"]
        for i, b in enumerate(basis_cols, start=1):
            cols.append(b)
            header.append(f"b{i}")
        cols.append(np.asarray(res["recon"]))
        cols.append(target)
        cols.append(np.full_like(x, scale))
        header.extend(["recon", "target", "scale"])

        save(
            os.path.join(out_dir, f"decomp_{name}.dat"),
            " ".join(header),
            *cols,
        )


if __name__ == "__main__":
    main()
