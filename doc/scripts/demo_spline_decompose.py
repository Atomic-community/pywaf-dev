#!/usr/bin/env python3
"""Demo: perfect splines and shift decompositions."""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from pywaf.kernel import AtomicKernel as AK
from pywaf import FDEIteration, perfect_spline, polynomial
from pywaf import decompose as dc


def save(path, header, *cols):
    arr = np.column_stack(cols)
    with open(path, "w", encoding="utf-8") as f:
        f.write("# " + header + "\n")
        for row in arr:
            f.write("  ".join(f"{v: .8e}" for v in row) + "\n")


def main():
    out_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    os.makedirs(out_dir, exist_ok=True)

    # 1) sigma_n -> up
    x = np.linspace(-1.0, 1.0, 1201)
    process = FDEIteration(polynomial.upm_spec(1))
    s0 = process.evaluate(x, n=0)
    s1 = process.evaluate(x, n=1)
    s2 = process.evaluate(x, n=2)
    s3 = process.evaluate(x, n=3)
    up = AK.up(x)
    save(
        os.path.join(out_dir, "sigma_up_demo.dat"),
        "x sigma0 sigma1 sigma2 sigma3 up",
        x, s0, s1, s2, s3, up
    )

    # 2) polynomial decomposition x^2 by up-shifts
    poly = dc.decompose_polynomial_by_shifts(
        degree=2,
        phi=AK.up,
        h=0.25,
        interval=(-1.0, 1.0),
        k_min=-7,
        k_max=7,
        n_samples=1201,
    )
    save(
        os.path.join(out_dir, "decomp_poly2_up_demo.dat"),
        "x target recon err",
        poly["x"], poly["target"], poly["recon"], poly["recon"] - poly["target"]
    )

    # 3) elementary function decomposition exp(x) by up-shifts
    dexp = dc.decompose_function_by_shifts(
        func=np.exp,
        phi=AK.up,
        h=0.125,
        interval=(-1.0, 1.0),
        k_min=-15,
        k_max=15,
        n_samples=1201,
    )
    save(
        os.path.join(out_dir, "decomp_exp_up_demo.dat"),
        "x target recon err",
        dexp["x"], dexp["target"], dexp["recon"], dexp["recon"] - dexp["target"]
    )

    print("sigma_n -> up max errors:")
    for n, y, err in perfect_spline.convergence(polynomial.upm_spec(1), x, [0, 1, 2, 3]):
        print(f"  n={n}: {err:.3e}")

    print("x^2 decomposition error:",
          poly["max_abs_error"], poly["l2_error"])
    print("exp decomposition error:",
          dexp["max_abs_error"], dexp["l2_error"])


if __name__ == "__main__":
    main()
