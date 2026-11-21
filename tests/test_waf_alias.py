import numpy as np

import pywaf
import waf
from waf.fde import FDESpec as AliasFDESpec
from waf.polynomial import upm_spec as alias_upm_spec


def test_waf_is_only_a_transitional_alias_for_pywaf():
    assert waf.AtomicKernel is pywaf.AtomicKernel
    assert waf.FDEIteration is pywaf.FDEIteration
    assert waf.solve_fde is pywaf.solve_fde
    assert AliasFDESpec is pywaf.FDESpec
    assert alias_upm_spec is pywaf.polynomial.upm_spec
    points = np.linspace(-0.5, 0.5, 5)
    np.testing.assert_array_equal(waf.AtomicKernel.up(points), pywaf.AtomicKernel.up(points))
