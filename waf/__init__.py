"""Transitional alias for the canonical :mod:`pywaf` package."""

import importlib
import sys

from pywaf import *

_submodules = (
    'kernel', 'polynomial', 'exponential', 'trigonometric', 'composite',
    'fde', 'fde_iteration', 'fast_af', 'iterative', 'perfect_spline',
    'decompose', 'operator_atom', 'tensor_atom', 'wavelet', 'genwavelet', 'window',
)
for _name in _submodules:
    sys.modules[f'{__name__}.{_name}'] = importlib.import_module(f'pywaf.{_name}')
del _name, _submodules, importlib, sys
