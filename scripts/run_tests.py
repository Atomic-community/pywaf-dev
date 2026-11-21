"""Run tests with optional features enabled or unavailable."""
import os
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
os.chdir(root)
sys.path.insert(0, str(root))
if len(sys.argv) != 2 or sys.argv[1] not in ('base', 'full'):
    raise SystemExit('usage: python scripts/run_tests.py {base|full}')
if sys.argv[1] == 'base':
    os.environ['PYTEST_DISABLE_PLUGIN_AUTOLOAD'] = '1'
    for module in ('flint', 'sympy', 'numba'):
        sys.modules[module] = None
import pytest
raise SystemExit(pytest.main(['-q', '-p', 'no:cacheprovider', 'tests']))
