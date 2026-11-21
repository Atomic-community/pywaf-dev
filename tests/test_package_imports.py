"""Public imports and distribution contents after the pywaf migration."""

from fractions import Fraction
from pathlib import Path
import importlib
import json
import shutil
import subprocess
import sys
import tarfile
import zipfile

import numpy as np
import pytest

import pywaf
from pywaf.dyadic import upm_dyadic
from pywaf.fde import FDESpec
from pywaf.polynomial import upm_spec
from pywaf.verify import complex_step_deriv


def test_canonical_public_imports():
    assert pywaf.FDESpec is FDESpec
    assert pywaf.polynomial.upm_spec is upm_spec
    assert importlib.import_module('pywaf.dyadic').upm_dyadic is upm_dyadic
    assert importlib.import_module('pywaf.verify').complex_step_deriv is complex_step_deriv
    assert upm_dyadic(0, level=0, exact=True) == Fraction(1)
    np.testing.assert_allclose(complex_step_deriv(lambda x: x*x, [.25, .5]), [.5, 1.])


def test_distributions_contain_only_canonical_package(tmp_path):
    pytest.importorskip('setuptools')
    pytest.importorskip('wheel')
    project = Path(__file__).resolve().parents[1]
    source = tmp_path/'source'
    source.mkdir()
    for name in ('setup.py', 'pyproject.toml', 'README.md', 'MANIFEST.in'):
        shutil.copy2(project/name, source/name)
    for name in ('pywaf', 'tests'):
        shutil.copytree(project/name, source/name, ignore=shutil.ignore_patterns('__pycache__'))
    # A stale source directory must not reintroduce the retired package.
    (source/'waf').mkdir()
    (source/'waf'/'__init__.py').write_text('raise RuntimeError("retired package")\n')
    dist = tmp_path/'dist'
    result = subprocess.run(
        [sys.executable, '-B', 'setup.py', 'bdist_wheel', '--dist-dir', str(dist),
         'sdist', '--dist-dir', str(dist)],
        cwd=source, text=True, capture_output=True,
    )
    assert result.returncode == 0, result.stdout+result.stderr
    wheel, = dist.glob('*.whl')
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        assert 'pywaf/dyadic.py' in names
        assert 'pywaf/verify.py' in names
        assert not any(name.startswith('waf/') for name in names)
        top_level, = (name for name in names if name.endswith('.dist-info/top_level.txt'))
        assert archive.read(top_level).decode().splitlines() == ['pywaf']
    sdist, = dist.glob('*.tar.gz')
    with tarfile.open(sdist) as archive:
        names = [name.split('/', 1)[-1] for name in archive.getnames()]
        assert 'pywaf/dyadic.py' in names
        assert 'pywaf/verify.py' in names
        assert 'tests/test_package_imports.py' in names
        assert not any(name == 'waf' or name.startswith('waf/') for name in names)

    installed = tmp_path/'installed'
    result = subprocess.run(
        [sys.executable, '-B', '-m', 'pip', 'install', '--no-index', '--no-deps',
         '--no-compile', '--no-cache-dir', '--target', str(installed), str(wheel)],
        cwd=tmp_path, text=True, capture_output=True,
    )
    assert result.returncode == 0, result.stdout+result.stderr

    # Import the installed artifact outside the source tree in a fresh interpreter.
    script = '''
import json, sys
sys.path.insert(0, sys.argv[1])
import pywaf
import pywaf.dyadic
import pywaf.verify
from pywaf.dyadic import upm_dyadic
from pywaf.verify import complex_step_deriv
assert upm_dyadic(0, level=0, exact=True) == 1
assert complex_step_deriv(lambda x: x*x, [0.5])[0] == 1
print(json.dumps([m.__file__ for m in (pywaf, pywaf.dyadic, pywaf.verify)]))
'''
    result = subprocess.run(
        [sys.executable, '-I', '-B', '-c', script, str(installed)],
        cwd=tmp_path, text=True, capture_output=True,
    )
    assert result.returncode == 0, result.stdout+result.stderr
    assert all(str(installed) in path for path in json.loads(result.stdout))
