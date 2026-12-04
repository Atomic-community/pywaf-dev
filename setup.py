from pathlib import Path

from setuptools import setup

setup(name='pywaf',
      version='1.0.1',
      description='Atomic functions and wavelets',
      long_description=Path(__file__).with_name('README.md').read_text(encoding='utf-8'),
      long_description_content_type='text/markdown',
      license='MIT',
      classifiers=['License :: OSI Approved :: MIT License'],
      packages=['pywaf'],
      author_email='tru17v@gmail.com',
      python_requires='>=3.10',
      install_requires=['numpy>=2.0', 'scipy>=1.12'],
      extras_require={'fast': ['numba>=0.60'], 'certified': ['python-flint>=0.8'],
                      'symbolic': ['sympy>=1.13'],
                      'exact': ['python-flint>=0.8', 'sympy>=1.13']},
      zip_safe=False)
