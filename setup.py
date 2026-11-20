from setuptools import setup

setup(name='pywaf',
      version='1.0.0',
      description='Atomic functions and wavelets',
      packages=['waf'],
      author_email='tru17v@gmail.com',
      python_requires='>=3.10',
      install_requires=['numpy>=2.0', 'scipy>=1.12'],
      extras_require={'certified': ['python-flint>=0.8'], 'symbolic': ['sympy>=1.13']},
      zip_safe=False)
