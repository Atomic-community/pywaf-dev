# pywaf

Numerical tools for atomic functions, wavelets, and window functions. The
distribution and the Python import are both called `pywaf`.

## Installation

Run these commands from this source checkout.

```sh
python -m pip install .
```

Requires Python ≥ 3.10, NumPy ≥ 2.0, and SciPy ≥ 1.12. Pip installs NumPy
and SciPy as dependencies.

- `python -m pip install ".[fast]"` enables Numba acceleration for `FastAF`.
- `python -m pip install ".[certified]"` adds FLINT for evaluations with
  rigorous error bounds.
- `python -m pip install ".[symbolic]"` adds SymPy for writing functional
  differential equations symbolically.
- `python -m pip install ".[exact]"` adds FLINT and SymPy for general
  exact `ch_{a,n}` terminal representations.

## Examples

`AtomicKernel.evaluate_up(x)` returns function values at the coordinates in
`x`. `window.sample_up_window(npt)` returns a normalized array of `npt`
equally spaced samples on `[-1, 1]`. `GenWavelet.from_up()` returns a
wavelet object whose `filter(nmax)` method computes the filter coefficients.

```python
from pywaf import AtomicKernel, FastAF, GenWavelet, window

values = AtomicKernel.evaluate_up([-0.5, 0.0, 0.5])
samples = window.sample_up_window(101)
wavelet = GenWavelet.from_up()
coefficients = wavelet.filter(16)
exact = AtomicKernel.upm_dyadic([-1, 0, 1], level=1, exact=True)
spline = FastAF.from_rhs(*FastAF.fde_up())
```

The existing `AtomicKernel.up`, `window.up`, `pywaf.up`, and `GenWavelet.up`
entry points remain supported.

### Complex Kravchenko--Churikov wavelets

`AtomicWavelet` is the general construction from a generating function `F`:
`psi(t) = F(t) * (exp(1j*eta*t) - F_hat(-eta)/F_hat(0))`.
The generator can be real or complex, symmetric or asymmetric, and need not
have unit area. Supply its vectorized callable, support and optionally its
Fourier transform. Without a supplied transform, the class uses cached
adaptive oscillatory quadrature over the finite support.

Polynomial `FamilySpec` definitions are accepted directly, just as in the
generalized `f_{N,m}` construction:

```python
from pywaf import AtomicWavelet, AtomicKernel, polynomial as p

mother = p.upm_spec(3)
F = p.f_nm_spec(mother, n=3, m=2)
wavelet = AtomicWavelet.from_spec(F, eta=6.0, normalization="l2")
values = wavelet([-0.1, 0, 0.1])
spectrum = wavelet.psi_f([-2, 0, 2])

# Arbitrary generators are not restricted to polynomial families.
other = AtomicWavelet.from_generator(
    lambda x: AtomicKernel.eupa(x, a=2, nprod=32), eta=6.0,
    spectrum=lambda w: AtomicKernel.ft_eupa(w, a=2, nprod=32),
    support=(-1, 1), scale=2, shift=1,
)
```

Both `wavelet(x)` and `wavelet.psi(x)` evaluate the wavelet; `psi_f(omega)`
and `spectrum(omega)` evaluate its transform. `scale` uses the L2-preserving
factor `scale**(-1/2)` and `shift` translates the wavelet. With no energy
normalization the generator's amplitude is preserved; `normalization="l2"`
normalizes the mother to unit energy once at construction.
Input scalars and array shapes are preserved. Support can also be inferred
from a `Window` object's interval or a generator's support/left/right metadata.

For a zero-area generator `F`, the same-generator correction has a zero
denominator. Supply a nonzero-area `correction_generator=G` and optionally
`correction_spectrum`; the general construction then becomes
`psi(t) = F(t)*exp(1j*eta*t) - F_hat(-eta)/G_hat(0)*G(t)`.
The common support interval must contain both generators. This also handles
atomic derivatives and other zero-area generating functions.

Fourier callbacks use `integral(F(t)*exp(-1j*omega*t), dt)` and must match
the specified zero-extended profile, including its amplitude and phase.
In particular, the correction uses `-eta`; replacing it by `+eta` requires
an even generator. Quadrature tolerances can be set with `epsabs`, `epsrel`
and `limit`. Zero-mean accuracy depends on the input functions and numerical
precision. Compact complex wavelets do not in general have one-sided spectra.

`AtomicKernel.ha_wavelet(x, eta, a=2)` evaluates the compact complex wavelet
from Kravchenko and Churikov (2012), equation (11):
`h_a(x) * (exp(1j*eta*x) - H_a(eta))`, where
`H_a(omega) = product(sinc(omega/a**k), k=1..infinity)` and
`sinc(t) = sin(t)/t`. The mother has zero mean; its real part is even and
its imaginary part is odd. For `a=2`, the mother window is `up`.

```python
from pywaf import AtomicKernel

psi = AtomicKernel.ha_wavelet([-0.1, 0, 0.1], eta=6.0, a=4)
spectrum = AtomicKernel.ft_ha_wavelet([-2, 0, 2], eta=6.0, a=4)
dilated = AtomicKernel.ha_wavelet([0, 1, 2], eta=6.0, scale=2, shift=1)
```

`scale` is positive and uses the L2-preserving factor `scale**(-1/2)`;
the mother itself is not normalized to unit energy. Its translated support is
`[shift-scale/(a-1), shift+scale/(a-1)]`. The dilation parameter `scale`
is distinct from the atomic-family parameter `a > 1`. Nonzero positive and
negative modulation frequencies `eta` are supported. Scalars and arrays of
any shape retain their shape.

`ft_ha_wavelet` uses angular frequency and the forward transform
`integral(psi(x)*exp(-1j*omega*x), dx)` without a `1/(2*pi)` factor.
It evaluates the shifted products directly, including the phase from
translation, rather than performing a numerical FFT. `nprod=32` controls
the product truncation and `nsum=100` controls the spatial Fourier series.
Increase them for a base `a` close to one or for demanding tolerances.
The `h_a` convenience methods delegate to the same `AtomicWavelet` construction.
These are compact complex wavelets; their spectra are not strictly one-sided.

`AtomicKernel.complex_wavelet` also accepts other real finite windows of
unit area. Its correction is obtained by quadrature; `ha_wavelet` specializes
the construction to `h_a` and uses its known spectral product.

### Window normalization

`Window` evaluates a profile on a physical interval and extends it by zero
outside that interval. Normalize the continuous profile at construction or
normalize the values on the sampling grid.

```python
from pywaf import AtomicKernel
from pywaf.window import Window

def profile(x):
    return AtomicKernel.ha(x, a=3)

continuous = Window(profile, (-0.5, 0.5), normalize_continuous="area")
continuous_samples = continuous.sample(129)
raw = Window(profile, (-0.5, 0.5))
unit_area_samples = raw.sample(129, normalize_samples="area")
```

Continuous area normalization uses adaptive quadrature once when constructing
the window. Sample area normalization uses the trapezoidal rule on the physical
grid. `normalize_samples="max"` sets the positive sample maximum to one.
`normalize_continuous="center"` sets the midpoint value to one, as in
equation (3) for centered windows in [Kravchenko, V. A. Rvachev and V. L.
Rvachev (1989)](https://www.mathnet.ru/eng/dan7146).
The legacy `window.up` and `window.ha` functions retain their original
normalization, where `mode="area"` uses a grid step of `2/(npt-1)`.

`upm_dyadic` evaluates `up_m(k / 2**level)` for integer numerators `k`. The
default family parameter is `m=1`. Pass `exact=True` to return
`fractions.Fraction` values. The evaluator limits the size of its exact
internal grid.

`AtomicKernel.fupn_dyadic(k, level, n=1)` evaluates `fup_n(k / 2**level)`.
`AtomicKernel.ha_adic(k, level, a=2)` evaluates `h_a(k / a**level)` for
integer `a >= 2`. Both accept an integer numerator or an iterable of
numerators. Pass `exact=True` for `Fraction` values. The default converts
the final rational values to floats.

`AtomicKernel.fipan_adic(k, level, a=2, n=1)` evaluates
`fip_{a,n}(k / a**level)` for integer `a >= 2` and `n >= 0`.
`AtomicKernel.chan_adic(k, level, a=2, n=1)` evaluates
`ch_{a,n}(k / a**level)` for every integer `a >= 2` and `n >= 1`.
Both accept the same numerator and `exact` arguments.
The analytical families are defined for real `a > 1`. The exact grid methods
use integer bases so refinement reduces the number of base-`a` digits.

For `n=2`, `exact=True` returns a pair of `Fraction` coefficients
`(p, q)` per point, representing `p + q*gamma_a` with
`gamma_a = integral(h_a**2)`. For example,
`AtomicKernel.chan_adic(2, level=2, a=3, n=2, exact=True)` returns
`(Fraction(319, 192), Fraction(-1, 2))`. The default evaluates the pair
using a numerical estimate of `gamma_a` and returns floats.
`AtomicKernel.cup_dyadic(k, level)` provides the `a=2, n=2` case.

For `a=3` and even `n`, `exact=True` returns `(p, q0, ..., q_{n/2-1})`
representing `p + sum(q_j*ch_{3,n}(j))`. For example,
`AtomicKernel.chan_adic(1, 1, a=3, n=4, exact=True)` gives
`(Fraction(47, 64), Fraction(0), Fraction(-2, 3))`. For real bases
such as `a=1.5`, `AtomicKernel.chan(x, a=1.5, n=4)` and
`FastAF.from_rhs(*FastAF.fde_chan(1.5, 4))` give numerical approximations.

For other orders, the general backend returns a constant and coefficients of
independent terminal reference values. Leapfrog cases use an exact global
moment system. Ordinary numerical calls evaluate these constants through
`chan_controlled` and collapse the affine representation to floats. Install
`pywaf[exact]` for these general exact representations.

`AtomicKernel.chan_controlled(x, a, n, atol=...)` evaluates `ch_{a,n}` for
real `a > 1` and positive integer `n` using the refinement of its primitives.
It returns `(values, bounds)`, with an absolute error bound per coordinate.

```python
from fractions import Fraction

value, error = AtomicKernel.chan_controlled(0, a=Fraction(4, 3), n=3, atol=1e-12)
```

The bound includes the omitted refinement terms, the displacement used to
merge nearby nodes, and conversion of the output to a float. It applies to
the supplied input values, including the exact binary values of float inputs.
Use `rational=True` to return both the approximation and the bound as
`Fraction` values at tolerances beyond float precision. Arrays preserve
input shape.

The same method handles both even and odd `n`. Pass `derivative=r` to
evaluate the derivative of nonnegative integer order `r` with the same
absolute error bound. The default `derivative=0` evaluates the function.

`AtomicKernel.fipan_controlled(x, a, n, derivative=r, atol=...)` provides
the same error contract and output formats for `fip_{a,n}`, with real
`a > 1` and nonnegative integer `n`. At `n=0` it evaluates `h_a`.
Each unit-box convolution is a centered difference of a primitive of
`h_a`. For `r < n` the differences use primitives, and for `r >= n`
they use `h_a` or its derivatives. The bound accounts for the magnitudes
of the difference coefficients.

```python
value, error = AtomicKernel.fipan_controlled(
    Fraction(1, 4), a=Fraction(4, 3), n=2, derivative=1, atol=1e-12,
)
```

Install `pywaf[certified]` for `AtomicKernel.eupa_controlled`,
`hupa_controlled`, `tupa_controlled` and `scupa_controlled`. These methods
use a Fourier series with separate bounds for the omitted harmonics and
omitted product factors. FLINT ball arithmetic bounds roundoff, including
conversion to the returned float or complex float. The error bound for
`tupa_controlled` is in complex modulus. Scalars and arrays follow the
same shape and input precision conventions as `chan_controlled`.

```python
value, error = AtomicKernel.tupa_controlled(
    Fraction(1, 4), a=Fraction(1, 2), derivative=1, atol=1e-12,
)
```

The exponential parameter must be positive. The trigonometric parameter
must be nonnegative and can be any noninteger or zero. The limiting cases
`eupa_controlled(a=1)` and `tupa_controlled(a=0)` both evaluate `up`.
`max_terms` limits the largest harmonic index (65,536 by default).
For half-integer parameters, the evaluator skips modes that vanish exactly.
For other parameters, `tupa_controlled` can use the functional differential
equation to compute a derivative from a shorter Fourier series of function
values. The stencil weights propagate the error bound to the derivative.
For batches of points, it can also evaluate short blocks of Fourier modes
as FLINT polynomials, with the same roundoff bound.
Controlled Fourier calls can reuse a cached series and its certified
truncation bound for the same spectral parameters and precision, including
when the evaluation points change. The cache is local to the process and
keeps up to eight series. Series with more than 8,192 retained positive
modes or working precision above 512 bits are computed without caching.
If the requested tolerance cannot be certified under that limit or at the
returned float precision, the method raises an error.

`pywaf.fde.advanced_pantograph_controlled` evaluates the solution of
`f'(x) = lam**2 * f(lam*x)` selected by a step kernel `p`, using Yoneda's
series for `lam > 1`. Each pair in `p` is
`(right_endpoint, height)` of the next interval starting from zero.
The first height and total integral must both be one. Negative heights
are allowed. Kernel floats use their decimal spelling, and `Fraction`
can specify exact rational endpoints and heights. The dilation and
evaluation coordinates use the exact supplied values.

```python
from fractions import Fraction
from pywaf.fde import advanced_pantograph_controlled

values, error = advanced_pantograph_controlled(
    [0, 1, 2, 3], lam=Fraction(3, 2),
    p=[(Fraction(1, 2), 1), (Fraction(9, 10), Fraction(5, 4))],
    derivative=1, atol=1e-12,
)
```

For fixed `lam` and `p`, Yoneda's construction gives a unique integrable atom
`u` of integral one satisfying `u(x) = lam * (p * u)(lam*x)`, where `p * u`
denotes convolution. The method evaluates the unique global solution of
`f'(x) = lam**2 * f(lam*x)` that agrees with this atom near zero. If `r1` is
the first right endpoint of `p`, the two profiles agree on `(-r1, r1)`.
The origin condition `f(0)=0` alone admits multiple smooth solutions.

The evaluator uses exact shifts and ball arithmetic from the
`certified` extra. The returned absolute error bounds account for the
atom's Fourier and product tails and for rounding. `max_terms` caps the
harmonic index, and `max_shifts` caps the number of retained translates
and refinement levels. If these limits or float precision prevent
certification at `atol`, the call raises an error.
[Yoneda, RIMS 1570 (2007), Theorems 1.1 and 2.1, and Table 1](https://www.kurims.kyoto-u.ac.jp/~kyodo/kokyuroku/contents/pdf/1570-01.pdf)

`pywaf.fde.reflected_dyadic_bvp` evaluates solutions of the reflected equation
`F'(x) = a * F(2*min(x, 1-x))` on `[0, 1]`, with both endpoint values
specified explicitly.

```python
from pywaf.fde import reflected_dyadic_bvp

values = reflected_dyadic_bvp([0, 0.25, 0.5, 1], a=2, left=0, right=1)
```

The endpoint data must satisfy `(2-a)*right = (2+a)*left` exactly. Use
`Fraction` for rational parameters and boundary data with non-binary
denominators. At `a=8, 32, 128, ...` the endpoints must both be zero,
and `mode_value=F(1/a)` specifies the solution. Use `derivative=1` for
first derivatives or `exact=True` for rational output at dyadic points.
[Dimitrov and Edgar, Theorem 2.1 and Lemma 3.1](https://people.math.osu.edu/edgar.2/preprints/dimitrov/paper.pdf)

`pywaf.fde.wrapped_dyadic_bvp` evaluates the variant with `F'(x) = a*F(2*x)`
on `(0, 1/2)` and `F'(x) = a*F(2*x-1)` on `(1/2, 1)`. For `F(0)=0` and
`F(1) != 0`, the admissible parameters are the real zeros of the Bernoulli
series `G(a) = sum(B_n(0)*a**n / (n! * 2**(n*(n-1)/2)))`.

```python
from pywaf.fde import wrapped_dyadic_bvp, wrapped_dyadic_parameter

a = wrapped_dyadic_parameter(10, 11)
values = wrapped_dyadic_bvp([0, 0.25, 0.5, 1], a, left=0, right=1)
```

Choose a sign-changing bracket around the desired root. The profile evaluator
refines the returned binary64 parameter internally before summing the series.
The profile is continuous at `x=0.5`, where its first derivative has two
one-sided values. Pass `derivative=1` with `side='left'` or `side='right'` there.
[Dimitrov and Edgar, 2009, §§ 1–3](https://ijpam.eu/contents/2009-52-1/8/8.pdf)

Pass `quadrature="gauss"` to `Wavelet.phi` or `Wavelet.psi` to use
composite 8-point Gauss–Legendre quadrature over the spectral intervals.
`N` controls the number of quadrature nodes. The default rule uses
trapezoids.

When constructing `FastAF` from samples, supply a uniformly spaced grid.
Install `pywaf[symbolic]` to describe a functional differential equation
with SymPy. The equation is compiled once into numerical data shared by
the discrete and spline cascades. The discrete cascade requires integer
scales. The numerical `FDESpec` constructor remains available.

```python
from sympy import Eq, Function, symbols
from pywaf import FDE, FastAF, iterative

x, y = symbols("x"), Function("y")
equation = Eq(y(x).diff(x), 2 * (y(2*x + 1) - y(2*x - 1)))
fde = FDE.from_equation(equation, support=(-1, 1))
values, first_derivative = iterative.iterate_af(
    fde, x_out=[-0.5, 0, 0.5], normalize="area",
)
spline = FastAF.from_fde(fde, normalize="area")
```

Use `y(x).diff(x, n)` for a pure derivative of order `n`. For the
operator `D² + kappa²`, write `y(x).diff(x, 2) + kappa**2*y(x)` with a
constant real `kappa`. Both cascades use the causal sine Green kernel
with zero initial data at the left endpoint. The spline cascade
integrates on its sample grid, and the discrete cascade integrates
constant forcing on each cell. The sampled discrete cascade returns
values and first derivatives.

For symbolic FDEs, choose `normalize="area"` for an area-one profile or
`normalize=None` for the unnormalized cascade. To inspect the raw
discrete sequences, omit the output grid and use `normalize=None`.
An area-normalized profile can have an effective common multiplier
different from the coefficient in the input equation. The example for
Konovalov (2011), Table 6, lives alongside the article in the
repository at `stack/konovalov2011/examples/table6.py`.

`FDEIteration` keeps the grid and quadrature settings in its cache key and
returns copies of cached samples. Its `fast_representation(...).derivative`
method differentiates the stored finite iterate (up to the cubic spline
order), rather than silently substituting the limiting FDE solution. Direct
`FastAF.from_fde` representations may use the operator recurrence for orders
at or above the FDE order; `fde_multiplier` records the corresponding
area-normalization correction. The multiplier is estimated with a centered
moment, so translating the support does not change it.

### Unified FDE evaluation

`solve_fde(spec, x, method="auto")` evaluates a numerical or symbolic
`FDESpec`, or a canonical polynomial `FamilySpec`. It selects the simple
cascade, the operator-matched cascade, or Fourier evaluation according to the
registered definition. `derivative=0` is the common value contract; scalars
return scalars and arrays retain their shape.

```python
from pywaf import solve_fde

values = solve_fde(fde, [-0.5, 0, 0.5], normalization="area")
```

`FDESpec.operator` stores the complete constant-coefficient differential
operator as a mapping from derivative order to coefficient. `FDE.from_equation`
accepts mixed derivatives and normalizes the leading coefficient. Pure powers
of D and D²+kappa² use the simple cascades. Other operators require `pywaf[symbolic,certified]` and use
`OperatorAtom.from_fde`, which verifies both the support and that the supplied
RHS equals the mask generated by the operator roots. An independent unmatched
RHS is rejected rather than silently ignored.

The canonical implementation is organized into `pywaf.polynomial`,
`pywaf.exponential`, `pywaf.trigonometric`, and `pywaf.composite`.
`AtomicKernel` remains the common facade. Import submodules through `pywaf`,
for example `pywaf.dyadic` and `pywaf.verify`.

When constructing `GenWavelet` from a custom generating function, use
`support=radius` to bound its support by `[-radius, radius]`. The
constructor uses the generating function's `left` and `right` bounds
when available, and defaults to radius 1 otherwise.
`GenWavelet.H` periodizes the generating spectrum before applying the
finite translate sum, including wide-support generators.

### Atomic generalized Taylor partial sums

`pywaf.decompose.generalized_taylor` takes derivative data from a callable
`jet(order, x)` at the prescribed dyadic nodes of `[-1, 1]`. It returns a
callable `pywaf.decompose.GeneralizedTaylorSeries` representing a single weighted
sum of translates of `up`, with identical shifts combined.

```python
from fractions import Fraction
from pywaf.decompose import generalized_taylor

def jet(order, x):
    return ((1 + x)**2, 2*(1 + x), 2)[order]

series = generalized_taylor(jet, max_order=2)
assert series(Fraction(1, 8), exact=True) == Fraction(81, 64)
assert series(Fraction(1, 8), derivative=1, exact=True) == Fraction(9, 4)
```

The callback receives exact `Fraction` coordinates. Rational data give
exact shift weights and allow exact evaluation at dyadic points with
`exact=True`. Ordinary calls return floats. Aligned dyadic grids reuse a
single convolution, and other coordinates use the Fourier evaluator.
The function constructs a finite partial sum. Convergence and truncation
error bounds depend on the growth of the supplied derivatives.
[Rvachev, 1990, § 2](https://www.mathnet.ru/rus/rm4691)

## Changes in 1.0.1

- Removed the transitional `waf` package. Update imports to `pywaf` or
  `pywaf.<module>`, including `pywaf.dyadic` and `pywaf.verify`.
- Added exact grid evaluation of `up_m` and `fup_n` on dyadic grids and
  `h_a`, `fip_{a,n}`, and all positive integer orders of `ch_{a,n}` on
  integer-base grids. Added `FastAF` spline evaluation from functional differential equations.
- Added exact affine terminal representations of `ch_{a,n}`, including
  leapfrog moment systems and controlled numerical terminal constants.
- Added canonical polynomial, exponential, trigonometric, and composite
  subkernels, unified shape/derivative contracts, and `solve_fde` with
  operator-matched constant-coefficient equations.
- Added controlled evaluation of `ch_{a,n}` and `fip_{a,n}` for real
  `a > 1`, including derivatives, with an absolute error bound per point.
- Added `GenWavelet`, generalized and modified wavelets, complex wavelets,
  and the Kravchenko–Kravchenko sampling kernel.
- Corrected `hupa` to convolve `eupa` with its reflection, and corrected
  derivative scaling for several families.
- Added controlled Fourier evaluation of `eupa`, `hupa`, `tupa` and
  `scupa`, including derivatives and roundoff bounds, with the
  `certified` extra.
- Added controlled values and derivatives of Yoneda's series for
  step kernels and real dilations greater than one.
- Declared runtime dependencies and updated window and wavelet integration
  for NumPy 2.4.
- Added an optional Gauss–Legendre rule for wavelet reconstruction.
- Added explicit names for evaluating `up`, sampling an `up` window, and
  constructing a `GenWavelet` with the `up` preset.
- Fixed `fupn` wavelet reconstruction over the full spectrum, compact
  support for `h_a`, and periodization of wide spectra in `GenWavelet`.
- Validated uniform grid spacing in the `FastAF` constructor.

Operator Fourier certificates apply to the binary64 parameters `h`, `a`, and
roots stored by `OperatorAtom`. Constructor inputs are converted to binary64.
The bound includes evaluation and output rounding for that stored model.
Parameter conversion error must be included separately for an exact input model.

`FastAF.fde_multiplier` records the effective RHS multiplier estimated from
an integral moment of an area-normalized spline. Higher FDE derivatives use
this multiplier. These spline derivatives retain grid and cascade errors.


### Evaluation contracts and regression checks

Use `AtomicKernel.up(x)` for coordinate values, `Window.sample(npt)` for
window samples, and `GenWavelet.from_up()` for a wavelet object.
`Wavelet.filter(N)` returns four length-N filter arrays. `GenWavelet.filter(nmax)`
returns the nonnegative low-pass coefficients indexed from zero through nmax.

`FDEIteration` continues cached cascade levels. Its derivatives describe the
selected finite iterate and use the previous profile and its normalization.
A comparison with the limiting AF must also refine the iteration count.
`FastAF` retains previous profiles for these derivatives. Storage grows with
iteration count times grid size. Returned sample arrays are independent copies.

`decompose_function_by_shifts` accepts complex data. `max_abs_error` is the
maximum over sampled coordinates and `l2_error` is sample RMS, with no physical
integration weight. Both describe sampled residuals. For general exact
`chan_adic` coefficient rows, `pywaf.dyadic.chan_reference_points(a,n)` exposes
reference coordinates. Order two uses the energy integral described above.

Oscillatory quadrature computes the mean correction in `complex_wavelet`.
The numerical mean has quadrature and profile errors. Near-unit dilations and
large Fourier grids have explicit work limits and raise an error when exceeded.
Working precision alone does not control spatial interpolation error.

The full test configuration uses all installed extras. The base configuration
runs the same tests with FLINT, SymPy and Numba imports disabled. Tests that
require these extras skip explicitly. Run both configurations with
`python scripts/run_tests.py full` and `python scripts/run_tests.py base`.
