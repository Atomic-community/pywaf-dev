# Kravchenko 1989 numerical reproduction

The three printed profiles are sampled through `pywaf.window.Window` with continuous center normalization. The spectrum is scaled to its zero-frequency value for the sidelobe and bandwidth measurements.

## Kernel checks
- The printed Fourier-product for `h_{1,5}` matches modern `2*h_{1.5}(2x)` with max abs difference 4.441e-16.
- The printed Fourier-product for `Fup_1` matches modern `2*up(2x)` with max abs difference 2.220e-15.
- The same `Fup_1` does not match `2*fup_1(2x)`; the max abs difference on the common support is 3.783e-01.

## Window metrics

| Window | SLL calc | SLL paper | 6 dB calc | 6 dB paper | PAM calc | PAM paper | CG calc | MCL calc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| W1 | -51.86 | -51.00 | 2.53 | 2.54 | 0.90 | 0.84 | 0.383 | 3.69 |
| W2 | -32.85 | -51.00 | 2.90 | 2.35 | 0.67 | 1.07 | 0.333 | 4.05 |
| W3 | -53.41 | -61.00 | 2.29 | 2.35 | 1.11 | 1.05 | 0.421 | 3.47 |

## Observations
- `W1` reproduces the published sidelobe level and the 6 dB width well (`SLL = -51.86 dB`, `6 dB = 2.53`), but its coherent gain is only `0.383` under the literal formula.
- The same literal `W1` reconstruction gives `gamma = 0.766482`, whereas the paper prints `gamma = 1.0696`; this mismatch is now explicit rather than hidden.
- The linear reading of the `W3` formula remains noticeably weaker than the paper row (`SLL = -53.41 dB` versus `-61 dB`). The duplicated `h` at the start of the printed formula is read as a typographical error, following the linear derivative ansatz on page 79. A constant normalization cannot change SLL.
- For `W3`, changing the sign or shifting the decimal point in one derivative coefficient at a time gives at best -45.18 dB.
- For `W2`, the best match among the tested variants is `W2_squared_literal_0.0036` (coeff = 0.0036, mode = literal).
- Squaring the first sinc factor gives the scaled modern `2*fup_1(2x)`. After the argument scaling by `3/4`, its half-support is one and its metrics are (`SLL = -50.90 dB`, `6 dB = 2.32`, `PAM = 1.07 dB`).
- The printed line for `alpha` in the scan is inconsistent with the `0.0036` coefficient; the runner therefore keeps the literal time-domain formula and records the ambiguity instead of fitting it away.
- For the printed product, `Fup_1''(0)` vanishes and both derivative coefficients give the same `alpha = 0.5`. The coefficient change still affects the spectrum.

## W2 candidates

| Candidate | coeff | mode | SLL | 6 dB | PAM | alpha |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| W2_literal_0p0036 | 0.0036 | literal | -32.85 | 2.90 | 0.67 | 0.500000 |
| W2_chainrule_0p0036 | 0.0036 | chainrule | -29.18 | 3.03 | 0.61 | 0.500000 |
| W2_literal_0p0360 | 0.0360 | literal | -4.24 | 1.61 | 2.03 | 0.500000 |
| W2_chainrule_0p0360 | 0.0360 | chainrule | -9.95 | 2.00 | 1.34 | 0.500000 |
| W2_squared_literal_0.0036 | 0.0036 | literal | -50.90 | 2.32 | 1.07 | 0.622269 |
| W2_squared_chainrule_0.0036 | 0.0036 | chainrule | -58.98 | 2.39 | 1.01 | 0.603347 |
| W2_squared_literal_0.0360 | 0.0360 | literal | -13.23 | 1.51 | 2.43 | 1.753702 |
| W2_squared_chainrule_0.0360 | 0.0360 | chainrule | -23.27 | 1.80 | 1.74 | 0.930906 |

## W1 cosine series

- Literal reproduction gives `c0 = 0.3832`, `c1 = 0.5021`, `c2 = 0.1155`, `c4 = 0.0019`, `c5 = -0.00187`.
- In the printed cosine approximation, changing `c4` from `0.0135` to `0.00135` moves the value at zero from `1.01218` to `1.00003`. It also brings `c4/c1` close to the ratio from the exact formula. The absolute coefficients still differ.

## Context
- The `h_{1.5}` line connects directly to the later `h_{1.5}` and `ch_{a,n}` window family studied in `konovalov2015`.
- The older `Fup_n` notation remains consistent with the `Fup_0(x)=up(x)` convention used in `gorshkov1991`, and is not interchangeable with modern unit-area `fup_n(x)`.

## Generated figures
- `windows_1989_profiles.pdf`
- `windows_1989_spectra.pdf`

## Verification
- W1: direct cosine transform vs analytic spectrum `max rel error = 1.105e-13`.
- W2: direct cosine transform vs analytic spectrum `max rel error = 1.106e-13`.
- W3: direct cosine transform vs analytic spectrum `max rel error = 1.107e-13`.
- W2_squared_literal_0.0036: direct cosine transform vs analytic spectrum `max rel error = 1.105e-13`.
