#!/usr/bin/env python3
"""Generate .dat files for pgfplots in the PyWAF documentation.

Run from pywaf-1.0.0/doc/scripts/:
    python gen_data.py

Outputs go to ../data/
"""

import sys
import os
import numpy as np

# Ensure pywaf package is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from pywaf.kernel import AtomicKernel as AK
from pywaf import window
from pywaf.wavelet import Wavelet
from pywaf import iterative

OUT = os.path.join(os.path.dirname(__file__), '..', 'data')
os.makedirs(OUT, exist_ok=True)

N = 1001  # grid points


def save(fname, header, *columns):
    """Save columns to a space-separated .dat file with header comment."""
    path = os.path.join(OUT, fname)
    data = np.column_stack(columns)
    with open(path, 'w') as f:
        f.write('# ' + header + '\n')
        for row in data:
            f.write('  '.join(f'{v: .8e}' for v in row) + '\n')
    print(f'  {fname}: {len(columns[0])} rows')


# ── 1. kernel: up(x) and up'(x) ───────────────────────────────
print('Generating kernel data...')

x1 = np.linspace(-1.2, 1.2, N)
save('up.dat', 'x up up_deriv',
     x1, AK.up(x1), AK.up_deriv(x1))

# ── 2. kernel: up_m(x) for m=1,2,3 ────────────────────────────
save('upm.dat', 'x upm1 upm2 upm3',
     x1, AK.upm(x1, m=1), AK.upm(x1, m=2), AK.upm(x1, m=3))

# ── 3. kernel: h_a(x) for a=2,3,5 ─────────────────────────────
x_ha = np.linspace(-1.2, 1.2, N)
save('ha.dat', 'x ha2 ha3 ha5',
     x_ha, AK.ha(x_ha, a=2), AK.ha(x_ha, a=3), AK.ha(x_ha, a=5))

# ── 4. kernel: xi_n(x) for n=1,2,3 ────────────────────────────
save('xin.dat', 'x xin1 xin2 xin3',
     x1, AK.xin(x1, n=1), AK.xin(x1, n=2), AK.xin(x1, n=3))

# ── 5. kernel: fup_n(x) for n=0,1,2,3 ─────────────────────────
x_fup = np.linspace(-3, 3, N)
save('fupn.dat', 'x fup0 fup1 fup2 fup3',
     x_fup,
     AK.fupn(x_fup, n=0), AK.fupn(x_fup, n=1),
     AK.fupn(x_fup, n=2), AK.fupn(x_fup, n=3))

# ── 6. kernel: ch_{a,n}(x) for (2,2),(3,2),(3,3) ─────────────
x_ch = np.linspace(-2.5, 2.5, N)
save('chan.dat', 'x ch22 ch32 ch33',
     x_ch,
     AK.chan(x_ch, a=2, n=2), AK.chan(x_ch, a=3, n=2),
     AK.chan(x_ch, a=3, n=3))

# ── 7. kernel: fip_{a,n}(x) for (2,1),(3,2) ──────────────────
x_fip = np.linspace(-2.5, 2.5, N)
save('fipan.dat', 'x fip21 fip32',
     x_fip,
     AK.fipan(x_fip, a=2, n=1), AK.fipan(x_fip, a=3, n=2))

# ── 8. kernel: fp_{m,n}(x) for (2,1),(2,2) ───────────────────
x_fp = np.linspace(-2.5, 2.5, N)
save('fpmn.dat', 'x fpmn21 fpmn22',
     x_fp,
     AK.fpmn(x_fp, m=2, n=1), AK.fpmn(x_fp, m=2, n=2))

# ── 9. Fourier transform spectra ──────────────────────────────
t_ft = np.linspace(0, 20, N)
save('ft_spectra.dat', 't ft_up ft_ha3 ft_fup1',
     t_ft,
     AK.ft_up(t_ft), AK.ft_ha(t_ft, a=3), AK.ft_fupn(t_ft, n=1))

# ── 10. Window functions ──────────────────────────────────────
print('Generating window data...')
npt = N
t_win = np.linspace(0, 1, npt)
save('windows.dat', 't w_up w_ha w_fupn w_chan',
     t_win,
     window.up(npt), window.ha(npt, a=3),
     window.fupn(npt, n=1), window.chan(npt, a=3, n=2))

# ── 11. Window spectra (dB) ───────────────────────────────────
nfft = 4096
f_axis = np.linspace(0, 0.5, nfft // 2)

def spectrum_db(w, nfft=4096):
    W = np.fft.rfft(w, n=nfft)
    mag = np.abs(W[:nfft // 2])
    mag = np.maximum(mag, 1e-15)
    return 20 * np.log10(mag / np.max(mag))

save('window_spectra.dat', 'f spec_up spec_ha spec_fupn spec_chan',
     f_axis,
     spectrum_db(window.up(256)),
     spectrum_db(window.ha(256, a=3)),
     spectrum_db(window.fupn(256, n=1)),
     spectrum_db(window.chan(256, a=3, n=2)))

# ── 12. Wavelet scaling functions phi(x) ─────────────────────
print('Generating wavelet data...')
x_wav = np.linspace(-3, 3, 501)

wav_up = Wavelet('up')
wav_upm = Wavelet('upm', coef=2)
wav_m4 = Wavelet('meyer4')
wav_m6 = Wavelet('meyer6')

save('wavelet_phi.dat', 'x phi_up phi_upm phi_m4 phi_m6',
     x_wav,
     wav_up.phi(x_wav), wav_upm.phi(x_wav),
     wav_m4.phi(x_wav), wav_m6.phi(x_wav))

# ── 13. Wavelet mother wavelets psi(x) ───────────────────────
save('wavelet_psi.dat', 'x psi_up psi_upm psi_m4 psi_m6',
     x_wav,
     wav_up.psi(x_wav), wav_upm.psi(x_wav),
     wav_m4.psi(x_wav), wav_m6.psi(x_wav))

# ── 14. chi(omega) and H(omega) ──────────────────────────────
omega = np.linspace(-5, 5, N)
save('wavelet_chi.dat', 'omega chi_up chi_upm chi_m4 chi_m6',
     omega,
     wav_up.chi(omega), wav_upm.chi(omega),
     wav_m4.chi(omega), wav_m6.chi(omega))

save('wavelet_H.dat', 'omega H_up H_upm H_m4 H_m6',
     omega,
     wav_up.H(omega), wav_upm.H(omega),
     wav_m4.H(omega), wav_m6.H(omega))

# ── 15. Filter coefficients for up wavelet ────────────────────
Nf = 32
filt = wav_up.filter(Nf)
n_idx = np.arange(-Nf // 2, Nf // 2, dtype=float)
save('filter_up.dat', 'n dec_lo dec_hi rec_lo rec_hi',
     n_idx,
     filt['dec_lo'], filt['dec_hi'],
     filt['rec_lo'], filt['rec_hi'])

# ── 16. Signal decomposition example ─────────────────────────
print('Generating decomposition example...')
Nsig = 256
t_sig = np.linspace(0, 1, Nsig)
signal = np.sin(2 * np.pi * 5 * t_sig) + 0.5 * np.sin(2 * np.pi * 20 * t_sig)

# Simple wavelet-like decomposition using filter bank
filt32 = wav_up.filter(32)
h0 = filt32['dec_lo']
h1 = filt32['dec_hi']

# Convolve and downsample
approx = np.convolve(signal, h0, mode='same')
detail = np.convolve(signal, h1, mode='same')

save('decomposition.dat', 'n signal approx detail',
     np.arange(Nsig, dtype=float), signal, approx, detail)

# ── 17. Iterative convergence: up(x) at iterations 1-6 ──────
print('Generating iterative convergence data...')
x_it = np.linspace(-1.2, 1.2, N)

iter_cols = [x_it]
header_parts = ['x']
for ni in [2, 4, 6, 8, 12, 22]:
    y, _ = iterative.up(x_it, n_iter=ni)
    iter_cols.append(y)
    header_parts.append(f'iter{ni}')

save('iter_convergence.dat', ' '.join(header_parts), *iter_cols)

# ── 18. Fourier vs iterative error comparison ─────────────────
print('Generating Fourier vs iterative comparison...')
x_ref = np.linspace(-0.99, 0.99, 2001)
y_ref, _ = iterative.up(x_ref, n_iter=22)

ns_fourier = [5, 10, 20, 50, 100, 200, 500]
ns_iter = [2, 4, 6, 8, 10, 14, 18]

err_fourier = []
for ns in ns_fourier:
    y_f = AK.up(x_ref, nsum=ns)
    err_fourier.append(np.max(np.abs(y_f - y_ref)))

err_iter = []
for ni in ns_iter:
    y_i, _ = iterative.up(x_ref, n_iter=ni)
    err_iter.append(np.max(np.abs(y_i - y_ref)))

# Pad to same length
max_len = max(len(ns_fourier), len(ns_iter))
while len(err_fourier) < max_len:
    err_fourier.append(float('nan'))
    ns_fourier.append(0)
while len(err_iter) < max_len:
    err_iter.append(float('nan'))
    ns_iter.append(0)

save('fourier_vs_iter.dat', 'n_fourier err_fourier n_iter err_iter',
     np.array(ns_fourier, dtype=float),
     np.array(err_fourier),
     np.array(ns_iter, dtype=float),
     np.array(err_iter))

# ── 19. Trigonometric AFs: gkh and la ────────────────────────
print('Generating trigonometric AF data...')
x_gkh = np.linspace(-1.2, 1.2, N)
y_gkh = AK.gkh(x_gkh, kappa=3.0, h=1.0)
save('gkh.dat', 'x gkh', x_gkh, y_gkh)

x_la = np.linspace(-4, 4, N)
y_la, _ = iterative.la_func(x_la)
save('la.dat', 'x la', x_la, y_la)

# ── 20. Iterative families comparison ─────────────────────────
print('Generating iterative families data...')
x_fam = np.linspace(-1.5, 1.5, N)
y_up, _ = iterative.up(x_fam)
y_ha, _ = iterative.ha(x_fam, a=3)
y_fupn, _ = iterative.fupn(x_fam, n=1)
y_chan, _ = iterative.chan(x_fam, a=3, n=2)

save('iter_families.dat', 'x up ha3 fup1 ch32',
     x_fam, y_up, y_ha, y_fupn, y_chan)

# ── 21. kernel: eup_a(x) for a=2,3,5 ────────────────────────
print('Generating exponential AF data...')
x_eup = np.linspace(-1.2, 1.2, N)
save('eupa.dat', 'x eupa2 eupa3 eupa5',
     x_eup,
     AK.eupa(x_eup, a=2), AK.eupa(x_eup, a=3), AK.eupa(x_eup, a=5))

# ── 22. kernel: eup_a(x) and eup_a'(x) ─────────────────────
save('eupa_deriv.dat', 'x eupa2 eupa2_deriv',
     x_eup, AK.eupa(x_eup, a=2), AK.eupa_deriv(x_eup, a=2))

# ── 23. kernel: hup_a(x) for a=2,3,5 ────────────────────────
x_hup = np.linspace(-2.5, 2.5, N)
save('hupa.dat', 'x hupa2 hupa3 hupa5',
     x_hup,
     AK.hupa(x_hup, a=2), AK.hupa(x_hup, a=3), AK.hupa(x_hup, a=5))

# ── 24. kernel: tup_a(x) for a=0.1,0.3,0.5 ──────────────────
# tup_a is complex-valued; save Re, Im, |tup_a| for each a
x_tup = np.linspace(-1.2, 1.2, N)
tupa01 = AK.tupa(x_tup, a=0.1)
tupa03 = AK.tupa(x_tup, a=0.3)
tupa05 = AK.tupa(x_tup, a=0.5)
save('tupa.dat', 'x re01 re03 re05 im01 im03 im05 abs01 abs03 abs05',
     x_tup,
     tupa01.real, tupa03.real, tupa05.real,
     tupa01.imag, tupa03.imag, tupa05.imag,
     np.abs(tupa01), np.abs(tupa03), np.abs(tupa05))

# ── 25. kernel: scup_a(x) for a=0.3,0.5,0.7 ─────────────────
x_scup = np.linspace(-2.5, 2.5, N)
save('scupa.dat', 'x scupa03 scupa05 scupa07',
     x_scup,
     AK.scupa(x_scup, a=0.3), AK.scupa(x_scup, a=0.5),
     AK.scupa(x_scup, a=0.7))

# ── 26. Fourier transform spectra for exponential AFs ────────
t_ft_exp = np.linspace(0, 20, N)
ft_eup2 = AK.ft_eupa(t_ft_exp, a=2)
save('ft_exp_spectra.dat', 't mag_eupa2 phase_eupa2 ft_hupa2',
     t_ft_exp,
     np.abs(ft_eup2), np.angle(ft_eup2),
     AK.ft_hupa(t_ft_exp, a=2))

# ── 27. Exponential window functions ─────────────────────────
print('Generating exponential window data...')
save('windows_exp.dat', 't w_eupa w_hupa w_tupa w_scupa',
     t_win,
     window.eupa(npt, a=2), window.hupa(npt, a=2),
     window.tupa(npt, a=0.5), window.scupa(npt, a=0.5))

# ── 28. Iterative exponential AFs ────────────────────────────
print('Generating iterative exponential AF data...')
x_exp_it = np.linspace(-2.5, 2.5, N)
y_eupa_it, _ = iterative.eupa(x_exp_it, a=2)
y_hupa_it, _ = iterative.hupa(x_exp_it, a=2)
y_scupa_it, _ = iterative.scupa(x_exp_it, a=0.5)

save('iter_exp.dat', 'x eupa2 hupa2 scupa05',
     x_exp_it, y_eupa_it, y_hupa_it, y_scupa_it)

# ── 29. kernel: ftr_{N-1}(x) for N=2,3,4 ────────────────────
# ftr is complex-valued; save Re, Im, |ftr| for each N
print('Generating composite AF data (ftr, fsc)...')
x_ftr2 = np.linspace(-2.5, 2.5, N)
ftr2 = AK.ftr(x_ftr2, N=2)
x_ftr3 = np.linspace(-3.5, 3.5, N)
ftr3 = AK.ftr(x_ftr3, N=3)
x_ftr4 = np.linspace(-4.5, 4.5, N)
ftr4 = AK.ftr(x_ftr4, N=4)

save('ftr2.dat', 'x re im abs',
     x_ftr2, ftr2.real, ftr2.imag, np.abs(ftr2))
save('ftr3.dat', 'x re im abs',
     x_ftr3, ftr3.real, ftr3.imag, np.abs(ftr3))
save('ftr4.dat', 'x re im abs',
     x_ftr4, ftr4.real, ftr4.imag, np.abs(ftr4))

# ── 30. kernel: fsc_{N-1}(x) for N=2,3,4 ────────────────────
x_fsc2 = np.linspace(-3.5, 3.5, N)
save('fsc2.dat', 'x fsc', x_fsc2, AK.fsc(x_fsc2, N=2))
x_fsc3 = np.linspace(-5.5, 5.5, N)
save('fsc3.dat', 'x fsc', x_fsc3, AK.fsc(x_fsc3, N=3))
x_fsc4 = np.linspace(-7.5, 7.5, N)
save('fsc4.dat', 'x fsc', x_fsc4, AK.fsc(x_fsc4, N=4))

# ── 31. Window functions for ftr, fsc ───────────────────────
save('windows_ftr_fsc.dat', 't w_ftr2 w_ftr3 w_fsc2 w_fsc3',
     t_win,
     window.ftr(npt, N=2), window.ftr(npt, N=3),
     window.fsc(npt, N=2), window.fsc(npt, N=3))

print('\nDone! All .dat files written to', os.path.abspath(OUT))
