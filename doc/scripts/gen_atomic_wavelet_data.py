"""Reproduce the AtomicWavelet manual figures and their numerical checks.

Run from anywhere: python doc/scripts/gen_atomic_wavelet_data.py
Only the data/atomic_wavelet subdirectory is written. Figures use PGFPlots.
"""
from pathlib import Path
import argparse
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--library-root', type=Path, default=ROOT)
parser.add_argument('--out', type=Path, default=ROOT/'doc'/'data'/'atomic_wavelet')
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
os.environ.setdefault('NUMBA_CACHE_DIR', str(args.out/'numba-cache'))
Path(os.environ['NUMBA_CACHE_DIR']).mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(args.library_root))

import numpy as np
from scipy.integrate import simpson
from pywaf import AtomicWavelet, AtomicKernel as AF, polynomial as p

ETA = 2*np.pi
NSUM, NPROD = 256, 32

up = p.upm_spec(1)
generalized = p.f_nm_spec(p.upm_spec(3), n=3, m=2)
polynomial_cases = [
    ('up', r'\up', up),
    ('ha4', r'\ha_4', p.chan_spec(4,1)),
    ('fup2', r'\fup_2', p.fupn_spec(2)),
    ('fnm', r'f_{3,2}[\up_3]', generalized),
]
cases=[]
for key,label,spec in polynomial_cases:
    profile=lambda x,spec=spec:p.evaluate(x,spec,nsum=NSUM,nprod=NPROD)
    wavelet=AtomicWavelet.from_spec(spec,ETA,nsum=NSUM,nprod=NPROD,normalization='l2')
    cases.append((key,label,profile,wavelet))
for key,label,parameter in [('eup2',r'\eup_2',2.),('tup03',r'\tup_{0.3}',.3)]:
    name='eupa' if key=='eup2' else 'tupa'
    profile=lambda x,name=name,parameter=parameter:getattr(AF,name)(x,a=parameter,nsum=NSUM,nprod=NPROD)
    spectrum=lambda w,name=name,parameter=parameter:getattr(AF,'ft_'+name)(w,a=parameter,nprod=NPROD)
    wavelet=AtomicWavelet.from_generator(profile,ETA,spectrum=spectrum,support=(-1,1),normalization='l2')
    cases.append((key,label,profile,wavelet))

checks=[]
for key,label,profile,wavelet in cases:
    left,right=wavelet.generator_support
    margin=.08*(right-left)
    x=np.linspace(left-margin,right+margin,601)
    f=np.asarray(profile(x),complex)
    z=wavelet(x)
    np.savetxt(args.out/f'{key}.dat',np.c_[x,f.real,f.imag,z.real,z.imag],
               header='x F_re F_im psi_re psi_im',comments='',fmt='%.12e')
    omega=np.linspace(-24,24,601)
    spectrum=wavelet.psi_f(omega)
    np.savetxt(args.out/f'{key}_spectrum.dat',np.c_[omega,abs(spectrum),spectrum.real,spectrum.imag],
               header='omega abs re im',comments='',fmt='%.12e')
    fine=np.linspace(left,right,8193)
    values=wavelet(fine)
    probe=np.array([-9.,-3.,0.,2.,7.])
    numerical=simpson(values[:,None]*np.exp(-1j*fine[:,None]*probe),x=fine,axis=0)
    residual=float(abs(simpson(values,x=fine)))
    energy=float(simpson(abs(values)**2,x=fine))
    fourier_error=float(np.max(abs(numerical-wavelet.psi_f(probe))))
    assert residual<1e-9,(key,'mean',residual)
    assert abs(energy-1)<2e-9,(key,'energy',energy)
    assert fourier_error<3e-9,(key,'Fourier',fourier_error)
    checks.append(dict(generator=key,latex=label,eta=ETA,nsum=NSUM,nprod=NPROD,
        normalization='l2',support=list(map(float,(left,right))),
        correction_real=wavelet.correction.real,correction_imag=wavelet.correction.imag,
        absolute_mean=residual,energy=energy,max_fourier_error=fourier_error))
    print(key,'mean=',residual,'energy=',energy,'Fourier error=',fourier_error,flush=True)

def tex_number(value):
    mantissa,exponent=f'{value:.2e}'.split('e')
    return r'$'+mantissa+r'\cdot10^{'+str(int(exponent))+'}$'

rows=[r'$'+c['latex']+r'$ & '+tex_number(c['absolute_mean'])+' & '
      +f"{c['energy']:.10f}"+' & '+tex_number(c['max_fourier_error'])+r' \\' for c in checks]
table_header = r'''\begin{tabular}{@{}lrrr@{}}
\toprule
$F$ & $|\int\widetilde\psi_F\,dt|$ & $\int|\widetilde\psi_F|^2\,dt$ &
$\max|\widehat{\widetilde\psi}_F-\widehat\psi_{\rm quad}|$ \\
\midrule
'''
(args.out/'verification.tex').write_text(table_header+'\n'.join(rows)+r'''
\bottomrule
\end{tabular}
''',encoding='utf-8')
(args.out/'verification.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf-8')
print('Wrote',args.out,flush=True)
