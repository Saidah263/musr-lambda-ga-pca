import glob, os, re
import numpy as np

ROOT = '/home/claude/work/lambda-Ga_forBRIN'

def read_run(f):
    t = open(f, encoding='latin-1').read().replace('\r', '').split('\n')
    hdr = [l for l in t if l.startswith('!')]
    a = np.array([l.split() for l in t if l.strip() and not l.startswith('!')], dtype=float)
    T = float(re.search(r'Temperature\s*:\s*([\d.]+)', '\n'.join(hdr)).group(1))
    run = int(re.search(r'Run number\s*:\s*(\d+)', '\n'.join(hdr)).group(1))
    return dict(T=T, run=run, t=a[:, 0], A=a[:, 1], err=a[:, 2], fit=a[:, 3], file=os.path.basename(f))

def load_set(b):
    """b in {'b1','b3','b5'}: semua file temperatur untuk satu faktor bunching; urut naik terhadap T"""
    files = [f for f in glob.glob(f'{ROOT}/data_{b}/*K_{b}')]   # file 'data_b5/10K_b1' (nyasar) otomatis tak ikut
    runs = [read_run(f) for f in files]
    runs.sort(key=lambda r: r['T'])
    return runs

def load_fit_table(path):
    rows = []
    for l in open(path, encoding='latin-1').read().replace('\r', '').split('\n'):
        if l.strip() and not l.startswith('!'):
            rows.append(l.split())
    # kolom: run chi2 field temp | (val err) x 8 parameter
    out = []
    for r in rows:
        r = r[:4] + r[4:20]
        out.append([float(x.replace('E', 'e')) if re.match(r'^[\d.eE+-]+$', x) else np.nan for x in r])
    return np.array(out)

def matrix(runs, tmax=10.0):
    """matriks sampel x waktu pada jendela t<=tmax (grid waktu harus identik antar-sampel)"""
    t0 = runs[0]['t']
    m = t0 <= tmax
    n = m.sum()
    for r in runs:
        assert np.allclose(r['t'][:n], t0[:n]), r['file']
    X = np.array([r['A'][:n] for r in runs])
    E = np.array([r['err'][:n] for r in runs])
    F = np.array([r['fit'][:n] for r in runs])
    T = np.array([r['T'] for r in runs])
    return t0[:n], T, X, E, F
