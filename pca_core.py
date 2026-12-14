import sys; sys.path.insert(0,'/home/claude/work')
import numpy as np
from musr_io import *
G = 0.0135538817  # rasio giromagnetik muon /2pi (MHz/G)

FITFILE = {'b1':'b1_fit1','b3':'b3_fit1','b5':'b5_fit1'}

def fit_params(b, runs):
    ft = load_fit_table(f'{ROOT}/data_{b}/lambda-Ga_forML_{FITFILE[b]}.dat'); d = {int(r[0]): r for r in ft}
    P = np.array([d[r['run']] for r in runs])
    return dict(base=P[:,4], a=P[:,6], B=P[:,8], ph=P[:,10], sig=P[:,12], sig_err=P[:,13], f2=P[:,14], B2=P[:,16], ph2=P[:,18], chi2=P[:,1])

def model(t, base, a, B, ph, sig, f2, B2, ph2):
    c1 = np.cos(2*np.pi*G*B*t + np.deg2rad(ph))*np.exp(-(sig*t)**2)
    c2 = np.cos(2*np.pi*G*B2*t + np.deg2rad(ph2))
    return base + a*((1-f2)*c1 + f2*c2)

def pca(X, weights=None):
    N = X.shape[0]
    Xw = X if weights is None else X*weights
    mu = Xw.mean(0); Xc = Xw - mu
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    ev = S**2/(N-1)
    return dict(mu=mu, U=U, S=S, Vt=Vt, ev=ev, evr=ev/ev.sum(), scores=U*S)

def noise_null(E, scale=1.0, n=1000, seed=0, weights=None):
    rng = np.random.default_rng(seed); N = E.shape[0]; out = []
    for _ in range(n):
        Z = rng.normal(size=E.shape)*E*scale
        if weights is not None: Z = Z*weights
        Zc = Z - Z.mean(0)
        out.append(np.linalg.svd(Zc, compute_uv=False)**2/(N-1))
    return np.array(out)

def jacobian(t, p0, names=('base','a','B','ph','sig')):
    """turunan numerik model terhadap parameter fisis di sekitar p0 (dict)"""
    cols = []
    for nm in names:
        h = max(abs(p0[nm])*1e-4, 1e-6)
        pp = dict(p0); pm = dict(p0); pp[nm] += h; pm[nm] -= h
        cols.append((model(t, **pp) - model(t, **pm))/(2*h))
    return np.array(cols).T
