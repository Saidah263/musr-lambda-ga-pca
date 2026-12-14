"""
PCA + klasterisasi (Ward / k-means) untuk data muSR lambda-(BETS)2GaCl4  (B = 150 G, 21 temperatur)
Sampel  : 1 spektrum asimetri A(t) per temperatur  (N = 21)
Fitur   : A(t_i), t <= 10 us                         (p = 207 untuk b3)
"""
import sys; sys.path.insert(0, '/home/claude/work')
import json
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
from pca_core import *

plt.rcParams.update({'font.size': 10, 'axes.grid': True, 'grid.alpha': .25, 'figure.dpi': 130})
OUT = '/home/claude/work/out'
TMAX, S_NOISE, MAIN = 10.0, 1.04, 'b3'      # S_NOISE: skala noise terukur dari selisih-orde-2 data b1
R = {}

# ---------- muat tiga binning ----------
D = {}
for b in ['b1', 'b3', 'b5']:
    runs = load_set(b); t, T, X, E, F = matrix(runs, TMAX); P = fit_params(b, runs)
    D[b] = dict(t=t, T=T, X=X, E=E, F=F, P=P, pc=pca(X))
d = D[MAIN]; t, T, X, E, F, P, pc = [d[k] for k in ['t', 'T', 'X', 'E', 'F', 'P', 'pc']]
N, p = X.shape
R['N'], R['p'], R['T'] = N, p, T.tolist()

# ---------- Fig 1: ikhtisar data ----------
fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
for Tk, off in [(0.265, 0), (2.408, -14), (4.401, -28), (10.0, -42)]:
    i = np.argmin(abs(T - Tk)); m = t <= 3
    ax[0].plot(t[m], X[i, m] + off, '.', ms=3); ax[0].plot(t[m], F[i, m] + off, 'k-', lw=.6)
    ax[0].text(3.05, off, f'{T[i]:.2f} K', va='center')
ax[0].set_xlabel('t (µs)'); ax[0].set_ylabel('A(t) (%) + offset'); ax[0].set_title('Spektrum muSR (b3), garis = kolom Fit')
b1 = D['b1']; i0 = 0
tt = np.array([r for r in load_set('b1')][0]['t']); ee = load_set('b1')[0]['err']; ff = load_set('b1')[0]['fit']
sm = np.convolve(ff**2, np.ones(31)/31, 'same')**.5
ax[1].semilogy(tt, ee, label='error per titik (b1)'); ax[1].semilogy(tt, sm + 1e-3, label='amplitudo sinyal (rms lokal fit)')
ax[1].axvline(TMAX, c='r', ls='--'); ax[1].set_xlim(0, 25); ax[1].set_ylim(.1, 120)
ax[1].set_xlabel('t (µs)'); ax[1].set_title('Jendela analisis t ≤ 10 µs'); ax[1].legend()
plt.tight_layout(); plt.savefig(f'{OUT}/fig1_data.png'); plt.close()

# ---------- PCA: signifikansi ----------
nul = noise_null(E, scale=S_NOISE, n=1000)
thr = np.percentile(nul, 95, axis=0)
pcF = pca(F)
R['evr'] = pc['evr'][:6].tolist(); R['ev'] = pc['ev'][:6].tolist(); R['thr95'] = thr[:6].tolist()
R['evr_fit_matrix'] = pcF['evr'][:4].tolist()
R['frac_signal_var'] = float(1 - nul.sum(1).mean()/pc['ev'].sum())

# regresi skor ~ (sigma, B)
def zs(v): return (v - v.mean())/v.std()
Zr = np.c_[zs(P['sig']), zs(P['B']), np.ones(N)]
for k in range(3):
    y = zs(pc['scores'][:, k]); c = np.linalg.lstsq(Zr, y, rcond=None)[0]
    R[f'PC{k+1}_reg'] = dict(coef_sigma=c[0], coef_B=c[1], R2=float(1 - np.sum((y - Zr@c)**2)/np.sum(y**2)),
                              r_T=float(np.corrcoef(y, T)[0, 1]), r_sig=float(np.corrcoef(y, P['sig'])[0, 1]), r_B=float(np.corrcoef(y, P['B'])[0, 1]))
R['corr_sigma_B'] = float(np.corrcoef(P['sig'], P['B'])[0, 1])

# loading vs vektor turunan fisis
p0 = {k: float(np.mean(P[k])) for k in ['base', 'a', 'B', 'ph', 'sig', 'f2', 'B2', 'ph2']}
J = jacobian(t, p0)
proj = []
for k in range(3):
    v = pc['Vt'][k]; c = np.linalg.lstsq(J, v, rcond=None)[0]; proj.append(J@c)
    R[f'PC{k+1}_R2_J'] = float(1 - np.sum((v - J@c)**2)/np.sum(v**2))
    R[f'PC{k+1}_R2_J_each'] = {nm: float(1 - np.sum((v - (J[:, j]@v/(J[:, j]@J[:, j]))*J[:, j])**2)/np.sum(v**2)) for j, nm in enumerate(['base', 'a', 'B', 'phi', 'sigma'])}

# ---------- Fig 2: scree + loading ----------
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
ks = np.arange(1, 9)
ax[0].semilogy(ks, pc['ev'][:8], 'o-', label='data (b3)'); ax[0].semilogy(ks, thr[:8], 's--', c='gray', label='batas 95% noise murni')
ax[0].semilogy(ks, pcF['ev'][:8] + 1e-4, '^:', c='g', label='matriks Fit (bebas noise)')
ax[0].set_xlabel('komponen k'); ax[0].set_ylabel('eigenvalue λ_k (%²)'); ax[0].set_title('Scree plot'); ax[0].legend(fontsize=8)
for k, c in [(0, 'C0'), (1, 'C3')]:
    ax[1].plot(t, pc['Vt'][k], '-', c=c, lw=1, label=f'PC{k+1} ({pc["evr"][k]*100:.1f}%)')
    ax[1].plot(t, proj[k], 'k--', lw=.8)
ax[1].set_xlabel('t (µs)'); ax[1].set_title('Loading (putus-putus: proyeksi ke ∂A/∂{a,B,φ,σ,base})'); ax[1].legend()
cols = ['base', 'a', 'B', 'φ', 'σ']
for j in [1, 2, 4]:
    ax[2].plot(t, J[:, j]/np.linalg.norm(J[:, j]), lw=1, label=f'∂A/∂{cols[j]}')
ax[2].set_xlabel('t (µs)'); ax[2].set_title('Vektor basis fisis (ternormalisasi)'); ax[2].legend()
plt.tight_layout(); plt.savefig(f'{OUT}/fig2_scree_loading.png'); plt.close()

# ---------- Fig 3: skor ----------
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
sgn = np.sign(np.corrcoef(pc['scores'][:, 0], P['sig'])[0, 1])
ax[0].errorbar(T, zs(pc['scores'][:, 0]*sgn), fmt='o-', yerr=None, label='skor PC1 (z)')
ax[0].plot(T, zs(P['sig']), 's--', c='C1', label='σ dari fit (z)'); ax[0].plot(T, zs(P['B']), '^:', c='g', label='B dari fit (z)')
ax[0].set_xlabel('T (K)'); ax[0].set_title('PC1 vs T'); ax[0].legend(fontsize=8)
ax[1].plot(T, zs(pc['scores'][:, 1]), 'o-', c='C3'); ax[1].set_xlabel('T (K)'); ax[1].set_title('Skor PC2 (z) vs T')
sc_ = ax[2].scatter(pc['scores'][:, 0], pc['scores'][:, 1], c=T, cmap='viridis', s=45); plt.colorbar(sc_, ax=ax[2], label='T (K)')
ax[2].set_xlabel(f'PC1 ({pc["evr"][0]*100:.0f}%)'); ax[2].set_ylabel(f'PC2 ({pc["evr"][1]*100:.0f}%)'); ax[2].set_title('Bidang skor')
plt.tight_layout(); plt.savefig(f'{OUT}/fig3_scores.png'); plt.close()

# ---------- Kekokohan antar-binning & pembobotan ----------
rob = {}
fig, ax = plt.subplots(figsize=(5.8, 4))
for b, c in zip(['b1', 'b3', 'b5'], ['C0', 'C1', 'C2']):
    dd = D[b]; s0 = dd['pc']['scores'][:, 0]; s0 = s0*np.sign(np.corrcoef(s0, dd['P']['sig'])[0, 1])
    nl = noise_null(dd['E'], scale=S_NOISE, n=300)
    W = 1/dd['E']; pw = pca(dd['X'], W); nw = noise_null(dd['E'], scale=S_NOISE, n=300, weights=W)
    rob[b] = dict(p=int(dd['X'].shape[1]), evr1=float(dd['pc']['evr'][0]), evr2=float(dd['pc']['evr'][1]),
                  ratio1=float(dd['pc']['ev'][0]/np.percentile(nl, 95, 0)[0]), ratio2=float(dd['pc']['ev'][1]/np.percentile(nl, 95, 0)[1]), ratio3=float(dd['pc']['ev'][2]/np.percentile(nl, 95, 0)[2]),
                  w_evr1=float(pw['evr'][0]), w_ratio1=float(pw['ev'][0]/np.percentile(nw, 95, 0)[0]), w_ratio2=float(pw['ev'][1]/np.percentile(nw, 95, 0)[1]),
                  r_sigma=float(np.corrcoef(s0, dd['P']['sig'])[0, 1]), r_T=float(np.corrcoef(s0, dd['T'])[0, 1]),
                  r_w_vs_unw=float(abs(np.corrcoef(pw['scores'][:, 0], dd['pc']['scores'][:, 0])[0, 1])))
    ax.plot(dd['T'], zs(s0), 'o-', c=c, ms=4, label=f'{b}  (p={dd["X"].shape[1]})')
rob['corr_PC1_b1_b3'] = float(abs(np.corrcoef(D['b1']['pc']['scores'][:, 0], D['b3']['pc']['scores'][:, 0])[0, 1]))
rob['corr_PC1_b3_b5'] = float(abs(np.corrcoef(D['b3']['pc']['scores'][:, 0], D['b5']['pc']['scores'][:, 0])[0, 1]))
R['robust'] = rob
ax.set_xlabel('T (K)'); ax.set_ylabel('skor PC1 (z)'); ax.set_title('PC1 untuk tiga faktor bunching'); ax.legend()
plt.tight_layout(); plt.savefig(f'{OUT}/fig4_robust.png'); plt.close()

# ---------- Teknik 2: klasterisasi ----------
Y2 = pc['scores'][:, :2]; Y1 = pc['scores'][:, :1]
cl = {}
for name, Y in [('PC1', Y1), ('PC1-2', Y2)]:
    Lk = linkage(Y, 'ward'); cl[name] = {}
    for k in [2, 3, 4, 5]:
        lab = fcluster(Lk, k, 'maxclust'); km = KMeans(k, n_init=100, random_state=0).fit(Y)
        cl[name][k] = dict(sil_ward=float(silhouette_score(Y, lab)), sil_km=float(silhouette_score(Y, km.labels_)), ari=float(adjusted_rand_score(lab, km.labels_)), labels=lab.tolist())
R['cluster'] = cl
# batas klaster k=2 pada PC1 + kestabilan antar-binning
bd = {}
for b in ['b1', 'b3', 'b5']:
    s = D[b]['pc']['scores'][:, :1]; lab = fcluster(linkage(s, 'ward'), 2, 'maxclust'); Tb = D[b]['T']
    lo = Tb[lab == lab[0]]; bd[b] = dict(labels=lab.tolist(), sil=float(silhouette_score(s, lab)), T_cluster_lowT_max=float(lo.max()),
                                          T_cluster_highT_min=float(Tb[lab != lab[0]].min()))
R['cluster_boundary'] = bd
# PC1 + 2 komponen: bootstrap kestabilan (resampling fitur/waktu)
rng = np.random.default_rng(0); lab_ref = np.array(cl['PC1'][2]['labels']); aris = []
for _ in range(300):
    idx = rng.integers(0, p, p); Xb = X[:, idx]; pb = pca(Xb); s = pb['scores'][:, :1]
    labb = fcluster(linkage(s, 'ward'), 2, 'maxclust'); aris.append(adjusted_rand_score(lab_ref, labb))
R['bootstrap_ARI_k2_mean'] = float(np.mean(aris)); R['bootstrap_ARI_k2_p10'] = float(np.percentile(aris, 10))

fig, ax = plt.subplots(1, 4, figsize=(16, 3.9))
Lk = linkage(Y2, 'ward'); dendrogram(Lk, labels=[f'{x:.2f}' for x in T], leaf_rotation=90, leaf_font_size=7, ax=ax[0], color_threshold=0.7*Lk[-1, 2])
ax[0].set_title('Dendrogram Ward (skor PC1–2)'); ax[0].set_ylabel('jarak Ward'); ax[0].grid(False)
ks = [2, 3, 4, 5]
for name, c in [('PC1', 'C0'), ('PC1-2', 'C1')]:
    ax[1].plot(ks, [cl[name][k]['sil_ward'] for k in ks], 'o-', c=c, label=f'Ward, {name}'); ax[1].plot(ks, [cl[name][k]['sil_km'] for k in ks], 'x--', c=c, label=f'k-means, {name}')
ax[1].set_xlabel('jumlah klaster k'); ax[1].set_ylabel('silhouette'); ax[1].set_title('Pemilihan k'); ax[1].legend(fontsize=7)
lab2 = np.array(cl['PC1'][2]['labels']); ax[2].scatter(Y2[:, 0], Y2[:, 1], c=lab2, cmap='coolwarm', s=50)
for i in range(N): ax[2].annotate(f'{T[i]:.1f}', Y2[i], fontsize=6, xytext=(3, 3), textcoords='offset points')
ax[2].set_xlabel('PC1'); ax[2].set_ylabel('PC2'); ax[2].set_title('Klaster k = 2 (label T dalam K)')
ax[3].errorbar(T, P['sig'], P['sig_err'], fmt='o', c='k', ms=4); lowmax = bd[MAIN]['T_cluster_lowT_max']; highmin = bd[MAIN]['T_cluster_highT_min']
ax[3].axvspan(lowmax, highmin, color='r', alpha=.25); ax[3].set_xlabel('T (K)'); ax[3].set_ylabel('σ fit (µs⁻¹)'); ax[3].set_title('Batas klaster (merah) vs σ(T) dari fit')
plt.tight_layout(); plt.savefig(f'{OUT}/fig5_cluster.png'); plt.close()

json.dump(R, open(f'{OUT}/hasil.json', 'w'), indent=1, default=float)
np.savetxt(f'{OUT}/skor_PCA_b3.csv', np.c_[T, pc['scores'][:, :5], P['sig'], P['B']], delimiter=',', header='T_K,PC1,PC2,PC3,PC4,PC5,sigma_fit,B_fit_G', comments='')
print(json.dumps(R, indent=1, default=float))
