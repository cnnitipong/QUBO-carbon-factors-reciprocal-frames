# Copyright (c) 2026 Nitipong Praphaphankul. MIT License (see LICENSE).
"""Exhaustive analysis of the 16^6 = 16,777,216 designs of the nexorade of 2 x 2 fans. The frame and its load are unchanged by a half turn, so the
equations are solved for one half (108 unknowns); a quarter turn maps the designs onto one another, so one of each pair is analysed.
Stores the exact fronts and minimum-carbon designs of every accounting scenario and creep factor in data/exact_sq2.json.
python enumerate_sq2.py [--workers N]"""
import sys, os, json, time, multiprocessing as mp, numpy as np
import mo2_lib as L, fastcore as C, campaign as K
KD = (0.0, 0.6, 0.8); STUDY = [(s, 0.6, 0.0) for s in ('base', 'bio', 'eaf', 'g042', 'g028')] + [('base', 0.0, 0.0), ('base', 0.8, 0.0), ('base', 0.6, 1.0), ('base', 0.6, 2.0)]
_S = {}
def setup():
    if _S: return _S
    sp = K.space('sq2'); m = sp.m; P = np.asarray(m.nodes); c = P[list(m.support_idx)].mean(0); n = len(P)
    Q = np.c_[2*c[0]-P[:, 0], 2*c[1]-P[:, 1], P[:, 2]]; j = np.array([np.linalg.norm(P-x, axis=1).argmin() for x in Q]); half = [i for i in range(n) if i < j[i]]; assert len(half) == n//2
    fix = {6*i+d for i in m.support_idx for d in (0, 1, 2)}; fr = [(i, d) for i in half for d in range(6) if 6*i+d not in fix]; T = np.zeros((6*n, len(fr))); sg = [-1, -1, 1, -1, -1, 1]
    for k, (i, d) in enumerate(fr): T[6*i+d, k] = 1; T[6*j[i]+d, k] = sg[d]
    TE = T[sp.dofs]; el = np.arange(len(sp.Le)); lk = np.setdiff1d(el, sp.mem); r = len(fr)   # element dofs from reduced unknowns
    B = np.zeros((sp.ng, 4, r, r)); np.add.at(B, sp.g, np.einsum('eia,epij,ejb->epab', TE[sp.mem], sp.Bg[sp.mem], TE[sp.mem], optimize=True)); K0 = np.einsum('eia,eij,ejb->ab', TE, np.einsum('ep,epij->eij', sp.lkc, sp.Bg) + sp.Ks, TE, optimize=True)
    fg = np.zeros((sp.ng, 6*n))
    for e, g, l in zip(sp.mem, sp.g, sp.Lm): fg[g, sp.dofs[e, 2]] -= 0.5*L.G_ACC*l; fg[g, sp.dofs[e, 8]] -= 0.5*L.G_ACC*l
    keep = [a for a in range(len(sp.mem)) if min(m.elements[sp.mem[a]]['i'], j[m.elements[sp.mem[a]]['i']]) == m.elements[sp.mem[a]]['i']]; me = sp.mem[keep]
    S = np.einsum('epij,ejk,eka->epia', sp.B[me], sp.T[me], TE[me], optimize=True)   # local end forces per unit property
    a4 = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.]]); M = L.members(m); mid = {}; grp = {}
    for k, v in M.items():
        x = [y for e in v for y in (m.elements[e]['i'], m.elements[e]['j'])]; mid[k] = P[[y for y in x if x.count(y) == 1]].mean(0)-np.r_[c[:2], 0]; grp[k] = m.elements[v[0]]['group']
    perm = np.zeros(sp.ng, int)
    for k in M: q = a4 @ mid[k]; b = min(M, key=lambda z: np.linalg.norm(mid[z]-q)); assert np.linalg.norm(mid[b]-q) < 1e-9; perm[grp[k]] = grp[b]
    _S.update(sp=sp, half=half, r=r, B=B.reshape(sp.ng*4, r*r), K0=K0, F0=T.T @ sp.F0, Fg=fg @ T, S=S, g=sp.g[keep], Lm=sp.Lm[keep], T3=T.reshape(n, 6, r)[half][:, :3], perm=perm); return _S
def solve(S, X, prop):
    n = len(X); A = prop[X].reshape(n, -1) @ S['B']; A = A.reshape(n, S['r'], S['r']) + S['K0']; F = S['F0'] + S['sp'].c_mass[X] @ S['Fg']; u = np.linalg.solve(A, F[:, :, None])[:, :, 0]
    return u, F, np.sqrt((np.einsum('hda,na->nhd', S['T3'], u, optimize=True)**2).sum(2).max(1))
def util(S, X, u):
    sp = S['sp']; o = X[:, S['g']]; f = np.einsum('nep,epia,na->nei', sp.pr[o], S['S'], u, optimize=True); a = np.abs(f); mx = lambda i, j: np.maximum(a[:, :, i], a[:, :, j]); c = lambda k: getattr(sp, 'c_'+k)[o]; g = L.GAMMA_F
    V = np.maximum(np.hypot(f[:, :, 1], f[:, :, 2]), np.hypot(f[:, :, 7], f[:, :, 8])); Nc = np.maximum(0, .5*(f[:, :, 0]-f[:, :, 6]))*g; Ncr = np.pi**2*c('E')*np.minimum(c('Iy'), c('Iz'))/S['Lm']**2
    with np.errstate(divide='ignore', invalid='ignore'): amp = np.where(Nc <= 0, 1., np.where(Nc < Ncr, 1/(1-Nc/Ncr), np.inf))
    return np.maximum(g*(mx(0, 6)/c('A')*amp + mx(4, 10)*c('cy')/c('Iy') + mx(5, 11)*c('cz')/c('Iz'))/c('fd'), g*(c('kv')*V/c('A') + mx(3, 9)/c('Wt'))/c('fv')).max(1)
def analyse(S, X):
    """utilisation, virtual work and largest displacement for the three creep factors; inf where an earlier limit already fails"""
    sp = S['sp']; u, F, d0 = solve(S, X, sp.pr); ut = util(S, X, u); vw = 2*(0.5*(F*u).sum(1)); D = np.full((len(X), 3), np.inf); D[:, 0] = d0; go = np.where((ut <= 1) & (d0 <= sp.umax))[0]
    for c, k in enumerate(KD[1:], 1):
        if len(go): D[go, c] = solve(S, X[go], sp.pr/(1+k*(sp.kdef > 0))[:, None])[2]
    return ut, vw, D
def front(F):
    """indices of the non-dominated rows (one of equal rows)"""
    o = np.lexsort(np.round(F, 9).T[::-1]); G = np.round(F[o], 9); out = []
    while len(o):
        out.append(o[0]); k = (G < G[0]).any(1); o, G = o[k], G[k]
    return np.array(out, int)
def objectives(S, X, vw, sc, beta):
    cat = L.catalogue(**K.SC[sc]); GL = S['sp'].GL; a = lambda k: np.array([c[k] for c in cat]); ec = a('ec')[X] @ GL; st = np.array([not c['mat'].startswith('glulam') for c in cat]); s = a('ecsd')[X]*GL; sd = np.hypot((s*st[X]).sum(1), (s*~st[X]).sum(1))
    return np.c_[ec + beta*sd, a('ee')[X] @ GL, vw]
def shard(h):
    S = setup(); sp = S['sp']; b = np.arange(16); X = np.array(np.meshgrid([h//16], [h % 16], b, b, b, b, indexing='ij')).reshape(6, -1).T; code = X @ 16**np.arange(5, -1, -1); Y = np.empty_like(X); Y[:, S['perm']] = X; other = Y @ 16**np.arange(5, -1, -1); w = np.where(other == code, 1, 2)[code <= other]; X = X[code <= other]
    R = [analyse(S, X[i:i+2048]) for i in range(0, len(X), 2048)]
    if not R: return dict(n=0, uls=0, ok=[0, 0, 0], fr={})
    ut, vw, D = (np.concatenate(z) for z in zip(*R)); out = dict(n=int(w.sum()), uls=int(w[ut <= 1].sum()), ok=[int(w[(ut <= 1) & (D[:, c] <= sp.umax)].sum()) for c in range(3)], fr={})
    for t, (sc, kd, beta) in enumerate(STUDY):
        i = np.where((ut <= 1) & (D[:, KD.index(kd)] <= sp.umax))[0]
        if len(i): F = objectives(S, X[i], vw[i], sc, beta); k = front(F); out['fr'][t] = [X[i[k]].tolist(), F[k].tolist(), ut[i[k]].tolist(), D[i[k], KD.index(kd)].tolist()]
    return out
def test(n=60):
    S = setup(); sp = S['sp']; X = np.random.default_rng(3).integers(6, 16, (n, 6)); ut, vw, D = analyse(S, X); e = 0
    for i, x in enumerate(X):
        r = sp.raw(x); e = max(e, abs(vw[i]/r['vw']-1), abs(ut[i]/r['util']-1) if r['util'] < 90 else 0, abs(D[i, 0]/r['umax0']-1), abs(D[i, 1]/r['umax']-1) if np.isfinite(D[i, 1]) else 0)
    Y = np.empty_like(X); Y[:, S['perm']] = X; e4 = np.abs(analyse(S, Y)[1]/vw-1).max(); print('half model against full model, largest relative difference %.1e; quarter turn %.1e; %d designs with creep solves' % (e, e4, np.isfinite(D[:, 1]).sum()), flush=True); return e < 1e-8 and e4 < 1e-8
def run_all(workers=1):
    if not test(): raise SystemExit('ERROR: half model differs')
    t = time.time(); N = dict(n=0, uls=0, ok=np.zeros(3, int)); acc = {i: [[], [], [], []] for i in range(len(STUDY))}
    with mp.Pool(workers) as p:
        for i, r in enumerate(p.imap_unordered(shard, range(256)), 1):
            N['n'] += r['n']; N['uls'] += r['uls']; N['ok'] += np.array(r['ok'])
            for k, v in r['fr'].items(): [a.extend(b) for a, b in zip(acc[k], v)]
            if i in (1, 8) or i % 32 == 0: print(f'[{i}/256, {time.time()-t:.0f} s]', flush=True)
    assert N['n'] == 16**6; out = dict(n=N['n'], n_uls=N['uls'], n_ok={str(k): int(v) for k, v in zip(KD, N['ok'])}, time=time.time()-t, studies=[]); lab = [c['label'] for c in L.catalogue()]
    for k, (sc, kd, beta) in enumerate(STUDY):
        X, F, ut, D = (np.array(z) for z in acc[k]); f = front(F); X, F, ut, D = X[f], F[f], ut[f], D[f]; sp = K.space('sq2', sc, None if kd == 0.6 else kd, beta); a = int(F[:, 0].argmin()); hv = C.hv_exact((F-sp.lo)/sp.scale)
        out['studies'].append(dict(scenario=sc, kdef=kd, beta=beta, hv=hv, n_front=len(f), min_ec=float(F[a, 0]), min_design=[lab[i] for i in X[a]], min_util=float(ut[a]), min_umax_mm=1e3*float(D[a]), idx=X.tolist(), F=F.tolist(), util=ut.tolist(), umax=D.tolist())); print(sc, kd, beta, 'front', len(f), 'hv %.5f' % hv, 'min carbon %.1f' % F[a, 0], out['studies'][-1]['min_design'], '%.2f mm' % (1e3*D[a]), flush=True)
    json.dump(out, open(os.path.join(K.OUT, '..', 'exact_sq2.json'), 'w'), separators=(',', ':')); print('admissible', out['n_ok'], 'of', out['n'], 'in', round(out['time']), 's', flush=True); return 0
if __name__ == '__main__': a = sys.argv[1:]; sys.exit(run_all(int(a[a.index('--workers')+1]) if '--workers' in a else 1))
