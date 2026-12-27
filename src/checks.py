# Copyright (c) 2026 Nitipong Praphaphankul. MIT License (see LICENSE).
"""(a) Accuracy of the three surrogates against re-analysis for every single-group change of the uniform start design of each frame; (b) quality
of the binary solve against the exact optimum of the separable weighted-sum problem and a long polished anneal. Writes data/checks/*.json"""
import sys, os, json, multiprocessing as mp, numpy as np
import mo2_lib as L, fastcore as C, campaign as K
OUT = os.path.join(K.OUT, '..', 'checks')
def surrogate(case):
    sp = K.space(case); ref = [sp.init]*sp.ng; r0 = sp.eval(ref); dVW, UT, crit, az, DU, D1 = C.linearise(sp, ref, r0); j = crit[0]; row = []
    for k in range(sp.ng):
        for c in range(sp.ns):
            if c == ref[k]: continue
            x = list(ref); x[k] = c; r = sp.raw(x); _, f, us, _, _, um = r['_']
            row.append([k, c, float(dVW[k, c]), r['vw']-r0['vw'], float(UT[k, c]), float(um[sp.g == k].max()), float(D1[0][k, c])*1e3, float(DU[0][k, c])*1e3, float(abs(us[6*j+2])-az[j])*1e3, abs(c-ref[k]) <= 3, float(um.max())])
    X = np.array([q[2:9]+q[10:] for q in row]); near = np.array([q[9] for q in row]); sg = lambda a, b: float(np.mean(np.sign(a) == np.sign(b))); cor = lambda a, b: float(np.corrcoef(a, b)[0, 1]); med = lambda p, a, m: float(np.median(p[m]/a[m])) if m.any() else None
    def st(m): V = X[m]; return dict(n=int(m.sum()), vw_sign=sg(V[:, 0], V[:, 1]), vw_corr=cor(V[:, 0], V[:, 1]), vw_stiff=med(V[:, 0], V[:, 1], V[:, 1] < 0), vw_soft=med(V[:, 0], V[:, 1], V[:, 1] > 0), over=int((V[:, 7] > 1).sum()), blocked=int((V[:, 2] > 1).sum()), false_pass=int(((V[:, 2] <= 1) & (V[:, 7] > 1)).sum()), false_block=int(((V[:, 2] > 1) & (V[:, 7] <= 1)).sum()), own_pass=int(((V[:, 2] <= 1) & (V[:, 3] > 1)).sum()),
        d1_sign=sg(V[:, 4], V[:, 6]), d1_corr=cor(V[:, 4], V[:, 6]), d1_stiff=med(V[:, 4], V[:, 6], V[:, 6] < 0), d1_soft=med(V[:, 4], V[:, 6], V[:, 6] > 0), dc_sign=sg(V[:, 5], V[:, 6]), dc_corr=cor(V[:, 5], V[:, 6]), dc_stiff=med(V[:, 5], V[:, 6], V[:, 6] < 0), dc_soft=med(V[:, 5], V[:, 6], V[:, 6] > 0))
    return dict(case=case, ref=sp.cat[ref[0]]['label'], u_ref=float(az[j])*1e3, limit=sp.umax*1e3, util_ref=r0['util'], all=st(np.ones(len(X), bool)), window=st(near), rows=row, UT=UT.tolist())
def anneal(a):
    case, i = a; lam = L.simplex(2)[i]; sp = K.space(case); ng, ns = sp.ng, sp.ns; cur = [sp.init]*ng; r = sp.eval(cur); d = dict(case=case, i=i); en = lambda Q, x: float(x @ Q @ x)
    nc = L.N_CRIT; L.N_CRIT = 0; Q = C.build_qubo(sp, lam, cur, r, 'ws')[0]; L.N_CRIT = nc; x = np.zeros(len(Q)); dg = np.diag(Q).reshape(ng, ns); x[np.arange(ng)*ns + dg.argmin(1)] = 1; e0 = en(Q, x)
    s = C.sa_solve(Q, 25, 120, seed=1); d.update(ws_raw=en(Q, s['best_x']) <= e0+1e-9, ws_pol=en(Q, L.polish(Q, s['best_x'], ng, ns)) <= e0+1e-9)
    Q = C.build_qubo(sp, lam, cur, r, 'pbi')[0]; g = C.sa_solve(Q, 400, 2000, seed=2); el = min(en(Q, g['best_x']), en(Q, L.polish(Q, g['best_x'], ng, ns)))
    s = C.sa_solve(Q, 25, 120, seed=1); er, ep = en(Q, s['best_x']), en(Q, L.polish(Q, s['best_x'], ng, ns)); el = min(el, ep); d.update(n_bits=len(Q), raw_hit=er <= el+1e-9, pol_hit=ep <= el+1e-9, raw_gap=100*(er-el)/abs(el), pol_gap=100*(ep-el)/abs(el)); return d
def run_all(workers=1):
    os.makedirs(OUT, exist_ok=True)
    for c in ('fan', 'sq2', 'sq5', 'hex', 'dome'):
        d = surrogate(c); json.dump(d, open(f'{OUT}/surrogate_{c}.json', 'w')); print(c, d['ref'], 'u %.1f of %.0f mm, util %.2f' % (d['u_ref'], d['limit'], d['util_ref']), 'all', {k: v if isinstance(v, int) or v is None else round(v, 2) for k, v in d['all'].items()}, flush=True)
    if workers:
        with mp.Pool(workers) as p: A = p.map(anneal, [(c, i) for c in ('fan', 'sq2', 'sq5', 'hex', 'dome') for i in range(len(L.simplex(2)))], chunksize=1)
        json.dump(A, open(f'{OUT}/anneal.json', 'w'), indent=1, default=float)
        for c in ('fan', 'sq2', 'sq5', 'hex', 'dome'): B = [a for a in A if a['case'] == c]; print(c, B[0]['n_bits'], 'ws', sum(b['ws_raw'] for b in B), sum(b['ws_pol'] for b in B), 'pbi', sum(b['raw_hit'] for b in B), sum(b['pol_hit'] for b in B), 'gaps %', round(max(b['raw_gap'] for b in B), 3), round(max(b['pol_gap'] for b in B), 3), flush=True)
    return 0
if __name__ == '__main__': run_all(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
