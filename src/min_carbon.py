# Copyright (c) 2026 Nitipong Praphaphankul. MIT License (see LICENSE).
"""Reference designs of minimum carbon, independent of the QUBO: exchange descent on carbon alone from several starts. A move gives
one group any lighter option, or lowers one group and raises another by up to three places in the carbon-sorted catalogue with a
net saving; with a limit on section types a whole type may also be replaced. The end points are local optima of these moves, not
proven optima. Usage: python min_carbon.py [--workers N] [STUDY ...]   (after campaign.py, whose lightest designs are among the starts)"""
import sys, os, json, glob, time, multiprocessing as mp, numpy as np
import mo2_lib as L, campaign as K
STUDY = {'sq2_k0.0': ('sq2', 'base', 0.0), 'sq2_k0.6': ('sq2', 'base', None), 'sq2_k0.8': ('sq2', 'base', 0.8), 'sq2_eaf': ('sq2', 'eaf', None)}   # the results of the 2 x 2 frame test the search against the enumeration
for c in ('sq5', 'hex', 'dome'): STUDY.update({c: (c, 'base', None), f'{c}_k0.0': (c, 'base', 0.0), f'{c}_k0.8': (c, 'base', 0.8), f'{c}_eaf': (c, 'eaf', None)})
STUDY.update(sq5_re010=('sq5', 're010', None), sq5_re033=('sq5', 're033', None), sq5_g042=('sq5', 'g042', None), sq5_g028=('sq5', 'g028', None))
STUDY.update({f'sq5_types{k}': ('sq5', 'base', None, k) for k in (1, 2, 3, 4, 5)})
STUDY.update(dome_unb=('dome', 'base', None, None, True), hex_unb=('hex', 'base', None, None, True))   # variable half of the load also on one half of the roof only
def patterns(sp):
    """full load, and the variable half of the load removed from one half of the plan, for two directions (the frames have six-fold symmetry)"""
    X = np.asarray(sp.m.nodes); c = X[list(sp.m.support_idx)].mean(0); out = [sp.F0.copy()]
    for d in (0, 1):
        F = sp.F0.copy(); n = [i for i in sp.m.load_idx if X[i, d] < c[d]-1e-9]; F[[6*i+2 for i in n]] *= .5; out.append(F)
    return out
def starts(sp, case, seed=0):
    """lightest non-dominated designs of all campaign runs of this geometry (relabelled by section), then random designs near the uniform start"""
    lab = {c['label']: i for i, c in enumerate(sp.cat)}; S = {}
    for f in glob.glob(f'{K.OUT}/*_{case}_*.json'):
        sc = os.path.basename(f).split('_')[2]; src = L.catalogue(stock=4) if sc.startswith('re0') else L.catalogue()
        for r in json.load(open(f)).get('front', []):
            l = [src[i]['label'] for i in r['idx']]
            if all(x in lab for x in l): x = tuple(lab[q] for q in l); S[x] = float(sp.c_ec[list(x)] @ sp.GL)
    rng = np.random.default_rng(seed); extra = [tuple(int(v) for v in np.clip(sp.init + rng.integers(-2, 3, sp.ng), 0, sp.ns-1)) for _ in range(300)]
    return [x for x, _ in sorted(S.items(), key=lambda t: t[1])], extra
def run(name, n_front=8, n_rand=6):
    t0 = time.time(); case, sc, kd, tk, unb = (*STUDY[name], None, None)[:5]; sp = K.space(case, sc, kd); FL = patterns(sp) if unb else [sp.F0]; ng = sp.ng; od = [int(i) for i in np.argsort(sp.c_ec, kind='stable')]; pos = {c: i for i, c in enumerate(od)}; memo = {}
    ec = sp.c_ec; GL = sp.GL; carb = lambda x: float(ec[list(x)] @ GL)
    def fits(x): l = [sp.cat[c]['lot'] for c in x if 'lot' in sp.cat[c]]; return len(l) == len(set(l)) and (tk is None or len(set(x)) <= tk)
    def ok(x):
        if x not in memo:
            memo[x] = True
            for F in FL:
                sp.F0 = F; r = sp.raw(x, early=True)
                if r['util'] > 1 or r['umax'] > sp.umax: memo[x] = False; break
            sp.F0 = FL[0]
        return memo[x]
    A, B = starts(sp, case); beg = [(c,)*ng for c in sp.uniform_ok] if tk is not None else []; nA = 0
    for x in A:
        if nA == n_front: break
        if fits(x) and ok(x): beg.append(x); nA += 1
    if tk is None:
        for x in B:
            if len(beg) >= nA + n_rand: break
            if fits(x) and ok(x): beg.append(x)
    ends = []
    for cur in beg:
        c0 = carb(cur)
        while True:
            mv = {}
            def put(z):
                cz = carb(z)
                if cz < c0-1e-6 and fits(z): mv[z] = cz
            for k in range(ng):
                for c in od[:pos[cur[k]]]: put(cur[:k]+(c,)+cur[k+1:])
                for d in range(1, 4):
                    if pos[cur[k]] < d: break
                    y = cur[:k]+(od[pos[cur[k]]-d],)+cur[k+1:]
                    for l in range(ng):
                        for u in range(1, 4):
                            if l != k and pos[cur[l]]+u < len(od): put(y[:l]+(od[pos[cur[l]]+u],)+y[l+1:])
            if tk is not None:
                us = sorted(set(cur))
                for a in us:
                    for b in range(sp.ns):
                        put(tuple(b if q == a else q for q in cur))
                        for k in range(ng): put(tuple(b if i == k else q for i, q in enumerate(cur)))
                        for a2 in us:
                            for b2 in range(sp.ns):
                                if a2 != a: put(tuple(b if q == a else b2 if q == a2 else q for q in cur))
            for z, cz in sorted(mv.items(), key=lambda t: (t[1], t[0])):
                if ok(z): cur, c0 = z, cz; break
            else: break
        ends.append((c0, cur))
    b = min(ends); r = sp.eval(b[1]); r.pop('_', None); r = {k: v for k, v in r.items() if k in ('ee', 'vw', 'util')} | dict(umax_mm=r['umax']*1e3)
    if unb:
        q = []
        for F in FL: sp.F0 = F; q.append(sp.raw(b[1]))
        sp.F0 = FL[0]; r.update(util_patterns=[x['util'] for x in q], umax_mm_patterns=[x['umax']*1e3 for x in q])
    d = dict(study=name, start=[carb(x) for x in beg], n_from_runs=nA, end=[e[0] for e in ends], ec=b[0], idx=list(b[1]), design=[sp.cat[c]['label'] for c in b[1]], types=len(set(b[1])), limit_mm=sp.umax*1e3, n_eval=len(memo), time=round(time.time()-t0, 1), **r)
    out = os.path.join(K.OUT, '..', 'min_carbon'); os.makedirs(out, exist_ok=True); json.dump(d, open(f'{out}/{name}.json', 'w'), indent=1); return f'{name}: {b[0]:.1f} kg, ends {sorted(round(x) for x in d["end"])}, {len(memo)} analyses, {d["time"]} s'
def run_all(workers=1, names=()):
    bad = 0
    with mp.Pool(workers) as p:
        for h in [(n, p.apply_async(run, (n,))) for n in (names or STUDY)]:
            try: print(h[1].get(), flush=True)
            except Exception as e: bad += 1; print(f'ERROR {h[0]}: {e!r}', flush=True)
    return bad
if __name__ == '__main__':
    a = sys.argv[1:]; w = 1
    if '--workers' in a: i = a.index('--workers'); w = int(a[i+1]); del a[i:i+2]
    sys.exit(1 if run_all(w, a) else 0)
