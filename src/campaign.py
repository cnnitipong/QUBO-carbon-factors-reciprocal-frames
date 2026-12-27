# Copyright (c) 2026 Nitipong Praphaphankul. MIT License (see LICENSE).
"""All runs of the study, one JSON file per run in data/runs (finished runs are skipped). python campaign.py [--workers N] [PREFIX]"""
import sys, os, json, time, itertools, multiprocessing as mp, numpy as np
import mo2_lib as L, fastcore as C
from qubo import crowding_distance, nsga2
OUT = os.environ.get('RUNS', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'runs')); W = L.simplex(4); BUD = 165; SEEDS = 30; NLONG = 20000
S36 = '0123456789abcdefghijklmnopqrstuvwxyz'
SC = {'base': {}, 'bio': dict(timber='glulamB'), 'eaf': dict(steel='steelEAF'), 'g042': dict(timber='glulam042'), 'g028': dict(timber='glulam028'),
      're010': dict(stock=4, reused='reused'), 're033': dict(stock=4, reused='reusedHi')}
MAIN = (('fan', 'base'), ('sq2', 'base'), ('sq5', 'base'), ('hex', 'base'), ('dome', 'base'), ('sq2', 'bio'), ('sq2', 'eaf'))
_c = {}
def space(case, sc='base', kdef=None, beta=0.0):
    k = (case, sc, kdef, beta)
    if k not in _c:
        cat = L.catalogue(**SC[sc])
        if kdef is not None:
            for c in cat:
                if c['mat'].startswith('glulam'): c['kdef'] = kdef
        _c[k] = C.Space(case, cat, beta)
    return _c[k]
def viol(sp, r): l = [sp.cat[c]['lot'] for c in r['idx'] if 'lot' in sp.cat[c]]; return len(l) - len(set(l))
def penal(sp, r):
    v = max(r['util']-1, 0.) + max(r['umax']/sp.umax-1, 0.); return r['Fn'] + (1. + 10.*v if v > 0 else 0.)
def ranks(F):
    d = (F[:, None] <= F[None]).all(2) & (F[:, None] < F[None]).any(2); r = np.full(len(F), -1); k = 0; left = np.ones(len(F), bool)
    while left.any(): f = left & ~d[left].any(0); r[f] = k; left &= ~f; k += 1
    return r
def nsga_long(sp, seed, n=NLONG, pop=100):
    """operators of qubo.nsga2 with a larger population and budget; keeps the admissible non-dominated designs (reference front)"""
    rng = np.random.default_rng(1000+seed); arch = {}
    def ev(x):
        r = sp.eval(x); r.pop('_', None)
        if r['feas']: arch[tuple(r['idx'])] = r
        return penal(sp, r)
    def cd(F, r):
        o = np.zeros(len(F))
        for k in range(r.max()+1):
            fr = np.where(r == k)[0]; c = crowding_distance(F, list(fr))
            for i in fr: o[i] = c[i]
        return o
    P = rng.integers(0, sp.ns, (pop, sp.ng)); F = np.array([ev(x) for x in P]); m = pop
    while m < n:
        r = ranks(F); c = cd(F, r); a, b = rng.integers(0, pop, (2*pop, 2)).T; win = np.where((r[a] < r[b]) | ((r[a] == r[b]) & (c[a] >= c[b])), a, b); A, B = P[win[:pop]], P[win[pop:]]
        Q = np.where(rng.random(A.shape) < .5, A, B); mu = rng.random(A.shape) < .15; Q = np.where(mu, rng.integers(0, sp.ns, A.shape), Q); G = np.array([ev(x) for x in Q]); m += pop
        P2, F2 = np.vstack([P, Q]), np.vstack([F, G]); r = ranks(F2); c = cd(F2, r); o = np.lexsort((-c, r))[:pop]; P, F = P2[o], F2[o]
        if len(arch) > 3000: fr = L.front(list(arch.values())); arch.clear(); arch.update({tuple(q['idx']): q for q in fr})
    return L.front(list(arch.values()))
def make_jobs():
    J = []; add = lambda n, *a: J.append((n, a)); add('exact', 'exact')
    for sd in range(3):
        for case in ('sq5', 'hex', 'dome'): add(f'long_{case}_base_s{sd}', 'long', case, 'base', sd)
    for sd in range(SEEDS):
        for case, sc in MAIN:
            for me in ('ws', 'pbi', 'nsga2', 'rand'): add(f'main_{case}_{sc}_{me}_s{sd}', 'run', case, sc, me, sd, {})
    for sd in range(SEEDS):
        for me in ('ws', 'pbi'):
            for n, sc, kw in (('re010c', 're010', dict(stock=True)), ('re010u', 're010', {}), ('re033c', 're033', dict(stock=True))): add(f'reuse_sq5_{n}_{me}_s{sd}', 'run', 'sq5', sc, me, sd, kw)
    for sd in range(10):
        for t in (0.01, 0.02, 0.05, 0.1, 0.2): add(f'types_sq5_t{t}_pbi_s{sd}', 'run', 'sq5', 'base', 'pbi', sd, dict(types=t))
    return J
def do(a):
    t = time.time()
    if a[0] == 'exact':
        sp = space('fan'); rows = []
        for x in itertools.product(range(16), repeat=4): r = sp.raw(x); rows.append([''.join(S36[i] for i in x)] + [float('%.7g' % r[k]) for k in ('ec', 'ee', 'vw', 'util', 'umax')])
        return dict(rows=rows, lo=sp.lo.tolist(), hi=sp.hi.tolist(), umax=sp.umax, time=time.time()-t)
    if a[0] == 'long': _, case, sc, sd = a; sp = space(case, sc); fr = nsga_long(sp, sd); return dict(front=[C.strip(r) for r in fr], hv=C.hv_exact([r['Fn'] for r in fr]), n_eval=NLONG, time=time.time()-t)
    _, case, sc, me, sd, kw = a; sp = space(case, sc, kw.get('kdef'), kw.get('beta', 0.0)); log = []; wt = []
    if me in ('ws', 'pbi'):
        for lam in W: C.qubo_run(sp, lam, me, seed=sd, log=log, stock=kw.get('stock', False), lam_types=kw.get('types')); wt.append(len(log))
    else:
        def ob(x): r = sp.eval(x); r.pop('_', None); log.append(r); return penal(sp, r)
        if me == 'nsga2': nsga2(ob, [sp.ns]*sp.ng, n_evals=BUD, pop_size=24, seed=sd)
        else:
            rng = np.random.default_rng(sd)
            for _ in range(BUD): ob(rng.integers(0, sp.ns, sp.ng))
    fr = L.front([r for r in log if viol(sp, r) == 0])
    d = dict(front=[C.strip(r) for r in fr], hv=C.hv_exact([r['Fn'] for r in fr]), n_eval=len(log), n_feas=int(sum(bool(r['feas']) for r in log)), time=time.time()-t, umax=sp.umax, lo=sp.lo.tolist(), scale=sp.scale.tolist(), weight_end=wt,
             evals=[[''.join(S36[i] for i in r['idx'])] + [float('%.6g' % r[k]) for k in ('ec', 'ee', 'vw', 'util', 'umax')] + [int(r['feas'])] for r in log])
    if sc.startswith('re0'): d['viol'] = [viol(sp, r) for r in log]
    return d
def one(j):
    n, a = j; fn = f'{OUT}/{n}.json'
    try: d = do(a)
    except Exception as e: return f'ERROR {n}: {e!r}'
    tmp = fn + '.tmp'; json.dump(d, open(tmp, 'w'), separators=(',', ':')); os.replace(tmp, fn); return f'{n} hv {d.get("hv", 0):.4f} {d["time"]:.1f} s'
def run_all(workers=1, pre=''):
    os.makedirs(OUT, exist_ok=True); todo = [j for j in make_jobs() if j[0].startswith(pre) and not os.path.exists(f'{OUT}/{j[0]}.json')]; print(len(todo), 'runs to do', flush=True); t = time.time(); bad = 0
    with mp.Pool(workers) as p:
        for i, s in enumerate(p.imap_unordered(one, todo), 1):
            bad += s.startswith('ERROR')
            if i <= 10 or i % 50 == 0 or s.startswith('ERROR'): print(f'[{i}/{len(todo)}, {time.time()-t:.0f} s]', s, flush=True)
    print('campaign finished, errors:', bad, flush=True); return bad
if __name__ == '__main__':
    a = sys.argv[1:]; w = 1
    if '--workers' in a: i = a.index('--workers'); w = int(a[i+1]); del a[i:i+2]
    sys.exit(1 if run_all(w, a[0] if a else '') else 0)
