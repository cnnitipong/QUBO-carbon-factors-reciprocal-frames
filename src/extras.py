# Copyright (c) 2026 Nitipong Praphaphankul. MIT License (see LICENSE).
"""Second set of runs (same files and format as campaign.py): NSGA-II whose first population holds the sixteen uniform designs of the
normalisation, the same algorithm with the computing time of a QUBO sweep, and an ablation of the parts of the binary problem. python extras.py [--workers N] [PREFIX]"""
import sys, os, json, time, multiprocessing as mp, numpy as np
import mo2_lib as L, fastcore as C, campaign as K
from qubo import crowding_distance
CAL, NC, LIN, TG = L.SLS_CAL, L.N_CRIT, C.linearise, L.SLS_TARGET
VAR = {'nosls': {}, 'nogate': {}, 'nocal': {}, 'theta0.1': dict(theta=0.1), 'theta1.0': dict(theta=1.0), 'move2': dict(move=2), 'move5': dict(move=5), 'target0.95': {}, 'target1.0': {}}
def nsga_seeded(sp, seed, budget=K.BUD, pop=24):
    """qubo.nsga2 operators; the uniform designs are analysed by every method for the normalisation, so they are not charged to the budget"""
    rng = np.random.default_rng(5000+seed); log = []
    def ev(x): r = sp.eval(x); r.pop('_', None); log.append(r); return K.penal(sp, r)
    P = np.vstack([np.repeat(np.arange(sp.ns)[:16, None], sp.ng, 1), rng.integers(0, sp.ns, (pop-16, sp.ng))]); F = np.array([ev(x) for x in P]); n = pop-16
    def cd(F, r):
        o = np.zeros(len(F))
        for k in range(r.max()+1):
            fr = np.where(r == k)[0]; c = crowding_distance(F, list(fr))
            for i in fr: o[i] = c[i]
        return o
    while n < budget:
        m = min(pop, budget-n); r = K.ranks(F); c = cd(F, r); a, b = rng.integers(0, pop, (2*m, 2)).T; w = np.where((r[a] < r[b]) | ((r[a] == r[b]) & (c[a] >= c[b])), a, b); A, B = P[w[:m]], P[w[m:]]
        Q = np.where(rng.random(A.shape) < .5, A, B); Q = np.where(rng.random(A.shape) < .15, rng.integers(0, sp.ns, A.shape), Q); G = np.array([ev(x) for x in Q]); n += m
        P2, F2 = np.vstack([P, Q]), np.vstack([F, G]); r = K.ranks(F2); o = np.lexsort((-cd(F2, r), r))[:pop]; P, F = P2[o], F2[o]
    return log
NTIME = {'sq5': 30000, 'hex': 20000, 'dome': 30000}   # analyses of NSGA-II that take about as long as one QUBO sweep or longer (see timing.py)
def nsga_time(sp, seed, budget, pop=100):
    """NSGA-II that starts from the uniform designs and runs about as long as one QUBO sweep or longer"""
    rng = np.random.default_rng(9000+seed); arch = {}
    def ev(x):
        r = sp.eval(x); r.pop('_', None)
        if r['feas']: arch[tuple(r['idx'])] = r
        return K.penal(sp, r)
    def cd(F, r):
        o = np.zeros(len(F))
        for k in range(r.max()+1):
            fr = np.where(r == k)[0]; c = crowding_distance(F, list(fr))
            for i in fr: o[i] = c[i]
        return o
    P = np.vstack([np.repeat(np.arange(sp.ns)[:16, None], sp.ng, 1), rng.integers(0, sp.ns, (pop-16, sp.ng))]); F = np.array([ev(x) for x in P]); n = pop
    while n < budget:
        r = K.ranks(F); c = cd(F, r); a, b = rng.integers(0, pop, (2*pop, 2)).T; w = np.where((r[a] < r[b]) | ((r[a] == r[b]) & (c[a] >= c[b])), a, b); A, B = P[w[:pop]], P[w[pop:]]
        Q = np.where(rng.random(A.shape) < .5, A, B); Q = np.where(rng.random(A.shape) < .15, rng.integers(0, sp.ns, A.shape), Q); G = np.array([ev(x) for x in Q]); n += pop
        P2, F2 = np.vstack([P, Q]), np.vstack([F, G]); r = K.ranks(F2); o = np.lexsort((-cd(F2, r), r))[:pop]; P, F = P2[o], F2[o]
    return L.front(list(arch.values())), n
def make_jobs():
    J = [(f'time{NTIME[c]//1000}_{c}_base_s{sd}', ('time', c, sd)) for sd in range(10) for c in NTIME]
    for sd in range(K.SEEDS):
        for case, sc in K.MAIN: J.append((f'seeded_{case}_{sc}_s{sd}', ('seeded', case, sc, sd)))
        if sd < 10:
            for case in ('sq2', 'sq5'):
                for v in VAR:
                    for me in (('pbi',) if v.startswith('theta') else ('ws', 'pbi')): J.append((f'abl_{case}_{v}_{me}_s{sd}', ('abl', case, v, me, sd)))
    return J
def do(a):
    t = time.time(); L.SLS_CAL, L.N_CRIT, C.linearise, L.SLS_TARGET = CAL, NC, LIN, TG
    if a[0] == 'time': _, case, sd = a; sp = K.space(case); fr, n = nsga_time(sp, sd, NTIME[case]); return dict(front=[C.strip(r) for r in fr], hv=C.hv_exact([r['Fn'] for r in fr]), n_eval=n, time=time.time()-t)
    if a[0] == 'seeded': _, case, sc, sd = a; sp = K.space(case, sc); log = nsga_seeded(sp, sd)
    else:
        _, case, v, me, sd = a; sp = K.space(case); log = []
        if v == 'nosls': L.N_CRIT = 0
        if v.startswith('target'): L.SLS_TARGET = float(v[6:])
        if v == 'nocal': L.SLS_CAL = (1.0, 1.0)
        if v == 'nogate':
            def lin(*q): x = LIN(*q); return (x[0], x[1]*0) + x[2:]
            C.linearise = lin
        try:
            for lam in K.W: C.qubo_run(sp, lam, me, seed=sd, log=log, **VAR[v])
        finally: L.SLS_CAL, L.N_CRIT, C.linearise, L.SLS_TARGET = CAL, NC, LIN, TG
    fr = L.front(log)
    return dict(front=[C.strip(r) for r in fr], hv=C.hv_exact([r['Fn'] for r in fr]), n_eval=len(log), n_feas=int(sum(bool(r['feas']) for r in log)), time=time.time()-t, umax=sp.umax, evals=[[''.join(K.S36[i] for i in r['idx'])] + [float('%.6g' % r[k]) for k in ('ec', 'ee', 'vw', 'util', 'umax')] + [int(r['feas'])] for r in log])
def one(j):
    n, a = j; fn = f'{K.OUT}/{n}.json'
    try: d = do(a)
    except Exception as e: return f'ERROR {n}: {e!r}'
    json.dump(d, open(fn + '.tmp', 'w'), separators=(',', ':')); os.replace(fn + '.tmp', fn); return f'{n} hv {d["hv"]:.4f} {d["time"]:.1f} s'
def run_all(workers=1, pre=''):
    os.makedirs(K.OUT, exist_ok=True); todo = [j for j in make_jobs() if j[0].startswith(pre) and not os.path.exists(f'{K.OUT}/{j[0]}.json')]; print(len(todo), 'runs to do', flush=True); t = time.time(); bad = 0
    with mp.Pool(workers) as p:
        for i, s in enumerate(p.imap_unordered(one, todo), 1):
            bad += s.startswith('ERROR')
            if i <= 5 or i % 50 == 0 or s.startswith('ERROR'): print(f'[{i}/{len(todo)}, {time.time()-t:.0f} s]', s, flush=True)
    print('extras finished, errors:', bad, flush=True); return bad
if __name__ == '__main__':
    a = sys.argv[1:]; w = 1
    if '--workers' in a: i = a.index('--workers'); w = int(a[i+1]); del a[i:i+2]
    sys.exit(1 if run_all(w, a[0] if a else '') else 0)
