# Copyright (c) 2026 Nitipong Praphaphankul. MIT License (see LICENSE).
"""Statistics of all runs: hypervolume against the exact or reference fronts, admissible shares, minimum carbon and side studies. Writes data/summary.json"""
import json, glob, os, numpy as np
import mo2_lib as L, fastcore as C, campaign as K, extras as X
D0 = os.path.join(K.OUT, '..'); R = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(K.OUT + '/*.json')}
S36 = {c: i for i, c in enumerate(K.S36)}; CAT = L.catalogue(); GLU = np.array([c['mat'].startswith('glulam') for c in CAT]); LOT = np.array(['lot' in c for c in L.catalogue(stock=4)]); METH = ('ws', 'pbi', 'nsga2', 'seeded', 'rand')
grp = lambda pre, n=K.SEEDS: [R[f'{pre}_s{s}'] for s in range(n) if f'{pre}_s{s}' in R]
pool = lambda rows: L.pool([dict(r) for r in rows])
def stats(v): v = np.array([x for x in v if x is not None], float); return dict(n=len(v), mean=v.mean(), sd=v.std(ddof=1) if len(v) > 1 else 0., min=v.min(), median=float(np.median(v)), max=v.max()) if len(v) else None
minc = lambda d: min((r['ec'] for r in d['front']), default=None)
feas = lambda D: 100*sum(d['n_feas'] for d in D)/sum(d['n_eval'] for d in D)
def glu(case, idx): GL = K.space(case).GL; return float((GL*GLU[list(idx)]).sum()/GL.sum())   # share of the member length in glulam
def igd(F, G): return float(np.mean([np.sqrt(((F-g)**2).sum(1)).min() for g in G])) if len(F) else None
out = dict(n_runs=len(R), main={}, reuse={}, types={}, ablation={}, mincarbon={os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(os.path.join(D0, 'min_carbon', '*.json'))}); EX = {}
if 'exact' in R:
    E = R['exact']; V = np.array([r[1:] for r in E['rows']], float); ok = (V[:, 3] <= 1) & (V[:, 4] <= E['umax']); lo, hi = np.array(E['lo']), np.array(E['hi']); F = (V[:, :3]-lo)/(hi-lo); ix = np.where(ok)[0]
    from enumerate_sq2 import front
    k = ix[front(F[ix])]; k2 = ix[front(F[ix][:, [0, 2]])]; EX['fan_base'] = dict(F=F[k], hv=C.hv_exact(F[k]), idx=[[S36[c] for c in E['rows'][i][0]] for i in k], raw=V[k])
    out['fan'] = dict(n=len(V), n_uls=int((V[:, 3] <= 1).sum()), n_sls=int((V[:, 4] <= E['umax']).sum()), n_ok=int(ok.sum()), n_front=len(k), n_front2=len(k2), hv=EX['fan_base']['hv'], glulam=[glu('fan', i) for i in EX['fan_base']['idx']], min_ec=float(V[k, 0].min()), front=[[E['rows'][i][0]]+V[i].tolist() for i in k])
f3 = os.path.join(D0, 'exact_sq2.json')
if os.path.exists(f3):
    E = json.load(open(f3)); out['sq2'] = {k: E[k] for k in ('n', 'n_uls', 'n_ok')}; out['sq2']['studies'] = {}
    for s in E['studies']:
        sp = K.space('sq2', s['scenario'], None if s['kdef'] == .6 else s['kdef'], s['beta']); F = np.array(s['F']); g = [glu('sq2', i) for i in s['idx']]; o = np.argsort(F[:, 0]); key = f"{s['scenario']}_k{s['kdef']}_b{s['beta']:g}"
        out['sq2']['studies'][key] = {k: s[k] for k in ('hv', 'n_front', 'min_ec', 'min_design', 'min_util', 'min_umax_mm')} | dict(glulam_mean=float(np.mean(g)), glulam_min=min(g), n_allglulam=int(sum(x > .999 for x in g)), n_allsteel=int(sum(x < .001 for x in g)), types=len(set(s['min_design'])))
        if s['kdef'] == .6 and s['beta'] == 0: EX[f"sq2_{s['scenario']}"] = dict(F=(F-sp.lo)/sp.scale, hv=s['hv'], idx=s['idx'], raw=F)
def searched(case):
    """admissible end designs of the exchange searches for this frame under the reference scenario, evaluated with the reference model"""
    sp = K.space(case); lab = {c['label']: i for i, c in enumerate(sp.cat)}; o = []
    for n, d in out['mincarbon'].items():
        if n.split('_')[0] == case and all(l in lab for l in d['design']):
            r = sp.eval([lab[l] for l in d['design']])
            if r['feas']: o.append(C.strip(r))
    return o
for case, sc in K.MAIN:
    key = f'{case}_{sc}'; o = out['main'][key] = {}; G = {m: grp(f'main_{key}_{m}') for m in METH if m != 'seeded'}; G['seeded'] = grp(f'seeded_{key}'); lg = grp(f'long_{key}', 3); eq = grp(f'time{X.NTIME[case]//1000}_{key}', 10) if case in X.NTIME else []
    ref = pool(sum((d['front'] for D in list(G.values())+[lg, eq] for d in D), []) + (searched(case) if sc == 'base' else []))
    if not ref: continue
    if key in EX: hr = EX[key]['hv']; FR = EX[key]['F']; refset = {tuple(i) for i in EX[key]['idx']}; raw = EX[key]['raw']; idr = EX[key]['idx']
    else: FR = np.array([r['Fn'] for r in ref]); hr = C.hv_exact(FR); refset = {tuple(r['idx']) for r in ref}; raw = np.array([[r['ec'], r['ee'], r['vw']] for r in ref]); idr = [r['idx'] for r in ref]
    o['ref'] = dict(exact=key in EX, hv=hr, n=len(FR), long=[100*d['hv']/hr for d in lg], eqtime=[100*d['hv']/hr for d in eq], eqmin=[minc(d) for d in eq], min_ec=float(raw[:, 0].min()), front=sorted([*map(float, a[:3]), glu(case, i)] for a, i in zip(raw, idr)), steel_groups=[[k+1 for k, c in enumerate(i) if GLU[c] < .5] for i in idr], glulam=float(np.mean([glu(case, i) for i in idr])))
    for m, D in G.items():
        if not D: continue
        P = pool(sum((d['front'] for d in D), []))
        o[m] = dict(rel=stats([100*d['hv']/hr for d in D]), hvs=[100*d['hv']/hr for d in D], hv=stats([d['hv'] for d in D]), igd=stats([igd(np.array([r['Fn'] for r in d['front']]), FR) for d in D]), feas=feas(D), feas_seed=stats([100*d['n_feas']/d['n_eval'] for d in D]), n_eval=stats([d['n_eval'] for d in D]), min_ec=stats([minc(d) for d in D]), none=sum(not d['front'] for d in D), n_pool=len(P), time=float(np.median([d['time'] for d in D])),
                    glulam=float(np.mean([glu(case, r['idx']) for r in P])) if P else None, util=float(np.mean([r['util'] for r in P])) if P else None, in_ref=sum(tuple(r['idx']) in refset for r in P), pool=[dict(idx=r['idx'], ec=r['ec'], ee=r['ee'], vw=r['vw'], util=r['util'], umax=r['umax']) for r in sorted(P, key=lambda r: r['ec'])])
    sp = K.space(case, sc); UN = [C.strip(sp.eval([c]*sp.ng)) for c in sp.uniform_ok]   # admissible uniform designs, known to the QUBO search from its normalisation
    for m in ('ws', 'pbi'):
        if m in o: o[m]['rel_u'] = stats([100*C.hv_exact(np.array([r['Fn'] for r in d['front']+UN]))/hr for d in G[m]])
    for b in ('nsga2', 'seeded'):
        if b in o and 'ws' in o and 'pbi' in o: q = np.array(o[b]['hvs']); o['vs_'+b] = {m: dict(gain=o[m]['rel']['mean']-o[b]['rel']['mean'], separated=bool(min(o[m]['hvs']) > q.max()), A12=float(np.mean([(x > y) + .5*(x == y) for x in o[m]['hvs'] for y in q]))) for m in ('ws', 'pbi')}
for n in ('re010c', 're033c', 're010u'):
    out['reuse'][n] = {}
    for m in ('ws', 'pbi'):
        D = grp(f'reuse_sq5_{n}_{m}')
        if D: P = pool(sum((d['front'] for d in D), [])); v = np.concatenate([d['viol'] for d in D]); out['reuse'][n][m] = dict(min_ec=stats([minc(d) for d in D]), none=sum(not d['front'] for d in D), feas=feas(D), viol_share=100*float((v > 0).mean()), dup=float(v.mean()), n_all=len(v), n_pool=len(P), lots=[int(LOT[r['idx']].sum()) for r in P], front=[[r['ec'], r['ee'], r['vw']] for r in sorted(P, key=lambda r: r['ec'])])
nt = lambda e: len(set(e[0]))
for t in ('0', '0.01', '0.02', '0.05', '0.1', '0.2'):
    D = grp('main_sq5_base_pbi', 10) if t == '0' else grp(f'types_sq5_t{t}_pbi', 10)
    if D: out['types'][t] = dict(front_types=stats([len(set(r['idx'])) for d in D for r in d['front']]), min_ec=stats([minc(d) for d in D]), hv=stats([d['hv'] for d in D]), feas=feas(D), best={str(q): stats([min((e[1] for e in d['evals'] if e[6] and nt(e) <= q), default=None) for d in D]) for q in range(1, 9)})
for case in ('sq2', 'sq5'):
    if 'ref' not in out['main'].get(f'{case}_base', {}): continue
    hr = out['main'][f'{case}_base']['ref']['hv']
    for v in ('full',) + tuple(X.VAR):
        for m in ('ws', 'pbi'):
            D = grp(f'main_{case}_base_{m}', 10) if v == 'full' else grp(f'abl_{case}_{v}_{m}', 10)
            if D: out['ablation'][f'{case}_{v}_{m}'] = dict(rel=stats([100*d['hv']/hr for d in D]), feas=feas(D), min_ec=stats([minc(d) for d in D]), n_eval=stats([d['n_eval'] for d in D]))
json.dump(out, open(os.path.join(D0, 'summary.json'), 'w'), indent=1, default=float)
if __name__ == '__main__':
    s = lambda q, k=('mean', 'sd', 'min', 'max'), f='%.1f': q and '/'.join(f % q[x] for x in k); print(len(R), 'runs')
    print('fan', {k: v for k, v in out.get('fan', {}).items() if k not in ('front', 'glulam')}); 
    if 'sq2' in out:
        print('sq2', {k: v for k, v in out['sq2'].items() if k != 'studies'})
        for k, v in out['sq2']['studies'].items(): print('  ', k, {a: round(b, 3) if isinstance(b, float) else b for a, b in v.items()})
    for k, o in out['main'].items():
        if 'ref' not in o: continue
        print(k, 'EXACT' if o['ref']['exact'] else 'ref', round(o['ref']['hv'], 4), 'n', o['ref']['n'], 'long', [round(x, 1) for x in o['ref']['long']], 'minC %.0f' % o['ref']['min_ec'], 'glulam %.2f' % o['ref']['glulam'])
        for m in METH:
            if m in o: q = o[m]; print('  ', m, q['rel']['n'], 'rel', s(q['rel']), 'igd', s(q['igd'], ('mean',), '%.3f'), 'feas %.1f' % q['feas'], 'minC', s(q['min_ec'], ('median', 'min', 'max'), '%.0f'), 'pool', q['n_pool'], 'inref', q['in_ref'], 'none', q['none'], 'n %.0f' % q['n_eval']['mean'], 't %.0f' % q['time'], {b: {a: round(c, 2) for a, c in o['vs_'+b][m].items()} for b in ('nsga2', 'seeded') if 'vs_'+b in o and m in o['vs_'+b]})
    for k, o in out['reuse'].items(): print(k, {m: (s(q['min_ec'], ('median', 'min', 'max'), '%.0f'), 'feas %.0f viol %.1f dup %.2f none %d' % (q['feas'], q['viol_share'], q['dup'], q['none']), np.bincount(q['lots']).tolist() if q['lots'] else None) for m, q in o.items()})
    for t, o in out['types'].items(): print('types', t, s(o['front_types'], ('mean', 'min', 'max')), {x: s(v, ('median', 'min'), '%.0f') for x, v in o['best'].items()}, 'hv', s(o['hv'], ('mean',), '%.3f'))
    for k, o in out['ablation'].items(): print('abl', k, s(o['rel'], ('mean', 'sd')), 'feas %.0f' % o['feas'], 'minC', s(o['min_ec'], ('median', 'min'), '%.0f'), 'n %.0f' % o['n_eval']['mean'])
    for k, v in sorted(out['mincarbon'].items()): print(k, round(v['ec'], 1), sorted(round(x) for x in v['end']), [x.replace('GL ', 'G').replace('CHS ', 'S') for x in v['design']], round(v['umax_mm'], 2), round(v['util'], 3))
