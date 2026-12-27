# Copyright (c) 2026 Nitipong Praphaphankul. MIT License (see LICENSE).
"""Effect of the modelling assumptions on three designs of every frame (uniform start, lowest carbon, stiffest): utilisation and final deflection
relative to the reference model. Writes data/sensitivity.json"""
import os, json, numpy as np, mo2_lib as L, nexorade, campaign as K
from reciprocal_geom import fan_unit
D = os.path.join(K.OUT, '..'); cat = L.catalogue(); REF = dict(L.LINK_SECTION)
GEO = dict(fan=lambda e: fan_unit(4, 2.0, .25, single_group=False, ecc_ratio=e*.06/.07), sq2=lambda e: nexorade.square(2, 3.75, .25, e), sq5=lambda e: nexorade.square(5, 1.8, .25, e), hex=lambda e: nexorade.hexagonal(3, 2., .25, e), dome=lambda e: nexorade.dome(ecc_ratio=e))
def run(case, idx, ecc=None, link=1., fork=True, half=False, whole=False):
    m, P, span = L.model(case)
    if ecc:
        m = GEO[case](ecc)
        if L.SYM[case] > 1: L.regroup(m, L.SYM[case])
        m.meta['fix_torsion_at_supports'] = False; m.forks = L.forks(m)
    keep = m.forks, dict(L.LINK_SECTION)
    if not fork: m.forks = []
    L.LINK_SECTION.update({k: REF[k]*link for k in ('A', 'Iy', 'Iz', 'J')})
    try:
        X = np.asarray(m.nodes); c = X[list(m.support_idx)].mean(0); full = L.build(m, cat, idx, P); fin = L.build(m, cat, idx, P, creep=True)
        if half:   # variable half of the load on one half of the plan only
            for f in (full, fin): [f.add_load(n, fz=-.5*P) for n in m.load_idx if X[n, 0] < c[0]]
        full.solve(check_cond=False); fin.solve(check_cond=False); Le = L.lengths(m); M = L.members(m); Lm = {e: sum(Le[q] for q in v) for v in M.values() for e in v}
        return max(L.util_elem(cat[idx[e['group']]], full.element_end_forces_local(i), Lm[i] if whole else Le[i])[0] for i, e in enumerate(m.elements) if e['kind'] != 'link'), fin.max_abs_disp()*1e3
    finally: m.forks = keep[0]; L.LINK_SECTION.update(keep[1])
VAR = {'ecc_half': dict(ecc=.035), 'ecc_small': dict(ecc=.01), 'link_soft': dict(link=.1), 'link_stiff': dict(link=10.), 'free_torsion': dict(fork=False), 'half_load': dict(half=True), 'whole_member': dict(whole=True)}
if __name__ == '__main__':
    S = json.load(open(os.path.join(D, 'summary.json')))['main']; out = []
    for case in ('fan', 'sq2', 'sq5', 'hex', 'dome'):
        P = S[f'{case}_base']['ws']['pool'] + S[f'{case}_base']['pbi']['pool']; sp = K.space(case)
        for lab, idx in (('uniform', [sp.init]*sp.ng), ('lowest carbon', min(P, key=lambda d: d['ec'])['idx']), ('stiffest', min(P, key=lambda d: d['vw'])['idx'])):
            u, d = run(case, idx); r = dict(case=case, design=lab, util=u, defl=d, limit=1e3*sp.umax, var={})
            for v, kw in VAR.items():
                try: a, b = run(case, idx, **kw); r['var'][v] = [a, b]
                except Exception as e: r['var'][v] = None; print(case, v, repr(e)[:80])
            out.append(r); print(case, lab, 'U %.3f u %.2f of %.0f |' % (u, d, 1e3*sp.umax), {k: v and '%.2f %.2f' % (v[0]/u, v[1]/d) for k, v in r['var'].items()}, flush=True)
    json.dump(out, open(os.path.join(D, 'sensitivity.json'), 'w'), indent=1)
