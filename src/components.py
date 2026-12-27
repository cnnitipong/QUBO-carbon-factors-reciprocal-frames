# Copyright (c) 2026 Nitipong Praphaphankul. MIT License (see LICENSE).
"""Bending, axial, shear and torsion parts of the utilisation, by member group, for the lowest-carbon designs. Writes data/components.json"""
import os, json, numpy as np, campaign as K, mo2_lib as L
D = os.path.join(K.OUT, '..'); mc = json.load(open(os.path.join(D, 'summary.json')))['mincarbon']; out = {}
for case, n in (('sq2', 'sq2_k0.6'), ('sq5', 'sq5'), ('hex', 'hex'), ('dome', 'dome')):
    sp = K.space(case); x = mc[n]['idx']; f = sp.raw(x)['_'][1]; e = np.array(x)[sp.g]; a = np.abs(f); g = L.GAMMA_F; c = lambda k: getattr(sp, 'c_'+k)[e]; E = sp.m.elements; sup = set(sp.m.support_idx)
    part = dict(axial=g*np.maximum(a[:, 0], a[:, 6])/c('A')/c('fd'), bending=g*(np.maximum(a[:, 4], a[:, 10])*c('cy')/c('Iy')+np.maximum(a[:, 5], a[:, 11])*c('cz')/c('Iz'))/c('fd'),
                shear=g*c('kv')*np.maximum(np.hypot(f[:, 1], f[:, 2]), np.hypot(f[:, 7], f[:, 8]))/c('A')/c('fv'), torsion=g*np.maximum(a[:, 3], a[:, 9])/c('Wt')/c('fv'))
    held = {int(sp.g[i]) for i, k in enumerate(sp.mem) if E[k]['i'] in sup or E[k]['j'] in sup}; eaf = mc[f'{case}_eaf']['design']
    out[case] = [dict(group=q+1, design=sp.cat[x[q]]['label'], design_eaf=eaf[q], supported=q in held, **{k: float(v[sp.g == q].max()) for k, v in part.items()}) for q in range(sp.ng)]
json.dump(out, open(os.path.join(D, 'components.json'), 'w'), indent=1)
