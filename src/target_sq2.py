# Copyright (c) 2026 Nitipong Praphaphankul. MIT License (see LICENSE).
"""Exact minimum carbon of the 2 x 2 frame when the deflection limit is multiplied by 1, 0.95, 0.90 and 0.85: designs are analysed in order
of carbon until every limit has its first admissible design. Writes data/target_sq2.json (about 150 s)"""
import os, json, numpy as np, campaign as K
sp = K.space('sq2'); C = sp.c_ec[None, :]*sp.GL[:, None]; tot = C[0]
for k in range(1, sp.ng): tot = tot[..., None] + C[k]
ix = np.argwhere(tot < 420); v = tot[tuple(ix.T)]; out = {}
for n, i in enumerate(np.argsort(v, kind='stable'), 1):
    r = sp.raw(ix[i], early=True)
    if r['util'] <= 1:
        for t in (1., .95, .9, .85):
            if str(t) not in out and r['umax'] <= t*sp.umax: out[str(t)] = dict(ec=float(v[i]), design=[sp.cat[c]['label'] for c in ix[i]], umax_mm=r['umax']*1e3, n=n); print(t, out[str(t)], flush=True)
    if len(out) == 4: break
json.dump(out, open(os.path.join(K.OUT, '..', 'target_sq2.json'), 'w'), indent=1)
