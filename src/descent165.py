# Copyright (c) 2026 Nitipong Praphaphankul. MIT License (see LICENSE).
"""Lowest carbon that a plain descent on carbon reaches with the budget of one sweep: from the lightest admissible uniform design, one group at a
time takes a lighter option and the first admissible design is accepted. Two orders of trial: largest saving first (any lighter option) and small
steps (one or two places lighter). Writes data/descent165.json"""
import os, json, numpy as np, campaign as K
def descend(sp, step, budget=K.BUD):
    od = [int(i) for i in np.argsort(sp.c_ec, kind='stable')]; pos = {c: i for i, c in enumerate(od)}; carb = lambda x: float(sp.c_ec[list(x)] @ sp.GL); cur = (sp.init,)*sp.ng; seen = set(); n = 0
    while True:
        mv = [cur[:k]+(od[p],)+cur[k+1:] for k in range(sp.ng) for p in range(0 if step is None else max(pos[cur[k]]-step, 0), pos[cur[k]])]; new = None
        for z in sorted((z for z in mv if z not in seen), key=carb):
            if n >= budget: break
            n += 1; seen.add(z); r = sp.raw(z, early=True)
            if r['util'] <= 1 and r['umax'] <= sp.umax: new = z; break
        if new is None: return carb(cur), n, list(cur)
        cur = new
if __name__ == '__main__':
    out = {}
    for c in ('fan', 'sq2', 'sq5', 'hex', 'dome'):
        sp = K.space(c); out[c] = {k: dict(zip(('ec', 'n', 'idx'), descend(sp, s))) for k, s in (('largest', None), ('small', 2))}; out[c]['start'] = float(sp.c_ec[sp.init]*sp.GL.sum()); print(c, 'start %.0f' % out[c]['start'], {k: (round(v['ec']), v['n']) for k, v in out[c].items() if k != 'start'})
    json.dump(out, open(os.path.join(K.OUT, '..', 'descent165.json'), 'w'), indent=1)
