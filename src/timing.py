# Copyright (c) 2026 Nitipong Praphaphankul. MIT License (see LICENSE).
"""Computing time on one free core: QUBO sweeps, 165 frame analyses and the NSGA-II runs of the equal-time study. Writes data/timing.json. Run it with nothing else running."""
import os, json, time, platform, numpy as np, campaign as K, extras as X
if __name__ == '__main__':
    J = dict(K.make_jobs()); out = dict(machine=platform.platform(), frames={})
    for c in ('sq5', 'hex', 'dome'):
        sp = K.space(c); x = np.random.default_rng(0).integers(0, sp.ns, (K.BUD*3, sp.ng)); t = time.time(); [sp.eval(i) for i in x]; o = out['frames'][c] = dict(analyses165=(time.time()-t)/3)
        for m in ('ws', 'pbi'): o[m] = K.do(J[f'main_{c}_base_{m}_s0'])['time']
        d = X.do(('time', c, 0)); o['nsga'] = d['time']; o['nsga_n'] = d['n_eval']; print(c, o, flush=True)
    json.dump(out, open(os.path.join(K.OUT, '..', 'timing.json'), 'w'), indent=1)
