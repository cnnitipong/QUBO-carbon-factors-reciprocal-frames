# Copyright (c) 2026 Nitipong Praphaphankul. MIT License (see LICENSE).
"""fastcore against the reference implementation mo2_lib: response quantities of random designs, and the designs visited by whole QUBO runs."""
import sys, time, numpy as np, mo2_lib as L, fastcore as C
def check(case, n_iters=3):
    m, load, span = L.model(case); cat = L.catalogue(); GL = L.group_len(m, L.lengths(m)); sp = C.Space(case, cat); rng = np.random.default_rng(1); err = 0
    for _ in range(5):
        x = [int(i) for i in rng.integers(0, 16, m.n_groups)]; a = L.evaluate(m, cat, x, load, GL); b = sp.raw(x); err = max([err] + [abs(b[k]/a[k]-1) for k in ('ec', 'ee', 'vw', 'util', 'umax', 'umax0', 'ecsd')])
    old = L.Space(m, cat, load, GL, umax=span/250); same = []
    for lam, scal, seed in (((.5, .25, .25), 'pbi', 0), ((.2, .2, .6), 'ws', 1)):
        t = time.time(); a = [r['idx'] for r in L.qubo_run(old, lam, scal, n_iters=n_iters, seed=seed)]; t1 = time.time(); b = [r['idx'] for r in C.qubo_run(sp, lam, scal, n_iters=n_iters, seed=seed)]; t2 = time.time(); same.append(a == b)
    print(case, 'largest relative difference %.1e' % err, 'same designs visited:', same, 'reference %.1f s, fast %.1f s' % (t1-t, t2-t1), flush=True); return err < 1e-8 and all(same)
if __name__ == '__main__': ok = [check(c) for c in (sys.argv[1:] or ['fan', 'sq2', 'sq5'])]; print('ALL OK' if all(ok) else 'FAILED')
