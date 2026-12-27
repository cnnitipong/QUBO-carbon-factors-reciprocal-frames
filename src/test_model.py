# Copyright (c) 2026 Nitipong Praphaphankul. MIT License (see LICENSE).
"""Checks of the frame models: every group holds whole members only, no group is empty, a rotated frame responds identically, equilibrium,
and a horizontal glulam beam bends about its strong axis."""
import numpy as np, mo2_lib as L
from frame3d import Frame3D
ok = True; cat = L.catalogue()
for c in ('fan', 'sq2', 'sq5', 'hex', 'dome'):
    m, load, span = L.model(c); M = L.members(m); n = 4 if c in ('fan', 'sq2', 'sq5') else 6; GL = L.group_len(m, L.lengths(m)); P = np.asarray(m.nodes); ctr = np.r_[P[list(m.support_idx)].mean(0)[:2], 0]
    whole = all(len({m.elements[e]['group'] for e in v}) == 1 for v in M.values()); per = np.bincount([m.elements[v[0]]['group'] for v in M.values()], minlength=m.n_groups)
    r = L.evaluate(m, cat, [9]*m.n_groups, load, GL); U = r['frm_sls'].U.reshape(-1, 6)[:, :3]; a = 2*np.pi/n; R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]); Q = (P-ctr) @ R.T + ctr
    j = np.array([np.linalg.norm(P-q, axis=1).argmin() for q in Q]); gap = np.linalg.norm(P[j]-Q, axis=1).max(); sym = np.abs(U[j] - U @ R.T).max()/np.abs(U).max(); Rz = r['frm'].R.reshape(-1, 6)[list(m.support_idx), 2].sum(); F = r['frm'].load_vector().reshape(-1, 6)[:, 2].sum()
    good = whole and per.min() > 0 and gap < 1e-6 and sym < 1e-6 and abs(Rz/F+1) < 1e-8; ok &= good
    print(c, 'groups', m.n_groups, 'members', len(M), per.tolist(), 'nodes', len(P), 'elements', sum(map(len, M.values())), 'links', sum(e['kind'] == 'link' for e in m.elements), 'supports', len(m.support_idx), 'loads', len(m.load_idx), 'A %.1f P %.0f' % (m.A_plan, -load), 'rotation error %.0e %.0e' % (gap, sym), 'equilibrium %.0e' % abs(Rz/F+1), 'OK' if good else 'FAILED')
s = next(c for c in cat if c['label'].startswith('GL')); f = Frame3D(); [f.add_node(x, 0, 0) for x in (0., 1., 2.)]; [f.add_element(i, i+1, s['E'], s['G'], s['A'], s['Iy'], s['Iz'], s['J']) for i in (0, 1)]; f.fix(0, (0, 1, 2, 3)); f.fix(2, (1, 2)); f.add_load(1, fz=-1000.); f.solve()
b, h = .08, .16; d = 1000*8/(48*s['E']*b*h**3/12); e = abs(-f.U[8]/d-1); ok &= e < 1e-8; print('strong-axis bending, relative error %.0e' % e); print('ALL OK' if ok else 'FAILED')
