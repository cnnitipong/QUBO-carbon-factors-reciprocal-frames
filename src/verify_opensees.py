# Copyright (c) 2026 Nitipong Praphaphankul. MIT License (see LICENSE).
# Part of QUBO-carbon-factors-reciprocal-frames: https://github.com/cnnitipong/QUBO-carbon-factors-reciprocal-frames
"""Independent verification of the in-house 3-D frame solver (frame3d.py) against OpenSees (OpenSeesPy).
Every reported design of the five frames is rebuilt in OpenSees with elasticBeamColumn elements, the same local
axes (vecxz from the frame3d transformation), supports and nodal loads; displacements, reactions, end forces,
virtual work, ULS utilisation and final deflection are compared. A corotational analysis at the factored load
checks the first-order assumption."""
import os, sys, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import openseespy.opensees as ops
import mo2_lib as L
from frame3d import transformation_matrix
ROOT = os.path.dirname(HERE)

def designs(cat):
    """three designs per frame: the lightest uniform design that passes both limits, and the lowest-carbon and stiffest designs of the pooled fronts"""
    S = json.load(open(os.path.join(ROOT, 'data', 'summary.json')))['main']; out = []
    for case in ('fan', 'sq2', 'sq5', 'hex', 'dome'):
        import campaign as K
        P = S[f'{case}_base']['ws']['pool'] + S[f'{case}_base']['pbi']['pool']; sp = K.space(case)
        for lab, idx in (('uniform', [sp.init]*sp.ng), ('lowest carbon', min(P, key=lambda d: d['ec'])['idx']), ('stiffest', min(P, key=lambda d: d['vw'])['idx'])): out.append((case, lab, [cat[i]['label'] for i in idx]))
    return out

def run_ops(frm, geom='Linear', factor=1.0, nsteps=1):
    ops.wipe(); ops.model('basic', '-ndm', 3, '-ndf', 6)
    for i, (x, y, z) in enumerate(frm.nodes): ops.node(i + 1, x, y, z)
    fixed = {}
    for (ni, d) in frm.fixed: fixed.setdefault(ni, [0]*6)[d] = 1
    for ni, f in fixed.items(): ops.fix(ni + 1, *f)
    for e, el in enumerate(frm.elements):
        T, _ = transformation_matrix(frm.nodes[el['i']], frm.nodes[el['j']], el.get('ref_vec'))
        ops.geomTransf(geom, e + 1, *T[2, :3])      # local z axis of frame3d gives the x-z plane
        ops.element('elasticBeamColumn', e + 1, el['i'] + 1, el['j'] + 1, el['A'], el['E'], el['G'], el['J'], el['Iy'], el['Iz'], e + 1)
    nn, ne = len(frm.nodes), len(frm.elements)
    if frm.rot_springs: ops.uniaxialMaterial('Elastic', 1, frm.rot_springs[0][2])
    for k, (ni, ax, ks) in enumerate(frm.rot_springs):   # fork support: rotational spring about the member axis to a fixed coincident node
        ops.node(nn + k + 1, *frm.nodes[ni]); ops.fix(nn + k + 1, 1, 1, 1, 1, 1, 1); y = np.cross([0, 0, 1], ax)
        ops.element('zeroLength', ne + k + 1, nn + k + 1, ni + 1, '-mat', 1, '-dir', 4, '-orient', *map(float, ax), *map(float, y))
    ops.timeSeries('Linear', 1); ops.pattern('Plain', 1, 1)
    for ni, v in frm.loads.items(): ops.load(ni + 1, *(factor*np.asarray(v)))
    ops.constraints('Plain'); ops.numberer('RCM'); ops.system('UmfPack')
    if geom == 'Linear': ops.test('NormDispIncr', 1e-12, 10); ops.algorithm('Linear')
    else: ops.test('NormDispIncr', 1e-10, 50); ops.algorithm('Newton')
    ops.integrator('LoadControl', 1.0/nsteps); ops.analysis('Static')
    assert ops.analyze(nsteps) == 0
    U = np.array([ops.nodeDisp(i + 1) for i in range(len(frm.nodes))]).ravel()
    ops.reactions(); R = np.array([ops.nodeReaction(i + 1) for i in range(len(frm.nodes))]).ravel()
    Fe = np.array([ops.eleResponse(e + 1, 'localForce') for e in range(len(frm.elements))])
    return U, R, Fe

def compare(case, lab, secs, cat, ix):
    m, load, span = L.model(case); idx = [ix[s] for s in secs]; GL = L.group_len(m, L.lengths(m))
    r = L.evaluate(m, cat, idx, load, GL); frm = r['frm']
    U, R, Fe = run_ops(frm)
    n = len(m.nodes); u3 = U.reshape(n, 6)[:, :3]; v3 = frm.U.reshape(n, 6)[:, :3]
    Fd = np.array([frm.element_end_forces_local(e) for e in range(len(frm.elements))])
    # ULS utilisation from the OpenSees end forces (same local axes and sign convention as frame3d)
    P = np.asarray(m.nodes); util = 0.0
    for e, el in enumerate(m.elements):
        if el['kind'] == 'link': continue
        util = max(util, L.util_elem(cat[idx[el['group']]], Fe[e], np.linalg.norm(P[el['j']] - P[el['i']]))[0])
    Fv = frm.load_vector(); vw = float(Fv @ U)
    # final deflection with creep
    f2 = r['frm_sls']; U2, _, _ = run_ops(f2); umax2 = float(np.linalg.norm(U2.reshape(n, 6)[:, :3], axis=1).max())
    # geometric nonlinearity: corotational at the factored load gamma_F = 1.5, against linear x 1.5
    Uc, _, _ = run_ops(frm, geom='Corotational', factor=L.GAMMA_F, nsteps=10)
    jn = int(np.argmax(np.linalg.norm(v3, axis=1)))
    amp = float(np.linalg.norm(Uc.reshape(n, 6)[jn, :3])/(L.GAMMA_F*np.linalg.norm(v3[jn])))
    sc = lambda a: float(np.abs(a).max())
    rel = lambda a, b: float(np.abs(a - b).max()/max(np.abs(b).max(), 1e-30))
    fmask = np.abs(Fd).max(0) > 0
    return dict(case=case, design=lab, n_nodes=n, n_elem=len(frm.elements), n_dof=6*n,
                umax_f3d=float(np.linalg.norm(v3, axis=1).max()), umax_ops=float(np.linalg.norm(u3, axis=1).max()),
                err_u=rel(u3, v3), err_rot=rel(U.reshape(n, 6)[:, 3:], frm.U.reshape(n, 6)[:, 3:]),
                err_R=rel(R, frm.R), sumRz_ops=float(R.reshape(n, 6)[:, 2].sum()), sumFz=float(Fv.reshape(n, 6)[:, 2].sum()),
                err_force=rel(Fe, Fd),
                vw_f3d=float(frm.compliance()), vw_ops=vw, util_f3d=float(r['util']), util_ops=float(util),
                ufin_f3d=float(r['umax']), ufin_ops=umax2, limit=span/250, amp_corot=amp,
                U_ops=U.tolist(), U_f3d=frm.U.tolist())

if __name__ == '__main__':
    cat = L.catalogue(); ix = {c['label']: i for i, c in enumerate(cat)}
    out = []
    for case, lab, secs in designs(cat):
        c = compare(case, lab, secs, cat, ix); out.append(c)
        print(f"{case:5s}{lab:14s} dof {c['n_dof']:5d}  umax {1e3*c['umax_f3d']:7.3f}/{1e3*c['umax_ops']:7.3f} mm  err u {c['err_u']:.1e} rot {c['err_rot']:.1e} R {c['err_R']:.1e} F {c['err_force']:.1e}"
              f"  VW {c['vw_f3d']:8.2f}/{c['vw_ops']:8.2f}  util {c['util_f3d']:.3f}/{c['util_ops']:.3f}  ufin {1e3*c['ufin_f3d']:.2f}/{1e3*c['ufin_ops']:.2f}  amp {c['amp_corot']:.4f}  sumR {c['sumRz_ops']+c['sumFz']:.1e}")
    json.dump(out, open(os.path.join(ROOT, 'verification', 'opensees_check.json'), 'w'))
