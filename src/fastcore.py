# Copyright (c) 2026 Nitipong Praphaphankul. MIT License (see LICENSE).
"""Vectorised evaluation and QUBO sizing loop. Same model, surrogates, penalties, annealing schedule and random numbers as
mo2_lib (the readable reference implementation); test_fastcore.py compares the two. The only change of rule is that nodes whose
deflections tie by symmetry are ranked by node number, so that round-off cannot change the search path."""
import ctypes, numpy as np
import mo2_lib as L
from frame3d import transformation_matrix, local_stiffness
TIE_BREAK = True
def sa_solve(Q, n_reads=25, n_sweeps=120, Tf=1e-3, seed=0):
    """qubo.sa_solve with the local fields updated incrementally instead of recomputed; same random stream and acceptance rule"""
    n = len(Q); rng = np.random.default_rng(seed); X = rng.integers(0, 2, size=(n_reads, n)).astype(float).T.copy(); H = Q @ X; q = np.diag(Q).copy(); T0 = max(np.abs(Q).sum(1).max(), 1e-6)
    for T in T0*(Tf/T0)**(np.arange(n_sweeps)/max(n_sweeps-1, 1)):
        o = np.arange(n); rng.shuffle(o)
        with np.errstate(divide='ignore'): B = -T*np.log(rng.random((n, n_reads)))
        for s, i in enumerate(o):
            x = X[i]; sg = 1. - 2.*x; acc = sg*(q[i] + 2.*(H[i] - q[i]*x)) < B[s]
            if acc.any(): d = sg*acc; x += d; H += np.outer(Q[i], d)
    e = np.einsum('ir,ij,jr->r', X, Q, X, optimize=True); b = int(np.argmin(e)); return dict(best_x=X[:, b].copy(), best_energy=float(e[b]))
try: from scipy.linalg import cholesky_banded, cho_solve_banded
except ImportError: cholesky_banded = None
try: _LA = ctypes.CDLL('/System/Library/Frameworks/Accelerate.framework/Accelerate'); _LA.dpbtrf_
except (OSError, AttributeError): _LA = None
class Band:
    """banded Cholesky in reverse Cuthill-McKee order: SciPy where installed, LAPACK of macOS otherwise, dense as the last resort"""
    def __init__(s, n, dofs, free):
        nn = n//6; na = [set() for _ in range(nn)]; seen = set(); out = []
        for e in dofs: a, b = sorted(set(d//6 for d in e)); na[a].add(b); na[b].add(a)
        while len(out) < nn:
            st = min((i for i in range(nn) if i not in seen), key=lambda i: (len(na[i]), i)); q = [st]; seen.add(st)
            for v in q:
                w = sorted((x for x in na[v] if x not in seen), key=lambda x: (len(na[x]), x)); seen.update(w); q.extend(w)
            out += q
        fs = set(free); o = [6*v+d for v in reversed(out) for d in range(6) if 6*v+d in fs]; s.o = np.array(o); pos = -np.ones(n, int); pos[s.o] = np.arange(len(o)); s.m = len(o); s.n = n
        P = pos[dofs]; r = np.repeat(P[:, :, None], 12, 2).ravel(); c = np.repeat(P[:, None, :], 12, 1).ravel(); s.sel = (r >= 0) & (c >= 0) & (r >= c); r, c = r[s.sel], c[s.sel]; s.kd = int((r-c).max()); s.ix = c*(s.kd+1) + r - c
    def factor(s, ke):
        ab = np.bincount(s.ix, ke.ravel()[s.sel], s.m*(s.kd+1)); I = lambda v: ctypes.byref(ctypes.c_int(v)); p = lambda a: a.ctypes.data_as(ctypes.c_void_p)
        if cholesky_banded is not None: cb = cholesky_banded(ab.reshape(s.m, s.kd+1).T, lower=True, check_finite=False); base = lambda b: cho_solve_banded((cb, True), b, check_finite=False)
        elif _LA is not None:
            info = ctypes.c_int(0); _LA.dpbtrf_(ctypes.c_char_p(b'L'), I(s.m), I(s.kd), p(ab), I(s.kd+1), ctypes.byref(info))
            if info.value: raise np.linalg.LinAlgError('stiffness matrix is not positive definite')
            def base(b): x = np.array(b, float); _LA.dpbtrs_(ctypes.c_char_p(b'L'), I(s.m), I(s.kd), I(1), p(ab), I(s.kd+1), p(x), I(s.m), ctypes.byref(info)); return x
        else:
            K = np.zeros((s.m, s.m)); A = ab.reshape(s.m, s.kd+1)
            for d in range(s.kd+1): i = np.arange(s.m-d); K[i+d, i] = A[i, d]; K[i, i+d] = A[i, d]
            Ki = np.linalg.inv(np.linalg.cholesky(K)); base = lambda b: Ki.T @ (Ki @ b)
        def sol(F): u = np.zeros(s.n); u[s.o] = base(F[s.o]); return u
        return sol
class Space:
    """model, catalogue, limits and normalisation bounds (uniform designs) of one study"""
    def __init__(s, case, cat, beta=0.0):
        m, load, span = L.model(case); s.m, s.cat, s.beta, s.umax = m, cat, beta, span/250; s.ng, s.ns = m.n_groups, len(cat)
        P = np.asarray(m.nodes, float); E = m.elements; s.n = 6*len(P); T = []; Le = []; B = []
        for e in E:
            t, l = transformation_matrix(P[e['i']], P[e['j']]); T.append(t); Le.append(l); B.append([local_stiffness(1., 1., *q, l) for q in ((1,0,0,0), (0,1,0,0), (0,0,1,0), (0,0,0,1))])
        s.T, s.Le, s.B = np.array(T), np.array(Le), np.array(B); s.Bg = np.einsum('eai,emab,ebj->emij', s.T, s.B, s.T, optimize=True)
        s.dofs = np.array([[6*e['i']+a for a in range(6)] + [6*e['j']+a for a in range(6)] for e in E])
        s.mem = np.array([k for k, e in enumerate(E) if e['kind'] != 'link']); s.g = np.array([E[k]['group'] for k in s.mem]); lk = np.array([k for k, e in enumerate(E) if e['kind'] == 'link'], int)
        fix = {6*n+d for n in m.support_idx for d in ((0,1,2,3) if (getattr(m, 'meta', None) or {}).get('fix_torsion_at_supports', True) else (0,1,2))}; s.band = Band(s.n, s.dofs, [d for d in range(s.n) if d not in fix])
        q = lambda c: [c['E']*c['A'], c['E']*c['Iy'], c['E']*c['Iz'], c['G']*c['J']]; s.pr = np.array([q(c) for c in cat]); s.kdef = np.array([c['kdef'] for c in cat]); s.prs = s.pr/(1+s.kdef[:, None])
        for a in ('ec', 'ee', 'ecsd', 'mass', 'A', 'Iy', 'Iz', 'cy', 'cz', 'kv', 'Wt', 'fd', 'fv', 'E'): setattr(s, 'c_'+a, np.array([c[a] for c in cat], float))
        s.lkc = np.zeros((len(E), 4)); s.lkc[lk] = q(dict(L.LINK_SECTION, E=L.E_STEEL, G=L.G_STEEL)); s.GL = np.bincount(s.g, s.Le[s.mem], s.ng); s.F0 = np.zeros(s.n); s.F0[[6*n+2 for n in m.load_idx]] += load
        s.Ks = np.zeros((len(E), 12, 12))
        for n, ax in m.forks: k = next(k for k in s.mem if n in (E[k]['i'], E[k]['j'])); o = 3 if E[k]['i'] == n else 9; s.Ks[k, o:o+3, o:o+3] += L.K_FORK*np.outer(ax, ax)
        s.zi, s.zj = s.dofs[s.mem, 2], s.dofs[s.mem, 8]; s.Lm = s.Le[s.mem]; s.mats = sorted({c['mat'] for c in cat}); s.matid = np.array([s.mats.index(c['mat']) for c in cat]); s.n_eval = 0
        U = [s.raw([c]*s.ng) for c in range(s.ns)]; X = np.array([s.Fv(r) for r in U]); s.lo, s.hi = X.min(0), X.max(0); s.scale = s.hi - s.lo
        s.uniform_ok = [c for c in range(s.ns) if U[c]['util'] <= 1 and U[c]['umax'] <= s.umax]; s.init = min(s.uniform_ok, default=s.ns//2)
    def Fv(s, r): return np.array([r['ec'] + s.beta*r['ecsd'], r['ee'], r['vw']])
    def util(s, f, opt):
        """utilisation of members (rows of end forces f) for the option index array opt (broadcast over the last axis)"""
        a = np.abs(f); mx = lambda i, j: np.maximum(a[:, i], a[:, j])[:, None]; g = L.GAMMA_F; c = lambda n: getattr(s, 'c_'+n)[opt]
        N, My, Mz, T = mx(0, 6), mx(4, 10), mx(5, 11), mx(3, 9); V = np.maximum(np.hypot(f[:, 1], f[:, 2]), np.hypot(f[:, 7], f[:, 8]))[:, None]
        Nc = np.maximum(0., 0.5*(f[:, 0]-f[:, 6]))[:, None]*g; Ncr = np.pi**2*c('E')*np.minimum(c('Iy'), c('Iz'))/s.Lm[:, None]**2
        with np.errstate(divide='ignore', invalid='ignore'): amp = np.where(Nc <= 0, 1., np.where(Nc < Ncr, 1/(1-Nc/Ncr), np.inf))
        un = g*(N/c('A')*amp + My*c('cy')/c('Iy') + Mz*c('cz')/c('Iz'))/c('fd'); us = g*(c('kv')*V/c('A') + T/c('Wt'))/c('fv'); return np.minimum(np.maximum(un, us), 99.)
    def raw(s, idx, early=False):
        idx = np.asarray(idx, int); s.n_eval += 1; e = idx[s.g]; C = s.lkc.copy(); C[s.mem] = s.pr[e]; F = s.F0.copy(); w = -0.5*s.c_mass[e]*L.G_ACC*s.Lm; np.add.at(F, s.zi, w); np.add.at(F, s.zj, w)
        u = s.band.factor(np.einsum('em,emij->eij', C, s.Bg) + s.Ks)(F); ul = np.einsum('eij,ej->ei', s.T, u[s.dofs]); f = np.einsum('em,emij,ej->ei', C, s.B, ul, optimize=True)[s.mem]; um = s.util(f, e[:, None])[:, 0]
        r = dict(idx=[int(i) for i in idx], ec=float(s.c_ec[idx] @ s.GL), ee=float(s.c_ee[idx] @ s.GL), util=float(um.max()), vw=float(F @ u)); r['ecsd'] = float(np.sqrt((np.bincount(s.matid[idx], s.c_ecsd[idx]*s.GL)**2).sum()))
        if early and r['util'] > 1: r['umax'] = np.inf; return r
        disp = lambda v: float(np.sqrt((v.reshape(-1, 6)[:, :3]**2).sum(1)).max()); r['umax0'] = disp(u); Cs = s.lkc.copy(); Cs[s.mem] = s.prs[e]; sol = s.band.factor(np.einsum('em,emij->eij', Cs, s.Bg) + s.Ks)
        us = sol(F) if s.kdef[idx].any() else u; r['umax'] = disp(us); r['_'] = (ul, f, us, sol, u, um); return r
    def eval(s, idx): r = s.raw(idx); r['Fn'] = (s.Fv(r) - s.lo)/s.scale; r['feas'] = r['util'] <= 1 and r['umax'] <= s.umax; return r
def strip(r): return dict(idx=r['idx'], ec=r['ec'], ecsd=r['ecsd'], ee=r['ee'], vw=r['vw'], util=r['util'], umax=r['umax'], umax0=r['umax0'], feas=bool(r['feas']), Fn=[float(x) for x in r['Fn']])
def linearise(sp, cur, r):
    """frozen-field energies, self-weight work, frozen-force utilisations and corrected deflection changes of every group and option"""
    s = sp; ul, f, us, sol, u, _ = r['_']; ng, ns = s.ng, s.ns; ulm = ul[s.mem]; Bm = s.B[s.mem]; ck = np.arange(ng); grp = lambda A: np.array([np.bincount(s.g, A[:, c], ng) for c in range(A.shape[1])]).T
    SE = grp(0.5*np.einsum('ei,emij,ej->em', ulm, Bm, ulm, optimize=True)) @ s.pr.T; DW = np.outer(np.bincount(s.g, -0.5*L.G_ACC*s.Lm*(u[s.zi]+u[s.zj]), ng), s.c_mass)
    UT = np.zeros((ng, ns)); np.maximum.at(UT, s.g, s.util(f, np.arange(ns)[None, :]))
    uz = us[2::6]; az = np.abs(uz); od = np.argsort(-np.round(az/az.max(), 7), kind='stable') if TIE_BREAK else np.argsort(-az); crit = [int(j) for j in od[:L.N_CRIT] if az[j] >= 0.7*az[od[0]]]
    usl = np.einsum('eij,ej->ei', s.T[s.mem], us[s.dofs[s.mem]]); Bu = np.einsum('emij,ej->emi', Bm, usl); DU = []; D1 = []
    for j in crit:
        e = np.zeros(s.n); e[6*j+2] = 1.; a = sol(e); al = np.einsum('eij,ej->ei', s.T[s.mem], a[s.dofs[s.mem]]); sg = np.sign(uz[j]) or 1.
        D = sg*(-(grp(np.einsum('ei,emi->em', al, Bu)) @ s.prs.T) - np.outer(np.bincount(s.g, 0.5*L.G_ACC*s.Lm*(a[s.zi]+a[s.zj]), ng), s.c_mass)); D = D - D[ck, cur][:, None]; D1.append(D)
        D = D/(1. - np.minimum(D/az[j], .9)); DU.append(np.where(D < 0, L.SLS_CAL[0]*D, L.SLS_CAL[1]*D))
    dVW = -2*(SE - SE[ck, cur][:, None]) + 2*(DW - DW[ck, cur][:, None]); return dVW, UT, crit, az, DU, D1
def build_qubo(sp, lam, cur, r, scal='ws', theta=0.3, move=3, lam_types=None, stock=False, lam_sls=2.0):
    s, ng, ns = sp, sp.ng, sp.ns; n = ng*ns; ty = lam_types is not None; lam = np.asarray(lam, float); lh = lam/np.linalg.norm(lam); dVW, UT, crit, az, DU, _ = linearise(s, cur, r)
    a = np.array([((s.c_ec + s.beta*s.c_ecsd)[None]*s.GL[:, None]).ravel()/s.scale[0], (s.c_ee[None]*s.GL[:, None]).ravel()/s.scale[1], dVW.ravel()/s.scale[2]]); b = np.array([-s.lo[0]/s.scale[0], -s.lo[1]/s.scale[1], (r['vw'] - s.lo[2])/s.scale[2]])
    nt = ns if ty else 0; nb = n + nt + L.N_SLACK*len(crit); Q = np.zeros((nb, nb))
    if scal == 'ws': lin = lam @ a
    else: P = np.eye(3) - np.outer(lh, lh); Qm = theta*(a.T @ P @ a); Q[:n, :n] += np.where(np.abs(Qm) > 1e-12, .5*(Qm+Qm.T), 0.)*(1-np.eye(n)); lin = lh @ a + 2*theta*(b @ P @ a) + np.diag(Qm)
    near = np.abs(np.arange(ns)[None] - np.array(cur)[:, None]) <= move; gate = (UT > 1) & (UT.min(1) <= 1)[:, None]; lin = lin + 50.*(~near | gate).ravel() - 4.; Q[:n, :n] += np.kron(np.eye(ng), 4.*(1-np.eye(ns))); Q[np.arange(n), np.arange(n)] += lin
    for i, j in enumerate(crit):
        d = (DU[i]/s.umax).ravel(); mar = (L.SLS_TARGET*s.umax - az[j])/s.umax; Dn = float(np.maximum(0, -DU[i].min(1)).sum()/s.umax); sr = max(mar, 0.) + Dn
        co = np.zeros(nb); co[:n] = d; ba = n + nt + L.N_SLACK*i; co[ba:ba+L.N_SLACK] = sr*2.**np.arange(L.N_SLACK)/(2.**L.N_SLACK - 1); O = lam_sls*np.outer(co, co); np.fill_diagonal(O, lam_sls*(co*co - 2*mar*co)); Q += O
    if ty:
        for c in range(ns): y = n+c; v = np.arange(ng)*ns+c; Q[y, y] += lam_types; Q[v, y] -= 2.; Q[y, v] -= 2.; Q[v, v] += 4.
    if stock:
        for c in range(ns):
            if 'lot' in s.cat[c]: v = np.arange(ng)*ns+c; Q[np.ix_(v, v)] += 3.*(1-np.eye(ng))
    return Q, near, gate
def qubo_run(sp, lam, scal='ws', n_iters=10, reads=25, sweeps=120, seed=0, log=None, **kw):
    ng, ns = sp.ng, sp.ns; cur = [sp.init]*ng; log = [] if log is None else log
    for it in range(n_iters):
        r = sp.eval(cur); Q = build_qubo(sp, lam, cur, r, scal, **kw)[0]; r.pop('_'); log.append(r)
        x = L.polish(Q, sa_solve(Q, reads, sweeps, seed=seed*7919+it)['best_x'], ng, ns); X = x[:ng*ns].reshape(ng, ns); new = [int(np.argmax(X[k])) if X[k].sum() > 0 else cur[k] for k in range(ng)]
        if new == cur and it > 0: break
        cur = new
    r = sp.eval(cur); r.pop('_'); log.append(r); return log
def hv_exact(F, ref=1.05):
    """exact hypervolume of a three-objective minimisation front, reference point (ref, ref, ref), objectives floored at 0"""
    F = np.maximum(np.asarray(F, float).reshape(-1, 3), 0.); F = F[(F < ref).all(1)]
    if not len(F): return 0.
    F = F[np.argsort(F[:, 2])]; z = np.append(F[:, 2], ref); tot = 0.; st = []
    for i in range(len(F)):
        st.append((F[i, 0], F[i, 1])); st.sort(); ar = 0.; y = ref; keep = []
        for p, q in st:
            if q < y: keep.append((p, q)); ar += (ref-p)*(y-q); y = q
        st = keep; tot += ar*(z[i+1]-z[i])
    return tot
