# Copyright (c) 2026 Nitipong Praphaphankul. MIT License (see LICENSE).
# Part of QUBO-carbon-factors-reciprocal-frames: https://github.com/cnnitipong/QUBO-carbon-factors-reciprocal-frames
"""Multi-material (steel CHS / glulam / reclaimed steel) carbon-energy-stiffness QUBO sizing
of 3-D reciprocal frames with quadratic constructability coupling."""
import sys, os, json, time, itertools, numpy as np
CODE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, CODE)
from reciprocal_geom import fan_unit
import nexorade
from reciprocal_geom import LINK_SECTION
from frame3d import Frame3D, local_stiffness
from reciprocal_geom import element_geom_cache, group_element_indices
from sections import CHS_CATALOG, E_STEEL, G_STEEL
from qubo import QUBOBuilder, sa_solve, nsga2, pareto_front, fast_nondominated_sort
# ---------------- materials (A1-A3 per kg; mean, std of carbon factor) ----------------
MAT = {
 # carbon: ICE v3.0 (2019) for steel sections and glulam (0.512 without, -0.896 with stored carbon), ICE v2.0 for recycled (EAF) steel;
 # energy: ICE v2.0 (2011), the last edition with energy (total, including the energy content of the wood); reclaimed steel: Berglund-Brown and Ochsendorf (2025), energies assumed
 'steel':   dict(E=E_STEEL, G=G_STEEL, rho=7850., ec=1.55, ec_sd=0.35, ee=21.5, fd=355e6, fv=205e6, kdef=0.0),
 'steelEAF':dict(E=E_STEEL, G=G_STEEL, rho=7850., ec=0.47, ec_sd=0.15, ee=10.0, fd=355e6, fv=205e6, kdef=0.0),
 'reused':  dict(E=E_STEEL, G=G_STEEL, rho=7850., ec=0.10, ec_sd=0.05, ee=1.5,  fd=275e6, fv=159e6, kdef=0.0),
 'reusedHi':dict(E=E_STEEL, G=G_STEEL, rho=7850., ec=0.33, ec_sd=0.10, ee=4.0,  fd=275e6, fv=159e6, kdef=0.0),
 'glulam':  dict(E=11.5e9, G=0.65e9, rho=420.,  ec=0.512, ec_sd=0.15, ee=12.0, fd=15.4e6, fv=2.24e6, kdef=0.6),
 'glulam042': dict(E=11.5e9, G=0.65e9, rho=420., ec=0.42, ec_sd=0.15, ee=12.0, fd=15.4e6, fv=2.24e6, kdef=0.6),
 'glulam028': dict(E=11.5e9, G=0.65e9, rho=420., ec=0.28, ec_sd=0.15, ee=12.0, fd=15.4e6, fv=2.24e6, kdef=0.6),
 'glulamB': dict(E=11.5e9, G=0.65e9, rho=420.,  ec=-0.896, ec_sd=0.30, ee=12.0, fd=15.4e6, fv=2.24e6, kdef=0.6),
}
def chs(s, mat):
    return dict(mat=mat, D=s['D'], A=s['A'], Iy=s['Iy'], Iz=s['Iz'], J=s['J'], cy=s['D']/2, cz=s['D']/2, Wt=s['J']/(s['D']/2), kv=2.0, label=f"CHS {s['D_mm']}x{s['t_mm']}")
DEPTH_VERTICAL = os.environ.get('GL_DEPTH_VERTICAL', '1') == '1'
def rect(b_mm, mat='glulam'):
    """glulam rectangle b x h, h = 2b, with the depth h along the local y axis, which lies in the vertical plane of the
    member, so gravity bending (about local z) uses the strong axis; cy, cz are the fibre distances for My and Mz."""
    b = b_mm/1e3; h = 2*b
    if DEPTH_VERTICAL: Iy, Iz, cy, cz = h*b**3/12, b*h**3/12, b/2, h/2
    else: Iy, Iz, cy, cz = b*h**3/12, h*b**3/12, h/2, b/2
    return dict(mat=mat, D=h, A=b*h, Iy=Iy, Iz=Iz, J=0.229*b**3*h, cy=cy, cz=cz, Wt=0.246*b**2*h, kv=1.5, label=f"GL {b_mm:.0f}x{2*b_mm:.0f}")
def finish(cat):
    for s in cat:
        m = MAT[s['mat']]; mpl = s['A']*m['rho']
        s.update(E=m['E'], G=m['G'], fd=m['fd'], fv=m['fv'], kdef=m['kdef'], mass=mpl, ec=mpl*m['ec'], ecsd=mpl*m['ec_sd'], ee=mpl*m['ee'])
    cat.sort(key=lambda s: s['mass']); return cat
def catalogue(steel='steel', timber='glulam', stock=0, reused='reused'):
    cat = [chs(s, steel) for s in CHS_CATALOG] + [rect(b, timber) for b in (80,100,120,140,160,180,200,240)]
    if stock:  # reclaimed lots: one lot per group at most (quadratic exclusivity)
        for i, s in enumerate(CHS_CATALOG[2:2+stock]):
            d = chs(s, reused); d['label'] = 'RE ' + d['label'][4:]; d['lot'] = i; cat.append(d)
    return finish(cat)
# ---------------- models ----------------
# Characteristic area load q_k = 1.0 kN/m2 (0.5 kN/m2 permanent cladding + 0.5 kN/m2 variable roof load,
# EN 1991-1-1 category H) applied as equal nodal loads at the upper-member nodes: P = q_k * A_plan / n_nodes,
# with A_plan the covered plan area (the convex hull of the nodes for the fan unit). Self-weight is added from the catalogue masses.
Q_AREA = 1.0e3  # N/m2
SYM = {'fan': 1, 'sq2': 2, 'sq5': 4, 'hex': 6, 'dome': 6}   # order of the rotation whose equivalent members share one section
K_FORK = 1.0e9   # N m/rad, stiffness that restrains the rotation of a supported member end about the member axis (fork support)
def members(m):
    """physical members: {member_id: list of element numbers}; a member resting on its neighbours is a chain of two or three elements"""
    M = {}
    for e, el in enumerate(m.elements):
        if el['kind'] != 'link': M.setdefault(el['member_id'], []).append(e)
    return M
def regroup(m, order):
    """one design variable per class of whole members that map onto each other under a rotation of 360/order degrees about the centre,
    numbered from the centre outwards; the fan unit (order 1) keeps one variable per beam"""
    P = np.asarray(m.nodes, float); M = members(m); mid = {}; c = np.r_[P[list(m.support_idx)].mean(0)[:2], 0.]
    for k, els in M.items():
        n = [x for e in els for x in (m.elements[e]['i'], m.elements[e]['j'])]; ends = [x for x in n if n.count(x) == 1]; mid[k] = P[ends].mean(0) - c
    a = 2*np.pi/order; R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]); key = sorted(M); Q = np.array([mid[k] for k in key]); orb = [-1]*len(key); cls = []
    for i in range(len(key)):
        if orb[i] >= 0: continue
        j = i; cls.append([])
        while orb[j] < 0:
            orb[j] = len(cls)-1; cls[-1].append(j); q = R @ Q[j]; d = np.linalg.norm(Q - q, axis=1); j = int(d.argmin()); assert d[j] < 1e-6*max(1., np.abs(Q).max()), 'frame is not symmetric'
    rank = sorted(range(len(cls)), key=lambda g: (round(float(np.hypot(*Q[cls[g][0]][:2])), 6), g))
    for new, g in enumerate(rank):
        for i in cls[g]:
            for e in M[key[i]]: m.elements[e]['group'] = new
    m.n_groups = len(cls); return m
def forks(m):
    """(support node, unit axis of the member that ends there)"""
    P = np.asarray(m.nodes, float); out = []
    for el in m.elements:
        if el['kind'] != 'link':
            for a, b in ((el['i'], el['j']), (el['j'], el['i'])):
                if a in m.support_idx: d = P[b] - P[a]; out.append((a, d/np.linalg.norm(d)))
    return out
def hull_area(m):
    P = sorted({(round(float(x), 9), round(float(y), 9)) for x, y, _ in m.nodes}); cr = lambda o, a, b: (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0]); H = []
    for S in (P, P[::-1]):
        h = []
        for p in S:
            while len(h) > 1 and cr(h[-2], h[-1], p) <= 0: h.pop()
            h.append(p)
        H += h[:-1]
    return 0.5*abs(sum(H[i-1][0]*H[i][1] - H[i][0]*H[i-1][1] for i in range(len(H))))
_models = {}
def model(name):
    """returns (model, nodal load [N], reference span [m] for the L/250 limit)"""
    if name not in _models:
        m, span = {'fan': lambda: (fan_unit(4, 2.0, 0.25, single_group=False), 2.0), 'sq2': lambda: (nexorade.square(2, 3.75), 7.5), 'sq5': lambda: (nexorade.square(5, 1.8), 9.0),
                   'hex': lambda: (nexorade.hexagonal(3, 2.0), 12.0), 'dome': lambda: (nexorade.dome(), 18.5)}[name]()
        if SYM[name] > 1: regroup(m, SYM[name])
        m.meta['fix_torsion_at_supports'] = False; m.forks = forks(m); m.A_plan = hull_area(m) if name == 'fan' else m.meta['area']; _models[name] = (m, -Q_AREA*m.A_plan/len(m.load_idx), span)
    return _models[name]
def lengths(m):
    return np.array([np.linalg.norm(np.array(m.nodes[e['j']])-np.array(m.nodes[e['i']])) for e in m.elements])
def group_len(m, L):
    g = np.zeros(m.n_groups)
    for e, el in enumerate(m.elements):
        if el['kind'] != 'link': g[el['group']] += L[e]
    return g
# ---------------- evaluation ----------------
G_ACC = 9.81
SLS_TARGET = 0.90   # the surrogate inequality aims at 90 % of the deflection limit
N_SLACK = 6         # slack bits of each serviceability inequality
N_CRIT = 3          # number of critical nodes whose final displacement is constrained in the binary problem
SLS_CAL = (0.55, 2.5)  # calibration of the corrected first-order deflection surrogate (stiffening, softening): least squares through the origin over all single-group moves within the move limit, the 5 x 5 square and hexagonal frames pooled (checks.py)
def build(m, cat, idx, load, creep=False, selfweight=True):
    frm = Frame3D()
    for xyz in m.nodes: frm.add_node(*xyz)
    P = np.asarray(m.nodes)
    for e in m.elements:
        if e['kind'] == 'link': sp = LINK_SECTION; E, G = E_STEEL, G_STEEL
        else:
            sp = cat[idx[e['group']]]; E, G = sp['E'], sp['G']
            if creep: E, G = E/(1+sp['kdef']), G/(1+sp['kdef'])
        frm.add_element(e['i'], e['j'], E, G, sp['A'], sp['Iy'], sp['Iz'], sp['J'])
        if selfweight and e['kind'] != 'link':
            w = 0.5*sp['mass']*G_ACC*np.linalg.norm(P[e['j']] - P[e['i']])
            frm.add_load(e['i'], fz=-w); frm.add_load(e['j'], fz=-w)
    fix_t = (getattr(m, 'meta', None) or {}).get('fix_torsion_at_supports', True)
    for ni in m.support_idx: frm.fix(ni, dofs=(0,1,2,3) if fix_t else (0,1,2))
    for ni, ax in m.forks: frm.rot_springs.append((ni, ax, K_FORK))
    for ni in m.load_idx: frm.add_load(ni, fz=load)
    return frm
GAMMA_F = 1.5   # partial factor on the (gravity) actions for the ULS check; SLS uses the characteristic load
def util_elem(sp, f, L=None):
    """ULS utilisation of one member from its local end-force vector f (N,Vy,Vz,T,My,Mz at both ends) under
    the characteristic load: normal stress (axial + biaxial bending about the correct fibre distances, with the
    compression term amplified by 1/(1-N/Ncr) for flexural buckling about the weak axis, Lcr = L) and shear
    stress (transverse shear + Saint-Venant torsion), each factored by GAMMA_F and set against the design strength."""
    N = max(abs(f[0]), abs(f[6])); My = max(abs(f[4]), abs(f[10])); Mz = max(abs(f[5]), abs(f[11]))
    V = max(np.hypot(f[1], f[2]), np.hypot(f[7], f[8])); T = max(abs(f[3]), abs(f[9]))
    Nc = max(0.0, 0.5*(f[0] - f[6]))*GAMMA_F
    amp = 1.0
    if L is not None and Nc > 0:
        Ncr = np.pi**2*sp['E']*min(sp['Iy'], sp['Iz'])/L**2
        amp = 1.0/(1.0 - Nc/Ncr) if Nc < Ncr else np.inf
    un = GAMMA_F*(N/sp['A']*amp + My*sp['cy']/sp['Iy'] + Mz*sp['cz']/sp['Iz'])/sp['fd']
    us = GAMMA_F*(sp['kv']*V/sp['A'] + T/sp['Wt'])/sp['fv']
    return min(max(un, us), 99.0), un, us
def evaluate(m, cat, idx, load, GL, creep=False, sls=True):
    """returns dict: ec (mean carbon), ecsd, ee, vw, util (ULS), umax (final deflection incl. k_def, m), umax0 (instantaneous), frm"""
    frm = build(m, cat, idx, load, creep); frm.solve(check_cond=False)
    ec = sum(cat[idx[k]]['ec']*GL[k] for k in range(m.n_groups))
    ee = sum(cat[idx[k]]['ee']*GL[k] for k in range(m.n_groups))
    # carbon-factor uncertainty: perfectly correlated within a material, independent across materials
    bym = {}
    for k in range(m.n_groups):
        s = cat[idx[k]]; bym[s['mat']] = bym.get(s['mat'], 0.0) + s['ecsd']*GL[k]
    ecsd = float(np.sqrt(sum(v*v for v in bym.values())))
    util = 0.0; P = np.asarray(m.nodes)
    for e, el in enumerate(m.elements):
        if el['kind'] == 'link': continue
        util = max(util, util_elem(cat[idx[el['group']]], frm.element_end_forces_local(e), np.linalg.norm(P[el['j']] - P[el['i']]))[0])
    umax0 = frm.max_abs_disp(); f2 = frm
    if sls and not creep and any(cat[idx[k]]['kdef'] > 0 for k in range(m.n_groups)):
        f2 = build(m, cat, idx, load, creep=True); f2.solve(check_cond=False)
    umax = f2.max_abs_disp()
    uz = f2.U.reshape(len(m.nodes), 6)[:, 2]; order = np.argsort(-np.abs(uz)); jnode = int(order[0])
    a_ = np.abs(uz); order = np.argsort(-np.round(a_/a_.max(), 7), kind='stable'); jnode = int(order[0])   # ties by symmetry: lowest node number first
    crit = [int(j) for j in order[:N_CRIT] if abs(uz[j]) >= 0.7*abs(uz[jnode])]
    return dict(ec=ec, ecsd=ecsd, ee=ee, vw=frm.compliance(), util=util, umax=umax, umax0=umax0, frm=frm, frm_sls=f2, jdof=jnode*6 + 2, uj=float(uz[jnode]), crit=[(j*6 + 2, float(uz[j])) for j in crit])
# ---------------- objective space ----------------
class Space:
    """normalisation bounds from uniform extreme designs; objectives (carbon[+beta*sd], energy, VW)."""
    def __init__(self, m, cat, load, GL, beta=0.0, umax=None, creep=False):
        self.m, self.cat, self.load, self.GL, self.beta, self.umax, self.creep = m, cat, load, GL, beta, umax, creep
        ex = []; feas_u = []
        for c in range(len(cat)):
            r = evaluate(m, cat, [c]*m.n_groups, load, GL, creep); ex.append(self.F(r)); feas_u.append(self.feasible(r))
        ex = np.array(ex); self.lo = ex.min(0); self.hi = ex.max(0); self.scale = self.hi - self.lo
        self.uniform_feasible = feas_u
        self.init_idx = min([c for c in range(len(cat)) if feas_u[c]], default=len(cat)//2)   # lightest feasible uniform design
        self.n_eval = len(cat)  # normalisation analyses are counted in the budget
    def F(self, r):
        return np.array([r['ec'] + self.beta*r['ecsd'], r['ee'], r['vw']])
    def feasible(self, r):
        return r['util'] <= 1.0 and (self.umax is None or r['umax'] <= self.umax)
    def norm(self, F): return (np.asarray(F) - self.lo)/self.scale
    def eval(self, idx):
        r = evaluate(self.m, self.cat, list(idx), self.load, self.GL, self.creep); self.n_eval += 1
        r['F'] = self.F(r); r['Fn'] = self.norm(r['F']); r['feas'] = self.feasible(r); r['idx'] = list(idx); return r
# ---------------- QUBO sizing (frozen-field linearisation + scalarisation + couplings) ----------------
def qubo_run(sp, lam, scal='ws', theta=0.3, n_iters=10, move=3, reads=25, sweeps=120, seed=0,
             n_types=None, lam_types=0.0, stock=False, init=None, log=None, stress_gate=True, polish_steps=10, sls_gate=True, lam_sls=2.0):
    """lam: weight vector (3,) on (carbon, energy, VW). scal: 'ws' weighted sum or 'pbi' (quadratic
    perpendicular penalty). n_types/lam_types: standardisation coupling (penalise distinct types used).
    stock: reclaimed lots exclusive (quadratic). Returns list of evaluation dicts (trace)."""
    m, cat = sp.m, sp.cat; ng, ns = m.n_groups, len(cat)
    geom = element_geom_cache(m); groups = group_element_indices(m)
    lam = np.asarray(lam, float); lamh = lam/np.linalg.norm(lam)
    cur = list(init) if init is not None else [sp.init_idx]*ng
    trace = []; z = np.zeros(3)  # utopia in normalised space
    for it in range(n_iters):
        r = sp.eval(cur); trace.append(r)
        if log is not None: log.append(r)
        SE = np.zeros((ng, ns)); ec = np.zeros((ng, ns)); ee = np.zeros((ng, ns)); sd = np.zeros((ng, ns)); UT = np.zeros((ng, ns))
        EA = np.array([c_['E']*c_['A'] for c_ in cat]); EIy = np.array([c_['E']*c_['Iy'] for c_ in cat]); EIz = np.array([c_['E']*c_['Iz'] for c_ in cat]); GJ = np.array([c_['G']*c_['J'] for c_ in cat])
        Mc = np.array([c_['mass'] for c_ in cat]); DW = np.zeros((ng, ns))
        use_sls = sls_gate and sp.umax is not None; crit = r['crit'] if use_sls else []
        DU = np.zeros((len(crit), ng, ns))
        if use_sls:   # adjoints of the critical vertical dofs on the serviceability (creep) analysis
            fs = r['frm_sls']; adjs = [fs.adjoint(jd) for jd, _ in crit]; sgns = [np.sign(u_) if u_ != 0 else 1.0 for _, u_ in crit]
            kd = np.array([c_['kdef'] for c_ in cat]); EAs = EA/(1+kd); EIys = EIy/(1+kd); EIzs = EIz/(1+kd); GJs = GJ/(1+kd)
        for k, eis in groups.items():
            for ei in eis:
                g = geom[ei]; ul = g['T'] @ r['frm'].U[g['dofs']]; Lk = g['L']
                q = [0.5*ul @ local_stiffness(1.0, 1.0, a_, iy_, iz_, j_, Lk) @ ul for a_, iy_, iz_, j_ in ((1,0,0,0), (0,1,0,0), (0,0,1,0), (0,0,0,1))]
                SE[k] += EA*q[0] + EIy*q[1] + EIz*q[2] + GJ*q[3]
                f = r['frm'].element_end_forces_local(ei)
                UT[k] = np.maximum(UT[k], np.array([util_elem(c_, f, Lk)[0] for c_ in cat]))
                # self-weight change: dC = 2 dF.u - 2 dSE ; half the member weight acts at each end node (z-dof)
                ei_, ej_ = m.elements[ei]['i'], m.elements[ei]['j']
                uz = r['frm'].U[ei_*6+2] + r['frm'].U[ej_*6+2]
                DW[k] += -0.5*G_ACC*Lk*uz*Mc
                if use_sls:   # first-order change of |u_j|: sgn * a^T (dF - dK u) on the SLS analysis
                    us = g['T'] @ fs.U[g['dofs']]
                    for ic, adj in enumerate(adjs):
                        al = g['T'] @ adj[g['dofs']]
                        qa = [al @ local_stiffness(1.0, 1.0, a_, iy_, iz_, j_, Lk) @ us for a_, iy_, iz_, j_ in ((1,0,0,0), (0,1,0,0), (0,0,1,0), (0,0,0,1))]
                        az = adj[ei_*6+2] + adj[ej_*6+2]
                        DU[ic, k] += sgns[ic]*(-(EAs*qa[0] + EIys*qa[1] + EIzs*qa[2] + GJs*qa[3]) - 0.5*G_ACC*Lk*az*Mc)
            for c in range(ns):
                ec[k, c] = cat[c]['ec']*sp.GL[k]; ee[k, c] = cat[c]['ee']*sp.GL[k]; sd[k, c] = cat[c]['ecsd']*sp.GL[k]
        r.pop('frm', None); r.pop('frm_sls', None)
        cur_SE = np.array([SE[k, cur[k]] for k in range(ng)]); cur_DW = np.array([DW[k, cur[k]] for k in range(ng)])
        for ic in range(len(crit)):   # change relative to the current option, Pade correction u/(1 - du/u), calibration SLS_CAL
            cur_DU = np.array([DU[ic, k, cur[k]] for k in range(ng)]); D_ = DU[ic] - cur_DU[:, None]; uj = abs(crit[ic][1])
            D_ = D_/(1.0 - np.minimum(D_/uj, 0.9)); DU[ic] = np.where(D_ < 0, SLS_CAL[0]*D_, SLS_CAL[1]*D_)
        a = np.zeros((3, ng*ns)); b = np.zeros(3)
        for k in range(ng):
            for c in range(ns):
                v = k*ns + c
                a[0, v] = (ec[k, c] + sp.beta*sd[k, c])/sp.scale[0]
                a[1, v] = ee[k, c]/sp.scale[1]
                a[2, v] = (-2.0*(SE[k, c] - cur_SE[k]) + 2.0*(DW[k, c] - cur_DW[k]))/sp.scale[2]   # dC ~ 2 dF.u - 2 dSE under frozen field
        b[0] = -sp.lo[0]/sp.scale[0]; b[1] = -sp.lo[1]/sp.scale[1]; b[2] = (r['vw'] - sp.lo[2])/sp.scale[2]
        use_sls = sls_gate and sp.umax is not None
        nb = ng*ns + (ns if n_types is not None else 0) + N_SLACK*len(crit)
        qb = QUBOBuilder(nb)
        if scal == 'ws':
            lin = lam @ a
            for v in range(ng*ns): qb.add_linear(v, lin[v])
        else:  # PBI: lamh.(F-z) + theta * ||P (F-z)||^2, P = I - lamh lamh^T  (exactly quadratic in x)
            P = np.eye(3) - np.outer(lamh, lamh); Fz = b - z
            lin = lamh @ a + 2*theta*(Fz @ P @ a)
            Qm = theta*(a.T @ P @ a)
            for v in range(ng*ns):
                qb.add_linear(v, lin[v] + Qm[v, v])
                for w in range(v+1, ng*ns):
                    if abs(Qm[v, w]) > 1e-12: qb.add_quadratic(v, w, 2*Qm[v, w])
        BIG = 50.0
        for k in range(ng):
            lo, hi = cur[k]-move, cur[k]+move
            for c in range(ns):
                same_mat = cat[c]['mat'] == cat[cur[k]]['mat']
                near = lo <= c <= hi
                if not near: qb.add_linear(k*ns+c, BIG)
                elif stress_gate and UT[k, c] > 1.0 and UT[k].min() <= 1.0: qb.add_linear(k*ns+c, BIG)
            qb.add_onehot_penalty([k*ns+c for c in range(ns)], 4.0)
        for ic in range(len(crit)):   # serviceability of each critical node as a linear inequality under the surrogate,
            # with binary slack bits (Lucas 2014): sum_v d_v x_v + S = margin, S in [0, margin + Dneg], quadratic penalty in units of the limit
            d = (DU[ic]/sp.umax).reshape(-1); margin = (SLS_TARGET*sp.umax - abs(crit[ic][1]))/sp.umax
            Dneg = float(sum(max(0.0, -DU[ic, k].min()) for k in range(ng))/sp.umax); srange = max(margin, 0.0) + Dneg
            base = ng*ns + (ns if n_types is not None else 0) + N_SLACK*ic; wts = srange*(2.0**np.arange(N_SLACK))/(2.0**N_SLACK - 1)
            coef = np.zeros(nb); coef[:ng*ns] = d; coef[base:base+N_SLACK] = wts; const = -margin
            nz = np.where(coef != 0)[0]
            for a_i, v in enumerate(nz):
                qb.add_linear(v, lam_sls*(coef[v]*coef[v] + 2*const*coef[v]))
                for w in nz[a_i+1:]: qb.add_quadratic(v, w, lam_sls*2*coef[v]*coef[w])
        if n_types is not None:  # y_c = type c used; x_kc <= y_c ; cost lam_types * sum y
            for c in range(ns):
                y = ng*ns + c; qb.add_linear(y, lam_types)
                for k in range(ng): qb.add_quadratic(k*ns+c, y, -4.0); qb.add_linear(k*ns+c, 4.0)
        if stock:  # each reclaimed lot in at most one group
            for c in range(ns):
                if 'lot' in cat[c]:
                    for k in range(ng):
                        for l in range(k+1, ng): qb.add_quadratic(k*ns+c, l*ns+c, 6.0)
        sa = sa_solve(qb.Q, n_reads=reads, n_sweeps=sweeps, seed=seed*7919 + it)
        xb = polish(qb.Q, sa['best_x'], ng, ns) if polish_steps else sa['best_x']
        X = xb[:ng*ns].reshape(ng, ns)
        new = [int(np.argmax(X[k])) if X[k].sum() > 0 else cur[k] for k in range(ng)]
        if new == cur and it > 0: break
        cur = new
    r = sp.eval(cur); r.pop('frm', None); r.pop('frm_sls', None); trace.append(r)
    if log is not None: log.append(r)
    return trace
def polish(Q, x, ng, ns, max_pass=10):
    """Greedy one-hot coordinate descent after annealing: for each group, keep the single option that minimises the
    energy with all other bits fixed (exact for separable problems); any auxiliary bits are flipped if that lowers the
    energy. Repeated until no bit changes."""
    Q = 0.5*(Q + Q.T); x = np.array(x, float); n = len(x)
    for _ in range(max_pass):
        changed = False
        for k in range(ng):
            blk = slice(k*ns, (k+1)*ns); xr = x.copy(); xr[blk] = 0.0; h = Q @ xr
            e = np.diag(Q)[blk] + 2.0*h[blk]        # energy of each one-hot choice (plus the common remainder)
            c = int(np.argmin(e)); new = np.zeros(ns); new[c] = 1.0
            if not np.array_equal(new, x[blk]): x[blk] = new; changed = True
        for v in range(ng*ns, n):
            xr = x.copy(); xr[v] = 0.0; dE = Q[v, v] + 2.0*(Q[v] @ xr)   # energy change of setting bit v to 1
            want = 1.0 if dE < 0 else 0.0
            if want != x[v]: x[v] = want; changed = True
        if not changed: break
    return x
def simplex(n=4):
    return [(a/n, b/n, 1-(a+b)/n) for a in range(n+1) for b in range(n+1-a)]
def uniq(rows):
    """keep the first record of every distinct assignment (the same design can be found by several weights or seeds)"""
    seen = set(); out = []
    for r in rows:
        k = tuple(r['idx']) if 'idx' in r else tuple(np.round(np.asarray(r['Fn'], float), 12))
        if k not in seen: seen.add(k); out.append(r)
    return out
def front(rows):
    keep = uniq([r for r in rows if r['feas']]); F = np.array([r['Fn'] for r in keep])
    if len(F) == 0: return []
    mk = pareto_front(F); return [keep[i] for i in np.where(mk)[0]]
def hv3(Fn, ref=1.05, n=200000, seed=0):
    """Monte-Carlo hypervolume in normalised space (minimisation), fixed sample set."""
    Fn = np.asarray(Fn)
    if len(Fn) == 0: return 0.0
    rng = np.random.default_rng(seed); S = rng.random((n, 3))*ref
    dom = np.zeros(n, bool)
    for f in Fn: dom |= np.all(S >= f, 1)
    return float(dom.mean()*ref**3)
def igd(Fn, ref_front):
    if len(Fn) == 0: return np.inf
    D = np.linalg.norm(np.asarray(ref_front)[:, None, :] - np.asarray(Fn)[None, :, :], axis=2)
    return float(D.min(1).mean())
def strip(r):
    return dict(idx=r['idx'], ec=float(r['ec']), ecsd=float(r['ecsd']), ee=float(r['ee']), vw=float(r['vw']),
                util=float(r['util']), umax=float(r['umax']), umax0=float(r.get('umax0', r['umax'])), feas=bool(r['feas']), Fn=[float(x) for x in r['Fn']])
def pool(rows):
    """distinct non-dominated subset (in normalised objective space) of a pooled set of front rows"""
    rows = uniq(rows)
    if not rows: return []
    mk = pareto_front(np.array([r['Fn'] for r in rows])); return [r for r, k in zip(rows, mk) if k]
