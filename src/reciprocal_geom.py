# Copyright (c) 2026 Nitipong Praphaphankul. MIT License (see LICENSE).
"""Reciprocal-frame model: container for nodes, members and bearing links, the fan unit, and assembly into a Frame3D.
Each bearing is a short vertical link between the two members, whose length is the eccentricity of their axes. The larger frames
are generated in nexorade.py."""
import itertools
import numpy as np
from frame3d import Frame3D, transformation_matrix, local_stiffness
from sections import E_STEEL, G_STEEL, RHO_STEEL, CHS_CATALOG, N_SECTIONS

LINK_SECTION = dict(A=3e-3, Iy=3e-6, Iz=3e-6, J=6e-6, mass_per_len=RHO_STEEL * 3e-3)




def _local_basis(support_pts):
    """Best-fit-plane orthonormal basis (e1, e2, e3=normal) via SVD, and
    centroid. e3 is oriented to have a non-negative global-Z component
    where possible (falls back to +X) so the eccentricity offset is a
    consistent 'up'."""
    pts = np.asarray(support_pts, dtype=float)
    c = pts.mean(axis=0)
    q = pts - c
    if pts.shape[0] >= 3:
        _, _, Vt = np.linalg.svd(q, full_matrices=False)
        e1, e2, e3 = Vt[0], Vt[1], Vt[2]
    else:
        e1 = q[1] - q[0]
        e1 = e1 / np.linalg.norm(e1)
        tmp = np.array([0, 0, 1.0]) if abs(e1[2]) < 0.9 else np.array([1.0, 0, 0])
        e3 = np.cross(e1, tmp)
        e3 = e3 / np.linalg.norm(e3)
        e2 = np.cross(e3, e1)
    if e3[2] < 0:
        e3 = -e3
        e2 = -e2
    # ensure right-handed
    if np.dot(np.cross(e1, e2), e3) < 0:
        e2 = -e2
    return c, e1, e2, e3


def pinwheel_fan(support_pts, lam, ecc, chirality=-1):
    """Build one n-beam mutually-supporting rotor from n support points.

    Returns a dict with LOCAL 0-based node list/elements:
      nodes: (M,3) array
      elements: list of (i, j, kind, beam_id)   kind in {'beam','link'}
      support_idx: list of n indices (S_k nodes)
      load_idx: list of n indices (X_k 'upper' engagement nodes)
      t_realized: list of n realised engagement fractions (for reporting)
      R_mean: mean support radius (characteristic fan size)
    """
    n = len(support_pts)
    assert n >= 3
    c, e1, e2, e3 = _local_basis(support_pts)
    S3 = np.asarray(support_pts, dtype=float)
    p2 = np.array([[(S3[k] - c) @ e1, (S3[k] - c) @ e2] for k in range(n)])

    R = np.linalg.norm(p2, axis=1)
    R_mean = R.mean()
    r_e = lam * R_mean
    theta = np.arctan2(p2[:, 1], p2[:, 0])
    alpha = np.arccos(np.clip(r_e / R, -1, 1))
    tpt_theta = theta - chirality * alpha
    T = r_e * np.stack([np.cos(tpt_theta), np.sin(tpt_theta)], axis=1)
    D = T - p2
    D = D / np.linalg.norm(D, axis=1, keepdims=True)

    def line_intersect(p_a, d_a, p_b, d_b):
        A = np.array([[d_a[0], -d_b[0]], [d_a[1], -d_b[1]]])
        rhs = p_b - p_a
        s, _ = np.linalg.solve(A, rhs)
        return p_a + s * d_a

    X = np.zeros((n, 2))
    for k in range(n):
        kp1 = (k + 1) % n
        X[k] = line_intersect(p2[k], D[k], p2[kp1], D[kp1])

    t_realized = []
    for k in range(n):
        kp1 = (k + 1) % n
        len_beam_kp1 = np.linalg.norm(X[kp1] - p2[kp1])
        len_to_conn = np.linalg.norm(X[k] - p2[kp1])
        t_realized.append(float(len_to_conn / max(len_beam_kp1, 1e-12)))

    def to3(pt2):
        return c + pt2[0] * e1 + pt2[1] * e2

    nodes = []
    elements = []
    support_idx = []
    load_idx = []

    # support nodes
    for k in range(n):
        nodes.append(to3(p2[k]))
        support_idx.append(len(nodes) - 1)

    # engagement node pairs (upper=tip of beam k, lower=interior of beam k+1)
    upper_idx = [None] * n
    lower_idx = [None] * n
    for k in range(n):
        base = to3(X[k])
        nodes.append(base + (ecc / 2.0) * e3)
        upper_idx[k] = len(nodes) - 1
        nodes.append(base - (ecc / 2.0) * e3)
        lower_idx[k] = len(nodes) - 1
        elements.append((upper_idx[k], lower_idx[k], 'link', None))

    # beam elements: beam k = S_k -> lower[k-1] -> upper[k]
    for k in range(n):
        km1 = (k - 1) % n
        elements.append((support_idx[k], lower_idx[km1], 'beam', k))
        elements.append((lower_idx[km1], upper_idx[k], 'beam', k))
        load_idx.append(upper_idx[k])

    return dict(nodes=nodes, elements=elements, support_idx=support_idx,
                load_idx=load_idx, t_realized=t_realized, R_mean=R_mean,
                n=n)


class RFModel:
    def __init__(self):
        self.nodes = []       # list of (x,y,z)
        self.elements = []    # list of dict(i,j,kind,group)
        self.support_idx = set()
        self.load_idx = []
        self.meta = {}
        self.n_groups = 0

    def add_node(self, xyz):
        self.nodes.append(tuple(xyz))
        return len(self.nodes) - 1

    def merge_fan(self, fan, node_id_map, group_fn):
        """Merge a local pinwheel_fan() dict into this model.
        node_id_map: dict local_idx -> global_idx for the n support nodes
        (already registered); other (engagement/link) nodes are new.
        group_fn(local_beam_id) -> group id (int) for beam elements.
        """
        n = fan['n']
        local_to_global = {}
        for k in range(n):
            local_to_global[fan['support_idx'][k]] = node_id_map[k]
        # add remaining (engagement) nodes as new global nodes
        for li in range(len(fan['nodes'])):
            if li in local_to_global:
                continue
            gi = self.add_node(fan['nodes'][li])
            local_to_global[li] = gi
        for (i, j, kind, beam_id) in fan['elements']:
            gi, gj = local_to_global[i], local_to_global[j]
            grp = group_fn(beam_id) if kind == 'beam' else None
            self.elements.append(dict(i=gi, j=gj, kind=kind, group=grp))
        for li in fan['load_idx']:
            self.load_idx.append(local_to_global[li])
        return local_to_global


def build_frame(model: RFModel, group_section, link_section=None,
                 load_per_node=-1000.0, E=E_STEEL, G=G_STEEL,
                 fix_torsion_at_supports=True):
    """Build a solvable Frame3D from an RFModel + a group->CHS-props map.

    group_section: dict group_id -> section-props dict (A, Iy, Iz, J)
    """
    if link_section is None:
        link_section = LINK_SECTION
    frm = Frame3D()
    for xyz in model.nodes:
        frm.add_node(*xyz)
    for e in model.elements:
        if e['kind'] == 'link':
            sp = link_section
        else:
            sp = group_section[e['group']]
        frm.add_element(e['i'], e['j'], E, G, sp['A'], sp['Iy'], sp['Iz'], sp['J'])
    # Per-model override (ADDITIVE, backward compatible: no pre-existing
    # generator sets this meta key, so every previously-built model keeps the
    # (0,1,2,3) default exactly).  rf_dome2 sets it False because fixing the
    # GLOBAL-x rotation dof (dof 3) at every support is not invariant under
    # rotation about the dome axis, and so would artificially break the
    # C_n symmetry of an otherwise exactly axisymmetric model; a genuine PIN
    # (three translational restraints) is both the correct idealisation of a
    # springing ring bearing on a ring beam and the only rotation-equivariant
    # support condition.
    _meta = getattr(model, 'meta', None) or {}
    fix_t = _meta.get('fix_torsion_at_supports', fix_torsion_at_supports)
    for ni in model.support_idx:
        dofs = (0, 1, 2, 3) if fix_t else (0, 1, 2)
        frm.fix(ni, dofs=dofs)
    for ni in model.load_idx:
        frm.add_load(ni, fz=load_per_node)
    return frm


def fan_unit(n_beams, R, lam, ecc_ratio=0.06, single_group=True, load_per_node=-2200.0):
    """Fan unit: n beams that rest on one another, supported at their outer ends and loaded at the bearings."""
    theta = np.linspace(0, 2 * np.pi, n_beams, endpoint=False)
    support_pts = [(R * np.cos(t), R * np.sin(t), 0.0) for t in theta]
    ecc = ecc_ratio * R
    fan = pinwheel_fan(support_pts, lam, ecc)

    model = RFModel()
    node_id_map = {}
    for k in range(n_beams):
        gi = model.add_node(support_pts[k])
        node_id_map[k] = gi
        model.support_idx.add(gi)

    def group_fn(beam_id):
        return 0 if single_group else beam_id

    local_to_global = model.merge_fan(fan, node_id_map, group_fn)
    mid_counter = itertools.count(1)
    beam_elems_idx = [idx for idx, e in enumerate(model.elements) if e['kind'] == 'beam']
    for a_idx, b_idx in zip(beam_elems_idx[0::2], beam_elems_idx[1::2]):
        mid = next(mid_counter)
        model.elements[a_idx]['member_id'] = mid
        model.elements[b_idx]['member_id'] = mid

    model.n_groups = 1 if single_group else n_beams
    model.meta = dict(kind='fan_unit', n_beams=n_beams, R=R, lam=lam,
                       t_realized=fan['t_realized'], ecc=ecc,
                       load_per_node=load_per_node)
    return model


# lookup helpers
def element_geom_cache(model):
    nodes = np.array(model.nodes)
    cache = []
    for e in model.elements:
        T, L = transformation_matrix(nodes[e['i']], nodes[e['j']])
        dofs = [e['i'] * 6 + d for d in range(6)] + [e['j'] * 6 + d for d in range(6)]
        cache.append(dict(T=T, L=L, dofs=dofs, group=e['group'], kind=e['kind']))
    return cache


def group_element_indices(model):
    groups = {}
    for idx, e in enumerate(model.elements):
        if e['kind'] == 'beam':
            groups.setdefault(e['group'], []).append(idx)
    return groups
