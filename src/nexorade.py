# Copyright (c) 2026 Nitipong Praphaphankul. MIT License (see LICENSE).
"""nexorade.py -- reciprocal frames generated from a tiling: every face carries one fan, every edge one straight member.

Construction in plan. A face with centre c (centroid of its edge midpoints) has an engagement circle of radius
r = lam * R, R = mean distance from c to the edge midpoints. The member on an edge shared by two faces is the
internal common tangent of their two circles, so it is straight for any pair of ratios; the member on a boundary
edge is the tangent through its outer support point. Consecutive members of a face meet at the engagement
points: there the end of one member rests on the next one, with the two axes ecc apart along the surface normal.
Points are then lifted onto the surface. Each member carries ONE section group.

square(...), hexagonal(...), dome(...) return an RFModel; check(model) verifies the construction.
"""
import numpy as np
from reciprocal_geom import RFModel


def _tangent(cA, rA, cB, rB, s=1.0):
    """Internal common tangent of two circles (rB = 0: tangent from the point cB): unit direction and a point."""
    u = cB - cA; d = np.linalg.norm(u); u = u / d; q = (rA + rB) / d
    if q >= 1: raise ValueError('engagement circles overlap')
    n = -s * q * u + np.sqrt(1 - q * q) * np.array([-u[1], u[0]]); t = np.array([n[1], -n[0]]); t = t if t @ u > 0 else -t
    return t, cA - s * rA * n


def _meet(l, m):
    a = np.linalg.solve(np.c_[l[0], -m[0]], m[1] - l[1]); return l[1] + a[0] * l[0]


def build(V, faces, lam, edge_group, ecc, z, normal, boundary=None, free=lambda e: False):
    """V: vertex key -> plan coordinates; faces: counter-clockwise vertex keys; lam: ratio per face;
    edge_group: edge (frozenset) -> any hashable label; z, normal: surface; boundary: edge -> outer point;
    free: True for boundary edges whose outer point is not a support. Returns the model and the outer nodes."""
    mid = lambda e: 0.5 * sum(np.asarray(V[k], float) for k in e)
    lift = lambda p: np.array([p[0], p[1], z(p)]); E = [[frozenset((f[k], f[(k + 1) % len(f)])) for k in range(len(f))] for f in faces]
    c = [np.mean([mid(e) for e in es], 0) for es in E]; r = [l * np.mean([np.linalg.norm(mid(e) - q) for e in es]) for es, q, l in zip(E, c, lam)]
    own = {}
    for f, es in enumerate(E):
        for e in es: own.setdefault(e, []).append(f)
    out = {e: np.asarray(boundary(e) if boundary else mid(e), float) for e, fs in own.items() if len(fs) == 1}
    line = {e: _tangent(c[fs[0]], r[fs[0]], *((c[fs[1]], r[fs[1]]) if len(fs) == 2 else (out[e], 0.0))) for e, fs in own.items()}
    m = RFModel(); at = {}                                            # (edge, face) -> [inner bearing, tip]: node, position on the member
    for f, es in enumerate(E):
        n = len(es)
        for k in range(n):
            a, b = es[k], es[(k + 1) % n]; p = _meet(line[a], line[b]); w = {}
            for e in (a, b):                                          # distance travelled towards this face; the farther crossing is the tip
                t = line[e][0] * (1 if own[e][0] != f else -1); g = es[(es.index(e) - 1) % n] if e == a else es[(es.index(e) + 1) % n]
                w[e] = t @ p - t @ _meet(line[e], line[g])
            assert (w[a] > 0) != (w[b] > 0), 'fan is not closed'
            tip, low = (a, b) if w[a] > 0 else (b, a); x, v = lift(p), 0.5 * ecc * np.asarray(normal(p), float)
            i, j = m.add_node(x + v), m.add_node(x - v); m.elements.append(dict(i=i, j=j, kind='link', group=None)); m.load_idx.append(i)
            at.setdefault((tip, f), {})['tip'] = (i, p); at.setdefault((low, f), {})['low'] = (j, p)
    lab = sorted({edge_group(e) for e in own}, key=str); gid = {g: k for k, g in enumerate(lab)}; outer = {}; m.gap = []
    for q, (e, fs) in enumerate(own.items()):
        A = at[e, fs[0]]; ch = [A['tip'], A['low']]
        if len(fs) == 2: B = at[e, fs[1]]; ch += [B['low'], B['tip']]
        else:
            o = m.add_node(lift(out[e])); outer[e] = o; ch.append((o, out[e]))
            if not free(e): m.support_idx.add(o)
        s = [line[e][0] @ p for _, p in ch]; m.gap.append(min(np.diff(s)))
        for (i, _), (j, _) in zip(ch[:-1], ch[1:]): m.elements.append(dict(i=i, j=j, kind='beam', group=gid[edge_group(e)], member_id=q))
    m.n_groups = len(lab); m.group_labels = lab; m.n_members = len(own)
    return m, outer


def _finish(m, kind, span, area, q, ecc, **kw):
    m.meta = dict(kind=kind, span=span, area=area, load_kN_m2=q, load_per_node=-1e3 * q * area / len(m.load_idx), ecc=ecc, **kw); return m


def square(n=5, cell=2.0, lam=0.25, ecc_ratio=0.07, q=1.0):
    """n x n square faces; groups = orbits of the four-fold rotation."""
    V = {(i, j): (cell * i, cell * j) for i in range(n + 1) for j in range(n + 1)}; F = [((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)) for i in range(n) for j in range(n)]
    def orbit(e):
        o = []
        for _ in range(4): e = frozenset((n - j, i) for i, j in e); o.append(tuple(sorted(e)))
        return min(o)
    m, _ = build(V, F, [lam] * len(F), orbit, ecc_ratio * cell, lambda p: 0.0, lambda p: (0, 0, 1))
    return _finish(m, 'square', n * cell, (n * cell) ** 2, q, ecc_ratio * cell, lam=lam)


def _polar(sect, rings, polygon, a):
    """Triangulated disc of `sect` sectors: ring i holds sect * i vertices, on a circle or on a polygon."""
    V = {(0, 0): np.zeros(2)}; d = lambda s: np.array([np.cos(2 * np.pi * s / sect), np.sin(2 * np.pi * s / sect)])
    for i in range(1, rings + 1):
        for k in range(sect * i):
            s, t = divmod(k, i); V[i, k] = a * i / rings * ((1 - t / i) * d(s) + t / i * d(s + 1) if polygon else d(k / i))
    F, fr = [], []
    for i in range(1, rings + 1):
        for s in range(sect):
            o, p = lambda t: (i, (s * i + t) % (sect * i)), lambda t: (i - 1, (s * (i - 1) + t) % max(1, sect * (i - 1)))
            for t in range(i): F.append((p(t), o(t), o(t + 1))); fr.append(i - 1)
            for t in range(i - 1): F.append((p(t), o(t + 1), p(t + 1))); fr.append(i - 1)
    def group(e):
        (i, k), (j, l) = sorted(e)
        if i == j: return (i, 'ring')
        s, t = divmod(l, j); return (j, 'rib' if i == 0 or k == (s * i + t) % (sect * i) else 'diagonal')
    return V, F, fr, group


def hexagonal(rings=3, edge=2.0, lam=0.25, ecc_ratio=0.07, q=1.0):
    V, F, fr, g = _polar(6, rings, True, rings * edge); m, _ = build(V, F, [lam] * len(F), g, ecc_ratio * edge, lambda p: 0.0, lambda p: (0, 0, 1))
    return _finish(m, 'hexagonal', 2 * rings * edge - edge / 2, 1.5 * np.sqrt(3) * (rings * edge) ** 2, q, ecc_ratio * edge, lam=lam)


def dome(lam=(0.25,) * 3, sect=6, span=18.5, rise=3.15, ecc_ratio=0.07, q=1.0):
    """Spherical cap; one ratio per ring of fans; pins on the springing circle."""
    R = len(lam); a = span / 2; Rs = (a * a + rise * rise) / (2 * rise); V, F, fr, g = _polar(sect, R, False, a); z = lambda p: rise - Rs + np.sqrt(max(Rs ** 2 - p[0] ** 2 - p[1] ** 2, 0))
    def bnd(e): p = 0.5 * sum(V[k] for k in e); return p * a / np.linalg.norm(p)
    m, _ = build(V, F, [lam[i] for i in fr], g, ecc_ratio * a / R, z, lambda p: np.array([p[0], p[1], z(p) - rise + Rs]) / Rs, bnd)
    return _finish(m, 'dome', span, np.pi * a * a, q, ecc_ratio * a / R, lam=list(lam), rise=rise)


def check(m):
    """Largest bend of a member in plan (deg), largest bend in space (deg), smallest bearing spacing (m), members per group."""
    T = np.array(m.nodes, float); P = T.copy()
    for e in m.elements:
        if e['kind'] == 'link': P[e['i']] = P[e['j']] = 0.5 * (T[e['i']] + T[e['j']])
    K = {}
    for e in m.elements:
        if e['kind'] == 'beam': K.setdefault(e['member_id'], []).append(e)
    def bend(X, v):
        s = np.array([X[e['j']] - X[e['i']] for e in v]); s /= np.linalg.norm(s, axis=1)[:, None]; return max([0] + [np.degrees(np.arccos(np.clip(a @ b, -1, 1))) for a, b in zip(s[:-1], s[1:])])
    assert all(len({e['group'] for e in v}) == 1 for v in K.values()) and len(K) == m.n_members
    # in plan the bearing pair coincides exactly only where the normal is vertical, so plan bends use the mid-points
    return dict(plan=max(bend(P * [1, 1, 0], v) for v in K.values()), space=max(bend(T, v) for v in K.values()), axis=max(bend(P, v) for v in K.values()), gap=float(min(m.gap)), members=len(K),
                per_group=np.bincount([v[0]['group'] for v in K.values()], minlength=m.n_groups).tolist())


if __name__ == '__main__':
    for f in (square, hexagonal, dome): print(f.__name__, check(f()))
