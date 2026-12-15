"""OpenFOAM polyMesh -> finite-volume geometry (numpy, CPU; done once per case)."""
import os, time, numpy as np
from . import foamio

class Mesh:
    def __init__(self, case, verbose=True):
        t0 = time.time()
        pm = os.path.join(case, 'constant', 'polyMesh')
        pts, _ = foamio.read_list(os.path.join(pm, 'points'), 3)
        foff, flab = foamio.read_faces(os.path.join(pm, 'faces'))
        own, _ = foamio.read_list(os.path.join(pm, 'owner'), 1, '<i4')
        nei, _ = foamio.read_list(os.path.join(pm, 'neighbour'), 1, '<i4')
        self.patches = foamio.read_boundary(os.path.join(pm, 'boundary'))
        nF, nIF = len(own), len(nei)
        nC = int(own.max()) + 1
        self.nC, self.nF, self.nIF = nC, nF, nIF
        self.own, self.nei = own.astype(np.int32), nei.astype(np.int32)
        foff = foff.astype(np.int64)
        self.points, self.foff, self.flab = pts, foff, flab
        nv = np.diff(foff)

        # --- face centres and area vectors (OpenFOAM: triangle fan about the vertex average) ----------
        fid = np.repeat(np.arange(nF), nv)
        P = pts[flab]
        fC0 = np.empty((nF, 3))
        for c in range(3):
            fC0[:, c] = np.bincount(fid, P[:, c], nF) / nv
        nxt = np.arange(len(flab)) + 1
        nxt[foff[1:] - 1] = foff[:-1]                      # last vertex of each face -> its first
        Pn = pts[flab[nxt]]
        Fc = fC0[fid]
        n = np.cross(Pn - P, Fc - P)
        a = np.linalg.norm(n, axis=1)
        c3 = P + Pn + Fc
        Sf = np.empty((nF, 3)); Cf = np.empty((nF, 3))
        sumA = np.bincount(fid, a, nF)
        for c in range(3):
            Sf[:, c] = 0.5 * np.bincount(fid, n[:, c], nF)
            Cf[:, c] = np.bincount(fid, a * c3[:, c], nF) / (3.0 * np.maximum(sumA, 1e-300))
        tri = nv == 3
        if tri.any():                                       # triangles: exact formulas
            i0 = foff[:-1][tri]
            p0, p1, p2 = pts[flab[i0]], pts[flab[i0 + 1]], pts[flab[i0 + 2]]
            Cf[tri] = (p0 + p1 + p2) / 3.0
            Sf[tri] = 0.5 * np.cross(p1 - p0, p2 - p0)
        del P, Pn, Fc, n, a, c3, fid

        # --- cell centres and volumes (pyramids from an estimated centre) ------------------------------
        nfc = np.bincount(own, minlength=nC) + np.bincount(nei, minlength=nC)
        cEst = np.empty((nC, 3))
        for c in range(3):
            cEst[:, c] = (np.bincount(own, Cf[:, c], nC) + np.bincount(nei, Cf[:, c][:nIF], nC)) / nfc
        pvo = np.einsum('ij,ij->i', Sf, Cf - cEst[own])
        pvn = -np.einsum('ij,ij->i', Sf[:nIF], Cf[:nIF] - cEst[nei])
        V = np.bincount(own, pvo, nC) + np.bincount(nei, pvn, nC)
        C = np.empty((nC, 3))
        for c in range(3):
            pco = 0.75 * Cf[:, c] + 0.25 * cEst[own, c]
            pcn = 0.75 * Cf[:nIF, c] + 0.25 * cEst[nei, c]
            C[:, c] = (np.bincount(own, pvo * pco, nC) + np.bincount(nei, pvn * pcn, nC)) / V
        V /= 3.0
        self.Sf, self.Cf, self.C, self.V = Sf, Cf, C, V
        self.magSf = np.linalg.norm(Sf, axis=1)
        nhat = Sf / np.maximum(self.magSf, 1e-300)[:, None]

        # --- interpolation weights, delta coefficients, non-orthogonal correction vectors --------------
        d = C[nei] - C[own[:nIF]]
        sfo = np.abs(np.einsum('ij,ij->i', Sf[:nIF], Cf[:nIF] - C[own[:nIF]]))
        sfn = np.abs(np.einsum('ij,ij->i', Sf[:nIF], C[nei] - Cf[:nIF]))
        self.w = sfn / (sfo + sfn)                                   # weight of the OWNER value
        magd = np.linalg.norm(d, axis=1)
        nd = np.einsum('ij,ij->i', nhat[:nIF], d)
        self.deltaCoeffs = 1.0 / magd
        self.nonOrthDeltaCoeffs = 1.0 / np.maximum(nd, 0.05 * magd)
        self.nonOrthCorr = nhat[:nIF] - d * self.nonOrthDeltaCoeffs[:, None]
        # boundary faces: delta is the normal distance cell centre -> face
        db = np.einsum('ij,ij->i', nhat[nIF:], Cf[nIF:] - C[own[nIF:]])
        self.bDelta = 1.0 / np.maximum(db, 1e-300)                   # patch deltaCoeffs
        self.nhat = nhat
        for p in self.patches:
            p['slice'] = slice(p['startFace'], p['startFace'] + p['nFaces'])
            p['bslice'] = slice(p['startFace'] - nIF, p['startFace'] - nIF + p['nFaces'])
        if verbose:
            print('mesh: %d cells, %d faces (%d internal), %d patches, volume %.6g m^3, read in %.1f s'
                  % (nC, nF, nIF, len(self.patches), V.sum(), time.time() - t0))
            ang = np.degrees(np.arccos(np.clip(nd / magd, -1, 1)))
            print('      non-orthogonality max %.2f deg, mean %.2f deg; min volume %.3g' % (ang.max(), ang.mean(), V.min()))

    def patch(self, name):
        for p in self.patches:
            if p['name'] == name:
                return p
        raise KeyError(name)


def _closest_dist_tri(p, a, b, c):
    """distance from points p to triangles (a, b, c), all (n, 3) arrays (Ericson's closest-point regions)"""
    ab, ac, ap = b - a, c - a, p - a
    d1 = np.einsum('ij,ij->i', ab, ap); d2 = np.einsum('ij,ij->i', ac, ap)
    bp = p - b
    d3 = np.einsum('ij,ij->i', ab, bp); d4 = np.einsum('ij,ij->i', ac, bp)
    cq = p - c
    d5 = np.einsum('ij,ij->i', ab, cq); d6 = np.einsum('ij,ij->i', ac, cq)
    vc = d1 * d4 - d3 * d2; vb = d5 * d2 - d1 * d6; va = d3 * d6 - d5 * d4
    eps = 1e-300
    t_ab = d1 / np.where(np.abs(d1 - d3) > eps, d1 - d3, 1.0)
    t_ac = d2 / np.where(np.abs(d2 - d6) > eps, d2 - d6, 1.0)
    t_bc = (d4 - d3) / np.where(np.abs((d4 - d3) + (d5 - d6)) > eps, (d4 - d3) + (d5 - d6), 1.0)
    den = va + vb + vc
    den = np.where(np.abs(den) > eps, den, 1.0)
    conds = [(d1 <= 0) & (d2 <= 0), (d3 >= 0) & (d4 <= d3), (vc <= 0) & (d1 >= 0) & (d3 <= 0), (d6 >= 0) & (d5 <= d6),
             (vb <= 0) & (d2 >= 0) & (d6 <= 0), (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)]
    cands = [a, b, a + ab * t_ab[:, None], c, a + ac * t_ac[:, None], b + (c - b) * t_bc[:, None]]
    q = a + ab * (vb / den)[:, None] + ac * (vc / den)[:, None]
    for cond, cand in zip(reversed(conds), reversed(cands)):
        q = np.where(cond[:, None], cand, q)
    return np.linalg.norm(p - q, axis=1)


def near_wall_dist(m, wall_faces):
    """OpenFOAM's nearWallDist: for every wall face, the distance from its cell centre to the nearest point of that
    face or of any wall face sharing a vertex with it.  wall_faces: global face indices.  Returns y per wall face."""
    wf = np.asarray(wall_faces)
    nW = len(wf)
    foff, flab = m.foff, m.flab
    nv = (foff[wf + 1] - foff[wf]).astype(np.int64)
    # (wall face, vertex) incidence
    fidx = np.repeat(np.arange(nW), nv)
    start = np.repeat(foff[wf], nv); k = np.arange(nv.sum()) - np.repeat(np.cumsum(nv) - nv, nv)
    vid = flab[start + k]
    # wall faces around each vertex
    order = np.argsort(vid, kind='stable')
    vs, fs = vid[order], fidx[order]
    uniq, first, cnt = np.unique(vs, return_index=True, return_counts=True)
    pos = np.searchsorted(uniq, vid)                    # for each (face, vertex): row in uniq
    n_at = cnt[pos]
    src = np.repeat(fidx, n_at)                         # face i
    off = np.arange(n_at.sum()) - np.repeat(np.cumsum(n_at) - n_at, n_at)
    dst = fs[np.repeat(first[pos], n_at) + off]         # face j sharing that vertex (includes i itself)
    pair = np.unique(src.astype(np.int64) * nW + dst)
    src, dst = (pair // nW).astype(np.int64), (pair % nW).astype(np.int64)
    C = m.C[m.own[wf]]
    y = np.full(nW, np.inf)
    CH = 400000
    for a0 in range(0, len(src), CH):
        s_, d_ = src[a0:a0 + CH], dst[a0:a0 + CH]
        g = wf[d_]
        n = (foff[g + 1] - foff[g]).astype(np.int64)
        rep = np.repeat(np.arange(len(g)), n)
        kk = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
        base = np.repeat(foff[g], n)
        pa = m.points[flab[base + kk]]
        pb = m.points[flab[base + (kk + 1) % np.repeat(n, n)]]
        pc = m.Cf[g][rep]                                # fan about the face centre, like face::nearestPoint
        d = _closest_dist_tri(C[s_][rep], pa, pb, pc)
        np.minimum.at(y, s_[rep], d)
    return y
