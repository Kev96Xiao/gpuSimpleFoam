"""GPU-native steady incompressible RANS solver (SIMPLEC, k-omega SST with wall functions) on an OpenFOAM polyMesh.

Everything inside the iteration loop lives in GPU (device) memory; nothing is copied to the CPU per iteration.
The discretisation follows OpenFOAM's simpleFoam so that results can be compared field by field:
  convection  bounded Gauss linearUpwindV (U), bounded Gauss upwind (k, omega)
  gradients   Gauss linear, optionally cellLimited
  laplacian   Gauss linear corrected / limited corrected
"""
import os, time, numpy as np, cupy as cp, cupyx, cupyx.scipy.sparse as csp
from .mesh import Mesh
from . import foamio
from .amg import AMG

# k-omega SST constants (Menter 2003, as in OpenFOAM)
AK1, AK2, AW1, AW2 = 0.85, 1.0, 0.5, 0.856
G1, G2, B1, B2, BSTAR, A1, B1C, C1 = 5.0 / 9.0, 0.44, 0.075, 0.0828, 0.09, 0.31, 1.0, 10.0
CMU, KAPPA, E_WALL = 0.09, 0.41, 9.8
SMALL = 1e-15

FIXED, ZEROGRAD, INOUT, SLIP = 0, 1, 2, 3
_KIND = {'fixedValue': FIXED, 'noSlip': FIXED, 'movingWallVelocity': FIXED, 'rotatingWallVelocity': FIXED,
         'zeroGradient': ZEROGRAD, 'inletOutlet': INOUT, 'slip': SLIP, 'symmetry': SLIP, 'symmetryPlane': SLIP,
         'kqRWallFunction': ZEROGRAD, 'omegaWallFunction': FIXED, 'nutkWallFunction': FIXED, 'nutUSpaldingWallFunction': FIXED, 'calculated': ZEROGRAD}


class Solver:
    def __init__(self, case, tname, nu, relax, n_nonorth=0, lap_limit=1.0, limit_grad=('U',), p_reltol=0.01,
                 amg=True, amg_rebuild=50, upwind_iters=0, verbose=True, lean=False,
                 wall_dist=None):
        self.case, self.nu, self.relax = case, nu, relax
        self.n_nonorth, self.lap_limit, self.limit_grad, self.p_reltol = n_nonorth, lap_limit, set(limit_grad), p_reltol
        self.lean = lean
        self.wall_dist_file = wall_dist
        m = self.m = Mesh(case, verbose)
        nC, nF, nIF = m.nC, m.nF, m.nIF
        nB = self.nB = nF - nIF
        self.nC, self.nF, self.nIF = nC, nF, nIF
        g = cp.asarray
        self.own, self.nei, self.bown = g(m.own[:nIF]), g(m.nei), g(m.own[nIF:])
        self.Sf, self.magSf, self.Cf, self.C, self.V = g(m.Sf), g(m.magSf), g(m.Cf), g(m.C), g(m.V)
        self.w, self.ndc, self.corrVec, self.bDelta = g(m.w), g(m.nonOrthDeltaCoeffs), g(m.nonOrthCorr), g(m.bDelta)
        self.bn = g(m.nhat[nIF:]); self.bS = self.magSf[nIF:]
        self.gS = self.magSf[:nIF] * self.ndc                       # |Sf| * delta coefficient
        one = cp.ones
        ar = cp.arange
        self.Mb = csp.csr_matrix((one(nB), (self.bown, ar(nB))), shape=(nC, nB))
        if not lean:
            self._reference_structures(m, nC, nIF, g)
        self._read_fields(tname)
        self._wall_setup()
        self.it = 0
        self.timers = {}
        self.amg = AMG(verbose=verbose) if amg else None
        self.amg_rebuild, self.amg_built_at = amg_rebuild, -10 ** 9
        self.upwind_iters = upwind_iters

    def _reference_structures(self, m, nC, nIF, g):
        """sparse matrices used by the plain-CuPy reference implementation (memory hungry)"""
        # face -> cell sums as sparse matrices (GPU SpMV): owner side, neighbour side, boundary
        self.Mo = csp.csr_matrix((cp.ones(nIF), (self.own, cp.arange(nIF))), shape=(nC, nIF))
        self.Mn = csp.csr_matrix((cp.ones(nIF), (self.nei, cp.arange(nIF))), shape=(nC, nIF))
        # CSR pattern shared by all matrices; data layout = [diag | lower | upper] permuted
        rows = np.concatenate([np.arange(nC), m.nei, m.own[:nIF]]).astype(np.int64)
        cols = np.concatenate([np.arange(nC), m.own[:nIF], m.nei]).astype(np.int64)
        order = np.lexsort((cols, rows))
        self.perm = g(order)                                         # csr_data = ldu_data[perm]
        self.indices = g(cols[order].astype(np.int32))
        indptr = np.zeros(nC + 1, np.int32); np.cumsum(np.bincount(rows, minlength=nC), out=indptr[1:])
        self.indptr = g(indptr)
        self.offdiag_mask = g((rows != cols)[order])

    # ------------------------------------------------------------------ fields and boundary conditions
    def _read_fields(self, tname):
        m, nB, nIF = self.m, self.nB, self.nIF
        tdir = os.path.join(self.case, tname)
        self.btype, self.bval = {}, {}
        self.rawbc = {}
        def load(name, ncomp):
            d = foamio.read_field(os.path.join(tdir, name))
            kind, v = d['internal']
            a = np.empty((m.nC, ncomp) if ncomp > 1 else m.nC)
            a[...] = v
            bt = np.full(nB, ZEROGRAD, np.int8); bv = np.zeros((nB, ncomp) if ncomp > 1 else nB)
            self.rawbc[name] = d['boundary']
            for p in m.patches:
                e = d['boundary'].get(p['name'])
                if e is None:                                       # patterns "(a|b.*)" and patch groups
                    import re as _re
                    for k, x in d['boundary'].items():
                        kk = k.strip('"')
                        if _re.fullmatch(kk, p['name']) or kk in p.get('inGroups', '').replace('(', ' ').replace(')', ' ').split():
                            e = x
                    if e is None:
                        raise KeyError('no boundary entry for patch %s in %s' % (p['name'], name))
                    d['boundary'][p['name']] = e
                t = e['type'][1]
                if t not in _KIND:
                    raise NotImplementedError('boundary type %s (%s on %s)' % (t, name, p['name']))
                bt[p['bslice']] = _KIND[t]
                key = 'inletValue' if t == 'inletOutlet' else 'value'
                if t == 'rotatingWallVelocity':                     # U = -omega (Cf - origin) x axis, tangential part
                    org = np.asarray(e['origin'][1], float); ax = np.asarray(e['axis'][1], float); ax = ax / np.linalg.norm(ax)
                    om = float(e['omega'][1] if not isinstance(e['omega'][1], list) else e['omega'][1][-1])
                    sl = slice(p['startFace'], p['startFace'] + p['nFaces'])
                    Up = -om * np.cross(m.Cf[sl] - org, ax)
                    nh = m.nhat[sl]
                    bv[p['bslice']] = Up - nh * np.einsum('ij,ij->i', nh, Up)[:, None]
                elif _KIND[t] in (FIXED, INOUT):
                    if key in e:
                        bv[p['bslice']] = e[key][1]
                    elif t != 'noSlip':
                        raise ValueError('%s on %s needs %s' % (name, p['name'], key))
            return cp.asarray(a), bt, bv
        self.U, bt, bv = load('U', 3); self.btype['U'], self.bval['U'] = cp.asarray(bt), cp.asarray(bv)
        for n in ('p', 'k', 'omega', 'nut'):
            a, bt, bv = load(n, 1)
            setattr(self, n, a); self.btype[n], self.bval[n] = cp.asarray(bt), cp.asarray(bv)
        # slip acts as zero gradient on scalars
        for n in ('p', 'k', 'omega', 'nut'):
            self.btype[n] = cp.where(self.btype[n] == SLIP, ZEROGRAD, self.btype[n]).astype(cp.int8)
        try:
            d = foamio.read_field(os.path.join(tdir, 'phi'))
            phi = np.empty(m.nF); phi[:nIF] = d['internal'][1]
            for p in m.patches:
                v = d['boundary'][p['name']].get('value', ('uniform', 0.0))[1]
                phi[p['slice']] = v
            self.phi = cp.asarray(phi)
        except FileNotFoundError:
            self.phi = None
        self.is_wall = cp.asarray(np.concatenate([np.full(p['nFaces'], p['type'] == 'wall') for p in m.patches]))
        sp = np.concatenate([np.full(p['nFaces'], self.rawbc['nut'][p['name']]['type'][1] == 'nutUSpaldingWallFunction') for p in m.patches])
        self.spalding_b = cp.asarray(sp)
        self.nutb = cp.where(self.is_wall, self.bval['nut'], self.nut[self.bown])     # nut on boundary faces

    def _wall_setup(self):
        """Wall distance for every cell and the wall-function bookkeeping."""
        m, nIF = self.m, self.nIF
        from scipy.spatial import cKDTree
        wall = np.concatenate([np.full(p['nFaces'], p['type'] == 'wall') for p in m.patches])
        wf = np.flatnonzero(wall)                                    # boundary-face indices that are walls
        t0 = time.time()
        tree = cKDTree(m.Cf[nIF:][wf])
        dist, idx = tree.query(m.C, k=1, workers=-1)
        # refine with the true point-to-plane distance of the nearest face (exact for near-wall cells)
        nf = m.nhat[nIF:][wf][idx]
        dn = np.abs(np.einsum('ij,ij->i', m.C - m.Cf[nIF:][wf][idx], nf))
        y = np.maximum(np.where(dn > 0.5 * dist, dn, dist), 1e-12)
        cells = m.own[nIF:][wf]
        from .mesh import near_wall_dist
        ywall = np.maximum(near_wall_dist(m, wf + nIF), 1e-12)       # OpenFOAM's nearWallDist (not just the normal distance)
        self.ywall_normal_ratio = float(np.mean(ywall * m.bDelta[wf]))
        np.minimum.at(y, cells, ywall)
        src = 'nearest wall face (approximate)'
        if self.wall_dist_file and os.path.exists(self.wall_dist_file):   # OpenFOAM's exact distance (checkMesh -writeFields)
            y = np.maximum(np.array(foamio.read_field(self.wall_dist_file)['internal'][1], float), 1e-12)
            src = 'OpenFOAM wallDistance file'
        self.y = cp.asarray(y)
        self.wf = cp.asarray(wf); self.wcell = cp.asarray(cells); self.ywall = cp.asarray(ywall)
        self.wdelta = cp.asarray(m.bDelta[wf])                       # patch deltaCoeffs (1 / normal distance): for snGrad
        cnt = np.bincount(cells, minlength=m.nC)
        self.wweight = cp.asarray(1.0 / cnt[cells])                  # corner weights
        self.wallcells = cp.asarray(np.flatnonzero(cnt > 0))
        iswc = cnt > 0
        self.iswallcell = cp.asarray(iswc)
        # nnz masks for fixing omega in wall cells: entries in wall-cell rows / columns (off-diagonal)
        if not self.lean:
            rows = np.repeat(np.arange(m.nC), np.diff(cp.asnumpy(self.indptr)))
            cols = cp.asnumpy(self.indices)
            off = rows != cols
            self.fixrow = cp.asarray(off & iswc[rows]); self.fixcol = cp.asarray(off & iswc[cols] & ~iswc[rows])
        else:                                                        # internal faces that touch a wall cell
            o, n_ = m.own[:nIF], m.nei
            wo, wn = iswc[o], iswc[n_]
            self.fx_all = cp.asarray(np.flatnonzero(wo | wn).astype(np.int32))
            self.fx_a = cp.asarray(np.flatnonzero(wn & ~wo).astype(np.int32))    # neighbour fixed, owner free
            self.fx_b = cp.asarray(np.flatnonzero(wo & ~wn).astype(np.int32))    # owner fixed, neighbour free
        ypl = 11.0
        for _ in range(10):
            ypl = np.log(max(E_WALL * ypl, 1.0)) / KAPPA
        self.yPlusLam = ypl
        print('wall distance (%s): %d wall faces, %d wall cells, %.1f s' % (src, len(wf), int(iswc.sum()), time.time() - t0))

    # ------------------------------------------------------------------ basic operators
    def face(self, psi):
        """linear interpolation to internal faces"""
        if psi.ndim == 1:
            return self.w * psi[self.own] + (1 - self.w) * psi[self.nei]
        return self.w[:, None] * psi[self.own] + (1 - self.w)[:, None] * psi[self.nei]

    def fsum(self, fi, fb):
        """sum of face values into cells: +owner, -neighbour for internal faces, + boundary"""
        return self.Mo @ fi - self.Mn @ fi + self.Mb @ fb

    def bvalues_scalar(self, name, psi):
        """boundary values and the coefficient form  psi_b = vIC psi_P + vBC ;  snGrad = gIC psi_P + gBC"""
        bt, bv = self.btype[name], self.bval[name]
        pP = psi[self.bown]
        fixed = bt == FIXED
        if name in ('k', 'omega'):                                   # inletOutlet: fixed where the flow enters
            fixed = fixed | ((bt == INOUT) & (self.phi[self.nIF:] < 0))
        vIC = cp.where(fixed, 0.0, 1.0); vBC = cp.where(fixed, bv, 0.0)
        gIC = cp.where(fixed, -self.bDelta, 0.0); gBC = cp.where(fixed, self.bDelta * bv, 0.0)
        return vIC * pP + vBC, vIC, vBC, gIC, gBC

    def bvalues_U(self, U):
        bt, bv = self.btype['U'], self.bval['U']
        UP = U[self.bown]
        fixed = (bt == FIXED) | ((bt == INOUT) & (self.phi[self.nIF:] < 0))
        slip = bt == SLIP
        f3, s3 = fixed[:, None], slip[:, None]
        n = self.bn
        Uslip = UP - n * cp.sum(n * UP, axis=1)[:, None]
        diag = cp.abs(n)
        vIC = cp.where(f3, 0.0, cp.where(s3, 1.0 - diag, 1.0))
        Ub = cp.where(f3, bv, cp.where(s3, Uslip, UP))
        vBC = Ub - vIC * UP
        d = self.bDelta[:, None]
        gIC = cp.where(f3, -d, cp.where(s3, -d * diag, 0.0))
        sn = d * (Ub - UP)
        gBC = cp.where(f3 | s3, sn - gIC * UP, 0.0)
        return Ub, vIC, vBC, gIC, gBC

    def grad(self, psi, psib, limit=False):
        """Gauss linear gradient of a scalar; psib = boundary face values"""
        pf = self.face(psi)
        g = cp.empty((self.nC, 3))
        for c in range(3):
            g[:, c] = self.fsum(self.Sf[:self.nIF, c] * pf, self.Sf[self.nIF:, c] * psib)
        g /= self.V[:, None]
        if limit:
            g *= self._limiter(psi, psib, g)[:, None]
        return g

    def _limiter(self, psi, psib, g):
        """cellLimited (minmod, k = 1): keep face extrapolations within the min/max of the neighbours"""
        own, nei, bown, nIF = self.own, self.nei, self.bown, self.nIF
        mx = psi.copy(); mn = psi.copy()
        cupyx.scatter_max(mx, own, psi[nei]); cupyx.scatter_max(mx, nei, psi[own]); cupyx.scatter_max(mx, bown, psib)
        cupyx.scatter_min(mn, own, psi[nei]); cupyx.scatter_min(mn, nei, psi[own]); cupyx.scatter_min(mn, bown, psib)
        mx -= psi; mn -= psi
        lim = cp.ones(self.nC)
        def apply(cells, dvec):
            ext = cp.sum(dvec * g[cells], axis=1)
            mxc, mnc = mx[cells], mn[cells]
            r = cp.where(ext > mxc, mxc / cp.where(ext > mxc, ext, 1.0), cp.where(ext < mnc, mnc / cp.where(ext < mnc, ext, 1.0), 1.0))
            cupyx.scatter_min(lim, cells, r)
        apply(own, self.Cf[:nIF] - self.C[own]); apply(nei, self.Cf[:nIF] - self.C[nei])
        apply(bown, self.Cf[nIF:] - self.C[bown])
        return lim

    def gradU(self, U, Ub, limit=True):
        """tensor gradient g[cell, i, j] = d U_j / d x_i"""
        g = cp.empty((self.nC, 3, 3))
        for j in range(3):
            g[:, :, j] = self.grad(U[:, j], Ub[:, j], limit)
        return g

    def sn_corr(self, psi, gpsi, coef):
        """non-orthogonal correction of the face-normal gradient on internal faces (limited corrected `coef`)"""
        corr = cp.sum(self.corrVec * self.face(gpsi), axis=1)
        if coef < 1.0:
            sn = self.ndc * (psi[self.nei] - psi[self.own])
            lim = cp.clip(coef * cp.abs(sn) / ((1 - coef) * cp.abs(corr) + SMALL), 0.0, 1.0)
            corr *= lim
        return corr

    def csr(self, diag, lower, upper):
        data = cp.concatenate([diag, lower, upper])[self.perm]
        return csp.csr_matrix((data, self.indices, self.indptr), shape=(self.nC, self.nC))

    # ------------------------------------------------------------------ linear solvers
    @staticmethod
    def bicgstab(A, b, x, dinv, rtol, atol=1e-300, maxit=100):
        r = b - A @ x
        r0n = float(cp.sum(cp.abs(r)))
        if r0n == 0.0:
            return x, 0, 0.0, 0.0
        rh = r.copy(); rho = alpha = om = 1.0
        v = cp.zeros_like(b); p = cp.zeros_like(b)
        rn = r0n
        for i in range(1, maxit + 1):
            rho1 = float(cp.dot(rh, r))
            if rho1 == 0.0:
                break
            beta = (rho1 / rho) * (alpha / om)
            p = r + beta * (p - om * v)
            y = dinv * p
            v = A @ y
            alpha = rho1 / float(cp.dot(rh, v))
            s = r - alpha * v
            z = dinv * s
            t = A @ z
            tt = float(cp.dot(t, t))
            om = float(cp.dot(t, s)) / tt if tt > 0 else 0.0
            x = x + alpha * y + om * z
            r = s - om * t
            rho = rho1
            rn = float(cp.sum(cp.abs(r)))
            if rn <= max(rtol * r0n, atol) or om == 0.0:
                break
        return x, i, r0n, rn

    @staticmethod
    def jacobi(A, b, x, diag, rtol, maxit=50):
        """Jacobi sweeps: for an M-matrix with b >= 0 the iterates stay positive (unlike Krylov methods)"""
        dinv = 1.0 / diag
        r = b - A @ x
        r0n = float(cp.sum(cp.abs(r))); rn = r0n
        i = 0
        while i < maxit and rn > rtol * r0n and rn > 0:
            x = x + dinv * r
            r = b - A @ x
            rn = float(cp.sum(cp.abs(r))); i += 1
        return x, i, r0n, rn

    def bound(self, psi, pmin):
        """OpenFOAM's bound(): negative cells take the local average of the positive neighbours"""
        neg = psi < pmin
        if not bool(neg.any()):
            return psi
        pp = cp.maximum(psi, pmin)
        ms = self.magSf[:self.nIF]
        num = self.Mo @ (ms * self.face(pp)) + self.Mn @ (ms * self.face(pp)) + self.Mb @ (self.bS * pp[self.bown])
        den = self.Mo @ ms + self.Mn @ ms + self.Mb @ self.bS
        return cp.where(neg, cp.maximum(num / den, pmin), psi)

    def potential_init(self, ncorr=10):
        """potentialFoam: make the starting flux divergence-free and rebuild U from it"""
        nIF = self.nIF
        Ub = self.bvalues_U(self.U)[0]
        phi = cp.empty(self.nF)
        phi[:nIF] = cp.sum(self.Sf[:nIF] * self.face(self.U), axis=1); phi[nIF:] = cp.sum(self.Sf[nIF:] * Ub, axis=1)
        fixedp = self.btype['p'] == FIXED                                  # Phi = 0 where p is fixed
        off = self.gS
        diag = self.Mo @ off + self.Mn @ off + self.Mb @ cp.where(fixedp, self.bS * self.bDelta, 0.0)
        A = self.csr(diag, -off, -off)
        if self.amg is not None:
            self.amg.build(A); self.amg.set_fine(A, diag)
        Phi = cp.zeros(self.nC)
        div = self.fsum(phi[:nIF], phi[nIF:])
        for it in range(ncorr + 1):
            Pb = cp.where(fixedp, 0.0, Phi[self.bown])
            g = self.grad(Phi, Pb)
            fc = self.magSf[:nIF] * self.sn_corr(Phi, g, self.lap_limit)
            b = -div + self.fsum(fc, cp.zeros(self.nB))
            Phi, n, r0, r1 = self.pcg(A, b, Phi, self.amg if self.amg is not None else (lambda r: r / diag), 1e-3, maxit=500)
        phi[:nIF] -= off * (Phi[self.nei] - Phi[self.own]) + fc
        phi[nIF:] -= cp.where(fixedp, -self.bS * self.bDelta * Phi[self.bown], 0.0)
        self.phi = phi
        # U = reconstruct(phi)
        n = self.Sf / self.magSf[:, None]
        T = cp.empty((self.nC, 6)); rhs = cp.empty((self.nC, 3))
        k = 0
        for i in range(3):
            rhs[:, i] = self.Mo @ (n[:nIF, i] * phi[:nIF]) + self.Mn @ (n[:nIF, i] * phi[:nIF]) + self.Mb @ (n[nIF:, i] * phi[nIF:])
            for j in range(i, 3):
                v = self.Sf[:, i] * n[:, j]
                T[:, k] = self.Mo @ v[:nIF] + self.Mn @ v[:nIF] + self.Mb @ v[nIF:]; k += 1
        M = cp.empty((self.nC, 3, 3))
        M[:, 0, 0], M[:, 0, 1], M[:, 0, 2], M[:, 1, 1], M[:, 1, 2], M[:, 2, 2] = (T[:, i] for i in range(6))
        M[:, 1, 0], M[:, 2, 0], M[:, 2, 1] = M[:, 0, 1], M[:, 0, 2], M[:, 1, 2]
        self.U[:] = cp.linalg.solve(M, rhs[:, :, None])[:, :, 0]
        self.amg_built_at = -10 ** 9
        print('potential flow: continuity error %.2e, |U| max %.1f' % (
            float(cp.sum(cp.abs(self.fsum(phi[:nIF], phi[nIF:])))) / float(cp.sum(self.V)), float(cp.linalg.norm(self.U, axis=1).max())))

    @staticmethod
    def pcg(A, b, x, precond, rtol, maxit=3000):
        r = b - A @ x
        r0n = float(cp.linalg.norm(r))
        if r0n == 0.0:
            return x, 0, 0.0, 0.0
        z = precond(r); p = z.copy(); rz = float(cp.dot(r, z)); rn = r0n
        for i in range(1, maxit + 1):
            Ap = A @ p
            alpha = rz / float(cp.dot(p, Ap))
            x += alpha * p; r -= alpha * Ap
            rn = float(cp.linalg.norm(r))
            if rn <= rtol * r0n:
                break
            z = precond(r); rz1 = float(cp.dot(r, z))
            p = z + (rz1 / rz) * p; rz = rz1
        return x, i, r0n, rn

    # ------------------------------------------------------------------ transport matrix (convection + diffusion)
    def transport(self, phi, gamma, gamma_b):
        """LDU coefficients of  div(phi psi) - psi div(phi) - laplacian(gamma psi)  without boundary terms"""
        nIF = self.nIF
        phii = phi[:nIF]
        gf = self.face(gamma) * self.gS
        lower = -cp.maximum(phii, 0.0) - gf
        upper = cp.minimum(phii, 0.0) - gf
        diag = -(self.Mo @ lower) - (self.Mn @ upper)
        divphi = self.fsum(phii, phi[nIF:])
        diag -= divphi
        return diag, lower, upper, gf, divphi

    def relax_matrix(self, diag, lower, upper, iC, S, psi, alpha):
        """OpenFOAM's fvMatrix::relax: diagonal dominance, then under-relaxation.  iC: boundary diagonal coefficients"""
        D0 = diag
        sumoff = self.Mn @ cp.abs(lower) + self.Mo @ cp.abs(upper)
        if iC.ndim == 2:
            bmax = cp.max(cp.abs(iC), axis=1); bmin = cp.min(iC, axis=1)
        else:
            bmax = cp.abs(iC); bmin = iC
        D = diag + self.Mb @ bmax
        D = cp.maximum(cp.abs(D), sumoff) / alpha
        D -= self.Mb @ bmin
        if psi.ndim == 2:
            S = S + (D - D0)[:, None] * psi
        else:
            S = S + (D - D0) * psi
        return D, S

    # ------------------------------------------------------------------ one SIMPLEC iteration
    def momentum(self):
        nIF, V = self.nIF, self.V
        U, p, phi = self.U, self.p, self.phi
        Ub, vIC, vBC, gIC, gBC = self.bvalues_U(U)
        nuEff = self.nu + self.nut
        nut_b = self.nutb
        nuEff_b = self.nu + nut_b
        gU = self.gradU(U, Ub, 'U' in self.limit_grad)
        self.gU, self.Ub, self.nuEff_b = gU, Ub, nuEff_b
        diag, lower, upper, gf, divphi = self.transport(phi, nuEff, nuEff_b)
        phib = phi[nIF:]
        gb = (nuEff_b * self.bS)[:, None]
        iC = phib[:, None] * vIC - gb * gIC
        bC = -phib[:, None] * vBC + gb * gBC
        S = cp.zeros((self.nC, 3))
        # explicit linearUpwindV correction (deferred): -sum(phi * corr)
        phii = phi[:nIF]
        pos = phii >= 0
        up = cp.where(pos, self.own, self.nei)
        dvec = self.Cf[:nIF] - self.C[up]
        corr = cp.einsum('fi,fij->fj', dvec, gU[up])
        dU = U[self.nei] - U[self.own]
        maxc = cp.where(pos[:, None], (1 - self.w)[:, None] * dU, -self.w[:, None] * dU)
        sc = cp.sum(corr * corr, axis=1); mc = cp.sum(corr * maxc, axis=1)
        fac = cp.where(sc > 0, cp.where(mc < 0, 0.0, cp.where(sc > mc, mc / (sc + 1e-300), 1.0)), 1.0)
        corr *= fac[:, None]
        if self.it < self.upwind_iters:                              # first-order start-up
            corr *= 0.0
        zb = cp.zeros(self.nB)
        # non-orthogonal diffusion correction and the explicit stress term div(nuEff dev2(T(grad U)))
        gUf = self.face(gU.reshape(self.nC, 9)).reshape(nIF, 3, 3)
        gPf = self.face((nuEff[:, None] * gU.reshape(self.nC, 9))).reshape(nIF, 3, 3)   # product interpolated (stress term)
        nuf = self.face(nuEff)
        gUb = gU[self.bown]
        snb = gIC * U[self.bown] + gBC                                        # boundary snGrad(U)
        nb = self.bn
        gUb = gUb + nb[:, :, None] * (snb - cp.einsum('bi,bij->bj', nb, gUb))[:, None, :]
        self.gUb = gUb
        cvec = cp.einsum('fi,fij->fj', self.corrVec, gUf)
        if self.lap_limit < 1.0:                                     # limitedSnGrad<vector>: one limiter per face
            msn = self.ndc * cp.linalg.norm(dU, axis=1); mcr = cp.linalg.norm(cvec, axis=1)
            cvec *= cp.minimum(self.lap_limit * msn / ((1 - self.lap_limit) * mcr + SMALL), 1.0)[:, None]
        for j in range(3):
            c = cvec[:, j]
            fl = -phii * corr[:, j] + nuf * self.magSf[:nIF] * c
            # stress term: Sf_i * nuEff * (dU_i/dx_j - 2/3 div(U) delta_ij)
            tr = gPf[:, 0, 0] + gPf[:, 1, 1] + gPf[:, 2, 2]
            st = cp.sum(self.Sf[:nIF] * gPf[:, j, :], axis=1) - (2.0 / 3.0) * tr * self.Sf[:nIF, j]
            trb = gUb[:, 0, 0] + gUb[:, 1, 1] + gUb[:, 2, 2]
            stb = nuEff_b * (cp.sum(self.Sf[nIF:] * gUb[:, j, :], axis=1) - (2.0 / 3.0) * trb * self.Sf[nIF:, j])
            S[:, j] = self.fsum(fl + st, stb)
        D, S = self.relax_matrix(diag, lower, upper, iC, S, U, self.relax['U'])
        pb = self.bvalues_scalar('p', p)[0]
        gp = self.grad(p, pb, 'p' in self.limit_grad)
        # solve the three components
        res = []
        for j in range(3):
            dj = D + self.Mb @ iC[:, j]
            A = self.csr(dj, lower, upper)
            b = S[:, j] + self.Mb @ bC[:, j] - V * gp[:, j]
            x, n, r0, r1 = self.bicgstab(A, b, U[:, j].copy(), 1.0 / dj, 0.1)
            # OpenFOAM-style normalised initial residual
            res.append(r0 / (float(cp.sum(cp.abs(A @ U[:, j] - cp.mean(U[:, j]) * (A @ cp.ones(self.nC)))
                                          + cp.abs(b - cp.mean(U[:, j]) * (A @ cp.ones(self.nC))))) + 1e-300))
            U[:, j] = x
        self.res_U = res
        # A, H (boundary diagonal: component average, as fvMatrix::A / H)
        iCav = cp.mean(iC, axis=1)
        Acoef = (D + self.Mb @ iCav) / V
        H = S.copy()
        for j in range(3):
            Aoff = self.csr(cp.zeros(self.nC), lower, upper)
            H[:, j] += self.Mb @ bC[:, j] - Aoff @ U[:, j] + (self.Mb @ (iCav - iC[:, j])) * U[:, j]
        H /= V[:, None]
        H1 = -(self.Mn @ lower + self.Mo @ upper) / V
        return Acoef, H, H1

    def pressure(self, Acoef, H, H1):
        nIF, V = self.nIF, self.V
        U, p = self.U, self.p
        rAU = 1.0 / Acoef
        rAtU = 1.0 / (Acoef - H1)
        HbyA = rAU[:, None] * H
        btU = self.btype['U']
        # constrainHbyA: boundaries whose velocity cannot be assigned (fixed values AND slip) take U's boundary
        # value, so there is no flux through slip patches; outflow boundaries extrapolate HbyA
        fixedU = (btU == FIXED) | (btU == SLIP) | ((btU == INOUT) & (self.phi[nIF:] < 0))
        HbyA_b = cp.where(fixedU[:, None], self.bvalues_U(U)[0], HbyA[self.bown])
        phiH = cp.empty(self.nF)
        phiH[:nIF] = cp.sum(self.Sf[:nIF] * self.face(HbyA), axis=1)
        phiH[nIF:] = cp.sum(self.Sf[nIF:] * HbyA_b, axis=1)
        pb, vIC, vBC, gIC, gBC = self.bvalues_scalar('p', p)
        gp = self.grad(p, pb, 'p' in self.limit_grad)
        drf = self.face(rAtU - rAU)
        snp = self.ndc * (p[self.nei] - p[self.own]) + self.sn_corr(p, gp, self.lap_limit)
        phiH[:nIF] += drf * snp * self.magSf[:nIF]
        phiH[nIF:] += (rAtU - rAU)[self.bown] * (gIC * p[self.bown] + gBC) * self.bS
        HbyA -= (rAU - rAtU)[:, None] * gp
        # pressure equation:  laplacian(rAtU, p) = div(phiHbyA), solved as (-L) p = -div
        gam = self.face(rAtU) * self.magSf[:nIF]
        gamb = rAtU[self.bown] * self.bS
        off = gam * self.ndc
        diag = self.Mo @ off + self.Mn @ off - self.Mb @ (gamb * gIC)          # of -L (positive)
        A = self.csr(diag, -off, -off)
        dinv = 1.0 / diag
        if self.amg is not None:
            if self.it - self.amg_built_at >= self.amg_rebuild:
                self.amg.build(A); self.amg_built_at = self.it
            self.amg.set_fine(A, diag)
        divH = self.fsum(phiH[:nIF], phiH[nIF:])
        for corr_it in range(self.n_nonorth + 1):
            if corr_it > 0:
                pb = self.bvalues_scalar('p', p)[0]
                gp = self.grad(p, pb, 'p' in self.limit_grad)
            fcorr = gam * self.sn_corr(p, gp, self.lap_limit)                   # explicit non-orthogonal flux
            b = -divH + self.fsum(fcorr, cp.zeros(self.nB)) + self.Mb @ (gamb * gBC)
            if getattr(self, 'dump_p', None) and corr_it == 0:
                import scipy.sparse as sp
                sp.save_npz(self.dump_p + '_A.npz', sp.csr_matrix((cp.asnumpy(A.data), cp.asnumpy(A.indices), cp.asnumpy(A.indptr)), shape=A.shape))
                np.save(self.dump_p + '_b.npy', cp.asnumpy(b)); np.save(self.dump_p + '_x0.npy', cp.asnumpy(p))
                self.dump_p = None
            x, n, r0, r1 = self.psolve(A, b, p.copy(), dinv, self.p_reltol)
            if corr_it == 0:
                self.res_p = r0 / (float(cp.linalg.norm(b)) + 1e-300); self.n_p = n
            p[:] = x
        # conservative flux
        phi = self.phi
        phi[:nIF] = phiH[:nIF] - (off * (p[self.nei] - p[self.own]) + fcorr)
        phi[nIF:] = phiH[nIF:] - gamb * (gIC * p[self.bown] + gBC)
        # momentum corrector
        pb = self.bvalues_scalar('p', p)[0]
        gp = self.grad(p, pb, 'p' in self.limit_grad)
        U[:] = HbyA - rAtU[:, None] * gp
        self.cont = float(cp.sum(cp.abs(self.fsum(phi[:nIF], phi[nIF:])))) / float(cp.sum(self.V))

    def psolve(self, A, b, x, dinv, rtol):
        return self.pcg(A, b, x, self.amg if self.amg is not None else (lambda r: dinv * r), rtol, maxit=400)

    # ------------------------------------------------------------------ turbulence
    def update_nutb(self):
        """nut on boundary faces: wall functions on walls (nutk or Spalding), cell value elsewhere"""
        nu, y = self.nu, self.ywall
        kP = self.k[self.wcell]
        yPlus = CMU ** 0.25 * y * cp.sqrt(cp.maximum(kP, 0.0)) / nu
        nutk = cp.where(yPlus > self.yPlusLam, nu * (yPlus * KAPPA / cp.log(cp.maximum(E_WALL * yPlus, 1.0 + 1e-4)) - 1.0), 0.0)
        self.yPlus = yPlus
        nutw_old = self.nutb[self.wf]
        Uw = self.bval['U'][self.wf]
        magUp = cp.linalg.norm(self.U[self.wcell] - Uw, axis=1)
        magGradU = magUp * self.wdelta                                  # mag(Uw.snGrad())
        ut = cp.sqrt((nutw_old + nu) * magGradU)
        ok = ut > 1e-150
        for _ in range(10):                                             # Newton iterations on Spalding's law
            u = cp.where(ok, ut, 1.0)
            kUu = cp.minimum(KAPPA * magUp / u, 50.0)
            fk = cp.exp(kUu) - 1.0 - kUu * (1.0 + 0.5 * kUu)
            fn = -u * y / nu + magUp / u + (fk - kUu ** 3 / 6.0) / E_WALL
            df = y / nu + magUp / (u * u) + kUu * fk / (E_WALL * u)
            ut = cp.where(ok, cp.maximum(u + fn / df, 0.0), ut)
            ok = ok & (ut > 1e-150)
        nuts = cp.maximum(ut * ut / (magGradU + 1e-150) - nu, 0.0)
        nutw = cp.where(self.spalding_b[self.wf], nuts, cp.maximum(nutk, 0.0))
        nb = self.nut[self.bown]
        nb[self.wf] = nutw
        self.nutb = nb

    def turbulence(self):
        nIF, V, nu = self.nIF, self.V, self.nu
        k, om, U, phi, y = self.k, self.omega, self.U, self.phi, self.y
        Ub = self.bvalues_U(U)[0]
        gU = self.gradU(U, Ub, 'U' in self.limit_grad)
        symm = 0.5 * (gU + gU.transpose(0, 2, 1))
        S2 = 2.0 * cp.sum(symm * symm, axis=(1, 2))
        tr = gU[:, 0, 0] + gU[:, 1, 1] + gU[:, 2, 2]
        GbyNu0 = cp.sum(gU * (2.0 * symm), axis=(1, 2)) - (2.0 / 3.0) * tr * tr
        G = self.nut * GbyNu0
        # wall functions: omega and G in wall-adjacent cells
        nutw = self.nutb[self.wf]
        kc = cp.maximum(k[self.wcell], 0.0)
        yw = self.ywall
        yPlus = CMU ** 0.25 * yw * cp.sqrt(kc) / nu
        omVis = 6.0 * nu / (B1 * yw * yw); omLog = cp.sqrt(kc) / (CMU ** 0.25 * KAPPA * yw)
        omw = cp.sqrt(omVis ** 2 + omLog ** 2)
        Uc = U[self.wcell]; Uw = Ub[self.wf]; nw = self.bn[self.wf]
        dUw = Uw - Uc
        magGradUw = cp.linalg.norm(dUw, axis=1) * self.wdelta        # mag(Uw.snGrad())
        # omegaWallFunction default blending is 'binomial' (n = 2): omega = sqrt(vis^2 + log^2) and the production
        # term is applied on every wall face (OpenFOAM only switches it off below yPlusLam for 'stepwise')
        Gw = (nutw + nu) * magGradUw * CMU ** 0.25 * cp.sqrt(kc) / (KAPPA * yw)
        om0 = cp.zeros(self.nC); G0 = cp.zeros(self.nC)
        cupyx.scatter_add(om0, self.wcell, self.wweight * omw); cupyx.scatter_add(G0, self.wcell, self.wweight * Gw)
        G = cp.where(self.iswallcell, G0, G)
        om_fix = om0[self.wallcells]
        om[self.wallcells] = om_fix
        self.bval['omega'][self.wf] = om[self.wcell]                 # wall-face omega = wall-cell omega
        kb, kvIC, kvBC, kgIC, kgBC = self.bvalues_scalar('k', k)
        ob, ovIC, ovBC, ogIC, ogBC = self.bvalues_scalar('omega', om)
        gk = self.grad(k, kb, 'k' in self.limit_grad); go = self.grad(om, ob, 'omega' in self.limit_grad)
        CDkO = 2.0 * AW2 * cp.sum(gk * go, axis=1) / om
        CDp = cp.maximum(CDkO, 1e-10)
        sk = cp.sqrt(cp.maximum(k, 0.0))
        a1 = cp.minimum(cp.minimum(cp.maximum(sk / (BSTAR * om * y), 500.0 * nu / (y * y * om)), 4.0 * AW2 * k / (CDp * y * y)), 10.0)
        F1 = cp.tanh(a1 ** 4)
        a2 = cp.minimum(cp.maximum(2.0 * sk / (BSTAR * om * y), 500.0 * nu / (y * y * om)), 100.0)
        F2 = cp.tanh(a2 * a2)
        gamma = F1 * (G1 - G2) + G2; beta = F1 * (B1 - B2) + B2
        alphaK = F1 * (AK1 - AK2) + AK2; alphaW = F1 * (AW1 - AW2) + AW2
        GbyNu = cp.minimum(GbyNu0, (C1 / A1) * BSTAR * om * cp.maximum(A1 * om, B1C * F2 * cp.sqrt(S2)))
        phib = phi[nIF:]
        nut_b = self.nutb
        # ---- omega
        Dw = alphaW * self.nut + nu; Dwb = alphaW[self.bown] * nut_b + nu
        diag, lower, upper, gf, divphi = self.transport(phi, Dw, Dwb)
        gb = Dwb * self.bS
        iC = phib * ovIC - gb * ogIC; bC = -phib * ovBC + gb * ogBC
        S = V * gamma * GbyNu + self.fsum(self.face(Dw) * self.magSf[:nIF] * self.sn_corr(om, go, self.lap_limit), cp.zeros(self.nB))
        su = (2.0 / 3.0) * gamma * divphi / V
        diag = diag + V * cp.maximum(su, 0.0); S -= V * cp.minimum(su, 0.0) * om
        diag = diag + V * beta * om
        su = (F1 - 1.0) * CDkO / om
        diag = diag + V * cp.maximum(su, 0.0); S -= V * cp.minimum(su, 0.0) * om
        D, S = self.relax_matrix(diag, lower, upper, iC, S, om, self.relax['omega'])
        dj = D + self.Mb @ iC
        b = S + self.Mb @ bC
        A = self.csr(dj, lower, upper)
        # fix omega in wall cells (fvMatrix::setValues)
        xfix = cp.zeros(self.nC); xfix[self.wallcells] = om_fix
        Acol = A.copy(); Acol.data = cp.where(self.fixcol, A.data, 0.0)
        b -= Acol @ xfix
        A.data = cp.where(self.fixrow | self.fixcol, 0.0, A.data)
        b[self.wallcells] = dj[self.wallcells] * om_fix
        x, n, r0, r1 = self.jacobi(A, b, om.copy(), dj, 0.1)
        self.res_om = r0 / (float(cp.sum(cp.abs(b))) + 1e-300)
        om[:] = self.bound(x, 1e-12)
        # ---- k
        Dk = alphaK * self.nut + nu; Dkb = alphaK[self.bown] * nut_b + nu
        diag, lower, upper, gf, divphi = self.transport(phi, Dk, Dkb)
        gb = Dkb * self.bS
        iC = phib * kvIC - gb * kgIC; bC = -phib * kvBC + gb * kgBC
        Pk = cp.minimum(G, C1 * BSTAR * k * om)
        S = V * Pk + self.fsum(self.face(Dk) * self.magSf[:nIF] * self.sn_corr(k, gk, self.lap_limit), cp.zeros(self.nB))
        su = (2.0 / 3.0) * divphi / V
        diag = diag + V * cp.maximum(su, 0.0); S -= V * cp.minimum(su, 0.0) * k
        diag = diag + V * BSTAR * om
        D, S = self.relax_matrix(diag, lower, upper, iC, S, k, self.relax['k'])
        dj = D + self.Mb @ iC
        b = S + self.Mb @ bC
        A = self.csr(dj, lower, upper)
        x, n, r0, r1 = self.jacobi(A, b, k.copy(), dj, 0.1)
        self.res_k = r0 / (float(cp.sum(cp.abs(b))) + 1e-300)
        k[:] = self.bound(x, 1e-15)
        # ---- nut
        # correctNut: F2 is evaluated with the new k and omega (as OpenFOAM does)
        sk = cp.sqrt(cp.maximum(k, 0.0))
        F2 = cp.tanh(cp.minimum(cp.maximum(2.0 * sk / (BSTAR * om * y), 500.0 * nu / (y * y * om)), 100.0) ** 2)
        self.nut[:] = A1 * k / cp.maximum(A1 * om, B1C * F2 * cp.sqrt(S2))
        self.update_nutb()

    def step(self):
        t0 = time.perf_counter()
        Acoef, H, H1 = self.momentum()
        self.pressure(Acoef, H, H1)
        self.turbulence()
        cp.cuda.Stream.null.synchronize()
        self.it += 1
        return time.perf_counter() - t0

    # ------------------------------------------------------------------ forces on wall patches
    def forces(self, patch_names, rho=1.0, cofr=None):
        """pressure and viscous force vectors [N] summed over the given patches"""
        m, nIF = self.m, self.nIF
        Ub, vIC, vBC, gIC, gBC = self.bvalues_U(self.U)
        gU = self.gradU(self.U, Ub, 'U' in self.limit_grad)
        nb = self.bn
        gUb = gU[self.bown]
        snb = gIC * self.U[self.bown] + gBC
        gUb = gUb + nb[:, :, None] * (snb - cp.einsum('bi,bij->bj', nb, gUb))[:, None, :]
        pb = self.bvalues_scalar('p', self.p)[0]
        nuEff_b = self.nu + self.nutb
        two = gUb + gUb.transpose(0, 2, 1)
        tr = two[:, 0, 0] + two[:, 1, 1] + two[:, 2, 2]
        dev = two - (tr / 3.0)[:, None, None] * cp.eye(3)[None]
        Sb = self.Sf[nIF:]
        fv = -rho * nuEff_b[:, None] * cp.einsum('bi,bij->bj', Sb, dev)
        fp = rho * pb[:, None] * Sb
        Fp = cp.zeros(3); Fv = cp.zeros(3); M = cp.zeros(3)
        for name in patch_names:
            s = m.patch(name)['bslice']
            Fp += fp[s].sum(axis=0); Fv += fv[s].sum(axis=0)
            if cofr is not None:
                r = self.Cf[nIF:][s] - cp.asarray(cofr)
                M += cp.cross(r, fp[s] + fv[s]).sum(axis=0)
        if cofr is not None:
            return cp.asnumpy(Fp), cp.asnumpy(Fv), cp.asnumpy(M)
        return cp.asnumpy(Fp), cp.asnumpy(Fv)
