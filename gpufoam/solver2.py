"""Lean GPU implementation: same numerics as solver.Solver (the plain-CuPy reference), but the heavy loops are
hand-written CUDA kernels on OpenFOAM's own LDU matrix layout, with persistent work arrays."""
import time, numpy as np, cupy as cp, cupyx
from .solver import (Solver, FIXED, INOUT, SLIP, SMALL, AK1, AK2, AW1, AW2, G1, G2, B1, B2, BSTAR, A1, B1C, C1,
                     CMU, KAPPA)
from .kernels import launch
from .amg2 import AMG2

I32, F64 = np.int32, np.float64


class LduOp:
    """LDU matrix-vector product.  A plain instance (no closure / local class): it is freed by reference counting
    as soon as it is dropped, so the arrays it holds do not pile up in GPU memory."""
    __slots__ = ('s', 'diag', 'lower', 'upper')

    def __init__(self, s, diag, lower, upper):
        self.s, self.diag, self.lower, self.upper = s, diag, lower, upper

    def __matmul__(self, x):
        return self.s.spmv(self.diag, self.lower, self.upper, x)


class Solver2(Solver):
    def __init__(self, *a, **kw):
        kw['lean'] = True
        self.lin_rtol = kw.pop('lin_rtol', 0.1)                       # relative tolerance of the U, k, omega solves
        super().__init__(*a, **kw)
        m, nC, nF, nIF = self.m, self.nC, self.nF, self.nIF
        cells = np.concatenate([m.own, m.nei]); vals = np.concatenate([np.arange(nF, dtype=np.int32), ~np.arange(nIF, dtype=np.int32)])
        order = np.argsort(cells, kind='stable')
        cptr = np.zeros(nC + 1, np.int32); np.cumsum(np.bincount(cells, minlength=nC), out=cptr[1:])
        self.cptr, self.cface = cp.asarray(cptr), cp.asarray(vals[order].astype(np.int32))
        z = cp.zeros
        self.lower, self.upper = z(nIF), z(nIF)
        self.gU, self.gp = z((nC, 3, 3)), z((nC, 3))
        self.fwork = z(nF)                                             # face work array (full length)
        self.amg = AMG2(self) if self.amg is not None else None
        self.ones_c = cp.ones(nC)
        self.corrVec = self.corrVec.astype(cp.float32)                # correction vectors in single precision
        del self.gS
        self.pool = cp.get_default_memory_pool()
        self.pool.free_all_blocks()

    # ---------------------------------------------------------------- kernel wrappers
    def div(self, flux, out=None):
        out = cp.empty(self.nC) if out is None else out
        launch('k_div', self.nC, (self.cptr, self.cface, flux, out, I32(self.nC)))
        return out

    def fsum(self, fi, fb):
        self.fwork[:self.nIF] = fi; self.fwork[self.nIF:] = fb
        return self.div(self.fwork)

    def grad(self, psi, psib, limit=False, out=None):
        out = cp.empty((self.nC, 3)) if out is None else out
        self._grad(psi, 1, 0, psib, 1, 0, out, 3, 0, 1, limit)
        return out

    def _grad(self, psi, ps, po, psib, bs, bo, out, os, oo, ostep, limit):
        nC, nIF = I32(self.nC), I32(self.nIF)
        launch('k_grad', self.nC, (self.cptr, self.cface, self.own, self.nei, self.w, self.Sf, self.V, psi, I32(ps), I32(po),
                                   psib, I32(bs), I32(bo), out, I32(os), I32(oo), I32(ostep), nC, nIF))
        if limit:
            launch('k_limit', self.nC, (self.cptr, self.cface, self.own, self.nei, self.Cf, self.C, psi, I32(ps), I32(po),
                                        psib, I32(bs), I32(bo), out, I32(os), I32(oo), I32(ostep), nC, nIF))

    def gradU(self, U, Ub, limit=True, out=None):
        out = self.gU if out is None else out                         # one persistent buffer
        Ub = cp.ascontiguousarray(Ub)
        for j in range(3):
            self._grad(U, 3, j, Ub, 3, j, out, 9, j, 3, limit)
        return out

    def spmv(self, diag, lower, upper, x, b=None, mode=0):
        y = cp.empty(self.nC)
        launch('k_spmv', self.nC, (self.cptr, self.cface, self.own, self.nei, diag, lower, upper, x,
                                   x if b is None else b, y, I32(mode), I32(self.nC), I32(self.nIF)))
        return y

    def op(self, diag, lower, upper):
        """matrix as an object with  A @ x"""
        return LduOp(self, diag, lower, upper)

    def coeffs(self, gamma):
        launch('k_coeffs', self.nIF, (self.own, self.nei, self.w, self.magSf, self.ndc, self.phi, gamma, self.lower, self.upper, I32(self.nIF)))
        diag, sumoff, rowsum, divphi = cp.empty(self.nC), cp.empty(self.nC), cp.empty(self.nC), cp.empty(self.nC)
        launch('k_diag', self.nC, (self.cptr, self.cface, self.lower, self.upper, self.phi, diag, sumoff, rowsum, divphi,
                                   I32(self.nC), I32(self.nIF)))
        return diag, sumoff, rowsum, divphi

    def fcorr_div(self, gamma, psi, g):
        """divergence of the explicit non-orthogonal flux; the flux itself stays in self.fwork[:nIF]"""
        launch('k_fcorr', self.nIF, (self.own, self.nei, self.w, self.ndc, self.magSf, self.corrVec, gamma, psi, g,
                                     self.fwork, F64(self.lap_limit), I32(self.nIF)))
        self.fwork[self.nIF:] = 0.0
        return self.div(self.fwork)

    def relax2(self, diag, sumoff, iC, S, psi, alpha):
        if iC.ndim == 2:
            bmax = cp.max(cp.abs(iC), axis=1); bmin = cp.min(iC, axis=1)
        else:
            bmax = cp.abs(iC); bmin = iC
        D = cp.maximum(cp.abs(diag + self.Mb @ bmax), sumoff) / alpha - self.Mb @ bmin
        if psi.ndim == 2:
            S += (D - diag)[:, None] * psi
        else:
            S += (D - diag) * psi
        return D, S

    # ---------------------------------------------------------------- SIMPLEC iteration
    def momentum(self):
        nIF, V, nC = self.nIF, self.V, self.nC
        U, p, phi = self.U, self.p, self.phi
        Ub, vIC, vBC, gIC, gBC = self.bvalues_U(U)
        nuEff = self.nu + self.nut
        nuEff_b = self.nu + self.nutb
        gU = self.gradU(U, Ub, 'U' in self.limit_grad, out=self.gU)
        diag, sumoff, rowsum, divphi = self.coeffs(nuEff)
        lower, upper = self.lower, self.upper
        phib = phi[nIF:]
        gb = (nuEff_b * self.bS)[:, None]
        iC = phib[:, None] * vIC - gb * gIC
        bC = -phib[:, None] * vBC + gb * gBC
        S = cp.empty((nC, 3))
        launch('k_momsrc', nC, (self.cptr, self.cface, self.own, self.nei, self.w, self.ndc, self.Sf, self.magSf,
                                self.corrVec, self.Cf, self.C, phi, U, gU.reshape(nC, 9), nuEff, S, F64(self.lap_limit),
                                I32(1 if self.it < self.upwind_iters else 0), I32(nC), I32(nIF)))
        # boundary part of the explicit stress term
        gUb = gU[self.bown]
        snb = gIC * U[self.bown] + gBC
        nb = self.bn
        gUb = gUb + nb[:, :, None] * (snb - cp.einsum('bi,bij->bj', nb, gUb))[:, None, :]
        trb = gUb[:, 0, 0] + gUb[:, 1, 1] + gUb[:, 2, 2]
        Sb = self.Sf[nIF:]
        stb = nuEff_b[:, None] * (cp.einsum('bi,bji->bj', Sb, gUb) - (2.0 / 3.0) * trb[:, None] * Sb)
        for j in range(3):
            S[:, j] += self.Mb @ cp.ascontiguousarray(stb[:, j])
        D, S = self.relax2(diag, sumoff, iC, S, U, self.relax['U'])
        pb = self.bvalues_scalar('p', p)[0]
        gp = self.grad(p, pb, 'p' in self.limit_grad, out=self.gp)
        res = []
        bCc = [self.Mb @ cp.ascontiguousarray(bC[:, j]) for j in range(3)]
        iCc = [self.Mb @ cp.ascontiguousarray(iC[:, j]) for j in range(3)]
        for j in range(3):
            dj = D + iCc[j]
            b = S[:, j] + bCc[j] - V * gp[:, j]
            x0 = cp.ascontiguousarray(U[:, j])
            x, n, r0, r1 = self.bicgstab(self.op(dj, lower, upper), b, x0, 1.0 / dj, self.lin_rtol, maxit=100 if self.lin_rtol >= 0.01 else 2000)
            res.append(r0 / (float(cp.sum(cp.abs(b))) + 1e-300))
            self.lin_info = getattr(self, 'lin_info', []) + [('U%d' % j, n, r1 / max(r0, 1e-300))]
            U[:, j] = x
        self.res_U = res
        iCav = (iCc[0] + iCc[1] + iCc[2]) / 3.0
        Acoef = (D + iCav) / V
        H = S                                                         # reuse the array
        for j in range(3):
            Uj = cp.ascontiguousarray(U[:, j])
            H[:, j] += bCc[j] - self.spmv(D, lower, upper, Uj, mode=2) + (iCav - iCc[j]) * Uj
        H /= V[:, None]
        H1 = -rowsum / V
        return Acoef, H, H1

    def pressure(self, Acoef, H, H1):
        nIF, V, nC = self.nIF, self.V, self.nC
        U, p, phi = self.U, self.p, self.phi
        rAU = 1.0 / Acoef
        rAtU = 1.0 / (Acoef - H1)
        HbyA = H; HbyA *= rAU[:, None]
        btU = self.btype['U']
        # constrainHbyA: boundaries whose velocity cannot be assigned (fixed values AND slip) take U's boundary
        # value, so there is no flux through slip patches; outflow boundaries extrapolate HbyA
        fixedU = (btU == FIXED) | (btU == SLIP) | ((btU == INOUT) & (phi[nIF:] < 0))
        HbyA_b = cp.where(fixedU[:, None], self.bvalues_U(U)[0], HbyA[self.bown])
        pb, vIC, vBC, gIC, gBC = self.bvalues_scalar('p', p)
        gp = self.gp                                                   # gradient of the current p (from momentum)
        phiH = cp.empty(self.nF); poff = cp.empty(nIF)
        launch('k_pflux', nIF, (self.own, self.nei, self.w, self.ndc, self.Sf, self.magSf, self.corrVec, HbyA, rAU, rAtU,
                                p, gp, phiH, poff, F64(self.lap_limit), I32(nIF)))
        phiH[nIF:] = cp.sum(self.Sf[nIF:] * HbyA_b, axis=1) + (rAtU - rAU)[self.bown] * (gIC * p[self.bown] + gBC) * self.bS
        HbyA -= ((rAU - rAtU)[:, None]) * gp
        if getattr(self, 'keep_dbg', False):
            self.dbg_HbyA = cp.asnumpy(HbyA); self.dbg_phiH = cp.asnumpy(phiH)
        gamb = rAtU[self.bown] * self.bS
        diag = cp.empty(nC)
        launch('k_sum_int', nC, (self.cptr, self.cface, poff, diag, I32(nC), I32(nIF)))
        diag -= self.Mb @ (gamb * gIC)
        noff = -poff
        A = self.op(diag, noff, noff)
        if self.amg is not None:
            # rebuild the coarse levels when they are too old or the solve has become clearly slower
            age = self.it - self.amg_built_at
            slow = age >= 10 and getattr(self, 'n_p', 0) > max(8, 2 * getattr(self, 'n_p_fresh', 99))
            if age >= self.amg_rebuild or slow:
                self.amg.build(diag, poff); self.amg_built_at = self.it; self.n_p_fresh = None
            self.amg.set_fine(diag, noff)
            M = self.amg
        else:
            M = lambda r: r / diag
        divH = self.div(phiH)
        bconst = self.Mb @ (gamb * gBC) - divH
        for corr_it in range(self.n_nonorth + 1):
            if corr_it > 0:
                pb = self.bvalues_scalar('p', p)[0]
                gp = self.grad(p, pb, 'p' in self.limit_grad, out=self.gp)
            b = bconst + self.fcorr_div(rAtU, p, gp)
            x, n, r0, r1 = self.pcg(A, b, p.copy(), M, self.p_reltol, maxit=300)
            if corr_it == 0:
                self.res_p = r0 / (float(cp.linalg.norm(b)) + 1e-300); self.n_p = n
                if getattr(self, 'n_p_fresh', 0) is None:
                    self.n_p_fresh = n
            p[:] = x
        launch('k_phiupd', nIF, (self.own, self.nei, phiH, poff, self.fwork, p, phi, I32(nIF)))
        phi[nIF:] = phiH[nIF:] - gamb * (gIC * p[self.bown] + gBC)
        pb = self.bvalues_scalar('p', p)[0]
        gp = self.grad(p, pb, 'p' in self.limit_grad, out=self.gp)
        U[:] = HbyA - rAtU[:, None] * gp
        self.cont = float(cp.sum(cp.abs(self.div(phi)))) / float(cp.sum(V))

    def _scalar_eq(self, name, psi, Dcell, Dbnd, vIC, vBC, gIC, gBC, gpsi, Sexpl, sp_terms, alpha, fix=None):
        """assemble, relax and solve one turbulence transport equation"""
        nIF, V = self.nIF, self.V
        phib = self.phi[nIF:]
        diag, sumoff, rowsum, divphi = self.coeffs(Dcell)
        gb = Dbnd * self.bS
        iC = phib * vIC - gb * gIC; bC = -phib * vBC + gb * gBC
        S = Sexpl + self.fcorr_div(Dcell, psi, gpsi)
        for su in sp_terms(divphi):                                    # SuSp terms: implicit when positive
            diag += V * cp.maximum(su, 0.0); S -= V * cp.minimum(su, 0.0) * psi
        D, S = self.relax2(diag, sumoff, iC, S, psi, alpha)
        dj = D + self.Mb @ iC
        b = S + self.Mb @ bC
        lower, upper = self.lower, self.upper
        if fix is not None:                                            # fvMatrix::setValues on the wall cells
            cells, vals = fix
            xf = cp.zeros(self.nC); xf[cells] = vals
            fa, fb, fall = self.fx_a, self.fx_b, self.fx_all
            cupyx.scatter_add(b, self.own[fa], -upper[fa] * xf[self.nei[fa]])
            cupyx.scatter_add(b, self.nei[fb], -lower[fb] * xf[self.own[fb]])
            lower[fall] = 0.0; upper[fall] = 0.0
            b[cells] = dj[cells] * vals
        if self.lin_rtol >= 0.01:
            x, n, r0, r1 = self.jacobi(self.op(dj, lower, upper), b, psi.copy(), dj, self.lin_rtol)
        else:                                                          # verification mode: converge tightly
            x, n, r0, r1 = self.bicgstab(self.op(dj, lower, upper), b, psi.copy(), 1.0 / dj, self.lin_rtol, maxit=2000)
        self.lin_info = getattr(self, 'lin_info', []) + [(name, n, r1 / max(r0, 1e-300))]
        return x, r0 / (float(cp.sum(cp.abs(b))) + 1e-300)

    def turbulence(self):
        nIF, V, nu, nC = self.nIF, self.V, self.nu, self.nC
        k, om, U, y = self.k, self.omega, self.U, self.y
        Ub = self.bvalues_U(U)[0]
        gU = self.gradU(U, Ub, 'U' in self.limit_grad, out=self.gU)
        S2, GbyNu0 = cp.empty(nC), cp.empty(nC)
        launch('k_strain', nC, (gU.reshape(nC, 9), S2, GbyNu0, I32(nC)))
        G = self.nut * GbyNu0
        nutw = self.nutb[self.wf]
        kc = cp.maximum(k[self.wcell], 0.0)
        yw = self.ywall
        yPlus = CMU ** 0.25 * yw * cp.sqrt(kc) / nu
        omVis = 6.0 * nu / (B1 * yw * yw); omLog = cp.sqrt(kc) / (CMU ** 0.25 * KAPPA * yw)
        omw = cp.sqrt(omVis ** 2 + omLog ** 2)
        dUw = Ub[self.wf] - U[self.wcell]; nw = self.bn[self.wf]
        magGradUw = cp.linalg.norm(dUw, axis=1) * self.wdelta        # mag(Uw.snGrad())
        # omegaWallFunction default blending is 'binomial' (n = 2): omega = sqrt(vis^2 + log^2) and the production
        # term is applied on every wall face (OpenFOAM only switches it off below yPlusLam for 'stepwise')
        Gw = (nutw + nu) * magGradUw * CMU ** 0.25 * cp.sqrt(kc) / (KAPPA * yw)
        om0 = cp.zeros(nC); G0 = cp.zeros(nC)
        cupyx.scatter_add(om0, self.wcell, self.wweight * omw); cupyx.scatter_add(G0, self.wcell, self.wweight * Gw)
        G = cp.where(self.iswallcell, G0, G)
        om_fix = om0[self.wallcells]
        om[self.wallcells] = om_fix
        self.bval['omega'][self.wf] = om[self.wcell]
        kb, kvIC, kvBC, kgIC, kgBC = self.bvalues_scalar('k', k)
        ob, ovIC, ovBC, ogIC, ogBC = self.bvalues_scalar('omega', om)
        gk = self.grad(k, kb, 'k' in self.limit_grad); go = self.grad(om, ob, 'omega' in self.limit_grad)
        CDkO = 2.0 * AW2 * cp.sum(gk * go, axis=1) / om
        sk = cp.sqrt(cp.maximum(k, 0.0))
        t500 = 500.0 * nu / (y * y * om)
        a1 = cp.minimum(cp.minimum(cp.maximum(sk / (BSTAR * om * y), t500), 4.0 * AW2 * k / (cp.maximum(CDkO, 1e-10) * y * y)), 10.0)
        F1 = cp.tanh(a1 ** 4)
        a2 = cp.minimum(cp.maximum(2.0 * sk / (BSTAR * om * y), t500), 100.0)
        F2 = cp.tanh(a2 * a2)
        del a1, a2, t500
        gamma = F1 * (G1 - G2) + G2; beta = F1 * (B1 - B2) + B2
        sqS2 = cp.sqrt(S2)
        GbyNu = cp.minimum(GbyNu0, (C1 / A1) * BSTAR * om * cp.maximum(A1 * om, B1C * F2 * sqS2))
        nut_b = self.nutb
        # ---- omega
        Dw = (F1 * (AW1 - AW2) + AW2) * self.nut + nu
        Dwb = Dw[self.bown] - self.nut[self.bown] * (F1 * (AW1 - AW2) + AW2)[self.bown] + (F1 * (AW1 - AW2) + AW2)[self.bown] * nut_b
        x, self.res_om = self._scalar_eq('omega', om, Dw, Dwb, ovIC, ovBC, ogIC, ogBC, go, V * gamma * GbyNu,
                                         lambda divphi: ((2.0 / 3.0) * gamma * divphi / V, beta * om, (F1 - 1.0) * CDkO / om),
                                         self.relax['omega'], fix=(self.wallcells, om_fix))
        om[:] = self.bound(x, 1e-12)
        # ---- k
        aK = F1 * (AK1 - AK2) + AK2
        Dk = aK * self.nut + nu
        Dkb = aK[self.bown] * nut_b + nu
        Pk = cp.minimum(G, C1 * BSTAR * k * om)
        x, self.res_k = self._scalar_eq('k', k, Dk, Dkb, kvIC, kvBC, kgIC, kgBC, gk, V * Pk,
                                        lambda divphi: ((2.0 / 3.0) * divphi / V, BSTAR * om), self.relax['k'])
        k[:] = self.bound(x, 1e-15)
        # correctNut: F2 is evaluated with the new k and omega (as OpenFOAM does)
        sk = cp.sqrt(cp.maximum(k, 0.0))
        F2 = cp.tanh(cp.minimum(cp.maximum(2.0 * sk / (BSTAR * om * y), 500.0 * nu / (y * y * om)), 100.0) ** 2)
        self.nut[:] = A1 * k / cp.maximum(A1 * om, B1C * F2 * sqS2)
        self.update_nutb()

    def bound(self, psi, pmin):
        neg = psi < pmin
        if not bool(neg.any()):
            return psi
        pp = cp.maximum(psi, pmin)
        fw = self.fwork
        fw[:self.nIF] = self.magSf[:self.nIF] * (self.w * pp[self.own] + (1 - self.w) * pp[self.nei]); fw[self.nIF:] = self.bS * pp[self.bown]
        num = cp.empty(self.nC); den = cp.empty(self.nC)
        launch('k_sum_int', self.nC, (self.cptr, self.cface, fw, num, I32(self.nC), I32(self.nF)))
        launch('k_sum_int', self.nC, (self.cptr, self.cface, self.magSf, den, I32(self.nC), I32(self.nF)))
        return cp.where(neg, cp.maximum(num / den, pmin), psi)

    def potential_init(self, ncorr=10):
        nIF, nC = self.nIF, self.nC
        Ub = self.bvalues_U(self.U)[0]
        phi = cp.empty(self.nF)
        phi[:nIF] = cp.sum(self.Sf[:nIF] * (self.w[:, None] * self.U[self.own] + (1 - self.w)[:, None] * self.U[self.nei]), axis=1)
        phi[nIF:] = cp.sum(self.Sf[nIF:] * Ub, axis=1)
        fixedp = self.btype['p'] == FIXED
        poff = self.magSf[:nIF] * self.ndc
        diag = cp.empty(nC)
        launch('k_sum_int', nC, (self.cptr, self.cface, poff, diag, I32(nC), I32(nIF)))
        diag += self.Mb @ cp.where(fixedp, self.bS * self.bDelta, 0.0)
        noff = -poff
        A = self.op(diag, noff, noff)
        if self.amg is not None:
            self.amg.build(diag, poff); self.amg.set_fine(diag, noff); M = self.amg
        else:
            M = lambda r: r / diag
        Phi = cp.zeros(nC)
        div = self.div(phi)
        g = cp.empty((nC, 3))
        for it in range(ncorr + 1):
            Pb = cp.where(fixedp, 0.0, Phi[self.bown])
            self.grad(Phi, Pb, out=g)
            b = self.fcorr_div(self.ones_c, Phi, g) - div
            Phi, n, r0, r1 = self.pcg(A, b, Phi, M, 1e-3, maxit=300)
        self.grad(Phi, cp.where(fixedp, 0.0, Phi[self.bown]), out=g)
        launch('k_phiupd', nIF, (self.own, self.nei, phi.copy(), poff, self.fwork, Phi, phi, I32(nIF)))
        phi[nIF:] -= cp.where(fixedp, -self.bS * self.bDelta * Phi[self.bown], 0.0)
        self.phi = phi
        # U = reconstruct(phi):  (sum Sf n) U = sum n phi
        n = self.Sf / self.magSf[:, None]
        rhs = cp.empty((nC, 3)); M3 = cp.empty((nC, 3, 3)); fw = self.fwork; tmp = cp.empty(nC)
        for i in range(3):
            fw[:] = n[:, i] * phi
            launch('k_sum_int', nC, (self.cptr, self.cface, fw, tmp, I32(nC), I32(self.nF))); rhs[:, i] = tmp
            for j in range(i, 3):
                fw[:] = self.Sf[:, i] * n[:, j]
                launch('k_sum_int', nC, (self.cptr, self.cface, fw, tmp, I32(nC), I32(self.nF)))
                M3[:, i, j] = tmp; M3[:, j, i] = tmp
        del n
        self.U[:] = cp.linalg.solve(M3, rhs[:, :, None])[:, :, 0]
        self.amg_built_at = -10 ** 9
        print('potential flow: continuity error %.2e, |U| max %.1f' % (
            float(cp.sum(cp.abs(self.div(phi)))) / float(cp.sum(self.V)), float(cp.linalg.norm(self.U, axis=1).max())), flush=True)

    def step(self):
        t0 = time.perf_counter()
        sync = cp.cuda.Stream.null.synchronize
        T = self.timers
        Acoef, H, H1 = self.momentum()
        self._mem(); self.pool.free_all_blocks(); sync(); t1 = time.perf_counter()
        self.pressure(Acoef, H, H1)
        del Acoef, H, H1
        self._mem(); self.pool.free_all_blocks(); sync(); t2 = time.perf_counter()
        self.turbulence()
        self._mem(); self.pool.free_all_blocks(); sync(); t3 = time.perf_counter()
        for k_, v in (('momentum', t1 - t0), ('pressure', t2 - t1), ('turbulence', t3 - t2)):
            T[k_] = T.get(k_, 0.0) + v
        if self.it % 20 == 0:
            import gc; gc.collect(); self.pool.free_all_blocks()
        cp.cuda.Stream.null.synchronize()
        self.it += 1
        return time.perf_counter() - t0

    def _mem(self):
        self.mem_peak = max(getattr(self, 'mem_peak', 0), self.pool.total_bytes())

    def correct_nut(self):
        """Eddy viscosity from the current U, k, omega.  OpenFOAM does this once when the solver starts
        (turbulence->validate()), for a cold start and for a restart alike."""
        nC, k, om, y, nu = self.nC, self.k, self.omega, self.y, self.nu
        gU = self.gradU(self.U, self.bvalues_U(self.U)[0], 'U' in self.limit_grad)
        S2, G0 = cp.empty(nC), cp.empty(nC)
        launch('k_strain', nC, (gU.reshape(nC, 9), S2, G0, I32(nC)))
        F2 = cp.tanh(cp.minimum(cp.maximum(2.0 * cp.sqrt(cp.maximum(k, 0.0)) / (BSTAR * om * y), 500.0 * nu / (y * y * om)), 100.0) ** 2)
        self.nut[:] = A1 * k / cp.maximum(A1 * om, B1C * F2 * cp.sqrt(S2))
        self.update_nutb()
