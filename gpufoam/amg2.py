"""Multigrid preconditioner for the pressure equation: smoothed aggregation hierarchy built on the CPU by PyAMG,
V-cycle with Chebyshev smoothing on the GPU.  The finest level works directly on the solver's LDU matrix (always
the current one); coarse levels are refreshed only when build() is called."""
import time, numpy as np, scipy.sparse as sp, cupy as cp, cupyx.scipy.sparse as csp


class AMG2:
    def __init__(self, solver, degree=2, verbose=True):
        self.s, self.deg, self.verbose = solver, degree, verbose
        self.L = None

    def build(self, diag, poff):
        import pyamg
        s = self.s; t0 = time.time()
        m = s.m
        d, o = cp.asnumpy(diag), cp.asnumpy(poff)
        own, nei = m.own[:m.nIF], m.nei
        A = sp.coo_matrix((np.concatenate([d, -o, -o]), (np.concatenate([np.arange(m.nC), own, nei]),
                                                         np.concatenate([np.arange(m.nC), nei, own]))), shape=(m.nC, m.nC)).tocsr()
        ml = pyamg.smoothed_aggregation_solver(A, strength=('symmetric', {'theta': 0.0}), max_coarse=1000, max_levels=15)
        del A
        self.L = []
        for i, lv in enumerate(ml.levels):
            L = {}
            if i > 0:
                L['A'] = csp.csr_matrix(lv.A.tocsr()); L['dinv'] = cp.asarray(1.0 / lv.A.diagonal())
            if hasattr(lv, 'P'):
                L['P'] = csp.csr_matrix(lv.P.tocsr()); L['R'] = csp.csr_matrix(lv.R.tocsr())
            self.L.append(L)
        self.cinv = cp.asarray(np.linalg.pinv(ml.levels[-1].A.toarray()))
        self.set_fine(diag, -poff)
        for L in self.L[:-1]:
            L['lam'] = 1.1 * self._lam(L)
        if self.verbose:
            print('AMG: %d levels %s, operator complexity %.2f, built in %.1f s' % (
                len(ml.levels), [l.A.shape[0] for l in ml.levels], ml.operator_complexity(), time.time() - t0), flush=True)

    def set_fine(self, diag, noff):
        s = self.s
        self.L[0]['A'] = s.op(diag, noff, noff); self.L[0]['dinv'] = 1.0 / diag

    @staticmethod
    def _lam(L, its=12):
        v = cp.random.rand(L['dinv'].shape[0]); lam = 1.0
        for _ in range(its):
            v = L['dinv'] * (L['A'] @ v); lam = float(cp.linalg.norm(v)); v /= lam
        return lam

    def _smooth(self, L, b, x):
        A, dinv = L['A'], L['dinv']
        lmax = L['lam']; lmin = lmax / 4.0
        theta, delta = 0.5 * (lmax + lmin), 0.5 * (lmax - lmin)
        if x is None:
            r = b; x = cp.zeros_like(b)
        else:
            r = b - A @ x
        sigma = theta / delta; rho = 1.0 / sigma
        d = dinv * r / theta
        for k in range(self.deg):
            x = x + d
            if k < self.deg - 1:
                r = r - A @ d
                rho1 = 1.0 / (2.0 * sigma - rho)
                d = rho1 * rho * d + (2.0 * rho1 / delta) * (dinv * r)
                rho = rho1
        return x

    def _cycle(self, l, b):
        L = self.L[l]
        if l == len(self.L) - 1:
            return self.cinv @ b
        x = self._smooth(L, b, None)
        x = x + L['P'] @ self._cycle(l + 1, L['R'] @ (b - L['A'] @ x))
        return self._smooth(L, b, x)

    def __call__(self, r):
        return self._cycle(0, r)
