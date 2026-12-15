"""Algebraic multigrid preconditioner on the GPU.

The hierarchy (aggregates, interpolation, coarse matrices) is built on the CPU with PyAMG from one pressure
matrix and then kept on the GPU.  It is reused for many SIMPLE iterations: the finest level always uses the
current matrix, the coarse levels are refreshed only every `rebuild` iterations (conjugate gradients copes with
a slightly out-of-date preconditioner)."""
import time, numpy as np, cupy as cp, cupyx.scipy.sparse as csp


class AMG:
    def __init__(self, nsweeps=2, omega=0.67, theta=0.25, max_coarse=2000, verbose=True):
        self.nsweeps, self.omega, self.theta, self.max_coarse, self.verbose = nsweeps, omega, theta, max_coarse, verbose
        self.levels = None

    def build(self, A):
        import pyamg, scipy.sparse as sp
        t0 = time.time()
        Ac = sp.csr_matrix((cp.asnumpy(A.data), cp.asnumpy(A.indices), cp.asnumpy(A.indptr)), shape=A.shape)
        Ac.sum_duplicates()
        ml = pyamg.smoothed_aggregation_solver(Ac, strength=('symmetric', {'theta': self.theta}),
                                               smooth=('jacobi', {'omega': 4.0 / 3.0}), max_coarse=self.max_coarse,
                                               max_levels=12, keep=False)
        self.levels = []
        for i, lv in enumerate(ml.levels):
            d = {}
            if i > 0:
                d['A'] = csp.csr_matrix(lv.A.tocsr()); d['dinv'] = cp.asarray(self.omega / lv.A.diagonal())
            if hasattr(lv, 'P'):
                d['P'] = csp.csr_matrix(lv.P.tocsr()); d['R'] = csp.csr_matrix(lv.R.tocsr())
            self.levels.append(d)
        Acoarse = ml.levels[-1].A.toarray()
        self.coarse_inv = cp.asarray(np.linalg.pinv(Acoarse))
        if self.verbose:
            print('AMG: %d levels, sizes %s, operator complexity %.2f, built in %.1f s' % (
                len(ml.levels), [l.A.shape[0] for l in ml.levels], ml.operator_complexity(), time.time() - t0), flush=True)

    def set_fine(self, A, diag):
        self.levels[0]['A'] = A; self.levels[0]['dinv'] = self.omega / diag

    def _cycle(self, l, b):
        lv = self.levels[l]
        if l == len(self.levels) - 1:
            return self.coarse_inv @ b
        A, dinv = lv['A'], lv['dinv']
        x = dinv * b
        for _ in range(self.nsweeps - 1):
            x += dinv * (b - A @ x)
        r = b - A @ x
        x += lv['P'] @ self._cycle(l + 1, lv['R'] @ r)
        for _ in range(self.nsweeps):
            x += dinv * (b - A @ x)
        return x

    def __call__(self, r):
        return self._cycle(0, r)
