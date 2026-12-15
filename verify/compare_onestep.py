"""Cell-by-cell check of ONE gpuSimpleFoam iteration against ONE OpenFOAM iteration (both with tightly converged
linear solvers), starting from the same fields.

    bash cpu_onestep.sh <case> <time>                 # OpenFOAM reference in <case>.onestep
    python compare_onestep.py <case> <time> [<reference case>]      (inside the gpuSimpleFoam Python environment,
                                                                     with OpenFOAM sourced)
For each field it prints how much OpenFOAM changed it in the iteration and how far the GPU result is from
OpenFOAM's, as L1 norms (volume weighted for cell fields), and their ratio."""
import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
case, tname = os.path.abspath(os.path.expanduser(sys.argv[1])), sys.argv[2]
ref = os.path.abspath(os.path.expanduser(sys.argv[3])) if len(sys.argv) > 3 else case.rstrip('/') + '.onestep'
import cupy as cp
from gpufoam import caseio, foamio
from gpufoam.solver2 import Solver2
cfg = caseio.settings(case)
s = Solver2(case, tname, nu=cfg['nu'], relax=cfg['relax'], n_nonorth=cfg['n_nonorth'], lap_limit=cfg['lap_limit'],
            limit_grad=cfg['limit_grad'], p_reltol=1e-9, lin_rtol=1e-11, wall_dist=caseio.wall_distance(case), verbose=False)
names = ('U', 'p', 'k', 'omega', 'nut')
old = {n: cp.asnumpy(getattr(s, n)) for n in names}; old['phi'] = cp.asnumpy(s.phi[:s.nIF])
s.correct_nut()                                  # OpenFOAM recomputes nut when it starts
s.step()
new = {n: cp.asnumpy(getattr(s, n)) for n in names}; new['phi'] = cp.asnumpy(s.phi[:s.nIF])
V = s.m.V
t1 = str(int(float(tname)) + 1)
print('%-6s %14s %14s %10s   %s' % ('field', 'OpenFOAM change', '|GPU - OpenFOAM|', 'ratio', 'median relative difference'))
for n in names + ('phi',):
    c = np.array(foamio.read_field(os.path.join(ref, t1, n))['internal'][1])
    w = 1.0 if n == 'phi' else (V[:, None] if c.ndim == 2 else V)
    a = np.abs((c - old[n]) * w).sum(); b = np.abs((new[n] - c) * w).sum()
    e = np.abs(new[n] - c); sc = np.abs(c)
    if e.ndim == 2:
        e, sc = e.max(axis=1), sc.max(axis=1)
    print('%-6s %14.4e %14.4e %10.2e   %.1e' % (n, a, b, b / max(a, 1e-300), np.median(e / (sc + 1e-30))))
