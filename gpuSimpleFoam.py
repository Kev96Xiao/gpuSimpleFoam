"""gpuSimpleFoam: run an OpenFOAM simpleFoam case (steady incompressible RANS, k-omega SST) on one NVIDIA GPU.

  gpuSimpleFoam <case> [-start 0.orig|<time>] [-iters N] [-upwind N] [-out <folder>] [-write N]

The case is a normal OpenFOAM case (mesh in constant/polyMesh, settings in system/, start fields in 0.orig or 0).
Settings are read from the case's own dictionaries.  Results are written as an OpenFOAM time directory into
<case>_gpu (mesh linked, not copied), with force coefficients in postProcessing/<name>/0/coefficient.dat."""
import sys, os, time, argparse, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser(prog='gpuSimpleFoam')
ap.add_argument('case'); ap.add_argument('-start', default=None); ap.add_argument('-iters', type=int, default=None)
ap.add_argument('-upwind', type=int, default=150, help='first-order start-up iterations for a cold start')
ap.add_argument('-out', default=None); ap.add_argument('-write', type=int, default=0, help='also write every N iterations')
ap.add_argument('-avg', type=int, default=500, help='iterations averaged for the final force report')
a = ap.parse_args()
case = os.path.abspath(os.path.expanduser(a.case))
out = os.path.abspath(os.path.expanduser(a.out)) if a.out else (case if case.rstrip('/').endswith('_gpu') else case.rstrip('/') + '_gpu')
from gpufoam import caseio
cfg = caseio.settings(case)
start = a.start or ('0.orig' if os.path.isdir(os.path.join(case, '0.orig')) else '0')
cold = not os.path.exists(os.path.join(case, start, 'phi'))
tname = caseio.expand_fields(case, start) if cold else start
it0 = 0 if cold else int(float(start))                # a restart continues the iteration count
n = a.iters or max(cfg['endTime'] - it0, 0)
import cupy as cp
from gpufoam.solver2 import Solver2
from gpufoam.output import write_results
from gpufoam.caseio import force_objects
t0 = time.time()
print('gpuSimpleFoam: %s  (%s start from %s, %d iterations)' % (case, 'cold' if cold else 'restart', start, n), flush=True)
print('settings: nu %.4g, relax %s, nNonOrth %d, laplacian limit %.2f, limited gradients %s, p relTol %.3g' % (
    cfg['nu'], cfg['relax'], cfg['n_nonorth'], cfg['lap_limit'], cfg['limit_grad'], cfg['p_reltol']), flush=True)
upw = 10 ** 9 if cfg['first_order'] else (a.upwind if cold else 0)
s = Solver2(case, tname, nu=cfg['nu'], relax=cfg['relax'], n_nonorth=cfg['n_nonorth'], lap_limit=cfg['lap_limit'],
            limit_grad=cfg['limit_grad'], p_reltol=cfg['p_reltol'], upwind_iters=upw, amg_rebuild=300,
            wall_dist=caseio.wall_distance(case))
fos = force_objects(case, s.m)
if cold:
    s.phi = cp.zeros(s.nF); s.phi[s.nIF:] = cp.sum(s.Sf[s.nIF:] * s.bvalues_U(s.U)[0], axis=1)
    s.potential_init()
s.correct_nut()                       # as OpenFOAM does at start-up
print('set-up %.0f s, GPU memory %.1f GB' % (time.time() - t0, s.pool.used_bytes() / 1e9), flush=True)
os.makedirs(out, exist_ok=True)
files = {}
for fo in fos:
    d = os.path.join(out, 'postProcessing', fo['name'], str(it0)); os.makedirs(d, exist_ok=True)
    files[fo['name']] = open(os.path.join(d, 'coefficient.dat'), 'w')
    files[fo['name']].write('# Force and moment coefficients (gpuSimpleFoam)\n# magUInf : %g\n# lRef : %g\n# Aref : %g\n# CofR : %s\n'
                            '# Time\tCd\tCl\tCl(f)\tCl(r)\tCmPitch\tFx[N]\tFz[N]\n' % (fo['Uinf'], fo['lRef'], fo['Aref'], fo['CofR']))
def coeffs(fo):
    Fp, Fv, M = s.forces(fo['patches'], cofr=fo['CofR'])
    q = 0.5 * fo['Uinf'] ** 2 * fo['Aref']
    F = Fp + Fv
    cd, cl, cm = F[0] / q, F[2] / q, M[1] / (q * fo['lRef'])
    return cd, cl, 0.5 * cl + cm, 0.5 * cl - cm, cm, fo['rho'] * F[0], fo['rho'] * F[2]
hist = []; tsolve = 0.0
for i in range(n):
    dt = s.step(); tsolve += dt
    for fo in fos:
        c = coeffs(fo)
        files[fo['name']].write('%d\t' % (it0 + s.it) + '\t'.join('%.8e' % v for v in c) + '\n')
        if fo is fos[0]:
            hist.append(c)
    c = hist[-1] if hist else (0,) * 7
    if s.it <= 3 or s.it % 50 == 0 or i == n - 1:
        print('Time = %d  (%.2f s)  residuals Ux %.1e Uy %.1e Uz %.1e p %.1e k %.1e omega %.1e  continuity %.1e  Cd %.4f Cl %.4f' % (
            it0 + s.it, dt, *s.res_U, s.res_p, s.res_k, s.res_om, s.cont, c[0], c[1]), flush=True)
    if not np.isfinite(s.cont):
        print('DIVERGED at iteration %d' % s.it); break
    if a.write and s.it % a.write == 0 and i < n - 1:
        write_results(s, out, str(it0 + s.it), fos[0]['Uinf'] if fos else 1.0)
for f in files.values():
    f.close()
td = write_results(s, out, str(it0 + s.it), fos[0]['Uinf'] if fos else 1.0)
h = np.array(hist); m = min(len(h), a.avg)
print('\nfinished %d iterations: solver %.0f s (%.2f s/iteration), total wall time %.0f s, GPU memory peak %.1f GB' % (
    len(h), tsolve, tsolve / max(len(h), 1), time.time() - t0, getattr(s, 'mem_peak', 0) / 1e9))
if len(h):
    mu, sd = h[-m:].mean(0), h[-m:].std(0)
    print('mean of the last %d iterations (%s): Cd %.4f +-%.4f  Cl %.4f +-%.4f  Cl(f) %.4f  Cl(r) %.4f  drag %.1f N  lift %.1f N' % (
        m, fos[0]['name'], mu[0], sd[0], mu[1], sd[1], mu[2], mu[3], mu[5], mu[6]))
print('results written to', td)
