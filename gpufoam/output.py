"""Write the GPU solver's fields as an OpenFOAM time directory (binary), so ParaView and OpenFOAM tools read them."""
import os, shutil, numpy as np, cupy as cp
from . import foamio

def _fmt(v):
    kind, x = v
    if kind == 'uniform':
        return 'uniform %s' % ('(%s)' % ' '.join('%.10g' % a for a in x) if isinstance(x, np.ndarray) else '%.10g' % x)
    if kind == 'raw':
        xs = x if isinstance(x, list) else [x]
        return ' '.join('(%s)' % ' '.join('%.10g' % a for a in t) if isinstance(t, np.ndarray) else str(t) for t in xs)
    return None

def write_results(s, outcase, tname, Uinf, link_mesh=True):
    """s: solver; outcase: case folder to write (created; mesh linked from the source case)"""
    m, nIF = s.m, s.nIF
    os.makedirs(os.path.join(outcase, 'constant'), exist_ok=True)
    src = s.case
    pm = os.path.join(outcase, 'constant', 'polyMesh')
    if not os.path.exists(pm):
        os.symlink(os.path.join(src, 'constant', 'polyMesh'), pm)
    for f in ('transportProperties', 'turbulenceProperties'):
        if os.path.exists(os.path.join(src, 'constant', f)) and not os.path.exists(os.path.join(outcase, 'constant', f)):
            shutil.copy(os.path.join(src, 'constant', f), os.path.join(outcase, 'constant', f))
    if not os.path.exists(os.path.join(outcase, 'system')):
        shutil.copytree(os.path.join(src, 'system'), os.path.join(outcase, 'system'))
    tdir = os.path.join(outcase, tname)
    os.makedirs(tdir, exist_ok=True)
    open(os.path.join(outcase, os.path.basename(outcase.rstrip('/')) + '.foam'), 'a').close()
    Ub = cp.asnumpy(s.bvalues_U(s.U)[0])
    bv = {'U': Ub, 'p': cp.asnumpy(s.bvalues_scalar('p', s.p)[0]), 'k': cp.asnumpy(s.bvalues_scalar('k', s.k)[0]),
          'omega': cp.asnumpy(s.bvalues_scalar('omega', s.omega)[0]), 'nut': cp.asnumpy(s.nutb)}
    dims = {'U': '[0 1 -1 0 0 0 0]', 'p': '[0 2 -2 0 0 0 0]', 'k': '[0 2 -2 0 0 0 0]', 'omega': '[0 0 -1 0 0 0 0]',
            'nut': '[0 2 -1 0 0 0 0]'}
    for name in ('U', 'p', 'k', 'omega', 'nut'):
        bnd = {}
        for pch in m.patches:
            raw = s.rawbc[name][pch['name']]
            ent = [('type', raw['type'][1])]
            for k_, v in raw.items():
                if k_ in ('type', 'value'):
                    continue
                t = _fmt(v)
                ent.append((k_, t if t is not None else v[1]))
            ent.append(('value', bv[name][pch['bslice']]))
            bnd[pch['name']] = ent
        foamio.write_field(os.path.join(tdir, name), 'volVectorField' if name == 'U' else 'volScalarField', dims[name],
                           cp.asnumpy(getattr(s, name)), bnd, tname)
    phi = cp.asnumpy(s.phi)
    foamio.write_field(os.path.join(tdir, 'phi'), 'surfaceScalarField', '[0 3 -1 0 0 0 0]', phi[:nIF],
                       {p['name']: [('type', 'calculated'), ('value', phi[p['slice']])] for p in m.patches}, tname)
    q = 0.5 * Uinf ** 2
    foamio.write_field(os.path.join(tdir, 'Cp'), 'volScalarField', '[0 0 0 0 0 0 0]', cp.asnumpy(s.p) / q,
                       {p['name']: [('type', 'calculated'), ('value', bv['p'][p['bslice']] / q)] for p in m.patches}, tname)
    # y+ on walls:  y * sqrt((nu + nut_w) |dU/dn|) / nu
    yp = np.zeros(s.nB)
    wf = cp.asnumpy(s.wf)
    magGradU = cp.linalg.norm(s.U[s.wcell] - s.bval['U'][s.wf], axis=1) * s.wdelta
    yp[wf] = cp.asnumpy(s.ywall * cp.sqrt((s.nu + s.nutb[s.wf]) * magGradU) / s.nu)
    foamio.write_field(os.path.join(tdir, 'yPlus'), 'volScalarField', '[0 0 0 0 0 0 0]', np.zeros(s.nC),
                       {p['name']: [('type', 'calculated'), ('value', yp[p['bslice']])] for p in m.patches}, tname)
    return tdir
