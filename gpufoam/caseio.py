"""Read an OpenFOAM case set-up (dictionaries and start fields) by asking OpenFOAM's own foamDictionary tool, so
that #include, $macros and patch-name patterns are resolved exactly as OpenFOAM resolves them."""
import os, re, subprocess, tempfile, shutil

def _fd(case, args):
    r = subprocess.run(['foamDictionary'] + args, cwd=case, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError('foamDictionary %s failed: %s' % (' '.join(args), r.stderr.strip()[-300:]))
    return r.stdout.strip()

def entry(case, path, key, default=None):
    try:
        return _fd(case, [path, '-entry', key, '-value'])
    except RuntimeError:
        if default is None:
            raise
        return default

def expand_fields(case, src='0.orig', names=('U', 'p', 'k', 'omega', 'nut')):
    """macro-free ASCII copies of the start fields in a temporary time directory; returns its name"""
    tname = '.gpu_start'
    out = os.path.join(case, tname)
    os.makedirs(out, exist_ok=True)
    for n in names:
        txt = _fd(case, ['-expand', os.path.join(src, n)])
        open(os.path.join(out, n), 'w').write(txt + '\n')
    return tname

def settings(case):
    """solver settings as the dict used by run scripts; raises if the case uses a scheme this solver lacks"""
    c = {}
    c['nu'] = float(entry(case, 'constant/transportProperties', 'nu').split()[-1])
    model = entry(case, 'constant/turbulenceProperties', 'RAS/RASModel', 'none')
    if model != 'kOmegaSST':
        raise NotImplementedError('turbulence model %s (only kOmegaSST)' % model)
    rel = entry(case, 'system/fvSolution', 'relaxationFactors/equations')
    c['relax'] = {}
    for k_, v in re.findall(r'("?[\w|()*.]+"?)\s+([\d.eE+-]+);', rel):
        for f in ('U', 'k', 'omega'):
            if re.fullmatch(k_.strip('"'), f):
                c['relax'][f] = float(v)
    for f in ('U', 'k', 'omega'):
        c['relax'].setdefault(f, 1.0)
    c['n_nonorth'] = int(entry(case, 'system/fvSolution', 'SIMPLE/nNonOrthogonalCorrectors', '0'))
    if entry(case, 'system/fvSolution', 'SIMPLE/consistent', 'no') not in ('yes', 'true', 'on'):
        raise NotImplementedError('SIMPLE without "consistent yes" (only SIMPLEC)')
    c['p_reltol'] = float(entry(case, 'system/fvSolution', 'solvers/p/relTol', '0.01'))
    lap = entry(case, 'system/fvSchemes', 'laplacianSchemes/default')
    m = re.fullmatch(r'Gauss linear (corrected|limited corrected ([\d.]+)|limited ([\d.]+))', lap)
    if not m:
        raise NotImplementedError('laplacian scheme "%s"' % lap)
    c['lap_limit'] = 1.0 if m.group(1) == 'corrected' else float(m.group(2) or m.group(3))
    gs = entry(case, 'system/fvSchemes', 'gradSchemes')
    gd = dict(re.findall(r'(\S+)\s+([^;]+);', gs.strip().strip('{}')))
    lim = []
    for f in ('U', 'p', 'k', 'omega'):
        sch = gd.get('grad(%s)' % f, gd.get('default', 'Gauss linear')).strip()
        if sch == 'cellLimited Gauss linear 1':
            lim.append(f)
        elif sch != 'Gauss linear':
            raise NotImplementedError('gradient scheme "%s" for %s' % (sch, f))
    c['limit_grad'] = lim
    ds = entry(case, 'system/fvSchemes', 'divSchemes')
    dd = dict(re.findall(r'(\S+)\s+([^;]+);', ds.strip().strip('{}')))
    du = dd.get('div(phi,U)', '').strip()
    if du not in ('bounded Gauss linearUpwindV grad(U)', 'bounded Gauss upwind'):
        raise NotImplementedError('div(phi,U) scheme "%s"' % du)
    c['first_order'] = du == 'bounded Gauss upwind'
    for f in ('k', 'omega'):
        if dd.get('div(phi,%s)' % f, '').strip() != 'bounded Gauss upwind':
            raise NotImplementedError('div(phi,%s) scheme "%s" (only bounded Gauss upwind)' % (f, dd.get('div(phi,%s)' % f)))
    c['endTime'] = int(float(entry(case, 'system/controlDict', 'endTime')))
    return c

def force_objects(case, mesh):
    """all forceCoeffs function objects of the case, with their patch lists resolved against the mesh"""
    fn = entry(case, 'system/controlDict', 'functions', '')
    names = [m for m in re.findall(r'^\s{0,4}(\w+)\s*$\s*\{', fn, re.M)]
    out = []
    for name in names:
        try:
            blk = entry(case, 'system/controlDict', 'functions/%s' % name)
        except RuntimeError:
            continue
        if not re.search(r'type\s+forceCoeffs;', blk):
            continue
        g = lambda k_, d=None: (re.search(r'\b%s\s+([^;]+);' % k_, blk) or [None, d])[1]
        vec = lambda t: [float(x) for x in t.replace('(', ' ').replace(')', ' ').split()]
        pats = [x.strip('"') for x in g('patches').replace('(', ' ').replace(')', ' ').split()]
        patches = [p['name'] for p in mesh.patches if any(re.fullmatch(x, p['name']) or
                   x in p.get('inGroups', '').replace('(', ' ').replace(')', ' ').split() for x in pats)]
        out.append(dict(name=name, Aref=float(g('Aref')), lRef=float(g('lRef')), Uinf=float(g('magUInf')),
                        CofR=vec(g('CofR', '(0 0 0)')), rho=float(g('rhoInf', '1')), patches=patches))
    return out

def wall_distance(case):
    """OpenFOAM's exact wall distance (meshWave), computed once in a scratch folder next to the case"""
    wd = case.rstrip('/') + '.gpu_walldist'
    out = os.path.join(wd, '0', 'wallDistance')
    pm = os.path.join(case, 'constant', 'polyMesh')
    stamp = os.path.join(wd, 'mesh_mtime')
    mt = str(os.path.getmtime(os.path.join(pm, 'points')))
    if os.path.exists(out) and os.path.exists(stamp) and open(stamp).read() == mt:
        return out
    shutil.rmtree(wd, ignore_errors=True)
    os.makedirs(os.path.join(wd, 'constant')); os.makedirs(os.path.join(wd, '0'))
    os.symlink(os.path.realpath(pm), os.path.join(wd, 'constant', 'polyMesh'))
    shutil.copytree(os.path.join(case, 'system'), os.path.join(wd, 'system'))
    r = subprocess.run(['checkMesh', '-time', '0', '-writeFields', '(wallDistance)'], cwd=wd, capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(out):
        raise RuntimeError('checkMesh wallDistance failed: ' + (r.stdout + r.stderr)[-300:])
    open(stamp, 'w').write(mt)
    return out
