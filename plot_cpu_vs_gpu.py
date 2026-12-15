"""Force history of the same case from OpenFOAM (CPU) and gpuSimpleFoam (GPU).
   python3 plot_cpu_vs_gpu.py <cpu case> <gpu case> <out.png>"""
import sys, glob, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
def load(case):
    rows = {}
    for f in sorted(glob.glob(case + '/postProcessing/forceCoeffs/*/coefficient.dat'), key=lambda p: float(p.split('/')[-2])):
        hdr = [l for l in open(f) if l.startswith('#')][-1].lstrip('#').split()
        for r in np.loadtxt(f, ndmin=2): rows[r[0]] = r
    a = np.array([rows[k] for k in sorted(rows)]); c = {h: i for i, h in enumerate(hdr)}
    return a[:, 0], a[:, c['Cd']], a[:, c['Cl']], a[:, c['Cl(f)']], a[:, c['Cl(r)']]
cpu, gpu, out = sys.argv[1:4]
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
for case, lab, col in ((cpu, 'OpenFOAM, 12 CPU cores', '#444444'), (gpu, 'gpuSimpleFoam, RTX 4070 Ti', '#1f77b4')):
    t, cd, cl, clf, clr = load(case)
    m = t > 1000
    ax[0].plot(t, cd, color=col, lw=1, label='%s  (mean %.4f)' % (lab, cd[m].mean()))
    ax[1].plot(t, cl, color=col, lw=1, label='%s  (mean %.4f)' % (lab, cl[m].mean()))
    ax[2].plot(t, clf, color=col, lw=1, label='front %.4f' % clf[m].mean()); ax[2].plot(t, clr, color=col, lw=1, ls='--', label='rear %.4f' % clr[m].mean())
for a, yl, lim in zip(ax, ('Cd', 'Cl', 'Cl front (solid) / rear (dashed)'), ((0.4, 0.7), (-0.6, -0.1), (-0.5, 0.15))):
    a.set_xlabel('iteration'); a.set_ylabel(yl); a.set_ylim(*lim); a.grid(alpha=0.3); a.legend(fontsize=8); a.axvline(150, color='grey', ls=':', lw=1)
fig.suptitle('Same case on CPU and GPU (means over iterations > 1000)')
fig.tight_layout(); fig.savefig(out, dpi=130); print('saved', out)
