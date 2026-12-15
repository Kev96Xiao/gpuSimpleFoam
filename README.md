# gpuSimpleFoam

A small GPU solver for OpenFOAM `simpleFoam` cases: steady, incompressible RANS with k-omega SST, on one NVIDIA
GPU. It reads a normal OpenFOAM case, runs the whole SIMPLE loop on the GPU, and writes normal OpenFOAM results.
Meshing and pre-processing stay in OpenFOAM.

It is about 2,000 lines of Python (CuPy) with hand-written CUDA kernels compiled at run time. It was written to
get external car aerodynamics cases of about 7 million cells onto a single 12 GB consumer GPU under WSL2.

> This offering is not approved or endorsed by OpenCFD Limited, producer and distributor of the OpenFOAM software
> via www.openfoam.com, and owner of the OPENFOAM® and OpenCFD® trade marks.

## Status

A working research code with a deliberately narrow scope. It has been tested on one machine: Windows 11 with
WSL2 (Ubuntu 24.04), OpenFOAM v2606, an RTX 4070 Ti (12 GB). Expect rough edges anywhere else.

## Measured performance

Same case, same settings, OpenFOAM v2606 on the CPU against gpuSimpleFoam on an RTX 4070 Ti (double precision).

| Case | Cells | OpenFOAM, per iteration | gpuSimpleFoam, per iteration | Speed-up | GPU memory peak |
|---|---|---|---|---|---|
| motorBike tutorial | 0.35M | 0.23 s (6 cores, Ryzen 9 7900X) | 0.08 s | 2.8x | 0.5 GB |
| Car, external aero | 2.55M | 2.6 s (12 cores) | 0.25 s | 10x | 3.0 GB |
| Car, rotating wheels, moving ground | 6.87M | 8.2 s (12 cores) | 0.75 s steady, 0.90 s average | 9-11x | 8.8 GB |

The largest case took 26 minutes for 1,500 iterations from a cold start, set-up included, against 205 minutes on
the CPU. Small meshes leave the GPU underused; the gain grows with mesh size.

## How well it matches OpenFOAM

- **One iteration, cell by cell.** With both codes' linear solvers converged tightly, one gpuSimpleFoam iteration
  from OpenFOAM's fields differs from one OpenFOAM iteration by a median relative 1e-8 to 1e-6 in U, p, k, omega
  and nut (motorBike tutorial and the 6.87M-cell car case). The scripts in [`verify/`](verify) reproduce this
  check on any case.
- **Converged forces.** motorBike tutorial, 500 iterations from a cold start: Cd 0.4177 and Cl 0.0718, against
  OpenFOAM's 0.4164 and 0.0721. On the 6.87M-cell car case, drag and rear-axle lift agree within 1-3%.
- **Caveat.** Steady RANS of a bluff body does not always settle to one state. On the car case the front-axle
  lift depends on how the run was started, on either solver, by more than the difference between the solvers.

## How it works

- Everything inside the iteration loop lives in explicit GPU (device) memory. CUDA unified/managed memory is not
  used; under WSL2 it makes every kernel launch pay for all managed memory the process holds.
- Matrices keep OpenFOAM's LDU layout (diagonal, lower, upper per face). Matrix products and assembly are cell
  loops that gather over a cell-to-face table, so there are no atomics and results are reproducible.
- Pressure is solved by conjugate gradients preconditioned with smoothed-aggregation multigrid. The hierarchy is
  built on the CPU by [PyAMG](https://github.com/pyamg/pyamg) and reused for many iterations; the V-cycle
  (Chebyshev smoothing) runs on the GPU and its finest level always uses the current matrix.
- The discretisation follows OpenFOAM's `simpleFoam` term by term so that results can be compared field by field.
- The case set-up is read with OpenFOAM's own `foamDictionary`, so `#include`, `$macros` and patch-name patterns
  resolve exactly as in OpenFOAM. The exact wall distance comes from `checkMesh`. OpenFOAM must therefore be
  installed.

### Relation to other projects

The core design (device-resident data, OpenFOAM's LDU matrix kept as is, one-thread-per-cell gather kernels,
multigrid-preconditioned CG for pressure with a reused hierarchy, field-by-field checks against OpenFOAM) is the
same as in [brae](https://github.com/simd-ai/brae), and the per-cell gather design here follows brae's
memory-model document. brae is a much larger C++/CUDA code with more solvers, turbulence models and boundary
conditions, and needs no OpenFOAM install; if it covers your case and fits your GPU, use it. gpuSimpleFoam is a
compact Python alternative with a smaller memory footprint (about 1.3 GB per million cells at peak) that also
handles `rotatingWallVelocity` and `nutUSpaldingWallFunction`.

## Install and run

See [INSTALL.md](INSTALL.md) for a from-scratch install on Windows with WSL2, including a test on the OpenFOAM
motorBike tutorial.

```bash
bash gpuSimpleFoam ~/run/myCase
```

- Settings come from the case's own `system/fvSchemes`, `fvSolution`, `controlDict` and `constant/` files.
- Results go to `<case>_gpu` as an OpenFOAM time directory (`U p k omega nut phi Cp yPlus`), with the mesh linked
  rather than copied. Open `<case>_gpu/<case>_gpu.foam` in ParaView.
- Force coefficients are written every iteration to `<case>_gpu/postProcessing/<name>/0/coefficient.dat` for each
  `forceCoeffs` entry in `controlDict` (columns `Cd Cl Cl(f) Cl(r) CmPitch`).
- Options: `-iters N`, `-start <time>` (restart), `-upwind N` (first-order start-up iterations on a cold start,
  default 150), `-write N`, `-out <folder>`, `-avg N`.

## What it supports

- Steady incompressible flow, SIMPLEC (`consistent yes`), one GPU, one region, static mesh.
- k-omega SST with wall functions.
- `bounded Gauss linearUpwindV grad(U)` or `bounded Gauss upwind` for U; `bounded Gauss upwind` for k and omega;
  `Gauss linear` or `cellLimited Gauss linear 1` gradients; `Gauss linear corrected` or
  `Gauss linear limited corrected <x>` laplacians.
- Boundary types: `fixedValue`, `noSlip`, `movingWallVelocity`, `rotatingWallVelocity`, `inletOutlet`, `slip`,
  `symmetry`, `zeroGradient`, `calculated`, `nutkWallFunction`, `nutUSpaldingWallFunction`, `omegaWallFunction`,
  `kqRWallFunction`.

Anything else stops the run at start-up with a message naming the unsupported item.

## Verifying against OpenFOAM yourself

```bash
bash verify/cpu_onestep.sh ~/run/myCase 500        # one tightly converged OpenFOAM iteration, in myCase.onestep
python verify/compare_onestep.py ~/run/myCase 500  # one GPU iteration from the same fields, compared cell by cell
```

The case needs an undecomposed solution at that time (`U p k omega nut phi`). Run the second command inside the
Python environment with OpenFOAM sourced.

## Files

- `gpuSimpleFoam`, `gpuSimpleFoam.py`: launcher and main program.
- `gpufoam/solver2.py`, `kernels.py`, `amg2.py`: the solver, the CUDA kernels and the multigrid preconditioner.
- `gpufoam/solver.py`, `amg.py`: a plain CuPy reference implementation of the same numerics (much more memory).
- `gpufoam/mesh.py`, `foamio.py`, `caseio.py`, `output.py`: mesh geometry, OpenFOAM file reading and writing.
- `verify/`: the one-iteration comparison against OpenFOAM.
- `plot_cpu_vs_gpu.py`: force histories of a CPU and a GPU run of the same case.

## Licence

GPL-3.0-or-later, see [LICENSE](LICENSE). The numerical methods follow OpenFOAM (GPL-3.0), whose source was
consulted to match its discretisation.
