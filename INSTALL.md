# Installing gpuSimpleFoam

gpuSimpleFoam runs an OpenFOAM `simpleFoam` case (steady, incompressible, k-omega SST) on one NVIDIA GPU.
This guide takes a Windows 11 PC from nothing to a working, tested install. Allow about 30 minutes, most of it
downloads (roughly 6 GB in total).

It was built and tested on: Windows 11, WSL2 with Ubuntu 24.04, OpenFOAM v2606, an RTX 4070 Ti (12 GB),
NVIDIA driver 616.92. It has not been tested on a native Linux install, on other OpenFOAM versions, or on AMD or
Intel GPUs (AMD and Intel GPUs will not work: it needs CUDA).

## 1. What you need

| | Requirement |
|---|---|
| GPU | NVIDIA, supported by CUDA 12 (GTX 10-series or newer). Memory sets the largest mesh: about 1.3 GB per million cells at peak, so 12 GB handles about 7 million cells and 8 GB about 5 million. |
| System memory | 16 GB for meshes up to about 3 million cells, 32 GB for 7 million. |
| Disk | About 10 GB free: 3 GB for the Python environment, 2 GB for OpenFOAM, the rest for cases. |
| Windows | Windows 11, or Windows 10 version 21H2 or later. |

## 2. Windows: NVIDIA driver and WSL

1. Install the current NVIDIA driver for your card from <https://www.nvidia.com/drivers> (Game Ready or Studio).
   Do **not** install any NVIDIA driver inside Ubuntu later: WSL uses the Windows driver.
2. Open **PowerShell as Administrator** and install WSL with Ubuntu 24.04:

   ```powershell
   wsl --install -d Ubuntu-24.04
   ```

   Restart if asked. Ubuntu then opens once and asks you to create a user name and password; you will need that
   password for the `sudo` commands below.
3. Give WSL enough memory. By default it gets half of the PC's RAM. Create the file
   `C:\Users\<your Windows user>\.wslconfig` with the content below (adjust to your machine; leave about 8 GB
   for Windows), then run `wsl --shutdown` in PowerShell and reopen Ubuntu.

   ```ini
   [wsl2]
   memory=24GB
   processors=24
   swap=16GB
   ```

Everything from here on is typed in the **Ubuntu** terminal.

## 3. Check that Ubuntu sees the GPU

```bash
nvidia-smi
```

It must print a table with your GPU's name. If it says "command not found" or shows no GPU, update the Windows
NVIDIA driver and run `wsl --update` in PowerShell, then try again. Do not continue until this works.

## 4. Install OpenFOAM v2606

gpuSimpleFoam uses OpenFOAM for meshing and for reading the case files, so OpenFOAM must be installed.

```bash
curl https://dl.openfoam.com/add-debian-repo.sh | sudo bash
```

```bash
sudo apt-get update
```

```bash
sudo apt-get install -y openfoam2606-default
```

Check it:

```bash
source /usr/lib/openfoam/openfoam2606/etc/bashrc && simpleFoam -help | head -3
```

To have OpenFOAM available in every new terminal, add that `source` line to the end of `~/.bashrc`:

```bash
echo 'source /usr/lib/openfoam/openfoam2606/etc/bashrc' >> ~/.bashrc
```

## 5. Get the project files

```bash
sudo apt-get install -y git
```

```bash
git clone https://github.com/Kev96Xiao/gpuSimpleFoam.git ~/gpuSimpleFoam
```

The rest of this guide assumes the files are in `~/gpuSimpleFoam`.

## 6. Create the Python environment

```bash
sudo apt-get install -y python3-venv python3-pip
```

```bash
python3 -m venv ~/gpuenv
```

```bash
source ~/gpuenv/bin/activate && pip install --upgrade pip && pip install -r ~/gpuSimpleFoam/requirements.txt
```

This downloads about 1.5 GB: CuPy, PyAMG, SciPy and NVIDIA's CUDA 12 runtime libraries. No separate CUDA toolkit
is needed. The environment must be at `~/gpuenv`, or set the variable `GPUENV` to its location when you run.

Check that Python can use the GPU:

```bash
~/gpuenv/bin/python -c "import cupy as cp; print(cp.cuda.runtime.getDeviceProperties(0)['name'].decode(), float(cp.arange(10).sum()))"
```

It must print your GPU's name followed by `45.0`.

## 7. Test with the OpenFOAM motorBike tutorial

This meshes the tutorial with OpenFOAM, runs it on the CPU, then runs the same case on the GPU, so you can
compare the two. The tutorial uses 6 CPU cores.

```bash
mkdir -p ~/run && cp -r $FOAM_TUTORIALS/incompressible/simpleFoam/motorBike ~/run/motorBike
```

```bash
cd ~/run/motorBike && ./Allrun
```

`Allrun` takes about 5 minutes (meshing, then 500 iterations on the CPU). Then run the GPU solver on the same case:

```bash
bash ~/gpuSimpleFoam/gpuSimpleFoam ~/run/motorBike -avg 100
```

Expected output on the last lines (RTX 4070 Ti; times scale with your GPU):

```
finished 500 iterations: solver 45 s (0.09 s/iteration), total wall time 63 s, GPU memory peak 0.5 GB
mean of the last 100 iterations (forceCoeffs1): Cd 0.4177 +-0.0013  Cl 0.0717 +-0.0004 ...
results written to /home/<you>/run/motorBike_gpu/500
```

OpenFOAM's own result for this case is Cd 0.416 and Cl 0.072; see the last lines of
`~/run/motorBike/postProcessing/forceCoeffs1/0/coefficient.dat` (columns 2 and 5). If your GPU numbers are within
about 1% of that, the install is good.

## 8. Run your own case

Prepare the case exactly as for OpenFOAM, up to the point where you would start `simpleFoam`:

- the mesh in `constant/polyMesh` (not decomposed: if you meshed in parallel, run `reconstructParMesh -constant`);
- start fields in `0.orig` (or `0`): `U p k omega nut`;
- the usual `system/controlDict`, `fvSchemes`, `fvSolution` and `constant/transportProperties`,
  `turbulenceProperties`.

Then:

```bash
bash ~/gpuSimpleFoam/gpuSimpleFoam ~/run/myCase
```

- It runs `endTime` iterations (from `controlDict`). Results go to `~/run/myCase_gpu`, as a normal OpenFOAM time
  directory with `U p k omega nut phi Cp yPlus`. Open `myCase_gpu/myCase_gpu.foam` in ParaView.
- Force coefficients are written every iteration to `myCase_gpu/postProcessing/<name>/0/coefficient.dat` for
  each `forceCoeffs` entry in `controlDict`.
- To continue a finished GPU run: `bash ~/gpuSimpleFoam/gpuSimpleFoam ~/run/myCase_gpu -start 1500 -iters 1000`.
- Other options: `-iters N`, `-upwind N` (first-order start-up iterations on a cold start, default 150),
  `-write N` (also save every N iterations), `-out <folder>`, `-avg N` (iterations averaged in the final report).

Keep cases inside Ubuntu (for example `~/run`), not under `/mnt/c`: file access to the Windows drive is slow.

## 9. What it supports

- Solver: steady incompressible, SIMPLEC (`consistent yes` in `fvSolution`).
- Turbulence: k-omega SST with wall functions.
- Schemes: `bounded Gauss linearUpwindV grad(U)` or `bounded Gauss upwind` for U; `bounded Gauss upwind` for
  k and omega; `Gauss linear` or `cellLimited Gauss linear 1` gradients; `Gauss linear corrected` or
  `Gauss linear limited corrected <x>` laplacians.
- Boundary types: `fixedValue`, `noSlip`, `movingWallVelocity`, `rotatingWallVelocity`, `inletOutlet`, `slip`,
  `symmetry`, `zeroGradient`, `calculated`, `nutkWallFunction`, `nutUSpaldingWallFunction`, `omegaWallFunction`,
  `kqRWallFunction`.
- One GPU, one mesh region, static mesh.

Anything else (other turbulence models, transient runs, cyclic patches, MRF, porous zones, other schemes) stops
the run at start-up with a message naming what is not supported. Use OpenFOAM on the CPU for those cases.

## 10. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `nvidia-smi: command not found` in Ubuntu | Windows NVIDIA driver missing or too old, or WSL too old. Update the driver, run `wsl --update` in PowerShell, restart WSL with `wsl --shutdown`. |
| `gpuSimpleFoam: OpenFOAM not found` | OpenFOAM is not under `/usr/lib/openfoam`. Set `FOAM_BASHRC=/path/to/etc/bashrc` before the command. |
| `gpuSimpleFoam: Python environment ... not found` | The environment is not at `~/gpuenv`. Redo step 6 or set `GPUENV=/path/to/env`. |
| `ImportError` or "CuPy failed to load libnvrtc / libcublas" | The NVIDIA runtime wheels are missing. Run `pip install -r requirements.txt` again inside the environment. |
| `cupy.cuda.memory.OutOfMemoryError`, or iterations suddenly several times slower | The GPU is out of memory. Close programs that use GPU memory (ParaView with a case loaded, games, browsers with many tabs) and check with `nvidia-smi`. If the mesh itself is too large (more than about 0.75 million cells per GB of GPU memory), use a smaller mesh or the CPU. |
| `NotImplementedError: boundary type ...` or `... scheme ...` | The case uses a feature outside the list in section 9. |
| `foamDictionary ... failed` | A dictionary in the case has a syntax error or a missing `#include` file; run `foamDictionary system/fvSchemes` yourself to see OpenFOAM's message. |
| `Killed` while reading the mesh | WSL ran out of system memory. Raise `memory=` in `.wslconfig` (step 2). |
| First iteration takes 20 to 60 seconds | Normal: the CUDA kernels are compiled once and the multigrid hierarchy is built on the CPU. |

## 11. Uninstall

```bash
rm -rf ~/gpuenv ~/gpuSimpleFoam
```

OpenFOAM can be removed with `sudo apt-get remove 'openfoam2606*'`. Scratch folders named
`<case>.gpu_walldist` (wall-distance cache) and `<case>/.gpu_start` (expanded start fields) can be deleted at any time.
