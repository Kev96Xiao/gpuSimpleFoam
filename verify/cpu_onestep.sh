#!/bin/bash
# Reference for the cell-by-cell check: ONE OpenFOAM simpleFoam iteration from an existing solution, with the linear
# solvers converged tightly, written into a scratch case (mesh linked, nothing in the source case is changed).
#   bash cpu_onestep.sh <case> <time> [<scratch case>]
# The case must hold an undecomposed solution at <time> (U p k omega nut phi), e.g. after reconstructPar.
FOAM_BASHRC=${FOAM_BASHRC:-$(ls -d /usr/lib/openfoam/openfoam*/etc/bashrc 2>/dev/null | sort | tail -1)}
source "$FOAM_BASHRC"
SRC=$(realpath "$1"); T=$2; OUT=${3:-$SRC.onestep}
[ -d "$SRC/$T" ] || { echo "no time directory $SRC/$T"; exit 1; }
rm -rf "$OUT"; mkdir -p "$OUT/constant" "$OUT/$T"
ln -s "$(realpath "$SRC/constant/polyMesh")" "$OUT/constant/polyMesh"
cp "$SRC"/constant/*Properties "$OUT/constant/" 2>/dev/null
cp -r "$SRC/system" "$OUT/system"
for f in U p k omega nut phi; do cp "$SRC/$T/$f" "$OUT/$T/"; done
cd "$OUT" || exit 1
foamDictionary system/controlDict -entry startFrom -set latestTime > /dev/null
foamDictionary system/controlDict -entry endTime -set $((T + 1)) > /dev/null
foamDictionary system/controlDict -entry writeInterval -set 1 > /dev/null
foamDictionary system/controlDict -entry writeFormat -set binary > /dev/null
foamDictionary system/controlDict -entry functions -remove > /dev/null 2>&1
foamDictionary system/fvSolution -entry solvers -set '{ p { solver GAMG; smoother GaussSeidel; tolerance 1e-11; relTol 0; maxIter 500; } "(U|k|omega)" { solver PBiCGStab; preconditioner DILU; tolerance 1e-13; relTol 0; maxIter 1000; } }' > /dev/null
t0=$(date +%s)
simpleFoam > log.simpleFoam 2>&1
echo "simpleFoam exit $? ($(( $(date +%s) - t0 )) s); reference written to $OUT/$((T + 1))"
grep "Solving for" log.simpleFoam | cut -c1-110
