#!/bin/sh
# Record the programs added for chapters 17 (autodiff) and 18 (serving) into runs/<date>/, files prefixed gpu_,
# as run.sh does for the others. Run inside the PyTorch container (container.sh), from programs/gpu, with exactly
# one GPU visible (device 0). DRY=1 passes --dry to every program (CPU, toy sizes; no GPU needed), to check
# that they run; such a folder is not a record.
set -u
D=${DRY:+--dry}
out=$(cd ../../runs && pwd)/${RUN_DATE:?set RUN_DATE}
mkdir -p "$out"
export OUT="$out"
export PYTHONHASHSEED=0
export TRITON_CACHE_DIR=/tmp/triton-cache
export TORCHINDUCTOR_CACHE_DIR=/tmp/inductor-cache
export TORCHINDUCTOR_COMPILE_THREADS=8
ulimit -c 0

if [ -z "$D" ]; then
  python3 versions.py > "$out/gpu_versions.txt" 2>&1
  # the GPU as the run starts, without its UUID and serial numbers
  nvidia-smi -q | grep -v -i -E 'uuid|serial' > "$out/gpu_nvidia_smi.txt" 2>&1
fi

# One program: standard output to gpu_<name>.tsv, standard error and exit status to gpu_<name>.err.
rec() {
  name=$1; shift
  echo "== $name"
  "$@" > "$out/gpu_$name.tsv" 2> "$out/gpu_$name.err"; echo "exit $?" >> "$out/gpu_$name.err"
}

rec turing python3 turing.py $D
rec autodiff python3 autodiff.py $D
# The graphs torch.compile's AOTAutograd makes for the same block; the log (standard error) is the record.
echo "== autodiff_compile"
TORCH_LOGS="aot_joint_graph,aot_graphs" python3 autodiff.py --compile-log $D \
  > "$out/gpu_autodiff_compile.txt" 2> "$out/gpu_autodiff_compile_log.txt"
echo "exit $?" > "$out/gpu_autodiff_compile.err"
rec int4 python3 int4.py $D
rec serving python3 serving.py $D

cd "$out" && sha256sum gpu_* > GPU_SHA256SUMS
