#!/bin/sh
# Record one run of every GPU program into runs/<date>/, files prefixed gpu_.
# Run inside the PyTorch container, from the programs/gpu directory, with exactly one GPU
# visible (it appears as device 0).
set -u
out=$(cd ../../runs && pwd)/${RUN_DATE:?set RUN_DATE}
mkdir -p "$out"
export OUT="$out"
export PYTHONHASHSEED=0
export TRITON_CACHE_DIR=/tmp/triton-cache
export TORCHINDUCTOR_CACHE_DIR=/tmp/inductor-cache
export TORCHINDUCTOR_COMPILE_THREADS=8
ulimit -c 0

python3 versions.py > "$out/gpu_versions.txt" 2>&1

# One program: standard output to gpu_<name>.tsv (or .txt), standard error and exit status
# to gpu_<name>.err.
rec() {
  name=$1; ext=$2; shift 2
  echo "== $name"
  "$@" > "$out/gpu_$name.$ext" 2> "$out/gpu_$name.err"; echo "exit $?" >> "$out/gpu_$name.err"
}

rec capture txt python3 capture.py
rec fusion tsv python3 fusion.py
rec codegen tsv python3 codegen.py
rec attention tsv python3 attention.py
rec compilers tsv python3 compilers.py
# Guards and recompilation as the batch size changes; the Dynamo log is the text record.
echo "== recompiles"
TORCH_LOGS="recompiles,guards" TORCHINDUCTOR_FX_GRAPH_CACHE=0 python3 recompiles.py \
  > "$out/gpu_recompiles.tsv" 2> "$out/gpu_recompiles.txt"
echo "exit $?" > "$out/gpu_recompiles.err"
rec autotune tsv python3 autotune.py
# What Inductor's max-autotune picks for the same matmul; its autotuning log is on stderr.
rm -rf /tmp/inductor-cache
echo "== autotune_inductor"
python3 autotune.py --inductor 4096 > "$out/gpu_autotune_inductor.tsv" 2> "$out/gpu_autotune_inductor.err"
echo "exit $?" >> "$out/gpu_autotune_inductor.err"
# capture.py prints nothing on success except the print() of the traced function.
[ -s "$out/gpu_capture.txt" ] || rm -f "$out/gpu_capture.txt"

cd "$out" && sha256sum gpu_* > GPU_SHA256SUMS
