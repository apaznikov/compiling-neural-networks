#!/bin/sh
# Record the supplementary run (kerneltime.py) into runs/<date>/, files prefixed gpu_kt_ so that no name repeats an
# earlier run's. Run inside the PyTorch container (container.sh), from programs/gpu, with one GPU visible (device 0).
# DRY=1 passes --dry (CPU, toy sizes); such a folder is not a record.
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
rm -f /tmp/hostload-snapshot.json

if [ -z "$D" ]; then
  python3 versions.py > "$out/gpu_kt_versions.txt" 2>&1
  nvidia-smi -q | grep -v -i -E 'uuid|serial' > "$out/gpu_kt_nvidia_smi.txt" 2>&1
fi

# One program: standard output to gpu_kt_<name>.tsv, standard error and exit status to gpu_kt_<name>.err; the host's
# load before and after it to gpu_kt_host.txt.
rec() {
  name=$1; shift
  echo "== $name"
  python3 hostload.py "before $name" >> "$out/gpu_kt_host.txt"
  "$@" > "$out/gpu_kt_$name.tsv" 2> "$out/gpu_kt_$name.err"; echo "exit $?" >> "$out/gpu_kt_$name.err"
  python3 hostload.py "after $name" >> "$out/gpu_kt_host.txt"
}

rec int4pack python3 kerneltime.py int4pack $D
rec cublas_kernels python3 kerneltime.py cublas $D
rec attention python3 kerneltime.py attention $D
rec int4 python3 kerneltime.py int4 $D
rec compile_kernels python3 kerneltime.py compile $D

cd "$out" && sha256sum gpu_kt_* > GPU_SHA256SUMS
