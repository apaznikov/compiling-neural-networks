#!/bin/bash
# Run a command in the PyTorch container of the GPU records, on a host whose Docker has no NVIDIA runtime: the
# GPU is passed as device nodes and the host driver's user-space libraries are mounted read-only where CUDA and
# Triton look for them. Run from the repository root:
#
#   GPUS="" programs/gpu/container.sh sh -c 'cd programs/gpu && python3 autodiff.py --dry'   (no GPU)
#   GPUS="0" programs/gpu/container.sh sh -c 'cd programs/gpu && RUN_DATE=... ./run-extra.sh'
#
# GPUS lists nvidia-smi indices; the container sees them renumbered from 0. The repository is mounted at /w.
# The container has no network, its host name is "gpu" (so no record names the machine), it runs as the
# calling user with HOME=/tmp, and it gets 8 CPUs.
set -eu
IMAGE=pytorch/pytorch@sha256:0cf3402e946b7c384ba943ee05c90b4c5a4a05227923921f2b0918c011cfaf56  # 2.6.0-cuda12.4-cudnn9-devel
DRV=${DRIVER_VERSION:-595.71.05}
LIB=/usr/lib/x86_64-linux-gnu
opts=(--rm --cpus=8 --network none --hostname gpu --shm-size=2g -u "$(id -u):$(id -g)" -e HOME=/tmp
      -v "$PWD:/w" -w /w)
# CPUSET (optional) pins the container to those host CPUs, for example CPUSET=40-47; without it the container may
# run on any CPU, 8 at a time.
if [ -n "${CPUSET:-}" ]; then opts+=(--cpuset-cpus "$CPUSET"); fi
if [ -n "${GPUS:-}" ]; then
  for g in $GPUS; do opts+=(--device "/dev/nvidia$g"); done
  opts+=(--device /dev/nvidiactl --device /dev/nvidia-uvm --device /dev/nvidia-uvm-tools)
  # The driver's libraries under the .so.1 names programs open: CUDA itself, the PTX JIT and NVML. libcuda
  # also under its unversioned name, which Triton links its launcher against (-lcuda, in TRITON_LIBCUDA_PATH).
  for l in libcuda libnvidia-ptxjitcompiler libnvidia-ml; do
    [ -s "$LIB/$l.so.$DRV" ] || { echo "missing $LIB/$l.so.$DRV" >&2; exit 1; }
    opts+=(-v "$LIB/$l.so.$DRV:$LIB/$l.so.1:ro")
  done
  opts+=(-v "$LIB/libcuda.so.$DRV:$LIB/libcuda.so:ro" -e "TRITON_LIBCUDA_PATH=$LIB")
  # nvidia-smi of the same driver version, for the run records.
  opts+=(-v "$(command -v nvidia-smi):/usr/local/bin/nvidia-smi:ro")
fi
exec docker run "${opts[@]}" "$IMAGE" "$@"
