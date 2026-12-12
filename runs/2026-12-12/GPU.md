# GPU records of 12 Dec 2026

Every program in `programs/gpu/`, run once by `programs/gpu/run.sh` inside a PyTorch container.
The records are the files `gpu_*` in this directory; `GPU_SHA256SUMS` covers them.

- GPU: one NVIDIA GeForce RTX 2080 Ti (Turing, sm_75, 68 SMs, 11 GB GDDR6). Driver 595.71.05
  (CUDA 13.2-capable); `gpu_versions.txt` lists what the container saw.
- Image: `pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel`,
  `pytorch/pytorch@sha256:0cf3402e946b7c384ba943ee05c90b4c5a4a05227923921f2b0918c011cfaf56`:
  PyTorch 2.6.0 (CUDA 12.4 build), Triton 3.2.0, gcc 11.4 for Triton's launcher.
- The GPU was passed into the container as a device (it appears there as device 0); nothing else
  ran on it during the run. 8 host CPUs were reserved for the container. Other GPUs of the host
  were busy with unrelated jobs.
- Run between 11:10 and 11:16 UTC. `attention.py` and `autotune.py` were then run once more,
  after two additions recorded in their source: the kernels of the compiled naive attention
  (row `compiled_naive` of `sdpa_backends`), and four tile configurations past the grid in
  `autotune.py` (`EXTRA`). Their records here are from that second run; `GPU_SHA256SUMS` was
  written after it.
- Each `.tsv` is a program's standard output, unedited; its `.err` holds standard error and the
  exit status. Other files are text the programs wrote: IR, generated code, logs.

Why PyTorch 2.6 and not a newer one: before the run, the Triton matmul of `programs/gpu/tkernels.py`
was compiled for sm_75 on the CPU (no GPU needed) in three images. Triton 3.3.1 (PyTorch 2.7.1)
aborted in `ConvertTritonGPUToLLVM` on every fp16 `tl.dot` ("Unsupported conversion from f16 to
f16"); Triton 3.4.0 (PyTorch 2.8.0) compiled it but lowered the fp16 `tl.dot` to fp32 FMA
instructions, without tensor cores; Triton 3.2.0 emits `mma.sync.aligned.m16n8k8` (tensor cores).
Those trial compilations are not records.

## Timing

Unless a file says otherwise, a time is the median of several samples taken with CUDA events after
warm-up calls (`bench_us` in `programs/gpu/common.py`). One sample is a batch of back-to-back calls
lasting about 1 ms, divided by the number of calls, so a time includes the CPU-side launch cost of
each call: for small problems that cost (Python, PyTorch dispatch, Triton's launcher) is part of
what is measured. Compile times are wall-clock times of the first call. Kernel counts come from
`torch.profiler` (CUPTI kernel tracing; memory copies and memsets are not counted). Timings on a
shared host vary by a few percent between runs.

## Files

| File | Program | Contents |
|---|---|---|
| `gpu_versions.txt` | `versions.py` | GPU, driver API version, torch, CUDA, cuDNN, Triton, Python, gcc |
| `gpu_capture_fx_graph.txt`, `gpu_capture_fx_code.py` | `capture.py` | `torch.fx.symbolic_trace` of a Linear-GELU-Linear MLP: the graph and the code FX regenerates |
| `gpu_capture_export.txt` | `capture.py` | `torch.export.export` of the MLP, then after `run_decompositions()` (Core ATen) |
| `gpu_capture_fx_branch.txt`, `gpu_capture_export_branch.txt` | `capture.py` | FX and export on a function whose `if` depends on tensor values: the errors they raise |
| `gpu_capture_explain.txt` | `capture.py` | `torch._dynamo.explain` on that function and on one with `.item()` and `print`: graph count, break reasons, ops and code of each graph (guards are counted, not printed: their printed form holds memory addresses) |
| `gpu_capture.txt`, `gpu_capture.err` | `capture.py` | standard output (the traced function's `print`) and standard error with Dynamo's graph-break warnings |
| `gpu_fusion.tsv` | `fusion.py` | layer norm as separate ops, matmul + bias + GELU, softmax as separate ops and `torch.softmax`: eager vs `torch.compile` time and kernel count per call, three shapes each |
| `gpu_fusion_kernels.txt` | `fusion.py` | the names of those kernels, and the max abs difference compiled vs eager |
| `gpu_inductor_layernorm.py`, `gpu_inductor_mm_bias_gelu.py` | `fusion.py` | Inductor's output code (the wrapper module with its Triton kernels) for layer norm (8192x1024) and matmul + bias + GELU (4096x1024 @ 1024x4096), each compiled in a fresh cache |
| `gpu_codegen.tsv` | `codegen.py` | the Triton matmul (one configuration) vs `torch.matmul` (cuBLAS), fp16 and fp32 at 1024, 2048, 4096, with max abs difference to a higher-precision reference; the Triton row softmax vs `torch.softmax` |
| `gpu_triton_matmul.{ttir,ttgir,llir,ptx,sass}` | `codegen.py` | every stage of the Triton matmul, fp16, BLOCK 64x64x32, 4 warps, 2 stages: Triton IR, TritonGPU IR, LLVM IR, PTX, and SASS from `cuobjdump -sass` |
| `gpu_triton_softmax.{ttir,ttgir,llir,ptx,sass}` | `codegen.py` | the same for the row softmax, fp32, 1024 columns, 4 warps |
| `gpu_autotune.tsv` | `autotune.py` | the Triton matmul, fp16, at 2048 and 4096 over BLOCK_M, BLOCK_N, BLOCK_K in {32, 64, 128}, num_warps in {2, 4, 8}, num_stages in {2, 3, 4}: one row per configuration with its status (invalid ones carry Triton's error), shared memory, registers, spills, compile time, time and TFLOP/s; cuBLAS at the same sizes. Every grid configuration fits the 64 KiB a block may use on sm_75, so four larger tiles follow the grid; two of them exceed it and carry `OutOfResources` |
| `gpu_autotune_inductor.tsv`, `.err` | `autotune.py --inductor 4096` | `torch.compile(mode="max-autotune-no-cudagraphs")` on the same 4096 fp16 matmul: compile time and time; `.err` holds Inductor's autotuning log, which lists the candidates it benchmarked and their times |
| `gpu_attention.tsv` | `attention.py` | which `scaled_dot_product_attention` backends run on sm_75, which kernel the default picks and which kernels `torch.compile` emits for the naive version; naive attention in torch ops, its `torch.compile`, SDPA and a Triton fused attention with online softmax, batch 1, 16 heads, head dim 64, fp16, sequence 512 to 16384: time, peak memory, max abs difference to an fp32 reference; OOM where memory ran out |
| `gpu_compilers.tsv` | `compilers.py` | a pre-norm transformer block (d_model 512, 8 heads, d_ff 2048, fp16) at batch 1 x 64 tokens and 8 x 512: eager and `torch.compile` modes default, reduce-overhead, max-autotune; cold compile time (fresh process, empty caches) and steady-state time |
| `gpu_recompiles.tsv`, `gpu_recompiles.txt` | `recompiles.py` | a compiled function called with batch sizes 4, 8, 16, 7, 33, 8 under `torch.compile` default, `dynamic=False` and `mark_dynamic`: per call, whether it compiled a new graph and its wall time; `.txt` is the `TORCH_LOGS="recompiles,guards"` log |

Not recorded: Nsight Compute metrics (the host cannot read GPU performance counters). Paths such as
`/w/programs/gpu/...` and `/tmp/...` in the records are paths inside the container.
