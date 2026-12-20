# Pre-registration: supplementary run of 20 Dec 2026 (chapter 18, kernel-level timing)

This file is written before any program below has run on a GPU. Nothing here is a measurement.

## Why this run

A claim audit of the 20 Dec run (`runs/2026-12-20-nn/`, see its README) left several results unexplained, all from
`int4.py` and from `serving.py`'s `decode_attention` table:
- On 4096 × 4096, every M from 1 to 16 searched the same tile configurations, yet the best `triton_int4` time was
  153.4 us at M = 1, 71.8 at M = 4 and 114.0 at M = 16 (`triton_fp16`: 127.8, 74.2, 168.9).
- Every time there was per call: back-to-back calls between CUDA events, with zeroing, the Python launcher and the
  conversion to fp16 inside the timed region. So a time was about the larger of the host's issue time and the GPU
  time.
- `decode_attention` rows of 4 to 16 MiB took 127 to 460 us. The 16 MiB row at 32 key-value heads, batch 1, 1024
  tokens (319 us) was slower than the 64 MiB row at 4096 tokens (174 us).
- On every shape, cuBLAS at M = 128 was slower than at M = 64: 219.4 against 92.7 us, 247.9 against 168.9 and
  395.5 against 174.5.
- The int4pack probe did not show which of its two calls failed.
- The compiled training step's kernels and graph breaks were not recorded.

## What runs

`programs/gpu/kerneltime.py` runs through `programs/gpu/run-kt.sh` into `gpu_kt_*` files of this folder, with
checksums in `GPU_SHA256SUMS`. It imports the unchanged functions of `int4.py`, `serving.py` and `autodiff.py`.
`programs/gpu/hostload.py` logs the CPUs' load before and after each program into `gpu_kt_host.txt`.

Setup:
- the image, GPU model and container of the 20 Dec run;
- one idle GPU;
- the container pinned with `CPUSET` to 8 host CPUs that are idle at the start (which ones is recorded in
  `gpu_kt_host.txt`).

Every operation is timed three ways, each repeated 5 times (median, min, max):
- **wall**: per call, as before;
- **graph**: 20 calls (5 for calls of 500 us or more) captured in one CUDA graph and replayed, which is GPU time
  without the host's work;
- **prof**: torch.profiler device durations of every kernel, memset and copy, summed per call.

Outputs, and their tables:
- `gpu_kt_int4.tsv` (`int4`);
- `gpu_kt_attention.tsv` (`attention`);
- `gpu_kt_cublas_kernels.tsv` (`cublas`);
- `gpu_kt_compile_kernels.tsv` (`kernels`, `dynamo`);
- `gpu_kt_int4pack.tsv` (`int4pack`);
- `gpu_kt_host.txt`, `gpu_kt_versions.txt`, `gpu_kt_nvidia_smi.txt`;
- a `.err` for each `.tsv`.

The program checks results with the thresholds of the earlier run (int4 against x @ dequant(W): 1e-2; attention
against float32: 2e-2) and exits 3 if one fails. Before this file was written:
- every subcommand ran on a CPU in dry mode, and all exited 0;
- a defect planted in a scratch copy made the int4 check fire (zero point 7: 12 failures, exit 3);
- a defect planted in the attention kernel's rescaling made the attention check fire (7 failures, exit 3).

The graph and profiler paths need a GPU and have not run; if one fails, its columns hold the error. No new Triton
kernel is added. Every configuration used here, including the fixed one and BLOCK_M 64 at M = 96, is among the 200
variants already compiled for sm_75.

Every `.err` is predicted to end in `exit 0`, and every `status` to be `ok`.

## int4 (`gpu_kt_int4.tsv`)

- **graph against wall.** `graph_us_med` is at most 1.05 times `wall_us_med` in every row; graph time leaves the
  host's work out.
- **The M = 1 against M = 4 gap on 4096 × 4096.** It vanishes under graph timing:
  - with the fixed configuration (`config_source` fixed), the graph times of `triton_int4` at M = 1, 2, 4, 8 and 16
    are within 15 % of each other, and likewise for `triton_fp16`. The work differs only in rows of x, which the
    16-row tile pads anyway;
  - with the autotuned configurations, the graph time at M = 1 is at most 1.2 times that at M = 4, for both Triton
    arms.
  - Whether the gap shows again in this run's wall times is not predicted.
- **Speedup of `triton_int4` over `torch_fp16` at M = 1, graph time:**
  - 1.4 to 2.5 on 4096 × 11008 and 11008 × 4096 (`torch_fp16` 150 to 190 us; `triton_int4` 60 to 120 us);
  - 1.3 to 2.5 on 4096 × 4096 (`torch_fp16` 55 to 75 us; `triton_int4` 25 to 50 us).
  - So both are at least the 1.32 and 1.54 measured per call. The per-call 0.42 on 4096 × 4096 does not recur.
- **The fixed configuration** is within 1.3 times the autotuned best (graph time) at every M up to 16.
- **cuBLAS at M = 128 against M = 64 (`torch_fp16`, graph time):** at most 1.6 times on every shape. A matmul with
  twice the rows of a memory-bound size cannot take more than about twice as long. Whether the 2.4-times
  per-call jump on 4096 × 4096 recurs in this run's wall time is not predicted.
- **prof against graph:** `prof_us_med` is within 25 % of `graph_us_med` in rows where the graph time is 20 us or
  more.
- **`device_events_per_call`:**
  - `triton_int4` and `triton_fp16`: 3 with SPLIT_K above 1 (zeroing, the kernel, the conversion), 2 with SPLIT_K 1;
  - `torch_fp16`: 1 or 2 (a split-K cuBLAS kernel may add a reduction).

## attention (`gpu_kt_attention.tsv`)

- **graph against wall.** `graph_us_med` is at most 1.05 times `wall_us_med` in every row. In rows of 16 MiB or less
  the graph time is under a third of the wall time: 8 to 60 us against 120 to 460 us.
- **Effective K/V bandwidth from the graph time,** in rows of 64 MiB or more, for `contiguous` and `paged64`: 380 to
  580 GB/s. That includes the three rows that read 266 to 299 GB/s per call.
- **`paged16` against `contiguous`** (graph time, rows of 64 MiB or more): 1.0 to 1.15 times in every row.
- **32 against 8 key-value heads** (graph time, the five pairs with both rows at 64 MiB or more): 3 to 4.5 times in
  all five. That includes the two that read 2.17 and 2.37 per call.
- **`sdpa_repeat`** is slower than `contiguous` (graph time) in every row of 16 MiB or more, including the row
  where it was faster per call.
- **prof** is within 25 % of graph in rows where the graph time is 20 us or more.

## cublas (`gpu_kt_cublas_kernels.tsv`)

- One cuBLAS GEMM kernel per matmul, possibly with a reduction kernel (`calls_per_matmul` 1). Which kernels is not
  predicted.
- The summed kernel time at M = 128 is at most 1.6 times that at M = 64 on every shape (as for graph time above).

## compile_kernels (`gpu_kt_compile_kernels.tsv`)

- `dynamo`: no graph break (the row `graph_break none 0`), and `unique_graphs` 1.
- `kernels`:
  - the compiled arm runs Triton kernels generated by Inductor (names starting with `triton_`), where eager runs
    PyTorch's own elementwise and normalisation kernels;
  - the summed count per step is between 50 and 80 for each arm (the earlier run counted 70 and 71);
  - the compiled arm's matmuls are cuBLAS kernels, the same as eager's.

## int4pack (`gpu_kt_int4pack.tsv`)

- Low confidence. At least one of the two calls fails. The earlier combined probe failed with "named symbol not
  found". Which call fails, and with which message, is what this table is for; no prediction is made about it.

## Host (`gpu_kt_host.txt`)

- Before the first program the host's 1-minute load average is under 4, and the host is chosen idle. The busy
  shares between snapshots include the programs themselves, so they are recorded and not predicted.
