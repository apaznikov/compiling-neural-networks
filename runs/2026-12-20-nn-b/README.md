# Supplementary run of 20 Dec 2026 (chapter 18: kernel-level timing)

This run measures what the per-call timings of `runs/2026-12-20-nn/` could not separate.
- It times the int4 matmul arms and decode attention three ways, each repeated 5 times:
  - **wall**: per call, as before;
  - **graph**: CUDA-graph replay, GPU time without the host's work;
  - **prof**: profiler device time.
- It records the cuBLAS kernels at M = 32 to 128.
- It records torch.compile's kernels and graph breaks for the training step of `autodiff.py`.
- It runs the two calls of torch's int4 matmul separately.

The program is `programs/gpu/kerneltime.py`, run by `programs/gpu/run-kt.sh`; `programs/README.md` and the program's
docstring describe the tables. The 20 Dec records stay as they are; every file here has a name of its own
(`gpu_kt_*`).

`PREREG.md` (sha256 `96385a025dd7b204d2d84425c7c2213e97a805ea1a7aa5fab744e992b2ea48aa`) was committed with the
programs in commit 397fe2f0 (`397fe2f057079651352eaa80e69d4bf9bf45ab6e`), pushed at 12:51:39 UTC+8. The run began at
13:02:46 (see Times). The table at the end compares each prediction with the result.

## How it was made

- **Source.** The files the run used came from commit 397fe2f0 with `git archive`: `programs/`,
  `site-src/js/toyc.js` and `PREREG.md`. On the GPU host the sha256 of all 54 files matched the commit.
- **GPU.** One NVIDIA GeForce RTX 2080 Ti (sm_75), driver 595.71.05, the model of the earlier runs.
  - Before the run all eight GPUs read 0 % and 1 MiB with no process. The run used one of them, as device 0.
  - `nvidia-smi` was sampled every 5 s on the host (66 samples). The GPU showed only the run's own process; one
    sample at 13:04:25 listed it, same process ID, with its name as "[No data]". The other seven GPUs stayed at 0 %
    and 1 MiB.
  - `gpu_kt_nvidia_smi.txt` is `nvidia-smi -q` with the lines naming a UUID or a serial number removed, and nothing
    else (see Notes); `gpu_kt_versions.txt` is what the container saw.
- **Image and container.** The same as the 20 Dec run:
  - `pytorch/pytorch@sha256:0cf3402e946b7c384ba943ee05c90b4c5a4a05227923921f2b0918c011cfaf56`: PyTorch 2.6.0 (CUDA
    12.4), Triton 3.2.0, Python 3.11.11;
  - started by `programs/gpu/container.sh` (see the 20 Dec README for how the GPU reaches it), with no network and
    host name `gpu`.
- **CPUs.** The container was pinned with `CPUSET=0-7` to host CPUs 0 to 7, chosen as idle by a 5 s sample taken
  just before; that sample is not kept in this folder. At the first line of `gpu_kt_host.txt` the host's load
  averages were 1.06, 1.29 and 1.12.
  - `gpu_kt_host.txt` logs, before and after each program, the load average, the CPU set (`cpus 0-7 (8)`) and the
    share of time busy since the previous line.
  - Over each program those 8 CPUs were 12 to 22 % busy, and all the host's CPUs 1 to 2.5 %. The load average stayed
    between 1.05 and 1.53.
- **Files.**
  - Each `.tsv` is a program's standard output, unedited; each `.err` holds its standard error and ends in `exit 0`.
  - `GPU_SHA256SUMS` covers the `gpu_kt_*` files. `SHA256SUMS` covers `PREREG.md`, and neither covers this README.
- **Times.**
  - The files' timestamps come from the GPU host's clock, in UTC. Against the clock of the machine that holds the
    repository, it was behind by 122.22 to 122.23 s in three readings before the run, and by 122.24 to 122.26 s in
    three after (round trips 0.39 to 0.44 s).
  - Corrected by 122.2 s, the run lasted from 13:02:46 to 13:08:49 UTC+8 on 20 Dec (host clock 05:00:44 to
    05:06:47 UTC), after the push at 12:51:39.

## Notes on reading the records

- **graph against prof.** In every row of `gpu_kt_int4.tsv` and `gpu_kt_attention.tsv` with a graph time of 20 us or
  more, the two GPU-side measures agree within 25 %. Their 5 repeats usually lie close together, for example 66.45
  to 66.52 us for `triton_int4` at 4096 × 4096, M = 1, autotuned. Not always: the fixed configuration at M = 2 on that
  shape spans 61.85 to 66.60 us, and the autotuned one at M = 16 spans 53.41 to 73.72.
- **Graph time is GPU time per call, including Triton's zeroing and conversion** (three graph nodes per Triton
  call). Kernel against kernel, `main_kernel_us` at 4096 × 4096, M = 1 is 62.15 us for `triton_int4` against 61.78 for
  cuBLAS, about equal. At M = 1 cuBLAS runs a matrix-vector kernel on two shapes:
  - `internal::gemvx::kernel` on 4096 × 4096;
  - `gemv2N_kernel` on 4096 × 11008;
  - a 256x64 GEMM on 11008 × 4096.
- **Autotuning.** Each configuration was selected by one graph sample, taken right after it compiled; the times in
  the rows are re-measured afterwards (5 repeats).
- **Wall times against the 20 Dec run.** Rows matched on identical K, N, M, arm and configuration (86 int4 rows):
  - the median ratio of new to old wall time is 1.010, and the largest 1.166;
  - on the large shapes the new times are 0 to 7 % slower, for example `triton_int4` 11008 × 4096 at M = 1 went from
    126.1 to 130.7 us;
  - the configuration that took 71.8 us at 4096 × 4096, M = 4 on 20 Dec takes 82.8 us here.
  - In attention, of 67 matched rows, 21 are more than 10 % lower here, 45 within ±10 % and 1 higher.
  - The drops are confined to rows that were anomalous on 20 Dec. The Triton per-call floor of about 83 us did not
    fall, although this run pinned the container to idle CPUs. The record gives no cause.
  - (20 Dec's 153.4 us at 4096 × 4096, M = 1 was another configuration than this run's, so it is not compared.)
- **`gpu_kt_nvidia_smi.txt`**, like `gpu_nvidia_smi.txt` of the 20 Dec run, keeps the `GPU PDI` and `Board ID` lines,
  which identify the physical card. The run script removes only lines with a UUID or a serial number. The file is
  left as recorded; editing it would break `GPU_SHA256SUMS`.
- **The GPU's state at the start.** That file shows performance state P8, SM clock 300 MHz and persistence mode
  disabled. Clocks were not logged during the run.
- **`device_events_per_call` counts every kernel, memset and copy.** The Triton arms always count 3: `int4.wmm` fills
  its fp32 result with zeros even when SPLIT_K is 1, then runs the kernel, then converts to fp16.
- **`gpu_kt_cublas_kernels.tsv` against the `torch_fp16` rows of `gpu_kt_int4.tsv`.** The two time the same
  launches: the kernel names agree in all 12 (K, N, M), and so do the memsets. But the times differ:
  - 4096 × 11008 at M = 64: 218.5 against 166.2 us;
  - 11008 × 4096 at M = 128: 555.5 against 397.3 us;
  - 4096 × 4096 at M = 64: 92.2 against 73.6 us.
  The cuBLAS table comes from 5 warm-up matmuls and one 20-call profile with no repeats, in a fresh process right
  after the GPU was in P8. The int4 table comes after at least 0.5 s of warm benchmarking, with 5 repeats. So this
  README takes times from the int4 table and kernel names from the cuBLAS table. The leading hypothesis is warm-up
  and clock state; the cause is UNRESOLVED.

## Prediction against result

AS PREDICTED means the recorded value is inside the stated range or matches the stated outcome; a result just
outside a range is DIFFERENT. Every `.err` ends in `exit 0` and every `status` is `ok`, as predicted.

### int4 (`gpu_kt_int4.tsv`)

| Prediction | Result | |
|---|---|---|
| `graph_us_med` at most 1.05 × `wall_us_med` in every row | no row above | AS PREDICTED |
| 4096 × 4096, fixed configuration: graph times at M = 1, 2, 4, 8, 16 within 15 % of each other, for `triton_int4` and for `triton_fp16` | `triton_int4`: 66.5, 63.7, 47.7, 48.4, 52.4 us (largest over smallest 1.39); `triton_fp16`: 66.1, 65.9, 65.2, 66.4, 72.2 (1.11) | DIFFERENT |
| 4096 × 4096, autotuned: graph time at M = 1 at most 1.2 × M = 4, both Triton arms | `triton_int4` 66.5 / 47.7 = 1.39; `triton_fp16` 68.9 / 63.7 = 1.08 | DIFFERENT |
| speedup of `triton_int4` over `torch_fp16` at M = 1 (graph time): 1.4 to 2.5 on 4096 × 11008 and 11008 × 4096 (fp16 150 to 190 us, int4 60 to 120 us) | 4096 × 11008: 187.7 / 112.5 = 1.67; 11008 × 4096: 163.3 / 116.7 = 1.399, just below 1.4 | DIFFERENT |
| the same on 4096 × 4096: 1.3 to 2.5 (fp16 55 to 75 us, int4 25 to 50 us) | 61.9 / 66.5 = 0.93: int4 is slower, 66.5 us | DIFFERENT |
| these speedups at least the per-call 1.54 and 1.32 of 20 Dec; the per-call 0.42 does not recur | 1.67 and 1.40; 0.93. AS PREDICTED only on a literal reading: 0.93 is still below 1, and this row overlaps the two DIFFERENT rows above | AS PREDICTED |
| fixed configuration within 1.3 × the autotuned best at every M up to 16 | at most 1.09 times | AS PREDICTED |
| cuBLAS (`torch_fp16`) graph time at M = 128 at most 1.6 × M = 64 | 4096 × 4096: 147.9 / 73.6 = 2.01; 4096 × 11008: 256.7 / 166.2 = 1.54; 11008 × 4096: 397.3 / 172.5 = 2.30 | DIFFERENT |
| `prof_us_med` within 25 % of `graph_us_med` (graph 20 us or more) | every row | AS PREDICTED |
| `device_events_per_call`: Triton 3 with SPLIT_K above 1 and 2 with SPLIT_K 1; `torch_fp16` 1 or 2 | Triton 3 in every row, including the 27 rows with SPLIT_K 1; `torch_fp16` 1 or 2 | DIFFERENT |

The answers this run was for:
- **The M = 1 against M = 4 gap on 4096 × 4096.**
  - The 20 Dec per-call numbers (153.4 against 71.8 us) do not recur: per call this run reads 86.0 and 82.8 us.
  - Under graph timing a smaller gap remains for `triton_int4` with the same fixed configuration. Median graph
    times are 66.5 us at M = 1 (repeats 66.46 to 66.69) and 63.7 at M = 2 (61.85 to 66.60, unstable), against 47.7 at
    M = 4 and 48.4 at M = 8.
  - `triton_fp16` shows no such gap (65.2 to 66.4 us from M = 1 to 8). On the two large shapes, `triton_int4` with
    the fixed configuration varies by at most 11 % over M = 1 to 16; autotuned on 4096 × 11008, by 12.7 %.
  - **These 4096 × 4096 results at M = 1, 2 and 16 are confounded.** That covers the 66.5 and 63.7 us, the 1.39 gap
    and the 0.93 against cuBLAS:
    - this shape ran first, in a cold process, and every new M recompiled the whole configuration grid (a fresh
      container has an empty Triton cache);
    - the host's `nvidia-smi` samples show the GPU busy 5 to 10 % of the time from 13:04:31 to 13:06:10 UTC+8 (host
      clock 05:02:29 to 05:04:08, during this shape) and 49 to 90 % afterwards;
    - the GPU started in P8 at 300 MHz with persistence disabled (see Notes);
    - the fixed configuration beats the autotuned pick only where compilation happened;
    - the code gives M = 2 and M = 4 the same grid and strides (only M = 1 could be specialised), yet
      `main_kernel_us` reads 57.5 at M = 2 against 44.3 at M = 4.
  - The cause is UNRESOLVED; clocks were not logged. The experiment that would settle it is to run the 4096 × 4096
    block twice in one process, logging `nvidia-smi` performance state and clocks.
- **Speedup of int4 over cuBLAS fp16 at M = 1, GPU time per call** (including Triton's zeroing and conversion):
  - 1.67 on 4096 × 11008;
  - 1.40 on 11008 × 4096;
  - 0.93 on 4096 × 4096, confounded as above; kernel against kernel it is about 1.0 (62.15 against 61.78 us).
  Effective int4 rates are 207, 200 and 131 GB/s. At M = 4 the 4096 × 4096 speedup is 1.53.
- **cuBLAS at M = 96 and 128** runs other kernels than at M up to 64 (`gpu_kt_cublas_kernels.tsv`):
  - on 4096 × 4096 and 11008 × 4096, `turing_fp16_s1688gemm_fp16_256x64_ldg8_f2f_stages_32x1_nn` at M = 32 and 64,
    `..._128x128_...` at 96 and 128;
  - on 4096 × 11008, `..._256x64_...` at 32 and 64, `..._256x128_...` at 96 and 128.
  - Time at M = 96 is already that at 128 (graph: 147.7 against 147.9 us on 4096 × 4096). The change of kernel
    goes with the jump in time; the record does not show why cuBLAS chooses it.
  - At M = 1, cuBLAS runs the matrix-vector kernels named in Notes.

### attention (`gpu_kt_attention.tsv`)

| Prediction | Result | |
|---|---|---|
| `graph_us_med` at most 1.05 × `wall_us_med` in every row | no row above | AS PREDICTED |
| rows of 16 MiB or less: graph time under a third of wall, 8 to 60 us against 120 to 460 | 2 of 12 rows under a third (contiguous and paged64 at 8 KV heads, batch 1, 1024 tokens: 27.1 and 26.1 us against 108 and 116); the other 10 at 0.50 to 0.97 of wall, graph 59 to 393 us | DIFFERENT |
| effective K/V bandwidth (graph) 380 to 580 GB/s for contiguous and paged64 in rows of 64 MiB or more | 24 of 26 rows inside (438 to 578); the two at 8 KV heads, batch 1, 16 384 tokens read 337 and 341 | DIFFERENT |
| `paged16` against `contiguous`, graph time, rows of 64 MiB or more: 1.0 to 1.15 × | 1.02 to 1.08 in all 13 | AS PREDICTED |
| 32 against 8 KV heads, graph time, five pairs: 3 to 4.5 × | contiguous: 3.56, 3.85, 3.63, 3.90; at batch 1, 16 384 tokens 2.52 | DIFFERENT |
| `sdpa_repeat` slower than contiguous (graph) in every row of 16 MiB or more | 1.99 to 12.9 times slower in all 15, including 32 KV heads, batch 1, 1024 tokens (1.99), which was faster per call on 20 Dec | AS PREDICTED |
| `prof` within 25 % of `graph` (graph 20 us or more) | every row | AS PREDICTED |

- The three per-call bandwidth outliers of 20 Dec, in GPU time:
  - 8 heads, batch 32, 1024 tokens reads 498 GB/s;
  - 32 heads, batch 8, 1024 tokens reads 500 GB/s;
  - the third, 8 heads, batch 1, 16 384 tokens (272.8 per call then), reads 337 GB/s and stays outside the range.
  - The pair ratio that was 2.17 is 3.63.
- **The slow batch-1 rows are dominated by the combine kernel**, which merges the split partial results. The record
  shows `main_kernel` = `combine_kernel` there:
  - in all three 8-head, batch-1, 4096-token rows: 61.5 to 61.9 of about 105 us;
  - in `paged16` at 1024 tokens: 76.1 of 95.1 us.
- `serving.py` (its split rule) gives SPLITS = 64 exactly in those rows and 16 or fewer elsewhere. This is computed
  from the code; the program does not record it.
  - The time outside the main kernel is 16 to 20 us with SPLITS up to 16, and about 60 us with SPLITS = 64.
  - The combine kernel runs only B × KVH = 8 programs.
- The same accounts for two DIFFERENT rows, which keep their labels:
  - the 337 and 341 GB/s rows at 8 heads, batch 1, 16 384 tokens: the decode kernel alone takes 137 us, about
    490 GB/s;
  - the 2.52 head ratio: 3.52 for the decode kernel alone.
- Why the combine kernel takes about 60 us is not measured.

### cublas (`gpu_kt_cublas_kernels.tsv`)

| Prediction | Result | |
|---|---|---|
| one cuBLAS GEMM kernel per matmul (`calls_per_matmul` 1), possibly with a reduction | one GEMM kernel per matmul, sometimes with a memset; no reduction kernel | AS PREDICTED |
| summed kernel time at M = 128 at most 1.6 × M = 64 | from the int4 table's `torch_fp16` rows, the same launches with warm, repeated timing (see Notes): 4096 × 4096: 2.01; 4096 × 11008: 1.54; 11008 × 4096: 2.30. This table's own single profile reads 2.28, 1.50 and 2.69 | DIFFERENT |

### compile_kernels (`gpu_kt_compile_kernels.tsv`)

| Prediction | Result | |
|---|---|---|
| no graph break, `unique_graphs` 1 | `graph_break none 0`; `unique_graphs` 1 (`calls_captured` 28) | AS PREDICTED |
| the compiled arm runs Inductor's Triton kernels where eager runs PyTorch's elementwise and normalisation kernels | 16 distinct `triton_*` kernels, 44 launches per step; eager has none. The compiled arm also runs PyTorch's `reduce_kernel`, `direct_copy` and `FillFunctor` kernels | AS PREDICTED |
| 50 to 80 device events per step in each arm | eager 79 (9 of them memsets), compiled 72 (1 memset) | AS PREDICTED |
| the compiled arm's matmuls are cuBLAS kernels, the same as eager's | the same four `volta_sgemm_128x*` kernels, 24 per step, in both arms | AS PREDICTED |

The step's device time is 69.8 ms eager and 68.5 ms compiled, of which the cuBLAS matmuls take 63.8 and 64.0 ms.
Without memsets the counts are 70 and 71, as `autodiff.py` counted on 20 Dec, whose kernel count leaves memsets
out.

### int4pack (`gpu_kt_int4pack.tsv`)

| Prediction | Result | |
|---|---|---|
| at least one of the two calls fails; which is not predicted | packing runs (packed shape 512 × 32 × 32 × 4, int32); the matmul fails with "RuntimeError: CUDA error: named symbol not found" | AS PREDICTED |

The record shows that `torch._weight_int4pack_mm` fails on this GPU and `torch._convert_weight_to_int4pack` runs. It
does not show why.

### Host (`gpu_kt_host.txt`)

| Prediction | Result | |
|---|---|---|
| 1-minute load average under 4 before the first program | 1.06 | AS PREDICTED |

### Tally

15 AS PREDICTED, 10 DIFFERENT:
- int4: 4 and 6;
- attention: 4 and 3;
- cublas: 1 and 1;
- compile_kernels: 4 and 0;
- int4pack: 1 and 0;
- host: 1 and 0.

## Audit corrections

A claim audit of this README, after the run, led to these changes. No record file changed, and neither checksum file
covers this README.
- **Tally.** 15 AS PREDICTED, not 16; the rows add up to 15.
- **Wall times against 20 Dec.** The claim that wall times are lower than on 20 Dec, and the sentence on pinning, are
  removed. The Notes now give the matched comparison: median ratio 1.010; the drops are confined to rows anomalous
  on 20 Dec; the per-call floor did not fall.
- **Spread of the repeats.** "Agree within 0.1 us" was false. The ranges are given, and the fixed configuration at
  M = 2 on 4096 × 4096 is flagged as unstable.
- **`gpu_kt_nvidia_smi.txt`** keeps the GPU PDI and Board ID lines. This is now stated; the file is unedited.
- **4096 × 4096 at M = 1, 2 and 16.** These results are marked as confounded: the cold process, per-M recompilation,
  low GPU duty during that shape, P8 and 300 MHz at the start, and M = 2 against M = 4 on identical grids. The
  experiment that would settle it is named.
- **cuBLAS table against int4 table.** Both time the same launches. Times now come from the int4 table, and the
  cuBLAS row cites its 2.01, 1.54 and 2.30.
- **Batch-1 attention.** The slow rows are attributed to the combine kernel, as the record shows, with SPLITS = 64
  computed from the code. This also accounts for the 337/341 GB/s rows and the 2.52 ratio; their labels are
  unchanged.
- **cuBLAS at M = 1** runs GEMV kernels on two shapes. Graph time includes Triton's zeroing and conversion; kernel
  against kernel at 4096 × 4096, M = 1 is about 1.0.
- **Autotuning** selected each configuration by one sample.
- **Smaller fixes.**
  - The CPU-idle claim is cut to what `gpu_kt_host.txt` shows.
  - The 0.93 row is AS PREDICTED only on a literal reading.
  - 3.85 for contiguous.
  - "At most 11 %" holds for the fixed configuration.
  - The push was at 12:51:39.
  - The 272.8-then-337 outlier is the one that stays outside.
  - The compiled arm also runs some PyTorch kernels.
