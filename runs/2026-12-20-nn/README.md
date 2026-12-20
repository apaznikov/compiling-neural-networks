# Run of 20 Dec 2026 (chapters 17 and 18)

This run records the programs added for chapter 17 (automatic differentiation) and chapter 18 (serving language
models):
- `programs/gpu/turing.py`, `autodiff.py` (also with `--compile-log`), `int4.py` and `serving.py`, on one GPU;
- the toy compiler's parity check, now with `grad`, on a CPU.

The 12 Dec run stays the record for chapters 1 to 16. This folder adds files beside it and replaces none.

`PREREG.md` states what the run should show. It was committed with the programs as they ran, in commit 45523e89
(`45523e89b67871e560113a1ddfedb5822891181a`), pushed at 11:55:52 UTC+8. The run started after that, at 11:56:48.7 for
the CPU part and 12:06:55 for the GPU part (see Times below). The table at the end compares each prediction with the
result.

## How it was made

- **Source.** The files the run used were taken from commit 45523e89 with `git archive`, not from a working tree:
  `programs/`, `site-src/js/toyc.js` and `PREREG.md`. On the GPU host the sha256 of all 51 files matched the commit;
  `PREREG.md` is `523ffd66f085b48b9929827c9be3becef2a1467aedad42156794245edfdd0964`.
- **GPU.** One NVIDIA GeForce RTX 2080 Ti (Turing, sm_75, 68 SMs, 11 GB), driver 595.71.05, on a host with eight of
  them. `gpu_nvidia_smi.txt` is `nvidia-smi -q` as the run started, without the UUID and serial-number lines;
  `gpu_versions.txt` lists what the container saw.
  - Before the run all eight GPUs read 0 % and 1 MiB, and none ran a process.
  - The run used one of them, passed into the container as device 0.
  - The host's `nvidia-smi` was sampled every 5 s during the run. No other process appeared on that GPU, and the
    other seven stayed at 0 % and 1 MiB.
- **Image.** `pytorch/pytorch@sha256:0cf3402e946b7c384ba943ee05c90b4c5a4a05227923921f2b0918c011cfaf56`, the image of
  the 12 Dec run: PyTorch 2.6.0 (CUDA 12.4), Triton 3.2.0, Python 3.11.11, gcc 11.4.
- **How the GPU reaches the container.** The host's Docker has no NVIDIA runtime, so `programs/gpu/container.sh` does
  it by hand:
  - it passes `/dev/nvidia0`, `/dev/nvidiactl`, `/dev/nvidia-uvm` and `/dev/nvidia-uvm-tools`;
  - it mounts the host driver's `libcuda`, `libnvidia-ptxjitcompiler` and `libnvidia-ml` (595.71.05) read-only under
    their `.so.1` names, and `libcuda` also as `libcuda.so`, which Triton links its launcher against
    (`TRITON_LIBCUDA_PATH`);
  - it mounts the host's `nvidia-smi`.
  - The container had 8 CPUs, no network and the host name `gpu`. It printed the image's banner warning that "the
    NVIDIA Driver was not detected"; that banner checks for the NVIDIA runtime, which is not used here, and the GPU
    worked.
  - The GPU part was started by `programs/gpu/run-extra.sh` with `RUN_DATE=2026-12-20-nn`. A test call of
    `versions.py` and one Triton kernel came first; its output is not a record.
- **CPU part.** `programs/toyc/parity.py`, run on the machine that holds the repository (Python 3.12.3, numpy 1.26.4,
  clang 18.1.3), pinned to one processor that `mpstat` showed 99.5 % idle just before. `tools.txt` lists the versions
  and the commit. Node is v24.22.1, the copy that ships with the Playwright package of the course's tools; the 12 Dec
  record used node 18.19.1. The parity record carries the sha256 of `toyc.js` and `toyc.py`. They are the files of
  commit 45523e89, so `--check-tsv --require-current` reports "sources: current".
- **Files.**
  - Each `.tsv` is a program's standard output, unedited. Its `.err` holds standard error and the exit status;
    every one ends in `exit 0`.
  - Other `gpu_*` files are text the programs wrote: graphs from `autodiff.py`, and the `TORCH_LOGS` log of
    `--compile-log` in `gpu_autodiff_compile_log.txt`.
  - `GPU_SHA256SUMS` covers the `gpu_*` files. `SHA256SUMS` covers `toyc_parity.tsv`, `toyc_parity.err`, `tools.txt`
    and `PREREG.md`; neither covers this README.
  - Paths such as `/w/programs/gpu/...` and `/opt/conda/...` in the records are paths inside the container.
- **Times.**
  - The GPU files' timestamps and modification times come from the GPU host's clock, in UTC. Against the clock of
    the machine that holds the repository, that clock is 122.2 s behind: six readings, three before and three
    after the GPU part, gave -122.0 to -122.2 s, with round trips of 0.39 to 0.85 s.
  - Corrected, the GPU part ran from 12:06:55 to 12:10:01 UTC+8 on 20 Dec (host clock 04:04:53 to 04:07:59 UTC).
    `GPU_SHA256SUMS` was written at 12:10:00.
  - The CPU part ran from 11:56:48.7 (`toyc_parity.tsv` created) to 11:56:54.9 (`toyc_parity.err` last written), on
    the repository machine's own clock.
  - Both parts started after the push at 11:55:52.

## Notes on reading the records

- **`kv_memory`.** The column `reserved_mib` does not mean the same thing in every layout:
  - for `preallocated` it is the allocator's whole reserved memory at that moment, including the model's weights;
  - for `concatenated` it is the growth of reserved memory since the loop started, which can be smaller than what
    is allocated, because the loop reuses memory reserved before it;
  - for `paged16` it is the pool's size.
  - The `paged16` rows are computed, not read from the allocator. `allocated_mib` is pages in the block tables x 16
    tokens x 16 KiB, so its ratio of 1 holds by construction. The pool was allocated at once for 2048 tokens per
    sequence. So this table does not show paging saving memory; only the `fragmentation` model does.
  - The `concatenated` `reserved_mib` values, 1756 MiB among them, depend on the allocator's state before the loop,
    which was not recorded.
- **`decode_attention`.**
  - `gb_per_s` is effective K/V bandwidth: the bytes of K and V over the time. The split-K partial results add about
    12 to 13 % more traffic at 64 MiB and are not counted, and 4 MiB fits in the 5.5 MB L2.
  - Each time is per call, timed back to back with CUDA events, so it is about the larger of the host's issue time
    (Python, four allocations, two launches) and the GPU time.
  - Rows up to 16 MiB take 127 to 460 us. The 16 MiB row at 32 KV heads, batch 1, 1024 tokens takes 319 us, more
    than the 64 MiB row at 4096 tokens (174 us). Rows under about 512 MiB (246, 449 and 504 us among them) are below
    or near that apparent host floor of about 460 us.
  - It is an inference, not measured, that these rows are dominated by the fixed cost of a call. Host CPU load was
    not recorded. These rows do not show properties of the kernel.
- **`int4`.**
  - The two Triton arms report the best of 24 tile configurations for K = 4096 and of 15 for K = 11008 (the program
    skips configurations where K is not a multiple of BLOCK_K x SPLIT_K).
  - Each Triton row is the smallest of those configurations' medians; each cuBLAS row is one median. That favours
    Triton slightly.
  - Times are per call: zeroing the fp32 result, the Python launcher and the conversion to fp16 are inside the timed
    region, and back-to-back event timing gives about the larger of the host's issue time and the GPU time. So the
    Triton times are per-call upper bounds on the kernel, and the speedups and GB/s derived from them are lower
    bounds on what the kernel does.
  - The run was made once, so no noise level was measured.
  - The `gb_per_s` of `torch_dequant_then_matmul` leaves out the temporaries of the unpacking.
- **`toyc_parity`, `grad_check`.** The four `grad(mlp)` rows test nothing beyond the absolute floor of the check. The
  loss of `grad(mlp)` is the sum of a softmax's outputs, the constant 32, so its exact gradient is 0. The finite
  differences (0 and ±1.8e-10) and the analytic values (6e-8 to 1.7e-6) are both rounding noise, `rel_err` is about
  1, and the rows are `ok` only because of the floor (1e-6 × sqrt(elements)).
- **`grad_check` scope.** The check uses one seeded direction per gradient. Its float64 evaluator (`run64`) shares
  `toyc.compile`, `toyc.sample` and `toyc.label` with toyc, so a bug in the parser or the graph would affect both
  sides.

## Prediction against result

AS PREDICTED means the recorded value is inside the stated range or matches the stated outcome. A result just
outside a range is DIFFERENT.

### serving.py: decode (batch 1)

| Prediction | Result | |
|---|---|---|
| `cache_ms` 2.8 to 4.5 at every length, growth from 128 to 4096 under 15 % | 3.65 to 3.96 ms, +8.4 % | AS PREDICTED |
| `nocache_ms` 120 to 200 at 4096, 4 to 10 at 128 | 139.0 and 6.38 | AS PREDICTED |
| `speedup` 1.3 to 3 at 128, 30 to 60 at 4096 | 1.75 and 35.1 | AS PREDICTED |
| `prefill_tok_per_s` at 4096 20 000 to 35 000; `decode_tok_per_s` 220 to 360 | 29 629; 253 to 274 | AS PREDICTED |
| attention and hidden relative differences below 1e-2 | at most 0.0046 and 0.0020 | AS PREDICTED |

### serving.py: decode_batch

| Prediction | Result | |
|---|---|---|
| batch 16 under 1.4 times batch 1 | 4.21 / 3.71 = 1.13 | AS PREDICTED |
| batch 64 1.4 to 2.5 times batch 1; `tok_per_s` 25 to 45 times | 5.53 / 3.71 = 1.49; 11 580 / 270 = 43.0 | AS PREDICTED |
| `gb_per_s` 300 to 560 at every batch | 385 to 451 | AS PREDICTED |

### serving.py: kv_memory

| Prediction | Result | |
|---|---|---|
| `preallocated` ratio 1.00 | 1 and 1 | AS PREDICTED |
| `concatenated` ratio 1.00 to 1.01 | 1.0001 to 1.0002 | AS PREDICTED |
| `concatenated` peak 1.8 to 2.2 times the model | 2.0 in all six rows (for example 63.99 of 32 MiB, 511.97 of 256) | AS PREDICTED |
| `concatenated` `reserved_mib` above `allocated_mib` | above in 2 of 6 rows (16 of 8 MiB at batch 1 and 512 tokens; 1756 of 256 at batch 8 and 2048); equal in one (16 of 16); below in three (16 of 32, 16 of 64, 94 of 128) | DIFFERENT |
| `paged16` ratio exactly 1, reserved = batch × 32 MiB | 1 in all rows; 32 and 256 MiB | AS PREDICTED |

The `reserved_mib` prediction misread the instrument. The column is the growth of reserved memory since the loop
started (see Notes), and the loop reused memory the allocator had reserved before it. The record does not show how
much memory the cached blocks hold in all.

### serving.py: fragmentation (a model, known from the dry run)

| Prediction | Result | |
|---|---|---|
| 37.6 %; pages of 16, 32, 64: 99.1, 98.1, 96.0 % | 0.3757, 0.9905, 0.9807, 0.96 | AS PREDICTED |

### serving.py: decode_attention

| Prediction | Result | |
|---|---|---|
| `max_abs_diff` below 5e-3 | at most 9.9e-5 | AS PREDICTED |
| `contiguous` at 380 to 560 GB/s in rows with 64 MiB or more | 7 of 13 rows inside; 3 below (272.8 GB/s at 8 KV heads, batch 1, 16 384 tokens; 266.3 at 8, 32, 1024; 298.9 at 32, 8, 1024); 3 just above (563.2 at 8, 32, 16 384; 564.4 at 32, 8, 16 384; 560.1 at 32, 32, 4096) | DIFFERENT |
| under 250 GB/s in rows with 8 MiB or less | one such row: 27.6 GB/s | AS PREDICTED |
| `paged64` within 15 % of `contiguous` (rows with 64 MiB or more) | within -1 % to +11 % in all 13 | AS PREDICTED |
| `paged16` slower than `contiguous` by 1.1 to 1.8 times (rows with 64 MiB or more) | in 2 of 13 rows (1.21 and 1.10); in 10 others 1.01 to 1.08 times; in one 0.99 (faster) | DIFFERENT |
| `sdpa_repeat` slower than `contiguous` in every row with 16 MiB or more | slower in 14 of 15 such rows (up to 11.9 times); faster in one: 32 KV heads, batch 1, 1024 tokens, 127.5 against 319.2 us | DIFFERENT |
| 32 KV heads against 8: 3 to 4.5 times the time (both rows at 64 MiB or more) | 3.34, 3.63 and 3.66 in three pairs; 2.37 (batch 1, 16 384 tokens) and 2.17 (batch 32, 1024) in two | DIFFERENT |
| rows over 4 GiB skipped (32 KV heads, batch 32, 16 384 tokens; `sdpa_repeat` where its copy passes 4 GiB) | those rows skipped: the 8 GiB row, and `sdpa_repeat` at 8 KV heads, batch 32, 16 384 tokens. The program skips rows whose K and V pass 2 GiB, not 4 as the prediction says; no row lies between 2 and 4 GiB, so the same rows are skipped | AS PREDICTED |

Paging into 16-token pages cost 0 to 8 % in most large rows, not 10 to 80 %.

The three rows below the GB/s range take 246 to 504 us per call: 246 at 8 KV heads/batch 1/16 384 tokens, 504 at
8/32/1024, 449 at 32/8/1024. The two KV-head ratios below 3 have 8-head times of 246 and 504 us, and the one faster
`sdpa_repeat` row is a 16 MiB row. All of these are near or below the apparent host floor of about 460 us per call
(see Notes). The inference is that they show per-call overhead rather than the kernel; the record does not separate
the two, and they are not kernel properties.

### serving.py: batching

| Prediction | Result | |
|---|---|---|
| known (from the program's scheduling logic with the seeded lengths, computed before the run; the dry run printed the toy-size schedule): static 4 prefills, 1935 steps, 30 960 slot-steps, 17 135 tokens; continuous 48, 1254, 17 135 | the same | AS PREDICTED |
| `wall_s` static 5 to 11, continuous 3.5 to 7 | 8.52 and 5.29 | AS PREDICTED |
| continuous over static `useful_tok_per_s` 1.3 to 1.6 | 3241 / 2011 = 1.61 | DIFFERENT |
| `max_rel_diff` below 1e-2 | 0.007 | AS PREDICTED |

### int4.py

| Prediction | Result | |
|---|---|---|
| `max_rel_err` below 5e-3 | at most 7.1e-4 | AS PREDICTED |
| `torch_fp16` at M = 1: 380 to 560 GB/s; 160 to 240 us on the large shapes, 60 to 100 us on 4096 × 4096 | 472 to 544 GB/s; 191.0 and 165.9 us; 64.1 us | AS PREDICTED |
| `triton_int4` at M = 1 faster than `torch_fp16` by 1.8 to 3.5 times (large shapes) and 1.3 to 3 times (4096 × 4096) | 1.54 (4096 × 11008), 1.32 (11008 × 4096); 0.42 on 4096 × 4096 (153.4 against 64.1 us, slower) | DIFFERENT |
| `triton_int4` rate 150 to 400 GB/s at M = 1 | 188 and 185 GB/s on the large shapes; 56.6 on 4096 × 4096 | DIFFERENT |
| advantage shrinks with M; at M = 128 at most 1.2 times as fast as `torch_fp16`; crossover between 16 and 128 | large shapes: faster up to M = 32, slower from 64 (218.9 against 168.9 us; 211.5 against 174.5), 0.59 and 1.03 times at 128; 4096 × 4096: slower at M = 1, 2, 16, 32 and 64, 9 % faster at 4, equal at 8, and 1.34 times faster at 128, where `torch_fp16` takes 219.4 us against 92.7 at M = 64 | DIFFERENT |
| `triton_fp16` within 0.6 to 1.4 times `torch_fp16` at M up to 16 | 0.92 to 1.06 on the large shapes; on 4096 × 4096 1.99, 2.13 and 2.27 at M = 1, 2 and 16 | DIFFERENT |
| `torch_dequant_then_matmul` at least 1.5 times slower at M up to 16 | 15 to 19 times slower | AS PREDICTED |

On the two large shapes, per call, int4 took 0.65 times (4096 × 11008) and 0.76 times (11008 × 4096) the time of
cuBLAS fp16: 1.54 and 1.32 times as fast, below the range. Its rate was 185 to 188 GB/s against cuBLAS's 472 to
544 GB/s; both rates count x, y and, for int4, the scales as well as W. These are per-call times, so the speedups
are lower bounds on the kernel (see Notes).

The 4096 × 4096 results at small M are measurement artefacts with a cause the record does not show:
- For every M from 1 to 16 the program searches the same configurations (BLOCK_M is 16 for all of them).
- Yet the best `triton_int4` time is 153.4 us at M = 1, 71.8 at M = 4 and 114.0 at M = 16. `triton_fp16` is 127.8,
  74.2 and 168.9.
- So the 0.42 times at M = 1, the 56.6 GB/s, and `triton_fp16`'s 1.99 to 2.27 times say nothing about the kernels.

Also unresolved: cuBLAS at M = 128 takes 219.4 us against 92.7 at M = 64 on 4096 × 4096, and 247.9 against 168.9
and 395.5 against 174.5 on the large shapes. The cuBLAS kernel names were not recorded.

### turing.py

| Prediction | Result | |
|---|---|---|
| `bf16_supported` True with emulation, False without | True, False | AS PREDICTED |
| `bf16_matmul_4096`: if it runs, at least 2 times slower than fp16 | runs, 18 153 against 2431 us (7.5 times) | AS PREDICTED |
| `fp8_scaled_mm_4096`: an error naming compute capability 8.9 or 9.0 | "torch._scaled_mm is only supported on CUDA devices with compute capability >= 9.0 or 8.9, or ROCm MI300+" | AS PREDICTED |
| `int8_int_mm`: runs, 0.8 to 2 times as fast as fp16 | runs, 159.0 against 74.6 us: 0.47 times as fast | DIFFERENT |
| `int4_weight_int4pack_mm`: an error naming sm_80 or compute capability 8.0 | "RuntimeError: CUDA error: named symbol not found" | DIFFERENT |
| SDPA: flash and cuDNN fail, efficient and math run | so | AS PREDICTED |
| `triton_dot` (known from the dry run) | identical | AS PREDICTED |

The int4pack probe (packing or matmul) fails with "named symbol not found"; the record does not show which call or
why. The message does not name a compute capability. The int8 matmul through `torch._int_mm` runs, but at 64 × 4096 × 4096 it is 2.1 times
slower than fp16 through cuBLAS.

### autodiff.py

| Prediction | Result | |
|---|---|---|
| graphs, `saved`, `recomputed` (known from the dry run) | identical | AS PREDICTED |
| `toyc`: 14 rows below 1e-5 (known) | at most 1.5e-6 | AS PREDICTED |
| `saved_mib`: eager 560 to 720; aot_default and aot_mincut within 5 %; checkpoint 48 to 80; compiled within 5 % of eager | 640.1; 640.1, 640.1; 64; 640.1 | AS PREDICTED |
| `held_after_forward_mib` = `saved_mib` - 16 within 5 %; checkpoint 40 to 56 | 624.1 for the four others; 48 | AS PREDICTED |
| `peak_above_start_mib`: eager 700 to 1100; checkpoint the lowest, 150 to 450 | 720.1; 336.1, the lowest | AS PREDICTED |
| `time_ms`: eager 60 to 90; aot within 10 %; checkpoint 1.2 to 1.45 times eager; compiled 0.85 to 1.0 times | 68.3; 68.4 and 69.5; 81.4, 1.19 times; 67.1, 0.98 times | DIFFERENT (checkpoint) |
| `kernels`: compiled fewer than 0.7 times eager | 71 against 70 | DIFFERENT |
| `max_rel_diff`: aot and checkpoint at most 1e-6; compiled at most 1e-4 | 0; 9.7e-7 | AS PREDICTED |
| `autodiff_compile`: the compiled forward graph returns fewer saved values than the default partition | it returns 10 saved values, as many as the default partition saves | DIFFERENT |

- Checkpoint's extra forward cost 19 %, just under the predicted 20 %.
- The compiled step launched 71 kernels per step against eager's 70, and saved the same 640 MiB.
  - Compilation did take effect. Its gradients differ from eager's by 9.7e-7 where the aot arms differ by 0, and its
    peak is 672.1 MiB against eager's 720.1.
  - Kernel names and graph breaks were not recorded. So 71 against 70 cannot say how many kernels Inductor itself
    generated, or whether part of the step ran outside the compiled graph.
- In `gpu_autodiff_compile_log.txt` the forward graph saves 10 values:
  - three inputs and parameters: x, the layer-norm weight and b1. Dynamo numbers the parameters in its own order:
    `mul_1 = mul * primals_3` and `mul_13 = mm_5 * primals_3`, so `primals_3` is the weight and `primals_2` the
    bias.
  - the mean and the reciprocal standard deviation;
  - the matmul result before its bias;
  - four transposes.
- Like the min-cut partition of `aot_function`, it saves the matmul result instead of the pre-activation. It saves 10
  values to min-cut's 11, because its decomposed layer-norm backward does not need the bias.

### toyc parity (CPU)

| Prediction | Result | |
|---|---|---|
| exit 0, every comparison agrees | exit 0, "every comparison agrees" (`--check-tsv`) | AS PREDICTED |
| `grad_check` 29 rows all `ok`; `rel_err` below 2e-5 except `grad(mlp)` | 29 `ok`; largest `rel_err` outside `grad(mlp)` 1.25e-5 | AS PREDICTED |

The `grad(mlp)` rows test only the floor (see Notes).

## Audit corrections

A claim audit of this README, after the run, led to these changes. No record file changed, and `SHA256SUMS` and
`GPU_SHA256SUMS` do not cover this README.
- **The compiled forward's saved values.** The layer-norm value it saves is the weight, not the bias (Dynamo's
  parameter order). This also explains its 10 saved values against min-cut's 11.
- **int4 at 4096 × 4096, M up to 16.** These results are now called measurement artefacts with an unresolved
  cause, since every M from 1 to 16 searches the same configurations. That covers the 0.42 times, the 56.6 GB/s
  and `triton_fp16`'s 1.99 to 2.27 times.
- **int4 Notes.**
  - The explanation by a "0.1 s budget" was wrong and is removed: `bench_us` takes 20 samples of every call under
    5 ms.
  - "Best of 24" holds for K = 4096; it is 15 for K = 11008.
  - Triton times are per call, so derived speedups and GB/s are lower bounds on the kernel.
  - The Triton rows are a minimum over configurations, the cuBLAS rows a single median.
  - The dequant arm's GB/s leaves out the unpacking temporaries.
- **decode_attention Notes and paragraph.**
  - Fixed per-call cost is stated as an inference, with the per-call times.
  - The 8-head times are corrected; a 32-head row had been mixed in.
  - `gb_per_s` is described as effective K/V bandwidth.
- **int4pack.** The README no longer says why the probe fails, nor which of its two calls.
- **kv_memory Notes.** The `paged16` rows are computed by construction, the pool is preallocated, and the
  `concatenated` `reserved_mib` depends on unrecorded allocator state.
- **autodiff.** Evidence that compilation took effect is cited. Kernel names and graph breaks were not recorded.
- **Smaller fixes.**
  - The CPU part started at 11:56:48.7; it finished at 11:56:54.9.
  - The pinned processor was 99.5 % idle.
  - The 2 GiB skip in the code is noted against the prediction's 4 GiB.
  - The batching schedule came from the program's logic, not from the dry run.
  - The int4 ratios are given exactly (0.65 and 0.76; 472 to 544 GB/s).
  - The scope of `grad_check` is stated.
- **cuBLAS at M = 128** is listed as unresolved.
- **Labels.** No AS PREDICTED / DIFFERENT label changed. A supplementary run (`runs/2026-12-20-nn-b/`, pre-registered
  separately) measures kernel times, fixed configurations and kernel names to settle the unresolved items.
