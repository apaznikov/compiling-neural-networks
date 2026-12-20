# Pre-registration: run of 20 Dec 2026 (chapters 17 and 18)

This file is written and committed before any program below has run on a GPU. It states, per program, what the
run should show and why, so that the README of the run can mark each result AS PREDICTED or DIFFERENT. Nothing
here is a measurement.

The programs were first run on a CPU, at toy sizes, in "dry" mode (`--dry`: Triton's interpreter, no GPU), with
the same torch (2.6.0, a CPU build) and Triton (3.2.0) as the image below, to check that they run and that their
checks fire. Each check was made to fire once on purpose (a defect planted in a scratch copy of the program, never
in the repository): a K/V cache write one position off, a block table that points at another sequence's pages,
an attention kernel that does not rescale its running sum, and an int4 zero point of 7 instead of 8. Each made its
program exit 3. A few results below are fixed by the code rather than by the GPU (graph structure, Triton's
compilation for sm_75, the seeded batching schedule, the toyc checks, a memory model). The dry run showed them,
and they are marked "known from the dry run": they check that the recorded run agrees, and are not predictions.

Every Triton kernel the run will compile was also compiled for sm_75 without a GPU, with Triton 3.2.0's real
compiler (not its interpreter). That covers 200 variants: the decode-attention kernel and its combine kernel for
every split count from 1 to 64, contiguous and paged, with 4 and 1 query heads per key-value head; and the int4 and
fp16 matmul kernels for each of their 72 tile configurations. All compiled. The largest needs 49 408 bytes of
shared memory, under the 64 KiB a block may use on sm_75. Both checks were then repeated inside the image named
below, on the GPU host, with no GPU and no network (Python 3.11.11 there, torch 2.6.0+cu124, Triton 3.2.0): the four
programs in dry mode through `run-extra.sh`, every `.err` ending in `exit 0`, and the same 200 compilations with the
same results.

## How the run is planned

- **Programs.** `programs/gpu/turing.py`, `autodiff.py` (also with `--compile-log`), `int4.py`, `serving.py`, run by
  `programs/gpu/run-extra.sh` into files `gpu_*` of this folder, with checksums in `GPU_SHA256SUMS`.
- **GPU.** One idle NVIDIA GeForce RTX 2080 Ti (Turing, sm_75, 68 SMs, 11 GB GDDR6, 616 GB/s), driver 595.71.05, the
  model of the 12 Dec run. It is passed into the container as a device; `programs/gpu/container.sh` says how. The
  container gets 8 CPUs.
- **Image.** The image of the 12 Dec run: `pytorch/pytorch@sha256:0cf3402e946b7c384ba943ee05c90b4c5a4a05227923921f2b0918c011cfaf56`
  (PyTorch 2.6.0 for CUDA 12.4, Triton 3.2.0).
- **CPU part.** `programs/toyc/parity.py` (toyc's two implementations, now with `grad`) runs on the machine that holds
  the repository and writes `toyc_parity.tsv` and `.err`. `SHA256SUMS` covers them, `tools.txt` and this file.

Every program checks its results and exits 3 if one is wrong. So every `.err` is predicted to end in `exit 0`, and
every `status` column to read `ok`, except where a row records something that does not run on this GPU.

Reference numbers, from `runs/2026-12-12/`:
- cuBLAS fp16 matmul: 54.4 TFLOP/s at n = 4096 and 39.6 at 2048; fp32 12.6 at 4096 (`gpu_codegen.tsv`).
- Softmax kernels read and write at 440 to 530 GB/s.
- SDPA on sm_75: the flash and cuDNN backends fail; the memory-efficient one runs (`gpu_attention.tsv`).

The serving model below has 708.9 M parameters in its layers, 1352 MiB in fp16. A decode step reads all of them
once, about 2.3 ms at 616 GB/s and 2.8 ms at 500 GB/s. Its KV cache holds 2 x 4 layers x 8 heads x 128 x 2 bytes =
16 KiB per token.

## serving.py

The model is a decoder with the shapes of chapter 1's model: d_model 4096, 32 query heads of 128, d_ff 11008. It
uses grouped-query attention (8 key-value heads), has 4 layers, runs in fp16 and has random weights.

### decode (batch 1)

- `cache_ms` is 2.8 to 4.5 ms at every length, almost flat. From 128 to 4096 tokens it grows by less than 15 %: the
  cache adds 64 MiB to read at 4096 tokens, against 1352 MiB of weights.
- `nocache_ms` grows about linearly with the length:
  - at 4096 tokens it is 120 to 200 ms (5.8 TFLOP of matmuls at about 50 TFLOP/s, plus attention);
  - at 128 tokens it is 4 to 10 ms.
- So `speedup` is 1.3 to 3 at 128 tokens and 30 to 60 at 4096.
- `prefill_tok_per_s` at 4096 tokens: 20 000 to 35 000. `decode_tok_per_s` at batch 1: 220 to 360.
- `attn_max_rel_diff` and `hidden_max_rel_diff` are below 1e-2 (fp16 values, fp32 accumulation; the gate is 2e-2).

### decode_batch (1024 cached tokens)

- `step_ms` at batch 16 is less than 1.4 times batch 1. Every step reads the same 1352 MiB of weights, and 16
  caches add 256 MiB.
- At batch 64 the 64 caches add 1025 MiB, and the matmuls do 91 GFLOP. So `step_ms` is 1.4 to 2.5 times batch 1, and
  `tok_per_s` at batch 64 is 25 to 45 times batch 1.
- `gb_per_s` (weights plus caches over the step) is 300 to 560 at every batch size.

### kv_memory

- `preallocated`: `allocated_over_model` is 1.00 (the caching allocator rounds to 512 bytes, and these sizes are
  multiples of it).
- `concatenated`:
  - `allocated_over_model` is 1.00 to 1.01 at each mark;
  - `peak_mib` is 1.8 to 2.2 times `model_mib` (each `torch.cat` holds the old and the new tensor at once);
  - `reserved_mib` is above `allocated_mib`, because freed blocks too small for the next, larger request stay
    cached. How much above is not predicted.
- `paged16`: `allocated_over_model` is exactly 1 (512, 1024 and 2048 are multiples of 16). `reserved_mib` is the
  whole pool, batch x 32 MiB.

### fragmentation (a model, computed by the program; known from the dry run)

1000 requests of seeded lengths, at most 2048 tokens, 769 389 tokens in all:
- reserving the maximum length per request: 37.6 % of the reserved memory holds tokens;
- pages of 16, 32 and 64 tokens: 99.1 %, 98.1 % and 96.0 %.

### decode_attention (one decode step's attention; 32 query heads of 128; fp16)

- `max_abs_diff` is below 5e-3 in every row (the gate is 2e-2).
- `contiguous`, in rows with at least 64 MiB of K and V: 380 to 560 GB/s. In rows with 8 MiB or less: under 250 GB/s,
  because three kernel launches and four small allocations cost tens of microseconds.
- `paged64` is within 15 % of `contiguous` in rows with at least 64 MiB. `paged16` is slower than `contiguous` there,
  by 1.1 to 1.8 times: each step of its loop handles 16 tokens, against 64.
- `sdpa_repeat` is slower than `contiguous` in every row with 16 MiB or more. With 8 key-value heads it first copies
  K and V four times. With 32 it still copies them once, since `repeat_interleave` makes a new tensor. Its kernel
  also has a single query row per head.
- 32 key-value heads against 8, at the same batch and length, with both rows at 64 MiB or more: 3 to 4.5 times the
  time. A decode step reads four times the bytes.
- Rows over 4 GiB are skipped: 32 key-value heads at batch 32 and 16384 tokens. So is `sdpa_repeat` where its copy
  would pass 4 GiB.

### batching (64 requests, 128-token prompts, at most 16 at a time, paged cache)

- Fixed by the seeded lengths (known from the program's logic and the dry run's code path):
  - static batching takes 4 prefills, 1935 decode steps and 30 960 slot-steps, for 17 135 useful tokens;
  - continuous batching takes 48 prefills, 1254 steps and 17 135 slot-steps.
- `wall_s`: static 5 to 11 s, continuous 3.5 to 7 s. `useful_tok_per_s` of continuous over static: 1.3 to 1.6 (the
  ratio of steps is 1.54; a step with fewer active sequences costs about the same, since the weights dominate).
- `max_rel_diff` (each layer's attention output for each request's last token, continuous against static) is
  below 1e-2 (the gate is 2e-2).

## int4.py (y = x W, W of K x N quantised to int4 in groups of 128, x of M rows, fp16)

- `max_rel_err` is below 5e-3 in every row (the gate is 1e-2).
- At M = 1, `torch_fp16` reads W at 380 to 560 GB/s: 4096 x 11008 and 11008 x 4096 in 160 to 240 us, 4096 x 4096 in
  60 to 100 us.
- `triton_int4` reads about a quarter of the bytes. At M = 1 it is faster than `torch_fp16` by 1.8 to 3.5 times on
  the two large shapes, and by 1.3 to 3 times on 4096 x 4096. Its own rate, int4 bytes over time, is 150 to 400
  GB/s, below fp16's: it unpacks and scales every weight, and loads each packed word eight times from cache.
- Its advantage shrinks as M grows. At M = 128, `triton_int4` is at most 1.2 times as fast as `torch_fp16`, and
  probably slower: the work there is the multiply-adds, which int4 does not reduce. So the crossover lies between
  M = 16 and M = 128.
- `triton_fp16` (the same kernel reading fp16 W) is within 0.6 to 1.4 times `torch_fp16` at M up to 16.
- `torch_dequant_then_matmul` is slower than `torch_fp16` at every M, by at least 1.5 times at M up to 16: it reads
  the int4 words, writes fp16 W, and reads it again.

## turing.py

### probes

- `bf16_supported`: True with emulation, False without.
- `bf16_matmul_4096`: uncertain whether cuBLAS runs a bf16 matmul on sm_75. If it runs, it is at least 2 times slower
  than fp16 (Turing's tensor cores have no bf16).
- `fp8_scaled_mm_4096`: an error whose message names the compute capability it needs (8.9 or 9.0). An error about
  the arguments instead would not show that fp8 is missing, and the README would say so.
- `int8_int_mm_64x4096x4096`: runs (Turing's tensor cores have int8), 0.8 to 2 times as fast as the fp16 matmul of
  the same shape.
- `int4_weight_int4pack_mm`: an error naming sm_80 or compute capability 8.0 (the tinygemm kernel needs it). The
  same caveat about argument errors applies.
- `sdpa_*_decode`: flash and cuDNN fail; efficient and math run.

### triton_dot (compiled for sm_75 without a GPU; known from the dry run, same Triton 3.2.0)

- fp16: 32 mma.
- bf16: an `IndexError` in the compiler.
- fp8e4nv: rejected ("not supported in this architecture").
- fp8e5: 32 mma.
- i8: 32 mma.
- fp32 with the default tf32 precision: an `IndexError`.
- fp32 with ieee: 0 mma and 1024 fma.

## autodiff.py

### graphs, saved, recomputed (known from the dry run; one block, 8 tokens, d 16)

The default partition saves:
- x, the layer-norm weight and bias, W1 and W2;
- five intermediates: the layer-norm output, its mean, its reciprocal standard deviation, the pre-activation, and
  the GELU output.

The min-cut partition saves:
- x, the layer-norm weight and bias, and b1;
- the mean and the reciprocal standard deviation;
- the matmul result before the bias;
- the transposes of the GELU output, of the layer-norm output and of W1 and W2 (views).

The backward graph recomputes, from saved values alone:
- default partition: 4 transposes;
- min-cut partition: 1 add (the bias, added back to the matmul result).

### toyc (toyc's grad against torch.autograd in float64; known from the dry run)

Every `rel_diff` is below 1e-5, in 14 rows for the six programs of `programs/toyc/grad/`.

### step (4 blocks, 4096 tokens, d 1024, d_ff 4096, fp32)

- `saved_mib` (saved-tensor hooks):
  - eager is 560 to 720 per step: per block x 16, the layer-norm output 16, the pre-activation 64 and the GELU
    output 64 MiB;
  - aot_default is within 5 % of eager;
  - aot_mincut is within 5 % of aot_default (it saves the matmul result instead of the pre-activation, the same
    bytes);
  - checkpoint is 48 to 80 (only each block's input);
  - compiled is within 5 % of eager. Known from a CPU test at 2 blocks, 512 tokens, d 128: there the hooks saw the
    same 12 storages and bytes for eager, both aot arms and compiled, and only the 2 block inputs for checkpoint.
    So the hooks do see inside checkpoint and compiled code. That the GPU partition is the same is a prediction.
- `held_after_forward_mib` (the allocator, after the forward pass): `saved_mib` minus 16 MiB, within 5 %, for every
  arm. The first block's input was allocated before the step, so the allocator does not count it and the hooks do;
  for checkpoint that leaves 40 to 56.
- `peak_above_start_mib`: eager 700 to 1100 (the saved values, 128 MiB of parameter gradients, temporaries);
  checkpoint the lowest of the five, 150 to 450.
- `time_ms`:
  - eager is 60 to 90 (825 GFLOP of fp32 matmuls at about 12.5 TFLOP/s, plus the elementwise operations);
  - aot_default and aot_mincut are within 10 % of eager;
  - checkpoint is 1.2 to 1.45 times eager (one forward pass more);
  - compiled is 0.85 to 1.0 times eager.
- `kernels`: compiled launches fewer than 0.7 times eager's.
- `max_rel_diff` against eager: at most 1e-6 for the aot arms and checkpoint; at most 1e-4 for compiled.

### autodiff_compile (the torch.compile log)

`gpu_autodiff_compile_log.txt` holds a joint graph and the forward and backward graphs that torch.compile's
AOTAutograd made for the block. Its forward graph returns fewer saved values than the default partition's. Inductor
partitions with the min-cut partitioner, and with Inductor as the compiler it may recompute more.

## toyc parity (CPU)

- Exit 0, and every comparison agrees. That covers:
  - the existing examples, as on 12 Dec;
  - the six `grad/` programs as joint graphs (text, logs, cost, plan, C, outputs);
  - `grad` of every example and reproducer, as `grad(<name>)`.
- `grad_check`: 29 rows, all `ok`.
  - Known from development: the `rel_err` of every row is below 2e-5, except the four of `grad(mlp)`. Its loss is
    the sum of softmax outputs, the constant 32, so its exact gradient is 0. There both sides are noise near 0
    (`rel_err` about 1), and the absolute floor makes them `ok`.
  - The check fired twice before this record. During development it caught a wrong adjoint rule for broadcast
    operands, since fixed. And a tanh rule planted wrong in both twins at once, which the twin comparison
    cannot see, made it exit 1.
