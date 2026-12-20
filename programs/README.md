# Programs

The programs whose recorded runs the chapters quote. `run.sh` builds and runs all of them and
writes the records into `runs/$RUN_DATE/`:

```
cd programs
RUN_DATE=2026-12-12 LLVM_BIN=/path/to/llvm-build/bin CC=clang ./run.sh
```

`LLVM_BIN` is the `bin/` of an LLVM build with MLIR (`mlir-opt`, `mlir-translate`, `mlir-runner`,
`llc`; the runner libraries in `../lib`). The C benchmarks are built with `$CC` (default `clang`)
into `programs/bin/`, one after another. Benchmarks are pinned with `taskset` to `CPUS` (default
`32-39`; the single-threaded ones to the first of them) and 08-matmul uses `THREADS` OpenMP threads
(default 8) with `OMP_PLACES=cores OMP_PROC_BIND=close`. Check that those processors are idle
first; `run.sh` records their load in `cpu_idle_before.txt`. A whole run takes about a minute.

| Directory | Contents |
|---|---|
| `toyc/` | `toyc.py`, the Python twin of `site-src/js/toyc.js`; `examples/*.toy`; `repro/*.toy` (a regression test for a fusion-order case, see below); `grad/*.toy` (programs with a scalar loss, for `grad`); `parity.py` and `run_js.js`, which compare the two |
| `06-schedules/` | `blur.c`: the two-stage 3×3 blur under several schedules |
| `07-polyhedral/` | `skew.c`: legal and illegal orders of a stencil, skewing and tiling |
| `08-matmul/` | `matmul.c`: seven versions of C = A·B, from three loops to a packed micro-kernel on 8 cores |
| `09-mlir/` | `kernel.mlir` (relu(A·B + b) in linalg on tensors), `main.mlir` (its harness), `schedule_*.mlir` (transform-dialect schedules), `pipeline.py` (runs every stage) |
| `10-codegen/` | `loops.c` (saxpy, dot, a 4×4 micro-kernel, a recurrence), `bench.c` (times them), `excerpt.py` (cuts one function out of an assembly file) |

## Records

A record `runs/<date>/<dir>_<binary>.tsv` becomes `window.REC['<dir>_<binary>']`;
`G.rec('<record>', '<table>')` returns a table's rows, `G.recMeta(rec)` its `# key<TAB>value`
lines. Every `.tsv` has a `.err` with the standard error and `exit <status>`. Text records
(`.mlir`, `.ll`, `.s`, `.txt`) are quoted with `<runlog>`.

### toyc_parity (programs/toyc/parity.py)

Meta: `python`, `numpy`, `node`, `clang`, `c_flags`, `bench_cpu`, `seed`.

- `passes`: `example`, `stage` (source, fold, simplify, cse, dce, decompose, fuse), `nodes`,
  `log_lines`, `text_equal`, `log_equal` (1 when the SSA text with kernel numbers, and the pass
  log, are identical in Python and JS).
- `compile`: `example`, `kernels_unfused` (after decompose), `kernels_fused`, `kernels_equal`,
  `flops`, `bytes_unfused`, `bytes_fused`, `intermediate_unfused`, `intermediate_fused` (bytes of
  values written to memory that are not outputs), `plan_naive`, `plan_planned` (bytes of buffers
  without and with reuse), `cost_equal`, `plan_equal`, `c_equal` (the emitted C is the same text).
  All counts are the toy compiler's cost model.
- `outputs`: `example`, `graph` (source or fused), `compare` (`python_vs_js`: the two reference
  interpreters on the same graph; `js_compiled_vs_py_source`: the JS that `TC.compileJS` emits,
  run under node, against the Python interpreter on the source graph), `inputs_identical` (the
  sampled inputs are bit-identical), `max_abs_diff`, `bit_identical` (fraction of elements),
  `status`.
- `c_run`: `example`, `variant` (unfused or fused graph), `kernels`, `max_abs_diff`,
  `bit_identical` (the C emitted by toyc, compiled with clang -O2 and run on the same inputs,
  against the interpreter on the source graph), `ms_median` (median of 21 calls), `status`.
- `errors`: `case`, `js_message`, `py_message`, `equal` (malformed programs: both parsers must give
  the same message).
- `grad_check` (records made from 20 Dec 2026 on; meta `grad_check`): `example`, `gradient`,
  `elements`, `finite_difference`, `analytic`, `rel_err`, `status`. For each gradient of a `grad/`
  program: the derivative of the loss along one seeded random direction, by central differences in
  float64 (an evaluator in `parity.py` with its own float64 arithmetic; it runs on the graph that toyc's parser builds, so a
  parser or graph bug would affect both sides), against the gradient that the
  joint graph computes in the toyc interpreter, dotted with the same direction; `ok` below 1e-3.

Examples: `dense` (matmul, bias, relu), `dense_dup` (the matmul written twice and an unused value),
`mlp` (two layers, gelu, softmax), `layernorm`, `attention` (one head), `simplify` (folding,
identities, a repeated and a dead value), and `repro/fuse_order` (see "A fusion-order case").
The `grad/` programs (`dense_mse`, `mlp_xent`, `layernorm`, `attention`, `fanout`) end in a scalar
loss; each goes through every table above as its joint graph: `grad` of the program, then the
passes (its first stage, named `grad`, holds grad's log). For them the C and the compiled JS are
compared with the interpreter within 1e-4 of the largest output magnitude, since losses and
gradients reach thousands.

`grad` (in both implementations) is reverse-mode differentiation as a graph transform. It
differentiates the sum of the first output's elements with respect to every `param` (every
`input` when there is none), going over the forward nodes from the last to the first with one
adjoint rule per operation; a value with several users adds their contributions, and a value that
was broadcast gets its adjoint summed back over the broadcast axes. The gradients are appended to
the outputs as `d<name>`. Its backward nodes may use three operations the language does not have:
`step` (1 where x > 0), `dgelu` (the derivative of gelu) and `expand` (a broadcast to a shape).

### 06-schedules_blur (programs/06-schedules/blur.c)

Meta: `image`, `compiler`, `timing`, `check`.

- `schedules`: `schedule` (root_rows, root_cols, inline, tiled, tiled64_vec), `param` (`T=` tile
  size, `W=` vector width, `-`), `ms`, `gpix_per_s`, `max_abs_diff`, `bit_identical` (against
  root_rows; built with `-ffp-contract=off`, so every schedule adds in the same order and the
  results are bit-identical).

### 07-polyhedral_skew (programs/07-polyhedral/skew.c)

Meta: `array`, `compiler`, `timing`, `check`.

- `dependences`: `dependence`, `source`, `distance_original`, `distance_skewed` (derived from the
  code, not measured).
- `orders`: `order` (original, interchanged, skewed, skewed_interch, skewed_tiled), `param`
  (`B=` tile size), `distances_in_order`, `legal`, `ms`, `giter_per_s`, `max_abs_diff`,
  `bit_identical` (against the original order: the illegal interchange gives other numbers).

### 08-matmul_matmul (programs/08-matmul/matmul.c)

Meta (from `lscpu`): `Model name`, `Thread(s) per core`, `Core(s) per socket`, `CPU max MHz`,
`CPU min MHz`, `L1d cache`, `L2 cache`, `L3 cache`, `cpu_avx2`, `cpu_fma`, `cpu_avx512f`; and
`compiler`, `compiled_avx2_fma`, `compiled_avx512f`, `omp_threads`, `omp_places`,
`omp_proc_bind`, `blocking`, `check`, `timing`, `max_clock_ghz`.

- `peak_model`: `isa` (avx2_fma, avx512_fma), `cores` (1 and the thread count), `ghz`, `lanes`,
  `fma_units`, `gflops`, `formula`. A model: cores × maximum clock × lanes × 2 × 2 FMA units.
- `matmul`: `version` (naive, ikj, blocked, packed, ukr_c, ukr_avx2, ukr_avx2_omp), `threads`,
  `n` (256, 512, 1024, 2048), `ms` (median), `gflops` (2n³ / time), `max_abs_err` (against a
  float64 reference on 8 rows), `runs`, `status` (`ok`, or `skipped: about N s expected` when the
  previous size took more than a second; the other columns are then empty).

### 09-mlir_pipeline (programs/09-mlir/pipeline.py) and the stage files

Meta: `mlir_opt_version`, `llvm_revision`, `llc_host_cpu`, `problem`, `runner`, `bufferize`,
`to_llvm` (the pass lists).

- `stages`: `stage`, `file`, `path` (`naive`: bufferize then linalg to loops; `scheduled`:
  transform-dialect tiling, fusion and vectorisation; `view`: a side view, not on a run path;
  `both`), `input` (the stage it starts from), `command`, `lines` (of the stage file), `ops`
  (operations, from `mlir-opt --print-op-stats`; for `.ll` and `.s`, instruction lines), then one
  column per dialect: `linalg`, `tensor`, `bufferization`, `memref`, `scf`, `affine`, `vector`,
  `arith`, `math`, `llvm` (empty for `.ll` and `.s`).
- `asm`: `function` (relu_mm), `instructions`, `fma_xmm`, `fma_ymm`, `fma_zmm` (FMA instructions by
  register width in the `llc` output).
- `runs`: `variant` (naive_loops, tiled_vectorized, tiled_vectorized_hoisted), `reps`, `seconds`
  (for all reps), `ms_per_call`, `gflops` (2·256³ per call; the bias and relu are not counted),
  `checksum` (sum of C, float32), `expected` (float64, numpy), `rel_err`, `status`.

Stage files (each the kernel alone, a valid module): `09-mlir_01_linalg.mlir`,
`09-mlir_02_generic.mlir` (named ops as linalg.generic), `09-mlir_03_bufferized.mlir`,
`09-mlir_04_loops.mlir` (scf), `09-mlir_04_affine.mlir`, `09-mlir_05_tiled.mlir` (8×32 tiles,
matmul and fill fused into the epilogue's loops, k tiled by 8), `09-mlir_06_vectorized.mlir`
(vector.contract), `09-mlir_07_outerproduct.mlir`, `09-mlir_08_vec_bufferized.mlir`,
`09-mlir_09_hoisted.mlir` (accumulator transfers hoisted out of the k loop),
`09-mlir_10_llvm_dialect.mlir`, `09-mlir_11_llvm_ir.ll`, `09-mlir_12_asm.s` (`llc -O3
-mcpu=<host>`).

### 10-codegen_bench_{scalar,sse2,native,fastmath} (programs/10-codegen/bench.c)

One record per flag set; `loops.c` and `bench.c` are built with the same flags:
`scalar` = `-O3 -march=native -fno-vectorize -fno-slp-vectorize`, `sse2` = `-O3` (x86-64
baseline), `native` = `-O3 -march=native`, `fastmath` = `-O3 -march=native -ffast-math`.

Meta: `build`, `flags`, `compiler`, `n`, `timing`.

- `kernels`: `kernel` (saxpy, dot, ukr4x4, recurrence), `build`, `n` (elements; K for ukr4x4),
  `ns_per_call`, `ns_per_element`, `gflops`, `flops_per_call`. The arrays fit in the L1 cache.

Text records: `10-codegen_{saxpy,dot,ukr4x4,recurrence}.s` (`-O3 -march=native`),
`10-codegen_dot_fastmath.s`, `10-codegen_saxpy_sse2.s`: one function each, assembler directives
removed, first line a comment with the flags. `10-codegen_remarks.txt` and
`10-codegen_remarks_fastmath.txt`: clang's `-Rpass`, `-Rpass-missed` and `-Rpass-analysis` remarks
of the loop and SLP vectorisers for `loops.c`, first line the command.

### Other files in a run

`lscpu.txt`, `tools.txt` (compiler, node, Python, numpy and mlir-opt versions, and the LLVM
revision), `cpu_idle_before.txt` (`mpstat` of the benchmark processors before the run),
`SHA256SUMS`.

## GPU programs added for chapters 17 and 18 (programs/gpu, run by run-extra.sh)

`autodiff.py` (AOTAutograd's joint graph and its partitions, a training step five ways, toyc's
`grad` against `torch.autograd`), `serving.py` (decode with and without a KV cache, KV memory,
decode attention on a contiguous and a paged cache, static and continuous batching), `int4.py`
(int4 weight-only matmul in Triton) and `turing.py` (which formats and kernels run on sm_75). Each
program's docstring describes its tables; `dryrun.py` is their `--dry` mode (CPU, toy sizes,
Triton's interpreter), for checking them without a GPU. `container.sh` runs a command in the
PyTorch image of the GPU records on a host whose Docker has no NVIDIA runtime.

`kerneltime.py` (run by `run-kt.sh`, files `gpu_kt_*`) times the operations of `int4.py` and `serving.py`'s decode
attention three ways (per call, CUDA-graph replay, profiler device time), records the cuBLAS kernels at M = 32 to
128, torch.compile's kernels and graph breaks for `autodiff.py`'s training step, and the two calls of torch's int4
matmul separately; `hostload.py` logs the CPUs' load beside it. `container.sh` takes an optional `CPUSET`.

## A fusion-order case (found by the parity check, fixed)

`fuse` once put a node into a kernel that runs before one of the node's other producers. In
`repro/fuse_order.toy` (`a = relu(x)`, `h = x @ W`, `y = a + h`), `y` joined kernel 1 (the relu)
and read `h`, which kernel 2 (the matmul) writes later: the emitted C read a buffer before it was
written. Both `toyc.js` and `toyc.py` now let a node join a producer's kernel only if none of its
other producers is computed by a later kernel; `y` then joins the matmul's kernel as its
epilogue. The reproducer stays in the parity set as a regression test.
