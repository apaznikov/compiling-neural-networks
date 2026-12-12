# Run of 12 Dec 2026

Every program in `programs/`, built and run once by `programs/run.sh` with `CC=clang`. The records
and their columns are described in `programs/README.md`.

- Machine: one Intel Xeon w9-3495X (Sapphire Rapids), 56 cores, 2 threads per core, 112 logical
  processors, one NUMA node; per core 48 KiB L1d and 2 MiB L2, 105 MiB L3 shared. AVX2, FMA,
  AVX-512 and AMX are present (`lscpu.txt`). `cpuinfo_max_freq` of the processors used is 4.6 GHz
  (`lscpu` reports 4.8 GHz as the maximum of the package).
- Processors: the host is shared. Benchmarks ran pinned with `taskset` to processors 32-39 (eight
  physical cores; their SMT siblings 88-95 were idle and not used): the single-threaded programs
  on processor 32, 08-matmul on 32-39 with 8 OpenMP threads (`OMP_PLACES=cores`,
  `OMP_PROC_BIND=close`). `cpu_idle_before.txt` shows 32-39 at 100 % idle just before the run.
- C compiler: Ubuntu clang 18.1.3 (`tools.txt`); flags per program in `run.sh` and in each record's
  meta lines.
- MLIR: a development build of LLVM 24.0.0git with assertions, revision
  1ebf89d8c5e61f9184431eb4e5c9a6966b5c0748 (from the build's `VCSRevision.h`): `mlir-opt`,
  `mlir-translate`, `mlir-runner`, `llc`, used read-only. Every pass in `09-mlir_pipeline.tsv` is
  one this `mlir-opt` lists in `--help`.
- toyc parity: node 18.19.1 runs `site-src/js/toyc.js`; Python 3.12.3 with numpy 1.26.4 runs
  `programs/toyc/toyc.py`.
- Each `.tsv` is the program's standard output, unedited; its `.err` holds standard error and the
  exit status (all `exit 0`). `SHA256SUMS` covers the records, not this file.

Caveats:

- The clock was not fixed: the frequency governor was `powersave` with turbo enabled, and the
  clock during the run was not recorded. The peak in `08-matmul_matmul.tsv` (`peak_model`) is a
  model at the maximum clock; the clock under an all-core AVX load is lower.
- 08-matmul: `naive` at n = 2048 was skipped (about 40 s expected after 5.0 s at n = 1024), and
  `naive` at n = 1024 was timed once. `ukr_c` and `ukr_avx2` use 256-bit FMAs (clang emits ymm
  for the plain-C kernel on this CPU); the AVX-512 units are not used by the C programs. At
  n = 256 the 8-thread version is barely faster than one thread: the packing and the barriers
  cost about as much as the work.
- 09-mlir: `llc -O3 -mcpu=sapphirerapids` emits 512-bit FMAs for the vector<32xf32> outer
  products (`asm` table: 128 zmm FMAs). The timed runs are compiled by the JIT of `mlir-runner`,
  whose code was not dumped; that it makes the same choice is inferred from the rate of the
  hoisted variant (237 GFLOP/s), above the one-core AVX2 line of the peak model (147). The
  checksum's relative error (4.3e-5, the same in all three variants) comes from float32
  arithmetic, the expected value being computed in float64. The timed loop calls `@relu_mm` 20
  times on one core; one run, not a median.
- 10-codegen: `dot` and `recurrence` are chains of dependent floating-point operations, so they are
  bound by latency, not throughput. The `sse2` build of `dot` is faster than the `native` one; a
  likely reason, not measured here, is that `native` fuses the multiply and add into one FMA
  whose latency is longer than that of the separate add.
- toyc parity: every pass's text and log, kernel counts, cost, buffer plan, emitted C and parse
  error are identical between Python and JS, and the interpreters agree bit for bit. The C
  emitted by toyc differs from the interpreter by at most 4.8e-7 (it uses `expf` and float
  accumulators where the interpreter uses double). `repro/fuse_order` is the regression
  test for a fusion-order case fixed before this record (`programs/README.md`); the record was
  taken with the fix.
- Timings on a shared host vary by a few percent between runs; the smallest ones (well under a
  millisecond, for example the toyc C runs) more.
