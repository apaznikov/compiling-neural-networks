# Content audit before publication

Scope: site-src/AUTHORING.md, site-src/chapters.json, every page in site-src/pages/{en,ru} and its
script in site-src/js (chapters 1 to 16, the landing page and the glossary), programs/ (the C,
MLIR and Python programs, run.sh, the toy compiler's Python twin and its parity test), and
runs/2026-12-12 (README.md, GPU.md, every TSV and the text records). Checked for provenance of
numbers, technical correctness, translation fidelity, repository rules, internal links and bugs in
the programs. The exercises page was being written in parallel and was audited read-only; the
instructors page did not exist yet.

## How it was checked

- Every Predict block's `data-right` (20 in the chapters, 1 on the landing page) was recomputed by
  a script: from the TSV records where the answer depends on data, from the toy compiler (`TC` run
  under node) where it depends on the model. 0 disagreements. EN and RU have the same answer for
  every Predict. The answers are a: 5, b: 7, c: 7, d: 1.
- Every decimal value of the TSV records (1517 values) was searched for in all pages and scripts.
  The four hits are not recorded values typed in: a chart margin (1.03), a sample input (0.001), a
  model intensity (2.18), and an exercise's input weight (1.27). Prose that quotes a record reads
  it from `window.REC` into a `<span id>`. Tags `recorded`, `model` and `live` were checked against
  where each number comes from.
- A node harness loaded toyc.js, a `window.REC` built by build.py's own `data_js()`, and each
  chapter script against a stub DOM, and printed every value the scripts compute in both
  languages. The model claims in the prose were compared with these values. Examples are kernel
  counts, the byte volumes of softmax, cache-miss counts, the dependences a reordering violates,
  and wavefront steps.
- Every `codefile` and `runlog` line range was checked against its file. Every statement about IR
  or assembly was checked against the recorded text. These include TTGIR layouts, PTX
  `mma.m16n8k8` and `ldmatrix` counts, SASS `HMMA.1688`, the zmm8 to zmm23 tile of the MLIR
  kernel, the SLP remarks, and the guards in the Dynamo record. `programs/bin/matmul` was
  disassembled to confirm it uses no 512-bit FMAs.
- Primary sources for the items the authors flagged:
  - Triton v3.2.0 source: pipelining runs only for `capability // 10 >= 8`.
  - PyTorch v2.6.0 and v2.7.0 `torch/_dynamo/config.py`: `cache_size_limit = 8`, renamed
    `recompile_limit` in 2.7.
  - PyTorch v2.6 `torch/export/_trace.py`: `capture_scalar_outputs=True`, so `.item()` becomes an
    unbacked symbol.
  - PyTorch v2.6.0 `torch/_inductor/config.py`: `epilogue_fusion`, `benchmark_epilogue_fusion`,
    `persistent_reductions`, `max_autotune_gemm_backends`.
  - Halide `Func.h` / `Func.cpp`: `atomic()` and `allow_race_conditions()`.
  - OpenXLA source and its "XLA:GPU Architecture Overview": priority fusion, fusion kinds, the
    reduction emitter, Triton fusions, the memory scheduler, and the removal of the cuDNN
    attention rewriter (openxla/xla issue 23389).
  - Arm SVE and SME documentation (vector lengths, the size of ZA).
  - Intel AMX tile sizes.
- MLIR pass and transform-op names were checked with `mlir-opt --help` of the local LLVM build;
  every pass the pipeline uses also ran in the record.
- EN against RU, by script: ids, `data-right`, provenance tags, `codefile`/`runlog` tags and code
  blocks are identical on all 19 page pairs. The only id difference is the order of glossary
  entries, which are sorted by the Russian alphabet. All RU pages and the RU strings of the
  scripts were also read in full against EN, and the RU terms were compared with the RU glossary.
- A partial build (`OUT_DIR=<scratch>/site PARTIAL=1 python3 site-src/build.py`) passed. Every
  page of both languages was rendered by headless Chrome, one at a time, and the rendered DOM was
  searched. The rendered DOM includes ids and links created by scripts.
  - 2178 links were resolved against the rendered pages.
  - Every link whose text says "chapter N" was checked against chapters.json.
  - Every link to the GPU course was checked against the slugs and ids of its built docs, with
    `/ru/` on RU pages.
  - Result: 0 broken internal links or anchors, except `instructors.html` (not written yet).
    0 chapter-number mismatches.
- `node --check` passes for every script. The SHA256SUMS and GPU_SHA256SUMS of runs/2026-12-12
  verify. The toy compiler (toyc.js, toyc.py) was not changed, so the parity record stands.
- Repository rules: site-src, programs and runs were searched for local paths, user names, host
  names, IP addresses, e-mail addresses, the names of authors in the field, and role words.
  Comments in code were checked for Cyrillic.
- Programs read for bugs that would make a recorded number wrong: blur.c, skew.c, matmul.c, the
  MLIR pipeline and harness, bench.c and loops.c, run.sh, programs/gpu/*.py, and
  programs/toyc/parity.py. None found.

## Problems found and fixed

### Wrong statements about the records or the model

- mlir, stage 12 (EN, RU): the page said each of the eight outer products is "a broadcast of one
  element of A and two FMAs". The recorded assembly does eight broadcasts and 16 FMAs per outer
  product, with one row of B in two zmm registers. Rewritten.
- fusion, recorded section (EN, RU): the page said "at the smallest shape the gain is larger than
  the bytes say". The record shows ×1.69 and ×1.49, against ×6.0 and ×4.0 from the bytes. Now it
  says the gain is smaller, because the compiled call's fixed cost per call dominates, as the
  torch.softmax control row also shows.
- gpu (EN, RU): "near the card's fp32 peak" was said of both kernels. It holds only for cuBLAS;
  the values are computed from the record.
- autotune (EN, RU, js):
  - "Two of the larger tiles do not compile" is now a count computed from the record. The text
    now says Triton raises OutOfResources when it loads the kernel, not when it compiles it; the
    gpu.js warning was corrected the same way.
  - "clang vectorises with the machine's widest vector instructions" was wrong: chapter 10's
    record shows only 256-bit vectors on the AVX-512 machine.
  - The cost-model features are now described as the code computes them.
  - One record excerpt pointed past the end of its file.
- attention (EN, RU): the page said "four intermediates of size S × S"; the toy fusion writes
  three.
- compilers (EN, RU): the overview caption said that whole compilers are "blue from stage 2 to 8".
  Stage 6 is partial for XLA, IREE and torch.compile.
- schedules (EN, RU, js): the explanation of why T = 8 is slow did not fit the record, where
  T = 16 is also slow. A computed span (T16/T32) now shows this, and the candidate causes are
  stated as ones the record cannot separate.
- polyhedral (EN, RU):
  - The cause given for the skewed-tiled speed-up ("a tile keeps a few rows in cache") is
    replaced by a hedged one: the latency chain along j.
  - Row dependences in the triangular solve are "up to N − 1", not "as long as N".
- matmul (EN, RU, js):
  - "the 2 MiB L2" is now read from the record's lscpu line. The chart caption's skipped versions
    and core count are now read from the record.
  - "hundreds of times faster" is now "hundreds to thousands of times (depending on the size)",
    since the record shows up to about 1500×.
- codegen (EN, RU): "the packing SLP does" in the 4×4 kernel is hedged. The only SLP remarks in
  the record concern the final stores.
- toyc-page.js (EN, RU): the live caption said the generated JS agrees with the interpreter to
  float32 rounding. It accumulates in a double, as the parity record's non-zero differences show.
  The RU "Все N из N" no longer says "all" whatever the count.
- toyc (EN, RU): "Chapter 2 records what two of them produce for the same layer" is now accurate.
  Chapter 2 records torch.fx and torch.export on a small MLP.
- capture (EN, RU): the think-it-through answer referred to the recorded run "below"; it is above.

### Technical statements

- fusion (EN, RU), compilers (EN, RU, js), gpu (EN, RU): Inductor fusing epilogues into its
  Triton matmul templates is now stated as documented behaviour (`epilogue_fusion`, on by
  default, used where a template rather than the library call computes the matmul). The pages
  add that the records do not show it: the max-autotune records time templates against the
  library and keep no kernel names. The record's mode, `max-autotune-no-cudagraphs`, is named.
- fusion (EN, RU), XLA:
  - "XLA calls this a reduction epilogue fusion" became "XLA's GPU reduction emitter evaluates
    such an epilogue on the reduced values before the store". No pass or flag of that name
    exists.
  - The fusion kinds now include custom.
  - Priority fusion ranks a producer by the predicted saving from fusing it into all its users.
- fusion (EN, RU), TVM: "out-elementwise-fusable" is now the paper's "complex-out-fusable", with
  the code name `kOutEWiseFusable`.
- gpu (EN, RU), XLA: XLA emits LLVM IR directly for many fusions and uses Triton for fusions with
  a matmul or a softmax, as described in its GPU architecture overview.
- attention (EN, RU): the XLA cuDNN attention rewriter was described as current. XLA removed it
  in 2025. The route today is JAX's explicit `jax.nn.dot_product_attention`.
- compilers.js (EN, RU):
  - max-autotune also replays CUDA graphs, which explains part of its recorded speed-up.
  - The jaxpr printer shows `jit[...]` ("pjit" in older JAX).
  - A TensorRT engine is built for one GPU model by default; a hardware-compatibility mode
    exists.
  - Epilogues reach matmul templates only when a template computes the matmul.
- capture (EN, RU): the recompile limit is `torch._dynamo.config.cache_size_limit`, 8 in
  PyTorch 2.6, renamed `recompile_limit` in 2.7.
- schedules (EN, RU): Halide refuses to parallelise a reduction variable that may race, unless
  the update is declared `atomic()` (Halide then checks that the operator is associative and
  commutative) or races are allowed with `allow_race_conditions()`.
- polyhedral (EN, RU): Polly runs in clang only when LLVM is built with it and `-mllvm -polly`
  is given.
- passes (EN, RU):
  - The Predict answer claimed the toy simplifier applies only exact rewrites. It also rewrites
    x + 0 to x, which changes −0.
  - x × 0 → 0 is now right "up to the sign of zero".
  - x × 1 quiets a signalling NaN, which LLVM disregards by default.
- toyc (EN, RU): "every production compiler parses this way" was false. GCC and Clang use
  recursive descent too, but parse binary operators with one loop over a precedence table.
- codegen.js, ISA table: SVE vector lengths are powers of two (non-power-of-two lengths were
  retired, Arm known issue C215). The SME ZA array is SVL/8 × SVL/8 bytes, not SVL × SVL bits.
- mlir.js: tensor, memref and vector are builtin types, not types of their dialects.
- shapes (EN, RU): the kernel-order dynamic program's table has 2¹¹ entries, of which only the
  sets closed under dependences are reached.
- demands.js: a GPU block may use about 227 KiB of shared memory, not 228 (228 KiB is per SM).
- glossary (EN, RU):
  - bf16 has an 8-bit exponent and 7 stored mantissa bits (8 bits of precision), not "8 bits of
    mantissa".
  - Softmax: the online rescaling trick computes both reductions in one pass. The old text
    implied it gives a one-pass softmax.
  - Skewing makes dependences non-negative so that the band can be tiled; a parallel wavefront
    also needs an interchange.
  - Progressive lowering is "a" design principle of MLIR, not "the".
- index (EN, RU): "Every claim about a real compiler is backed by its own output" now adds "or,
  where no run shows it, attributed to the documentation it comes from", which is what the pages
  do.

### Links

- capture, compilers and demands (RU): four links to the GPU course pointed at its English pages;
  they now use `/ru/`.

### Translation and terminology

- Broadcasting: the RU texts called it "широковещание" or "транслируется" (capture, passes,
  shapes, compilers). It is now "расширение форм (broadcasting)", as in the glossary.
- Batch: the RU texts used both "батч" and "пакет". They now use "пакет" throughout; the glossary
  entry is "Размер пакета (батча)" (capture page and script, attention, compilers.js, glossary).
- Front end: "Фронтенд" in workshop became "входная часть", as in capture and toyc.
- Compute at: the glossary term "Вычисление по месту" (which reads as "in place") became "Место
  вычисления", moved under М.
- Glossary terms now carry the variants the pages use: "Скашивание (скос)" and "Повторное
  вычисление (пересчёт)".
- Units: RU pages and scripts wrote "Гфлоп/с", "Тфлоп/с" and "ТФЛОП/с". They now use GFLOP/s and
  TFLOP/s, as the other chapters do (autotune, demands, fusion).
- Other terms: FMA is "слитое умножение-сложение" everywhere (matmul, mlir, codegen); lanes are
  "дорожки"; "кеш" became "кэш" (gpu, attention); "герой" became "главный рисунок" (gpu).
- Russian plural forms fixed in fusion.js, polyhedral.js and schedules.js.
- toyc RU: two button labels were in English in the HTML.
- Several mistranslations and style slips fixed: attention ("Больно всё", a misplaced comma),
  fusion, passes (a doubled "вроде"), toyc ("Входной блок").

## Open items (not fixed)

- `instructors.html` does not exist yet. The glossary, the exercises page and the landing page
  ("a page for instructors") refer to it.
- Exercises page (being written; read only):
  - ids, `data-right` and tags match between EN and RU.
  - Its statements agree with the facts verified above: no pipelining on sm_75 in Triton 3.2,
    the cache limit of 8, Halide `atomic()`, e4m3 max 448, LLVM's `nsz` for x + 0.0, TF32 from
    Ampere.
  - Exercise 11.3 attributes the slowest configuration to register spilling. The record reports
    64 registers per thread for those configurations, which the exercise does not explain.
- The scripts generate code samples (gpu.js: Triton, TensorIR, CUTLASS) and a codegen
  pseudo-assembly whose comments are in Russian on RU pages. Their source comments are English.
  Whether displayed code must have English comments is a course-wide decision left to the
  authors, as in the GPU course.
- Some figures in the prose are typed in, but they are program inputs, defaults or vendor
  figures, not measurements:
  - "PyTorch 2.6", the batch list 4, 8, 16, 7, 33, 8 and the thread count 8 could be read from
    the records' meta lines;
  - the model constants "about 88 flops per byte", "136 of 256 blocks" and "the card's 11 GB"
    are tagged model or "about".
- No record shows an epilogue fused into a Triton matmul template. A max-autotune run of
  mm_bias_gelu that keeps kernel names would show it, and then the pages could say "recorded"
  instead of citing the configuration.
- mlir (#from-toyc, #bufferize): the page says the toyc-to-linalg presets and the four
  bufferisation outputs were checked with mlir-opt. No record backs this.
- Models that are labelled as models but simplify:
  - matmul.js assumes 2 loads per cycle (Golden Cove does 3 at 256 bits).
  - The dot summation box in codegen.js rounds each product, whereas the fast-math build uses FMA.
- compilers, comparison table: ONNX Runtime is given "Autotuning: no". ORT has TunableOp for
  ROCm and CUDA. Not verified, left.
- workshop reveal: "XLA's multi-output fusion … does that kind of thing" (one-kernel layer norm).
  It is hedged, and only the Inductor half is recorded.
- schedules: the chart shows the tiled64_vec rows (vector widths 1 to 16), but the prose does not
  discuss them.
- The landing page refers to "the earlier single-page drafts of this series", which the site
  does not link.
- programs/gpu/recompiles.py says "Chapter 13" in its docstring, but chapter 2 quotes the record
  as well.
- Container paths (`/w/programs/...`, `/tmp/...`) appear in the GPU records. GPU.md explains
  them; they are not host paths.
- The landing-page and chapter Predicts were not reordered, but no letter dominates (a 5, b 7,
  c 7, d 1).
