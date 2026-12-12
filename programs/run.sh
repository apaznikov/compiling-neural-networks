#!/bin/sh
# Record one run of every CPU program into runs/$RUN_DATE/. Run from the programs/ directory.
#
#   RUN_DATE=2026-12-12 LLVM_BIN=/path/to/llvm-build/bin ./run.sh
#
# RUN_DATE   required: the directory name under runs/
# LLVM_BIN   required: the bin/ of an LLVM build with MLIR (mlir-opt, mlir-translate,
#            mlir-runner, llc); its ../lib must hold the MLIR runner utility libraries
# CC         the C compiler for the benchmarks (default clang)
# CPUS       the processors the benchmarks are pinned to (default 32-39); check that they are
#            idle first: their load is recorded in cpu_idle_before.txt
# CPU1       the processor of the single-threaded benchmarks (default: the first of CPUS)
# THREADS    the OpenMP thread count of 08-matmul (default 8, one per processor of CPUS)
#
# Every binary's standard output is the record <dir>_<binary>.tsv; its standard error and
# exit status go to the matching .err. Text records (IR, assembly, remarks) are written as
# they come from the tools. Nothing is built in parallel.
set -u
: "${RUN_DATE:?set RUN_DATE}"
: "${LLVM_BIN:?set LLVM_BIN to the bin directory of an LLVM build with MLIR}"
CC=${CC:-clang}
CPUS=${CPUS:-32-39}
CPU1=${CPU1:-${CPUS%%[-,]*}}
THREADS=${THREADS:-8}
here=$(pwd)
out=$here/../runs/$RUN_DATE
bin=$here/bin
mkdir -p "$out" "$bin"
LC_ALL=C; export LC_ALL

# run NAME CMD...: stdout to NAME.tsv, stderr and the exit status to NAME.err
run() {
  name=$1; shift
  echo "== $name"
  "$@" > "$out/$name.tsv" 2> "$out/$name.err"; echo "exit $?" >> "$out/$name.err"
}

# ---- the machine and the tools ----
lscpu > "$out/lscpu.txt"
{ echo "$ $CC --version"; $CC --version | head -n 2; echo "$ node --version"; node --version
  echo "$ python3 --version"; python3 --version; python3 -c 'import numpy; print("numpy", numpy.__version__)'
  echo "$ mlir-opt --version"; "$LLVM_BIN/mlir-opt" --version
  rev=$(sed -n 's/^#define LLVM_REVISION R"(\(.*\))"$/\1/p' "$LLVM_BIN/../include/llvm/Support/VCSRevision.h" 2>/dev/null)
  echo "LLVM revision (VCSRevision.h of the build): ${rev:-unknown}"; } > "$out/tools.txt" 2>&1
{ echo "benchmark processors: $CPUS (single-threaded: $CPU1), OpenMP threads: $THREADS"
  echo "$ mpstat -P $CPUS 1 3"; mpstat -P "$CPUS" 1 3 | sed -n '/Average/,$p'; } > "$out/cpu_idle_before.txt" 2>&1

# ---- toyc: the Python twin against site-src/js/toyc.js ----
run toyc_parity env WORK="$bin/toyc-parity" CLANG="$CC" BENCH_CPU="$CPU1" python3 toyc/parity.py

# ---- 06: one blur, several schedules ----
$CC -O3 -march=native -ffp-contract=off -o "$bin/blur" 06-schedules/blur.c -lm
run 06-schedules_blur taskset -c "$CPU1" "$bin/blur"

# ---- 07: legal and illegal orders of a stencil ----
$CC -O3 -march=native -ffp-contract=off -o "$bin/skew" 07-polyhedral/skew.c -lm
run 07-polyhedral_skew taskset -c "$CPU1" "$bin/skew"

# ---- 08: matmul, from three loops to a packed micro-kernel on $THREADS cores ----
$CC -O3 -march=native -fopenmp -o "$bin/matmul" 08-matmul/matmul.c -lm
run 08-matmul_matmul env OMP_NUM_THREADS="$THREADS" OMP_PLACES=cores OMP_PROC_BIND=close \
  taskset -c "$CPUS" "$bin/matmul"

# ---- 09: MLIR, progressive lowering of relu(A·B + b) ----
rev=$(sed -n 's/^#define LLVM_REVISION R"(\(.*\))"$/\1/p' "$LLVM_BIN/../include/llvm/Support/VCSRevision.h" 2>/dev/null)
run 09-mlir_pipeline env LLVM_REVISION="${rev:-unknown}" MLIR_BIN="$LLVM_BIN" MLIR_LIB="$LLVM_BIN/../lib" \
  BENCH_CPU="$CPU1" python3 09-mlir/pipeline.py "$out"

# ---- 10: code generation of small loops ----
cd 10-codegen
build() {  # build NAME FLAGS...: loops.c and bench.c with the same flags, into bin/bench_NAME
  b=$1; shift
  $CC "$@" -c -o "$bin/loops_$b.o" loops.c
  $CC "$@" -DBUILD="\"$b\"" -DFLAGS="\"$*\"" -o "$bin/bench_$b" bench.c "$bin/loops_$b.o"
}
build scalar -O3 -march=native -fno-vectorize -fno-slp-vectorize
build sse2 -O3
build native -O3 -march=native
build fastmath -O3 -march=native -ffast-math
for b in scalar sse2 native fastmath; do run "10-codegen_bench_$b" taskset -c "$CPU1" "$bin/bench_$b"; done
R='-Rpass=loop-vectorize|slp-vectorizer -Rpass-missed=loop-vectorize|slp-vectorizer -Rpass-analysis=loop-vectorize'
{ echo "# $CC -O3 -march=native -S loops.c $R"; $CC -O3 -march=native -S -o "$bin/loops_native.s" loops.c \
    -Rpass='loop-vectorize|slp-vectorizer' -Rpass-missed='loop-vectorize|slp-vectorizer' -Rpass-analysis=loop-vectorize 2>&1; } \
  > "$out/10-codegen_remarks.txt"
{ echo "# $CC -O3 -march=native -ffast-math -S loops.c $R"; $CC -O3 -march=native -ffast-math -S -o "$bin/loops_fastmath.s" loops.c \
    -Rpass='loop-vectorize|slp-vectorizer' -Rpass-missed='loop-vectorize|slp-vectorizer' -Rpass-analysis=loop-vectorize 2>&1; } \
  > "$out/10-codegen_remarks_fastmath.txt"
$CC -O3 -S -o "$bin/loops_sse2.s" loops.c
for f in saxpy dot ukr4x4 recurrence; do
  python3 excerpt.py "$bin/loops_native.s" $f "$CC -O3 -march=native, function $f of loops.c" > "$out/10-codegen_$f.s"
done
python3 excerpt.py "$bin/loops_fastmath.s" dot "$CC -O3 -march=native -ffast-math, function dot of loops.c" > "$out/10-codegen_dot_fastmath.s"
python3 excerpt.py "$bin/loops_sse2.s" saxpy "$CC -O3 (x86-64 baseline: SSE2), function saxpy of loops.c" > "$out/10-codegen_saxpy_sse2.s"
cd "$here"

cd "$out" && sha256sum *.tsv *.err *.txt *.mlir *.ll *.s 2>/dev/null > SHA256SUMS
