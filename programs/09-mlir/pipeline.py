#!/usr/bin/env python3
"""Progressive lowering of relu(A·B + b) with mlir-opt, from linalg on tensors to LLVM IR
and x86 assembly, and a timed run of three lowerings with mlir-runner.

Every stage is one mlir-opt (or mlir-translate, llc) invocation on the previous stage's
output; the stage files hold the kernel alone (kernel.mlir), so each is a valid module.
For the runs, main.mlir (the harness) is appended to the kernel and the same passes are
applied to the whole program.

  python3 pipeline.py OUT_DIR      writes OUT_DIR/09-mlir_<stage>.{mlir,ll,s}, prints a TSV

Environment: MLIR_BIN (the directory with mlir-opt, mlir-translate, mlir-runner, llc),
MLIR_LIB (the directory with libmlir_runner_utils.so and libmlir_c_runner_utils.so),
BENCH_CPU (a CPU for taskset).
"""
import collections
import os
import pathlib
import re
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
BIN = pathlib.Path(os.environ.get('MLIR_BIN', '/usr/lib/llvm/bin'))
LIB = pathlib.Path(os.environ.get('MLIR_LIB', BIN.parent / 'lib'))
CPU = os.environ.get('BENCH_CPU')
OUT = pathlib.Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
WORK = OUT / '.mlir-work'
WORK.mkdir(exist_ok=True)

N, REPS = 256, 20
BUFFERIZE = ['--one-shot-bufferize=bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map',
             '--canonicalize', '--cse']
TO_LLVM = ['--convert-linalg-to-loops', '--convert-vector-to-scf', '--expand-strided-metadata', '--lower-affine',
           '--convert-scf-to-cf', '--convert-vector-to-llvm', '--finalize-memref-to-llvm',
           '--convert-math-to-llvm', '--convert-arith-to-llvm', '--convert-index-to-llvm', '--convert-cf-to-llvm',
           '--convert-func-to-llvm', '--reconcile-unrealized-casts', '--canonicalize', '--cse']


def schedule(name):
    return [f'--transform-preload-library=transform-library-paths={HERE / name}', '--transform-interpreter',
            '--canonicalize', '--cse']


def tool(name, args, inp):
    r = subprocess.run([str(BIN / name), *args], input=inp, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f'{name} {" ".join(args)}: {r.stderr.strip()[:2000]}')
    return r.stdout


def opt(text, passes):
    return tool('mlir-opt', passes, text)


# stage name, input stage, passes (None marks a non-mlir-opt step), path, suffix
STAGES = [
    ('01_linalg', None, [], 'both', 'mlir'),
    ('02_generic', '01_linalg', ['--linalg-generalize-named-ops'], 'view', 'mlir'),
    ('03_bufferized', '01_linalg', BUFFERIZE, 'naive', 'mlir'),
    ('04_loops', '03_bufferized', ['--convert-linalg-to-loops', '--canonicalize', '--cse'], 'naive', 'mlir'),
    ('04_affine', '03_bufferized', ['--convert-linalg-to-affine-loops', '--canonicalize', '--cse'], 'view', 'mlir'),
    ('05_tiled', '01_linalg', schedule('schedule_tile.mlir'), 'scheduled', 'mlir'),
    ('06_vectorized', '05_tiled', schedule('schedule_vectorize.mlir'), 'scheduled', 'mlir'),
    ('07_outerproduct', '06_vectorized', schedule('schedule_outerproduct.mlir'), 'scheduled', 'mlir'),
    ('08_vec_bufferized', '07_outerproduct', BUFFERIZE, 'scheduled', 'mlir'),
    ('09_hoisted', '08_vec_bufferized', schedule('schedule_hoist.mlir'), 'scheduled', 'mlir'),
    ('10_llvm_dialect', '09_hoisted', TO_LLVM, 'scheduled', 'mlir'),
    ('11_llvm_ir', '10_llvm_dialect', None, 'scheduled', 'll'),
    ('12_asm', '11_llvm_ir', None, 'scheduled', 's'),
]

# the programs that are run: (name, the stage passes applied in order)
RUNS = [
    ('naive_loops', ['03_bufferized', '04_loops', 'llvm']),
    ('tiled_vectorized', ['05_tiled', '06_vectorized', '07_outerproduct', '08_vec_bufferized', 'llvm']),
    ('tiled_vectorized_hoisted', ['05_tiled', '06_vectorized', '07_outerproduct', '08_vec_bufferized', '09_hoisted', 'llvm']),
]
DIALECTS = ['linalg', 'tensor', 'bufferization', 'memref', 'scf', 'affine', 'vector', 'arith', 'math', 'llvm']


def host_cpu():
    m = re.search(r'Host CPU:\s*(\S+)', tool('llc', ['--version'], ''))
    return m.group(1) if m else 'generic'


def op_stats(text):
    r = subprocess.run([str(BIN / 'mlir-opt'), '--allow-unregistered-dialect', '--print-op-stats', '-o', os.devnull],
                       input=text, capture_output=True, text=True)
    c = collections.Counter()
    for line in r.stderr.splitlines():
        m = re.match(r'\s*([\w.]+)\s*,\s*(\d+)', line)
        if m and m.group(1) not in ('builtin.module',):
            c[m.group(1)] += int(m.group(2))
    return c


def main():
    cpu = host_cpu()
    version = tool('mlir-opt', ['--version'], '').strip().splitlines()
    print(f"# mlir_opt_version\t{' '.join(l.strip() for l in version[1:3])}")
    print(f"# llvm_revision\t{os.environ.get('LLVM_REVISION', 'unknown')}")
    print(f'# llc_host_cpu\t{cpu}')
    print(f'# problem\trelu(A·B + b), A, B {N}x{N} float32, b {N}; {REPS} calls per timed run')
    print(f'# runner\tmlir-runner -O3 -e main -entry-point-result=void, pinned to CPU {CPU or "none"}')
    print(f"# bufferize\t{' '.join(BUFFERIZE)}")
    print(f"# to_llvm\t{' '.join(TO_LLVM)}")

    kernel = (HERE / 'kernel.mlir').read_text()
    ir = {}
    rows = []
    for name, src, passes, path, suf in STAGES:
        if src is None:
            text = opt(kernel, [])
            cmd = 'mlir-opt'
        elif name == '11_llvm_ir':
            text = tool('mlir-translate', ['--mlir-to-llvmir'], ir[src])
            cmd = 'mlir-translate --mlir-to-llvmir'
        elif name == '12_asm':
            text = tool('llc', ['-O3', f'-mcpu={cpu}'], ir[src])
            cmd = f'llc -O3 -mcpu={cpu}'
        else:
            text = opt(ir[src], passes)
            cmd = 'mlir-opt ' + ' '.join(p.replace(str(HERE) + '/', '') for p in passes)
        ir[name] = text
        (OUT / f'09-mlir_{name}.{suf}').write_text(text)
        lines = len(text.rstrip('\n').splitlines())
        if suf == 'mlir':
            c = op_stats(text)
            total = sum(c.values())
            per = [sum(v for k, v in c.items() if k.split('.')[0] == d) for d in DIALECTS]
        elif suf == 'll':
            body = [l for l in text.splitlines() if l.startswith('  ') and not l.strip().startswith(';')]
            total, per = len(body), [''] * len(DIALECTS)
        else:
            body = [l for l in text.splitlines() if re.match(r'\s+[a-z]', l) and not l.strip().startswith('.')]
            total, per = len(body), [''] * len(DIALECTS)
        rows.append([name, f'09-mlir_{name}.{suf}', path, src or 'kernel.mlir', cmd, lines, total, *per])

    # vector instructions in the kernel's assembly
    asm = ir['12_asm']
    fn = asm[asm.find('relu_mm:'):]
    fn = fn[:fn.find('.cfi_endproc')] if '.cfi_endproc' in fn else fn
    fma = collections.Counter(re.findall(r'\bvfmadd\w*\s+[^\n]*?%([xyz])mm', fn))

    print('table\tstages')
    print('stage\tfile\tpath\tinput\tcommand\tlines\tops\t' + '\t'.join(DIALECTS))
    for r in rows:
        print('\t'.join(map(str, r)))
    print('table\tasm')
    print('function\tinstructions\tfma_xmm\tfma_ymm\tfma_zmm')
    body = [l for l in fn.splitlines() if re.match(r'\s+[a-z]', l) and not l.strip().startswith('.')]
    print(f"relu_mm\t{len(body)}\t{fma['x']}\t{fma['y']}\t{fma['z']}")

    # runs: the same passes on kernel + harness
    expected = expected_checksum()
    program = kernel + '\n' + (HERE / 'main.mlir').read_text()
    passes_of = {name: passes for name, _, passes, _, _ in STAGES}
    print('table\truns')
    print('variant\treps\tseconds\tms_per_call\tgflops\tchecksum\texpected\trel_err\tstatus')
    for name, steps in RUNS:
        text = opt(program, [])
        for s in steps:
            text = opt(text, TO_LLVM if s == 'llvm' else passes_of[s])
        (WORK / f'{name}.mlir').write_text(text)
        cmd = ([] if not CPU else ['taskset', '-c', CPU]) + [
            str(BIN / 'mlir-runner'), '-O3', '-e', 'main', '-entry-point-result=void',
            f"-shared-libs={LIB / 'libmlir_runner_utils.so'},{LIB / 'libmlir_c_runner_utils.so'}", str(WORK / f'{name}.mlir')]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode:
            print(f'{name}\t{REPS}\t\t\t\t\t{expected:.6g}\t\terror: {r.stderr.strip().splitlines()[-1][:100]}')
            continue
        secs, chk = [float(x) for x in r.stdout.split()[:2]]
        rel = abs(chk - expected) / abs(expected)
        print(f'{name}\t{REPS}\t{secs:.6f}\t{secs / REPS * 1e3:.3f}\t{2 * N ** 3 * REPS / secs / 1e9:.2f}\t{chk:.6g}\t{expected:.6g}\t{rel:.2e}\t{"ok" if rel < 1e-4 else "WRONG"}')
    for p in WORK.iterdir():
        p.unlink()
    WORK.rmdir()


def expected_checksum():
    """The checksum in float64, from the formulas in main.mlir."""
    import numpy as np
    i = np.arange(N)[:, None]
    j = np.arange(N)[None, :]
    A = ((i * 1 + j * 2) % 7) * 0.25 - 0.75
    B = ((i * 3 + j * 1) % 5) * 0.25 - 0.5
    b = (np.arange(N) % 3) * np.float32(0.1).astype(np.float64) - np.float32(0.1).astype(np.float64)
    return float(np.maximum(A @ B + b, 0).sum())


if __name__ == '__main__':
    main()
