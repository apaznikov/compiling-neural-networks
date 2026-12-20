#!/usr/bin/env python3
"""Check that the Python twin (toyc.py) and the page's compiler (site-src/js/toyc.js) agree.

For every program in examples/ (and the reproducers in repro/) it compares, between the
two implementations: the SSA text and the log after each pass, kernel counts, the cost
model, the buffer plan, the emitted C, the sampled inputs, and the interpreter outputs.
It then compiles the C that toyc emits with clang -O2, runs it on the same inputs and
compares with the interpreter. A few malformed programs check that both parsers report
the same error. The programs in grad/ go through the same comparisons as joint graphs: grad(program)
and then the passes (their first stage is named grad and holds grad's log); so does grad of every
example and reproducer, under the name grad(<name>). All their gradients are also checked against
central finite differences of the loss, computed in float64 by an evaluator in this file with its own
arithmetic, on the graph that toyc's parser builds (table grad_check). The record is TSV on standard output (see programs/README.md);
its meta lines carry the sha256 of toyc.js and toyc.py, so a record can be told from one made with
other sources.

The exit status is 1 when anything disagrees: a pass's text or log, kernel counts, the cost, the plan or the C
(any *_equal of 0), inputs that are not identical, an outputs or c_run status other than "ok" (python_vs_js must
be bit-identical), a parse error reported differently, or a grad_check status other than "ok". grad of an example
or reproducer that uses an operation without a grad rule is skipped, with a row in table grad_skipped, when both twins
report the same missing rule; if only one twin has the rule, or they name different operations, that is a
disagreement. The programs of grad/ are never skipped. The same verdict can be read back from a record:

  python3 programs/toyc/parity.py --check-tsv runs/<date>/toyc_parity.tsv [--require-current]

prints every disagreement in the record and exits 1 if there is one; with --require-current it also exits 2 when
the record's hashes are missing or differ from the current toyc.js and toyc.py.

Environment: CLANG (default clang), BENCH_CPU (a CPU to pin the C runs to with taskset),
WORK (a scratch directory, default a temporary one).
"""
import hashlib
import json
import os
import pathlib
import platform
import subprocess
import sys
import tempfile

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
TOYC_JS = HERE.parent.parent / 'site-src' / 'js' / 'toyc.js'
TOYC_PY = HERE / 'toyc.py'
sys.path.insert(0, str(HERE))
import toyc  # noqa: E402


def sha256(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

CLANG = os.environ.get('CLANG', 'clang')
CPU = os.environ.get('BENCH_CPU')
WORK = None  # set in main(): a record read back with --check-tsv needs no scratch directory

BAD = {
    'undefined_name': 'input x[4, 4]\ny = relu(z)\n',
    'inner_mismatch': 'input x[4, 3]\nparam W[4, 4]\ny = x @ W\n',
    'no_broadcast': 'input x[4, 3]\ninput z[4, 2]\ny = x + z\n',
    'bad_dimension': 'input x[4, 0]\n',
    'ends_early': 'input x[4, 4]\ny = x +\n',
    'axis_range': 'input x[4, 4]\ny = sum(x, axis=2)\n',
    'unknown_function': 'input x[4, 4]\ny = cosh(x)\n',
    'trailing_token': 'input x[4, 4]\ny = relu(x) x\n',
    'defined_twice': 'input x[4, 4]\nparam x[4]\n',
}


def js(*args):
    r = subprocess.run(['node', str(HERE / 'run_js.js'), *args], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr.strip().splitlines()[-1] if r.stderr.strip() else 'node failed')
    return json.loads(r.stdout)


def f32(d):
    return {k: np.asarray(v, dtype=np.float32) for k, v in d.items()}


def diff(a, b):
    """(max abs difference, fraction of elements that are bit-identical) between result sets."""
    if set(a) != set(b):
        return float('nan'), 0.0
    m, same, tot = 0.0, 0, 0
    for k in a:
        x, y = a[k].astype(np.float32), b[k].astype(np.float32)
        d = np.abs(x.astype(np.float64) - y.astype(np.float64))
        m = max(m, float(np.max(d)) if d.size else 0.0)
        same += int(np.sum(x.view(np.uint32) == y.view(np.uint32)))
        tot += x.size
    return m, same / max(tot, 1)


HARNESS = r'''
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "model.c"
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static int cmp(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
int main(int argc, char **argv) {
  FILE *f = fopen(argv[1], "rb");
%(alloc)s
  fclose(f);
  model(%(call)s);
  FILE *o = fopen(argv[2], "wb");
%(write)s
  fclose(o);
  double t[%(reps)d];
  for (int r = 0; r < %(reps)d; r++) { double t0 = now(); model(%(call)s); t[r] = now() - t0; }
  qsort(t, %(reps)d, sizeof(double), cmp);
  printf("%%.6f\n", t[%(reps)d / 2] * 1e3);
  return 0;
}
'''


def run_c(g, inputs, tag):
    """Compile the C toyc emits for graph g, run it on inputs; returns (outputs, median ms)."""
    src = toyc.codegen_c(g)
    gp, ins, tmp = toyc.c_signature(g)
    d = WORK / tag
    d.mkdir(parents=True, exist_ok=True)
    (d / 'model.c').write_text(src + '\n')
    alloc, call, write = [], [], []
    for n in ins:
        m = toyc.size(n['shape'])
        alloc.append(f"  float *in{n['id']} = malloc({m} * 4); if (fread(in{n['id']}, 4, {m}, f) != {m}) return 2;")
        call.append(f"in{n['id']}")
    for o in gp['outputs'] + tmp:
        m = toyc.size(gp['nodes'][o]['shape'])
        alloc.append(f"  float *b{o} = calloc({m}, 4);")
        call.append(f'b{o}')
    for o in gp['outputs']:
        write.append(f"  fwrite(b{o}, 4, {toyc.size(gp['nodes'][o]['shape'])}, o);")
    (d / 'main.c').write_text(HARNESS % {'alloc': '\n'.join(alloc), 'call': ', '.join(call), 'write': '\n'.join(write), 'reps': 21})
    with open(d / 'in.bin', 'wb') as fh:
        for n in ins:
            fh.write(inputs[n['name']].astype(np.float32).tobytes())
    subprocess.run([CLANG, '-O2', '-std=c11', '-o', str(d / 'model'), str(d / 'main.c'), '-lm'], check=True,
                   capture_output=True, text=True)
    cmd = ([] if not CPU else ['taskset', '-c', CPU]) + [str(d / 'model'), str(d / 'in.bin'), str(d / 'out.bin')]
    r = subprocess.run(cmd, check=True, capture_output=True, text=True)
    raw = np.fromfile(d / 'out.bin', dtype=np.float32)
    outs, pos = {}, 0
    for o in gp['outputs']:
        m = toyc.size(gp['nodes'][o]['shape'])
        outs[toyc.label(gp, o)] = raw[pos:pos + m]
        pos += m
    return outs, float(r.stdout.strip())


def run64(g, inputs):
    """The forward graph of a source program in float64, written apart from toyc.run (numpy with keepdims):
    the reference for the finite-difference check of grad."""
    val = []
    for n in g['nodes']:
        op, A = n['op'], [val[a] for a in n['args']]
        if op in ('input', 'param'):
            v = np.asarray(inputs[n['name']], np.float64).reshape(n['shape'])
        elif op == 'const':
            v = np.float64(n['value'])
        elif op in ('add', 'sub', 'mul', 'div'):
            v = {'add': np.add, 'sub': np.subtract, 'mul': np.multiply, 'div': np.divide}[op](A[0], A[1])
        elif op == 'matmul':
            v = A[0] @ A[1]
        elif op == 'transpose':
            v = A[0].T
        elif op in ('sum', 'max', 'mean'):
            v = {'sum': np.sum, 'max': np.max, 'mean': np.mean}[op](A[0], axis=n['axis'], keepdims=True)
        elif op == 'softmax':
            e = np.exp(A[0] - np.max(A[0], axis=n['axis'], keepdims=True))
            v = e / np.sum(e, axis=n['axis'], keepdims=True)
        else:
            x = A[0]
            c = 0.7978845608
            v = {'neg': lambda: -x, 'relu': lambda: np.maximum(x, 0), 'exp': lambda: np.exp(x), 'log': lambda: np.log(x),
                 'tanh': lambda: np.tanh(x), 'sigmoid': lambda: 1 / (1 + np.exp(-x)), 'sqrt': lambda: np.sqrt(x),
                 'gelu': lambda: 0.5 * x * (1 + np.tanh(c * (x + 0.044715 * x ** 3)))}[op]()
        val.append(v)
    return val


GRAD_EPS = 1e-5
GRAD_TOL = 1e-3
GRAD_FLOOR = 1e-6  # times sqrt(elements): float32 noise of a gradient that is 0 in exact arithmetic


def grad_check(name, src, joint, inputs, res):
    """For each differentiated leaf: the derivative of the loss (sum of the first output) along a seeded random
    direction v, by central differences in float64, against sum(gradient * v) from the toyc run of the joint graph."""
    fwd = toyc.compile(src)
    nf = len(toyc.grad(fwd)[0]['outputs']) - len(fwd['outputs'])
    rows = []
    for j, o in enumerate(joint['outputs'][len(fwd['outputs']):]):
        lab = toyc.label(joint, o)
        leaf = lab[1:] if lab.startswith('d') and lab[1:] in inputs else None
        if leaf is None:
            rows.append([name, lab, 0, 'nan', 'nan', 'nan', 'WRONG: no leaf for this gradient'])
            continue
        v = np.random.default_rng(100 + j).standard_normal(inputs[leaf].size)

        def loss(sign):
            x = {k: np.asarray(a, np.float64) for k, a in inputs.items()}
            x[leaf] = x[leaf] + sign * GRAD_EPS * v
            return float(np.sum(run64(fwd, x)[fwd['outputs'][0]]))
        fd = (loss(1) - loss(-1)) / (2 * GRAD_EPS)
        an = float(np.dot(res[lab].astype(np.float64), v))
        rel = abs(fd - an) / max(abs(fd), abs(an), 1e-30)
        # relative, with a floor for a loss that does not depend on the leaf (the sum of a softmax's outputs)
        ok = abs(fd - an) <= GRAD_TOL * max(abs(fd), abs(an)) + GRAD_FLOOR * inputs[leaf].size ** 0.5
        rows.append([name, lab, inputs[leaf].size, f'{fd:.6e}', f'{an:.6e}', f'{rel:.2e}', 'ok' if ok else 'WRONG'])
    assert nf == len(rows)
    return rows


def strip_plan(p):
    return {'assign': {str(k): v for k, v in p['assign'].items()}, 'buffers': p['buffers'], 'naive': p['naive'],
            'planned': p['planned'], 'log': p['log']}


def verdict(tables, grad=False):
    """Every disagreement in the tables (lists of row dicts, as in the record), as readable lines; with grad, the
    grad_check table is required too."""
    bad = []
    for r in tables.get('passes', []):
        for k in ('text_equal', 'log_equal'):
            if str(r[k]) != '1':
                bad.append(f"passes {r['example']}/{r['stage']}: {k} = {r[k]}")
    for r in tables.get('compile', []):
        for k in ('kernels_equal', 'cost_equal', 'plan_equal', 'c_equal'):
            if str(r[k]) != '1':
                bad.append(f"compile {r['example']}: {k} = {r[k]}")
    for r in tables.get('outputs', []):
        if str(r['inputs_identical']) != '1' or r['status'] != 'ok' or (r['compare'] == 'python_vs_js' and float(r['bit_identical']) != 1.0):
            bad.append(f"outputs {r['example']}/{r['graph']} {r['compare']}: inputs_identical {r['inputs_identical']}, "
                       f"bit_identical {r['bit_identical']}, status {r['status']}")
    for r in tables.get('c_run', []):
        if r['status'] != 'ok':
            bad.append(f"c_run {r['example']}/{r['variant']}: status {r['status']}")
    for r in tables.get('errors', []):
        if str(r['equal']) != '1':
            bad.append(f"errors {r['case']}: the two parsers report different messages")
    for r in tables.get('grad_skipped', []):
        if str(r['equal']) != '1':
            bad.append(f"grad_skipped {r['example']}: the twins disagree on a missing grad rule ({r['js_message'] or 'none'} / {r['py_message'] or 'none'})")
    for r in tables.get('grad_check', []):
        if r['status'] != 'ok':
            bad.append(f"grad_check {r['example']}/{r['gradient']}: rel_err {r['rel_err']}, status {r['status']}")
    for t in ('passes', 'compile', 'outputs', 'c_run', 'errors') + (('grad_check',) if grad else ()):
        if not tables.get(t):
            bad.append(f'table {t} is missing or empty')
    return bad


def read_tsv(path):
    """(meta, tables) of a parity record: '# key<TAB>value' lines, then 'table<TAB>name', a header and rows."""
    meta, tables, cur, head = {}, {}, None, None
    for line in pathlib.Path(path).read_text().splitlines():
        if line.startswith('# '):
            k, _, v = line[2:].partition('\t')
            meta[k] = v
        elif line.startswith('table\t'):
            cur, head = tables.setdefault(line.split('\t', 1)[1], []), None
        elif cur is not None and head is None:
            head = line.split('\t')
        elif cur is not None and line:
            cur.append(dict(zip(head, line.split('\t'))))
    return meta, tables


def check_tsv(path, require_current):
    meta, tables = read_tsv(path)
    bad = verdict(tables, grad='grad_check' in meta)
    for b in bad:
        print('disagrees: ' + b)
    want = {'toyc_js_sha256': sha256(TOYC_JS), 'toyc_py_sha256': sha256(TOYC_PY)}
    stale = [k for k, v in want.items() if meta.get(k) != v]
    print('sources: ' + ('current' if not stale else
                         'not recorded (a record older than its hashes)' if all(k not in meta for k in stale) else
                         'changed since the record: ' + ', '.join(stale)))
    print(f'{path}: ' + (f'{len(bad)} disagreement(s)' if bad else 'every comparison agrees'))
    return 1 if bad else 2 if (stale and require_current) else 0


def main():
    global WORK
    WORK = pathlib.Path(os.environ.get('WORK') or tempfile.mkdtemp(prefix='toyc-parity-'))
    WORK.mkdir(parents=True, exist_ok=True)
    clang_v = subprocess.run([CLANG, '--version'], capture_output=True, text=True).stdout.splitlines()[0]
    node_v = subprocess.run(['node', '--version'], capture_output=True, text=True).stdout.strip()
    print(f'# python\t{platform.python_version()}')
    print(f'# numpy\t{np.__version__}')
    print(f'# node\t{node_v}')
    print(f'# clang\t{clang_v}')
    print('# c_flags\t-O2 -std=c11 (no -march: no FMA contraction, so float sums keep the interpreter order)')
    print(f'# bench_cpu\t{CPU or "unpinned"}')
    print('# seed\t1 (toyc sample(), the LCG of toyc.js)')
    print(f'# toyc_js_sha256\t{sha256(TOYC_JS)}')
    print(f'# toyc_py_sha256\t{sha256(TOYC_PY)}')
    print(f'# grad_check\tcentral differences of the loss in float64, eps {GRAD_EPS}, one seeded normal direction per '
          f'gradient, ok when |difference| <= {GRAD_TOL} x the larger value + {GRAD_FLOOR} x sqrt(elements)')

    base = sorted((HERE / 'examples').glob('*.toy')) + sorted((HERE / 'repro').glob('*.toy'))
    progs = ([(p, False) for p in base] + [(p, True) for p in sorted((HERE / 'grad').glob('*.toy'))]
             + [(p, True) for p in base])
    passes, comp, outs, crun, fails, gchk, gskip = [], [], [], [], [], [], []
    for p, is_grad in progs:
        name = p.stem if p.parent.name == 'examples' else p.parent.name + '/' + p.stem
        if is_grad and p.parent.name != 'grad':
            name = f'grad({name})'
        J = js('--grad', str(p)) if is_grad else js(str(p))
        if is_grad:
            try:
                g0, glog = toyc.grad(toyc.compile(p.read_text()))
                pe = None
            except ValueError as e:
                if not str(e).startswith('grad: no rule for '):
                    raise
                pe = str(e)
            je = J.get('grad_error')
            if je or pe:
                # an operation without a grad rule: skipped when both twins say so about the same operation
                skip = p.parent.name != 'grad' and je == pe
                gskip.append([name, (pe or je).split()[-1], je or '', pe or '', int(skip)])
                if skip:
                    print(f'{name}: skipped, no grad rule for {pe.split()[-1]}', file=sys.stderr)
                else:
                    fails.append(f'{name}/grad')
                continue
        else:
            g0 = toyc.compile(p.read_text())
        st = toyc.pipeline(g0)
        if is_grad:
            st[0] = dict(st[0], name='grad', log=glog)
        for s, sj in zip(st, J['stages']):
            te = toyc.to_text(s['g'], groups=True) == sj['text']
            le = s['log'] == sj['log']
            passes.append([name, s['name'], len(s['g']['nodes']), len(s['log']), int(te), int(le)])
            if not (te and le):
                fails.append(f'{name}/{s["name"]}')
        dec = next(s['g'] for s in st if s['name'] == 'decompose')
        last = st[-1]['g']
        cu, cf = toyc.cost(dec), toyc.cost(last)
        pl = toyc.plan(last)
        cost_eq = int(cu == J['cost_unfused'] and cf == J['cost_fused'])
        plan_eq = int(strip_plan(pl) == J['plan_fused'])
        c_eq = int(toyc.codegen_c(last) == J['c'])
        comp.append([name, J['kernels_unfused'], J['kernels_fused'], int(len(toyc.kernels(dec)) == J['kernels_unfused'] and len(toyc.kernels(last)) == J['kernels_fused']),
                     cf['flops'], cu['bytes'], cf['bytes'], cu['intermediate'], cf['intermediate'], pl['naive'], pl['planned'],
                     cost_eq, plan_eq, c_eq])
        inputs = toyc.sample(g0, 1)
        same_in = all(np.array_equal(inputs[k].view(np.uint32), np.asarray(v, np.float32).view(np.uint32)) for k, v in J['inputs'].items())
        ref = toyc.run(g0, inputs)

        def tol(r):
            # float32 compiled code against the interpreter: 1e-4 absolute; for the joint graphs, whose losses and
            # gradients reach thousands, 1e-4 of the largest magnitude when that is above 1
            return 1e-4 * max(1.0, max(float(np.max(np.abs(v))) for v in r.values())) if is_grad else 1e-4
        if is_grad:
            gchk += grad_check(name, p.read_text(), g0, inputs, ref)
        for graph, pyres, jsres in [('source', ref, J['run_source']), ('fused', toyc.run(last, inputs), J['run_fused'])]:
            m, frac = diff(pyres, f32(jsres))
            # the twin and the page's compiler must agree bit for bit, not within a tolerance
            outs.append([name, graph, 'python_vs_js', int(same_in), f'{m:.3e}', f'{frac:.6f}',
                         'ok' if same_in and frac == 1.0 else 'WRONG'])
        if '__error' in J['run_compiled']:
            outs.append([name, 'fused', 'js_compiled_vs_py_source', int(same_in), 'nan', '0', J['run_compiled']['__error']])
        else:
            m, frac = diff(ref, f32(J['run_compiled']))
            outs.append([name, 'fused', 'js_compiled_vs_py_source', int(same_in), f'{m:.3e}', f'{frac:.6f}', 'ok' if m < tol(ref) else 'WRONG'])
        # C emitted by toyc, unfused and fused, against the interpreter on the source graph
        for tag, g in [('unfused', dec), ('fused', last)]:
            try:
                res, ms = run_c(g, inputs, f"{name.replace('/', '_')}_{tag}")
                m, frac = diff(ref, res)
                status = 'ok' if m < tol(ref) else 'WRONG'
            except subprocess.CalledProcessError as e:
                m, frac, ms, status = float('nan'), 0.0, float('nan'), 'error: ' + (e.stderr or '').strip().splitlines()[0][:80]
            crun.append([name, tag, len(toyc.kernels(g if tag == 'fused' else toyc.unfused(g))), f'{m:.3e}', f'{frac:.6f}', f'{ms:.4f}', status])

    errs = []
    for tag, src in BAD.items():
        fp = WORK / f'bad_{tag}.toy'
        fp.write_text(src)
        je = js('--error', str(fp))['error']
        try:
            toyc.compile(src)
            pe = None
        except toyc.ParseError as e:
            pe = {'message': str(e), 'line': e.line}
        errs.append([tag, je['message'] if je else '', pe['message'] if pe else '', int(bool(je and pe and je['message'] == pe['message']))])

    print('table\tpasses')
    print('example\tstage\tnodes\tlog_lines\ttext_equal\tlog_equal')
    for r in passes:
        print('\t'.join(map(str, r)))
    print('table\tcompile')
    print('example\tkernels_unfused\tkernels_fused\tkernels_equal\tflops\tbytes_unfused\tbytes_fused\tintermediate_unfused\tintermediate_fused\tplan_naive\tplan_planned\tcost_equal\tplan_equal\tc_equal')
    for r in comp:
        print('\t'.join(map(str, r)))
    print('table\toutputs')
    print('example\tgraph\tcompare\tinputs_identical\tmax_abs_diff\tbit_identical\tstatus')
    for r in outs:
        print('\t'.join(map(str, r)))
    print('table\tc_run')
    print('example\tvariant\tkernels\tmax_abs_diff\tbit_identical\tms_median\tstatus')
    for r in crun:
        print('\t'.join(map(str, r)))
    print('table\terrors')
    print('case\tjs_message\tpy_message\tequal')
    for r in errs:
        print('\t'.join(map(str, r)))
    print('table\tgrad_check')
    print('example\tgradient\telements\tfinite_difference\tanalytic\trel_err\tstatus')
    for r in gchk:
        print('\t'.join(map(str, r)))
    if gskip:
        print('table\tgrad_skipped')
        print('example\top\tjs_message\tpy_message\tequal')
        for r in gskip:
            print('\t'.join(map(str, r)))
    names = ['passes', 'compile', 'outputs', 'c_run', 'errors', 'grad_check']
    heads = {'passes': 'example stage nodes log_lines text_equal log_equal',
             'compile': 'example kernels_unfused kernels_fused kernels_equal flops bytes_unfused bytes_fused intermediate_unfused intermediate_fused plan_naive plan_planned cost_equal plan_equal c_equal',
             'outputs': 'example graph compare inputs_identical max_abs_diff bit_identical status',
             'c_run': 'example variant kernels max_abs_diff bit_identical ms_median status',
             'errors': 'case js_message py_message equal',
             'grad_check': 'example gradient elements finite_difference analytic rel_err status'}
    rows = dict(zip(names, [passes, comp, outs, crun, errs, gchk]))
    tabs = {t: [dict(zip(heads[t].split(), map(str, r))) for r in rows[t]] for t in names}
    tabs['grad_skipped'] = [dict(zip('example op js_message py_message equal'.split(), map(str, r))) for r in gskip]
    bad = verdict(tabs, grad=True)
    for b in bad:
        print('disagrees: ' + b, file=sys.stderr)
    return 1 if bad or fails else 0


if __name__ == '__main__':
    if len(sys.argv) > 2 and sys.argv[1] == '--check-tsv':
        sys.exit(check_tsv(sys.argv[2], '--require-current' in sys.argv))
    sys.exit(main())
