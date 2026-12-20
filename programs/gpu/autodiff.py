"""Automatic differentiation as a graph transform (chapter 17): AOTAutograd's joint graph, its two partitions,
what each one saves for the backward pass, and the memory and time of a training step that saves or recomputes.

The block is a pre-norm MLP with a residual: layer_norm, linear (d to 4d), GELU, linear (4d to d), + x.

Parts (TSV on standard output, graphs into OUT):
- graphs: aot_function on one block at a small size (8 tokens, d 16), with a partition function that writes the
  joint graph (forward and backward in one graph, from AOTAutograd's tracing) and then calls default_partition
  (save every intermediate the backward reads) or min_cut_rematerialization_partition (the partitioner that
  torch.compile uses: it may recompute cheap operations in the backward instead of saving their results).
  Files: gpu_autodiff_joint.txt, gpu_autodiff_{default,mincut}_{fw,bw}.txt. Table saved: per partition, each value the
  backward receives from the forward, with its shape and bytes (a transpose of a parameter is a view: it has
  bytes here and no memory of its own); table recomputed: the operations of each backward graph that depend on
  no incoming gradient, so compute from saved values alone, counted by operator.
- step: 4 blocks, 4096 tokens, d 1024, d_ff 4096, fp32, one training step (forward, sum, backward) in five
  ways: eager PyTorch, aot_function with each partition (the graphs run op by op, so only what is saved
  differs), activation checkpointing of every block (torch.utils.checkpoint), and torch.compile. Bytes saved
  for the backward, measured twice: by saved-tensor hooks (each storage once, parameters left out) and by the
  allocator (memory allocated after the forward pass, before backward, above what was allocated before the
  step); peak memory above that start; time and kernels per step; and the largest relative difference of the
  gradients to eager.
- toyc: the gradients of toyc's grad (programs/toyc, the joint graph run by toyc's interpreter in float32)
  against torch.autograd on the same program evaluated in float64, for every program in programs/toyc/grad.

--compile-log: compile the small block with torch.compile and run one backward, nothing else; run it with
TORCH_LOGS="aot_joint_graph,aot_graphs" to record the graphs torch.compile's AOTAutograd produces.
--dry: see dryrun.py. Exits 3 if a gradient differs (above 1e-3 for the steps, 1e-4 for toyc).
"""
import pathlib
import sys

import dryrun
from dryrun import DEV, DRY
import torch
import torch.nn.functional as F
from functorch.compile import aot_function, default_partition, make_boxed_func, min_cut_rematerialization_partition

import common
from common import row, table

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'toyc'))
import toyc  # noqa: E402

FAIL = []


def check(ok, what):
    if not ok:
        FAIL.append(what)
        print(f'CHECK FAILED: {what}', file=sys.stderr)
    return 'ok' if ok else 'WRONG'


def block(x, ln_w, ln_b, w1, b1, w2, b2):
    h = F.layer_norm(x, (x.shape[-1],), ln_w, ln_b)
    a = F.gelu(h @ w1 + b1)
    return a @ w2 + b2 + x


def make_params(n, d, ff, gen):
    ps = []
    for _ in range(n):
        ps += [torch.ones(d, device=DEV), torch.zeros(d, device=DEV),
               torch.randn(d, ff, generator=gen, device=DEV) / d ** 0.5, torch.zeros(ff, device=DEV),
               torch.randn(ff, d, generator=gen, device=DEV) / ff ** 0.5, torch.zeros(d, device=DEV)]
    return [p.requires_grad_() for p in ps]


def model(x, *ps):
    for i in range(0, len(ps), 6):
        x = block(x, *ps[i:i + 6])
    return x


def nbytes(v):
    return v.numel() * v.element_size() if isinstance(v, torch.Tensor) else 0


# ---------- graphs ----------
def graphs():
    gen = torch.Generator(device=DEV).manual_seed(0)
    x = torch.randn(8, 16, generator=gen, device=DEV, requires_grad=True)
    ps = make_params(1, 16, 64, gen)
    table('saved', ['partition', 'value', 'shape', 'dtype', 'bytes', 'kind'])
    recomputed = {}
    for name, part in (('default', default_partition), ('mincut', min_cut_rematerialization_partition)):
        seen = {}

        def partition(joint, joint_inputs, part=part, **kw):
            if name == 'default':
                common.write('gpu_autodiff_joint.txt', joint.print_readable(print_output=False))
            return part(joint, joint_inputs, **kw)

        def fw(gm, ex):
            seen['fw'] = gm
            common.write(f'gpu_autodiff_{name}_fw.txt', gm.print_readable(print_output=False))
            return make_boxed_func(gm.forward)

        def bw(gm, ex):
            seen['bw'] = gm
            common.write(f'gpu_autodiff_{name}_bw.txt', gm.print_readable(print_output=False))
            return make_boxed_func(gm.forward)
        f = aot_function(block, fw_compiler=fw, bw_compiler=bw, partition_fn=partition)
        f(x, *ps).sum().backward()
        for n in seen['bw'].graph.nodes:
            if n.op == 'placeholder' and not n.name.startswith('tangents'):
                v = n.meta.get('val')
                row(name, n.name, 'x'.join(map(str, v.shape)) if hasattr(v, 'shape') else '-',
                    str(v.dtype).replace('torch.', '') if hasattr(v, 'dtype') else type(v).__name__, nbytes(v),
                    'input or parameter' if n.name.startswith('primals') else 'intermediate')
        # an operation of the backward graph that does not depend on a tangent (an incoming gradient) computes
        # from saved values alone: it recomputes something of the forward pass
        dep, rc = set(), {}
        for n in seen['bw'].graph.nodes:
            if (n.op == 'placeholder' and n.name.startswith('tangents')) or any(a in dep for a in n.all_input_nodes):
                dep.add(n)
            elif n.op == 'call_function':
                rc[str(n.target)] = rc.get(str(n.target), 0) + 1
        recomputed[name] = rc
    table('recomputed', ['partition', 'operator', 'count_in_backward'])
    for name, rc in recomputed.items():
        for op in sorted(rc):
            row(name, op, rc[op])


# ---------- one training step, five ways ----------
class Saved:
    """Bytes of the tensors autograd saves for the backward pass, each storage counted once; the parameters'
    storages are left out (they are kept whether or not autograd saves them)."""
    def __init__(self, params):
        self.ptrs = {}
        self.skip = {p.untyped_storage().data_ptr() for p in params}

    def pack(self, t):
        if isinstance(t, torch.Tensor):
            try:
                s = t.untyped_storage()
                if s.data_ptr() not in self.skip:
                    self.ptrs[s.data_ptr()] = s.nbytes()
            except Exception:  # noqa: BLE001 - a tensor without storage (fake, sparse) is not counted
                pass
        return t

    def total(self):
        return sum(self.ptrs.values())


def steps():
    n, T, d, ff = (2, 64, 32, 128) if DRY else (4, 4096, 1024, 4096)
    gen = torch.Generator(device=DEV).manual_seed(1)
    x = torch.randn(T, d, generator=gen, device=DEV)
    ps = make_params(n, d, ff, gen)
    pbytes = sum(nbytes(p) for p in ps)
    print(f'# step\t{n} blocks, {T} tokens, d {d}, d_ff {ff}, fp32; parameters {pbytes / 2 ** 20:.1f} MiB')

    def ckpt(x, *ps):
        from torch.utils.checkpoint import checkpoint
        for i in range(0, len(ps), 6):
            x = checkpoint(block, x, *ps[i:i + 6], use_reentrant=False)
        return x

    def nop(gm, ex):
        return make_boxed_func(gm.forward)
    arms = [('eager', model),
            ('aot_default', aot_function(model, fw_compiler=nop, bw_compiler=nop, partition_fn=default_partition)),
            ('aot_mincut', aot_function(model, fw_compiler=nop, bw_compiler=nop,
                                        partition_fn=min_cut_rematerialization_partition)),
            ('checkpoint', ckpt),
            ('compiled', torch.compile(model))]
    table('step', ['arm', 'saved_mib', 'held_after_forward_mib', 'peak_above_start_mib', 'time_ms', 'kernels',
                   'max_rel_diff', 'status'])
    ref = None
    for name, fn in arms:
        def step():
            for p in ps:
                p.grad = None
            fn(x, *ps).sum().backward()
        step()  # compile and warm up
        step()
        dryrun.sync()
        for p in ps:
            p.grad = None
        dryrun.empty_cache()
        start = dryrun.mem_allocated()
        dryrun.reset_peak()
        sv = Saved(ps)
        with torch.autograd.graph.saved_tensors_hooks(sv.pack, lambda t: t):
            out = fn(x, *ps).sum()
        dryrun.sync()
        held = dryrun.mem_allocated() - start
        out.backward()
        dryrun.sync()
        peak = dryrun.mem_peak() - start
        grads = [p.grad.detach().clone() for p in ps]
        if ref is None:
            ref = grads
        diff = max(((g - r).abs().max() / r.abs().max().clamp_min(1e-30)).item() for g, r in zip(grads, ref))
        t = dryrun.bench_us(step, warmup=3, reps=10)
        ks = None if DRY else common.cuda_kernels(step)
        row(name, round(sv.total() / 2 ** 20, 1), round(held / 2 ** 20, 1), round(peak / 2 ** 20, 1), t / 1e3,
            'NA' if ks is None else len(ks),
            diff, check(diff < 1e-3, f'step {name}: gradients differ from eager by {diff}'))


# ---------- toyc's grad against torch.autograd ----------
def torch_forward(g, vals):
    """The forward graph of a toyc source program in torch float64 (keepdims reductions as toyc)."""
    out = []
    for n in g['nodes']:
        op, A = n['op'], [out[a] for a in n['args']]
        if op in ('input', 'param'):
            v = vals[n['name']]
        elif op == 'const':
            v = torch.tensor(n['value'], dtype=torch.float64)
        elif op in ('add', 'sub', 'mul', 'div'):
            v = {'add': torch.add, 'sub': torch.sub, 'mul': torch.mul, 'div': torch.div}[op](A[0], A[1])
        elif op == 'matmul':
            v = A[0] @ A[1]
        elif op == 'transpose':
            v = A[0].T
        elif op == 'sum':
            v = A[0].sum(n['axis'], keepdim=True)
        elif op == 'mean':
            v = A[0].mean(n['axis'], keepdim=True)
        elif op == 'max':
            v = A[0].amax(n['axis'], keepdim=True)
        elif op == 'softmax':
            v = torch.softmax(A[0], n['axis'])
        elif op == 'gelu':
            x = A[0]
            v = 0.5 * x * (1 + torch.tanh(0.7978845608 * (x + 0.044715 * x ** 3)))
        else:
            v = {'neg': torch.neg, 'relu': torch.relu, 'exp': torch.exp, 'log': torch.log, 'tanh': torch.tanh,
                 'sigmoid': torch.sigmoid, 'sqrt': torch.sqrt}[op](A[0])
        out.append(v)
    return out


def toyc_check():
    table('toyc', ['program', 'gradient', 'elements', 'max_abs_diff', 'max_abs', 'rel_diff', 'status'])
    for p in sorted((HERE.parent / 'toyc' / 'grad').glob('*.toy')):
        src = p.read_text()
        fwd = toyc.compile(src)
        joint, _ = toyc.grad(fwd)
        inputs = toyc.sample(joint, 1)
        res = toyc.run(joint, inputs)
        vals = {n['name']: torch.tensor(inputs[n['name']], dtype=torch.float64).reshape(n['shape'])
                for n in fwd['nodes'] if n['op'] in ('input', 'param')}
        wrt = [n['name'] for n in fwd['nodes'] if n['op'] == 'param'] or \
              [n['name'] for n in fwd['nodes'] if n['op'] == 'input']
        for k in wrt:
            vals[k].requires_grad_()
        loss = torch_forward(fwd, vals)[fwd['outputs'][0]].sum()
        gs = torch.autograd.grad(loss, [vals[k] for k in wrt])
        for k, gt in zip(wrt, gs):
            lab = toyc.label(joint, joint['outputs'][len(fwd['outputs']) + wrt.index(k)])
            mine = torch.tensor(res[lab], dtype=torch.float64)
            err = (mine - gt.reshape(-1)).abs().max().item()
            mx = gt.abs().max().item()
            rel = err / max(mx, 1e-30)
            row(f'grad/{p.stem}', lab, gt.numel(), err, mx, rel, check(rel < 1e-4, f'toyc {p.stem} {lab}: {rel}'))


def compile_log():
    gen = torch.Generator(device=DEV).manual_seed(0)
    x = torch.randn(8, 16, generator=gen, device=DEV, requires_grad=True)
    ps = make_params(1, 16, 64, gen)
    torch.compile(block)(x, *ps).sum().backward()
    print('compiled the block and ran its backward once')


def main():
    if '--compile-log' in sys.argv:
        compile_log()
        return
    dryrun.meta()
    torch.manual_seed(0)
    graphs()
    toyc_check()
    steps()
    if FAIL:
        print(f'{len(FAIL)} check(s) failed', file=sys.stderr)
        sys.exit(3)


if __name__ == '__main__':
    main()
