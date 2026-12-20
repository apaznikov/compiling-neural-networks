"""Kernel-level timing and kernel names for chapter 18 (the supplementary run): what the per-call timings of
int4.py and serving.py's decode_attention measured, and what they left out.

Every timed operation is measured three ways, each repeated 5 times (median, min and max of the 5):
- wall: per call, as int4.py and serving.py did (common.bench_us: back-to-back calls between CUDA events, so a
  time is about the larger of the host's issue time and the GPU's time);
- graph: the same function captured 20 times in a row in a CUDA graph (5 times when a call's wall time is 500 us
  or more) and replayed 10 times; the time of the replays over the calls is the GPU time of one call without the
  host's work (Python, launches, allocations);
- prof: torch.profiler's device-side durations of every kernel, memset and copy of 10 calls, summed per call; the
  longest kernel is reported alone as the main kernel.
The functions timed are the ones of int4.py and serving.py, imported unchanged (allocations inside a captured
function come from the graph's own memory pool and are replayed as part of the graph).

Subcommands (one table each, TSV on standard output):
- int4: the four arms of int4.py at its three shapes and M = 1, 2, 4, 8, 16, 32, 64, 96, 128. Each Triton arm
  twice: its best of int4.py's tile configurations, now chosen by graph time, and one fixed configuration
  (BLOCK_M 16, BLOCK_N 64, BLOCK_K 64, SPLIT_K 4, valid for K = 4096 and 11008) at every M up to 16.
- attention: decode attention at every row of serving.py's decode_attention table (contiguous, paged16, paged64,
  sdpa_repeat).
- cublas: the names and device times of the kernels torch.matmul (cuBLAS) runs for x @ W in fp16 at the three
  shapes and M = 32, 64, 96, 128.
- compile: one training step of autodiff.py's 4-block MLP (4096 tokens, d 1024, fp32), eager and torch.compile:
  every kernel the profiler sees per step with its count and device time, and the graph breaks and graphs
  Dynamo reports.
- int4pack: torch's tinygemm int4 path split into its two calls, packing and matmul, each in its own process so
  that one call's CUDA error cannot affect the other.
Exits 3 if a result is wrong (the same thresholds as int4.py and serving.py). --dry: see dryrun.py (graph and prof
columns are NA there).
"""
import subprocess
import sys
import time

import dryrun
from dryrun import DEV, DRY
import torch
import triton

from common import row, table

FAIL = []
REPEATS = 2 if DRY else 5


def check(ok, what):
    if not ok:
        FAIL.append(what)
        print(f'CHECK FAILED: {what}', file=sys.stderr)
    return 'ok' if ok else 'WRONG'


def stats(vals):
    v = sorted(vals)
    return v[len(v) // 2], v[0], v[-1]


def graph_us(fn, calls=20, reps=10):
    """GPU time of one call of fn, from a CUDA graph of `calls` calls replayed `reps` times."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(calls):
            fn()
    g.replay()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(reps):
        g.replay()
    b.record()
    torch.cuda.synchronize()
    t = a.elapsed_time(b) * 1e3 / (reps * calls)
    del g
    return t


def prof(fn, calls=10):
    """(device time per call summed over every device event, main kernel name, its time per call, device events
    per call) from torch.profiler."""
    from torch.profiler import ProfilerActivity, profile
    fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        for _ in range(calls):
            fn()
        torch.cuda.synchronize()
    per = {}
    n = 0
    for e in p.events():
        if e.device_type == torch.autograd.DeviceType.CUDA:
            d = e.time_range.elapsed_us()
            per[e.name] = per.get(e.name, 0) + d
            n += 1
    if not per:
        raise RuntimeError('the profiler recorded no device events')
    main = max(per, key=per.get)
    return sum(per.values()) / calls, main, per[main] / calls, n / calls


def measure(fn):
    """wall, graph and prof, each REPEATS times: a dict of (median, min, max) and the prof details."""
    w = stats([dryrun.bench_us(fn, budget_s=0.1) for _ in range(REPEATS)])
    if DRY:
        return {'wall': w, 'graph': ('NA',) * 3, 'prof': ('NA',) * 3, 'main': 'NA', 'main_us': 'NA', 'events': 'NA'}
    try:
        # fewer calls per graph for long calls, which also bounds the graph's memory pool
        calls = 20 if w[0] < 500 else 5
        gr = stats([graph_us(fn, calls=calls) for _ in range(REPEATS)])
    except Exception as ex:  # noqa: BLE001 - recorded in the row
        gr = (f'error: {str(ex).splitlines()[0][:80]}', 'NA', 'NA')
    try:
        ps = [prof(fn) for _ in range(REPEATS)]
        pt = stats([p[0] for p in ps])
        main = ps[0][1]
        main_us = stats([p[2] for p in ps])[0]
        ev = ps[0][3]
    except Exception as ex:  # noqa: BLE001 - recorded in the row
        pt, main, main_us, ev = (f'error: {str(ex).splitlines()[0][:80]}', 'NA', 'NA'), 'NA', 'NA', 'NA'
    torch.cuda.empty_cache()
    return {'wall': w, 'graph': gr, 'prof': pt, 'main': main.replace('\t', ' ')[:120] if main != 'NA' else 'NA',
            'main_us': main_us, 'events': ev}


TIMECOLS = ['wall_us_med', 'wall_us_min', 'wall_us_max', 'graph_us_med', 'graph_us_min', 'graph_us_max',
            'prof_us_med', 'prof_us_min', 'prof_us_max', 'main_kernel', 'main_kernel_us', 'device_events_per_call']


def timecols(m):
    return [*m['wall'], *m['graph'], *m['prof'], m['main'], m['main_us'], m['events']]


def gbps(nbytes, t):
    return nbytes / t / 1e3 if isinstance(t, float) else 'NA'


# ---------- int4 ----------
def cmd_int4():
    import int4
    G = int4.GROUP
    print('# arms\tas int4.py; config_source autotuned = best of the grid by graph time (wall time in a dry run), '
          'fixed = BM=16 BN=64 BK=64 SPLIT_K=4 at every M up to 16')
    print('# bytes\tas int4.py; gb_per_s here uses the graph time')
    shapes = [(256, 128), (128, 256)] if DRY else [(4096, 4096), (4096, 11008), (11008, 4096)]
    ms = [1, 4, 16] if DRY else [1, 2, 4, 8, 16, 32, 64, 96, 128]
    grid = ([(32, 64, 1), (64, 128, 2)] if DRY else
            [(BN, BK, SK) for BN in (32, 64, 128) for BK in (64, 128) for SK in (1, 2, 4, 8)])
    fixed = (64, 64, 1) if DRY else (64, 64, 4)
    table('int4', ['K', 'N', 'M', 'arm', 'config', 'config_source', *TIMECOLS, 'mib_moved', 'gb_per_s',
                   'max_rel_err', 'status'])
    gen = torch.Generator(device=DEV).manual_seed(0)
    for K, N in shapes:
        w = (torch.randn(K, N, generator=gen, device=DEV) * 0.02).half()
        packed, scales, deq = int4.quantise(w)
        for M in ms:
            x = torch.randn(M, K, generator=gen, device=DEV).half()
            ref, ref16 = x.float() @ deq, x.float() @ w.float()
            xb, yb = 2 * M * K, 2 * M * N

            def emit(arm, cfg, src, fn, moved, against):
                out = fn()
                err = ((out.float() - against).abs().max() / against.abs().max()).item()
                m = measure(fn)
                row(K, N, M, arm, cfg, src, *timecols(m), round(moved / 2 ** 20, 2), gbps(moved, m['graph'][0]), err,
                    check(err < 1e-2, f'int4 {arm} {cfg} {K}x{N} M={M}: {err}'))
            emit('torch_fp16', 'cuBLAS', 'cuBLAS', lambda: x @ w, 2 * K * N + xb + yb, ref16)

            def deqmm():
                return x @ ((int4.packed_unpack(packed, K, N) - 8).half().view(K // G, G, N) * scales[:, None, :]).view(K, N)
            emit('torch_dequant_then_matmul', 'torch ops', 'torch ops', deqmm,
                 K * N // 2 + 2 * K * N // G + 4 * K * N + xb + yb, ref)
            BM = min(64, max(16, triton.next_power_of_2(M)))
            for arm, i4 in (('triton_fp16', False), ('triton_int4', True)):
                wt = packed if i4 else w

                def mk(BN, BK, SK, BM=BM, wt=wt, i4=i4):
                    return lambda: int4.wmm(x, wt, scales, N, i4, BM, BN, BK, SK)
                best = None
                for BN, BK, SK in grid:
                    if K % (BK * SK):
                        continue
                    fn = mk(BN, BK, SK)
                    try:
                        fn()
                        t = dryrun.bench_us(fn) if DRY else graph_us(fn)
                    except Exception as ex:  # noqa: BLE001 - a config Triton rejects is skipped
                        print(f'{arm} {BN}x{BK} split {SK}: {str(ex).splitlines()[0][:100]}', file=sys.stderr)
                        continue
                    if best is None or t < best[0]:
                        best = (t, BN, BK, SK)
                if best is None:  # no configuration could be timed by graph: say so in the row
                    raise RuntimeError(f'{arm} {K}x{N} M={M}: no configuration could be timed')
                runs = [('autotuned', best[1:])]
                if M <= 16:
                    runs.append(('fixed', fixed))
                for src, (BN, BK, SK) in runs:
                    emit(arm, f'BM={BM} BN={BN} BK={BK} SPLIT_K={SK}', src, mk(BN, BK, SK),
                         (K * N // 2 + 2 * K * N // G if i4 else 2 * K * N) + xb + (4 * M * N if SK > 1 else 0) + yb,
                         ref if i4 else ref16)
            del x
        del w, packed, scales, deq
        dryrun.empty_cache()


# ---------- decode attention ----------
def cmd_attention():
    import torch.nn.functional as F
    import serving
    H, D = (8, 32) if DRY else (32, 128)
    seqs = [64, 128] if DRY else [1024, 4096, 16384]
    batches = [1, 2] if DRY else [1, 8, 32]
    cap = 2 * 2 ** 30
    print('# rows\tas serving.py decode_attention (same layouts, sizes and skips); gb_per_s: K and V bytes over the '
          'graph time')
    table('attention', ['layout', 'kv_heads', 'batch', 'seq', *TIMECOLS, 'kv_mib', 'gb_per_s', 'max_abs_diff',
                        'status'])
    gen = torch.Generator(device=DEV).manual_seed(1)
    for kvh in ([2, 8] if DRY else [8, 32]):
        for B in batches:
            for L in seqs:
                kvb = 2 * B * kvh * L * D * 2
                mib = round(kvb / 2 ** 20, 1)
                if kvb > cap:
                    continue
                q = torch.randn(B, H, D, generator=gen, device=DEV, dtype=torch.float32).half()
                k = torch.randn(B, kvh, L, D, generator=gen, device=DEV, dtype=torch.float32).half()
                v = torch.randn(B, kvh, L, D, generator=gen, device=DEV, dtype=torch.float32).half()
                lens = torch.full((B,), L, dtype=torch.int32, device=DEV)
                ref = serving.ref_attention(q, k, v, lens)

                def paged(page):
                    nb = B * L // page
                    perm = torch.randperm(nb, generator=torch.Generator().manual_seed(page)).to(DEV)
                    kp = torch.empty(nb, kvh, page, D, device=DEV, dtype=torch.float16)
                    kp[perm] = k.view(B, kvh, L // page, page, D).permute(0, 2, 1, 3, 4).reshape(nb, kvh, page, D)
                    vp = torch.empty_like(kp)
                    vp[perm] = v.view(B, kvh, L // page, page, D).permute(0, 2, 1, 3, 4).reshape(nb, kvh, page, D)
                    bt = perm.view(B, L // page).to(torch.int32)
                    return lambda: serving.decode_attention(q, kp, vp, lens, L, paged=True, bt=bt, block_n=page)

                def sdpa():
                    g = H // kvh
                    return F.scaled_dot_product_attention(q.unsqueeze(2), k.repeat_interleave(g, 1),
                                                          v.repeat_interleave(g, 1)).squeeze(2)
                makers = [('contiguous', lambda: (lambda: serving.decode_attention(q, k, v, lens, L))),
                          ('paged16', lambda: paged(16)), ('paged64', lambda: paged(64))]
                if B * H * L * D * 2 * 2 <= 2 * cap:
                    makers.append(('sdpa_repeat', lambda: sdpa))
                for lay, make in makers:
                    fn = None
                    try:
                        fn = make()
                        err = (fn().float() - ref).abs().max().item()
                        m = measure(fn)
                        row(lay, kvh, B, L, *timecols(m), mib, gbps(kvb, m['graph'][0]), err,
                            check(err < 2e-2, f'attention {lay} {kvh} {B} {L}: {err}'))
                    except torch.OutOfMemoryError:
                        row(lay, kvh, B, L, *(['NA'] * len(TIMECOLS)), mib, 'NA', 'NA', 'OOM')
                    del fn
                    dryrun.empty_cache()
                del q, k, v, ref
                dryrun.empty_cache()


# ---------- cuBLAS kernel names ----------
def cmd_cublas():
    table('cublas', ['K', 'N', 'M', 'kernel', 'calls_per_matmul', 'kernel_us_per_matmul'])
    if DRY:
        row('NA', 'NA', 'NA', 'skipped (dry run)', 'NA', 'NA')
        return
    from torch.profiler import ProfilerActivity, profile
    gen = torch.Generator(device=DEV).manual_seed(0)
    for K, N in [(4096, 4096), (4096, 11008), (11008, 4096)]:
        w = (torch.randn(K, N, generator=gen, device=DEV) * 0.02).half()
        for M in (32, 64, 96, 128):
            x = torch.randn(M, K, generator=gen, device=DEV).half()
            for _ in range(5):
                x @ w
            torch.cuda.synchronize()
            n = 20
            with profile(activities=[ProfilerActivity.CUDA]) as p:
                for _ in range(n):
                    x @ w
                torch.cuda.synchronize()
            per, cnt = {}, {}
            for e in p.events():
                if e.device_type == torch.autograd.DeviceType.CUDA:
                    per[e.name] = per.get(e.name, 0) + e.time_range.elapsed_us()
                    cnt[e.name] = cnt.get(e.name, 0) + 1
            for name in sorted(per, key=per.get, reverse=True):
                row(K, N, M, name.replace('\t', ' '), cnt[name] / n, per[name] / n)


# ---------- torch.compile kernels and graph breaks ----------
def cmd_compile():
    import autodiff
    from torch._dynamo.utils import counters
    n, T, d, ff = (2, 64, 32, 128) if DRY else (4, 4096, 1024, 4096)
    gen = torch.Generator(device=DEV).manual_seed(1)
    x = torch.randn(T, d, generator=gen, device=DEV)
    ps = autodiff.make_params(n, d, ff, gen)
    print(f'# step\tas autodiff.py: {n} blocks, {T} tokens, d {d}, d_ff {ff}, fp32, forward + sum + backward')
    counters.clear()
    arms = [('eager', autodiff.model), ('compiled', torch.compile(autodiff.model))]
    table('kernels', ['arm', 'kernel', 'count_per_step', 'device_us_per_step'])
    for name, fn in arms:
        def step(fn=fn):
            for p in ps:
                p.grad = None
            fn(x, *ps).sum().backward()
        step()
        step()
        if DRY:
            row(name, 'skipped (dry run)', 'NA', 'NA')
            continue
        from torch.profiler import ProfilerActivity, profile
        torch.cuda.synchronize()
        k = 3
        with profile(activities=[ProfilerActivity.CUDA]) as p:
            for _ in range(k):
                step()
            torch.cuda.synchronize()
        per, cnt = {}, {}
        for e in p.events():
            if e.device_type == torch.autograd.DeviceType.CUDA:
                per[e.name] = per.get(e.name, 0) + e.time_range.elapsed_us()
                cnt[e.name] = cnt.get(e.name, 0) + 1
        for kn in sorted(per, key=per.get, reverse=True):
            row(name, kn.replace('\t', ' '), cnt[kn] / k, per[kn] / k)
    table('dynamo', ['counter', 'key', 'value'])
    breaks = counters.get('graph_break', {})
    if not breaks:
        row('graph_break', 'none', 0)
    for reason, c in breaks.items():
        row('graph_break', str(reason).replace('\t', ' ').replace('\n', ' ')[:200], c)
    for key, c in counters.get('stats', {}).items():
        row('stats', key, c)


# ---------- tinygemm int4, one call per process ----------
def int4pack_one(step):
    x = torch.randn(1, 4096, device=DEV, dtype=torch.bfloat16)
    sz = torch.ones(4096 // 128, 4096, 2, device=DEV, dtype=torch.bfloat16)
    if step == 'pack':
        wq = torch.randint(0, 16, (4096, 4096 // 2), device=DEV, dtype=torch.uint8)
        out = torch._convert_weight_to_int4pack(wq, 8)
        torch.cuda.synchronize()
        print(f'runs; packed shape {list(out.shape)} {str(out.dtype).replace("torch.", "")}')
    else:
        # the packed layout the CUDA kernel takes for n = k = 4096 and innerKTiles = 8, filled with zeros
        packed = torch.zeros(4096 // 8, 4096 // (8 * 16), 32, 8 // 2, device=DEV, dtype=torch.int32)
        y = torch._weight_int4pack_mm(x, packed, 128, sz)
        torch.cuda.synchronize()
        print(f'runs; output shape {list(y.shape)}')


def cmd_int4pack():
    table('int4pack', ['step', 'call', 'status'])
    calls = {'pack': 'torch._convert_weight_to_int4pack(uint8 4096 x 2048, innerKTiles=8)',
             'mm': 'torch._weight_int4pack_mm(bf16 1 x 4096, int32 zeros 512 x 32 x 32 x 4, group 128, bf16 scales)'}
    for step in ('pack', 'mm'):
        if DRY:
            row(step, calls[step], 'skipped (dry run)')
            continue
        r = subprocess.run([sys.executable, __file__, 'int4pack-one', step], capture_output=True, text=True)
        if r.returncode == 0:
            st = r.stdout.strip().splitlines()[-1]
        else:
            lines = [ln for ln in r.stderr.strip().splitlines() if ln.strip()]
            err = [ln for ln in lines if 'Error' in ln]
            st = 'error: ' + ((err[0] if err else lines[-1]) if lines else f'exit {r.returncode}')
        row(step, calls[step], st.replace('\t', ' ')[:200])


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ''
    if cmd == 'int4pack-one':
        int4pack_one(sys.argv[2])
        return
    dryrun.meta()
    print(f'# repeats\t{REPEATS} (median, min and max of the repeats in each time column)')
    print('# graph\t20 calls captured in one CUDA graph (5 when a call takes 500 us or more), replayed 10 times')
    print('# prof\ttorch.profiler device events of 10 calls, summed per call')
    t0 = time.time()
    {'int4': cmd_int4, 'attention': cmd_attention, 'cublas': cmd_cublas, 'compile': cmd_compile,
     'int4pack': cmd_int4pack}[cmd]()
    print(f'{cmd}: {time.time() - t0:.0f} s', file=sys.stderr)
    if FAIL:
        print(f'{len(FAIL)} check(s) failed', file=sys.stderr)
        sys.exit(3)


if __name__ == '__main__':
    main()
