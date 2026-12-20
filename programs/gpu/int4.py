"""int4 weight-only matrix multiplication (chapter 18): y = x @ W with W stored as 4-bit integers.

W [K, N] is quantised per group of 128 rows along K: q = round(W / s) + 8 in 0..15 with s = max|W| / 7 of the
group (fp16), and eight 4-bit values are packed into one int32 along K. The Triton kernel loads the packed
words, unpacks and dequantises them in registers (dequant + FMA: no int4 instructions are used, so it runs on
sm_75) and multiplies with tl.dot in fp16 with fp32 accumulation; a split along K (atomic adds into an fp32
result) gives enough programs when x has few rows. The same kernel without the dequantisation, reading fp16
W, is the control: it separates what the smaller weights buy from what Triton's code costs. torch.matmul in
fp16 (cuBLAS) is the reference point, and "dequantise, then matmul" in torch is what happens without fusion.

Table int4: one row per shape and arm: the best of 24 tile configurations for the two Triton arms
(the config is in the row), time, the bytes the arm must read and write over the time (GB/s), TFLOP/s, and the
largest relative difference to x @ dequant(W) in float32. Exits 3 if a difference is above 1e-2.
--dry: see dryrun.py.
"""
import sys

import dryrun
from dryrun import DEV, DRY
import torch
import triton
import triton.language as tl

from common import row, table

GROUP = 128
FAIL = []


@triton.jit
def wmm_kernel(x_ptr, w_ptr, s_ptr, y_ptr, M, N, K,
               s_xm, s_wk, s_wn, s_sk, s_ym,
               INT4: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
               SPLIT_K: tl.constexpr, GROUP: tl.constexpr):
    # Program (m, n, s): rows m*BLOCK_M.., columns n*BLOCK_N.., and every SPLIT_K-th BLOCK_K slice of K from s.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_s = tl.program_id(2)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(pid_s * BLOCK_K, K, BLOCK_K * SPLIT_K):
        kk = k0 + offs_k
        x = tl.load(x_ptr + offs_m[:, None] * s_xm + kk[None, :], mask=offs_m[:, None] < M, other=0.0)
        if INT4:
            # word kk // 8 of column n holds rows 8*(kk//8) .. 8*(kk//8)+7; row kk is bits 4*(kk % 8) ..
            wq = tl.load(w_ptr + (kk // 8)[:, None] * s_wk + offs_n[None, :] * s_wn, mask=offs_n[None, :] < N, other=0)
            q = (wq >> ((kk % 8) * 4)[:, None]) & 0xF
            sc = tl.load(s_ptr + (kk // GROUP)[:, None] * s_sk + offs_n[None, :], mask=offs_n[None, :] < N, other=0.0)
            w = (q - 8).to(tl.float16) * sc
        else:
            w = tl.load(w_ptr + kk[:, None] * s_wk + offs_n[None, :] * s_wn, mask=offs_n[None, :] < N, other=0.0)
        acc = tl.dot(x, w, acc)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    yp = y_ptr + offs_m[:, None] * s_ym + offs_n[None, :]
    if SPLIT_K == 1:
        tl.store(yp, acc, mask=mask)
    else:
        tl.atomic_add(yp, acc, mask=mask)


def quantise(w):
    """W [K, N] fp16 -> packed [K/8, N] int32, scales [K/GROUP, N] fp16, and the dequantised W (fp32)."""
    K, N = w.shape
    g = w.float().view(K // GROUP, GROUP, N)
    s = (g.abs().amax(1) / 7).clamp_min(1e-8)
    q = (torch.round(g / s[:, None, :]).clamp(-8, 7) + 8).to(torch.int32).view(K, N)
    deq = ((q - 8).float().view(K // GROUP, GROUP, N) * s.half().float()[:, None, :]).view(K, N)
    qq = q.view(K // 8, 8, N)
    packed = torch.zeros(K // 8, N, dtype=torch.int32, device=w.device)
    for j in range(8):
        packed |= qq[:, j, :] << (4 * j)
    return packed, s.half(), deq


def wmm(x, w, s, N, int4, BM, BN, BK, SK, warps=4):
    M, K = x.shape
    y = torch.zeros((M, N), device=x.device, dtype=torch.float32)
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), SK)
    wmm_kernel[grid](x, w, s if int4 else w, y, M, N, K, x.stride(0), w.stride(0), w.stride(1),
                     s.stride(0) if int4 else 0, y.stride(0),
                     INT4=int4, BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK, SPLIT_K=SK, GROUP=GROUP, num_warps=warps)
    return y.half()


def main():
    dryrun.meta()
    print(f'# quantisation\tsymmetric int4 per group of {GROUP} rows of W, fp16 scale per group and column, '
          'eight values packed in one int32 along K')
    print('# bytes\tfp16 W: 2KN; int4 W: KN/2 + 2KN/128 (scales); plus x (2MK) and y (2MN, or 4MN for the fp32 '
          'result of a split-K kernel before its conversion)')
    shapes = [(256, 128), (128, 256)] if DRY else [(4096, 4096), (4096, 11008), (11008, 4096)]
    ms = [1, 16] if DRY else [1, 2, 4, 8, 16, 32, 64, 128]
    # BLOCK_M follows M (16, the smallest tl.dot tile, up to 64); the rest is searched
    grid = ([(32, 64, 1), (64, 128, 2)] if DRY else
            [(BN, BK, SK) for BN in (32, 64, 128) for BK in (64, 128) for SK in (1, 2, 4, 8)])
    table('int4', ['K', 'N', 'M', 'arm', 'config', 'time_us', 'mib_moved', 'gb_per_s', 'tflops', 'max_rel_err',
                   'status'])
    gen = torch.Generator(device=DEV).manual_seed(0)
    for K, N in shapes:
        w = (torch.randn(K, N, generator=gen, device=DEV) * 0.02).half()
        packed, scales, deq = quantise(w)
        for M in ms:
            x = torch.randn(M, K, generator=gen, device=DEV).half()
            ref = x.float() @ deq
            ref16 = x.float() @ w.float()
            fl = 2 * M * K * N

            def emit(arm, cfg, t, moved, out, against):
                err = ((out.float() - against).abs().max() / against.abs().max()).item()
                ok = err < 1e-2
                if not ok:
                    FAIL.append(f'{arm} {K}x{N} M={M}: {err}')
                row(K, N, M, arm, cfg, t, round(moved / 2 ** 20, 2), moved / t / 1e3, fl / t / 1e6, err,
                    'ok' if ok else 'WRONG')
            xb, yb = 2 * M * K, 2 * M * N
            t = dryrun.bench_us(lambda: x @ w)
            emit('torch_fp16', 'cuBLAS', t, 2 * K * N + xb + yb, x @ w, ref16)
            t = dryrun.bench_us(lambda: x @ ((packed_unpack(packed, K, N) - 8).half().view(K // GROUP, GROUP, N)
                                             * scales[:, None, :]).view(K, N))
            out = x @ ((packed_unpack(packed, K, N) - 8).half().view(K // GROUP, GROUP, N) * scales[:, None, :]).view(K, N)
            # read the int4 words and scales, write and read back fp16 W (plus temporaries not counted)
            emit('torch_dequant_then_matmul', 'torch ops', t, K * N // 2 + 2 * K * N // GROUP + 4 * K * N + xb + yb, out, ref)
            for arm, int4 in (('triton_fp16', False), ('triton_int4', True)):
                best = None
                BM = min(64, max(16, triton.next_power_of_2(M)))
                for BN, BK, SK in grid:
                    if K % (BK * SK):
                        continue
                    args = (x, packed if int4 else w, scales, N, int4, BM, BN, BK, SK)
                    try:
                        out = wmm(*args)
                        t = dryrun.bench_us(lambda: wmm(*args), budget_s=0.1)
                    except Exception as ex:  # noqa: BLE001 - a config Triton rejects is skipped
                        print(f'{arm} {BM}x{BN}x{BK} split {SK}: {str(ex).splitlines()[0][:100]}', file=sys.stderr)
                        continue
                    if best is None or t < best[0]:
                        best = (t, f'BM={BM} BN={BN} BK={BK} SPLIT_K={SK}', out, SK)
                t, cfg, out, sk = best
                wbytes = K * N // 2 + 2 * K * N // GROUP if int4 else 2 * K * N
                emit(arm, cfg, t, wbytes + xb + (4 * M * N if sk > 1 else 0) + yb, out, ref if int4 else ref16)
            del x
        del w, packed, scales, deq
        dryrun.empty_cache()
    if FAIL:
        print(f'{len(FAIL)} result(s) wrong: ' + '; '.join(FAIL), file=sys.stderr)
        sys.exit(3)


def packed_unpack(packed, K, N):
    """The 4-bit values of packed [K/8, N] as int32 [K, N] (for the unfused torch arm)."""
    sh = torch.arange(0, 32, 4, device=packed.device, dtype=torch.int32)
    return ((packed[:, None, :] >> sh[None, :, None]) & 0xF).view(K, N)


if __name__ == '__main__':
    main()
