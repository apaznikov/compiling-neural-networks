"""Chapter 12: the configuration space of one Triton matmul, measured exhaustively.

Standard output: TSV record (gpu_autotune.tsv)
  table configs: one row per (size, BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages),
    the grid below and then the EXTRA configurations past it:
    status ok, or the error that made the configuration invalid (for example
    OutOfResources when its shared memory exceeds what an sm_75 block may use);
    smem_bytes the shared memory Triton allocated; time and TFLOP/s for valid ones.
  table cublas: torch.matmul at the same sizes.
All configurations are first compiled by 8 worker processes into a shared Triton cache;
the timings are then taken one configuration at a time in this process.
With `--inductor N` the program instead runs torch.compile(mode="max-autotune") on the
same fp16 matmul of size N and prints what Inductor reports (its autotuning log goes to
standard error).
"""
import itertools
import multiprocessing as mp
import sys
import time

import torch

from common import bench_us, meta, row, seed, table

BLOCKS = (32, 64, 128)
WARPS = (2, 4, 8)
STAGES = (2, 3, 4)
SIZES = (2048, 4096)
# Every configuration of the grid fits the 64 KiB of shared memory a block may use on sm_75
# (128x128x128 needs exactly 64 KiB), so a few larger tiles are added past the grid to show
# what an invalid configuration looks like.
EXTRA = [(256, 128, 64, 8, 2), (128, 256, 128, 8, 2), (256, 256, 64, 8, 2), (256, 128, 128, 8, 2)]
CONFIGS = list(itertools.product(BLOCKS, BLOCKS, BLOCKS, WARPS, STAGES)) + EXTRA


def err_name(ex):
    s = type(ex).__name__
    msg = str(ex).replace("\t", " ").replace("\n", " ")
    return f"{s}: {msg[:120]}"


def compile_some(cfgs):
    # Worker: compile (and run once) each configuration so that the cache holds it.
    import tkernels as tk
    n = SIZES[0]
    a = torch.randn(n, n, device="cuda", dtype=torch.float16)
    b = torch.randn(n, n, device="cuda", dtype=torch.float16)
    out = {}
    for c in cfgs:
        bm, bn, bk, w, s = c
        t0 = time.time()
        try:
            tk.matmul(a, b, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, num_warps=w, num_stages=s)
            torch.cuda.synchronize()
            out[c] = ("ok", time.time() - t0)
        except Exception as ex:  # noqa: BLE001 - an invalid configuration is a result
            out[c] = (err_name(ex), time.time() - t0)
    return out


def main():
    import tkernels as tk
    seed(0)
    meta()
    print("# dtype\tfp16 inputs and output, fp32 accumulation")
    print("# timing\tmedian of CUDA-event samples after warm-up, microseconds per call")
    print("# compile_s\twall time of the first call in a compile worker (8 run in parallel)")
    t0 = time.time()
    ctx = mp.get_context("spawn")
    chunks = [CONFIGS[i::8] for i in range(8)]
    with ctx.Pool(8) as pool:
        compiled = {}
        for d in pool.map_async(compile_some, chunks).get(timeout=1200):
            compiled.update(d)
    print(f"# compile_all_s\t{time.time() - t0:.1f}")

    table("configs", ["n", "block_m", "block_n", "block_k", "num_warps", "num_stages", "status",
                      "smem_bytes", "n_regs", "n_spills", "compile_s", "time_us", "tflops"])
    for n in SIZES:
        seed(0)
        a = torch.randn(n, n, device="cuda", dtype=torch.float16)
        b = torch.randn(n, n, device="cuda", dtype=torch.float16)
        ref = a.float() @ b.float()
        for c in CONFIGS:
            bm, bn, bk, w, s = c
            status, cs = compiled[c]
            smem = regs = spills = "NA"
            t = fl = "NA"
            if status == "ok":
                try:
                    out, k = tk.matmul(a, b, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, num_warps=w, num_stages=s)
                    smem, regs, spills = k.metadata.shared, k.n_regs, k.n_spills
                    if (out.float() - ref).abs().max().item() > 1.0:
                        status = "wrong_result"
                    else:
                        t = bench_us(lambda: tk.matmul(a, b, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk,
                                                       num_warps=w, num_stages=s), warmup=3, reps=10,
                                     budget_s=0.2)
                        fl = 2 * n ** 3 / (t * 1e-6) / 1e12
                except Exception as ex:  # noqa: BLE001
                    status = err_name(ex)
            row(n, bm, bn, bk, w, s, status, smem, regs, spills, cs, t, fl)
        del a, b, ref
        torch.cuda.empty_cache()

    table("cublas", ["n", "time_us", "tflops"])
    for n in SIZES:
        a = torch.randn(n, n, device="cuda", dtype=torch.float16)
        b = torch.randn(n, n, device="cuda", dtype=torch.float16)
        t = bench_us(lambda: a @ b)
        row(n, t, 2 * n ** 3 / (t * 1e-6) / 1e12)


def inductor(n):
    # torch.compile with mode="max-autotune" on the same matmul; Inductor benchmarks its
    # choices (cuBLAS and Triton templates) and logs the table to standard error.
    seed(0)
    meta()
    a = torch.randn(n, n, device="cuda", dtype=torch.float16)
    b = torch.randn(n, n, device="cuda", dtype=torch.float16)
    f = torch.compile(lambda x, y: x @ y, mode="max-autotune-no-cudagraphs", dynamic=False)
    t0 = time.time()
    f(a, b)
    torch.cuda.synchronize()
    print(f"# compile_s\t{time.time() - t0:.1f}")
    print("# mode\tmax-autotune-no-cudagraphs (max-autotune without CUDA graphs, so times compare with a kernel)")
    table("inductor", ["n", "time_us", "tflops", "cublas_us"])
    t = bench_us(lambda: f(a, b))
    tc = bench_us(lambda: a @ b)
    row(n, t, 2 * n ** 3 / (t * 1e-6) / 1e12, tc)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--inductor":
        inductor(int(sys.argv[2]))
    else:
        main()
