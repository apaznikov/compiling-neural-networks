"""Chapter 11: what Triton emits for a blocked matmul and a fused row softmax.

Standard output: TSV record (gpu_codegen.tsv)
  table matmul:  the Triton kernel against torch.matmul (cuBLAS), fp16 and fp32, three sizes
  table softmax: the Triton row softmax against torch.softmax, three row lengths
Text artifacts (to $OUT): every compilation stage of one configuration of each kernel,
  gpu_triton_matmul.{ttir,ttgir,llir,ptx,sass}, gpu_triton_softmax.{ttir,ttgir,llir,ptx,sass}
"""
import os
import subprocess
import tempfile

import torch

from common import OUT, bench_us, meta, row, seed, table, write
import tkernels as tk

CFG = dict(BLOCK_M=64, BLOCK_N=64, BLOCK_K=32, num_warps=4, num_stages=2)


def tflops(n, us):
    return 2 * n ** 3 / (us * 1e-6) / 1e12


def save_asm(prefix, kernel):
    for stage in ("ttir", "ttgir", "llir", "ptx"):
        write(f"{prefix}.{stage}", kernel.asm[stage])
    # SASS: the machine code, disassembled from the cubin with cuobjdump if it is present.
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "k.cubin")
        with open(p, "wb") as f:
            f.write(kernel.asm["cubin"])
        try:
            r = subprocess.run(["cuobjdump", "-sass", p], capture_output=True, text=True)
            write(f"{prefix}.sass", r.stdout.replace(p, "k.cubin"))
        except FileNotFoundError:
            pass


def main():
    seed(0)
    meta()
    print("# timing\tmedian of CUDA-event samples after warm-up, microseconds per call")
    print("# triton_config\t" + " ".join(f"{k}={v}" for k, v in CFG.items()))
    print("# reference\tmax_abs_diff against torch.matmul in fp32 (fp64 for fp32 inputs) of the same inputs")
    torch.backends.cuda.matmul.allow_tf32 = False

    # The configuration whose compilation stages are recorded.
    a = torch.randn(1024, 1024, device="cuda", dtype=torch.float16)
    b = torch.randn(1024, 1024, device="cuda", dtype=torch.float16)
    _, k = tk.matmul(a, b, **CFG)
    save_asm("gpu_triton_matmul", k)
    x = torch.randn(4096, 1024, device="cuda")
    _, k = tk.softmax(x)
    save_asm("gpu_triton_softmax", k)

    table("matmul", ["dtype", "n", "triton_us", "cublas_us", "triton_tflops", "cublas_tflops",
                     "triton_max_abs_diff", "cublas_max_abs_diff"])
    for dt, name in ((torch.float16, "fp16"), (torch.float32, "fp32")):
        for n in (1024, 2048, 4096):
            seed(0)
            a = torch.randn(n, n, device="cuda", dtype=dt)
            b = torch.randn(n, n, device="cuda", dtype=dt)
            hi = torch.float64 if dt == torch.float32 else torch.float32
            ref = (a.to(hi) @ b.to(hi))
            c, _ = tk.matmul(a, b, **CFG)
            cb = a @ b
            d_t = (c.to(hi) - ref).abs().max().item()
            d_c = (cb.to(hi) - ref).abs().max().item()
            tt = bench_us(lambda: tk.matmul(a, b, **CFG))
            tc = bench_us(lambda: a @ b)
            row(name, n, tt, tc, tflops(n, tt), tflops(n, tc), d_t, d_c)
            del a, b, ref, c, cb
            torch.cuda.empty_cache()

    table("softmax", ["rows", "cols", "triton_us", "torch_us", "triton_gbps", "torch_gbps", "max_abs_diff"])
    for cols in (256, 1024, 4096):
        rows = 16384
        x = torch.randn(rows, cols, device="cuda")
        y, _ = tk.softmax(x)
        d = (y - torch.softmax(x, -1)).abs().max().item()
        tt = bench_us(lambda: tk.softmax(x))
        tc = bench_us(lambda: torch.softmax(x, -1))
        nbytes = 2 * x.numel() * 4  # read once, write once
        row(rows, cols, tt, tc, nbytes / (tt * 1e-6) / 1e9, nbytes / (tc * 1e-6) / 1e9, d)


if __name__ == "__main__":
    main()
