"""Chapter 5: what torch.compile (Inductor) fuses, and what that is worth on the GPU.

Standard output: TSV record (gpu_fusion.tsv), one row per case and shape.
  eager_us / compiled_us   median time per call, CUDA events, after warm-up
  eager_kernels / compiled_kernels   GPU kernels one call launches (torch.profiler)
Text artifacts (to $OUT):
  gpu_fusion_kernels.txt         the names of those kernels
  gpu_inductor_layernorm.py      Inductor's output code for layer norm
  gpu_inductor_mm_bias_gelu.py   Inductor's output code for matmul + bias + GELU
With `--dump CASE FILE` the program compiles one case in a fresh Inductor cache
directory and copies the generated wrapper module (the "output code") to FILE.
"""
import glob
import os
import subprocess
import sys
import tempfile

import torch
import torch.nn.functional as F

from common import OUT, bench_us, cuda_kernels, meta, row, seed, table, write


def layernorm(x, w, b):
    # Layer norm as separate tensor operations, the way a model might write it.
    mu = x.mean(dim=-1, keepdim=True)
    xc = x - mu
    var = (xc * xc).mean(dim=-1, keepdim=True)
    return xc * torch.rsqrt(var + 1e-5) * w + b


def mm_bias_gelu(x, w, b):
    # A matmul with a bias and GELU epilogue.
    return F.gelu(x @ w + b)


def softmax_ops(x):
    # Softmax over the last axis as separate operations.
    m = x.amax(dim=-1, keepdim=True)
    e = torch.exp(x - m)
    return e / e.sum(dim=-1, keepdim=True)


def softmax_torch(x):
    # The library softmax: already one kernel in eager mode.
    return torch.softmax(x, dim=-1)


def inputs(case, shape):
    dev = "cuda"
    if case == "layernorm":
        n, d = shape
        return (torch.randn(n, d, device=dev), torch.randn(d, device=dev), torch.randn(d, device=dev))
    if case == "mm_bias_gelu":
        m, k, n = shape
        h = torch.float16
        return (torch.randn(m, k, device=dev, dtype=h), torch.randn(k, n, device=dev, dtype=h) / k ** 0.5,
                torch.randn(n, device=dev, dtype=h))
    n, d = shape
    return (torch.randn(n, d, device=dev),)


CASES = [
    ("layernorm", layernorm, "fp32", [(1024, 1024), (8192, 1024), (32768, 1024)]),
    ("mm_bias_gelu", mm_bias_gelu, "fp16", [(1024, 1024, 4096), (4096, 1024, 4096), (8192, 2048, 8192)]),
    ("softmax_ops", softmax_ops, "fp32", [(1024, 1024), (8192, 1024), (32768, 1024)]),
    ("softmax_torch", softmax_torch, "fp32", [(1024, 1024), (8192, 1024), (32768, 1024)]),
]
FUNCS = {c[0]: c[1] for c in CASES}


def dump(case, path):
    # Runs in a child process whose TORCHINDUCTOR_CACHE_DIR is a fresh empty directory.
    seed(0)
    shape = {"layernorm": (8192, 1024), "mm_bias_gelu": (4096, 1024, 4096)}[case]
    args = inputs(case, shape)
    f = torch.compile(FUNCS[case], dynamic=False)
    with torch.no_grad():
        f(*args)
    torch.cuda.synchronize()
    cache = os.environ["TORCHINDUCTOR_CACHE_DIR"]
    wrappers = []
    for p in sorted(glob.glob(os.path.join(cache, "**", "*.py"), recursive=True)):
        src = open(p).read()
        if "def call(" in src and "AsyncCompile" in src:
            wrappers.append(src)
    if len(wrappers) != 1:
        print(f"expected one wrapper module, found {len(wrappers)}", file=sys.stderr)
    with open(path, "w") as out:
        out.write("\n".join(wrappers))


def main():
    seed(0)
    meta()
    print("# timing\tmedian of CUDA-event samples after warm-up, microseconds per call")
    print("# compile\ttorch.compile(fn, dynamic=False), default mode, inference (no_grad)")
    table("fusion", ["case", "dtype", "shape", "eager_us", "compiled_us", "eager_kernels", "compiled_kernels"])
    names = []
    with torch.no_grad():
        for case, fn, dt, shapes in CASES:
            for shape in shapes:
                seed(0)
                args = inputs(case, shape)
                cf = torch.compile(fn, dynamic=False)
                ref = fn(*args)
                got = cf(*args)
                err = (ref.float() - got.float()).abs().max().item()
                te = bench_us(lambda: fn(*args))
                tc = bench_us(lambda: cf(*args))
                ke = cuda_kernels(lambda: fn(*args))
                kc = cuda_kernels(lambda: cf(*args))
                sh = "x".join(map(str, shape))
                row(case, dt, sh, te, tc, len(ke) if ke is not None else "NA", len(kc) if kc is not None else "NA")
                names.append(f"{case} {sh} max_abs_diff={err:.3g}\n  eager:    {ke}\n  compiled: {kc}")
                del args, ref, got
                torch.cuda.empty_cache()
    write("gpu_fusion_kernels.txt", "\n".join(names))

    for case, fname in (("layernorm", "gpu_inductor_layernorm.py"), ("mm_bias_gelu", "gpu_inductor_mm_bias_gelu.py")):
        with tempfile.TemporaryDirectory(prefix="inductor-") as d:
            env = dict(os.environ, TORCHINDUCTOR_CACHE_DIR=d, TORCHINDUCTOR_FX_GRAPH_CACHE="0")
            r = subprocess.run([sys.executable, os.path.abspath(__file__), "--dump", case,
                                os.path.join(OUT, fname)], env=env)
            if r.returncode != 0:
                print(f"dump {case} failed with {r.returncode}", file=sys.stderr)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--dump":
        dump(sys.argv[2], sys.argv[3])
    else:
        main()
