"""Chapter 15: torch.compile's modes on a small transformer block, against eager.

Each (mode, shape) is measured in a fresh child process with an empty Inductor cache, so
compile_s is a cold compile: the wall time of the first call, including Dynamo capture,
Inductor code generation, Triton compilation and, for max-autotune, benchmarking of the
candidate kernels.

Standard output: TSV record (gpu_compilers.tsv), one row per mode and shape.
  steady_us  median time per call after warm-up (CUDA events)
  speedup    eager steady_us / this mode's steady_us
Usage of the child: compilers.py --one MODE BATCH SEQ  (prints one TSV row)
"""
import os
import subprocess
import sys
import tempfile
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import bench_us, meta, row, seed, table

D_MODEL, HEADS, D_FF = 512, 8, 2048
SHAPES = ((1, 64), (8, 512))
MODES = ("eager", "default", "reduce-overhead", "max-autotune")


class Block(nn.Module):
    """Pre-norm transformer encoder block: attention and an MLP, each with a residual."""

    def __init__(self, d=D_MODEL, h=HEADS, f=D_FF):
        super().__init__()
        self.h = h
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, f)
        self.fc2 = nn.Linear(f, d)

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(d, dim=-1)
        q, k, v = (t.view(b, n, self.h, d // self.h).transpose(1, 2) for t in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v)
        x = x + self.proj(a.transpose(1, 2).reshape(b, n, d))
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


def one(mode, batch, seq):
    seed(0)
    m = Block().cuda().half().eval()
    x = torch.randn(batch, seq, D_MODEL, device="cuda", dtype=torch.float16)
    with torch.no_grad():
        ref = m(x).float()
        f = m if mode == "eager" else torch.compile(m, mode=mode, dynamic=False)
        torch.cuda.synchronize()
        t0 = time.time()
        y = f(x)
        torch.cuda.synchronize()
        cs = time.time() - t0 if mode != "eager" else 0.0
        diff = (y.float() - ref).abs().max().item()
        t = bench_us(lambda: f(x), warmup=20, reps=30)
    row(mode, batch, seq, cs, t, diff)


def main():
    seed(0)
    meta()
    print(f"# model\tpre-norm transformer block, d_model {D_MODEL}, heads {HEADS}, d_ff {D_FF}, fp16, inference")
    print("# timing\tmedian of CUDA-event samples after warm-up, microseconds per call")
    print("# compile_s\twall time of the first call in a fresh process with an empty Inductor cache")
    table("modes", ["mode", "batch", "seq", "compile_s", "steady_us", "max_abs_diff", "speedup"])
    for batch, seq in SHAPES:
        eager_us = None
        for mode in MODES:
            with tempfile.TemporaryDirectory(prefix="inductor-") as d:
                env = dict(os.environ, TORCHINDUCTOR_CACHE_DIR=d, TRITON_CACHE_DIR=os.path.join(d, "triton"))
                r = subprocess.run([sys.executable, os.path.abspath(__file__), "--one", mode, str(batch), str(seq)],
                                   env=env, capture_output=True, text=True, timeout=1200)
            sys.stderr.write(r.stderr)
            if r.returncode != 0 or not r.stdout.strip():
                row(mode, batch, seq, "NA", "NA", "NA", f"failed:{r.returncode}")
                continue
            f = r.stdout.strip().splitlines()[-1].split("\t")
            t = float(f[4])
            if mode == "eager":
                eager_us = t
            print("\t".join(f + [f"{eager_us / t:.2f}" if eager_us else "NA"]))
            sys.stdout.flush()


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "--one":
        one(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    else:
        main()
