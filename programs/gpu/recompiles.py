"""Chapter 13: guards and recompilation when the batch size changes.

The same compiled function is called on inputs whose batch dimension changes, in three
settings:
  default        torch.compile(fn): the first shape is compiled static; when a second
                 shape fails the guards, Dynamo recompiles with that dimension dynamic
                 ("automatic dynamic shapes")
  static         torch.compile(fn, dynamic=False): every new shape is a new compilation
  mark_dynamic   torch._dynamo.mark_dynamic(x, 0) on every input before the call
Standard output: TSV record (gpu_recompiles.tsv), one row per call.
  recompiled   1 when the call compiled a new graph (Dynamo's frame counter moved)
  call_ms      wall time of the call, synchronized, including any compilation
Run with TORCH_LOGS="recompiles,guards" to get the guard and recompile log on standard
error (gpu_recompiles.txt).
"""
import time

import torch
import torch.nn.functional as F
from torch._dynamo.utils import counters

from common import meta, row, seed, table

BATCHES = (4, 8, 16, 7, 33, 8)
D_IN, D_OUT = 256, 512


def fn(x, w, b):
    return F.gelu(x @ w + b)


def frames():
    return counters["stats"]["unique_graphs"]


def main():
    seed(0)
    meta()
    print(f"# function\tgelu(x @ w + b), x [batch, {D_IN}], w [{D_IN}, {D_OUT}], fp32")
    print("# call_ms\twall time of one call after torch.cuda.synchronize, including compilation")
    table("calls", ["setting", "call", "batch", "recompiled", "graphs_so_far", "call_ms"])
    w = torch.randn(D_IN, D_OUT, device="cuda")
    b = torch.randn(D_OUT, device="cuda")
    for setting in ("default", "static", "mark_dynamic"):
        torch._dynamo.reset()
        counters.clear()
        cf = torch.compile(fn, dynamic=False) if setting == "static" else torch.compile(fn)
        for i, n in enumerate(BATCHES):
            x = torch.randn(n, D_IN, device="cuda")
            if setting == "mark_dynamic":
                torch._dynamo.mark_dynamic(x, 0)
            before = frames()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            cf(x, w, b)
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1e3
            after = frames()
            row(setting, i, n, int(after > before), after, ms)


if __name__ == "__main__":
    main()
