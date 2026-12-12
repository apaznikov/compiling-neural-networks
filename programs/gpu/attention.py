"""Chapter 14: attention four ways, by sequence length, fp16, head dim 64.

  naive    torch ops: S = Q K^T / sqrt(d), P = softmax(S), O = P V; S and P live in memory
  compiled torch.compile of naive (default mode)
  sdpa     F.scaled_dot_product_attention, with whatever backend PyTorch picks
  triton   tkernels.attn_kernel: online softmax, S never leaves the chip

Standard output: TSV record (gpu_attention.tsv)
  table sdpa_backends: which SDPA backends run on this GPU, the kernel the default picks,
    and the kernels torch.compile emits for the naive version
  table attention: time, peak memory and max abs diff vs an fp32 reference per method and
    length; a method that runs out of memory is recorded with status OOM.
peak_mib is torch.cuda.max_memory_allocated during one call minus the memory held before
it (inputs and output of earlier calls), in MiB.
"""
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from common import bench_us, cuda_kernels, meta, row, seed, table
import tkernels as tk

B, H, D = 1, 16, 64
LENGTHS = (512, 1024, 2048, 4096, 8192, 16384)


def naive(q, k, v):
    s = (q @ k.transpose(-1, -2)) * (q.shape[-1] ** -0.5)
    return torch.softmax(s, dim=-1) @ v


def sdpa(q, k, v):
    return F.scaled_dot_product_attention(q, k, v)


def reference(q, k, v, chunk=1024):
    # fp32 attention computed in blocks of queries so that the reference itself fits.
    out = torch.empty(q.shape, device=q.device, dtype=torch.float32)
    kf, vf = k.float(), v.float()
    for i in range(0, q.shape[2], chunk):
        s = (q[:, :, i:i + chunk].float() @ kf.transpose(-1, -2)) * (q.shape[-1] ** -0.5)
        out[:, :, i:i + chunk] = torch.softmax(s, dim=-1) @ vf
    return out


def backends():
    table("sdpa_backends", ["backend", "status", "kernels"])
    q = torch.randn(B, H, 1024, D, device="cuda", dtype=torch.float16)
    for name, be in (("flash", SDPBackend.FLASH_ATTENTION), ("efficient", SDPBackend.EFFICIENT_ATTENTION),
                     ("math", SDPBackend.MATH), ("cudnn", SDPBackend.CUDNN_ATTENTION)):
        try:
            with sdpa_kernel([be]):
                sdpa(q, q, q)
                torch.cuda.synchronize()
                ks = cuda_kernels(lambda: sdpa(q, q, q))
            row(name, "ok", ";".join(ks) if ks else "NA")
        except Exception as ex:  # noqa: BLE001 - "not available" is the result
            msg = str(ex).replace("\t", " ").replace("\n", " ")[:160]
            row(name, "error: " + msg, "NA")
    ks = cuda_kernels(lambda: sdpa(q, q, q))
    row("default", "ok", ";".join(ks) if ks else "NA")
    # The kernels of torch.compile(naive): which ones Inductor emits for the three torch ops.
    cn = torch.compile(naive, dynamic=False)
    with torch.no_grad():
        ks = cuda_kernels(lambda: cn(q, q, q))
    row("compiled_naive", "ok", ";".join(ks) if ks else "NA")
    torch._dynamo.reset()


def main():
    seed(0)
    meta()
    print(f"# shape\tbatch {B}, heads {H}, head_dim {D}, fp16, no mask")
    print("# timing\tmedian of CUDA-event samples after warm-up, microseconds per call")
    print("# triton_config\tBLOCK_M=64 BLOCK_N=64 num_warps=4 num_stages=2")
    import warnings
    warnings.simplefilter("ignore")
    backends()

    table("attention", ["method", "seq", "status", "time_us", "tflops", "peak_mib", "max_abs_diff"])
    compiled = torch.compile(naive, dynamic=False)
    methods = (("naive", naive), ("compiled", compiled), ("sdpa", sdpa), ("triton", tk.attention))
    for n in LENGTHS:
        seed(0)
        q, k, v = (torch.randn(B, H, n, D, device="cuda", dtype=torch.float16) for _ in range(3))
        ref = reference(q, k, v)
        flops = 4 * B * H * n * n * D
        for name, fn in methods:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            try:
                with torch.no_grad():
                    o = fn(q, k, v)
                    torch.cuda.synchronize()
                    peak = (torch.cuda.max_memory_allocated() - base) / 2 ** 20
                    diff = (o.float() - ref).abs().max().item()
                    del o
                    t = bench_us(lambda: fn(q, k, v), warmup=3, reps=10)
                row(name, n, "ok", t, flops / (t * 1e-6) / 1e12, peak, diff)
            except torch.OutOfMemoryError:
                row(name, n, "OOM", "NA", "NA", "NA", "NA")
            except Exception as ex:  # noqa: BLE001
                row(name, n, "error: " + str(ex).replace("\t", " ").replace("\n", " ")[:120],
                    "NA", "NA", "NA", "NA")
        del q, k, v, ref


if __name__ == "__main__":
    main()
