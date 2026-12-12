"""Helpers shared by the GPU programs of the course.

Records are TSV in the course format: '# key<TAB>value' meta lines, then for each table a
line 'table<TAB>name', a header line and the rows.
"""
import os
import statistics
import sys

import torch

OUT = os.environ.get("OUT", ".")  # directory for text artifacts


def seed(s=0):
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def meta():
    """Meta lines common to every record."""
    p = torch.cuda.get_device_properties(0)
    print(f"# device\t{p.name}")
    print(f"# sm\t{p.major}.{p.minor}")
    print(f"# sms\t{p.multi_processor_count}")
    print(f"# torch\t{torch.__version__}")
    try:
        import triton
        print(f"# triton\t{triton.__version__}")
    except ImportError:
        print("# triton\tnone")
    print(f"# cuda\t{torch.version.cuda}")


def table(name, cols):
    print(f"table\t{name}")
    print("\t".join(cols))


def row(*vals):
    out = []
    for v in vals:
        if isinstance(v, float):
            out.append(f"{v:.4g}" if abs(v) < 1e-3 and v != 0 else f"{v:.4f}".rstrip("0").rstrip("."))
        else:
            out.append(str(v))
    print("\t".join(out))
    sys.stdout.flush()


def bench_us(fn, warmup=10, reps=20, inner=None, budget_s=0.5):
    """Median time of one call of fn in microseconds, measured with CUDA events.

    After `warmup` calls, the program times `reps` batches; each batch is `inner`
    back-to-back calls between two CUDA events, and its time divided by `inner` is one
    sample. `inner` is chosen so that a batch lasts about 1 ms, which hides the event
    resolution for short kernels. Returns the median sample.
    """
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    if inner is None:
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        one_ms = max(s.elapsed_time(e), 1e-3)
        inner = max(1, min(100, int(1.0 / one_ms)))
        reps = max(3, min(reps, int(budget_s * 1e3 / (one_ms * inner)) or 3))
    samples = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(inner):
            fn()
        e.record()
        torch.cuda.synchronize()
        samples.append(s.elapsed_time(e) * 1e3 / inner)
    return statistics.median(samples)


def cuda_kernels(fn):
    """Names of the GPU kernels one call of fn launches, from torch.profiler (CUPTI tracing).

    Returns None when the profiler cannot trace kernels in this environment.
    """
    try:
        from torch.profiler import ProfilerActivity, profile
        fn()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            fn()
            torch.cuda.synchronize()
        names = []
        for e in prof.events():
            if e.device_type == torch.autograd.DeviceType.CUDA:
                n = e.name
                if n.startswith("Memcpy") or n.startswith("Memset"):
                    continue
                names.append(n)
        return names
    except Exception as ex:  # noqa: BLE001 - record and go on
        print(f"profiler failed: {ex!r}", file=sys.stderr)
        return None


def write(name, text):
    with open(os.path.join(OUT, name), "w") as f:
        f.write(text if text.endswith("\n") else text + "\n")
