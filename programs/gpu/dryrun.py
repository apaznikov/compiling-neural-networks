"""What the programs added for chapters 17 and 18 share: the device, a dry-run mode and its stand-ins.

A program started with --dry runs on the CPU at toy sizes, with Triton's interpreter (TRITON_INTERPRET=1, set
before triton is imported), to check that it runs and that its checks fire; its numbers are not measurements and
its output says so in a '# dry_run' meta line. Without --dry it needs one CUDA GPU (device 0).
"""
import os
import sys
import time

DRY = '--dry' in sys.argv
if DRY:
    os.environ.setdefault('TRITON_INTERPRET', '1')

import torch  # noqa: E402

import common  # noqa: E402

DEV = 'cpu' if DRY else 'cuda'


def meta():
    """common.meta() on a GPU; on the CPU of a dry run, the versions and a dry_run line."""
    if DRY:
        import triton
        print('# dry_run\t1 (CPU, toy sizes, Triton interpreter: not a measurement)')
        print(f'# torch\t{torch.__version__}')
        print(f'# triton\t{triton.__version__}')
        return
    common.meta()


def bench_us(fn, **kw):
    """common.bench_us on a GPU; one wall-clock call after one warm-up call in a dry run."""
    if DRY:
        fn()
        t0 = time.perf_counter()
        fn()
        return (time.perf_counter() - t0) * 1e6
    return common.bench_us(fn, **kw)


def sync():
    if not DRY:
        torch.cuda.synchronize()


def mem_allocated():
    return 0 if DRY else torch.cuda.memory_allocated()


def mem_reserved():
    return 0 if DRY else torch.cuda.memory_reserved()


def mem_peak():
    return 0 if DRY else torch.cuda.max_memory_allocated()


def reset_peak():
    if not DRY:
        torch.cuda.reset_peak_memory_stats()


def empty_cache():
    if not DRY:
        torch.cuda.empty_cache()
