"""What runs on this GPU (Turing, sm_75) among the number formats and kernels that serving uses (chapter 18).

Table probes: each probe's status ('runs', or the error's first line) and, where it runs, its time against the
fp16 version of the same operation:
- bf16: torch.cuda.is_bf16_supported (with and without emulation) and a 4096 x 4096 bf16 matmul;
- fp8: torch._scaled_mm (an fp8 matmul with scales);
- int8: torch._int_mm (int8 x int8 -> int32 through cuBLAS) at 64 x 4096 x 4096;
- int4: torch._convert_weight_to_int4pack and torch._weight_int4pack_mm (the tinygemm int4 kernel);
- attention: each scaled_dot_product_attention backend at a decode shape (1 query, 4096 keys, 32 heads of 128).
Table triton_dot: tl.dot of a 64 x 64 x 32 tile compiled for sm_75 without a GPU (triton.compile to PTX), for
fp16, bf16, fp8 (e4m3 and e5m2), int8 and fp32 inputs (fp32 with tl.dot's default input precision, tf32, and
with ieee): status, and the number of mma instructions (tensor-core operations) and of fma instructions in the PTX.
--dry: the Triton compilations only (they need no GPU).
"""
import os
import re
import sys

os.environ.setdefault('TRITON_INTERPRET', '0')  # the compilations below need the real compiler, also in a dry run
import dryrun  # noqa: E402
from dryrun import DEV, DRY
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from common import row, table


def first_line(ex):
    """The error's type and message; a Triton CompilationError's location line and source line are skipped."""
    s = [x.strip() for x in str(ex).strip().splitlines() if x.strip()]
    s = [x for x in s if not re.match(r'^at \d+:\d+:$', x)][-2:] if type(ex).__name__ == 'CompilationError' else s[:1]
    return (type(ex).__name__ + ': ' + ' | '.join(s)).replace('\t', ' ')[:200]


def probe(name, fn, base=None, setup=None):
    """setup() (untimed) returns the operands; fn(operands) is timed. An error in either is the record."""
    if DRY:
        row(name, 'skipped (dry run)', 'NA', 'NA')
        return
    try:
        ops = setup() if setup else None
        call = (lambda: fn(ops)) if setup else fn
        call()
        dryrun.sync()
        t = dryrun.bench_us(call)
        tb = dryrun.bench_us(base) if base else None
        row(name, 'runs', t, 'NA' if tb is None else tb)
    except Exception as ex:  # noqa: BLE001 - the error is the record
        row(name, first_line(ex), 'NA', 'NA')


@triton.jit
def dot_kernel(a_ptr, b_ptr, c_ptr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, PREC: tl.constexpr):
    m = tl.arange(0, BM)
    n = tl.arange(0, BN)
    k = tl.arange(0, BK)
    a = tl.load(a_ptr + m[:, None] * BK + k[None, :])
    b = tl.load(b_ptr + k[:, None] * BN + n[None, :])
    c = tl.dot(a, b, input_precision=PREC)
    tl.store(c_ptr + m[:, None] * BN + n[None, :], c)


def main():
    dryrun.meta()
    table('probes', ['probe', 'status', 'time_us', 'fp16_time_us'])
    if DRY:
        row('bf16_supported', 'skipped (dry run)', 'NA', 'NA')
    else:
        row('bf16_supported', f'is_bf16_supported() = {torch.cuda.is_bf16_supported()}, without emulation = '
            f'{torch.cuda.is_bf16_supported(including_emulation=False)}', 'NA', 'NA')
    if not DRY:
        a16 = torch.randn(4096, 4096, device=DEV, dtype=torch.float16)
        b16 = torch.randn(4096, 4096, device=DEV, dtype=torch.float16)
        x8 = torch.randint(-128, 127, (64, 4096), device=DEV, dtype=torch.int8)
        w8 = torch.randint(-128, 127, (4096, 4096), device=DEV, dtype=torch.int8)
        x16 = x8.half()
        w16 = w8.half()
    else:
        a16 = b16 = x8 = w8 = x16 = w16 = None
    # operands are converted in setup, untimed, so that each probe times the operation alone
    probe('bf16_matmul_4096', lambda o: o[0] @ o[1], lambda: a16 @ b16, setup=lambda: (a16.bfloat16(), b16.bfloat16()))
    probe('fp8_scaled_mm_4096',
          lambda o: torch._scaled_mm(o[0], o[1], scale_a=o[2], scale_b=o[2], out_dtype=torch.float16),
          lambda: a16 @ b16,
          # _scaled_mm takes its second operand column-major
          setup=lambda: (a16.to(torch.float8_e4m3fn), b16.t().contiguous().t().to(torch.float8_e4m3fn),
                         torch.tensor(1.0, device=DEV)))
    probe('int8_int_mm_64x4096x4096', lambda: torch._int_mm(x8, w8), lambda: x16 @ w16)
    # tinygemm's int4 matmul; the packing (in setup) is the call that checks the GPU first
    probe('int4_weight_int4pack_mm', lambda o: torch._weight_int4pack_mm(o[0], o[1], 128, o[2]),
          setup=lambda: (x16[:1].bfloat16(),
                         torch._convert_weight_to_int4pack(
                             torch.randint(0, 16, (4096, 4096 // 2), device=DEV, dtype=torch.uint8), 8),
                         torch.ones(4096 // 128, 4096, 2, device=DEV, dtype=torch.bfloat16)))
    if not DRY:
        q = torch.randn(1, 32, 1, 128, device=DEV, dtype=torch.float16)
        k = torch.randn(1, 32, 4096, 128, device=DEV, dtype=torch.float16)
        v = torch.randn_like(k)
        from torch.nn.attention import SDPBackend, sdpa_kernel
        for be in (SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.CUDNN_ATTENTION, SDPBackend.MATH):
            def att(be=be):
                with sdpa_kernel(be):
                    return F.scaled_dot_product_attention(q, k, v)
            probe(f'sdpa_{be.name.lower()}_decode', att)

    table('triton_dot', ['input', 'status', 'mma', 'fma'])
    target = GPUTarget('cuda', 75, 32)
    # fp32 twice: tl.dot's default input precision for fp32 is tf32, which Turing lacks; ieee asks for fp32 FMAs
    for ty, prec in (('fp16', 'tf32'), ('bf16', 'tf32'), ('fp8e4nv', 'tf32'), ('fp8e5', 'tf32'), ('i8', 'tf32'),
                     ('fp32', 'tf32'), ('fp32', 'ieee')):
        name = ty + (' ieee' if prec == 'ieee' else '')
        try:
            src = ASTSource(fn=dot_kernel, signature={'a_ptr': f'*{ty}', 'b_ptr': f'*{ty}',
                                                     'c_ptr': '*i32' if ty == 'i8' else '*fp32',
                                                     'BM': 'constexpr', 'BN': 'constexpr', 'BK': 'constexpr',
                                                     'PREC': 'constexpr'},
                            constants={'BM': 64, 'BN': 64, 'BK': 32, 'PREC': prec})
            k = triton.compile(src, target=target)
            ptx = k.asm['ptx']
            row(name, 'compiles', len(re.findall(r'\bmma\.', ptx)), len(re.findall(r'\bfma\.', ptx)))
        except Exception as ex:  # noqa: BLE001 - the error is the record
            row(name, first_line(ex), 'NA', 'NA')


if __name__ == '__main__':
    main()
    sys.exit(0)
