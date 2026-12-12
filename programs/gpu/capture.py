"""Chapter 2: three ways to turn Python into a graph, and where each one stops.

Writes text artifacts (to $OUT):
  gpu_capture_fx_graph.txt     torch.fx.symbolic_trace(MLP).graph
  gpu_capture_fx_code.py       the Python code FX regenerates from that graph
  gpu_capture_export.txt       torch.export.export(MLP) printed
  gpu_capture_fx_branch.txt    symbolic_trace on a function whose branch depends on data
  gpu_capture_export_branch.txt torch.export on the same function
  gpu_capture_explain.txt      torch._dynamo.explain on functions with graph breaks
Everything runs on the CPU: capture does not depend on the device.
"""
import traceback

import torch
import torch.nn as nn

from common import write

torch.manual_seed(0)


class MLP(nn.Module):
    def __init__(self, d_in=128, d_hidden=512, d_out=128):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(d_hidden, d_out)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


def branchy(x):
    # The branch taken depends on the values in x, not on its shape.
    y = torch.sin(x)
    if y.sum() > 0:
        return y * 2
    return y - 1


def with_item(x):
    # .item() moves a value from the tensor to Python; print is a side effect.
    y = torch.relu(x) + 1
    s = y.sum().item()
    print("sum", round(s, 3))
    return y / s


def first_line(ex):
    return "".join(traceback.format_exception_only(type(ex), ex)).strip()


def op_name(op):
    return getattr(op, "__qualname__", None) or getattr(op, "__name__", None) or str(op)


def explain_text(e):
    # The fields of torch._dynamo's ExplainOutput, without the guards and timings, whose
    # printed form holds memory addresses that change from run to run.
    out = [f"Graph Count: {e.graph_count}", f"Graph Break Count: {e.graph_break_count}",
           f"Op Count: {e.op_count}", "Break Reasons:"]
    for i, r in enumerate(e.break_reasons, 1):
        out.append(f"  Break Reason {i}: {r.reason}")
        for fr in r.user_stack:
            out.append(f"    {fr.filename}:{fr.lineno} in {fr.name}: {(fr.line or '').strip()}")
    out.append("Ops per Graph:")
    for i, ops in enumerate(e.ops_per_graph, 1):
        out.append(f"  Graph {i}: " + ", ".join(op_name(o) for o in ops))
    out.append(f"Guards: {len(e.out_guards)}")
    for i, g in enumerate(e.graphs, 1):
        out.append(f"--- graph {i}")
        out.append(g.code.strip())
    return "\n".join(out) + "\n"


def main():
    m = MLP().eval()
    x = torch.randn(32, 128)

    gm = torch.fx.symbolic_trace(m)
    write("gpu_capture_fx_graph.txt", str(gm.graph))
    write("gpu_capture_fx_code.py", gm.code.strip())

    ep = torch.export.export(m, (x,))
    core = ep.run_decompositions()
    write("gpu_capture_export.txt", "=== torch.export.export(MLP)\n" + str(ep)
          + "\n=== .run_decompositions() (Core ATen)\n" + str(core))

    try:
        g = torch.fx.symbolic_trace(branchy)
        text = "traced:\n" + str(g.graph)
    except Exception as ex:  # noqa: BLE001 - the failure is the record
        text = "symbolic_trace(branchy) failed:\n" + first_line(ex)
    write("gpu_capture_fx_branch.txt", text)

    class Branchy(nn.Module):
        def forward(self, x):
            return branchy(x)

    try:
        ep2 = torch.export.export(Branchy(), (x,))
        text = "exported:\n" + str(ep2)
    except Exception as ex:  # noqa: BLE001
        msg = first_line(ex)
        text = "torch.export.export(Branchy) failed:\n" + "\n".join(msg.splitlines()[:25])
    write("gpu_capture_export_branch.txt", text)

    parts = []
    for name, fn in (("branchy", branchy), ("with_item", with_item)):
        torch._dynamo.reset()
        parts.append(f"=== torch._dynamo.explain({name})\n" + explain_text(torch._dynamo.explain(fn)(x)))
    write("gpu_capture_explain.txt", "\n".join(parts))


if __name__ == "__main__":
    main()
