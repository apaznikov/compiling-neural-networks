"""Build-time syntax highlighting for the languages the course shows.

No dependencies: a small regex tokenizer per language that wraps tokens in
<span class="k|t|n|s|c|f|p|v">. Unknown languages are escaped and left plain.
"""
import html
import re

C_KW = r"""if else for while do return break continue switch case default struct class
template typename const constexpr static inline volatile using namespace auto sizeof
__global__ __device__ __host__ __shared__ __restrict__ __forceinline__ unsigned signed
true false nullptr enum union extern goto""".split()
C_TY = r"""void int float double char bool long short half size_t dim3 float2 float4 int4 uint
uint32_t int64_t cudaStream_t cudaEvent_t""".split()
WGSL_KW = r"""fn var let const if else for loop while return break continue struct override
switch case default true false""".split()
WGSL_TY = r"""f32 f16 u32 i32 bool vec2 vec3 vec4 vec2f vec3f vec4f vec3u vec2u vec4u mat4x4f
array atomic ptr storage uniform workgroup read_write read function private""".split()
PY_KW = r"""def return if elif else for while in not and or import from as with class
lambda yield None True False pass break continue try except finally raise is global""".split()
MLIR_KW = r"""func return scf affine linalg arith memref tensor gpu vector for yield
ins outs to step iter_args""".split()
SH_KW = r"""for in do done if then elif else fi while until case esac function export set
cd echo true""".split()
TOY_KW = r"""input output param let def return""".split()
LLVM_KW = r"""define declare ret br label call load store getelementptr inbounds alloca phi icmp fcmp
fadd fsub fmul fdiv add sub mul sdiv shl lshr and or xor select zext sext trunc bitcast
insertelement extractelement shufflevector fneg tail nsw nuw fast align to
""".split()
LLVM_TY = r"""void i1 i8 i16 i32 i64 float double half bfloat ptr x""".split()
C_BI = r"""threadIdx blockIdx blockDim gridDim warpSize""".split()

LANGS = {
    "cuda": dict(kw=C_KW, ty=C_TY, com=r"//[^\n]*|/\*.*?\*/", pre=r"#\s*\w+[^\n]*",
                 fn=True, attr=None, bi=C_BI),
    "c": dict(kw=C_KW, ty=C_TY, com=r"//[^\n]*|/\*.*?\*/", pre=r"#\s*\w+[^\n]*", fn=True, attr=None),
    "js": dict(kw="const let var function return for if else new of in true false null undefined while break continue".split(),
               ty=[], com=r"//[^\n]*|/\*.*?\*/", pre=None, fn=True, attr=None),
    # the course's toy tensor language: Python-like, with built-in tensor functions
    "toy": dict(kw=TOY_KW, ty=[], com=r"#[^\n]*", pre=None, fn=True, attr=None),
    # LLVM IR: %values and @globals, <8 x float> vectors, !metadata
    "llvm": dict(kw=LLVM_KW, ty=LLVM_TY, com=r";[^\n]*", pre=None, fn=False,
                 attr=r"%[\w.]+|@[\w.]+|![\w.]+|#\d+"),
    # x86 and AArch64 assembly as printed by compilers: mnemonic first, registers, comments
    "asm": dict(kw=[], ty=[], com=r"(?:#|//|;)[^\n]*", pre=r"^\s*\.\w+[^\n]*|^\s*[\w.]+:", fn=False,
                attr=r"%?\b(?:[xyz]mm\d+|[re]?[abcd]x|[re]?[sd]i|[re]?[sb]p|r\d+[dwb]?|[xwvqsdz]\d+(?:\.\w+)?|k[0-7])\b",
                extra=[("k", r"(?<=^)[ \t]*[a-z][a-z0-9.]*\b")]),
    "wgsl": dict(kw=WGSL_KW, ty=WGSL_TY, com=r"//[^\n]*", pre=None, fn=True, attr=r"@\w+"),
    "python": dict(kw=PY_KW, ty=[], com=r"#[^\n]*", pre=None, fn=True, attr=r"@[\w.]+"),
    # MLIR: SSA values, block labels and attribute aliases (#gpu.block<x>) are one token each;
    # dialect ops (linalg.add, tt.load) are keywords, !dialect.type names are types
    "mlir": dict(kw=MLIR_KW, ty=["f32", "f16", "i32", "i64", "index", "memref", "tensor"],
                 com=r"//[^\n]*", pre=None, fn=False, attr=r"%[\w#]+|\^\w+|#[\w.]+",
                 extra=[("t", r"![\w.]+"), ("k", r"\b[a-z_]+(?:\.[a-z_]+)+\b")]),
    # PTX: special registers keep their component (%tid.x); bra/ret have no dot suffix
    "ptx": dict(kw=["bra", "ret", "exit"], ty=[], com=r"//[^\n]*", pre=r"\.\w+", fn=False,
                attr=r"@!?%\w+|%\w+(?:\.[xyzw]\b)?"),
    # SASS: cuobjdump prints the address and the encoding as /* ... */ comments
    "sass": dict(kw=[], ty=[], com=r"/\*[^*]*\*/|//[^\n]*", pre=None, fn=False,
                 attr=r"\bU?R\d+\b|\bU?P\d\b|\bU?PT\b|\bRZ\b|\bSR_[\w.]+|\bc\[[^\]]*\]\[[^\]]*\]"),
    # shell: an option starts after a space, so "site-src" or "01-workers" are not options
    "shell": dict(kw=SH_KW, ty=[], com=r"(?<![\w$])#[^\n]*", pre=r"^\$ ", fn=False,
                  attr=r"(?<![\w./-])--?[\w-]+|\$\{[^}]*\}|\$\(|\$\w+|\$[?#@]"),
}


def highlight(code: str, lang: str) -> str:
    spec = LANGS.get(lang)
    if spec is None:
        return html.escape(code)
    parts = [("c", spec["com"]), ("s", r'"(?:\\.|[^"\\])*"' + (r"|'(?:\\.|[^'\\])*'" if lang == "python" else ""))]
    if spec["pre"]:
        parts.append(("p", spec["pre"]))
    if spec["attr"]:
        parts.append(("v", spec["attr"]))
    for kind, pat in spec.get("extra", []):
        parts.append((kind, pat))
    if lang == "shell":  # a number is a whole word: not the 01 of 01-workers/saxpy
        parts.append(("n", r"(?<![\w./-])\d+(?![\w./-])"))
    else:
        parts.append(("n", r"\b(?:0x[0-9a-fA-F]+|\d+\.?\d*(?:[eE][-+]?\d+)?[fuUlL]*)\b"))
    if lang == "ptx":
        parts.append(("k", r"\b[a-z]+(?:\.[a-z0-9]+)+\b"))
    if lang == "sass":
        parts.append(("k", r"\b[A-Z][A-Z0-9]+(?:\.[A-Z0-9]+)*\b"))
    parts.append(("w", r"[A-Za-z_]\w*"))
    rx = re.compile("|".join(f"(?P<{n}{i}>{p})" for i, (n, p) in enumerate(parts)), re.S | re.M)
    kw, ty, bi = set(spec["kw"]), set(spec["ty"]), set(spec.get("bi", []))
    out, pos = [], 0
    for m in rx.finditer(code):
        out.append(html.escape(code[pos:m.start()]))
        kind, text = m.lastgroup[0], m.group()
        if kind == "w":
            nxt = code[m.end():m.end() + 1]
            if text in kw:
                kind = "k"
            elif text in ty:
                kind = "t"
            elif text in bi:
                kind = "v"
            elif spec["fn"] and nxt == "(":
                kind = "f"
            else:
                kind = None
        out.append(f'<span class="{kind}">{html.escape(text)}</span>' if kind else html.escape(text))
        pos = m.end()
    out.append(html.escape(code[pos:]))
    return "".join(out)


if __name__ == "__main__":
    print(highlight('__global__ void k(float* x) { int i = threadIdx.x; // hi\n x[i] = 1.0f; }', "cuda"))
    print(highlight("@compute @workgroup_size(64)\nfn main(@builtin(global_invocation_id) g: vec3u) {}", "wgsl"))


# Listings in these languages wrap long lines instead of scrolling; records, PTX, SASS and plain
# text keep their columns and scroll. A wrapped line continues with a hanging indent: its own
# indent plus HANG columns, which is not a nesting level of the language.
WRAP = {"cuda": 3, "c": 3, "wgsl": 3, "mlir": 3, "js": 3, "llvm": 3, "toy": 2, "python": 2, "shell": 2}


def wrap_lines(markup: str) -> str:
    """Split highlighted markup into one <span class="ln"> per line, its indent in --i.

    The highlighter's spans do not nest, but one may run over several lines (a block comment);
    it is closed at the end of each line and reopened on the next. Each line keeps its newline, so
    the text of the listing (textContent, what Copy takes) is unchanged.
    """
    out, line, open_tag = [], [], None
    def flush(nl):
        text = re.sub(r"<[^>]+>", "", "".join(line))
        ind = len(text) - len(text.lstrip(" "))
        # the indent itself never wraps: a break right after it would leave an empty line
        body = re.sub(r"^((?:<span[^>]*>)?)( +)", r'\1<span class="in">\2</span>', "".join(line))
        out.append(f'<span class="ln" style="--i:{ind}">' + body + ("</span>" if open_tag else "")
                   + ("\n" if nl else "") + "</span>")
    for tok in re.split(r"(<[^>]+>)", markup):
        if tok.startswith("<"):
            line.append(tok)
            open_tag = None if tok.startswith("</") else tok
            continue
        parts = tok.split("\n")
        for k, part in enumerate(parts):
            if k:
                flush(True)
                line = [open_tag] if open_tag else []
            line.append(part)
    flush(False)
    return "".join(out)
