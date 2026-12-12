# Compiling neural networks

An interactive course on how compilers turn neural-network models into fast code, for readers who know Python or
C and matrices but have not studied compilers: what a model asks of a machine, how a graph is captured, a toy
compiler built from the parser up, graph passes, fusion, loop schedules, the polyhedral view, matmul on a CPU,
MLIR and progressive lowering, code generation, GPU code generation with Triton, autotuning, dynamic shapes and
quantisation, attention as a compiler problem, and real compilers side by side. Sixteen chapters, exercises graded
in the browser, a glossary and an instructors' page.

**Read it at <https://apaznikov.github.io/compiling-neural-networks/>**, or in Russian at
<https://apaznikov.github.io/compiling-neural-networks/ru/> (English is the original). Its companion course on the
machine underneath is [GPU from the inside](https://apaznikov.github.io/gpu-from-the-inside/).

One small compiler, `toyc`, runs on every page in the reader's browser (`site-src/js/toyc.js`); a Python twin of it
(`programs/toyc/toyc.py`) is checked against it output for output. Each chapter has three kinds of numbers, and
the pages mark which is which:

- **recorded**: copied from a run of the programs in `programs/` (C, MLIR and the toy compiler on an x86 CPU;
  PyTorch and Triton on an NVIDIA GeForce RTX 2080 Ti), stored in `runs/` with checksums; never typed by hand;
- **model**: computed on the page by a formula, a cost model or the toy compiler, to explain;
- **live**: measured in the reader's browser, in JavaScript, WebAssembly or WebGPU.

## Layout

| Path | Contents |
|---|---|
| `programs/` | The programs behind the recorded numbers: the toy compiler's Python twin and parity check (`toyc/`), loop schedules, polyhedral transformations, matmul, an MLIR pipeline and vectorisation examples (one folder per chapter, `run.sh`), and the GPU programs (`gpu/`, with their own `run.sh`). `programs/README.md` describes every record. |
| `runs/2026-12-12/` | The recorded run the site shows: each program's output (`.tsv`), its standard error and exit status (`.err`), compiler output (MLIR stages, LLVM IR, assembly, Triton IR, PTX, SASS, generated Inductor code), checksums, and `README.md` (CPU) and `GPU.md` (GPU) on how it was made. |
| `site-src/` | The generator (`build.py`, `highlight.py`), page sources (`pages/en/`, `pages/ru/`), widgets (`js/`), the toy compiler (`js/toyc.js`), the style (`css/site.css`), interface strings (`i18n/`), the chapter list, `tools/gen_pred.py`, and `AUTHORING.md` on how a chapter is written. |
| `docs/` | The generated site, served by GitHub Pages: English in `docs/`, Russian in `docs/ru/`. |
| `audit/` | Reviews of the site before publication. |

## Use

Regenerate the site (Python 3, no dependencies):

```sh
python3 site-src/build.py
```

The build refuses to publish if a page is missing in one language, if a code or run file a page quotes does not
exist, if the exercises page's list of predictions is out of date (`python3 site-src/tools/gen_pred.py .`
rewrites it), or if the output contains a local path. The recorded tables reach the widgets through `docs/data.js`.

Serve it locally (fonts load only over http):

```sh
python3 -m http.server -d docs 8765
```

Rerun the CPU programs (clang, Node.js, Python 3 with NumPy, and an LLVM build with MLIR; see
`programs/README.md` for the processors the benchmarks are pinned to):

```sh
cd programs && CC=clang RUN_DATE=$(date +%F) LLVM_BIN=/path/to/llvm/build/bin ./run.sh
```

The GPU programs run in a PyTorch container; `runs/2026-12-12/GPU.md` names the image and how the GPU was passed
in, and `programs/gpu/run.sh` writes the records. A new run lands in `runs/<date>/`; the site always shows the
latest run directory.
