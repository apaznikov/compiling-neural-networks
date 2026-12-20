# Compiling neural networks

An interactive course on how compilers turn neural-network models into fast code, for readers who know Python or
C and matrices but have not studied compilers: what a model asks of a machine, how a graph is captured, a toy
compiler built from the parser up, graph passes, fusion, loop schedules, the polyhedral view, matmul on a CPU,
MLIR and progressive lowering, code generation, GPU code generation with Triton, autotuning, dynamic shapes and
quantisation, attention as a compiler problem, real compilers side by side, automatic differentiation as a graph
transform, and serving language models. Exercises graded in the browser, a glossary and an instructors' page.

**Read it at <https://apaznikov.github.io/compiling-neural-networks/>**, or in Russian at
<https://apaznikov.github.io/compiling-neural-networks/ru/> (English is the original). Its companion course on the
machine underneath is [GPU from the inside](https://apaznikov.github.io/gpu-from-the-inside/).

One small compiler, `toyc`, runs in the reader's browser in most chapters (`site-src/js/toyc.js`); a Python twin of it
(`programs/toyc/toyc.py`) is checked against it output for output by `programs/toyc/parity.py`, whose exit status is
nonzero on any disagreement; records made from now on also carry the sha256 of both files. Each chapter has three kinds of numbers, and
the pages mark which is which:

- **recorded**: copied from a run of the programs in `programs/` (C, MLIR and the toy compiler on an x86 CPU;
  PyTorch and Triton on an NVIDIA GeForce RTX 2080 Ti), stored in `runs/` with checksums; never typed by hand;
- **model**: computed on the page by a formula, a cost model or the toy compiler, to explain;
- **live**: measured in the reader's browser, in JavaScript, WebAssembly or WebGPU.

## Layout

| Path | Contents |
|---|---|
| `programs/` | The programs behind the recorded numbers: the toy compiler's Python twin and parity check (`toyc/`), loop schedules, polyhedral transformations, matmul, an MLIR pipeline and vectorisation examples (one folder per chapter, `run.sh`), and the GPU programs (`gpu/`, with their own `run.sh`). `programs/README.md` describes every record. |
| `runs/2026-12-12/`, `runs/2026-12-20-nn/` | The recorded runs the site shows, one folder per recording session (the second adds the programs of chapters 17 and 18 and a parity run with `grad`): each program's output (`.tsv`), its standard error and exit status (`.err`), compiler output (MLIR stages, LLVM IR, assembly, Triton IR, PTX, SASS, generated Inductor code), checksums, and `README.md` (CPU) and `GPU.md` (GPU) on how it was made. |
| `site-src/` | The generator (`build.py`, `highlight.py`) and the checks it runs over the built site (`gates.py`); page sources (`pages/en/`, `pages/ru/`), widgets (`js/`), the toy compiler (`js/toyc.js`), interface strings (`i18n/`), the chapter list; the styles (see below); tools in `tools/`; and `AUTHORING.md` on how a chapter is written. |
| `docs/` | The generated site, served by GitHub Pages: English in `docs/`, Russian in `docs/ru/`, the earlier print design in `docs/preview/`. |

The site is served in the "SSA notebook" design, a design of its own, dark, with light tokens for readers whose system asks for a light theme (`data-theme="light"` or `"dark"` on `<html>` forces one): `site-src/css/notebook.css` is its whole
stylesheet, and `site-src/css/notebook/<page>.css` replaces each page's own `<style>` block (plus
`<page>.text.json`, rewordings of captions that name a colour or shape of the other design). The earlier print
design (`site-src/css/site.css` with the pages' own `<style>` blocks, light and dark) is built into `docs/preview/`.
| `audit/` | Reviews of the site before publication. |

## Use

Regenerate the site (Python 3, no dependencies):

```sh
python3 site-src/build.py
```

The build writes into a temporary folder beside `docs/` (`.docs-build/`), runs every check on what it wrote, and
only then swaps it in; a refused build prints its reasons, exits 1 and leaves `docs/` as it was. It refuses when:

- a page exists in one language only, or a file a `<codefile>` or `<runlog>` names is missing, or a quoted line
  range does not exist;
- a design file is missing (`css/notebook/<page>.css`), or a rewording in `css/notebook/<page>.text.json` no longer
  matches exactly one place;
- any written file (pages, scripts, `data.js`, styles) contains a local path, or matches a pattern of
  `.leak-patterns` at the repository root (one regular expression per line; not committed, since it names hosts;
  without it the build says so and runs only the generic patterns);
- a link points to a missing file or anchor, a page loads a script that does not exist, or a page repeats an id;
- a Predict block has no id, shares an id with another page, has no Russian twin, or has a different answer in
  Russian; an element's `data-gate` names a Predict that is not on its page;
- the exercises page's list of predictions differs from the pages, or `tools/gen_pred.py` reports any warning
  (`python3 site-src/tools/gen_pred.py .` rewrites the list);
- the published run's `SHA256SUMS` or `GPU_SHA256SUMS` does not verify, or a program's `.err` records a nonzero exit.

The recorded tables reach the widgets through `docs/data.js`. Environment variables: `OUT_DIR=<folder>` builds
into that folder instead of `docs/` (and skips the preview); `STYLE=site` builds the print design as the main one;
`PREVIEW=1` marks a build as the preview (the default build of `docs/` runs it itself into `docs/preview/`);
`PARTIAL=1` skips missing pages while chapters are being written.

Tools in `site-src/tools/`, none of them run by the build except `gen_pred.py --check`:

- `gen_pred.py ROOT [--check]`: the exercises page's list of Predict blocks, read as the served design shows them;
- `smoke.py [docs] [--page P] [--live]`: drives the built site in headless Chromium (Playwright) and fails on page
  errors, a crash line, horizontal scroll at 320 px, or an answer visible before its Predict;
- `style_lint.py [docs]`: counts habits of machine-written prose per page, for comparing a page before and after a
  rewrite; it never fails a build;
- `facts_diff.py save|diff docs FILE`: the numbers, code tokens and links of every built page, compared with a saved
  baseline, so that a rewrite cannot lose a fact unnoticed.

`python3 site-src/gates.py --selftest`, `smoke.py --selftest`, `style_lint.py --selftest` and
`facts_diff.py --selftest` plant a defect of each kind and expect their check to fire.

Serve it locally (fonts load only over http):

```sh
python3 -m http.server -d docs 8765
```

Rerun the CPU programs (clang, Node.js, Python 3 with NumPy, and an LLVM build with MLIR; see
`programs/README.md` for the processors the benchmarks are pinned to):

```sh
cd programs && CC=clang RUN_DATE=$(date +%F) LLVM_BIN=/path/to/llvm/build/bin ./run.sh
```

The toy compiler's parity record can be checked again without rerunning it:
`python3 programs/toyc/parity.py --check-tsv runs/<date>/toyc_parity.tsv` lists every disagreement in it (exit 1 if
any); with `--require-current` it also exits 2 when the record was made from other versions of `toyc.js` or `toyc.py`
than the current ones.

The GPU programs run in a PyTorch container; `runs/2026-12-12/GPU.md` names the image and how the GPU was passed
in, and `programs/gpu/run.sh` writes the records. A new run lands in `runs/<date>/`. The build reads every run directory: a later one adds files beside the earlier
ones, and a file name found in several comes from the oldest, so that a page keeps the record it was written for (a
rerun is reached by its dated path, `runs/<date>/<file>`, and as `REC["<stem>@<date>"]`). A directory that holds only
a pre-registration (`.md` files) is skipped until its records arrive. The parity gate reads the newest
`toyc_parity.tsv` and requires its `grad_check` rows to be `ok`.
