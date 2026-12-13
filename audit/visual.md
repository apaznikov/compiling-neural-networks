# Visual audit before publication

Scope: every page of the built site, English and Russian (20 pages each: the landing page, 16
chapters, exercises, instructors, glossary), at 1280 px and 390 px wide, light and dark theme;
the print view; `site-src/css/site.css`, `site-src/js/common.js`, the toy compiler's drawing
(`TC.draw` in `site-src/js/toyc.js`), the `<style>` blocks of the pages and the drawing code in
`site-src/js/*.js`. Prose, facts, numbers, data logic, `programs/` and `runs/` were not touched;
content issues belong to `audit/content.md`. The exercises and instructors pages were being
written while this audit ran: they were checked read-only, and their issues are listed at the end.

## How it was checked

- The site was built into a scratch directory with `OUT_DIR=… PARTIAL=1 python3 site-src/build.py`
  and served over http. A script drove headless Chromium through the DevTools protocol (a real
  390 px viewport through device-metrics emulation, not a clamped window): every page, both
  languages, at 390 and 1280 px, with `prefers-color-scheme` light and dark (152 loads before the
  fixes, 160 after, when the instructors page had appeared). For each load it took a full-page
  screenshot and measured, after fonts had loaded:
  - horizontal overflow (`scrollWidth > innerWidth`) and any element whose right edge passes the
    viewport outside a scrolling container;
  - text that spills out of its box (buttons, cells, key figures, bar rows, headings);
  - every visible text node below 13 px, and the computed font family of every text node;
  - the contrast ratio (WCAG formula) of every text node against the first opaque ground behind it;
  - runtime spans, tables and code boxes left empty, and text containing `undefined`, `NaN`,
    `null`, `[object` or an unfilled `{0}`;
  - SVG text boxes that overlap each other or leave their SVG; SVGs and canvases that are empty or
    under 24 px;
  - `<pre>` blocks without highlighting, and code lines wider than their box;
  - elements with a pointer cursor that cannot take keyboard focus;
  - band order, and script exceptions and console errors.
- Every SVG and canvas was cut out of the screenshots and looked at as contact sheets, at both
  widths and in both themes; tall pages were cut into strips and read.
- The build-time highlighter's output was dumped token class by token class for every code box
  (C, Python, MLIR, toy, shell, JS, and the run records in asm, LLVM, PTX, SASS, MLIR) and read.
- `TC.draw` was exercised outside the browser on five programs × every pipeline stage × four
  option sets × four sizes (560 drawings) to check the new edge routing for NaN, missing edges
  and exceptions.
- Pages were printed to A4 PDF through the DevTools protocol in both themes and rendered.
- Scripts were read for animation (`setInterval`, `requestAnimationFrame`, smooth scrolling) and
  their use of `G.RM` (`prefers-reduced-motion`).

## Result in short

The site was consistent in its bones before the audit: no horizontal overflow at 390 px on any
page, no script exception or console error on any load, the same hero (eyebrow, title, lead, a
picture in a `.panel.mark`), the same band order (hero, blue hook band, then plain and alternate
bands), the same Predict / Think / reveal markup in all 16 chapters, the shared tags, bars and
key figures, and both languages using Jost and IBM Plex Mono only. Red, blue and yellow keep their
meanings in every chart (red slow or studied, blue fast or the answer, yellow model values and
inputs, black text on yellow). Every animation is started by the reader and respects
`prefers-reduced-motion`.

The problems were where several authors solved the same thing alone, and in the shared drawing
code: graph edges running under nodes in single-column chains, labels colliding with lines and
markers at phone width, key figures and bar values wider than their boxes, the yellow corner
square covering pictures, the yellow focus ring that cannot be seen on the paper, red text just
under 4.5:1 on the alternate band, runtime highlighting lost when a widget rewrote the same text,
and a print view where white-on-fill text vanished.

## Problems found and what was done

### Graphs drawn by `TC.draw`

1. **Edges hidden behind nodes.** Every edge was a straight line from the bottom of one node to
   the top of the other, drawn before the nodes. In a single-column chain (every graph on the
   course's pages is mostly one) an edge that skips rows ran under the nodes between: in attention's
   fused graph `q → @` ran under `transpose`, `× 0.125 → −` under `max`, `exp → ÷` under `sum`, and
   `v → @` crossed `exp`, `sum` and `÷`; the same in the landing page's hero, fusion, passes (DCE),
   compilers (layer norm), workshop and capture graphs. A reader could not tell which node an edge
   came from. *Fixed* in `TC.draw` (`toyc.js`): an edge is still a straight line when that line is
   clear. When it would run under another node it goes round: down a free lane beside the nodes it
   would cross, leaving a node in that column from its side and entering one from its side, with
   slightly rounded corners; from a node outside the column it bends out of its bottom and into its
   target's top. Candidate routes are sampled against every node box and the clearer one wins; a line
   that only grazes a corner stays straight; lanes that would overlap vertically are spread 9 px
   apart; lanes keep clear of the red kernel frames and of the `k1…` labels. Ghost (dashed) nodes are
   not obstacles, because edges stay visible through them. Only the route changes: every edge still
   joins the same two nodes, nodes keep their places, colours and labels. Checked on 560 drawings
   (no NaN, no missing edge) and on every graph of the site at both widths and in both themes.
2. **Kernel labels on the kernel frame.** `k2`, `k4` were drawn at 6 px from the node, on the
   5 px red frame that is drawn 9 px out. *Fixed:* labels at 16 px.
3. **Clickable graph nodes could not be reached from the keyboard** (toy compiler chapter,
   workshop). *Fixed:* with `onPick` each node is `tabindex="0" role="button"` and takes Enter and
   Space; focus returns to the node after the redraw.

### Charts and layout

4. **Labels colliding or clipped** (seen on the contact sheets; most were not caught by the text
   box check because they collide with lines and markers, not with other text). *Fixed:*
   - codegen, SLP picture at 390 px: `c00 += a0·b0` was wider than its cell and every cell's text ran
     into its neighbours'. A narrow cell now puts the text on two lines.
   - matmul hero: the recorded values (`45.1`, `95.2` …) were crossed by the dashed 1-core / 8-core peak
     lines, worst at 390 px. Values sit on a plate of the panel colour.
   - matmul roofline at 390 px: the slanted `L1 → registers: 294 GB/s` label ran into the ceiling
     labels. A chart narrower than 560 px keeps only `294 GB/s` on the slope (the axis title names
     L1 ↔ registers).
   - matmul recorded chart: the first points sat on the `100` tick label, and the `147` / `1,178`
     peak labels under the n = 256 points. Points start 14 px inside the plot; peak labels moved
     between the first two n.
   - attention IO chart: `300 KiB` under the last marker, `0` on the axis, `1 GB` against the first
     point, `naive` crossed by the yellow curve. End points 12 px inside, labels moved, `naive` drawn
     on top on a plate.
   - attention recorded chart: first points on the `100 µs` label; the `S` axis title clipped at the
     bottom. Inner margin, bottom margin 34 → 44 px.
   - demands batch chart: the ridge labels were drawn before the curves and crossed by them; the last
     tick `10,000` touched the edge. Labels drawn last (with halo); last tick ends at the edge.
   - schedules reuse histogram at 390 px: value labels (`1,984`) and ticks (`128+256+1st`) wider than
     the bars ran together; the Russian axis title ran out of the SVG. Labels of odd bins are staggered
     when bars are narrow; a title too long for the width breaks after its comma.
   - polyhedral iteration spaces: the rotated `j →` / `c2 →` axis labels were cut at the left edge.
   - shapes memory plan: `336 KiB` cut at the left edge (left margin 58 → 66 px).
   - `svg .lb` (halo) 4 → 6 px, so it covers a line passing between two glyphs.
5. **Yellow corner square covering pictures.** The 44 px `.panel.mark::before` reached 19–27 px into
   the panel's content: it covered stage 8 of the compilers pipeline (1280 px), a point of the
   polyhedral hero and the roof of the demands roofline (390 px). *Fixed* in `site.css`: the square is
   32 px and a marked panel's content starts below it (`padding-top:34px`).
6. **Key figures wider than their box.** In three-across strips the values overflowed: attention
   `68.7 GFLOP`, codegen `1 + 2 + 2` (217 px in 180). *Fixed* in `site.css`: `.kv div` is a
   size container and `.kv b` is at most `16cqi`, about ten characters' width; wide boxes are
   unchanged.
7. **Bar rows.** Values wider than the fixed value column (`54.4 TFLOP/s`, `6 · 48.0 MiB`: 94 px
   in 77–91) and unbreakable labels (`skewed_interchange`, `repro/fuse_order`, Russian
   `нормализация слоя`) running into the bar. The column must stay fixed for the bars to remain
   comparable from row to row. *Fixed:* value column 6.5/5.5 em → 7 em at both widths; labels may
   break anywhere.
8. **Long tags.** `model: estimate from bytes and operations` (landing page, 390 px) ran past its
   panel because tags were `nowrap`. *Fixed:* a tag is still one box, but wraps inside it when it is
   wider than its container.
9. **Russian title on the landing page** (1280 px): `Компиляция` at 84 px was 512 px wide in a
   459 px column and ran under the hero picture. *Fixed* in the page style (both languages, the
   rule is keyed on `html[lang=ru]`): 40–70 px for Russian.
10. **Empty chart without a word**: autotune's model-fit chart was a blank 300 px panel until a run,
    while the race chart beside it says what will appear. *Fixed:* it shows the page's existing
    `costNeed` sentence until it has data.
11. **Horizontal overflow at 390 px**: none on any page, language or theme, before and after. Wide
    tables, code and stacked tables scroll or stack inside their containers.
12. **Empty runtime spans**: the 38 empty elements found are all filled by a reader's action (live
    runs, error lines, logs, picks) or are bars drawn as empty `<i>` elements. The `NaN` hits are the
    prose about NaN. Nothing was unfilled by mistake.

### Colour and contrast

13. **Red and ochre text under 4.5:1 on the alternate band** (light theme): red `#c8291a` measured
    4.45:1 on `--s1` (capture's compile counts, demands' table, chapter labels on the exercises page);
    the ochre `--yt` `#8a6400` 4.32:1 (compilers' ◐ marks). *Fixed* by darkening only the light halves:
    `--r` → `#bd2618` (4.89:1 on `--s1`, 5.39:1 on the paper, white on it 6.08:1), `--yt` and `--ht` →
    `#7d5d00` (4.91:1). Hues are unchanged; the dark theme is untouched; the favicon keeps the old red.
14. Other tokens, measured: ink on yellow 10.8:1; white on blue 7.8:1, on red 6.1:1; in the dark
    theme dark text on the light red, blue and yellow 6.1, 6.8 and 13.2:1, and every chart and widget
    uses `--on`/`--ony` for text on fills (checked in the screenshots, e.g. gpu's pipeline chips);
    `--mut` ≥ 5.7:1 on every ground in both themes; every highlight class ≥ 5.1:1 on the code ground in
    both themes. The only text under 4.5:1 left is mlir's `·` placeholders for zero entries (`--ln2`,
    decorative).
15. **Meaning of red, blue and yellow**: held in every chart and legend: red for the naive, slow
    or memory-bound case, blue for the optimised, fast or compute-bound case, yellow for inputs,
    parameters, model values and marked nodes with black text. See Open items for `TC.draw`'s
    kernel colours.

### Code and highlighting

16. **Runtime highlighting lost when a widget rewrote the same text.** `common.js` skipped a `<pre>`
    whose text was unchanged since its last highlight, but a widget that writes the same text again
    with `textContent` replaces the highlighted markup: compilers' TorchScript box (`#tsO`), fusion's
    kernel code (`#kC`) and others came out plain on some loads. *Fixed:* the skip applies only while
    the highlighter's own `<code>` element is still in place; spans a widget wrote itself are still
    left alone, and there is no observer loop.
17. Build-time highlighting (dumped and read): correct for every language used, including the run
    records. Long lines scroll inside the code box (no wrapping on screen); every build-time code box
    has its Copy button.

### Keyboard, focus and motion

18. **Focus ring invisible on the paper.** The ring was a 3 px yellow outline: 1.55:1 against the light
    paper, under the 3:1 a focus indicator needs, and invisible on yellow buttons and key figures.
    *Fixed* in `site.css`: an ink outline 3 px out with a yellow band inside it (`box-shadow`),
    for buttons, links, inputs, `summary` and anything with `tabindex`; on SVG nodes only the ink outline
    shows (checked in a screenshot). The three page-level focus styles (compilers' pipeline stages,
    passes' stage buttons, mlir's annotated parts) follow the same rule.
19. **Pointer-only controls.** *Fixed:* toy compiler and workshop graph nodes (above); shapes' integer
    matmul table rows (`tabindex`, Enter/Space); the C-tile picker in mlir (focusable, arrow keys move
    the tile); the iteration points of the polyhedral hero (the SVG takes focus, arrow keys walk the
    points, Escape lets go). Compilers' overview rows repeat the compiler buttons above them and were
    left as they are.
20. **Reduced motion**: every timed animation (attention, codegen, gpu, matmul, mlir, passes,
    polyhedral, schedules) starts on a button and either jumps to the end or slows down under
    `G.RM`; smooth scrolling is off under it; the CSS turns off transitions and animations. No change.

### Print

21. Printed to A4 before the fixes: the blue band's text, the footer and the `recorded`/`live` tags
    printed white or near-white on white paper (backgrounds are not printed), Predict blocks lost
    their options (every `.btn` was hidden), and a dark-scheme browser kept the dark tokens.
    *Fixed* in `site.css`: print forces the light tokens, turns text on fills to ink, keeps the answer
    options, hides the other buttons, lets code wrap without a height limit, avoids breaks inside
    panels, callouts, code boxes and table rows, and keeps the landing page's three shapes, the first
    key figure and the corner square in colour.

## Files changed

- `site-src/css/site.css`: `--r`, `--yt`, `--ht` light values; `.panel.mark` square and padding;
  `.kv` container cap; `.br` value column and label wrapping; `.tag` wrapping; `svg .lb` halo; focus
  ring; print rules.
- `site-src/js/toyc.js`: `TC.draw` edge routing, kernel-label position, keyboard access for picked
  nodes.
- `site-src/js/common.js`: runtime highlighting fix.
- `site-src/js/{attention,autotune,codegen,demands,matmul,mlir,polyhedral,schedules,shapes}.js`:
  label positions, margins, plates and keyboard handlers as listed above.
- `<style>` blocks of `site-src/pages/{en,ru}/{index,compilers,passes,mlir}.html` (EN and RU kept
  identical). No prose, numbers, ids or data logic were changed. `docs/` was not regenerated:
  run `python3 site-src/build.py` to publish the fixes.

## Open items

- **Kernel colours in `TC.draw`** alternate red and blue by kernel index. That is a categorical use of
  the two colours that elsewhere mean slow and fast; a reader may read a red kernel as a slow one.
  The captions say what the colours are ("the red frames are kernels"), and changing them would change
  every graph figure; left for the authors to decide.
- **Key-figure size variants**: page styles set their own `.kv b` sizes (passes and attention 20–28 px,
  shapes and fusion 20–26 px, demands 18–24 px) against the shared 26–38 px. They were overflow
  workarounds; with the container cap of item 6 they could be dropped for one size.
- **attention's recorded chart**: the `OOM` mark at S = 16384 sits next to the other methods' last
  points at the top right; legible, not separated.
- **codegen's assembly panes** (`#vAs`, `#vAv`) are plain text with their own highlighted-line markup;
  the runtime highlighter has no assembly mode, and adding one would fight the widget's spans.
- **Polyhedral points** are reachable with the arrow keys in index order, not spatially.

## Addendum after the extras pages

- The header gained a third link (Instructors). Measured through the DevTools protocol at 540, 640,
  760, 900, 1000, 1100 and 1280 px in both languages: the header's content never exceeds its box
  and the page never scrolls sideways; below 520 px the links are hidden as before, and the chapter
  strip gives way first at intermediate widths.
- Exercises and instructors were checked with the same script as the chapters: no overflow,
  console errors, small text, contrast or keyboard findings. The one finding, the Russian Copy
  button squeezed by a long code-box label at 390 px, is fixed in the shared CSS (the button keeps
  its width).
- Page styles raised from 12 to 13 px on compilers, capture, mlir and autotune; one 12.5 px
  superscript on autotune remains, intended.

## Figure audit (13 Dec)

Every figure on the twenty pages was checked at 1280 and 390 px, light and dark, EN and RU, in the
first, a middle and the last state of its controls, against one rule: the design never gets in the
way of reading a figure. Checks: text of at least 12 px on screen, contrast of at least 4.5:1
against what is really behind the text, no label on a line, point, shape or another label, nothing
clipped, no edge through a node, every colour named in the figure or its caption, axes with titles
and units.

What changed across the site:

- Colour meaning is one scheme: red is slow, eager, illegal or evicted; blue is fast or compiled;
  yellow is the current item or a highlight; grey is a reference. Kernel nodes in the graph drawer
  alternate blue and ink instead of red and blue; kernel frames stay red.
- The graph drawer (`TC.draw`): each node is as wide as its own row allows; kernel frames sit in
  the space between rows and are drawn piece by piece when a kernel's nodes are not adjacent;
  edges leave and enter vertically, at separate ports, and go round nodes; labels shrink to 12 px
  and are condensed only when measured wider than their node; graph figures grow with their rows.
- Label halos take the colour of the surface the figure sits on.
- Bar labels on phones take their own line above the bar.
- Charts gained axis titles, direct series labels, legends that show line and marker, and scales
  that keep every value inside the plot (a logarithmic scale where one value flattened the rest).
- Assembly panes in chapter 10 are highlighted.

Left as is: the cache canvas at 390 px reads as a density map (4 px cells); 16-lane vector views on
phones drop a three-digit index; two capture graphs at n = 8 are readable but busy.
