/* Chapter 16: the workshop. The whole toy compiler on one page: an editor with examples, saved
   state and a shareable link; a toggle for every pass and fusion rule; the graph at each stage;
   SSA, pass logs, cost, memory plan and the JS, C and WGSL the compiler emits; a Run button that
   checks the generated JS (and, with WebGPU, the WGSL on the GPU) against the interpreter.
   Then exercises checked live, the architecture of toyc with the source of each function, a
   verifier for the graph invariants, the host side of a GPU run, and three ways to extend the
   compiler: a new op (described), a new pass (written and run here), a new backend (NumPy).
   Built on window.TC only; nothing in toyc.js is changed. */
{
const {$, esc, nf, seg, safe, lang, store, timeCPU, gpu, timeIt, pass, answered} = window.G, TC = window.TC;
const ru = lang === 'ru';
const L = ru ? {
  presets: ['Полносвязный слой', 'Двухслойная сеть', 'Нормализация слоя', 'Голова внимания', 'Мусор и константы', 'Повторы'],
  passes: {fold: 'свёртка констант', simplify: 'упрощение', cse: 'CSE', dce: 'DCE', decompose: 'разложение', fuse: 'слияние'},
  fopts: {epilogue: 'эпилог matmul', prologue: 'пролог редукции', elementwise: 'поэлементные цепочки'},
  stage: {source: 'исходный', fold: 'свёртка констант', simplify: 'упрощение', cse: 'CSE', dce: 'DCE', decompose: 'разложение', fuse: 'слияние'},
  tabs: ['SSA', 'Журнал проходов', 'Стоимость', 'План памяти', 'JavaScript', 'C', 'WGSL'],
  ok: (n, m, k) => `Разобрано. Операций в тексте: ${n}${m !== n ? ` (после разложения: ${m})` : ''}; ядер после выбранных проходов: ${k}.`, lnGate: 'после ответа на вопрос ниже', lnTab: 'Номера ядер и эта вкладка появятся после ответа на вопрос ниже.', lnDisp: 'План запусков для нормализации слоя появится после ответа на вопрос выше.', lnFig: 'Рамки ядер и их номера появятся после ответа на вопрос ниже.', line: 'строка', goLine: 'К строке',
  undo: 'Отменить', redo: 'Вернуть', share: 'Скопировать ссылку', reset: 'Сбросить', copied: 'Ссылка скопирована. Состояние мастерской записано в ней после #.', copyFail: 'Скопируйте адрес из строки браузера, состояние уже записано в нём.',
  kv: ['ядер', 'ФЛОП', 'байт через память', 'промежуточных байт'], base: 'без проходов', now: 'с выбранными',
  pick: 'Выберите узел в графе, чтобы увидеть его здесь таким, каким его видят проходы.',
  noLog: 'проход ничего не изменил', notes: 'Замечания генератора кода',
  needDec: 'В графе остались softmax или mean. Генератор кода знает только примитивные операции, поэтому перед генерацией применено разложение (и слияние, если оно включено).',
  dead: ids => `Значения ${ids} мёртвые, потому что их никто не читает и они не выходы. Сгенерированный код всё равно вычисляет их и пишет в память, тратя ядра, ФЛОП и байты, которые никому не нужны. Включите DCE и сравните стоимость.`,
  kH: ['ядро', 'вид', 'операции', 'ФЛОП', 'байты', 'ФЛОП на байт'], total: 'всего',
  pH: ['буфер', 'байт', 'значения'], naive: 'без повторного использования', planned: 'по плану', planSave: p => `План экономит ${p} % памяти под записанные значения.`,
  run: 'Запустить JS', runGPU: 'Запустить WGSL на GPU', running: 'Считаю…',
  tInt: 'интерпретатор', tBase: 'JS без проходов', tGen: 'JS с проходами', diff: 'расхождение', verdict: (d, ok) => ok ? `Совпадает с интерпретатором. Наибольшее расхождение, ${d}, — округление float32.` : `НЕ совпадает с интерпретатором: расхождение ${d}.`,
  genErr: m => `Сгенерированный код упал: ${m}`, parseFirst: 'Сначала исправьте ошибку в программе.',
  gpuNo: 'WebGPU в этом браузере недоступен, поэтому WGSL выше можно прочитать, но не запустить. Остальная мастерская работает.',
  gpuRes: (k, g, d, t, ok) => `Ядер: ${k}, рабочих групп всего: ${g}. ${ok ? 'Совпадает' : 'НЕ совпадает'} с интерпретатором: расхождение ${d}. Время одного прогона на GPU: ${t}.`,
  gpuErr: m => `Ошибка WebGPU: ${m}`, wgslErr: (k, l, m) => `WGSL ядра ${k}, строка ${l}: ${m}`,
  ex: ['не выполнено', 'выполнено'], exLoad: 'Загрузить это решение',
  exS: [(o, k) => `сейчас: операций ${o}, ядер со всеми проходами ${k}`, (a, b) => `сейчас: ${a} ФЛОП без CSE, ${b} с CSE`, (p, n) => `сейчас: план ${p} из ${n} байт`, f => `сейчас: свёрнуто операций: ${f}`],
  vH: ['стадия', 'номера = позиции', 'аргументы раньше', 'выходы есть', 'формы', 'мёртвых узлов', 'ядра у всех'],
  passRun: 'Вставить проход и запустить', passAt: ['после fold', 'после cse', 'перед fuse'],
  pk: [['вернул {g, log}', 'не вернул {g, log}'], ['вход не изменён', 'проход изменил свой вход (g0)'], ['граф проходит проверку', 'граф не проходит проверку'], ['результат совпадает с интерпретатором', 'результат не совпадает с интерпретатором']],
  passErr: m => `Проход бросил исключение: ${m}`, passLog: 'Журнал вашего прохода', passNone: '(пусто: проход ничего не нашёл)',
  dispH: ['ядро', 'операции', 'потоков', 'групп по 64', 'буферы (r — чтение, w — запись)'],
  src: 'Исходный текст функции, как его возвращает Function.prototype.toString:',
  tw: ['без слияния', 'со слиянием'],
} : {
  presets: ['Dense layer', 'Two-layer MLP', 'Layer norm', 'Attention head', 'Clutter and constants', 'Repeats'],
  passes: {fold: 'constant folding', simplify: 'simplify', cse: 'CSE', dce: 'DCE', decompose: 'decompose', fuse: 'fusion'},
  fopts: {epilogue: 'matmul epilogue', prologue: 'reduction prologue', elementwise: 'elementwise chains'},
  stage: {source: 'source', fold: 'constant folding', simplify: 'simplify', cse: 'CSE', dce: 'DCE', decompose: 'decompose', fuse: 'fusion'},
  tabs: ['SSA', 'Pass log', 'Cost', 'Memory plan', 'JavaScript', 'C', 'WGSL'],
  ok: (n, m, k) => `Parsed. Operations as written: ${n}${m !== n ? ` (after decomposition: ${m})` : ''}; kernels after the selected passes: ${k}.`, lnGate: 'after you answer the Predict below', lnTab: 'Kernel numbers and this tab appear after you answer the Predict below.', lnDisp: 'The dispatch plan for layer norm appears after you answer the Predict above.', lnFig: 'Kernel frames and their numbers appear after you answer the Predict below.', line: 'line', goLine: 'Go to line',
  undo: 'Undo', redo: 'Redo', share: 'Copy link', reset: 'Reset', copied: 'Link copied. The workshop state is in it, after the #.', copyFail: 'Copy the address from the browser bar, which already holds the state.',
  kv: ['kernels', 'FLOPs', 'bytes through memory', 'intermediate bytes'], base: 'no passes', now: 'selected passes',
  pick: 'Pick a node in the graph to see it here as the passes see it.',
  noLog: 'the pass changed nothing', notes: 'Notes from the code generator',
  needDec: 'The graph still holds softmax or mean. The code generator knows only primitive operations, so decomposition (and fusion, if it is on) was applied before generating code.',
  dead: ids => `The values ${ids} are dead, because nothing reads them and they are not outputs. The generated code still computes them and writes them to memory, spending kernels, FLOPs and bytes nobody needs. Turn DCE on and compare the cost.`,
  kH: ['kernel', 'kind', 'operations', 'FLOPs', 'bytes', 'FLOP per byte'], total: 'total',
  pH: ['buffer', 'bytes', 'values'], naive: 'no reuse', planned: 'planned', planSave: p => `The plan saves ${p} % of the memory for written values.`,
  run: 'Run the JS', runGPU: 'Run the WGSL on the GPU', running: 'Running…',
  tInt: 'interpreter', tBase: 'JS, no passes', tGen: 'JS, with passes', diff: 'difference', verdict: (d, ok) => ok ? `Agrees with the interpreter. The largest difference, ${d}, is float32 rounding.` : `DISAGREES with the interpreter: difference ${d}.`,
  genErr: m => `The generated code failed: ${m}`, parseFirst: 'Fix the error in the program first.',
  gpuNo: 'WebGPU is not available in this browser, so the WGSL above can be read but not run. The rest of the workshop works.',
  gpuRes: (k, g, d, t, ok) => `${k} kernel${k === 1 ? '' : 's'}, ${g} workgroup${g === 1 ? '' : 's'} in all. ${ok ? 'Agrees' : 'DISAGREES'} with the interpreter: difference ${d}. One run on the GPU: ${t}.`,
  gpuErr: m => `WebGPU error: ${m}`, wgslErr: (k, l, m) => `WGSL of kernel ${k}, line ${l}: ${m}`,
  ex: ['not yet', 'done'], exLoad: 'Load this solution',
  exS: [(o, k) => `now: ${o} operations, ${k} kernel${k === 1 ? '' : 's'} with every pass`, (a, b) => `now: ${a} FLOPs without CSE, ${b} with it`, (p, n) => `now: plan ${p} of ${n} bytes`, f => `now: ${f} operation${f === 1 ? '' : 's'} folded`],
  vH: ['stage', 'ids = positions', 'arguments earlier', 'outputs exist', 'shapes', 'dead nodes', 'every op has a kernel'],
  passRun: 'Insert the pass and run', passAt: ['after fold', 'after cse', 'before fuse'],
  pk: [['returned {g, log}', 'did not return {g, log}'], ['input left unchanged', 'the pass changed its input (g0)'], ['graph passes the verifier', 'the verifier rejects the graph'], ['result agrees with the interpreter', 'the result disagrees with the interpreter']],
  passErr: m => `The pass threw: ${m}`, passLog: 'Your pass\'s log', passNone: '(empty: the pass found nothing)',
  dispH: ['kernel', 'operations', 'threads', 'groups of 64', 'buffers (r read, w write)'],
  src: 'The function\'s source, as Function.prototype.toString returns it:',
  tw: ['unfused', 'fused'],
};

const PRE = [
`${ru ? '# один полносвязный слой' : '# one dense layer'}
input x[64, 128]
param W[128, 256]
param b[256]
h = relu(x @ W + b)
output h`,
`${ru ? '# двухслойный перцептрон' : '# a two-layer perceptron'}
input x[32, 64]
param W1[64, 128]
param b1[128]
param W2[128, 10]
h = gelu(x @ W1 + b1)
y = softmax(h @ W2, axis=1)
output y`,
`${ru ? '# нормализация слоя по каждой строке' : '# layer normalisation over each row'}
input x[64, 256]
param g[256]
param s[256]
mu = mean(x, axis=1)
d = x - mu
v = mean(d * d, axis=1)
y = d / sqrt(v + 0.00001) * g + s
output y`,
`${ru ? '# одна голова внимания' : '# one attention head'}
input q[64, 32]
input k[64, 32]
input v[64, 32]
p = softmax(q @ k.T * 0.17677, axis=1)
o = p @ v
output o`,
`${ru ? '# работа, которую проходы могут убрать' : '# work the passes can remove'}
input x[64, 64]
scale = 2 * 0.5
a = relu(relu(x)) * scale + 0
unused = exp(x) * 3
y = -(-a) / 1
output y`,
`${ru ? '# одно и то же подвыражение трижды' : '# the same subexpression three times'}
input x[64, 128]
param W[128, 128]
a = tanh(x @ W)
b = tanh(x @ W)
y = a * b + tanh(x @ W)
output y`];
const PASSES = ['fold', 'simplify', 'cse', 'dce', 'decompose', 'fuse'], FOPTS = ['epilogue', 'prologue', 'elementwise'];
const DEF = () => ({src: PRE[1], on: Object.fromEntries(PASSES.map(p => [p, true])), fo: Object.fromEntries(FOPTS.map(p => [p, true]))});

/* ---------- state: location.hash, then this browser's store, then the default ---------- */
const enc = s => btoa(unescape(encodeURIComponent(JSON.stringify(s)))).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
const dec = h => { try { const s = JSON.parse(decodeURIComponent(escape(atob(h.replace(/-/g, '+').replace(/_/g, '/'))))); return s && typeof s.src === 'string' ? s : null; } catch (e) { return null; } };
function fixState(s) { const d = DEF(); return {src: s.src, on: {...d.on, ...(s.on || {})}, fo: {...d.fo, ...(s.fo || {})}}; }
let S = fixState((location.hash.startsWith('#w=') && dec(location.hash.slice(3))) || store('workshop') || DEF());
let saveT = 0;
function save() { clearTimeout(saveT); saveT = setTimeout(() => { store('workshop', S); history.replaceState(null, '', '#w=' + enc(S)); }, 300); }
window.addEventListener('hashchange', () => { const s = location.hash.startsWith('#w=') && dec(location.hash.slice(3)); if (s) { S = fixState(s); src.value = S.src; drawToggles(); rebuild(); } });

/* ---------- the editor: a gutter with line numbers, native undo, errors with their line ---------- */
const src = $('src'), gut = $('gut');
src.value = S.src;
function gutter(errLine) {
  const n = src.value.split('\n').length;
  gut.innerHTML = Array.from({length: n}, (_, i) => `<span${i + 1 === errLine ? ' class="e"' : ''}>${i + 1}</span>`).join('\n');
  gut.scrollTop = src.scrollTop;
}
src.addEventListener('scroll', () => { gut.scrollTop = src.scrollTop; });
function replaceText(t) {   // through the editing commands, so that Ctrl+Z (and the Undo button) can bring the old text back
  src.focus(); src.select();
  let ok = false; try { ok = document.execCommand('insertText', false, t); } catch (e) { ok = false; }
  if (!ok || src.value !== t) src.value = t;
  src.setSelectionRange(0, 0); src.scrollTop = 0;
  onEdit();
}
seg($('pre'), L.presets, -1, i => replaceText(PRE[i]));
$('undo').textContent = L.undo; $('redo').textContent = L.redo; $('share').textContent = L.share; $('reset').textContent = L.reset;
$('undo').onclick = () => { src.focus(); try { document.execCommand('undo'); } catch (e) {} onEdit(); };
$('redo').onclick = () => { src.focus(); try { document.execCommand('redo'); } catch (e) {} onEdit(); };
$('reset').onclick = () => { const d = DEF(); S.on = d.on; S.fo = d.fo; drawToggles(); replaceText(d.src); };
$('share').onclick = async () => {
  history.replaceState(null, '', '#w=' + enc(S));
  try { await navigator.clipboard.writeText(location.href); $('shareR').textContent = L.copied; } catch (e) { $('shareR').textContent = L.copyFail; }
};
let editT = 0;
function onEdit() { S.src = src.value; save(); clearTimeout(editT); editT = setTimeout(() => safe(rebuild), 120); gutter(); }
src.addEventListener('input', onEdit);

/* ---------- toggles ---------- */
function drawToggles() {
  $('passes').innerHTML = PASSES.map(p => `<button class="btn tg${S.on[p] ? ' on' : ''}" type="button" data-p="${p}" aria-pressed="${S.on[p]}">${L.passes[p]}</button>`).join('');
  $('fopts').innerHTML = FOPTS.map(p => `<button class="btn tg${S.fo[p] ? ' on' : ''}" type="button" data-f="${p}" aria-pressed="${S.fo[p]}"${S.on.fuse ? '' : ' disabled'}>${L.fopts[p]}</button>`).join('');
}
// the toggles are drawn anew on every press: the focus goes back to the toggle that was pressed
$('passes').onclick = e => { const b = e.target.closest('button'); if (!b) return; const p = b.dataset.p; S.on[p] = !S.on[p]; drawToggles(); $('passes').querySelector(`[data-p="${p}"]`)?.focus(); save(); safe(rebuild); };
$('fopts').onclick = e => { const b = e.target.closest('button'); if (!b || b.disabled) return; const f = b.dataset.f; S.fo[f] = !S.fo[f]; drawToggles(); $('fopts').querySelector(`[data-f="${f}"]`)?.focus(); save(); safe(rebuild); };
drawToggles();

/* ---------- compiling: every stage, and the graph the code generator receives ---------- */
const isLeaf = op => op === 'input' || op === 'param' || op === 'const';
const ops = g => g.nodes.filter(n => !isLeaf(n.op)).length;
const grouped = g => g.nodes.some(n => n.group !== undefined && n.group !== null);
const stagesOf = (g0, on, fo) => TC.pipeline(g0, on, fo);
function forCodegen(g, on, fo) {
  const notes = [];
  /* decompose off: softmax or mean reach the code generator, whose own decomposition would drop the
     kernel assignment of the new nodes, so decompose the ungrouped graph here and fuse again */
  if (g.nodes.some(n => n.op === 'softmax' || n.op === 'mean')) {
    const bare = {nodes: g.nodes.map(n => ({...n, group: undefined})), outputs: g.outputs.slice()};
    g = TC.decompose(bare).g; notes.push(L.needDec);
    if (on.fuse) g = TC.fuse(g, fo).g;
  }
  if (!grouped(g)) g = TC.unfused(g);
  const used = new Set(g.nodes.flatMap(n => n.args));
  const dead = g.nodes.filter(n => !isLeaf(n.op) && !used.has(n.id) && !g.outputs.includes(n.id)).map(n => '%' + n.id);
  if (dead.length) notes.push(L.dead(dead.join(', ')));
  return {g, notes, dead};
}
const baseOf = g0 => TC.unfused(TC.decompose(g0).g);

let C = null, stageSel = null, pick = null, tab = 0;
/* the Predict asks how many kernels layer norm gets: while it has no answer and the editor holds that example,
   the kernel count stays out of the status line, the key figures and the first exercise's line */
const norm = s => s.replace(/#[^\n]*/g, '').replace(/\s+/g, '');
const lnHidden = () => !answered('p-ln') && norm(src.value) === norm(PRE[2]);
document.addEventListener('predicted', e => { if (e.detail === 'p-ln') safe(rebuild); });
function rebuild() {
  let g0;
  try { g0 = TC.compile(src.value); }
  catch (e) {
    const ln = e.line || null;
    $('msg').className = 'err';
    $('msg').innerHTML = `${esc(e.message)}${ln ? ` <button class="btn" type="button" id="goL">${L.goLine} ${ln}</button>` : ''}`;
    if (ln) $('goL').onclick = () => goLine(ln);
    gutter(ln); $('gF').classList.add('stale');
    C = null; safe(exercises);
    return;
  }
  $('gF').classList.remove('stale');
  const st = stagesOf(g0, S.on, S.fo), fin = st[st.length - 1].g, cg = forCodegen(fin, S.on, S.fo);
  C = {g0, st, cg, base: baseOf(g0)};
  const kc = TC.cost(cg.g).kernels;
  $('msg').className = 'ok'; $('msg').textContent = L.ok(ops(g0), ops(TC.dce(TC.decompose(g0).g).g), lnHidden() ? L.lnGate : kc);
  gutter();
  if (!st.some(s => s.name === stageSel)) stageSel = st[st.length - 1].name;
  seg($('stg'), st.map(s => L.stage[s.name]), st.findIndex(s => s.name === stageSel), i => { stageSel = C.st[i].name; pick = null; drawGraph(); showTab(); });
  drawGraph(); costKV(); showTab(); safe(exercises); safe(verify); safe(dispatchTable); safe(numpyOut);
  $('rk').innerHTML = ''; $('rb').innerHTML = ''; $('rC').textContent = '';
}
function goLine(ln) {
  const lines = src.value.split('\n'), a = lines.slice(0, ln - 1).join('\n').length + (ln > 1 ? 1 : 0);
  src.focus(); src.setSelectionRange(a, a + (lines[ln - 1] || '').length);
  src.scrollTop = Math.max(0, (ln - 3) * parseFloat(getComputedStyle(src).lineHeight));
}
const stageObj = () => C && (C.st.find(s => s.name === stageSel) || C.st[C.st.length - 1]);
function drawGraph() {
  const s = stageObj(); if (!s) return;
  const mark = ['fold', 'simplify', 'cse'].includes(s.name) ? [...new Set(s.log.map(l => +((/%(\d+)/.exec(l) || [])[1])).filter(x => !isNaN(x)))] : [];
  // the figure's height follows the graph's rows, so that a long chain is not squeezed and a short one leaves no empty field
  const h = Math.max(260, TC.layout(s.g).rows * 52 + 40) + 'px', fig = $('gF');
  if (fig.style.height !== h) { fig.style.height = h; fig.style.minHeight = h; }
  const hide = lnHidden();
  TC.draw($('gG'), s.g, {kernels: grouped(s.g) && !hide, mark: pick !== null ? [pick] : mark, onPick: id => { pick = id; drawGraph(); }});
  const n = pick !== null && s.g.nodes[pick];
  $('node').innerHTML = n ? `<code>${esc(JSON.stringify(Object.fromEntries(Object.entries(n).filter(([k, v]) => v !== undefined && !(hide && k === 'group')))))}</code><br>${ru ? 'читают' : 'read by'}: ${s.g.nodes.filter(u => u.args.includes(n.id)).map(u => '%' + u.id).join(', ') || (s.g.outputs.includes(n.id) ? (ru ? 'выход' : 'an output') : '—')}` : esc(L.pick);
  $('gcap').textContent = mark.length && pick === null ? (ru ? `Жёлтым: узлы, которые изменил проход ${s.name}.` : `Yellow: the nodes the ${s.name} pass changed.`) : hide && grouped(s.g) ? L.lnFig : '';
}
const big = x => x >= 1e9 ? nf(x / 1e9, 2) + (ru ? ' млрд' : ' G') : x >= 1e6 ? nf(x / 1e6, 2) + (ru ? ' млн' : ' M') : x >= 1e4 ? nf(x / 1e3, 1) + (ru ? ' тыс.' : ' k') : nf(x);
function costKV() {
  const a = TC.cost(C.base), b = TC.cost(C.cg.g);
  $('kv').innerHTML = [[lnHidden() ? '—' : b.kernels, a.kernels, L.kv[0]], [big(b.flops), big(a.flops), L.kv[1]], [big(b.bytes), big(a.bytes), L.kv[2]], [big(b.intermediate), big(a.intermediate), L.kv[3]]]
    .map(x => `<div><b>${x[0]}</b>${x[2]}<br><span class="was">${L.base}: ${x[1]}</span></div>`).join('');
}

/* ---------- the output tabs ---------- */
seg($('tabs'), L.tabs, 0, i => { tab = i; showTab(); });
function showTab() {
  const o = $('out'); if (!C) return;
  const g = C.cg.g, notes = C.cg.notes.length ? `<div class="note"><b>${L.notes}</b><br>${C.cg.notes.map(esc).join('<br>')}</div>` : '';
  /* while p-ln is open and layer norm is loaded, no kernel comment, kernel table, buffer list or log line gives the count away */
  if (tab === 0) { o.innerHTML = `<pre data-hl="mlir" id="o0"></pre>`; $('o0').textContent = TC.toText(stageObj().g, {groups: !lnHidden()}); }
  else if (lnHidden()) o.innerHTML = `<p class="m">${esc(L.lnTab)}</p>`;
  else if (tab === 1) o.innerHTML = C.st.slice(1).map(s => `<div class="plog"><b>${esc(s.name)}</b>${s.log.length ? `<ul>${s.log.map(l => `<li><code>${esc(l)}</code></li>`).join('')}</ul>` : `<p class="m">${L.noLog}</p>`}</div>`).join('') + notes;
  else if (tab === 2) {
    const c = TC.cost(g), ks = TC.kernels(g);
    o.innerHTML = `<div class="tw"><table><thead><tr>${L.kH.map((h, i) => `<th${i > 2 ? ' class="n"' : ''}>${h}</th>`).join('')}</tr></thead><tbody>${c.per.map((k, i) => `<tr><td>${i + 1}</td><td>${k.kind}</td><td><code>${esc(ks[i].nodes.map(j => g.nodes[j].op).join(' → '))}</code></td><td class="n">${big(k.flops)}</td><td class="n">${big(k.bytes)}</td><td class="n">${nf(k.flops / Math.max(1, k.bytes), 2)}</td></tr>`).join('')}<tr><th>${L.total}</th><td></td><td></td><td class="n"><b>${big(c.flops)}</b></td><td class="n"><b>${big(c.bytes)}</b></td><td class="n">${nf(c.flops / Math.max(1, c.bytes), 2)}</td></tr></tbody></table></div><p class="cap">${ru ? 'Модель toyc: 4 байта на элемент, каждое чтение и запись ядра считаются один раз.' : 'toyc\'s model: 4 bytes per element, each read and write of a kernel counted once.'} <span class="tag mod">model</span></p>` + notes;
  } else if (tab === 3) {
    const p = TC.plan(g), vals = b => Object.entries(p.assign).filter(([, v]) => v === b).map(([k]) => TC.label(g, +k));
    o.innerHTML = `<div class="g2"><div class="tw"><table><thead><tr>${L.pH.map((h, i) => `<th${i === 1 ? ' class="n"' : ''}>${h}</th>`).join('')}</tr></thead><tbody>${p.buffers.map(b => `<tr><td>${b.id}</td><td class="n">${nf(b.bytes)}</td><td><code>${esc(vals(b.id).join(', '))}</code></td></tr>`).join('')}</tbody></table></div><div><div class="bars" id="pb"></div><p class="cap">${p.naive ? L.planSave(nf((1 - p.planned / p.naive) * 100, 0)) : ''} <span class="tag mod">model</span></p><ul class="m">${p.log.map(l => `<li>${esc(l)}</li>`).join('')}</ul></div></div>`;
    window.G.bars($('pb'), [{label: L.naive, value: p.naive, text: nf(p.naive) + (ru ? ' Б' : ' B')}, {label: L.planned, value: p.planned, text: nf(p.planned) + (ru ? ' Б' : ' B'), cls: 'lo'}]);
  } else {
    o.innerHTML = `<pre data-hl="${['js', 'c', 'wgsl'][tab - 4]}" id="o0" class="code"></pre>` + notes;
    $('o0').textContent = tab === 4 ? TC.codegenJS(g) : tab === 5 ? TC.codegenC(g) : TC.codegenWGSL(g).map(k => `// dispatch: ceil(${k.threads} / 64) = ${Math.ceil(k.threads / 64)} workgroups; bindings ${k.bindings.map(b => '_' + b).join(', ')}\n${k.src}`).join('\n\n');
  }
}

/* ---------- run: the generated JS against the interpreter, timed here ---------- */
// 2.0e-6 in English; 2,0 · 10⁻⁶ in Russian (decimal comma, no e-notation)
const SUP = {'-': '⁻', '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴', '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹'};
const ex = (v, d = 1) => { if (!ru || !isFinite(v)) return v.toExponential(d); const [m, e] = v.toExponential(d).split('e'); return +e === 0 ? nf(+m, d) : `${nf(+m, d)} · 10${String(+e).replace(/./g, c => SUP[c])}`; };
const fmtT = s => s < 1e-3 ? nf(s * 1e6, 0) + (ru ? ' мкс' : ' µs') : nf(s * 1e3, s < 1e-2 ? 2 : 1) + (ru ? ' мс' : ' ms');
function cmp(ref, got) {   // by output position: names may differ between stages
  const a = Object.values(ref), b = Object.values(got); let d = 0, m = 0;
  a.forEach((x, k) => { const y = b[k]; for (let i = 0; i < x.length; i++) { d = Math.max(d, Math.abs(x[i] - y[i])); m = Math.max(m, Math.abs(x[i])); } });
  return {d, ok: d <= 1e-4 * Math.max(1, m) && !isNaN(d)};
}
const argsFor = (g, inp) => g.nodes.filter(n => n.op === 'input' || n.op === 'param').map(n => inp[n.name]);
$('run').textContent = L.run; $('gpu').textContent = L.runGPU;
$('run').onclick = () => {
  if (!C) { $('rC').textContent = L.parseFirst; return; }
  G.busy($('run'), true); $('run').textContent = L.running;
  setTimeout(() => {
    try {
      const {g0, cg, base} = C, inp = TC.sample(g0, 3), ref = TC.run(g0, inp);
      const fg = TC.compileJS(cg.g).fn, fb = TC.compileJS(base).fn, ag = argsFor(cg.g, inp), ab = argsFor(base, inp);
      let got; try { got = fg(...ag); } catch (e) { throw new Error(L.genErr(e.message)); }
      const r = cmp(ref, got);
      const ti = timeCPU(() => TC.run(g0, inp)), tb = timeCPU(() => fb(...ab)), tg = timeCPU(() => fg(...ag));
      window.G.bars($('rb'), [{label: L.tInt, value: ti, text: fmtT(ti)}, {label: L.tBase, value: tb, text: fmtT(tb)}, {label: L.tGen, value: tg, text: fmtT(tg), cls: 'lo'}]);
      $('rk').innerHTML = [[ex(r.d), L.diff], ['×' + nf(tb / tg, 2), ru ? 'проходы дали' : 'from the passes']].map(a => `<div><b>${a[0]}</b>${a[1]}</div>`).join('');
      $('rC').textContent = L.verdict(ex(r.d), r.ok);
    } catch (e) { $('rk').innerHTML = ''; $('rb').innerHTML = ''; $('rC').textContent = e.message; }
    G.busy($('run'), false); $('run').textContent = L.run;
  }, 30);
};

/* ---------- the WGSL on the GPU: one buffer per value, one bind group and one dispatch per kernel, in order ---------- */
async function runGPU(g, g0, status) {
  const G = await gpu(status);
  if (!G) return {none: true};
  const {dev} = G, ks = TC.codegenWGSL(g), inp = TC.sample(g0, 3), bufs = new Map(), U = GPUBufferUsage;
  const buf = id => {
    if (bufs.has(id)) return bufs.get(id);
    const n = g.nodes[id], b = dev.createBuffer({size: 4 * Math.max(4, TC.size(n.shape)), usage: U.STORAGE | U.COPY_SRC | U.COPY_DST});
    if (n.op === 'input' || n.op === 'param') dev.queue.writeBuffer(b, 0, inp[n.name]);
    bufs.set(id, b); return b;
  };
  try {
    dev.pushErrorScope('validation');
    const steps = [];
    for (const k of ks) {
      const mod = dev.createShaderModule({code: k.src}), info = await mod.getCompilationInfo();
      const er = info.messages.find(m => m.type === 'error');
      if (er) throw new Error(L.wgslErr(k.id + 1, er.lineNum, er.message));
      const pipe = dev.createComputePipeline({layout: 'auto', compute: {module: mod, entryPoint: 'main'}});
      const bg = dev.createBindGroup({layout: pipe.getBindGroupLayout(0), entries: k.bindings.map((id, b) => ({binding: b, resource: {buffer: buf(id)}}))});
      steps.push(pass(pipe, bg, Math.ceil(k.threads / 64)));
    }
    const ve = await dev.popErrorScope();
    if (ve) throw new Error(ve.message);
    const enc = dev.createCommandEncoder();
    steps.forEach(s => s(enc));   // one compute pass per kernel: each sees the previous kernel's writes
    const outs = g.outputs.map(o => { const n = TC.size(g.nodes[o].shape), rb = dev.createBuffer({size: 4 * Math.max(4, n), usage: U.MAP_READ | U.COPY_DST}); enc.copyBufferToBuffer(buf(o), 0, rb, 0, 4 * Math.max(4, n)); return {rb, n, o}; });
    dev.queue.submit([enc.finish()]);
    const got = {};
    for (const {rb, n, o} of outs) { await rb.mapAsync(GPUMapMode.READ); got['%' + o] = new Float32Array(rb.getMappedRange().slice(0, 4 * n)); rb.unmap(); rb.destroy(); }
    const t = await timeIt(dev, e => steps.forEach(s => s(e)));
    return {got, t, kernels: ks.length, groups: ks.reduce((s, k) => s + Math.ceil(k.threads / 64), 0)};
  } finally { bufs.forEach(b => b.destroy()); }
}
$('gpu').onclick = async () => {
  if (!C) { $('gst').textContent = L.parseFirst; return; }
  G.busy($('gpu'), true);
  try {
    const {g0, cg} = C;
    const r = await runGPU(cg.g, g0, $('gst'));
    if (r.none) $('gst').textContent = L.gpuNo;
    else { const c = cmp(TC.run(g0, TC.sample(g0, 3)), r.got); $('gst').textContent = L.gpuRes(lnHidden() ? '—' : r.kernels, r.groups, ex(c.d), fmtT(r.t), c.ok); }
  } catch (e) { $('gst').textContent = L.gpuErr(e.message); }
  G.busy($('gpu'), false);
};
if (!navigator.gpu) $('gst').textContent = L.gpuNo;

/* ---------- predict: kernels of layer norm ---------- */
safe(() => {
  const g = TC.compile(PRE[2]), st = TC.pipeline(g);
  $('pLn').textContent = TC.cost(st[st.length - 1].g).kernels;
  $('pLu').textContent = TC.cost(baseOf(g)).kernels;
});

/* ---------- exercises, checked on every edit ---------- */
const EX_SOL = [
`input x[64, 64]
param W[64, 64]
param b[64]
y = sigmoid(tanh(relu(x @ W + b) * 2 - 1) * 3)
output y`,
`input x[64, 128]
param W[128, 128]
y = relu(x @ W) + relu(x @ W)
output y`,
`input x[64, 64]
param W1[64, 64]
param W2[64, 64]
param W3[64, 64]
param W4[64, 64]
y = x @ W1 @ W2 @ W3 @ W4
output y`,
`input x[64, 64]
y = x * (2 * 3 + 1) / (4 - 2)
output y`];
function exercises() {
  const done = store('workshop.ex') || [];
  let res = [];
  if (C) {
    const g0 = C.g0, all = TC.pipeline(g0), fin = all[all.length - 1].g, noC = TC.pipeline(g0, {cse: false}), finN = noC[noC.length - 1].g;
    const k = TC.cost(fin).kernels, fl = TC.cost(fin).flops, fn = TC.cost(finN).flops, p = TC.plan(fin), f = TC.fold(g0).log.length, o = ops(TC.decompose(TC.dce(g0).g).g);
    res = [[o >= 8 && k <= 2, L.exS[0](o, lnHidden() ? '—' : k)], [fn > fl, L.exS[1](big(fn), big(fl))], [p.naive > 0 && p.planned * 2 <= p.naive, L.exS[2](nf(p.planned), nf(p.naive))], [f >= 3, L.exS[3](f)]];
  }
  document.querySelectorAll('.ex').forEach((el, i) => {
    const r = res[i]; if (r && r[0]) done[i] = true;
    el.classList.toggle('done', !!done[i]);
    el.querySelector('.st').textContent = (done[i] ? '✓ ' + L.ex[1] : L.ex[0]) + (r ? ' · ' + r[1] : '');
  });
  store('workshop.ex', done);
}
document.querySelectorAll('.ex').forEach((el, i) => {
  const b = el.querySelector('.ld'); if (!b) return;
  b.textContent = L.exLoad;
  b.onclick = () => { replaceText(EX_SOL[i]); $('workshop').scrollIntoView({behavior: window.G.RM ? 'auto' : 'smooth'}); };
  const pre = el.querySelector('pre'); if (pre && !pre.textContent.trim()) pre.textContent = EX_SOL[i];
});

/* ---------- the architecture: every box opens its function's source ---------- */
const DOC = ru ? {
  lex: 'текст → токены: имена, числа, операторы, переводы строк', parse: 'токены → дерево: рекурсивный спуск, функция на уровень приоритета', lower: 'дерево → граф SSA: номер каждому значению, форма каждому узлу',
  fold: 'операции над константами становятся константами', simplify: 'точные тождества: x·1, x+0, relu(relu x), −(−x), (xᵀ)ᵀ', cse: 'одинаковая операция над одинаковыми аргументами вычисляется один раз', dce: 'убирает узлы, от которых не зависит ни один выход; единственный проход, который удаляет', decompose: 'softmax и mean превращаются в примитивные операции', fuse: 'назначает каждому узлу ядро по трём локальным правилам',
  kernels: 'ядра: узлы, что они читают из памяти и что пишут', cost: 'ФЛОП и байты по ядрам', plan: 'буферы: повторное использование после последнего чтения',
  run: 'эталонный интерпретатор: узел за узлом, целиком', codegenJS: 'ядра → циклы на JavaScript (compileJS собирает их в функцию)', codegenC: 'ядра → функция на C', codegenWGSL: 'ядро → вычислительный шейдер WGSL, по потоку на элемент', draw: 'граф → SVG в стиле курса', pipeline: 'все проходы по порядку, с каждой стадией',
} : {
  lex: 'text → tokens: names, numbers, operators, line ends', parse: 'tokens → tree: recursive descent, one function per precedence level', lower: 'tree → SSA graph: a number for every value, a shape for every node',
  fold: 'operations on constants become constants', simplify: 'exact identities: x·1, x+0, relu(relu x), −(−x), (xᵀ)ᵀ', cse: 'the same operation on the same arguments is computed once', dce: 'removes nodes no output depends on; the only pass that deletes', decompose: 'softmax and mean become primitive operations', fuse: 'assigns every node a kernel by three local rules',
  kernels: 'kernels: their nodes, what they read from memory and what they write', cost: 'FLOPs and bytes per kernel', plan: 'buffers: reuse after the last read',
  run: 'the reference interpreter: node by node, in full', codegenJS: 'kernels → JavaScript loops (compileJS turns them into a function)', codegenC: 'kernels → a C function', codegenWGSL: 'a kernel → a WGSL compute shader, one thread per element', draw: 'graph → SVG in the course style', pipeline: 'every pass in order, keeping each stage',
};
document.querySelectorAll('#archMap button[data-f]').forEach(b => { b.onclick = () => showFn(b.dataset.f); });
function showFn(f) {
  document.querySelectorAll('#archMap button[data-f]').forEach(b => b.classList.toggle('on', b.dataset.f === f));
  $('fnD').innerHTML = `<b><code>TC.${esc(f)}</code></b>: ${esc(DOC[f] || '')}. ${esc(L.src)}`;
  $('fnS').textContent = String(TC[f]);
}
safe(() => showFn('cse'));

/* ---------- a verifier for the graph invariants every pass relies on ---------- */
function check(g) {
  const ids = g.nodes.every((n, i) => n.id === i);
  const topo = g.nodes.every(n => n.args.every(a => Number.isInteger(a) && a >= 0 && a < n.id));
  const outs = g.outputs.length > 0 && g.outputs.every(o => Number.isInteger(o) && o >= 0 && o < g.nodes.length);
  const shapes = g.nodes.every(n => Array.isArray(n.shape) && n.shape.every(d => Number.isInteger(d) && d > 0));
  const used = new Set(g.nodes.flatMap(n => n.args)), dead = g.nodes.filter(n => !isLeaf(n.op) && !used.has(n.id) && !g.outputs.includes(n.id)).length;
  const kern = grouped(g) ? g.nodes.every(n => isLeaf(n.op) || Number.isInteger(n.group)) : null;
  return {ids, topo, outs, shapes, dead, kern, ok: ids && topo && outs && shapes};
}
function verify() {
  if (!C) return;
  const Y = v => v === null ? '<td class="n m">–</td>' : `<td class="n">${v ? '✓' : '<b class="bad">✗</b>'}</td>`;
  $('vT').innerHTML = `<thead><tr>${L.vH.map((h, i) => `<th${i ? ' class="n"' : ''}>${h}</th>`).join('')}</tr></thead><tbody>${C.st.map(s => { const c = check(s.g); return `<tr><td>${esc(s.name)}</td>${Y(c.ids)}${Y(c.topo)}${Y(c.outs)}${Y(c.shapes)}<td class="n">${c.dead}</td>${Y(c.kern)}</tr>`; }).join('')}</tbody>`;
}

/* ---------- the host side: the dispatch plan ---------- */
function dispatchTable() {
  if (!C) return;
  if (lnHidden()) { $('dT').innerHTML = `<tbody><tr><td>${esc(L.lnDisp)}</td></tr></tbody>`; return; }
  const g = C.cg.g, ks = TC.codegenWGSL(g), kk = TC.kernels(g);
  $('dT').innerHTML = `<thead><tr>${L.dispH.map((h, i) => `<th${i === 2 || i === 3 ? ' class="n"' : ''}>${h}</th>`).join('')}</tr></thead><tbody>${ks.map((k, i) => `<tr><td>${i + 1}</td><td><code>${esc(kk[i].nodes.map(j => g.nodes[j].op).join(' → '))}</code></td><td class="n">${nf(k.threads)}</td><td class="n">${nf(Math.ceil(k.threads / 64))}</td><td><code>${k.bindings.map(b => `_${b}:${kk[i].writes.includes(b) ? 'w' : 'r'}`).join(' ')}</code></td></tr>`).join('')}</tbody>`;
}
$('hostS').textContent = String(runGPU);

/* ---------- extending: a new op, a new pass, a new backend ---------- */
seg($('xs'), ru ? ['Новая операция', 'Новый проход', 'Новый бэкенд'] : ['A new op', 'A new pass', 'A new backend'], 1, i => { ['x0', 'x1', 'x2'].forEach((id, j) => { $(id).hidden = j !== i; }); });
$('x0').hidden = true; $('x2').hidden = true;
const PASS0 = `// strength reduction: x * 2 becomes x + x (exact in floating point)
(g0) => {
  const g = {nodes: g0.nodes.map(n => ({...n, args: n.args.slice()})),
             outputs: g0.outputs.slice()};
  const log = [];
  for (const n of g.nodes) {
    if (n.op !== 'mul') continue;
    const [a, b] = n.args.map(i => g.nodes[i]);
    for (const [x, c] of [[a, b], [b, a]]) {
      if (c.op === 'const' && c.value === 2 && x.shape.join() === n.shape.join()) {
        n.op = 'add'; n.args = [x.id, x.id];
        log.push('%' + n.id + ': ' + (x.name || '%' + x.id) + ' * 2 -> ' + (x.name || '%' + x.id) + ' + ' + (x.name || '%' + x.id));
        break;
      }
    }
  }
  return {g, log};
}`;
const PT0 = `input x[64, 128]
param W[128, 256]
param b[256]
h = relu(x @ W + b) * 2
y = tanh(2 * h)
output y`;
$('pc').value = store('workshop.pass') || PASS0;
$('pt').value = PT0;
let passAt = 1;
seg($('pa'), L.passAt, passAt, i => { passAt = i; });
$('pr').textContent = L.passRun;
$('pr').onclick = () => safe(runPass);
$('prs').textContent = ru ? 'Вернуть пример' : 'Restore the example';
$('prs').onclick = () => { $('pc').value = PASS0; store('workshop.pass', PASS0); };
function runPass() {
  store('workshop.pass', $('pc').value);
  // each check names what failed in its own words: "✗ input left unchanged" would read as a contradiction
  const out = $('pk'), Y = (ok, t, extra = '') => `<li class="${ok ? 'y' : 'n'}">${ok ? '✓' : '✗'} ${esc(t[ok ? 0 : 1] + extra)}</li>`;
  let g0; try { g0 = TC.compile($('pt').value); } catch (e) { out.innerHTML = `<li class="n">${esc(e.message)}</li>`; return; }
  let f; try { f = new Function('TC', 'return (' + $('pc').value + ');')(TC); if (typeof f !== 'function') throw new Error(ru ? 'это не функция' : 'not a function'); }
  catch (e) { out.innerHTML = `<li class="n">${esc((ru ? 'Код прохода не разобран: ' : 'The pass does not parse: ') + e.message)}</li>`; return; }
  const order = ['fold', 'simplify', 'cse', 'dce', 'decompose', 'fuse'], at = [1, 3, 5][passAt];
  let g = g0, mine = null; const items = [];
  for (let i = 0; i <= order.length; i++) {
    if (i === at) {
      const before = JSON.stringify(g); let r;
      try { r = f(g); } catch (e) { out.innerHTML = `<li class="n">${esc(L.passErr(e.message))}</li>`; return; }
      const shape = r && r.g && Array.isArray(r.g.nodes) && Array.isArray(r.log);
      items.push(Y(shape, L.pk[0]), Y(JSON.stringify(g) === before, L.pk[1]));
      if (!shape) { out.innerHTML = items.join(''); return; }
      const c = check(r.g); items.push(Y(c.ok, L.pk[2], c.ok ? '' : ` (${['ids', 'topo', 'outs', 'shapes'].filter(k => !c[k]).join(', ')})`));
      if (!c.ok) { out.innerHTML = items.join(''); return; }
      mine = r; g = r.g;
    }
    if (i < order.length) g = TC[order[i]](g).g;
  }
  let res;
  try { const inp = TC.sample(g0, 3), ref = TC.run(g0, inp), got = TC.compileJS(g).fn(...argsFor(g, inp)); res = cmp(ref, got); }
  catch (e) { items.push(Y(false, L.pk[3], ': ' + e.message)); out.innerHTML = items.join(''); return; }
  items.push(Y(res.ok, L.pk[3], ` (${ex(res.d)})`));
  out.innerHTML = items.join('');
  $('pl').textContent = mine.log.length ? mine.log.join('\n') : L.passNone;
  $('ps').textContent = TC.toText(g, {groups: true});
}

/* a backend of a different kind: NumPy, one statement per node, no kernels at all */
function codegenNumPy(g) {
  const v = id => { const n = g.nodes[id]; return n.op === 'const' ? String(n.value) : n.op === 'input' || n.op === 'param' ? n.name : 'v' + id; };
  const F = {exp: 'np.exp', log: 'np.log', tanh: 'np.tanh', sqrt: 'np.sqrt'}, B = {add: '+', sub: '-', mul: '*', div: '/', matmul: '@'};
  const ins = g.nodes.filter(n => n.op === 'input' || n.op === 'param').map(n => n.name);
  const out = ['import numpy as np', '', `def model(${ins.join(', ')}):   # float32 arrays`];
  for (const n of g.nodes) {
    if (isLeaf(n.op)) continue;
    const [a, b] = n.args.map(v), ax = n.axis;
    const e = B[n.op] ? `${a} ${B[n.op]} ${b}` : F[n.op] ? `${F[n.op]}(${a})` : n.op === 'neg' ? `-${a}` : n.op === 'relu' ? `np.maximum(${a}, 0)` : n.op === 'sigmoid' ? `1 / (1 + np.exp(-${a}))`
      : n.op === 'gelu' ? `0.5 * ${a} * (1 + np.tanh(0.7978846 * (${a} + 0.044715 * ${a} ** 3)))` : n.op === 'transpose' ? `${a}.T`
      : ['sum', 'max', 'mean'].includes(n.op) ? `${a}.${n.op}(axis=${ax}, keepdims=True)`
      : n.op === 'softmax' ? `np.exp(${a} - ${a}.max(axis=${ax}, keepdims=True)); v${n.id} = v${n.id} / v${n.id}.sum(axis=${ax}, keepdims=True)` : `None  # unknown op ${n.op}`;
    out.push(`    v${n.id} = ${e}${n.name ? '   # ' + n.name : ''}`);
  }
  out.push(`    return ${g.outputs.map(v).join(', ')}`);
  return out.join('\n');
}
function numpyOut() { if (C) $('np').textContent = codegenNumPy(C.st[C.st.length - 1].g); }
$('npS').textContent = String(codegenNumPy);

/* ---------- the Python twin: the recorded parity run ---------- */
/* the layernorm row's fused count answers this chapter's Predict (p-ln): until it is answered or opened anyway,
   that row shows "?" and no fused bar, as the same row does in chapter 3 */
let twPeek = false;
function twin() {
  const rows = window.G.rec('toyc_parity', 'compile');
  if (!rows) { $('twC').textContent = ru ? 'В этой сборке нет записи toyc_parity.' : 'This build has no toyc_parity record.'; return; }
  const mx = Math.max(...rows.map(r => r.kernels_unfused)), hide = e => e === 'layernorm' && !twPeek && !answered('p-ln');
  $('twB').innerHTML = rows.map(r => `<div class="br"><span>${esc(r.example)}</span><div class="t"><i style="width:${r.kernels_unfused / mx * 100}%"></i>${hide(r.example) ? '' : `<i class="lo" style="width:${r.kernels_fused / mx * 100}%"></i>`}</div><span class="v">${r.kernels_unfused} → ${hide(r.example) ? '?' : r.kernels_fused}</span></div>`).join('');
  const tb = $('twB'); if (tb._note) { tb._note.remove(); tb._note = null; }
  if (rows.some(r => hide(r.example))) {
    const n = document.createElement('p'); n.className = 'gated';
    n.innerHTML = `<span>${ru ? 'Число ядер после слияния для layernorm — ответ на <a href="#p-ln">вопрос «Предскажите»</a> выше; оно появится здесь, когда вы на него ответите.' : 'The fused kernel count of layernorm is the answer to <a href="#p-ln">the Predict</a> above; it appears here once you have answered it.'}</span> <button class="btn sm" type="button">${esc(window.G.t('showAnyway'))}</button>`;
    n.querySelector('button').onclick = () => { twPeek = true; safe(twin); };
    tb.after(n); tb._note = n;
  }
  $('twB').classList.add('bars');
  const same = rows.every(r => r.kernels_equal && r.cost_equal && r.plan_equal && r.c_equal);
  $('twC').textContent = ru
    ? `Красное: ядер без слияния, синее: со слиянием, по записи. ${same ? 'Во всех примерах число ядер, стоимость, план памяти и сгенерированный C у Python и JavaScript совпали.' : 'Не во всех примерах Python и JavaScript совпали; где они расходятся, показывает запись.'}`
    : `Red: kernels without fusion, blue: with it, from the record. ${same ? 'In every example, kernel counts, cost, memory plan and emitted C agree between Python and JavaScript.' : 'Python and JavaScript do not agree on every example; the record shows where.'}`;
}
document.addEventListener('predicted', e => { if (e.detail === 'p-ln') safe(twin); });
safe(twin);

new ResizeObserver(() => safe(drawGraph)).observe($('gF'));
safe(rebuild); gutter();
}
