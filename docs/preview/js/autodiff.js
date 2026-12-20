/* Chapter 17: automatic differentiation as a graph transform. The hero runs the toy compiler's grad (TC.grad, in
   toyc.js and its Python twin) on a program the reader picks or edits and draws the joint graph, the forward
   operations dashed and the ones grad added solid, with grad's log. Then: the forward values the backward
   operations read, and the kernels of the joint graph after the toy pipeline; the recorded AOTAutograd graphs
   (runs/2026-12-20-nn, autodiff.py) and the values each partition saves; the recorded training step in five
   versions; the recorded grad_check of the parity run; and a live check of grad's gradients against central
   differences in float64, with an evaluator of this file run on the graph toyc's parser builds, and a tanh rule that
   the reader can plant wrong in the joint graph. Everything here is this chapter's own, on top of TC. */
{
const {$, esc, nf, seg, safe, lang, rec, recMeta, pl} = window.G, TC = window.TC;
const ru = lang === 'ru';
const TR = ru ? 'записано' : 'recorded';
// the programs of programs/toyc/grad/, as the files hold them
const PRE = {
  dense_mse: '# A dense layer trained against a target: squared error summed over the batch\ninput x[64, 128]\ninput t[64, 256]\nparam W[128, 256]\nparam b[256]\nh = relu(x @ W + b)\ne = h - t\nloss = sum(sum(e * e, axis=1), axis=0)\noutput loss\n',
  fanout: '# One value used three times (its adjoint adds three contributions), a max reduction, tanh and sigmoid\ninput x[16, 32]\nparam W[32, 32]\nh = tanh(x @ W)\ng = h * h + sigmoid(h) - max(h, axis=1)\nloss = sum(sum(g, axis=1), axis=0)\noutput loss\n',
  inputs_matrix: '# No param, so grad differentiates with respect to the inputs; the output is a matrix, whose elements it sums\ninput x[16, 32]\ninput W[32, 8]\ny = tanh((x.T).T @ W) * 2 - exp(-x @ W / 4)\noutput y\n',
  layernorm: '# Layer normalisation; r weights the outputs so that the loss depends on every one\ninput x[64, 256]\ninput r[64, 256]\nparam gamma[256]\nparam beta[256]\nmu = mean(x, axis=1)\nd = x - mu\nvar = mean(d * d, axis=1)\ny = d / sqrt(var + 0.00001) * gamma + beta\nloss = sum(sum(y * r, axis=1), axis=0)\noutput loss\n',
  mlp_xent: '# A two-layer perceptron with softmax and cross-entropy (y holds one-hot labels)\ninput x[32, 64]\ninput y[32, 10]\nparam W1[64, 128]\nparam b1[128]\nparam W2[128, 10]\nparam b2[10]\nh = gelu(x @ W1 + b1)\np = softmax(h @ W2 + b2, axis=1)\nloss = -sum(sum(y * log(p), axis=1), axis=0)\noutput loss\n',
  attention: '# One attention head with its three projections as parameters\ninput x[64, 32]\ninput r[64, 32]\nparam Wq[32, 32]\nparam Wk[32, 32]\nparam Wv[32, 32]\nq = x @ Wq\nk = x @ Wk\nv = x @ Wv\ns = q @ k.T * 0.17677669\np = softmax(s, axis=1)\no = p @ v\nloss = sum(sum(o * r, axis=1), axis=0)\noutput loss\n',
};
const NAMES = Object.keys(PRE);
const L = ru ? {
  kv: [n => `${pl(n, 'операция', 'операции', 'операций')} прямого прохода`, n => `${pl(n, 'операцию', 'операции', 'операций')} добавил grad`, n => `${pl(n, 'значение', 'значения', 'значений')} прямого прохода читает обратный`, n => pl(n, 'градиент', 'градиента', 'градиентов')],
  parseAt: (l, m) => `Строка ${l}: ${m}`, err: m => `grad: ${m}`, stale: 'Показан граф последней программы, которая компилировалась.',
  ok: (n, g) => `Совместный граф: ${n} ${pl(n, 'узел', 'узла', 'узлов')}, градиенты: ${g}.`,
  sT: ['значение', 'операция', 'форма', 'байт (float32)'], sL: p => `Значения прямого прохода, которые читает обратный граф программы ${p}`,
  sK: [() => 'байт результатов сохранить', () => 'байт у всех результатов прямого прохода', n => `${pl(n, 'ядро', 'ядра', 'ядер')} у прямого графа`, n => `${pl(n, 'ядро', 'ядра', 'ядер')} у совместного графа`, n => `${pl(n, 'ядро', 'ядра', 'ядер')} с операциями обоих проходов`],
  sC: (a, b) => `Посчитано игрушечным компилятором для программы сверху: ${a} из ${b} байт результатов прямого прохода нужны обратному. Входы и параметры хранятся в любом случае; они в списке, но не в сумме. Ядра — после всего конвейера (свёртка, упрощение, CSE, DCE, разложение, слияние).`,
  mine: 'ваша программа',
  stages: ['совместный', 'по умолчанию: прямой', 'по умолчанию: обратный', 'min-cut: прямой', 'min-cut: обратный'],
  aT: ['раздел', 'значение', 'форма', 'байт', 'вид'], kind: {'input or parameter': 'вход или параметр', intermediate: 'промежуточное'},
  part: {default: 'по умолчанию', mincut: 'min-cut'},
  aC: (t, d, m) => ` Записано ${t}, блок из 8 токенов, d = 16. Пересчитывают из сохранённых значений: по умолчанию — ${d}; min-cut — ${m}. Байты транспонирования (представления) посчитаны так, будто это копия.`,
  arms: {eager: 'eager', aot_default: 'AOT, по умолчанию', aot_mincut: 'AOT, min-cut', checkpoint: 'контрольные точки', compiled: 'torch.compile'},
  metrics: ['сохранено, МиБ', 'пик, МиБ', 'время, мс', 'ядер за шаг'],
  stCap: d => ` Шаг обучения из 4 блоков, 4096 токенов, d = 1024, d_ff = 4096, fp32, на RTX 2080 Ti; прогон ${d}. Сохранено — по перехватчикам сохраняемых тензоров; пик — над памятью перед шагом; ядра — запуски ядер GPU за шаг по профилировщику.`,
  gcT: ['программа', 'градиент', 'элементов', 'отн. расхождение', 'итог'],
  ckT: ['градиент', 'элементов', 'центральные разности', 'по grad', 'отн. расхождение', 'итог'],
  plants: ['как написано', 'правило tanh: 1 + y × y'],
  noTanh: 'В этой программе нет tanh. Выберите fanout или inputs_matrix, чтобы заложить ошибку.',
  planted: 'В совместный граф заложено неверное правило tanh: 1 + y × y вместо 1 − y × y. Оба двойника строили бы этот же граф, поэтому их сравнение ошибки не видит. Центральные разности видят.',
  ckDone: (k, n, ms) => `В пределах допуска: ${k} из ${n}; ${nf(ms, 0)} мс в этом браузере.`,
  gr: (g, c) => `Градиенты — ${g}.${c ? ` Узел ${c} оставлен как есть: упростить его — дело проходов главы 4.` : ''}`,
  ckBusy: 'Считаю…', ckNone: 'В программе нет параметров и входов, по которым брать градиент.',
  noRec: 'Записи в этой сборке нет.',
} : {
  kv: [() => 'forward operations', () => 'operations grad added', () => 'forward values the backward reads', () => 'gradients'],
  parseAt: (l, m) => `Line ${l}: ${m}`, err: m => `grad: ${m}`, stale: 'The graph shown is that of the last program that compiled.',
  ok: (n, g) => `Joint graph: ${n} nodes; gradients: ${g}.`,
  sT: ['value', 'operation', 'shape', 'bytes (float32)'], sL: p => `Forward values that the backward graph of ${p} reads`,
  sK: [() => 'bytes of results to save', () => 'bytes of all forward results', () => 'kernels, forward graph', () => 'kernels, joint graph', () => 'kernels with operations of both passes'],
  gr: (g, c) => `The gradients are ${g}.${c ? ` A node such as ${c} is left as it is: simplifying it is the job of chapter 4's passes.` : ''}`,
  sC: (a, b) => `Computed by the toy compiler for the program at the top: ${a} of the ${b} bytes of forward results are needed by the backward pass. Inputs and parameters are kept anyway; they are listed and not counted. Kernels are counted after the whole pipeline (fold, simplify, CSE, DCE, decompose, fuse).`,
  mine: 'your program',
  stages: ['joint', 'default: forward', 'default: backward', 'min-cut: forward', 'min-cut: backward'],
  aT: ['partition', 'value', 'shape', 'bytes', 'kind'], kind: {'input or parameter': 'input or parameter', intermediate: 'intermediate'},
  part: {default: 'default', mincut: 'min-cut'},
  aC: (t, d, m) => ` Recorded on ${t}, a block of 8 tokens, d = 16. Recomputed from saved values: default, ${d}; min-cut, ${m}. A transpose (a view) is counted in bytes as if it were a copy.`,
  arms: {eager: 'eager', aot_default: 'AOT, default', aot_mincut: 'AOT, min-cut', checkpoint: 'checkpoint', compiled: 'torch.compile'},
  metrics: ['saved, MiB', 'peak, MiB', 'time, ms', 'kernels per step'],
  stCap: d => ` A training step of 4 blocks, 4096 tokens, d = 1024, d_ff = 4096, fp32, on the RTX 2080 Ti; run of ${d}. Saved: by saved-tensor hooks; peak: above the memory allocated before the step; kernels: GPU kernel launches per step, from the profiler.`,
  gcT: ['program', 'gradient', 'elements', 'relative difference', 'status'],
  ckT: ['gradient', 'elements', 'central difference', 'from grad', 'relative difference', 'status'],
  plants: ['as written', 'tanh rule: 1 + y × y'],
  noTanh: 'This program has no tanh. Pick fanout or inputs_matrix to plant the mistake.',
  planted: 'The joint graph now holds a wrong tanh rule, 1 + y × y instead of 1 − y × y. Both twins would build this same graph, so their comparison cannot see the mistake. Central differences see it.',
  ckDone: (k, n, ms) => `${k} of ${n} gradients within the tolerance; ${nf(ms, 0)} ms in this browser.`,
  ckBusy: 'Computing…', ckNone: 'The program has no parameter or input to differentiate with respect to.',
  noRec: 'This build has no such record.',
};
const LEAF = new Set(['input', 'param', 'const']);
const fmtB = b => b >= 2 ** 20 ? nf(b / 2 ** 20, 1) + (ru ? ' МиБ' : ' MiB') : b >= 1024 ? nf(b / 1024, 1) + (ru ? ' КиБ' : ' KiB') : nf(b) + (ru ? ' Б' : ' B');
const size = s => s.reduce((a, b) => a * b, 1);
const sci = v => { if (!Number.isFinite(v)) return String(v); if (v === 0) return '0'; const e = Math.floor(Math.log10(Math.abs(v))); return Math.abs(e) < 4 ? nf(v, Math.max(0, 4 - e)) : (v / 10 ** e).toFixed(2).replace('.', ru ? ',' : '.') + 'e' + e; };

/* ---------- the program, its joint graph ---------- */
let pick = 0, A = null;   // A: the last program that compiled and differentiated
function analyse(src) {
  const fwd = TC.compile(src), r = TC.grad(fwd), g = r.g, nf0 = g.nodes.findIndex(n => n.bwd);
  const nfw = nf0 < 0 ? g.nodes.length : nf0;
  const bwd = g.nodes.filter(n => n.bwd && n.op !== 'const').map(n => n.id);
  const fops = g.nodes.slice(0, nfw).filter(n => !LEAF.has(n.op)).map(n => n.id);
  const saved = [...new Set(g.nodes.filter(n => n.bwd).flatMap(n => n.args).filter(a => a < nfw && g.nodes[a].op !== 'const'))].sort((a, b) => a - b);
  return {src, fwd, g, log: r.log, nfw, bwd, fops, saved, grads: g.outputs.slice(fwd.outputs.length)};
}
const fitFig = (fig, g) => { const h = Math.max(300, TC.layout(g).rows * 44 + 50) + 'px'; if (fig.style.height !== h) { fig.style.height = h; fig.style.minHeight = h; } };
function drawHero() {
  if (!A) return;
  fitFig($('hF'), A.g);
  TC.draw($('hG'), A.g, {ghost: A.fops, kernels: false});
}
function hero() {
  const src = $('src').value, msg = $('hMsg');
  try {
    A = analyse(src);
    msg.className = 'm'; msg.textContent = L.ok(A.g.nodes.length, A.grads.map(o => TC.label(A.g, o)).join(', '));
    $('hF').classList.remove('old');
  } catch (e) {
    msg.className = 'err';
    msg.textContent = (e instanceof TC.ParseError ? L.parseAt(e.line, e.message) : L.err(e.message)) + (A ? ' ' + L.stale : '');
    $('hF').classList.add('old');
    return;
  }
  $('hK').innerHTML = [A.fops.length, A.bwd.length, A.saved.length, A.grads.length].map((n, i) => `<div><b>${n}</b>${L.kv[i](n)}</div>`).join('');
  // the gradients by name and node, and a backward multiplication by the constant 1 that grad leaves for the passes
  const one = A.bwd.find(id => { const n = A.g.nodes[id]; return n.op === 'mul' && n.args.some(a => A.g.nodes[a].op === 'const' && A.g.nodes[a].value === 1); });
  if ($('hGr')) $('hGr').textContent = L.gr(A.grads.map(o => `${TC.label(A.g, o)} (%${o})`).join(', '), one !== undefined ? `%${one} × 1` : '');
  $('hLog').textContent = A.log.join('\n');
  drawHero();
  safe(savedPanel); safe(checkReset);
}
function presets() {
  seg($('hPre'), NAMES, pick, i => { pick = i; $('src').value = PRE[NAMES[i]]; hero(); });
  $('src').value = PRE[NAMES[pick]];
  let tmr = 0;
  $('src').addEventListener('input', () => { clearTimeout(tmr); tmr = setTimeout(() => safe(hero), 200); });
  hero();
  new ResizeObserver(() => safe(drawHero)).observe($('hF'));
}

/* ---------- what the backward reads; kernels of the joint graph ---------- */
function savedPanel() {
  if (!A || !$('sT')) return;
  const g = A.g, name = PRE[NAMES[pick]] === A.src ? NAMES[pick] : L.mine;
  $('sL').textContent = L.sL(name);
  const desc = id => { const n = g.nodes[id]; return n.op === 'input' || n.op === 'param' ? (ru ? (n.op === 'input' ? 'вход' : 'параметр') : n.op) : n.op; };
  $('sT').innerHTML = `<thead><tr>${L.sT.map(h => `<th>${h}</th>`).join('')}</tr></thead><tbody>` + A.saved.map(id => `<tr><td data-l="${L.sT[0]}"><code>${esc(TC.label(g, id))}</code></td><td data-l="${L.sT[1]}">${esc(desc(id))}</td><td data-l="${L.sT[2]}">[${g.nodes[id].shape.join(', ')}]</td><td data-l="${L.sT[3]}">${nf(4 * size(g.nodes[id].shape))}</td></tr>`).join('') + '</tbody>';
  const sb = A.saved.filter(id => !LEAF.has(g.nodes[id].op)).reduce((s, id) => s + 4 * size(g.nodes[id].shape), 0), fb = A.fops.reduce((s, id) => s + 4 * size(g.nodes[id].shape), 0);
  const last = st => st[st.length - 1].g;
  const jf = last(TC.pipeline(g)), ff = last(TC.pipeline(A.fwd));
  const ks = TC.kernels(jf), mixed = ks.filter(k => k.nodes.some(id => jf.nodes[id].bwd) && k.nodes.some(id => !jf.nodes[id].bwd && !LEAF.has(jf.nodes[id].op))).length;
  $('sK').innerHTML = [[fmtB(sb), 0], [fmtB(fb), 0], [TC.kernels(ff).length, 1], [ks.length, 1], [mixed, 1]].map((x, i) => `<div><b>${x[0]}</b>${L.sK[i](x[1] ? x[0] : 0)}</div>`).join('');
  $('sC').textContent = L.sC(nf(sb), nf(fb));
}

/* ---------- recorded: AOTAutograd's graphs and partitions ---------- */
function aot() {
  const st = [...document.querySelectorAll('.stg')];
  if (st.length) seg($('aS'), L.stages, 0, i => st.forEach((d, k) => { d.hidden = k !== i; }));
  const rows = rec('gpu_autodiff', 'saved'), rc = rec('gpu_autodiff', 'recomputed');
  if (!rows) { $('aC').textContent = L.noRec; return; }
  $('aT').innerHTML = `<thead><tr>${L.aT.map(h => `<th>${h}</th>`).join('')}</tr></thead><tbody>` + rows.map(r => `<tr><td data-l="${L.aT[0]}">${esc(L.part[r.partition] || r.partition)}</td><td data-l="${L.aT[1]}"><code>${esc(r.value)}</code></td><td data-l="${L.aT[2]}">${esc(String(r.shape).replace('x', ' × '))}</td><td data-l="${L.aT[3]}">${nf(r.bytes)}</td><td data-l="${L.aT[4]}">${esc(L.kind[r.kind] || r.kind)}</td></tr>`).join('') + '</tbody>';
  const ops = p => (rc || []).filter(r => r.partition === p).map(r => `${r.operator} × ${r.count_in_backward}`).join(', ') || '—';
  $('aC').innerHTML = `<span class="tag rec">${TR}</span>` + esc(L.aC((window.REC.gpu_autodiff || {}).date || '', ops('default'), ops('mincut')));
}

/* ---------- recorded: the training step ---------- */
let metric = 0;
function step() {
  const rows = rec('gpu_autodiff', 'step');
  if (!rows) { $('stCap').textContent = L.noRec; return; }
  const by = Object.fromEntries(rows.map(r => [r.arm, r])), E = by.eager, C = by.checkpoint, T = by.compiled;
  const set = (id, v) => { const el = $(id); if (el) el.textContent = v; };
  set('stE', nf(E.saved_mib, 1)); set('stC', nf(C.saved_mib, 1)); set('stCp', nf(C.peak_above_start_mib, 1)); set('stEp', nf(E.peak_above_start_mib, 1));
  set('stCt', nf(C.time_ms / E.time_ms, 2)); set('stTt', nf(T.time_ms / E.time_ms, 2)); set('stTk', T.kernels); set('stEk', E.kernels);
  set('stTs', nf(T.saved_mib, 1)); set('stTd', sci(T.max_rel_diff)); set('stTp', nf(T.peak_above_start_mib, 1)); set('stEp2', nf(E.peak_above_start_mib, 1));
  set('pCk', nf(C.time_ms / E.time_ms, 2)); set('pCkMs', nf(C.time_ms - E.time_ms, 1));
  const nb = +((/(\d+) blocks/.exec((recMeta('gpu_autodiff') || {}).step || '') || [])[1] || 0);
  set('pKc', C.kernels); set('pKe', E.kernels); if (nb) set('pKb', nf((C.kernels - E.kernels) / nb, 0));
  const key = ['saved_mib', 'peak_above_start_mib', 'time_ms', 'kernels'];
  const draw = () => {
    const k = key[metric], mx = Math.max(...rows.map(r => r[k]));
    window.G.bars($('stB'), rows.map(r => ({label: esc(L.arms[r.arm] || r.arm), value: r[k], text: nf(r[k], k === 'kernels' ? 0 : 1), cls: r.arm === 'eager' ? '' : 'lo'})), mx);
  };
  seg($('stS'), L.metrics, metric, i => { metric = i; draw(); });
  draw();
  const d = (window.REC.gpu_autodiff || {}).date || '';
  $('stCap').innerHTML = `<span class="tag rec">${TR}</span>` + esc(L.stCap(d));
}

/* ---------- recorded: grad_check of the parity run, and toyc against torch.autograd ---------- */
function gradCheck() {
  const key = Object.keys(window.REC || {}).filter(k => k.startsWith('toyc_parity@')).sort().pop();
  const rows = key ? rec(key, 'grad_check') : null;
  if (rows) {
    const keep = rows.filter(r => r.example !== 'grad(mlp)');
    $('gcN').textContent = rows.length;
    $('gcM').textContent = sci(Math.max(...keep.map(r => r.rel_err)));
    $('gcD').textContent = window.REC[key].date;
    $('gcT').innerHTML = `<thead><tr>${L.gcT.map(h => `<th>${h}</th>`).join('')}</tr></thead><tbody>` + keep.map(r => `<tr><td data-l="${L.gcT[0]}"><code>${esc(r.example)}</code></td><td data-l="${L.gcT[1]}"><code>${esc(r.gradient)}</code></td><td data-l="${L.gcT[2]}">${nf(r.elements)}</td><td data-l="${L.gcT[3]}">${sci(r.rel_err)}</td><td data-l="${L.gcT[4]}">${esc(r.status)}</td></tr>`).join('') + '</tbody>';
  }
  const tq = rec('gpu_autodiff', 'toyc');
  if (tq) { $('tqN').textContent = tq.length; $('tqM').textContent = sci(Math.max(...tq.map(r => r.rel_diff))); }
}

/* ---------- live: central differences in float64 ---------- */
const UN = {neg: x => -x, relu: x => x > 0 ? x : 0, exp: Math.exp, log: Math.log, tanh: Math.tanh, sigmoid: x => 1 / (1 + Math.exp(-x)), sqrt: Math.sqrt,
  gelu: x => 0.5 * x * (1 + Math.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))};
const BIN = {add: (a, b) => a + b, sub: (a, b) => a - b, mul: (a, b) => a * b, div: (a, b) => a / b};
const strides = s => { const st = s.map(() => 1); for (let d = s.length - 2; d >= 0; d--) st[d] = st[d + 1] * s[d + 1]; return st; };
const bidx = (s, S) => { const st = strides(s), off = S.length - s.length; return S.map((d, i) => (i < off || s[i - off] === 1) ? 0 : st[i - off]); };
/* the forward graph of a source program (as TC.compile builds it) in float64: this page's own evaluator, written from the language's rules */
function run64(g, inputs) {
  const val = [];
  for (const n of g.nodes) {
    const S = n.shape, N = size(S), Av = n.args.map(a => val[a]);
    if (n.op === 'input' || n.op === 'param') { val.push(Float64Array.from(inputs[n.name])); continue; }
    if (n.op === 'const') { val.push(Float64Array.of(n.value)); continue; }
    const out = new Float64Array(N);
    if (UN[n.op]) { for (let i = 0; i < N; i++) out[i] = UN[n.op](Av[0][i]); }
    else if (BIN[n.op]) {
      const f = BIN[n.op], sa = bidx(g.nodes[n.args[0]].shape, S), sb = bidx(g.nodes[n.args[1]].shape, S), st = strides(S);
      for (let i = 0; i < N; i++) { let ia = 0, ib = 0, r = i; for (let d = 0; d < S.length; d++) { const q = Math.floor(r / st[d]); r -= q * st[d]; ia += q * sa[d]; ib += q * sb[d]; } out[i] = f(Av[0][ia], Av[1][ib]); }
    } else if (n.op === 'matmul') {
      const [M, Nn] = S, K = g.nodes[n.args[0]].shape[1], a = Av[0], b = Av[1];
      for (let i = 0; i < M; i++) for (let k = 0; k < K; k++) { const x = a[i * K + k]; for (let j = 0; j < Nn; j++) out[i * Nn + j] += x * b[k * Nn + j]; }
    } else if (n.op === 'transpose') { const [r, c] = g.nodes[n.args[0]].shape; for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) out[j * r + i] = Av[0][i * c + j]; }
    else if (n.op === 'sum' || n.op === 'max' || n.op === 'mean' || n.op === 'softmax') {
      const s = g.nodes[n.args[0]].shape, ax = n.axis, st = strides(s), Ln = s[ax], a = Av[0], outer = size(s) / Ln;
      for (let o = 0; o < outer; o++) {
        const base = Math.floor(o / st[ax]) * st[ax] * Ln + (o % st[ax]);
        let m = -Infinity, z = 0;
        for (let l = 0; l < Ln; l++) { const x = a[base + l * st[ax]]; if (x > m) m = x; z += x; }
        if (n.op === 'softmax') { let e = 0; for (let l = 0; l < Ln; l++) e += Math.exp(a[base + l * st[ax]] - m); for (let l = 0; l < Ln; l++) out[base + l * st[ax]] = Math.exp(a[base + l * st[ax]] - m) / e; }
        else out[o] = n.op === 'max' ? m : n.op === 'sum' ? z : z / Ln;
      }
    } else throw new Error('run64: ' + n.op);
    val.push(out);
  }
  return val[g.outputs[0]];
}
// a seeded standard normal direction (an LCG and Box-Muller), one per gradient
function direction(n, seed) {
  let s = seed >>> 0; const u = () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return (s + 0.5) / 2 ** 32; };
  const v = new Float64Array(n);
  for (let i = 0; i < n; i += 2) { const r = Math.sqrt(-2 * Math.log(u())), t = 2 * Math.PI * u(); v[i] = r * Math.cos(t); if (i + 1 < n) v[i + 1] = r * Math.sin(t); }
  return v;
}
// the tanh rule's factor 1 - y*y (a sub node of the backward pass whose arguments are the constant 1 and y*y for a
// tanh node y), turned into 1 + y*y: the same mistake in both twins would build exactly this graph
function plantTanh(g) {
  const ids = g.nodes.filter(n => n.bwd && n.op === 'sub' && g.nodes[n.args[0]].op === 'const' && g.nodes[n.args[0]].value === 1 && (() => {
    const m = g.nodes[n.args[1]]; return m.op === 'mul' && m.args[0] === m.args[1] && g.nodes[m.args[0]].op === 'tanh'; })()).map(n => n.id);
  if (!ids.length) return null;
  return {nodes: g.nodes.map(n => ids.includes(n.id) ? {...n, op: 'add'} : n), outputs: g.outputs};
}
let plant = 0;
function checkReset() {
  if (!$('ckT')) return;
  $('ckT').innerHTML = ''; $('ckC').textContent = '';
  if (plant && A && !plantTanh(A.g)) { plant = 0; }
  plants();
}
function plants() {
  if (!$('ckP')) return;
  seg($('ckP'), L.plants, plant, i => { plant = i; $('ckT').innerHTML = ''; $('ckC').textContent = i ? (A && plantTanh(A.g) ? L.planted : L.noTanh) : ''; });
}
function check() {
  if (!A) return;
  const t0 = performance.now(), EPS = 1e-5, TOL = 1e-3, FLOOR = 1e-6;
  const joint = plant ? plantTanh(A.g) : A.g;
  if (!joint) { $('ckC').textContent = L.noTanh; return; }
  if (!A.grads.length) { $('ckC').textContent = L.ckNone; return; }
  const inputs = TC.sample(A.fwd, 1), res = TC.run(joint, inputs), rows = [];
  A.grads.forEach((o, j) => {
    const lab = TC.label(joint, o), leaf = lab.slice(1), x0 = inputs[leaf];
    if (!x0) return;
    const v = direction(x0.length, 100 + j);
    const loss = sg => { const x = {...inputs}; x[leaf] = Float64Array.from(x0, (a, i) => a + sg * EPS * v[i]); return run64(A.fwd, x).reduce((s, a) => s + a, 0); };
    const fd = (loss(1) - loss(-1)) / (2 * EPS);
    let an = 0; const r = res[lab]; for (let i = 0; i < r.length; i++) an += r[i] * v[i];
    const rel = Math.abs(fd - an) / Math.max(Math.abs(fd), Math.abs(an), 1e-30);
    const ok = Math.abs(fd - an) <= TOL * Math.max(Math.abs(fd), Math.abs(an)) + FLOOR * Math.sqrt(x0.length);
    rows.push({lab, n: x0.length, fd, an, rel, ok});
  });
  $('ckT').innerHTML = `<thead><tr>${L.ckT.map(h => `<th>${h}</th>`).join('')}</tr></thead><tbody>` + rows.map(r => `<tr><td data-l="${L.ckT[0]}"><code>${esc(r.lab)}</code></td><td data-l="${L.ckT[1]}">${nf(r.n)}</td><td data-l="${L.ckT[2]}">${sci(r.fd)}</td><td data-l="${L.ckT[3]}">${sci(r.an)}</td><td data-l="${L.ckT[4]}">${sci(r.rel)}</td><td data-l="${L.ckT[5]}" class="${r.ok ? 'ok' : 'bad'}">${r.ok ? 'ok' : 'WRONG'}</td></tr>`).join('') + '</tbody>';
  $('ckC').innerHTML = `<span class="tag live">${ru ? 'вживую, ваш браузер' : 'live, your browser'}</span> ` + esc(L.ckDone(rows.filter(r => r.ok).length, rows.length, performance.now() - t0)) + (plant ? ' ' + esc(L.planted) : '');
}

/* ---------- the supplementary run (runs/2026-12-20-nn-b): the kernels of the training step, by name ---------- */
function ktCompile() {
  const k = rec('gpu_kt_compile_kernels', 'kernels'), d = rec('gpu_kt_compile_kernels', 'dynamo');
  if (!k || !$('ckU')) return;
  const set = (id, v) => { const el = $(id); if (el) el.textContent = v; };
  const arm = a => k.filter(r => r.arm === a), gemm = r => /gemm/.test(r.kernel), mem = r => /^Memset/.test(r.kernel);
  const sum = (rs, f) => rs.reduce((t, r) => t + f(r), 0);
  const E = arm('eager'), C = arm('compiled'), ms = us => nf(us / 1000, 1);
  set('ckU', (d || []).filter(r => r.counter === 'stats' && r.key === 'unique_graphs').map(r => r.value)[0] ?? '—');
  set('ckB', sum((d || []).filter(r => r.counter === 'graph_break'), r => +r.value || 0));
  set('ckN', new Set(k.filter(gemm).map(r => r.kernel)).size);
  set('ckM', sum(C.filter(gemm), r => r.count_per_step));
  const me = sum(E.filter(gemm), r => r.device_us_per_step), te = sum(E, r => r.device_us_per_step), mc = sum(C.filter(gemm), r => r.device_us_per_step), tc = sum(C, r => r.device_us_per_step);
  set('ckMe', ms(me)); set('ckTe', ms(te)); set('ckMc', ms(mc)); set('ckTc', ms(tc));
  const tri = C.filter(r => /^triton_/.test(r.kernel));
  set('ckK', tri.length); set('ckKl', sum(tri, r => r.count_per_step));
  const p0 = Math.min(me / te, mc / tc) * 100, p1 = Math.max(me / te, mc / tc) * 100;
  set('ckPc', nf(p0, 0) === nf(p1, 0) ? nf(p0, 0) : `${nf(p0, 0)}–${nf(p1, 0)}`);
  set('ckEe', sum(E, r => r.count_per_step)); set('ckEc', sum(C, r => r.count_per_step));
  const st = rec('gpu_autodiff', 'step') || [], s1 = a => (st.find(r => r.arm === a) || {}).kernels;
  set('ck1e', s1('eager') ?? '—'); set('ck1c', s1('compiled') ?? '—');
}

safe(presets); safe(aot); safe(step); safe(gradCheck); safe(plants); safe(ktCompile);
$('ckR')?.addEventListener('click', () => { $('ckC').textContent = L.ckBusy; setTimeout(() => safe(check), 20); });
}
