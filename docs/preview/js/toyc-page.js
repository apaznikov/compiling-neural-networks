/* Chapter 3: the toy compiler's front end. Editor and graph (hero), eager calls, tokens and tree,
   SSA and a node inspector, a broadcasting calculator, and a live run against the interpreter. */
{
const {$, esc, nf, seg, safe, lang, timeCPU} = window.G, TC = window.TC;
/* a graph figure grows with the number of rows of its graph, so that nodes keep a readable height (the CSS min-height stays the floor) */
const fitH = (fig, g) => { const h = TC.layout(g).rows * 48 + 64 + 'px'; if (fig.style.height !== h) fig.style.height = h; };
const ru = lang === 'ru';
// a number in exponent form, with the decimal comma in Russian
const ex1 = v => ru ? v.toExponential(1).replace('.', ',') : v.toExponential(1);
const L = ru ? {
  nodes: 'операции в графе', inputs: 'входы и веса', flops: 'операции с плавающей точкой', kern: 'ядра без слияния',
  ok: n => `Разобрано: ${n} ${G.pl(n, 'строка', 'строки', 'строк')}, граф обновлён.`, line: 'строка', users: 'читают', none: 'никто (это выход или мёртвое значение)',
  from: 'из строки', shape: 'форма', pick: 'Выберите узел в графе.', out: 'выход программы',
  call: 'вызов', next: 'Дальше', eagerDone: 'Фреймворк выполнил всё по одному вызову. Каждый промежуточный тензор побывал в памяти, потому что заранее никто не знал, что он нужен только следующей операции.',
  eagerStep: (i, n) => `Вызов ${i} из ${n}. Фреймворк не знает, какие вызовы будут дальше.`, eagerStart: 'Нажмите «Следующий вызов».',
  bres: 'результат', bok: s => `Формы совместимы: результат [${s}].`, bbad: d => `Ошибка: в измерении ${d} размеры различаются и оба больше 1.`, bparse: 'Введите размеры через запятую, например 64, 256.',
  run: 'Запустить программу', running: 'Считаю…', tInt: 'интерпретатор', tGen: 'сгенерированный JS', diff: 'наибольшее расхождение', spd: 'ускорение',
  runCap: (n, d) => `Входы: детерминированные числа из [−1, 1), ${n} элементов. Расхождение ${d}. Порядок сложения тот же, что в интерпретаторе, но JavaScript держит промежуточную сумму в double, а интерпретатор округляет её до float32 на каждом шаге. Расхождение и есть это округление.`,
  fixFirst: 'Сначала исправьте ошибку в программе.',
  presets: ['Полносвязный слой', 'Двухслойная сеть', 'Нормализация слоя', 'Голова внимания', 'С ошибкой'],
  stale: m => `Ошибка: ${m}. Граф и числа ниже относятся к последней программе, которую удалось разобрать.`,
  parMissing: 'Записи toyc_parity в этой сборке нет, поэтому таблица пуста.', yes: 'да', no: 'нет',
  lnGate: 'Число ядер после слияния для layernorm — ответ на <a href="workshop.html#p-ln">вопрос «Предскажите» главы 16</a>; оно появится здесь, когда вы на него ответите.',
} : {
  nodes: 'operations in the graph', inputs: 'inputs and weights', flops: 'floating-point operations', kern: 'kernels without fusion',
  ok: n => `Parsed: ${n} lines, graph rebuilt.`, line: 'line', users: 'read by', none: 'nobody (an output, or a dead value)',
  from: 'from line', shape: 'shape', pick: 'Pick a node in the graph.', out: 'a program output',
  call: 'call', next: 'Next', eagerDone: 'The framework ran everything one call at a time. Every intermediate tensor went through memory, because nobody knew in advance that only the next operation needed it.',
  eagerStep: (i, n) => `Call ${i} of ${n}. The framework does not know which calls come next.`, eagerStart: 'Press Next call.',
  bres: 'result', bok: s => `The shapes broadcast: the result is [${s}].`, bbad: d => `Error: in dimension ${d} the sizes differ and both are larger than 1.`, bparse: 'Type sizes separated by commas, for example 64, 256.',
  run: 'Run the program', running: 'Running…', tInt: 'interpreter', tGen: 'generated JS', diff: 'largest difference', spd: 'speed-up',
  runCap: (n, d) => `Inputs: deterministic numbers in [−1, 1), ${n} elements. Difference ${d}. The generated loops add in the same order as the interpreter, but JavaScript keeps the running sum in double precision, while the interpreter rounds it to float32 at every step. The difference is that rounding.`,
  fixFirst: 'Fix the error in the program first.',
  presets: ['Dense layer', 'Two-layer MLP', 'Layer norm', 'Attention head', 'With a mistake'],
  stale: m => `Error: ${m}. The graph and the numbers below belong to the last program that compiled.`,
  parMissing: 'The record toyc_parity is missing from this build, so the table is empty.', yes: 'yes', no: 'no',
  lnGate: 'The fused kernel count of layernorm is the answer to <a href="workshop.html#p-ln">the Predict of chapter 16</a>; it appears here once you have answered it.',
};
const PRE = [
`# one dense layer
input x[64, 128]
param W[128, 256]
param b[256]
h = relu(x @ W + b)
output h`,
`# a two-layer perceptron
input x[32, 64]
param W1[64, 128]
param b1[128]
param W2[128, 10]
h = gelu(x @ W1 + b1)
y = softmax(h @ W2, axis=1)
output y`,
`# layer normalisation over each row
input x[64, 256]
param g[256]
param s[256]
mu = mean(x, axis=1)
d = x - mu
v = mean(d * d, axis=1)
y = d / sqrt(v + 0.00001) * g + s
output y`,
`# one attention head
input q[64, 32]
input k[64, 32]
input v[64, 32]
p = softmax(q @ k.T * 0.17677, axis=1)
o = p @ v
output o`,
`# W has the wrong shape
input x[64, 128]
param W[256, 128]
h = relu(x @ W)
output h`];

let G0 = null, pick = null;
const src = $('src');
src.value = PRE[0];
seg($('pre'), L.presets, 0, i => { src.value = PRE[i]; pick = null; rebuild(); });

function rebuild() {
  const m = $('msg');
  try {
    G0 = TC.compile(src.value);
    m.className = 'ok'; m.textContent = L.ok(src.value.split('\n').length);
    $('gS').hidden = true; $('gF').classList.remove('old'); $('kv').classList.remove('old');
  } catch (e) {
    m.className = 'err'; m.textContent = e.message;
    // the graph on screen is the last program that compiled: say so where the reader is looking, and grey it
    if (G0) { $('gS').textContent = L.stale(e.message); $('gS').hidden = false; $('gF').classList.add('old'); $('kv').classList.add('old'); }
    return;
  }
  if (pick !== null && pick >= G0.nodes.length) pick = null;
  drawAll();
}
src.addEventListener('input', rebuild);

function drawAll() {
  if (!G0) return;
  const ops = G0.nodes.filter(n => !['input', 'param', 'const'].includes(n.op));
  const c = TC.cost(G0);
  $('kv').innerHTML = [[ops.length, L.nodes], [G0.nodes.filter(n => n.op === 'input' || n.op === 'param').length, L.inputs], [c.kernels, L.kern], [fmtBig(c.flops), L.flops]]
    .map(a => `<div><b>${a[0]}</b>${a[1]}</div>`).join('');
  fitH($('gF'), G0); fitH($('g2F'), G0);
  TC.draw($('gG'), G0, {kernels: false, mark: pick !== null ? [pick] : [], onPick: id => { pick = id; drawAll(); }});
  TC.draw($('g2'), G0, {kernels: false, mark: pick !== null ? [pick] : [], onPick: id => { pick = id; drawAll(); }});
  $('ir').textContent = TC.toText(G0);
  inspect();
}
function fmtBig(x) { return x >= 1e9 ? nf(x / 1e9, 2) + (ru ? ' млрд' : ' G') : x >= 1e6 ? nf(x / 1e6, 1) + (ru ? ' млн' : ' M') : nf(x); }
function inspect() {
  const el = $('insp');
  if (pick === null) { el.textContent = L.pick; return; }
  const n = G0.nodes[pick], us = G0.nodes.filter(u => u.args.includes(pick)).map(u => `%${u.id} (${u.op})`);
  const line = src.value.split('\n')[n.line - 1] || '';
  el.innerHTML = `<b>%${n.id} = ${esc(n.op)}${n.args.length ? ' ' + n.args.map(a => '%' + a).join(', ') : ''}</b><br>${L.shape} [${n.shape.join(', ')}]${n.name ? ` · <code>${esc(n.name)}</code>` : ''}<br>${L.from} ${n.line}: <code>${esc(line.trim())}</code><br>${L.users}: ${us.length ? us.join(', ') : (G0.outputs.includes(pick) ? L.out : L.none)}`;
}
const ro = new ResizeObserver(() => safe(drawAll));
ro.observe($('gF')); ro.observe($('g2F'));
safe(rebuild);

/* predict: count the operations of the twice program */
safe(() => {
  const g = TC.compile('input x[64, 128]\nparam W[128, 256]\nparam b[256]\ny = relu(x @ W + b) + relu(x @ W + b)\noutput y');
  $('pN').textContent = g.nodes.filter(n => !['input', 'param', 'const'].includes(n.op)).length;
});

/* eager: one call at a time */
const EC = [['matmul(x, W)', '64×256'], ['add(t1, b)', '64×256'], ['relu(t2)', '64×256'], ['matmul(h, W2)', '64×10'], ['softmax(t4)', '64×10']];
let ei = 0;
function eager() {
  $('eg').innerHTML = EC.map((c, i) => `<div class="${i < ei - 1 ? '' : i === ei - 1 ? 'now' : 'fut'}"><span>${i < ei ? esc(c[0]) : '?'}</span><span>${i < ei ? (ru ? 'в память: ' : 'to memory: ') + c[1] : ''}</span></div>`).join('');
  $('egC').textContent = ei === 0 ? L.eagerStart : ei < EC.length ? L.eagerStep(ei, EC.length) : L.eagerDone;
  $('egN').disabled = ei >= EC.length;
}
$('egN').textContent = ru ? 'Следующий вызов' : 'Next call';
$('egN').onclick = () => { ei++; eager(); };
$('egR').textContent = ru ? 'Сначала' : 'Reset';
$('egR').onclick = () => { ei = 0; eager(); };
safe(eager);

/* tokens and tree */
const KW = new Set(['input', 'param', 'output']);
function tree(e) {
  if (!e) return '';
  if (e.k === 'num') return `<span class="nd"><span class="lb leaf">${e.v}</span></span>`;
  if (e.k === 'name') return `<span class="nd"><span class="lb leaf">${esc(e.v)}</span></span>`;
  if (e.k === 'un') return `<span class="nd"><span class="lb bin">−</span><span class="ch">${tree(e.a)}</span></span>`;
  if (e.k === 'bin') return `<span class="nd"><span class="lb bin">${{add: '+', sub: '−', mul: '*', div: '/', matmul: '@'}[e.op]}</span><span class="ch">${tree(e.a)}${tree(e.b)}</span></span>`;
  const kw = Object.entries(e.kw || {}).map(([k, v]) => `${k}=${v}`).join(' ');
  return `<span class="nd"><span class="lb call">${esc(e.f)}${kw ? ' ' + esc(kw) : ''}</span><span class="ch">${e.args.map(tree).join('')}</span></span>`;
}
function tokens() {
  const v = $('tl').value;
  const ts = TC.lex(v).filter(t => t.t !== 'nl' && t.t !== 'eof');
  $('tt').innerHTML = ts.map(t => `<span class="${t.t === 'id' && KW.has(t.v) ? 'kw' : t.t}">${esc(String(t.v))}</span>`).join('');
  try {
    const st = TC.parse(v)[0];
    $('ta').innerHTML = st && st.k === 'let' ? `<span class="nd"><span class="lb">${esc(st.name)} =</span><span class="ch">${tree(st.e)}</span></span>` : `<span class="m">${ru ? 'Строка без выражения.' : 'A line without an expression.'}</span>`;
  } catch (e) { $('ta').innerHTML = `<div class="err">${esc(e.message)}</div>`; }
}
$('tl').addEventListener('input', () => safe(tokens));
safe(tokens);

/* broadcasting */
function bcast() {
  const parse = s => s.split(',').map(x => x.trim()).filter(Boolean).map(Number);
  const a = parse($('ba').value), b = parse($('bb').value);
  if (!a.length || !b.length || [...a, ...b].some(x => !Number.isInteger(x) || x < 1) || a.length > 4 || b.length > 4) { $('bo').innerHTML = ''; $('boC').textContent = L.bparse; return; }
  const n = Math.max(a.length, b.length), pa = Array(n - a.length).fill(null).concat(a), pb = Array(n - b.length).fill(null).concat(b);
  let bad = -1; const r = pa.map((x, i) => { const y = pb[i], X = x ?? 1, Y = y ?? 1; if (X !== Y && X !== 1 && Y !== 1) { if (bad < 0) bad = i; return null; } return Math.max(X, Y); });
  const cell = (v, other, i) => v === null ? '<span class="c e">·</span>' : `<span class="c${bad === i ? ' bad' : (v === 1 && (other ?? 1) !== 1) ? ' one' : ''}">${v}</span>`;
  const pad = k => Array(4 - n).fill('<span></span>').join('') + k;
  $('bo').innerHTML = `<div class="r"><span>a</span>${pad(pa.map((v, i) => cell(v, pb[i], i)).join(''))}</div><div class="r"><span>b</span>${pad(pb.map((v, i) => cell(v, pa[i], i)).join(''))}</div><div class="r"><span>${L.bres}</span>${pad(r.map((v, i) => v === null ? '<span class="c bad">×</span>' : `<span class="c res">${v}</span>`).join(''))}</div>`;
  $('boC').textContent = bad >= 0 ? L.bbad(bad) : L.bok(r.join(', '));
}
['ba', 'bb'].forEach(id => $(id).addEventListener('input', () => safe(bcast)));
safe(bcast);

/* live run: interpreter against generated JS */
$('rb').textContent = L.run;
function showCode() { if (!G0) return; $('rc').textContent = TC.codegenJS(TC.unfused(TC.decompose(G0).g)); }
$('rb').onclick = () => {
  if (!G0) { $('rC').textContent = L.fixFirst; return; }
  $('rb').disabled = true; $('rb').textContent = L.running;
  setTimeout(() => safe(() => {
    const g = G0, inp = TC.sample(g, 3), gu = TC.unfused(TC.decompose(g).g), {src: code, fn} = TC.compileJS(gu);
    const args = gu.nodes.filter(n => n.op === 'input' || n.op === 'param').map(n => inp[n.name]);
    const ref = TC.run(g, inp), got = fn(...args), d = TC.maxDiff(ref, got);
    const ti = timeCPU(() => TC.run(g, inp)), tg = timeCPU(() => fn(...args));
    $('rc').textContent = code;
    $('rk').innerHTML = [[fmtT(ti), L.tInt], [fmtT(tg), L.tGen], ['×' + nf(ti / tg, 1), L.spd], [ex1(d), L.diff]].map(a => `<div><b>${a[0]}</b>${a[1]}</div>`).join('');
    const nIn = Object.values(inp).reduce((s, a) => s + a.length, 0);
    $('rC').textContent = L.runCap(nf(nIn), ex1(d));
    $('rb').disabled = false; $('rb').textContent = L.run;
  }), 30);
};
function fmtT(s) { return s < 1e-3 ? nf(s * 1e6, 0) + (ru ? ' мкс' : ' µs') : nf(s * 1e3, s < 1e-2 ? 2 : 1) + (ru ? ' мс' : ' ms'); }
src.addEventListener('input', () => safe(showCode));
safe(showCode);

/* recorded: the JavaScript and Python compilers compared (runs/latest/toyc_parity.tsv). Chapter 16's Predict
   (p-ln) asks how many kernels layer norm fuses into; until it is answered (answers are shared across pages) or
   opened anyway, that row's fused count is "?" */
let lnPeek = false;
function parity() {
  const P = G.rec('toyc_parity', 'passes'), O = G.rec('toyc_parity', 'outputs'), C = G.rec('toyc_parity', 'c_run'), E = G.rec('toyc_parity', 'errors'), K = G.rec('toyc_parity', 'compile') || [];
  if (!P) { console.error('record missing: toyc_parity'); $('parE').textContent = L.parMissing; return; }
  const ex = [...new Set(P.map(r => r.example))];
  $('parT').querySelector('tbody').innerHTML = ex.map(e => {
    const ps = P.filter(r => r.example === e), ok = ps.filter(r => +r.text_equal && +r.log_equal).length;
    const same = O.filter(r => r.example === e && r.compare === 'python_vs_js').every(r => +r.bit_identical === 1);
    const cs = C.filter(r => r.example === e), md = Math.max(...cs.map(r => +r.max_abs_diff));
    const k = v => (cs.find(r => r.variant === v) || {}).kernels;
    const kc = K.find(r => r.example === e), eq = kc && ['kernels_equal', 'cost_equal', 'plan_equal', 'c_equal'].every(f => +kc[f] === 1);
    const hide = e === 'layernorm' && !lnPeek && !G.answered('p-ln');
    return `<tr><td><code>${esc(e)}</code></td><td>${ok} / ${ps.length}</td><td>${same ? L.yes : L.no}</td><td>${kc ? (eq ? L.yes : L.no) : '—'}</td><td>${ex1(md)}</td><td>${k('unfused')} → ${hide ? '?' : k('fused')}</td></tr>`;
  }).join('');
  const hid = ex.includes('layernorm') && !lnPeek && !G.answered('p-ln'), tbl = $('parT').closest('div');
  if (tbl._note) { tbl._note.remove(); tbl._note = null; }
  if (hid) {
    const n = document.createElement('p'); n.className = 'gated';
    n.innerHTML = `<span>${L.lnGate}</span> <button class="btn sm" type="button">${esc(G.t('showAnyway'))}</button>`;
    n.querySelector('button').onclick = () => { lnPeek = true; safe(parity); };
    tbl.after(n); tbl._note = n;
  }
  if (E) { const eq = E.filter(r => +r.equal).length;
    $('parE').innerHTML = (ru ? `${eq} из ${E.length} ошибочных программ дают в обоих компиляторах одно и то же сообщение, например: ` : `${eq} of ${E.length} malformed programs give the same error message in both, for example: `) + `<code>${esc(E[1].js_message)}</code>.`; }
}
safe(parity);
}
