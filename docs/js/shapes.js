/* Chapter 13: shapes, quantisation and memory. Built on window.TC; this chapter's own additions:
   - symbolic(): compiles a program with a symbolic dimension by compiling it at four sample sizes and
     fitting every number of the generated code that changes as a polynomial in the symbol;
   - a request-stream model of recompilation, padding and bucketing;
   - int8 affine quantisation and an integer matrix-vector product with fixed-point requantisation;
   - minifloat rounding for bf16, fp16 and the two fp8 formats;
   - an offset-based memory planner (in order or largest first, with in-place reuse) over TC.kernels,
     and a search for the kernel order with the lowest peak. */
{
const {$, esc, nf, seg, safe, lang, hl, pl, answered} = window.G, TC = window.TC;
// the notebook design preview draws some figures in its own language (outlined, mono labels)
const NB = document.documentElement.dataset.style === 'notebook';
const ru = lang === 'ru', TM = ru ? 'модель' : 'model', TL = ru ? 'вживую, ваш браузер' : 'live, your browser';
const L = ru ? {
  presets: ['Полносвязный слой', 'MLP', 'Голова внимания', 'Нормализация слоя'],
  kv: ['компиляция', n => pl(n, 'число зависит от символа', 'числа зависят от символа', 'чисел зависят от символа'), 'наибольшее расхождение', n => pl(n, 'охранное условие', 'охранных условия', 'охранных условий')],
  ok: (s, n) => `Скомпилировано один раз для любого ${s}; ${n} ${pl(n, 'число', 'числа', 'чисел')} в коде — выражения от ${s}.`,
  noSym: 'В квадратных скобках нет символьного измерения. Напишите, например, x[B, 128].',
  twoSym: 'Эта демонстрация поддерживает одно символьное измерение.', poly: 'Код зависит от символа не как многочлен степени до 2.', struct: 'Структура кода меняется вместе с размером, поэтому такую программу придётся специализировать.',
  run: s => `Запуск с ${s} =`, cmp: (s, v, d) => `Общий код при ${s} = ${v} в сравнении с кодом, специализированным для ${s} = ${v}, и с интерпретатором: расхождение ${d}.`,
  guards: (s, lim, t, n) => [`${s} ≥ 2: при размере 1 toyc генерирует другой код (тензор из одного элемента читается как скаляр), поэтому 1 надо специализировать или проверять`, `${s} ≤ ${lim}: иначе индексы самого большого тензора, ${t} из ${n} элементов, не помещаются в 32-битное целое в коде на C или WGSL`],
  fitFail: 'Эту программу не удалось свести к одной символьной функции.',
  tooBig: 'Программа слишком велика, чтобы выполнить её на этой странице при любом значении ползунка.',
  dist: ['равномерно 1–64', 'обычно 32', 'растущие длины'], strat: ['специализировать каждый размер', 'automatic dynamic', 'корзины степеней двойки', 'дополнять до 64', 'символьный с начала'],
  sth: ['стратегия', 'компиляций', 'доля дополнения', 'время'], req: 'запросы по порядку', compile: 'компиляция', pad: 'дополнение', rows: 'полезные строки',
  bits: 'бит', gran: ['на тензор', 'на канал (строку)'], sch: ['симметрично', 'асимметрично'], outl: 'Выброс в строке 3',
  qkv: ['SQNR', 'наибольшая ошибка', 'средняя относительная ошибка'], qth: ['строка', 'масштаб', 'нулевая точка', 'наибольшая ошибка'],
  mth: ['выход', 'float', 'int32-аккумулятор', 'q выхода', 'после деквантования', 'ошибка'],
  formats: ['формат', 'бит', 'порядок', 'мантисса', 'наибольшее', 'наименьшее нормальное', 'наименьшее субнормальное', 'шаг у 1', 'бесконечность'],
  conv: ['формат', 'ближайшее', 'относительная ошибка', 'биты: знак | порядок | мантисса'], ovf: 'переполнение', nan: 'NaN (или 448 при насыщающем преобразовании)', yes: 'есть', no: 'нет',
  planP: ['MLP', 'Голова внимания', 'Нормализация слоя', 'Три ветви'], reuse: ['без повторного использования', 'по порядку', 'сначала крупные'], fusion: 'слияние', inplace: 'на месте',
  pkv: ['без планирования', 'арена', 'пик живых данных', 'план игрушечного компилятора'], step: 'ядро', peak: 'пик', arena: 'арена',
  ord: ['как написано', 'сначала вглубь', 'лучший порядок (перебор)'], peakOf: p => `пик ${p}`,
  ck: (m, o, k, L) => `Хранится ${m} ${pl(m, 'активация слоя', 'активации слоёв', 'активаций слоёв')} из ${L}; пересчёт: ${o} % к шагу обучения при k = ${k}.`,
  hov: n => `${n} ${pl(n, 'ядро', 'ядра', 'ядер')}. Наведите курсор на столбец, коснитесь его или передвиньте ползунок, чтобы увидеть, что живо на этом шаге.`,
  ordCap: 'Байты живых значений после каждого ядра, float32, по временам жизни значений. Пик выделен красным.',
  noRec: 'Записи gpu_recompiles в этой сборке нет, поэтому в разделе нет чисел.',
  mem: 'память, активаций', over: 'пересчёт, % шага',
} : {
  presets: ['Dense layer', 'MLP', 'Attention head', 'Layer norm'],
  kv: ['compilation', n => n === 1 ? 'number depends on the symbol' : 'numbers depend on the symbol', 'largest difference', n => n === 1 ? 'guard' : 'guards'],
  ok: (s, n) => `Compiled once for every ${s}; ${n} numbers in the code are expressions in ${s}.`,
  noSym: 'No symbolic dimension between square brackets. Write, for example, x[B, 128].',
  twoSym: 'This demonstration handles one symbolic dimension.', poly: 'The code does not depend on the symbol as a polynomial of degree up to 2.', struct: 'The structure of the code changes with the size, so this program has to be specialised.',
  run: s => `Run with ${s} =`, cmp: (s, v, d) => `The shared code at ${s} = ${v} compared with the code specialised for ${s} = ${v} and with the interpreter: the difference is ${d}.`,
  guards: (s, lim, t, n) => [`${s} ≥ 2: at size 1 toyc generates different code (a one-element tensor is read as a scalar), so 1 has to be specialised or checked`, `${s} ≤ ${lim}: beyond it the largest tensor, ${t} with ${n} elements, has indices that do not fit a 32-bit integer in C or WGSL code`],
  fitFail: 'This program could not be fitted as one symbolic function.',
  tooBig: 'This program is too large to run on this page at any value of the slider.',
  dist: ['uniform 1–64', 'mostly 32', 'growing lengths'], strat: ['specialise every size', 'automatic dynamic', 'power-of-two buckets', 'pad to 64', 'symbolic from the start'],
  sth: ['strategy', 'compilations', 'padding', 'time'], req: 'requests in order', compile: 'compilation', pad: 'padding', rows: 'useful rows',
  bits: 'bits', gran: ['per tensor', 'per channel (row)'], sch: ['symmetric', 'asymmetric'], outl: 'An outlier in row 3',
  qkv: ['SQNR', 'largest error', 'mean relative error'], qth: ['row', 'scale', 'zero point', 'largest error'],
  mth: ['output', 'float', 'int32 acc.', 'output q', 'dequant.', 'error'],
  formats: ['format', 'bits', 'exponent', 'mantissa', 'largest', 'smallest normal', 'smallest subnormal', 'step near 1', 'infinity'],
  conv: ['format', 'nearest', 'relative error', 'bits: sign | exponent | mantissa'], ovf: 'overflow', nan: 'NaN (or 448 in a saturating conversion)', yes: 'yes', no: 'no',
  planP: ['MLP', 'Attention head', 'Layer norm', 'Three branches'], reuse: ['no reuse', 'in order', 'largest first'], fusion: 'fusion', inplace: 'in place',
  pkv: ['unplanned', 'arena', 'peak of live data', 'toy compiler\'s plan'], step: 'kernel', peak: 'peak', arena: 'arena',
  ord: ['as written', 'depth first', 'best order (search)'], peakOf: p => `peak ${p}`,
  ck: (m, o, k, L) => `${m} layer activations of ${L} are stored; recomputation adds ${o} % to a training step at k = ${k}.`,
  hov: n => `${n} kernels. Point at or tap a column, or use the slider, to see what is live at that step.`,
  ordCap: 'Bytes of live values after each kernel, float32, from the values\' lifetimes. The peak is red.',
  noRec: 'The record gpu_recompiles is missing from this build, so this section has no numbers.',
  mem: 'memory, activations', over: 'recompute, % of a step',
};
const MB = b => b >= 1 << 20 ? nf(b / (1 << 20), 2) + (ru ? ' МиБ' : ' MiB') : b >= 1024 ? nf(b / 1024, 0) + (ru ? ' КиБ' : ' KiB') : nf(b) + (ru ? ' Б' : ' B');
const rne = x => { const f = Math.floor(x), d = x - f; return d > 0.5 ? f + 1 : d < 0.5 ? f : (f % 2 === 0 ? f : f + 1); };   // round half to even
const kvs = (el, a) => { el.innerHTML = a.map(x => `<div><b>${x[0]}</b>${x[1]}</div>`).join(''); };
// small and large numbers: 3.8e-6 in English, 3,8 · 10⁻⁶ in Russian (decimal comma, no e-notation)
const SUP = {'-': '⁻', '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴', '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹'};
const fe = (v, d = 1) => { if (!ru) return v.toExponential(d); const [m, e] = v.toExponential(d).split('e'); return +e === 0 ? nf(+m, d) : `${nf(+m, d)} · 10${String(+e).replace(/./g, c => SUP[c])}`; };

/* ---------- hero: one compilation for every batch ---------- */
const PRE = [
`${ru ? '# полносвязный слой над пакетом из B строк' : '# a dense layer over a batch of B rows'}
input x[B, 128]
param W[128, 64]
param b[64]
h = relu(x @ W + b)
output h`,
`${ru ? '# двухслойный перцептрон' : '# a two-layer perceptron'}
input x[B, 64]
param W1[64, 128]
param b1[128]
param W2[128, 10]
h = gelu(x @ W1 + b1)
y = softmax(h @ W2, axis=1)
output y`,
`${ru ? '# внимание над последовательностью из S токенов' : '# attention over a sequence of S tokens'}
input q[S, 32]
input k[S, 32]
input v[S, 32]
p = softmax(q @ k.T * 0.17677, axis=1)
o = p @ v
output o`,
`${ru ? '# нормализация слоя над пакетом из B строк' : '# layer norm over a batch of B rows'}
input x[B, 256]
param g[256]
param s[256]
mu = mean(x, axis=1)
d = x - mu
v = mean(d * d, axis=1)
y = d / sqrt(v + 0.00001) * g + s
output y`];
const SAMPLES = [1009, 2003, 3001, 4001];
const TOK = /([A-Za-z_$][\w$]*)|(\d+\.?\d*(?:[eE][-+]?\d+)?)|(\s+)|([\s\S])/g;
const toks = s => { const out = []; let m; TOK.lastIndex = 0; while ((m = TOK.exec(s))) out.push(m[2] !== undefined ? {n: +m[2], t: m[0]} : {t: m[0]}); return out; };
const subst = (src, sym, v) => src.replace(/\[([^\]]*)\]/g, (all, inner) => '[' + inner.replace(new RegExp('\\b' + sym + '\\b', 'g'), v) + ']');
const prepare = g => { const d = TC.decompose(g).g; return TC.fuse(d).g; };
function polyStr(c, s) {   // c = [c0, c1, c2]
  const t = [];
  if (c[2]) t.push(c[2] === 1 ? `${s} * ${s}` : `${s} * ${s} * ${c[2]}`);
  if (c[1]) t.push(c[1] === 1 ? s : `${s} * ${c[1]}`);
  if (c[0] || !t.length) t.push(String(c[0]));
  return t.join(' + ').replace(/\+ -/g, '- ');
}
function symbolic(src) {
  const dims = [...src.matchAll(/\[([^\]]*)\]/g)].flatMap(m => m[1].split(',').map(x => x.trim())).filter(x => /^[A-Za-z_]\w*$/.test(x));
  const syms = [...new Set(dims)];
  if (!syms.length) return {err: L.noSym};
  if (syms.length > 1) return {err: L.twoSym};
  const s = syms[0];
  const codes = SAMPLES.map(v => TC.codegenJS(prepare(TC.compile(subst(src, s, v)))));
  const T = codes.map(toks);
  if (T.some(t => t.length !== T[0].length)) return {err: L.struct};
  const exprs = [], parts = [];
  for (let i = 0; i < T[0].length; i++) {
    const v = T.map(t => t[i]);
    if (v[0].n === undefined) { if (v.some(x => x.t !== v[0].t)) return {err: L.struct}; parts.push(v[0].t); continue; }
    if (v.every(x => x.n === v[0].n)) { parts.push(v[0].t); continue; }
    // fit c0 + c1 s + c2 s^2 through the first three samples, check the fourth
    const [x0, x1, x2] = SAMPLES, [y0, y1, y2] = v.map(x => x.n);
    const d1 = (y1 - y0) / (x1 - x0), d2 = (y2 - y1) / (x2 - x1), c2 = (d2 - d1) / (x2 - x0), c1 = d1 - c2 * (x0 + x1), c0 = y0 - c1 * x0 - c2 * x0 * x0;
    const c = [c0, c1, c2].map(Math.round), f = x => c[0] + c[1] * x + c[2] * x * x;
    if (SAMPLES.some((x, k) => f(x) !== v[k].n)) return {err: L.poly};
    exprs.push({c, e: polyStr(c, s), float: /[.eE]/.test(v[0].t)});
    parts.push(`SYM${exprs.length - 1}SYM`);
  }
  const body = parts.join('').replace(/^function model\(/m, `function model(${s}, `);
  const js = body.replace(/SYM(\d+)SYM/g, (m, k) => `(${exprs[k].e})`);
  const html = hl(body, 'js').replace(/SYM(\d+)SYM/g, (m, k) => `<mark class="sym">(${esc(exprs[k].e)})</mark>`);
  const fn = new Function(js + '\nreturn model;')();
  // the largest index the code computes: the element count of the largest tensor it indexes (inputs and parameters
  // too, whose sizes never appear in the code as numbers), fitted as a polynomial in the symbol like the code's numbers
  const gs = SAMPLES.map(v => prepare(TC.compile(subst(src, s, v))));
  let big = null;
  gs[0].nodes.forEach((n, id) => {
    if (n.op === 'const' || gs.some(g => !g.nodes[id] || !g.nodes[id].shape)) return;
    const [y0, y1, y2] = gs.map(g => TC.size(g.nodes[id].shape)), [x0, x1, x2] = SAMPLES;
    const d1 = (y1 - y0) / (x1 - x0), d2 = (y2 - y1) / (x2 - x1), c2 = (d2 - d1) / (x2 - x0), c1 = d1 - c2 * (x0 + x1);
    const c = [y0 - c1 * x0 - c2 * x0 * x0, c1, c2].map(Math.round);
    // the largest count wins; between equal counts, a tensor the program names (p, not %5)
    const cmp = !big ? 1 : c[2] - big.c[2] || c[1] - big.c[1] || c[0] - big.c[0] || (n.name && !big.named ? 1 : 0);
    if (cmp > 0) big = {c, name: TC.label(gs[0], id), named: !!n.name};
  });
  if (!big || (big.c[1] <= 0 && big.c[2] <= 0)) return {err: L.fitFail};
  // the largest size whose count stays below 2^31, by bisection with a bounded number of steps
  const cnt = x => big.c[0] + big.c[1] * x + big.c[2] * x * x;
  let lo = 0, hi = 2 ** 31, it = 0;
  while (hi - lo > 1 && it++ < 64) { const m = Math.floor((lo + hi) / 2); if (cnt(m) < 2 ** 31) lo = m; else hi = m; }
  if (hi - lo > 1 || lo < 2) return {err: L.fitFail};
  const term = (k, p) => k === 0 ? '' : (k === 1 ? '' : k + '·') + s + (p === 2 ? '²' : '');
  const cntS = [term(big.c[2], 2), term(big.c[1], 1), big.c[0] ? String(big.c[0]) : ''].filter(Boolean).join(' + ').replace(/\+ -/g, '− ');
  // the slider runs the program on the page: it stops where the largest tensor would pass 4 million elements
  let runMax = 0; for (let x = 2; x <= 64; x++) if (cnt(x) <= 2 ** 22) runMax = x;
  return {s, exprs, html, fn, lim: lo, big: big.name, cnt: cntS, runMax};
}
let hp = 0, SY = null;
const src = $('src'); src.value = PRE[0];
seg($('hP'), L.presets, hp, i => { hp = i; src.value = PRE[i]; safe(heroBuild); });
function heroBuild() {
  try { SY = symbolic(src.value); } catch (e) { SY = {err: e.message}; }
  const m = $('msg');
  if (SY.err) { m.className = 'err'; m.textContent = SY.err; $('hCode').textContent = ''; kvs($('hK'), []); $('hG').innerHTML = ''; return; }
  m.className = 'ok'; m.textContent = L.ok(SY.s, SY.exprs.length);
  $('hCode').innerHTML = `<code>${SY.html}</code>`;
  $('hRl').textContent = L.run(SY.s);
  $('hG').innerHTML = L.guards(SY.s, nf(SY.lim), SY.big, SY.cnt).map(x => `<li>${esc(x)}</li>`).join('');
  const ex = [...new Map(SY.exprs.map(x => [x.e, x])).values()].map(x => `<code>${esc(x.e)}</code>`);
  $('symL').innerHTML = ex.length > 1 ? ex.slice(0, -1).join(', ') + (ru ? ' и ' : ' and ') + ex[ex.length - 1] : ex.join('');
  const r = $('hR'); r.max = Math.max(2, SY.runMax); if (+r.value > +r.max) r.value = r.max;
  heroRun();
}
function heroRun() {
  if (!SY || SY.err) return;
  if (!SY.runMax) { $('hC').textContent = L.tooBig; kvs($('hK'), []); return; }
  const v = +$('hR').value; $('hRv').textContent = v;
  const g = TC.compile(subst(src.value, SY.s, v)), inp = TC.sample(g, 3), ins = g.nodes.filter(n => n.op === 'input' || n.op === 'param').map(n => inp[n.name]);
  const ref = TC.run(g, inp), got = SY.fn(v, ...ins), spec = TC.compileJS(prepare(g)).fn(...ins);
  const d = Math.max(TC.maxDiff(ref, got), TC.maxDiff(spec, got));
  kvs($('hK'), [['1', L.kv[0]], [SY.exprs.length, L.kv[1](SY.exprs.length)], [fe(d), L.kv[2]], [2, L.kv[3](2)]]);
  $('hC').innerHTML = `<span class="tag live">${TL}</span> ` + esc(L.cmp(SY.s, v, fe(d)));
}
src.addEventListener('input', () => safe(heroBuild));
$('hR').addEventListener('input', () => safe(heroRun));
safe(heroBuild);

/* predict: padding with power-of-two buckets */
const bucket = b => 2 ** Math.ceil(Math.log2(b));
safe(() => { let a = 0, p = 0; for (let b = 1; b <= 64; b++) { a += b; p += bucket(b); } $('pP').textContent = nf(100 * (p - a) / p, 1) + ' %'; $('pA').textContent = nf(a); $('pB').textContent = nf(p); });

/* ---------- guards and recompilation: a stream of requests ---------- */
let gd = 0, gs = 1;
function stream() {
  let s = 12345; const r = () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 2 ** 32; };
  return Array.from({length: 60}, (_, i) => gd === 0 ? 1 + Math.floor(r() * 64) : gd === 1 ? (r() < 0.8 ? 32 : 1 + Math.floor(r() * 64)) : Math.min(64, 2 + Math.floor(i * 62 / 59)));
}
function simulate(reqs, k, C, slow) {
  const seen = new Set(); let compiles = 0, rows = 0, useful = 0, dyn = false; const ev = [];
  for (const b of reqs) {
    let key, run = b, c = false;
    if (k === 0) key = b;
    else if (k === 1) { if (!dyn && seen.size && !seen.has(b)) { dyn = true; } key = dyn ? 'sym' : b; }
    else if (k === 2) { key = bucket(b); run = key; }
    else if (k === 3) { key = 64; run = 64; }
    else key = 'sym';
    if (!seen.has(key)) { seen.add(key); compiles++; c = true; }
    rows += run * (key === 'sym' ? 1 + slow : 1); useful += b; ev.push({b, run, c});
  }
  const pad = ev.reduce((a, e) => a + e.run - e.b, 0) / ev.reduce((a, e) => a + e.run, 0);
  return {compiles, pad, time: compiles * C + rows * 0.05, ev};
}
function guards() {
  const C = +$('gC').value, slow = +$('gS').value / 100; $('gCv').textContent = nf(C) + (ru ? ' мс' : ' ms'); $('gSv').textContent = nf(slow * 100) + ' %';
  const reqs = stream(), res = L.strat.map((_, k) => simulate(reqs, k, C, slow));
  const best = Math.min(...res.map(r => r.time));
  $('gT').innerHTML = `<thead><tr>${L.sth.map((h, i) => `<th${i ? ' class="n"' : ''}>${h}</th>`).join('')}</tr></thead><tbody>` + res.map((r, k) => `<tr${k === gs ? ' class="sel"' : ''}><td data-l="${L.sth[0]}">${L.strat[k]}</td><td class="n" data-l="${L.sth[1]}">${r.compiles}</td><td class="n" data-l="${L.sth[2]}">${nf(100 * r.pad, 1)} %</td><td class="n" data-l="${L.sth[3]}">${r.time === best ? '<b>' : ''}${nf(r.time / 1000, 2)} ${ru ? 'с' : 's'}${r.time === best ? '</b>' : ''}</td></tr>`).join('') + '</tbody>';
  const svg = $('gG'), W = svg.clientWidth || 500, H = svg.clientHeight || 200, ev = res[gs].ev, pad = 34, top = 18, bw = (W - pad - 8) / ev.length;
  const Y = v => H - 26 - v / 64 * (H - 26 - top - 6);
  // rows axis: a request computes at most 64 rows
  let s = [0, 32, 64].map(v => `<line x1="${pad}" x2="${W - 8}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--ln2)" stroke-width="1"/><text class="ax" x="${pad - 6}" y="${Y(v) + 4}" text-anchor="end">${v}</text>`).join('');
  ev.forEach((e, i) => {
    const x = pad + i * bw;
    s += `<rect x="${x + 1}" y="${Y(e.run)}" width="${Math.max(1, bw - 2)}" height="${Y(e.b) - Y(e.run)}" fill="var(--y)"/>`;
    s += `<rect x="${x + 1}" y="${Y(e.b)}" width="${Math.max(1, bw - 2)}" height="${Y(0) - Y(e.b)}" fill="var(--b)"/>`;
    if (e.c) s += `<rect x="${x + 1}" y="${top - 12}" width="${Math.max(2, bw - 2)}" height="10" fill="var(--r)"/>`;
  });
  s += `<line x1="${pad}" x2="${W - 8}" y1="${Y(0)}" y2="${Y(0)}" stroke="var(--ln)" stroke-width="2"/><text class="ax" x="${pad}" y="${H - 6}">${L.req}</text>`;
  svg.innerHTML = s;
  $('gL').innerHTML = `<span><i style="background:var(--r)"></i>${L.compile}</span><span><i style="background:var(--b)"></i>${L.rows}</span><span><i style="background:var(--y)"></i>${L.pad}</span>`;
}
seg($('gD'), L.dist, gd, i => { gd = i; safe(guards); });
seg($('gK'), L.strat, gs, i => { gs = i; safe(guards); });
['gC', 'gS'].forEach(id => $(id).addEventListener('input', () => safe(guards)));
new ResizeObserver(() => safe(guards)).observe($('gF'));

/* ---------- int8 quantisation of a weight matrix ---------- */
const R = 8, C = 16;
function weights(outlier) {
  let s = 99; const r = () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 2 ** 32 - 0.5; };
  const sc = [0.04, 0.08, 0.15, 0.3, 0.6, 1.0, 0.2, 0.05];
  const W = Array.from({length: R}, (_, i) => Array.from({length: C}, () => sc[i] * (r() + r() + r())));
  if (outlier) W[2][5] = 8 * Math.max(...W[2].map(Math.abs));
  return W;
}
function qparams(vals, bits, sym) {
  if (sym) { const qmax = 2 ** (bits - 1) - 1, m = Math.max(...vals.map(Math.abs)) || 1; return {s: m / qmax, z: 0, lo: -qmax, hi: qmax}; }
  const lo = -(2 ** (bits - 1)), hi = 2 ** (bits - 1) - 1, mn = Math.min(0, ...vals), mx = Math.max(0, ...vals), s = (mx - mn) / (hi - lo) || 1;
  return {s, z: Math.max(lo, Math.min(hi, rne(lo - mn / s))), lo, hi};
}
const quant = (x, p) => Math.max(p.lo, Math.min(p.hi, rne(x / p.s) + p.z));
const deq = (q, p) => p.s * (q - p.z);
let qg = 1, qs = 0, qo = false;
function grid(svg, M, f) {
  const cw = 20, chh = 20; svg.setAttribute('viewBox', `0 0 ${C * cw} ${R * chh}`);
  svg.innerHTML = M.flatMap((row, i) => row.map((v, j) => { const [fill, op] = f(v, i, j); return `<rect x="${j * cw}" y="${i * chh}" width="${cw - 1.5}" height="${chh - 1.5}" fill="${fill}" fill-opacity="${op.toFixed(3)}"/>`; })).join('');
}
function quantW() {
  const bits = +$('qb').value; $('qbv').textContent = bits;
  const W = weights(qo), P = qg === 1 ? W.map(row => qparams(row, bits, qs === 0)) : Array(R).fill(qparams(W.flat(), bits, qs === 0));
  const Q = W.map((row, i) => row.map(v => quant(v, P[i]))), D = Q.map((row, i) => row.map(q => deq(q, P[i])));
  const E = W.map((row, i) => row.map((v, j) => Math.abs(v - D[i][j])));
  const wm = Math.max(...W.flat().map(Math.abs)), em = Math.max(...E.flat()) || 1;
  grid($('qW'), W, v => [v >= 0 ? 'var(--b)' : 'var(--r)', Math.min(1, Math.sqrt(Math.abs(v) / wm))]);
  grid($('qE'), E, v => ['var(--r)', v / em]);
  const sw = W.flat().reduce((a, v) => a + v * v, 0), se = E.flat().reduce((a, v) => a + v * v, 0);
  const rel = W.flat().reduce((a, v, k) => a + (Math.abs(v) > 1e-9 ? E.flat()[k] / Math.abs(v) : 0), 0) / (R * C);
  kvs($('qK'), [[nf(10 * Math.log10(sw / se), 1) + ' dB', L.qkv[0]], [nf(em, 4), L.qkv[1]], [nf(100 * rel, 1) + ' %', L.qkv[2]]]);
  $('qT').innerHTML = `<thead><tr>${L.qth.map((h, i) => `<th${i ? ' class="n"' : ''}>${h}</th>`).join('')}</tr></thead><tbody>` + P.map((p, i) => `<tr><td data-l="${L.qth[0]}">${i + 1}</td><td class="n" data-l="${L.qth[1]}">${fe(p.s, 2)}</td><td class="n" data-l="${L.qth[2]}">${p.z}</td><td class="n" data-l="${L.qth[3]}">${nf(Math.max(...E[i]), 4)}</td></tr>`).join('') + '</tbody>';
  intMM(W);
}
seg($('qG'), L.gran, qg, i => { qg = i; safe(quantW); });
seg($('qS'), L.sch, qs, i => { qs = i; safe(quantW); });
$('qO').textContent = L.outl; $('qO').onclick = () => { qo = !qo; $('qO').classList.toggle('on', qo); $('qO').setAttribute('aria-pressed', qo); safe(quantW); };
$('qb').addEventListener('input', () => safe(quantW));

/* ---------- the integer matrix-vector product ---------- */
let mr = 2;
function intMM(W) {
  let s = 7; const r = () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 2 ** 32; };
  const x = Array.from({length: C}, () => Math.max(-0.4, 3 * r() - 0.6));             // activations after a leaky layer: mostly positive
  const px = qparams(x, 8, false), qx = x.map(v => quant(v, px));                      // int8 asymmetric, per tensor
  const pw = W.map(row => qparams(row, 8, true)), qw = W.map((row, i) => row.map(v => quant(v, pw[i])));   // int8 symmetric, per channel
  const y = W.map(row => row.reduce((a, w, j) => a + w * x[j], 0));
  const py = qparams(y, 8, false);
  const out = W.map((_, i) => {
    let acc = 0; for (let j = 0; j < C; j++) acc += qw[i][j] * (qx[j] - px.z);         // int32 accumulation
    const M = pw[i].s * px.s / py.s, e = Math.floor(Math.log2(M)), M0 = Math.round(M / 2 ** e * 2 ** 30), sh = 30 - e;
    const prod = BigInt(acc) * BigInt(M0), half = 1n << BigInt(sh - 1);
    const q0 = Number((prod + (prod >= 0n ? half : -half)) / (1n << BigInt(sh)));     // rounding shift
    const qy = Math.max(py.lo, Math.min(py.hi, q0 + py.z));
    return {acc, M, M0, sh, qy, yd: deq(qy, py), y: y[i]};
  });
  $('mT').innerHTML = `<thead><tr>${L.mth.map((h, i) => `<th${i ? ' class="n"' : ''}>${h}</th>`).join('')}</tr></thead><tbody>` + out.map((o, i) => `<tr class="${i === mr ? 'sel' : ''}" data-i="${i}" tabindex="0" role="button" aria-pressed="${i === mr}"><td data-l="${L.mth[0]}">y${i + 1}</td><td class="n" data-l="${L.mth[1]}">${nf(o.y, 4)}</td><td class="n" data-l="${L.mth[2]}">${o.acc}</td><td class="n" data-l="${L.mth[3]}">${o.qy}</td><td class="n" data-l="${L.mth[4]}">${nf(o.yd, 4)}</td><td class="n" data-l="${L.mth[5]}">${nf(Math.abs(o.yd - o.y), 4)}</td></tr>`).join('') + '</tbody>';
  $('mT').onclick = e => { const tr = e.target.closest('tr[data-i]'); if (tr) { mr = +tr.dataset.i; intMM(W); } };
  $('mT').onkeydown = e => { const tr = e.target.closest('tr[data-i]'); if (tr && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); mr = +tr.dataset.i; intMM(W); $('mT').querySelector(`tr[data-i="${mr}"]`)?.focus(); } };
  const o = out[mr];
  $('mS').textContent = ru
    ? `y${mr + 1}: acc = Σ qw[${mr + 1}][j] · (qx[j] ${px.z < 0 ? '+ ' + (-px.z) : '− ' + px.z}) = ${o.acc}   (int32)\nM = s_w · s_x / s_y = ${fe(o.M, 4)} ≈ ${o.M0} · 2^−${o.sh}\nq_y = round(acc · ${o.M0} / 2^${o.sh}) + ${py.z} = ${o.qy}\ny ≈ s_y · (q_y − z_y) = ${nf(o.yd, 4)}   (float: ${nf(o.y, 4)})`
    : `y${mr + 1}: acc = Σ qw[${mr + 1}][j] · (qx[j] ${px.z < 0 ? '+ ' + (-px.z) : '− ' + px.z}) = ${o.acc}   (int32)\nM = s_w · s_x / s_y = ${o.M.toExponential(4)} ≈ ${o.M0} · 2^−${o.sh}\nq_y = round(acc · ${o.M0} / 2^${o.sh}) + ${py.z} = ${o.qy}\ny ≈ s_y · (q_y − z_y) = ${nf(o.yd, 4)}   (float: ${nf(o.y, 4)})`;
}
function overflow() {
  const K = 2 ** +$('mK').value, worst = K * 127 * 255;
  $('mKv').textContent = nf(K);
  const bits = Math.ceil(Math.log2(worst + 1)) + 1;
  $('mO').innerHTML = `<span class="tag mod">${TM}</span> ` + esc(ru
    ? `Худший случай |acc| ≤ K · 127 · 255 = ${nf(worst)}: нужно ${bits} бит со знаком. ${bits <= 16 ? 'Хватает int16.' : bits <= 32 ? 'int16 переполнится, int32 хватает.' : 'Переполнится даже int32, поэтому суммируют блоками или в int64.'}`
    : `Worst case |acc| ≤ K · 127 · 255 = ${nf(worst)}: ${bits} signed bits. ${bits <= 16 ? 'int16 suffices.' : bits <= 32 ? 'int16 would overflow, int32 suffices.' : 'Even int32 overflows, so accumulate in blocks or in int64.'}`);
}
$('mK').addEventListener('input', () => safe(overflow));
safe(quantW); safe(overflow);

/* ---------- floating-point formats ---------- */
const FMT = [
  {n: 'fp32', E: 8, M: 23, inf: true}, {n: 'bf16', E: 8, M: 7, inf: true}, {n: 'fp16', E: 5, M: 10, inf: true},
  {n: 'fp8 e5m2', E: 5, M: 2, inf: true}, {n: 'fp8 e4m3', E: 4, M: 3, inf: false}];
FMT.forEach(f => {
  f.bias = 2 ** (f.E - 1) - 1; f.emin = 1 - f.bias;
  f.emax = f.inf ? 2 ** f.E - 2 - f.bias : 2 ** f.E - 1 - f.bias;       // e4m3 uses the all-ones exponent for numbers
  f.max = f.inf ? (2 - 2 ** -f.M) * 2 ** f.emax : (2 - 2 * 2 ** -f.M) * 2 ** f.emax;   // e4m3: mantissa 111 at the top exponent is NaN
});
function roundTo(x, f) {
  if (x === 0 || !isFinite(x)) return x;
  const a = Math.abs(x), e = Math.max(f.emin, Math.floor(Math.log2(a))), step = 2 ** (e - f.M);
  const v = Math.sign(x) * rne(a / step) * step;
  return Math.abs(v) > f.max ? (f.inf ? Math.sign(x) * Infinity : NaN) : v;
}
function bitsOf(v, f) {
  if (isNaN(v)) return null;
  const sg = v < 0 || Object.is(v, -0) ? 1 : 0, a = Math.abs(v);
  let ex = 0, ma = 0;
  if (a === Infinity) { ex = 2 ** f.E - 1; ma = 0; }
  else if (a > 0) { const e = Math.floor(Math.log2(a)); if (e < f.emin) { ex = 0; ma = Math.round(a / 2 ** (f.emin - f.M)); } else { ex = e + f.bias; ma = Math.round((a / 2 ** e - 1) * 2 ** f.M); } }
  return [String(sg), ex.toString(2).padStart(f.E, '0'), ma.toString(2).padStart(f.M, '0')];
}
// table values: a power of ten in superscript, the decimal separator of the page's language
const sci = v => { if (v === 0) return '0'; if (Math.abs(v) >= 1e5 || Math.abs(v) < 1e-3) { const [m, e] = v.toExponential(3).split('e'); return `${nf(+m, 3)} · 10${String(+e).replace(/./g, c => SUP[c])}`; } return Number(v.toPrecision(6)).toLocaleString(ru ? 'ru-RU' : 'en-US', {maximumFractionDigits: 10}); };
safe(() => {
  $('fT').innerHTML = `<thead><tr>${L.formats.map((h, i) => `<th${i ? ' class="n"' : ''}>${h}</th>`).join('')}</tr></thead><tbody>` + FMT.map(f => `<tr><td data-l="${L.formats[0]}"><b>${f.n}</b></td><td class="n" data-l="${L.formats[1]}">${1 + f.E + f.M}</td><td class="n" data-l="${L.formats[2]}">${f.E}</td><td class="n" data-l="${L.formats[3]}">${f.M}</td><td class="n" data-l="${L.formats[4]}">${sci(f.max)}</td><td class="n" data-l="${L.formats[5]}">${sci(2 ** f.emin)}</td><td class="n" data-l="${L.formats[6]}">${sci(2 ** (f.emin - f.M))}</td><td class="n" data-l="${L.formats[7]}">${sci(2 ** -f.M)}</td><td class="n" data-l="${L.formats[8]}">${f.inf ? L.yes : L.no}</td></tr>`).join('')
    + `<tr><td data-l="${L.formats[0]}"><b>int8</b></td><td class="n" data-l="${L.formats[1]}">8</td><td class="n" data-l="${L.formats[2]}">—</td><td class="n" data-l="${L.formats[3]}">—</td><td class="n" data-l="${L.formats[4]}">127 · s</td><td class="n" data-l="${L.formats[5]}">—</td><td class="n" data-l="${L.formats[6]}">—</td><td class="n" data-l="${L.formats[7]}">s</td><td class="n" data-l="${L.formats[8]}">${L.no}</td></tr></tbody>`;
});
function convert() {
  const x = parseFloat($('fx').value.replace(/[\s\u00a0\u202f]/g, '').replace(',', '.').replace('\u2212', '-'));
  if (!isFinite(x)) { $('fC').innerHTML = ''; return; }
  $('fC').innerHTML = `<thead><tr>${L.conv.map((h, i) => `<th${i === 1 || i === 2 ? ' class="n"' : ''}>${h}</th>`).join('')}</tr></thead><tbody>` + FMT.map(f => {
    const v = roundTo(x, f), b = bitsOf(v, f);
    const shown = isNaN(v) ? L.nan : !isFinite(v) ? (v > 0 ? '+∞ (' : '−∞ (') + L.ovf + ')' : sci(v);
    const rel = isFinite(v) && x !== 0 ? Math.abs(v - x) / Math.abs(x) : NaN;
    return `<tr><td data-l="${L.conv[0]}"><b>${f.n}</b></td><td class="n" data-l="${L.conv[1]}">${esc(shown)}</td><td class="n" data-l="${L.conv[2]}">${isNaN(rel) ? '—' : rel === 0 ? '0' : fe(rel)}</td><td data-l="${L.conv[3]}">${b ? `<span class="bits"><i class="sg">${b[0]}</i><i class="ex">${b[1]}</i><i class="ma">${b[2]}</i></span>` : '—'}</td></tr>`;
  }).join('') + '</tbody>';
}
$('fx').addEventListener('input', () => safe(convert));
safe(convert);

/* ---------- memory planning ---------- */
const PLAN = [
`input x[64, 512]
param W1[512, 1024]
param b1[1024]
param W2[1024, 256]
h = relu(x @ W1 + b1)
y = softmax(h @ W2, axis=1)
output y`,
`input q[256, 64]
input k[256, 64]
input v[256, 64]
p = softmax(q @ k.T * 0.125, axis=1)
o = p @ v
output o`,
`input x[256, 1024]
param g[1024]
param s[1024]
mu = mean(x, axis=1)
d = x - mu
v = mean(d * d, axis=1)
y = d / sqrt(v + 0.00001) * g + s
output y`,
`input x[256, 1024]
a = exp(x) * 2
b = tanh(x) * 3
c = relu(x) - 1
sa = sum(a, axis=1)
sb = sum(b, axis=1)
sc = sum(c, axis=1)
y = sa + sb + sc
output y`];
/* values written by kernels with their lifetimes, kernels taken in the given order */
function lifetimes(g, order) {
  const ks = TC.kernels(g), ord = order || ks.map((_, i) => i), pos = {};
  ord.forEach((k, t) => { pos[k] = t; });
  const vals = [];
  ks.forEach((k, ki) => k.writes.forEach(w => vals.push({id: w, def: pos[ki], last: pos[ki], size: 4 * TC.size(g.nodes[w].shape), out: g.outputs.includes(w), kernel: ki, label: TC.label(g, w)})));
  const byId = Object.fromEntries(vals.map(v => [v.id, v]));
  ks.forEach((k, ki) => k.reads.forEach(r => { if (byId[r]) byId[r].last = Math.max(byId[r].last, pos[ki]); }));
  vals.forEach(v => { if (v.out) v.last = ks.length - 1; });
  return {ks, vals, n: ks.length, byId, ord};
}
function planMem(g, mode, inplace, order) {
  const lt = lifetimes(g, order), {vals, ks, byId} = lt;
  const placed = [];
  const conflicts = (v, off, except) => placed.some(p => p !== except && p.def <= v.last && v.def <= p.last && p.off < off + v.size && off < p.off + p.size);
  const items = mode === 2 ? vals.slice().sort((a, b) => b.size - a.size || a.def - b.def) : vals.slice().sort((a, b) => a.def - b.def);
  let naiveOff = 0;
  for (const v of items) {
    if (mode === 0) { v.off = naiveOff; naiveOff += v.size; placed.push(v); continue; }
    if (inplace && ks[v.kernel].kind === 'elementwise') {   // reuse an input that dies in this kernel, element for element
      const r = ks[v.kernel].reads.map(i => byId[i]).find(p => p && p.off !== undefined && p.last === v.def && p.size === v.size && !p.out && !placed.some(q => q.inplaceOf === p));
      if (r && !conflicts(v, r.off, r)) { v.off = r.off; v.inplaceOf = r; placed.push(v); continue; }
    }
    const cands = [0, ...placed.filter(p => p.def <= v.last && v.def <= p.last).map(p => p.off + p.size)].sort((a, b) => a - b);
    v.off = cands.find(o => !conflicts(v, o)); placed.push(v);
  }
  const arena = Math.max(0, ...vals.map(v => v.off + v.size));
  let peak = 0;
  for (let t = 0; t < lt.n; t++) {   // a value written in place of its input shares that input's bytes at this step
    const live = vals.filter(v => v.def <= t && t <= v.last).reduce((a, v) => a + v.size, 0);
    peak = Math.max(peak, live - vals.filter(v => v.inplaceOf && v.def === t).reduce((a, v) => a + v.size, 0));
  }
  return {...lt, arena, peak, naive: vals.reduce((a, v) => a + v.size, 0)};
}
let pp = 0, pr = 1, pf = false, pi = true, hov = -1;
function planDraw() {
  const g0 = TC.decompose(TC.compile(PLAN[pp])).g, g = pf ? TC.fuse(g0).g : TC.unfused(g0);
  const P = planMem(g, pr, pi), tp = TC.plan(g);
  kvs($('mK2'), [[MB(P.naive), L.pkv[0]], [MB(P.arena), L.pkv[1]], [MB(P.peak), L.pkv[2]], [MB(tp.planned), L.pkv[3]]]);
  const hs = $('mH'); if (+hs.max !== P.n) hs.max = P.n; hs.value = hov + 1; $('mHv').textContent = hov >= 0 ? `${hov + 1} / ${P.n}` : '—';
  const svg = $('mG'), W = svg.clientWidth || 600, H = svg.clientHeight || 340, pl = 66, prr = 12, pt = 12, pb = 46;
  const top = Math.max(P.arena, P.peak) * 1.05 || 1, cw = (W - pl - prr) / P.n;
  const X = t => pl + t * cw, Y = b => H - pb - b / top * (H - pt - pb);
  let s = '';
  for (let k = 0; k <= 4; k++) { const b = top * k / 4; s += `<line x1="${pl}" x2="${W - prr}" y1="${Y(b)}" y2="${Y(b)}" stroke="var(--ln2)"/><text class="ax" x="${pl - 6}" y="${Y(b) + 4}" text-anchor="end">${MB(b).replace(/,\d+ /, ' ')}</text>`; }
  if (hov >= 0) s += `<rect x="${X(hov)}" y="${pt}" width="${cw}" height="${H - pt - pb}" fill="var(--off)"/>`;
  P.vals.forEach(v => {
    const x = X(v.def) + 2, w = X(v.last + 1) - X(v.def) - 4, y = Y(v.off + v.size), h = Y(v.off) - Y(v.off + v.size);
    // notebook: a value is a tinted, outlined block in its hue, labelled in that hue in mono
    if (NB) {
      const c = v.out ? 'var(--y)' : 'var(--b)';
      s += `<g><title>${esc(v.label)}: ${MB(v.size)}, ${L.step} ${v.def + 1}–${v.last + 1}</title><rect x="${x}" y="${y + 1.5}" width="${Math.max(2, w)}" height="${Math.max(1, h - 3)}" rx="${h > 10 && w > 10 ? 4 : 0}" fill="${c}" fill-opacity=".16" stroke="${c}" stroke-width="${h > 6 ? 1.25 : 0}"/>`;
      if (h > 22 && w > v.label.length * 8 + 12) s += `<text class="${v.out ? 'ply' : 'plb'}" x="${x + 6}" y="${y + 18}" font-size="13" font-weight="500" fill="${c}" style="font-family:var(--mono)">${esc(v.label)}</text>`;
      s += '</g>';
      return;
    }
    s += `<g><title>${esc(v.label)}: ${MB(v.size)}, ${L.step} ${v.def + 1}–${v.last + 1}</title><rect x="${x}" y="${y + 1}" width="${Math.max(2, w)}" height="${Math.max(1, h - 2)}" fill="${v.out ? 'var(--y)' : 'var(--b)'}" stroke="var(--ln)" stroke-width="${h > 6 ? 2 : 0}"/>`;
    if (h > 18 && w > 34) s += `<text x="${x + 5}" y="${y + 17}" font-size="13" font-weight="700" fill="${v.out ? 'var(--ony)' : 'var(--on)'}">${esc(v.label)}</text>`;
    s += '</g>';
  });
  s += `<line x1="${pl}" x2="${W - prr}" y1="${Y(P.peak)}" y2="${Y(P.peak)}" stroke="var(--r)" stroke-width="3" stroke-dasharray="7 5"/><text class="ax lb" x="${W - prr - 4}" y="${Y(P.peak) - 6}" text-anchor="end">${L.peak} ${MB(P.peak)}</text>`;
  s += `<line x1="${pl}" x2="${pl}" y1="${pt}" y2="${H - pb}" stroke="var(--ln)" stroke-width="2"/><line x1="${pl}" x2="${W - prr}" y1="${H - pb}" y2="${H - pb}" stroke="var(--ln)" stroke-width="2"/>`;
  P.ks.forEach((k, t) => { if (cw > 22 || t % 2 === 0) s += `<text class="ax" x="${X(t) + cw / 2}" y="${H - pb + 17}" text-anchor="middle">${t + 1}</text>`; });
  s += `<text class="ax" x="${(pl + W) / 2}" y="${H - 8}" text-anchor="middle">${L.step}</text>`;
  svg.innerHTML = s;
  svg.onmousemove = e => { const r = svg.getBoundingClientRect(), t = Math.floor((e.clientX - r.left - pl) / cw); if (t !== hov && t >= 0 && t < P.n) { hov = t; planDraw(); } };
  svg.onclick = svg.onmousemove;   // a tap picks the column too
  // a tap ends with a synthetic mouseleave: only a real mouse leaving clears the pick
  svg.onmouseleave = null; svg.onpointerleave = e => { if (e.pointerType === 'mouse') { hov = -1; planDraw(); } };
  const t = hov >= 0 ? hov : null;
  $('mC').innerHTML = `<span class="tag mod">${TM}</span> ` + esc(t === null
    ? L.hov(P.n)
    : `${L.step} ${t + 1}: ${P.ks[P.ord[t]].nodes.map(n => g.nodes[n].op).join(' → ')}; ${ru ? 'живы' : 'live'}: ${P.vals.filter(v => v.def <= t && t <= v.last).map(v => v.label).join(', ')}`);
}
$('mH').addEventListener('input', () => { hov = +$('mH').value - 1; safe(planDraw); });
seg($('mP'), L.planP, pp, i => { pp = i; hov = -1; safe(planDraw); });
seg($('mR'), L.reuse, pr, i => { pr = i; safe(planDraw); });
const tog = (id, get, set, label) => { const b = $(id); b.textContent = label; b.classList.toggle('on', get()); b.setAttribute('aria-pressed', get()); b.onclick = () => { set(!get()); b.classList.toggle('on', get()); b.setAttribute('aria-pressed', get()); safe(planDraw); }; };
tog('mF', () => pf, v => { pf = v; }, L.fusion); tog('mI', () => pi, v => { pi = v; }, L.inplace);
new ResizeObserver(() => safe(planDraw)).observe($('mGF'));

/* ---------- the order of kernels changes the peak ---------- */
function peakOf(g, order) { const P = planMem(g, 1, false, order); const prof = []; for (let t = 0; t < P.n; t++) prof.push(P.vals.filter(v => v.def <= t && t <= v.last).reduce((a, v) => a + v.size, 0)); return {peak: Math.max(...prof), prof}; }
function bestOrder(g) {   // dynamic programming over the sets of kernels already run
  const ks = TC.kernels(g), n = ks.length, node2k = {};
  ks.forEach((k, i) => k.nodes.forEach(x => { node2k[x] = i; }));
  const dep = ks.map(k => k.reads.filter(r => node2k[r] !== undefined).reduce((m, r) => m | 1 << node2k[r], 0));
  const outB = ks.map(k => k.writes.reduce((a, w) => a + 4 * TC.size(g.nodes[w].shape), 0));
  const readers = ks.map(() => 0); ks.forEach((k, i) => k.reads.forEach(r => { if (node2k[r] !== undefined) readers[node2k[r]] |= 1 << i; }));
  const isOut = ks.map(k => k.writes.some(w => g.outputs.includes(w)));
  const live = S => { let a = 0; for (let i = 0; i < n; i++) if (S >> i & 1 && (isOut[i] || (readers[i] & ~S))) a += outB[i]; return a; };
  const N = 1 << n, dp = new Float64Array(N).fill(Infinity), from = new Int32Array(N).fill(-1);
  dp[0] = 0;
  for (let S = 0; S < N; S++) {
    if (dp[S] === Infinity) continue;
    const m = live(S);
    for (let i = 0; i < n; i++) if (!(S >> i & 1) && (dep[i] & S) === dep[i]) { const T = S | 1 << i, v = Math.max(dp[S], m + outB[i]); if (v < dp[T]) { dp[T] = v; from[T] = i; } }
  }
  const ord = []; let S = N - 1; while (S) { const i = from[S]; ord.unshift(i); S &= ~(1 << i); }
  return ord;
}
safe(() => {
  const g = TC.unfused(TC.decompose(TC.compile(PLAN[3])).g), ks = TC.kernels(g);
  const op = i => ks[i].nodes.map(n => g.nodes[n].op).join('→');
  const asWritten = ks.map((_, i) => i);
  // depth first: follow each branch to its sum before starting the next
  const depth = [0, 1, 6, 2, 3, 7, 4, 5, 8, 9, 10].filter(i => i < ks.length);
  const best = bestOrder(g);
  const rows = [asWritten, depth, best].map(o => ({o, ...peakOf(g, o)}));
  const mx = Math.max(...rows.flatMap(r => r.prof));
  $('oG').innerHTML = rows.map((r, k) => `<div class="ord"><div class="lbl">${L.ord[k]} · <b>${L.peakOf(MB(r.peak))}</b></div><div class="prof">${r.prof.map((v, t) => `<span title="${esc(op(r.o[t]))}: ${MB(v)}" style="height:${(100 * v / mx).toFixed(1)}%" class="${v === r.peak ? 'pk' : ''}"></span>`).join('')}</div><div class="seq">${r.o.map(i => esc(op(i))).join(' · ')}</div></div>`).join('') + `<p class="cap"><span class="tag mod">${TM}</span> ${esc(L.ordCap)}</p>`;
});

/* ---------- training: checkpointing ---------- */
function ckpt() {
  const Ln = +$('cL').value, k = +$('cK').value; $('cLv').textContent = Ln; $('cKv').textContent = k;
  $('cK').max = Ln;
  const mem = kk => kk === 1 ? Ln : Math.ceil(Ln / kk) + kk, over = kk => kk === 1 ? 0 : 100 * (Ln - Math.ceil(Ln / kk)) / (3 * Ln);
  $('cS').innerHTML = Array.from({length: Ln}, (_, i) => `<i class="${k === 1 || i % k === 0 ? 'ck' : ''}"></i>`).join('');
  $('cC').innerHTML = `<span class="tag mod">${TM}</span> ` + esc(L.ck(mem(k), nf(over(k), 0), k, Ln));
  const svg = $('cG'), W = svg.clientWidth || 500, H = svg.clientHeight || 220, pl = 44, prr = 44, pt = 14, pb = 34;
  const X = kk => pl + (kk - 1) / Math.max(1, Ln - 1) * (W - pl - prr), Ym = v => H - pb - v / Ln * (H - pt - pb), Yo = v => H - pb - v / 34 * (H - pt - pb);
  let s = `<line x1="${pl}" x2="${W - prr}" y1="${H - pb}" y2="${H - pb}" stroke="var(--ln)" stroke-width="2"/><line x1="${pl}" x2="${pl}" y1="${pt}" y2="${H - pb}" stroke="var(--ln)" stroke-width="2"/>`;
  const ks = Array.from({length: Ln}, (_, i) => i + 1);
  s += `<polyline fill="none" stroke="var(--b)" stroke-width="4" points="${ks.map(kk => `${X(kk).toFixed(1)},${Ym(mem(kk)).toFixed(1)}`).join(' ')}"/>`;
  s += `<polyline fill="none" stroke="var(--r)" stroke-width="3" stroke-dasharray="7 5" points="${ks.map(kk => `${X(kk).toFixed(1)},${Yo(over(kk)).toFixed(1)}`).join(' ')}"/>`;
  s += `<line x1="${X(k)}" x2="${X(k)}" y1="${pt}" y2="${H - pb}" stroke="var(--ln)" stroke-dasharray="3 4"/><circle cx="${X(k)}" cy="${Ym(mem(k))}" r="7" fill="var(--y)" stroke="var(--ln)" stroke-width="3"/>`;
  s += `<text class="ax" x="${pl - 6}" y="${Ym(Ln) + 4}" text-anchor="end">${Ln}</text><text class="ax" x="${pl - 6}" y="${Ym(0) + 4}" text-anchor="end">0</text><text class="ax" x="${W - prr + 6}" y="${Yo(33.3) + 4}">33 %</text>`;
  s += `<text class="ax" x="${pl}" y="${H - 10}">k = 1</text><text class="ax" x="${W - prr}" y="${H - 10}" text-anchor="end">k = ${Ln}</text>`;
  svg.innerHTML = s;
}
['cL', 'cK'].forEach(id => $(id).addEventListener('input', () => safe(ckpt)));
new ResizeObserver(() => safe(ckpt)).observe($('cF'));


/* ---------- recorded: torch.compile and new batch sizes (runs/<date>/gpu_recompiles.tsv) ---------- */
safe(() => {
  const rows = G.rec('gpu_recompiles', 'calls'), meta = G.recMeta('gpu_recompiles') || {};
  if (!rows) { $('rSum').textContent = L.noRec; $('rSeq').textContent = '—'; $('rDev').textContent = '—'; }
  const sy = symbolic('input x[B, 256]\nparam w[256, 512]\nparam b[512]\ny = gelu(x @ w + b)\noutput y');
  $('rLim').innerHTML = sy.err ? '—' : `<b>${sy.s} ≤ ${nf(sy.lim)}</b> <span class="tag mod">${TM}</span>`;
  if (!rows) return;
  const sets = [...new Set(rows.map(r => r.setting))];
  const NAME = {default: ru ? 'по умолчанию' : 'default', static: 'dynamic=False', mark_dynamic: 'mark_dynamic'};
  $('rDev').textContent = meta.device || 'NVIDIA GPU';
  $('rSeq').textContent = rows.filter(r => r.setting === sets[0]).map(r => r.batch).join(', ');
  $('rCalls').innerHTML = sets.map(st => {
    const rs = rows.filter(r => r.setting === st), gr = Math.max(...rs.map(r => r.graphs_so_far));
    return `<div class="calls"><b>${esc(NAME[st] || st)}</b>${rs.map(r => `<span class="${r.recompiled ? 'rc' : ''}" title="${nf(r.call_ms, r.call_ms < 10 ? 2 : 0)} ${ru ? 'мс' : 'ms'}">${r.batch}</span>`).join('')}<em>${gr} ${ru ? pl(gr, 'граф', 'графа', 'графов') : gr === 1 ? 'graph' : 'graphs'}</em></div>`;
  }).join('');
  const comp = rows.filter(r => r.recompiled), warm = rows.filter(r => !r.recompiled);
  // the median of an even count is the mean of the two middle values
  const med = a => { const b = a.slice().sort((x, y) => x - y), h = b.length >> 1; return b.length % 2 ? b[h] : (b[h - 1] + b[h]) / 2; };
  const cm = med(comp.map(r => r.call_ms)), wm = med(warm.map(r => r.call_ms));
  $('rSum').innerHTML = `<span class="tag rec">${ru ? 'записано' : 'recorded'}</span> ` + esc(ru
    ? `Компиляция занимает около ${nf(cm / 1000, 1)} с (медиана ${comp.length} компиляций), а вызов уже скомпилированного графа — около ${nf(wm, 2)} мс, в ${nf(cm / wm, 0)} ${pl(Math.round(cm / wm), 'раз', 'раза', 'раз')} меньше. Поэтому с пятью графами ${NAME.static} платит за компиляцию пять раз, а символьный граф — один или два.`
    : `A compilation takes about ${nf(cm / 1000, 1)} s (median of ${comp.length} compilations), and a call to a compiled graph about ${nf(wm, 2)} ms, ${nf(cm / wm, 0)} times less. So with five graphs, dynamic=False pays the compilation cost five times, and a symbolic graph once or twice.`);
});
}
