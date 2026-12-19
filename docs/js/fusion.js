/* Chapter 5: fusion. The hero fuses five programs with TC.fuse and its switches; a cost model of an
   elementwise chain; five kinds of fusion; unfused and fused code side by side; both timed in the
   reader's browser against a cost model calibrated on the same browser; a recomputation decision
   (greedy against cost-based); softmax's passes over the row (the online form is chapter 14's); what happens
   after a reduction.
   Built on window.TC. Three things here are this chapter's own, on top of toyc.js:
   - recompute(): copies a cheap elementwise value once per user, so every copy can fuse into its user;
   - reorder(): renumbers kernels so each one runs after the kernels it reads (a safety net for the
     groupings this script makes; TC.fuse itself refuses a join that would read a later kernel);
   - horizontal() and reductionEpilogue(): groupings toyc's code generator cannot emit, used for the
     cost model only. */
{
const {$, esc, nf, seg, safe, lang, timeCPU, RM, pl} = window.G, TC = window.TC;
/* a graph figure grows with the number of rows of its graph, so that nodes keep a readable height (the CSS min-height stays the floor) */
const fitH = (fig, g) => { const h = TC.layout(g).rows * 48 + 64 + 'px'; if (fig.style.height !== h) fig.style.height = h; };
const ru = lang === 'ru', TM = ru ? 'модель' : 'model';
/* Russian plural of "kernel" after a number: 1 ядро, 3 ядра, 5 ядер */
const yader = n => pl(n, 'ядро', 'ядра', 'ядер');
const L = ru ? {
  presets: ['Цепочка', 'Слой MLP', 'Нормализация слоя', 'Softmax', 'Голова внимания'],
  sw: ['эпилог', 'пролог', 'поэлементные', 'пересчёт'],
  swT: ['поэлементные операции после matmul входят в его ядро', 'поэлементная операция перед редукцией входит в ядро редукции', 'цепочки поэлементных операций сливаются', 'дешёвое значение с несколькими потребителями считается заново в каждом (расширение этой главы)'],
  kv: ['ядер', 'байт через память', 'промежуточных', 'ФЛОП'],
  heroCap: (u, f) => `Без слияния: ${u} ${yader(u)}. Со слиянием: ${f}. Пунктирная рамка — одно ядро; более толстые рёбра внутри рамки — значения, которые остаются в регистрах.`,
  kern: 'ядро', mib: 'МиБ', kib: 'КиБ', b: 'Б',
  chainCap: (s, reg) => `Ускорение ×${s}. ${reg}`,
  regLaunch: 'Тензор мал, поэтому время уходит на запуски ядер, и слияние убирает их.', regMem: 'Время уходит на память, и слияние убирает промежуточные чтения и записи.', regComp: 'Время уходит на арифметику, а трафик, который убирает слияние, почти ничего не стоит.',
  unf: 'без слияния', fus: 'со слиянием', speed: 'ускорение',
  kinds: ['Поэлементная цепочка', 'Редукция с прологом', 'Эпилог matmul', 'Пересчёт', 'Горизонтальное'],
  hand: 'горизонтальное слияние: toyc его не генерирует, код написан вручную',
  measure: 'Измерить в этом браузере', measuring: 'Измеряю…', calib: 'Калибрую модель…', timing: p => `Измеряю: ${p}…`,
  th: ['программа', 'модель: без слияния / со слиянием', 'модель ×', 'вживую: без слияния / со слиянием', 'вживую ×'],
  liveCap: (bw, ex, mac) => `Модель откалибрована в вашем браузере: ${bw} ГБ/с на копировании, exp ${ex} нс, умножение-сложение в matmul ${mac} нс. Обе версии каждой программы дают одинаковые результаты, с расхождением не больше 1e−3.`,
  dec: ['Softmax', 'Голова внимания', 'Нормализация слоя'],
  dth: ['значение', 'потребителей', 'допустимо?', 'жадно', 'по стоимости'],
  legalY: 'да', legalN: r => 'нет: ' + r, notElt: 'toyc пересчитывает только поэлементные', yes: 'пересчитать', no: 'хранить',
  strat: ['без пересчёта', 'жадно: всё допустимое', 'по стоимости'],
  decCap: (b, t) => `По модели лучшая стратегия — «${b}». ${t}`,
  noCand: 'В этой программе нет значений с несколькими потребителями.',
  pas: ['toyc, без слияния', 'toyc, со слиянием', 'toyc, слияние и пересчёт', 'онлайн softmax, два прохода', 'строка целиком в быстрой памяти'],
  rows: 'объёмов строки', lnK: ['toyc: эпилогов после редукции нет', 'эпилог после каждой редукции', 'вся строка в одном ядре'],
  ns: 'нс', us: 'мкс', ms: 'мс', k: 'тыс.', M: 'млн', G: 'млрд', flops: 'ФЛОП',
  gateA: 'Ядра этой программы отвечают на', gateB: 'вопрос «Предскажите» ниже', gateShow: 'Показать всё равно', gateK: '?',
  missing: 'Запись gpu_fusion не найдена: записанные значения не показаны.',
} : {
  presets: ['Chain', 'MLP layer', 'Layer norm', 'Softmax', 'Attention head'],
  sw: ['epilogue', 'prologue', 'elementwise', 'recompute'],
  swT: ['elementwise ops after a matmul join its kernel', 'an elementwise op before a reduction joins the reduction\'s kernel', 'chains of elementwise ops fuse', 'a cheap value with several users is recomputed in each (this chapter\'s extension)'],
  kv: ['kernels', 'bytes through memory', 'intermediates', 'FLOPs'],
  heroCap: (u, f) => `Unfused: ${u} kernels. Fused: ${f}. A dashed frame is one kernel; thicker edges inside a frame are values that stay in registers.`,
  kern: 'kernel', mib: 'MiB', kib: 'KiB', b: 'B',
  chainCap: (s, reg) => `Speed-up ×${s}. ${reg}`,
  regLaunch: 'The tensor is small, so the time goes into kernel launches, and fusion removes them.', regMem: 'The time goes into memory, and fusion removes the intermediate reads and writes.', regComp: 'The time goes into arithmetic, and the traffic that fusion removes hardly costs anything.',
  unf: 'unfused', fus: 'fused', speed: 'speed-up',
  kinds: ['Elementwise chain', 'Reduction with a prologue', 'Matmul epilogue', 'Recomputation', 'Horizontal'],
  hand: 'horizontal fusion: toyc does not generate it, the code is written by hand',
  measure: 'Measure in this browser', measuring: 'Measuring…', calib: 'Calibrating the model…', timing: p => `Timing: ${p}…`,
  th: ['program', 'model: unfused / fused', 'model ×', 'live: unfused / fused', 'live ×'],
  liveCap: (bw, ex, mac) => `The model is calibrated in your browser: ${bw} GB/s on a copy, exp ${ex} ns, one multiply-add in a matmul ${mac} ns. Both versions of each program give the same results, with differences under 1e−3.`,
  dec: ['Softmax', 'Attention head', 'Layer norm'],
  dth: ['value', 'users', 'legal?', 'greedy', 'cost-based'],
  legalY: 'yes', legalN: r => 'no: ' + r, notElt: 'toyc recomputes only elementwise values', yes: 'recompute', no: 'keep',
  strat: ['no recomputation', 'greedy: everything legal', 'cost-based'],
  decCap: (b, t) => `The model's best strategy is "${b}". ${t}`,
  noCand: 'No value in this program has several users.',
  pas: ['toyc, unfused', 'toyc, fused', 'toyc, fused with recomputation', 'online softmax, two passes', 'whole row in fast memory'],
  rows: 'row volumes', lnK: ['toyc: no epilogue after a reduction', 'an epilogue after each reduction', 'the whole row in one kernel'],
  ns: 'ns', us: 'µs', ms: 'ms', k: 'k', M: 'M', G: 'G', flops: 'FLOPs',
  gateA: 'The kernels of this program answer', gateB: 'the Predict below', gateShow: 'Show anyway', gateK: '?',
  missing: 'The record gpu_fusion is missing: no recorded values are shown.',
};

/* ---------- the programs ---------- */
const PRE = [
`${ru ? '# цепочка дешёвых поэлементных операций' : '# a chain of cheap elementwise operations'}
input x[1024, 2048]
y = relu(x * 0.5 + 1) * 2 - x
output y`,
`${ru ? '# один слой MLP: matmul, смещение, gelu' : '# one MLP layer: matmul, bias, gelu'}
input x[256, 512]
param W[512, 512]
param b[512]
h = gelu(x @ W + b)
output h`,
`${ru ? '# нормализация слоя по каждой строке' : '# layer normalisation over each row'}
input x[1024, 2048]
param g[2048]
param s[2048]
mu = mean(x, axis=1)
d = x - mu
v = mean(d * d, axis=1)
y = d / sqrt(v + 0.00001) * g + s
output y`,
`${ru ? '# softmax по каждой строке' : '# softmax over each row'}
input x[1024, 2048]
y = softmax(x, axis=1)
output y`,
`${ru ? '# одна голова внимания' : '# one attention head'}
input q[256, 64]
input k[256, 64]
input v[256, 64]
p = softmax(q @ k.T * 0.125, axis=1)
o = p @ v
output o`];
const prep = s => TC.decompose(TC.compile(s)).g;
const G0 = PRE.map(prep);

/* recompute: every user of a cheap elementwise value gets its own copy (ok(node) may restrict which) */
function recompute(g0, ok) {
  let g = g0; const log = [];
  for (let it = 0; it < 12; it++) {
    const U = g.nodes.map(() => []);
    g.nodes.forEach(n => n.args.forEach(a => { if (!U[a].includes(n.id)) U[a].push(n.id); }));
    const D = new Set(g.nodes.filter(n => TC.isElt(n.op) && U[n.id].length > 1 && !g.outputs.includes(n.id) && (!ok || ok(n))).map(n => n.id));
    if (!D.size) break;
    const nodes = [], map = {}, copy = {};
    const arg = (a, u) => D.has(a) ? copy[a][u] : map[a];
    for (const n of g.nodes) {
      const orig = n.orig ?? n.id;
      if (D.has(n.id)) {
        copy[n.id] = {};
        U[n.id].forEach((u, k) => { const id = nodes.length; copy[n.id][u] = id; nodes.push({...n, id, orig, args: n.args.map(a => arg(a, n.id)), shape: n.shape.slice(), name: n.name ? n.name + '′'.repeat(k) : n.name}); });
        log.push(`%${n.id} (${n.op}): ${U[n.id].length} copies`);
      } else { const id = nodes.length; map[n.id] = id; nodes.push({...n, id, orig, args: n.args.map(a => arg(a, n.id)), shape: n.shape.slice()}); }
    }
    g = {nodes, outputs: g.outputs.map(o => map[o])};
  }
  return {g, log};
}
/* reorder: number the kernels so that each runs after every kernel it reads from */
function reorder(g0) {
  const g = {nodes: g0.nodes.map(n => ({...n})), outputs: g0.outputs.slice()};
  const ids = [...new Set(g.nodes.filter(n => n.group != null).map(n => n.group))];
  const first = {}, dep = {}; ids.forEach(k => { dep[k] = new Set(); });
  g.nodes.forEach(n => { if (n.group == null) return; if (first[n.group] === undefined) first[n.group] = n.id; n.args.forEach(a => { const ga = g.nodes[a].group; if (ga != null && ga !== n.group) dep[n.group].add(ga); }); });
  const done = new Set(), order = [];
  while (order.length < ids.length) {
    const ready = ids.filter(k => !done.has(k) && [...dep[k]].every(d => done.has(d))).sort((a, b) => first[a] - first[b]);
    if (!ready.length) throw new Error('kernel cycle');
    done.add(ready[0]); order.push(ready[0]);
  }
  const re = {}; order.forEach((k, i) => { re[k] = i; });
  g.nodes.forEach(n => { if (n.group != null) n.group = re[n.group]; });
  return g;
}
function fuse(g, opt = {}) {
  let h = g;
  if (opt.recompute) h = TC.dce(recompute(TC.dce(g).g, opt.ok).g).g;
  return reorder(TC.fuse(h, opt).g);
}
/* merge independent reduction kernels that read the same tensor over the same axis (cost model only) */
function horizontal(g0) {
  const g = {nodes: g0.nodes.map(n => ({...n})), outputs: g0.outputs.slice()}, ks = TC.kernels(g);
  const reds = ks.filter(k => k.kind === 'reduce');
  for (let i = 0; i < reds.length; i++) for (let j = i + 1; j < reds.length; j++) {
    const a = reds[i], b = reds[j], ra = g.nodes[a.red], rb = g.nodes[b.red];
    if (ra.axis === rb.axis && a.reads.some(r => b.reads.includes(r)) && g.nodes[ra.args[0]].shape.join() === g.nodes[rb.args[0]].shape.join())
      g.nodes.forEach(n => { if (n.group === b.id) n.group = a.id; });
  }
  return reorder(g);
}
/* elementwise kernels that only read a reduction's result at its reduced shape join that reduction (cost model only) */
function reductionEpilogue(g0) {
  const g = {nodes: g0.nodes.map(n => ({...n})), outputs: g0.outputs.slice()};
  for (let pass = 0; pass < 4; pass++) for (const k of TC.kernels(g)) {
    if (k.kind !== 'elementwise') continue;
    const sh = g.nodes[k.root].shape.join();
    const src = k.reads.filter(r => g.nodes[r].op !== 'input' && g.nodes[r].op !== 'param');
    if (src.length !== 1 || g.nodes[src[0]].shape.join() !== sh) continue;
    const host = g.nodes[src[0]].group, hk = TC.kernels(g).find(x => x.id === host);
    if (!hk || hk.kind !== 'reduce' || g.nodes[hk.root].shape.join() !== sh) continue;
    g.nodes.forEach(n => { if (n.group === k.id) n.group = host; });
  }
  return reorder(g);
}

/* ---------- formatting and the machine models ---------- */
const MB = b => b >= 1 << 20 ? nf(b / (1 << 20), 1) + ' ' + L.mib : b >= 1024 ? nf(b / 1024, 0) + ' ' + L.kib : nf(b) + ' ' + L.b;
const BIG = x => x >= 1e9 ? nf(x / 1e9, 2) + ' ' + L.G : x >= 1e6 ? nf(x / 1e6, 1) + ' ' + L.M : x >= 1e3 ? nf(x / 1e3, 1) + ' ' + L.k : nf(x);
const fmtT = s => s < 1e-6 ? nf(s * 1e9, 0) + ' ' + L.ns : s < 1e-3 ? nf(s * 1e6, s < 1e-5 ? 1 : 0) + ' ' + L.us : nf(s * 1e3, s < 0.01 ? 2 : 1) + ' ' + L.ms;
/* a model GPU in round figures: 2 TB/s, 20 TFLOP/s in fp32, 4 µs per kernel launch; each kernel takes the longer of its memory and arithmetic time */
const GPU = {bw: 2e12, fl: 20e12, launch: 4e-6};
const gpuTime = (c, M = GPU) => c.per.reduce((s, k) => s + M.launch + Math.max(k.bytes / M.bw, k.flops / M.fl), 0);
const opts = () => ({epilogue: on[0], prologue: on[1], elementwise: on[2], recompute: on[3]});

/* ---------- hero ---------- */
/* The Softmax program, fused, is the answer to the Predict below the hero (p-softmax), and the attention head holds the
   same softmax. Until it has an answer (common.js fires 'predicted') or the reader opens it, those two programs are
   drawn unfused and their fused counts are '?'. */
/* a live caption is rewritten only when its text changes: the resize observers redraw the widgets often */
const say = (el, html) => { if (el._v !== html) { el._v = html; el.innerHTML = html; } };
const PID = 'p-softmax';
let gOpen = !document.getElementById(PID) || window.G.answered(PID);
const heroGated = () => !gOpen && (hp === 3 || hp === 4);
document.addEventListener('predicted', e => { if (e.detail === PID && !gOpen) { gOpen = true; safe(hero); } });
let hp = 0; const on = [true, true, true, false];
seg($('hP'), L.presets, hp, i => { hp = i; safe(hero); });
$('hT').innerHTML = L.sw.map((s, i) => `<button class="btn${on[i] ? ' on' : ''}" type="button" data-i="${i}" aria-pressed="${on[i]}" title="${esc(L.swT[i])}">${esc(s)}</button>`).join('');
$('hT').onclick = e => { const b = e.target.closest('button'); if (!b) return; const i = +b.dataset.i; on[i] = !on[i]; b.classList.toggle('on', on[i]); b.setAttribute('aria-pressed', on[i]); safe(hero); };
const hGName = $('hG').getAttribute('aria-label');
function hero() {
  const g = G0[hp], u = TC.unfused(g), f = fuse(g, opts()), cu = TC.cost(u), cf = TC.cost(f);
  if (heroGated()) {
    fitH($('hF'), u); TC.draw($('hG'), u, {nodeW: 96, kernels: false});
    $('hG').setAttribute('aria-label', ru ? 'Граф программы до слияния' : "The program's graph before fusion");
    $('hK').innerHTML = [[`${cu.kernels} <small>→</small> ${L.gateK}`, L.kv[0]], [`${MB(cu.bytes)} <small>→</small> ${L.gateK}`, L.kv[1]], [`${MB(cu.intermediate)} <small>→</small> ${L.gateK}`, L.kv[2]], [BIG(cu.flops), L.kv[3]]]
      .map(a => `<div><b>${a[0]}</b>${a[1]}</div>`).join('');
    $('hC').innerHTML = `<span class="gated"><span>${esc(L.gateA)} <a href="#${PID}">${esc(L.gateB)}</a>.</span> <button class="btn sm" type="button" id="hGo">${esc(L.gateShow)}</button></span>`;
    $('hGo').onclick = () => { gOpen = true; safe(hero); const k = $('hK'); k.tabIndex = -1; k.focus(); };
    return;
  }
  fitH($('hF'), f); TC.draw($('hG'), f, {nodeW: 96}); $('hG').setAttribute('aria-label', hGName);
  const arrow = (a, b) => a === b ? `${a}` : `${a} <small>→</small> ${b}`;
  $('hK').innerHTML = [[arrow(cu.kernels, cf.kernels), L.kv[0]], [arrow(MB(cu.bytes), MB(cf.bytes)), L.kv[1]], [arrow(MB(cu.intermediate), MB(cf.intermediate)), L.kv[2]], [arrow(BIG(cu.flops), BIG(cf.flops)), L.kv[3]]]
    .map(a => `<div><b>${a[0]}</b>${a[1]}</div>`).join('');
  const ks = TC.kernels(f);
  $('hC').innerHTML = esc(L.heroCap(cu.kernels, cf.kernels)) + '<br>' + ks.map((k, i) => `<span class="kn">k${i + 1}</span> ${esc(k.nodes.map(n => f.nodes[n].op).join(' → '))}`).join(' · ');
}
safe(() => {
  const f = TC.fuse(prep('input x[4, 4]\nparam W[4, 4]\na = relu(x)\nh = x @ W\ny = a + h\noutput y')).g;
  $('foK').textContent = TC.kernels(f).map((k, i) => `${ru ? 'ядро' : 'kernel'} ${i + 1}: ${k.nodes.map(n => f.nodes[n].op).join(' → ')}`).join('; ');
});
const ro = new ResizeObserver(() => safe(hero)); ro.observe($('hF'));
safe(hero);

/* predict: softmax kernels */
safe(() => { const n = TC.kernels(fuse(G0[3])).length; $('pK').textContent = ru ? `${n} ${yader(n)}` : `${n} kernels`; });

/* ---------- why fusion pays: a chain of n elementwise ops ---------- */
function chain() {
  const n = +$('cn').value, N = 2 ** +$('cs').value, w = +$('cw').value;
  $('cnV').textContent = n; $('csV').textContent = BIG(N); $('cwV').textContent = w;
  // a screen reader hears the value with its unit, not the slider's raw number (cs is an exponent)
  $('cn').setAttribute('aria-valuetext', ru ? `${n} ${G.pl(n, 'операция', 'операции', 'операций')}` : `${n} ${n === 1 ? 'operation' : 'operations'}`);
  $('cs').setAttribute('aria-valuetext', ru ? `${BIG(N)} элементов` : `${BIG(N)} elements`);
  $('cw').setAttribute('aria-valuetext', ru ? `${w} ФЛОП на элемент` : `${w} FLOP per element`);
  const t = (N, n, w) => {
    const un = n * (GPU.launch + Math.max(8 * N / GPU.bw, w * N / GPU.fl));
    const fu = GPU.launch + Math.max(8 * N / GPU.bw, n * w * N / GPU.fl);
    return [un, fu];
  };
  const [un, fu] = t(N, n, w);
  G.bars($('cB'), [{label: `${n} ${L.unf}`, value: un, text: fmtT(un)}, {label: `1 ${L.fus}`, value: fu, text: fmtT(fu), cls: 'lo'}], un);
  const mem = 8 * N / GPU.bw, comp = n * w * N / GPU.fl;
  const reg = GPU.launch > Math.max(mem, comp) ? L.regLaunch : comp > mem ? L.regComp : L.regMem;
  say($('cC'), `<span class="tag mod">${TM}</span> ${esc(L.chainCap(nf(un / fu, 2), reg))}`);
  // curve: speed-up against tensor size
  const svg = $('cG'), W = svg.clientWidth || 500, H = svg.clientHeight || 240, pl = 66, pr = 34, pt = 22, pb = 40;
  const xs = [], lo = 10, hi = 28;
  for (let e = lo; e <= hi; e += 0.25) xs.push(e);
  const sp = xs.map(e => { const r = t(2 ** e, n, w); return r[0] / r[1]; });
  const ymax = Math.max(n, ...sp) * 1.08;
  const X = e => pl + (e - lo) / (hi - lo) * (W - pl - pr), Y = v => H - pb - v / ymax * (H - pt - pb);
  let s = '';
  for (let v = 1; v <= ymax; v += ymax > 6 ? 2 : 1) s += `<line x1="${pl}" x2="${W - pr}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--ln2)"/><text class="ax" x="${pl - 6}" y="${Y(v) + 4}" text-anchor="end">×${v}</text>`;
  for (let e = lo; e <= hi; e += 6) s += `<text class="ax" x="${X(e)}" y="${H - pb + 18}" text-anchor="middle">${BIG(2 ** e)}</text>`;
  s += `<text class="ax" x="${(pl + W - pr) / 2}" y="${H - 6}" text-anchor="middle">${ru ? 'элементов в тензоре' : 'elements in the tensor'}</text>`;
  s += `<text class="ax" transform="translate(14 ${(pt + H - pb) / 2}) rotate(-90)" text-anchor="middle">${ru ? 'ускорение' : 'speed-up'}</text>`;
  s += `<line x1="${pl}" x2="${pl}" y1="${pt}" y2="${H - pb}" stroke="var(--ln)" stroke-width="2"/><line x1="${pl}" x2="${W - pr}" y1="${H - pb}" y2="${H - pb}" stroke="var(--ln)" stroke-width="2"/>`;
  s += `<polyline fill="none" stroke="var(--b)" stroke-width="4" points="${xs.map((e, i) => `${X(e).toFixed(1)},${Y(sp[i]).toFixed(1)}`).join(' ')}"/>`;
  // the chosen size: a grey dashed line and a yellow point, labelled with its speed-up beside the point
  const ce = Math.log2(N), cx = X(ce), cy = Y(un / fu), lr = cx + 90 < W - pr, ly = cy - 12 < pt + 8 ? cy + 22 : cy - 12;
  s += `<line x1="${cx}" x2="${cx}" y1="${pt}" y2="${H - pb}" stroke="var(--mut)" stroke-width="2" stroke-dasharray="5 4"/><circle cx="${cx}" cy="${cy}" r="7" fill="var(--y)" stroke="var(--ln)" stroke-width="3"/>`;
  s += `<text class="lb" x="${cx + (lr ? 12 : -12)}" y="${ly}" font-size="13" font-weight="700"${lr ? '' : ' text-anchor="end"'}>×${nf(un / fu, 2)}</text>`;
  svg.innerHTML = s;
}
['cn', 'cs', 'cw'].forEach(id => $(id).addEventListener('input', () => safe(chain)));
const ro2 = new ResizeObserver(() => safe(chain)); ro2.observe($('cF'));
safe(chain);

/* ---------- five kinds ---------- */
const KINDS = [
  {src: 'input x[64, 128]\ny = tanh(x * 0.5 + 1) * 2\noutput y'},
  {src: 'input x[64, 128]\nparam c[128]\nz = sum(exp(x - c), axis=1)\noutput z'},
  {src: 'input x[64, 128]\nparam W[128, 256]\nparam b[256]\nh = relu(x @ W + b)\noutput h'},
  {src: 'input x[64, 128]\ny = softmax(x, axis=1)\noutput y', opt: {recompute: true}},
  {src: 'input x[64, 128]\ns1 = sum(x, axis=1)\ns2 = sum(x * x, axis=1)\noutput s1, s2', hz: true},
];
const HAND = `// kernel 1: sum and mul → sum, one pass over x (written by hand)
const _s1 = new Float32Array(64), _s2 = new Float32Array(64);
for (let o = 0; o < 64; o++) {
  let a1 = 0, a2 = 0;
  for (let l = 0; l < 128; l++) {
    const v = _0[o * 128 + l];   // one load feeds both sums
    a1 += v;
    a2 += v * v;
  }
  _s1[o] = a1; _s2[o] = a2;
}`;
let ki = 0;
function kinds() {
  const K = KINDS[ki], g = prep(K.src), u = TC.unfused(g);
  let f = fuse(g, K.opt || {});
  if (K.hz) f = horizontal(f);
  fitH($('kF'), f); TC.draw($('kG'), f, {nodeW: 84});
  const cu = TC.cost(u), cf = TC.cost(f);
  $('kK').innerHTML = [[`${cu.kernels} → ${cf.kernels}`, L.kv[0]], [`${MB(cu.bytes)} → ${MB(cf.bytes)}`, L.kv[1]], [cu.flops === cf.flops ? BIG(cf.flops) : `${BIG(cu.flops)} → ${BIG(cf.flops)}`, L.kv[3]]].map(a => `<div><b>${a[0]}</b>${a[1]}</div>`).join('');
  say($('kT'), $('kd' + ki).innerHTML);
  if (K.hz) { $('kL').textContent = L.hand; $('kC').textContent = HAND; }
  else {
    const ks = TC.kernels(f), lines = TC.codegenJS(f).split('\n');
    let big = 0; ks.forEach((k, i) => { if (k.nodes.length > ks[big].nodes.length) big = i; });
    const s0 = K.opt && K.opt.recompute ? lines.findIndex(l => /\/\/ kernel 1:/.test(l)) : lines.findIndex(l => l.includes(`// kernel ${big + 1}:`));
    const e0 = lines.findIndex((l, i) => i > s0 && (K.opt && K.opt.recompute ? /^\s*return /.test(l) : /^\s*(\/\/ kernel \d+:|return |const _\d+ = new)/.test(l)));
    $('kL').textContent = ru ? 'Слитое ядро, как его генерирует toyc' : 'The fused kernel as toyc generates it';
    $('kC').textContent = lines.slice(s0, e0).map(l => l.replace(/^ {2}/, '')).join('\n');
  }
}
seg($('kS'), L.kinds, ki, i => { ki = i; safe(kinds); });
const ro3 = new ResizeObserver(() => safe(kinds)); ro3.observe($('kF'));
safe(kinds);

/* ---------- side by side ---------- */
let sp = 0;
function side() {
  const g = G0[sp], u = TC.unfused(g), f = fuse(g);
  $('sU').textContent = TC.codegenJS(u); $('sF').textContent = TC.codegenJS(f);
  const cu = TC.cost(u), cf = TC.cost(f);
  $('sUk').textContent = `${cu.kernels} ${ru ? yader(cu.kernels) : 'kernels'}, ${MB(cu.bytes)}`;
  $('sFk').textContent = `${cf.kernels} ${ru ? yader(cf.kernels) : cf.kernels === 1 ? 'kernel' : 'kernels'}, ${MB(cf.bytes)}`;
}
seg($('sP'), L.presets, sp, i => { sp = i; safe(side); });
safe(side);

/* ---------- recorded: eager against torch.compile on a GPU (runs/<date>/gpu_fusion.tsv) ---------- */
safe(() => {
  const rows = G.rec('gpu_fusion', 'fusion'), meta = G.recMeta('gpu_fusion') || {};
  if (!rows) { ['rT', 'rBars'].forEach(id => { $(id).innerHTML = `<p class="m">${esc(L.missing)}</p>`; }); ['rCmp', 'rMm'].forEach(id => { $(id).textContent = L.missing; }); return; }
  const TR = ru ? 'записано' : 'recorded';
  document.querySelectorAll('.rDev').forEach(e => { e.textContent = meta.device || 'NVIDIA GPU'; });
  const NAME = ru ? {layernorm: 'нормализация слоя', mm_bias_gelu: 'matmul + смещение + GELU', softmax_ops: 'softmax операциями', softmax_torch: 'torch.softmax'}
    : {layernorm: 'layer norm', mm_bias_gelu: 'matmul + bias + GELU', softmax_ops: 'softmax as ops', softmax_torch: 'torch.softmax'};
  const H = ru ? ['программа', 'форма', 'eager, мкс', 'compile, мкс', '×', 'ядра'] : ['program', 'shape', 'eager, µs', 'compiled, µs', '×', 'kernels'];
  const sh = r => String(r.shape).replace(/x/g, ' × ');
  $('rT').innerHTML = `<thead><tr>${H.map((h, i) => `<th${i > 1 ? ' class="n"' : ''}>${h}</th>`).join('')}</tr></thead><tbody>` + rows.map(r =>
    `<tr><td data-l="${H[0]}">${esc(NAME[r.case] || r.case)}</td><td data-l="${H[1]}">${sh(r)}</td><td class="n" data-l="${H[2]}">${nf(r.eager_us, 1)}</td><td class="n" data-l="${H[3]}">${nf(r.compiled_us, 1)}</td><td class="n" data-l="${H[4]}"><b>×${nf(r.eager_us / r.compiled_us, 2)}</b></td><td class="n" data-l="${H[5]}">${r.eager_kernels} → ${r.compiled_kernels}</td></tr>`).join('') + '</tbody>';
  $('rTc').innerHTML = `<span class="tag rec">${TR}</span> ` + esc(`${meta.device || ''}, torch ${meta.torch || ''}, Triton ${meta.triton || ''}; ${meta.compile || ''}`);
  const mid = rows.filter(r => /^8192x1024$|^4096x1024x4096$/.test(String(r.shape)));
  G.bars($('rBars'), mid.flatMap(r => [{label: `${NAME[r.case]}, eager`, value: r.eager_us, text: nf(r.eager_us, 0) + ' ' + L.us},
    {label: `${NAME[r.case]}, compile`, value: r.compiled_us, text: nf(r.compiled_us, 0) + ' ' + L.us, cls: 'lo'}]));
  // the cost model: bytes of the same program, unfused against one pass (read x, write y)
  const progs = {
    layernorm: R => `input x[${R}, 1024]\nparam w[1024]\nparam b[1024]\nmu = mean(x, axis=1)\nxc = x - mu\nvar = mean(xc * xc, axis=1)\ny = xc / sqrt(var + 0.00001) * w + b\noutput y`,
    softmax_ops: R => `input x[${R}, 1024]\ny = softmax(x, axis=1)\noutput y`};
  // per program: the bytes' ratio against the record at the large shapes, then the smallest shape apart, where a
  // compiled call's fixed cost dominates (the reader is told which shape that is)
  const over = [], CASES = ['layernorm', 'softmax_ops'], rowsOf = c => rows.filter(r => r.case === c).sort((a, b) => +String(a.shape).split('x')[0] - +String(b.shape).split('x')[0]);
  const FOR = ru ? {layernorm: 'нормализации слоя', softmax_ops: 'softmax операциями'} : NAME;
  const and = xs => xs.length < 2 ? xs.join('') : xs.slice(0, -1).join(', ') + (ru ? ' и ' : ' and ') + xs[xs.length - 1];
  const X = v => '×' + nf(v, 2);
  let prevSh = null;
  const cmp = CASES.map((c, ci) => {
    const big = rowsOf(c).slice(1).map(r => {
      const R = +String(r.shape).split('x')[0], g = prep(progs[c](R)), bu = TC.cost(TC.unfused(g)).bytes, bf = 4 * (2 * R * 1024 + (c === 'layernorm' ? 2048 : 0));
      const mx = bu / bf, rx = r.eager_us / r.compiled_us; over.push(mx / rx - 1);
      return {sh: sh(r), mx, rx};
    });
    const mxs = [...new Set(big.map(o => X(o.mx)))], shs = big.map(o => o.sh), same = prevSh && prevSh.join() === shs.join(); prevSh = shs;
    const recs = same ? and(big.map(o => X(o.rx))) + (ru ? ' при тех же формах' : ' at the same shapes') : and(big.map(o => `${X(o.rx)} ${ru ? 'при' : 'at'} ${o.sh}`));
    return ru ? `Для ${FOR[c]} байты дают ${and(mxs)}, а прогон — ${recs}.`
              : `For ${FOR[c]} ${ci ? 'they' : 'the bytes'} give ${and(mxs)}, and the record ${recs}.`;
  });
  const hi = Math.max(...over), lo = Math.min(...over);
  const small = CASES.map(c => rowsOf(c)[0]).filter(Boolean), smSh = [...new Set(small.map(sh))];
  const smTxt = and(small.map(r => `${X(r.eager_us / r.compiled_us)} ${ru ? 'для' : 'for'} ${FOR[r.case]}${smSh.length > 1 ? ` (${sh(r)})` : ''}`));
  $('rCmp').innerHTML = esc(ru ? `${cmp.join(' ')} Байты предсказывают каждый выигрыш немного с запасом: ${lo >= 0 ? `модель выше записи на ${nf(lo * 100, 0)}–${nf(hi * 100, 0)} %` : `расхождение до ${nf(Math.max(hi, -lo) * 100, 0)} %`}. ${smSh.length > 1 ? 'На самых маленьких формах' : `При ${smSh[0]}`} прогон отстаёт от байтов намного сильнее, ${smTxt}, потому что там большую часть времени занимают постоянные расходы скомпилированного вызова.`
    : `${cmp.join(' ')} The bytes predict every gain a little high: ${lo >= 0 ? `the model is ${nf(lo * 100, 0)} to ${nf(hi * 100, 0)} % above the record` : `they differ by up to ${nf(Math.max(hi, -lo) * 100, 0)} %`}. ${smSh.length > 1 ? 'At the smallest shapes' : `At ${smSh[0]}`} the record falls much further short, ${smTxt}, because there the compiled call's fixed cost is a large part of its time.`) + ` <span class="tag mod">${TM}</span>`;
  // bandwidth implied by the largest compiled layer norm, used to price the unfused epilogue
  const ln = rows.filter(r => r.case === 'layernorm').sort((a, b) => b.compiled_us - a.compiled_us)[0];
  const lnR = +String(ln.shape).split('x')[0], bw = 4 * 2 * lnR * 1024 / (ln.compiled_us * 1e-6);
  // one size is enough for the order of magnitude: the middle one, which the bars above show
  const mms = rows.filter(r => r.case === 'mm_bias_gelu').map(r => { const [M, K, N] = String(r.shape).split('x').map(Number); return {r, M, N, K, save: 2 * 2 * M * N / bw * 1e6}; }).sort((a, b) => a.M * a.N - b.M * b.N), mm = mms[mms.length >> 1];
  const dEc = nf(mm.r.eager_us - mm.r.compiled_us, 0);
  $('rMm').innerHTML = esc(ru
    ? `скомпилированная нормализация слоя ${sh(ln)} перемещает два объёма входа за ${nf(ln.compiled_us, 0)} мкс, около ${nf(bw / 1e9, 0)} ГБ/с. При такой скорости лишняя запись и чтение fp16-результата произведения ${mm.M} × ${mm.N} стоят около ${nf(mm.save, 0)} мкс, а в записанном прогоне разница между eager и compile — ${dEc} мкс. Пропускная способность взята у другого ядра, поэтому оценка даёт только порядок величины.`
    : `the compiled layer norm at ${sh(ln)} moves two volumes of its input in ${nf(ln.compiled_us, 0)} µs, about ${nf(bw / 1e9, 0)} GB/s. At that rate the extra write and read of the fp16 result of the ${mm.M} × ${mm.N} product cost about ${nf(mm.save, 0)} µs, and the record shows ${dEc} µs between eager and compiled. The bandwidth is borrowed from another kernel, so this gives only the order of magnitude.`) + ` <span class="tag mod">${TM}</span>`;
});

/* ---------- live: calibrated model against measurement ---------- */
let cal = null; const live = PRE.map(() => null);
function calibrate() {
  const N = 1 << 20, a = Float32Array.from({length: N}, (_, i) => (i % 1000) / 1000 - 0.5);
  const q = f => { f(); f(); let best = Infinity; for (let r = 0; r < 5; r++) { const t0 = performance.now(); f(); best = Math.min(best, performance.now() - t0); } return best / 1000; };
  const loop = body => new Function('a', 'N', `const o = new Float32Array(N); for (let i = 0; i < N; i++) { const x = a[i]; o[i] = ${body}; } return o;`);
  const base = q(() => loop('x * 1.5')(a, N));
  const per = body => { const f = loop(body); return Math.max(0, q(() => f(a, N)) - base) / N; };
  const c = {byte: base / (8 * N), exp: per('Math.exp(x)'), div: per('x / 1.7'), sqrt: per('Math.sqrt(x + 1)'), tanh: per('Math.tanh(x)'),
    gelu: per('0.5 * x * (1 + Math.tanh(0.7978846 * (x + 0.044715 * x * x * x)))'), max: per('Math.max(x, 0.1)')};
  c.sigmoid = c.exp; c.log = c.exp;
  const M = 96, A = new Float32Array(M * M).fill(0.5), B = new Float32Array(M * M).fill(0.25);
  const mm = () => { const C = new Float32Array(M * M); for (let i = 0; i < M; i++) for (let j = 0; j < M; j++) { let acc = 0; for (let k = 0; k < M; k++) acc += A[i * M + k] * B[k * M + j]; C[i * M + j] = acc; } return C; };
  c.mac = q(mm) / (M * M * M);
  return c;
}
function calTime(g) {
  const c = TC.cost(g), ks = TC.kernels(g);
  return ks.reduce((s, k, i) => s + c.per[i].bytes * cal.byte + k.nodes.reduce((t, id) => {
    const n = g.nodes[id], N = TC.size(n.shape);
    if (n.op === 'matmul') return t + N * g.nodes[n.args[0]].shape[1] * cal.mac;
    if (n.op === 'max') return t + TC.size(g.nodes[n.args[0]].shape) * cal.max;
    return t + N * (cal[n.op] || 0);
  }, 0), 0);
}
function liveTable() {
  const rows = PRE.map((_, i) => {
    const g = G0[i], u = TC.unfused(g), f = fuse(g);
    const m = cal ? [calTime(u), calTime(f)] : null, l = live[i];
    return `<tr><td>${esc(L.presets[i])}</td><td class="n">${m ? fmtT(m[0]) + ' / ' + fmtT(m[1]) : '—'}</td><td class="n">${m ? '×' + nf(m[0] / m[1], 2) : '—'}</td><td class="n">${l ? fmtT(l[0]) + ' / ' + fmtT(l[1]) : '—'}</td><td class="n"><b>${l ? '×' + nf(l[0] / l[1], 2) : '—'}</b></td></tr>`;
  });
  $('lT').innerHTML = `<thead><tr>${L.th.map((h, i) => `<th${i ? ' class="n"' : ''}>${h}</th>`).join('')}</tr></thead><tbody>${rows.join('')}</tbody>`;
  [...$('lT').querySelectorAll('tbody tr')].forEach(tr => [...tr.children].forEach((td, j) => td.setAttribute('data-l', L.th[j])));
  const items = [];
  PRE.forEach((_, i) => {
    const l = live[i]; if (!l && !cal) return;
    const g = G0[i], v = l ? l[0] / l[1] : calTime(TC.unfused(g)) / calTime(fuse(g));
    items.push({label: L.presets[i], value: v, text: '×' + nf(v, 2), cls: l ? 'lo' : 'md'});
  });
  if (items.length) G.bars($('lB'), items, Math.max(4, ...items.map(x => x.value)));
}
$('lR').textContent = L.measure;
$('lR').onclick = async () => {
  const btn = $('lR'), st = $('lS');
  if (btn.getAttribute('aria-disabled') === 'true') return;   // aria-disabled, not disabled: the focus stays on the button
  btn.setAttribute('aria-disabled', 'true'); btn.textContent = L.measuring;
  const tick = () => new Promise(r => setTimeout(r, 30));
  try {
    st.textContent = L.calib; await tick();
    cal = calibrate(); liveTable();
    for (let i = 0; i < PRE.length; i++) {
      st.textContent = L.timing(L.presets[i]); await tick();
      const g = G0[i], u = TC.unfused(g), f = fuse(g), inp = TC.sample(g, 7);
      const args = gr => gr.nodes.filter(n => n.op === 'input' || n.op === 'param').map(n => inp[n.name]);
      const fu = TC.compileJS(u).fn, ff = TC.compileJS(f).fn, A = args(u);
      if (TC.maxDiff(fu(...A), ff(...A)) > 1e-3) throw new Error('fused and unfused disagree');
      live[i] = [timeCPU(() => fu(...A)), timeCPU(() => ff(...A))];
      liveTable();
    }
    st.innerHTML = `<span class="tag live">${ru ? 'вживую, ваш браузер' : 'live, your browser'}</span> ` + esc(L.liveCap(nf(1 / cal.byte / 1e9, 1), nf(cal.exp * 1e9, 1), nf(cal.mac * 1e9, 2)));
  } catch (e) { st.textContent = String(e.message || e); console.error(e); }
  btn.removeAttribute('aria-disabled'); btn.textContent = L.measure;
};
safe(liveTable);

/* ---------- legal and profitable: which values to recompute ---------- */
const DEC = [3, 4, 2];
let dp = 0, ds = 2;
function ancestorsElt(g, id, acc = new Set()) { for (const a of g.nodes[id].args) if (TC.isElt(g.nodes[a].op) && !acc.has(a)) { acc.add(a); ancestorsElt(g, a, acc); } return acc; }
function decide() {
  const g = TC.dce(G0[DEC[dp]]).g, bal = +$('dB').value, launch = +$('dL').value * 1e-6;
  $('dBv').textContent = bal; $('dLv').textContent = nf(+$('dL').value, 0);
  $('dB').setAttribute('aria-valuetext', ru ? `${bal} ФЛОП на байт` : `${bal} FLOP per byte`);
  $('dL').setAttribute('aria-valuetext', `${nf(+$('dL').value, 0)} ${ru ? 'мкс' : 'µs'}`);
  const M = {bw: GPU.bw, fl: GPU.bw * bal, launch};
  const U = g.nodes.map(() => new Set()); g.nodes.forEach(n => n.args.forEach(a => U[a].add(n.id)));
  const multi = g.nodes.filter(n => U[n.id].size > 1 && !['input', 'param', 'const'].includes(n.op) && !g.outputs.includes(n.id));
  const cand = multi.filter(n => TC.isElt(n.op));
  const evalSet = S => {
    const allow = new Set(); S.forEach(id => { allow.add(id); ancestorsElt(g, id).forEach(a => allow.add(a)); });
    const f = S.length ? fuse(g, {recompute: true, ok: n => allow.has(n.orig ?? n.id)}) : fuse(g);
    const c = TC.cost(f); return {f, c, t: gpuTime(c, M), S};
  };
  const none = evalSet([]), greedy = evalSet(cand.map(n => n.id));
  let best = none;
  for (let m = 1; m < 1 << cand.length; m++) { const r = evalSet(cand.filter((_, i) => m >> i & 1).map(n => n.id)); if (r.t < best.t - 1e-12) best = r; }
  const res = [none, greedy, best];
  $('dT').innerHTML = multi.length ? `<thead><tr>${L.dth.map((h, i) => `<th${i === 1 ? ' class="n"' : ''}>${h}</th>`).join('')}</tr></thead><tbody>` + multi.map(n => {
    const legal = TC.isElt(n.op);
    return `<tr><td><code>%${n.id} ${esc(n.op)}${n.name ? ' ' + esc(n.name) : ''}</code></td><td class="n">${U[n.id].size}</td><td>${legal ? L.legalY : esc(L.legalN(L.notElt))}</td><td>${legal ? L.yes : '—'}</td><td>${legal ? (best.S.includes(n.id) ? `<b>${L.yes}</b>` : L.no) : '—'}</td></tr>`;
  }).join('') + '</tbody>' : `<tbody><tr><td>${L.noCand}</td></tr></tbody>`;
  [...$('dT').querySelectorAll('tbody tr')].forEach(tr => [...tr.children].forEach((td, j) => td.setAttribute('data-l', L.dth[j] || '')));
  const lab = [L.strat[0], L.strat[1], L.strat[2]];
  G.bars($('dR'), res.map((r, i) => ({label: lab[i], value: r.t, text: fmtT(r.t), cls: i === 2 ? 'lo' : i === 0 ? '' : 'md'})));
  const show = res[ds];
  fitH($('dF'), show.f); TC.draw($('dG'), show.f, {nodeW: 74, kernelNumbers: false});
  $('dK').innerHTML = res.map((r, i) => `<div><b>${r.c.kernels} · ${MB(r.c.bytes)}</b>${lab[i]}, ${BIG(r.c.flops)} ${L.flops}</div>`).join('');
  const bi = best === none ? 0 : best.S.length === greedy.S.length ? 1 : 2;
  say($('dC'), `<span class="tag mod">${TM}</span> ` + esc(L.decCap(lab[bi], greedy.t > none.t ? (ru ? 'Жадный пересчёт здесь хуже, чем никакой.' : 'Greedy recomputation is worse here than none.') : '')));
}
seg($('dP'), L.dec, dp, i => { dp = i; safe(decide); });
seg($('dS'), L.strat, ds, i => { ds = i; safe(decide); });
['dB', 'dL'].forEach(id => $(id).addEventListener('input', () => safe(decide)));
const ro4 = new ResizeObserver(() => safe(decide)); ro4.observe($('dF'));
safe(decide);

/* ---------- softmax: passes over the row, and the online form ---------- */
safe(() => {
  const g = prep('input x[1024, 2048]\ny = softmax(x, axis=1)\noutput y'), N = 4 * 1024 * 2048;
  const v = [TC.cost(TC.unfused(g)).bytes / N, TC.cost(fuse(g)).bytes / N, TC.cost(fuse(g, {recompute: true})).bytes / N, 3, 2];
  G.bars($('pB'), v.map((x, i) => ({label: L.pas[i], value: x, text: nf(x, 2) + ' ×', cls: i < 3 ? '' : 'lo'})));
});

/* ---------- after a reduction: layer norm ---------- */
safe(() => {
  const g = G0[2], f = fuse(g), e = reductionEpilogue(f), N = 1024 * 2048;
  const cf = TC.cost(f), ce = TC.cost(e);
  const one = {kernels: 1, bytes: 4 * (2 * N + 2 * 2048)};
  const rows = [[L.lnK[0], cf], [L.lnK[1], ce], [L.lnK[2], one]];
  G.bars($('rB'), rows.map(([l, c], i) => ({label: l, value: gpuTime(c.per ? c : {per: [{bytes: c.bytes, flops: cf.flops}]}), text: `${c.kernels} · ${MB(c.bytes)}`, cls: i ? 'lo' : ''})));
  $('rL').textContent = TC.codegenJS(f).split('\n').filter(l => /\/\/ kernel/.test(l)).map(l => l.trim()).join('\n');
});

/* ---------- when fusion does not pay: the MLP layer per kernel ---------- */
safe(() => {
  const g = G0[1], u = TC.unfused(g), c = TC.cost(u), ks = TC.kernels(u), f = fuse(g), cf = TC.cost(f);
  const t = c.per.map(k => GPU.launch + Math.max(k.bytes / GPU.bw, k.flops / GPU.fl));
  G.bars($('wB'), ks.map((k, i) => ({label: k.nodes.map(n => u.nodes[n].op).join(' → '), value: t[i], text: fmtT(t[i]), cls: i ? '' : 'lo'})));
  const tu = gpuTime(c), tf = gpuTime(cf);
  $('wC').innerHTML = `<span class="tag mod">${TM}</span> ` + esc(ru ? `Всего ${fmtT(tu)} без слияния, ${fmtT(tf)} со слиянием: ×${nf(tu / tf, 2)}. Матричное умножение — ${nf(100 * t[0] / tu, 0)} % времени.` : `In all ${fmtT(tu)} unfused, ${fmtT(tf)} fused: ×${nf(tu / tf, 2)}. The matmul is ${nf(100 * t[0] / tu, 0)} % of the time.`);
});

/* think: multi-output */
safe(() => {
  const g = prep('input x[256, 512]\nparam W[512, 512]\nparam b[512]\nz = x @ W + b\nh = relu(z)\noutput z, h'), f = fuse(g);
  const n = TC.kernels(f).length; $('tK').textContent = ru ? `${n} ${yader(n)}` : n;
});

/* a raw record that Chromium makes focusable but that does not scroll sideways gets a name and a stable tab stop */
document.querySelectorAll('.run pre').forEach(el => {
  if (el.getAttribute('role')) return;
  const name = el.closest('.run')?.querySelector('.rh a')?.textContent?.trim();
  if (name) { el.setAttribute('role', 'region'); el.setAttribute('aria-label', name); el.tabIndex = 0; }
});
}
