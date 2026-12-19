/* Chapter 4: graph passes. A pass stepper over the toy compiler's passes (hero), symbolic shapes,
   a float32 identity checker, CSE with and without commutativity, decomposition, a layout pass
   built here from rewrite rules and a greedy driver, pass ordering, and a verification table that
   runs the reference interpreter after every pass, with unsafe rewrites the reader can switch on.

   Built in this script on top of window.TC (toyc.js has none of these): the rewrite engine
   (rules, greedy driver, topological renumbering), the layout pass, the unsafe rewrites, the CSE
   variant without commutativity, and the symbolic-shape probe. */
{
const {$, esc, nf, seg, safe, lang, RM, pl} = window.G, TC = window.TC;
/* a graph figure grows with the number of rows of its graph, so that nodes keep a readable height (the CSS min-height stays the floor) */
const fitH = (fig, g) => { const h = TC.layout(g).rows * 48 + 64 + 'px'; if (fig.style.height !== h) fig.style.height = h; };
const ru = lang === 'ru';

const L = ru ? {
  presets: ['Небрежный слой', 'Нормализация слоя', 'Раскладка туда и обратно', 'Голова внимания'],
  stages: ['исходный', 'fold', 'simplify', 'cse', 'dce', 'decompose', 'layout', 'dce'],
  prev: 'Назад', next: 'Следующий проход', ba: ['до прохода', 'после прохода'],
  kv: ['используемые операции', 'ядра при генерации', 'байты через память', 'расхождение с эталоном'],
  tolNote: 'Разложенный softmax округляет до float32 каждое промежуточное значение, а эталон только результат, поэтому расхождение в пределах округления.', nothing: 'Проход ничего не изменил.', source: 'Исходный граф, как его построил разбор. Нажмите «Следующий проход».',
  errFix: 'Сначала исправьте ошибку, проходам нужна корректная программа.',
  pass: {fold: 'свёртка констант', simplify: 'алгебраическое упрощение', cse: 'устранение общих подвыражений', dce: 'удаление мёртвого кода', decompose: 'разложение составных операций', layout: 'проход раскладки (из этой главы)'},
  shTh: ['значение', 'операция', 'форма'], shErr: 'Ошибка формы при N = 2: ',
  idNames: [], idTh: ['x', 'левая часть', 'правая часть', ''],
  idOk: 'Точно для всех значений: компилятор может применять это всегда.', idSz: 'Различается только знаком нуля: допустимо, если знак нуля не важен (в LLVM нужен флаг nsz).', idBad: n => `Не точно: различается для ${n} из 12 значений. Нужно разрешение, например -ffast-math.`,
  idCap: 'Из правил прохода упрощения неточны только x + 0 и 0 + x, и только по знаку нуля, которым игрушечный компилятор, как и большинство компиляторов нейросетей, пренебрегает.',
  cseO: ['Коммутативность учтена', 'Без коммутативности'], cseTh: ['узел', 'ключ', 'результат'], cseNew: 'новый', cseRep: k => `повтор %${k}`,
  cseCap: (a, b) => `${pl(a, 'Объединён', 'Объединено', 'Объединено')} ${a} ${pl(a, 'узел', 'узла', 'узлов')}; после DCE ${pl(b, 'осталась', 'осталось', 'осталось')} ${b} ${pl(b, 'операция', 'операции', 'операций')}.`,
  dcP: ['softmax', 'mean', 'нормализация слоя'], dcS: ['составная', 'разложенная', 'разложенная и слитая'], dcK: ['операций', 'ядер', 'байт через память'],
  dcGate: ['Сколько ядер даёт softmax после слияния, спрашивает <a href="fusion.html#p-softmax">вопрос «Предскажите» главы 5</a>; здесь рамки ядер появятся, когда вы на него ответите.', 'Сколько ядер даёт нормализация слоя после слияния, спрашивает <a href="workshop.html#p-ln">вопрос «Предскажите» главы 16</a>; здесь рамки ядер появятся, когда вы на него ответите.'],
  dcCap: ['Одна операция — одно ядро, если для неё есть готовое ядро.', 'Примитивы: больше ядер и больше трафика, пока их не сольют.', 'После слияния (глава 5): пунктирные рамки — ядра.'],
  rwP: ['Раскладка туда и обратно', 'Голова внимания'], rwK: ['транспонирований', 'ядер при генерации', 'байт через память'],
  rwNone: 'Это правило нигде не совпадает.', rwMatch: n => `Совпадений: ${n}, они выделены в графе.`, rwDone: 'Неподвижная точка: ни одно правило не совпадает.',
  rwApplied: (r, id) => `%${id}: ${r}`,
  orB: ['fold', 'simplify', 'cse', 'dce', 'decompose', 'layout'], orS: ['CSE, затем DCE', 'DCE, затем CSE', 'simplify до fold', 'порядок по умолчанию'],
  orTh: ['шаг', 'проход', 'узлов в графе', 'используемых операций', 'ядер'], orEmpty: 'Добавьте проходы кнопками выше.', orFl: 'повторять, пока граф меняется',
  orBest: n => `Лучший результат (все проходы до неподвижной точки): ${n} ${pl(n, 'используемая операция', 'используемые операции', 'используемых операций')}.`, orSame: 'Последовательность достигает лучшего результата', orWorse: (k, d) => 'Хуже лучшего: ' + [k ? `на ${k} ${pl(k, 'используемую операцию', 'используемых операции', 'используемых операций')} больше` : '', d ? `${pl(d, 'не удалён', 'не удалены', 'не удалено')} ${d} ${pl(d, 'мёртвый узел', 'мёртвых узла', 'мёртвых узлов')}` : ''].filter(Boolean).join(', '),
  orRounds: r => ` за ${r} ${pl(r, 'круг', 'круга', 'кругов')}.`,
  unsafe: ['x × 0 → 0', 'x − x → 0', 'relu(a + b) → relu(a) + relu(b)', '(a + b) + c → a + (b + c)', 'softmax без вычитания максимума'],
  inputs: ['обычные числа из [−1, 1)', 'большие числа (×100)', 'один NaN в x', 'одна ∞ в r'],
  vfTh: ['проход', 'используемых операций', 'расхождение', 'вердикт'],
  vId: 'совпадает', vTol: 'в пределах округления', vBad: 'не совпадает', vNaN: 'NaN или ∞ не на месте',
  vfOk: 'Все проходы согласны с эталоном.', vfTol: 'Все проходы согласны с эталоном в пределах округления. Округление промежуточных значений и перестановка сложений меняют последние биты, а смысл сохраняется.', vfBad: p => `Эталон поймал ошибку: первым расходится проход «${p}».`,
} : {
  presets: ['A careless layer', 'Layer norm', 'Layout ping-pong', 'Attention head'],
  stages: ['source', 'fold', 'simplify', 'cse', 'dce', 'decompose', 'layout', 'dce'],
  prev: 'Previous', next: 'Next pass', ba: ['before the pass', 'after the pass'],
  kv: ['operations still in use', 'kernels if generated now', 'bytes through memory', 'difference from the reference'],
  tolNote: 'The decomposed softmax rounds every intermediate value to float32, while the reference rounds only the result, so the difference is within rounding.', nothing: 'The pass changed nothing.', source: 'The graph as the parser built it. Press Next pass.',
  errFix: 'Fix the error first, because the passes need a valid program.',
  pass: {fold: 'constant folding', simplify: 'algebraic simplification', cse: 'common-subexpression elimination', dce: 'dead-code elimination', decompose: 'decomposition of composite operations', layout: 'layout pass (built in this chapter)'},
  shTh: ['value', 'operation', 'shape'], shErr: 'Shape error with N = 2: ',
  idTh: ['x', 'left side', 'right side', ''],
  idOk: 'Exact for every value: a compiler may always apply it.', idSz: 'Differs only in the sign of zero: allowed if the sign of zero does not matter (LLVM requires the nsz flag).', idBad: n => `Not exact: differs for ${n} of the 12 values. It needs permission, such as -ffast-math.`,
  idCap: 'Of the simplifier\'s rules only x + 0 and 0 + x are inexact, and only in the sign of zero, which the toy compiler, like most compilers for neural networks, ignores.',
  cseO: ['Commutativity on', 'Commutativity off'], cseTh: ['node', 'key', 'result'], cseNew: 'new', cseRep: k => `repeats %${k}`,
  cseCap: (a, b) => `${a} nodes merged; after DCE, ${b} operations are left.`,
  dcP: ['softmax', 'mean', 'layer norm'], dcS: ['composite', 'decomposed', 'decomposed and fused'], dcK: ['operations', 'kernels', 'bytes through memory'],
  dcGate: ['How many kernels softmax fuses into is what <a href="fusion.html#p-softmax">the Predict of chapter 5</a> asks; the kernel frames appear here once you have answered it.', 'How many kernels layer norm fuses into is what <a href="workshop.html#p-ln">the Predict of chapter 16</a> asks; the kernel frames appear here once you have answered it.'],
  dcCap: ['One operation, one kernel, if a kernel for it exists.', 'Primitives: more kernels and more traffic, until they are fused.', 'After fusion (chapter 5): the dashed frames are kernels.'],
  rwP: ['Layout ping-pong', 'Attention head'], rwK: ['transposes', 'kernels if generated now', 'bytes through memory'],
  rwNone: 'This rule matches nowhere.', rwMatch: n => `Matches: ${n}, highlighted in the graph.`, rwDone: 'Fixed point: no rule matches.',
  rwApplied: (r, id) => `%${id}: ${r}`,
  orB: ['fold', 'simplify', 'cse', 'dce', 'decompose', 'layout'], orS: ['CSE, then DCE', 'DCE, then CSE', 'simplify before fold', 'the default order'],
  orTh: ['step', 'pass', 'nodes in graph', 'operations in use', 'kernels'], orEmpty: 'Add passes with the buttons above.', orFl: 'repeat until nothing changes',
  orBest: n => `The best result (every pass to a fixed point): ${n} operations still in use.`, orSame: 'The sequence reaches the best result', orWorse: (k, d) => 'Worse than the best: ' + [k ? `${k} more operation${k === 1 ? '' : 's'} still in use` : '', d ? `${d} dead node${d === 1 ? '' : 's'} left in the graph` : ''].filter(Boolean).join(', '),
  orRounds: r => ` in ${r} round${r === 1 ? '' : 's'}.`,
  unsafe: ['x × 0 → 0', 'x − x → 0', 'relu(a + b) → relu(a) + relu(b)', '(a + b) + c → a + (b + c)', 'softmax without subtracting the maximum'],
  inputs: ['ordinary numbers in [−1, 1)', 'large numbers (×100)', 'one NaN in x', 'one ∞ in r'],
  vfTh: ['pass', 'operations in use', 'difference', 'verdict'],
  vId: 'identical', vTol: 'within rounding', vBad: 'mismatch', vNaN: 'NaN or ∞ out of place',
  vfOk: 'Every pass agrees with the reference.', vfTol: 'Every pass agrees with the reference within rounding. Rounding intermediate values and reordering additions change the last bits and leave the meaning intact.', vfBad: p => `The reference caught a bug: the first pass to disagree is "${p}".`,
};

/* ================= the rewrite engine (this chapter's own, on top of TC) ================= */
const ELT1 = ['neg', 'relu', 'exp', 'log', 'tanh', 'sigmoid', 'sqrt', 'gelu'], ELT2 = ['add', 'sub', 'mul', 'div'];
const leaf = op => op === 'input' || op === 'param' || op === 'const';
const work = g => ({nodes: g.nodes.map(n => ({...n, args: n.args.slice(), shape: n.shape.slice()})), outputs: g.outputs.slice()});
function mk(G, n) { n.id = G.nodes.length; n.args = n.args || []; G.nodes.push(n); return n.id; }
function redirect(G, from, to) {
  G.nodes.forEach(n => { if (n.id !== to) n.args = n.args.map(a => a === from ? to : a); });
  G.outputs = G.outputs.map(o => o === from ? to : o);
  if (G.nodes[from].name && !G.nodes[to].name && !leaf(G.nodes[to].op)) G.nodes[to].name = G.nodes[from].name;
}
function liveSet(G) { const s = new Set(), st = [...G.outputs]; while (st.length) { const i = st.pop(); if (s.has(i)) continue; s.add(i); st.push(...G.nodes[i].args); } return s; }
function liveUsers(G) { const live = liveSet(G), U = G.nodes.map(() => []); G.nodes.forEach(n => { if (live.has(n.id)) n.args.forEach(a => { if (!U[a].includes(n.id)) U[a].push(n.id); }); }); return {live, U}; }
// renumber in topological order (TC's passes and draw expect id === index and args before users)
function topo(G) {
  const seen = new Uint8Array(G.nodes.length), order = [];
  const visit = i => { if (seen[i]) return; seen[i] = 1; G.nodes[i].args.forEach(visit); order.push(i); };
  G.nodes.forEach((n, i) => visit(i));
  const map = {}; order.forEach((o, k) => { map[o] = k; });
  return {nodes: order.map((o, k) => ({...G.nodes[o], id: k, args: G.nodes[o].args.map(a => map[a])})), outputs: G.outputs.map(o => map[o]), map};
}
const nd = (G, i) => G.nodes[i];
const isT = (G, i) => nd(G, i).op === 'transpose';
const isScalarC = (G, i) => nd(G, i).op === 'const' && !nd(G, i).shape.length;
const T = (G, x) => mk(G, {op: 'transpose', args: [x], shape: [nd(G, x).shape[1], nd(G, x).shape[0]]});
const sh = (G, i) => nd(G, i).shape.join();

/* rules: match(G, n, U) returns null or {nodes, apply(G) -> id that replaces n} */
const RULES = [
  {key: 'cancel', lhs: '(xᵀ)ᵀ', rhs: 'x', en: 'two transposes cancel', ru: 'два транспонирования сокращаются',
    match: (G, n) => n.op === 'transpose' && isT(G, n.args[0]) ? {nodes: [n.id, n.args[0]], apply: G => nd(G, n.args[0]).args[0]} : null},
  {key: 'mmT', lhs: '(aᵀ @ b)ᵀ', rhs: 'bᵀ @ a', en: 'when one operand is a transpose', ru: 'когда один операнд транспонирован',
    match: (G, n, U) => {
      if (n.op !== 'transpose' || nd(G, n.args[0]).op !== 'matmul') return null;
      const m = n.args[0]; if (U[m].length !== 1) return null; const [a, b] = nd(G, m).args;
      if (isT(G, a) && !isT(G, b) && U[a].length === 1) { const p = nd(G, a).args[0]; return {nodes: [n.id, m, a], apply: G => { const bt = T(G, b); return mk(G, {op: 'matmul', args: [bt, p], shape: [nd(G, bt).shape[0], nd(G, p).shape[1]]}); }}; }
      if (isT(G, b) && !isT(G, a) && U[b].length === 1) { const q = nd(G, b).args[0]; return {nodes: [n.id, m, b], apply: G => { const at = T(G, a); return mk(G, {op: 'matmul', args: [q, at], shape: [nd(G, q).shape[0], nd(G, at).shape[1]]}); }}; }
      return null;
    }},
  {key: 'unary', lhs: 'f(xᵀ)', rhs: 'f(x)ᵀ', en: 'an elementwise function does not care about layout', ru: 'поэлементной функции всё равно, какая раскладка',
    match: (G, n, U) => ELT1.includes(n.op) && isT(G, n.args[0]) && U[n.args[0]].length === 1 ? {nodes: [n.id, n.args[0]], apply: G => { const x = nd(G, n.args[0]).args[0]; return T(G, mk(G, {op: n.op, args: [x], shape: nd(G, x).shape.slice()})); }} : null},
  {key: 'binary', lhs: 'aᵀ ⊕ bᵀ', rhs: '(a ⊕ b)ᵀ', en: 'both operands transposed, same shapes', ru: 'оба операнда транспонированы, формы равны',
    match: (G, n, U) => {
      if (!ELT2.includes(n.op)) return null; const [a, b] = n.args;
      if (!isT(G, a) || !isT(G, b) || U[a].length !== 1 || U[b].length !== 1) return null;
      const p = nd(G, a).args[0], q = nd(G, b).args[0]; if (sh(G, p) !== sh(G, q)) return null;
      return {nodes: [n.id, a, b], apply: G => T(G, mk(G, {op: n.op, args: [p, q], shape: nd(G, p).shape.slice()}))};
    }},
  {key: 'scalar', lhs: 'aᵀ ⊕ c', rhs: '(a ⊕ c)ᵀ', en: 'c is a scalar constant', ru: 'c — скалярная константа',
    match: (G, n, U) => {
      if (!ELT2.includes(n.op)) return null; const [a, b] = n.args;
      const ti = isT(G, a) && isScalarC(G, b) ? 0 : isT(G, b) && isScalarC(G, a) ? 1 : -1; if (ti < 0) return null;
      const t = n.args[ti]; if (U[t].length !== 1) return null; const x = nd(G, t).args[0];
      return {nodes: [n.id, t], apply: G => { const args = n.args.slice(); args[ti] = x; return T(G, mk(G, {op: n.op, args, shape: nd(G, x).shape.slice()})); }};
    }},
  {key: 'mmTT', lhs: 'aᵀ @ bᵀ', rhs: '(b @ a)ᵀ', en: 'one transpose instead of two', ru: 'одно транспонирование вместо двух',
    match: (G, n, U) => {
      if (n.op !== 'matmul') return null; const [a, b] = n.args;
      if (!isT(G, a) || !isT(G, b) || U[a].length !== 1 || U[b].length !== 1) return null;
      const p = nd(G, a).args[0], q = nd(G, b).args[0];
      return {nodes: [n.id, a, b], apply: G => T(G, mk(G, {op: 'matmul', args: [q, p], shape: [nd(G, q).shape[0], nd(G, p).shape[1]]}))};
    }},
];
const ruleText = r => `${r.lhs} ⇒ ${r.rhs}`;
function matches(G, rule) {
  const {live, U} = liveUsers(G), out = [];
  for (const n of G.nodes) if (live.has(n.id) && !leaf(n.op)) { const m = rule.match(G, n, U); if (m) out.push({n: n.id, ...m}); }
  return out;
}
/* apply one match: returns the log line */
function applyOne(G, rule, m) { const id = m.apply(G); redirect(G, m.n, id); return `%${m.n}: ${ruleText(rule)}`; }
/* the greedy driver: apply the first match of any rule, recompute, repeat until none (or a limit) */
function greedy(g, rules, limit = 60) {
  const G = work(g), log = [];
  for (let it = 0; it < limit; it++) {
    let done = true;
    for (const r of rules) { const ms = matches(G, r); if (ms.length) { log.push(applyOne(G, r, ms[0])); done = false; break; } }
    if (done) break;
  }
  const t = topo(G);
  return {g: {nodes: t.nodes, outputs: t.outputs}, log};
}
const layoutPass = g => greedy(g, RULES);

/* ================= helpers ================= */
const live = g => { const s = new Set(), st = [...g.outputs]; while (st.length) { const i = st.pop(); if (s.has(i)) continue; s.add(i); st.push(...g.nodes[i].args); } return s; };
const liveOps = g => { const s = live(g); return g.nodes.filter(n => s.has(n.id) && !leaf(n.op)).length; };
const deadOps = g => { const s = live(g); return g.nodes.filter(n => !s.has(n.id) && !leaf(n.op)).map(n => n.id); };
const emitted = g => TC.cost(TC.unfused(TC.decompose(g).g));   // what codegen would emit for this graph now (it does not run DCE)
function fB(b) { return b >= 1e6 ? nf(b / 1e6, 2) + (ru ? ' МБ' : ' MB') : b >= 1e3 ? nf(b / 1e3, 1) + (ru ? ' кБ' : ' kB') : nf(b) + (ru ? ' Б' : ' B'); }
// compare two result sets by output position: NaN equals NaN, equal infinities are equal
function cmp(a, b) {
  const A = Object.values(a), B = Object.values(b); let d = 0, bad = false, mx = 0;
  for (let k = 0; k < A.length; k++) { const x = A[k], y = B[k]; if (!y || y.length !== x.length) return {d: Infinity, bad: true, mx: 1};
    for (let i = 0; i < x.length; i++) { const p = x[i], q = y[i];
      if (Number.isFinite(p)) mx = Math.max(mx, Math.abs(p));
      if (Number.isNaN(p) || Number.isNaN(q)) { if (!(Number.isNaN(p) && Number.isNaN(q))) bad = true; continue; }
      if (p === q) continue; if (!Number.isFinite(p) || !Number.isFinite(q)) { bad = true; continue; }
      d = Math.max(d, Math.abs(p - q)); } }
  return {d, bad, mx};
}
const verdict = c => c.bad ? 'nan' : c.d === 0 ? 'id' : c.d <= 1e-5 * Math.max(1, c.mx) ? 'tol' : 'bad';
// numbers in exponent form take the decimal comma in Russian
const dc = s => ru ? s.replace('.', ',') : s;
const fD = c => c.bad ? '—' : c.d === 0 ? '0' : dc(c.d.toExponential(1));
const ids = log => [...new Set(log.map(l => (l.match(/%(\d+)/) || [])[1]).filter(Boolean).map(Number))];

/* ================= hero: the pass stepper ================= */
const PRE = [
`${ru ? '# небрежно записанный полносвязный слой' : '# a dense layer written carelessly'}
input x[64, 128]
param W[128, 256]
param b[256]
s = 2 * 0.5
h = relu(relu(x @ W + b * s))
g = relu(x @ W + b)
unused = exp(h) - 1
y = softmax(h + g * 1, axis=1)
output y`,
`${ru ? '# нормализация слоя по каждой строке' : '# layer normalisation over each row'}
input x[64, 256]
param g[256]
param c[256]
mu = mean(x, axis=1)
d = x - mu
v = mean(d * d, axis=1)
y = d / sqrt(v + 0.00001) * g + c
output y`,
`${ru ? '# каждый слой записан для другой раскладки,\n# поэтому обёрнут транспонированиями' : '# each layer was written for the other layout,\n# so it is wrapped in transposes'}
input x[64, 256]
param W[256, 128]
param V[128, 64]
a = relu(x.T).T
b = (sigmoid(a.T) * 2).T
h = b @ W
y = (V.T @ h.T).T
output y`,
`${ru ? '# одна голова внимания с лишним транспонированием' : '# one attention head with a stray transpose'}
input x[64, 128]
param Wq[128, 32]
param Wk[128, 32]
param Wv[128, 32]
q = x @ Wq
k = x @ Wk
s = (k @ q.T).T * 0.1767767
p = softmax(s, axis=1)
o = p @ (x @ Wv)
output o`];
const PASSF = {fold: TC.fold, simplify: TC.simplify, cse: TC.cse, dce: TC.dce, decompose: TC.decompose, layout: layoutPass};
const HSEQ = ['fold', 'simplify', 'cse', 'dce', 'decompose', 'layout', 'dce'];
let H = null, hs = 0, hView = 1;
const src = $('src'); src.value = PRE[0];
seg($('pre'), L.presets, 0, i => { src.value = PRE[i]; hs = 0; safe(hBuild); });
src.addEventListener('input', () => safe(hBuild));
function hBuild() {
  const m = $('msg');
  let g0;
  try { g0 = TC.compile(src.value); m.className = ''; m.textContent = ''; }
  catch (e) { m.className = 'err'; m.textContent = e.message + ' ' + L.errFix; return; }
  const st = [{name: 'source', g: g0, log: []}];
  for (const p of HSEQ) { const r = PASSF[p](st[st.length - 1].g); st.push({name: p, g: r.g, log: r.log}); }
  const inp = TC.sample(g0, 7), ref = TC.run(g0, inp);
  st.forEach(s => { s.c = emitted(s.g); s.live = liveOps(s.g); s.cmp = cmp(ref, TC.run(s.g, inp)); });
  H = st; if (hs >= st.length) hs = 0;
  hDraw();
}
function hDraw() {
  if (!H) return;
  // the stage keys are built once and updated in place, so the one the reader pressed keeps keyboard focus
  const sg = $('stg');
  if (sg.children.length !== L.stages.length) sg.innerHTML = L.stages.map((s, i) => `<button type="button" data-i="${i}">${i ? i + '. ' : ''}${s}</button>`).join('');
  [...sg.children].forEach((b, i) => { b.className = i === hs ? 'on' : i < hs ? 'done' : ''; b.setAttribute('aria-pressed', i === hs); });
  const s = H[hs], before = hs ? H[hs - 1] : null, showBefore = hs > 0 && hView === 0;
  const g = showBefore ? before.g : s.g;
  const ghost = showBefore ? (s.name === 'dce' ? deadOps(before.g) : []) : deadOps(g);
  const mark = showBefore && s.name !== 'dce' ? ids(s.log).filter(i => i < before.g.nodes.length) : [];
  fitH($('gF'), g); TC.draw($('gG'), g, {kernels: false, ghost, mark});
  $('prv').disabled = hs === 0; $('nxt').disabled = hs === H.length - 1;
  $('ba').hidden = hs === 0;
  const c = s.c, v = verdict(s.cmp);
  $('kv').innerHTML = [[s.live, L.kv[0]], [c.kernels, L.kv[1]], [fB(c.bytes), L.kv[2]], [v === 'id' ? '0' : fD(s.cmp), L.kv[3]]].map(a => `<div><b>${a[0]}</b>${a[1]}</div>`).join('');
  const head = hs ? `<li class="none">${esc(L.pass[s.name] || s.name)}</li>` : '';
  const tail = v === 'tol' && hs && verdict(before.cmp) === 'id' ? `<li class="none">${esc(L.tolNote)}</li>` : '';
  $('log').innerHTML = hs === 0 ? `<li class="none">${esc(L.source)}</li>` : head + (s.log.length ? s.log.map(l => `<li>${esc(l)}</li>`).join('') : `<li class="none">${esc(L.nothing)}</li>`) + tail;
}
$('stg').onclick = e => { const b = e.target.closest('button'); if (b) { hs = +b.dataset.i; hDraw(); } };
$('prv').textContent = L.prev; $('nxt').textContent = L.next;
$('prv').onclick = () => { if (hs > 0) { hs--; hDraw(); } };
$('nxt').onclick = () => { if (H && hs < H.length - 1) { hs++; hView = 1; seg($('ba'), L.ba, hView, i => { hView = i; hDraw(); }); hDraw(); } };
seg($('ba'), L.ba, hView, i => { hView = i; hDraw(); });
safe(hBuild);

/* ================= symbolic shapes ================= */
$('shS').value = `input x[N, 128]
param W1[128, 64]
param W2[64, 10]
h = relu(x @ W1)
s = sum(h, axis=0)
y = softmax(h @ W2, axis=1)
output y, s`;
function shapes() {
  const txt = $('shS').value, sub = v => txt.replace(/\bN\b/g, String(v));
  let a, b;
  try { a = TC.compile(sub(2)); b = TC.compile(sub(3)); $('shM').className = ''; $('shM').textContent = ''; }
  catch (e) { $('shM').className = 'err'; $('shM').textContent = L.shErr + e.message; $('shT').innerHTML = ''; return; }
  const dim = (x, y) => { if (x === y) return String(x); const k = y - x, c = x - 2 * k; return (k === 1 ? 'N' : k + '·N') + (c ? (c > 0 ? ' + ' + c : ' − ' + -c) : ''); };
  const th = L.shTh;
  $('shT').innerHTML = `<thead><tr>${th.map(h => `<th>${h}</th>`).join('')}</tr></thead><tbody>` + a.nodes.filter(n => n.op !== 'const').map((n, i) => {
    const m = b.nodes[n.id], s = n.shape.map((d, k) => dim(d, m.shape[k])), sym = s.some(x => /N/.test(x));
    return `<tr><td class="num">%${n.id}${n.name ? ' ' + esc(n.name) : ''}</td><td>${esc(n.op)}${n.axis !== undefined && n.axis !== null ? ', axis=' + n.axis : ''}</td><td class="num"${sym ? ' style="color:var(--r);font-weight:700"' : ''}>[${s.join(', ')}]</td></tr>`;
  }).join('') + '</tbody>';
}
$('shS').addEventListener('input', () => safe(shapes));
safe(shapes);

/* ================= float32 identity checker ================= */
const fr = Math.fround;
const IDS = [
  ['x × 1 → x', x => fr(x * 1), x => x],
  ['x + 0 → x', x => fr(x + 0), x => x],
  ['x − 0 → x', x => fr(x - 0), x => x],
  ['x × 0 → 0', x => fr(x * 0), () => 0],
  ['x − x → 0', x => fr(x - x), () => 0],
  ['x ÷ x → 1', x => fr(x / x), () => 1],
  ['x × 2 → x + x', x => fr(x * 2), x => fr(x + x)],
  ['x ÷ 4 → x × 0.25', x => fr(x / 4), x => fr(x * 0.25)],
  ['x ÷ 3 → x × (1/3)', x => fr(x / 3), x => fr(x * fr(1 / 3))],
  ['(x + 1) − 1 → x', x => fr(fr(x + 1) - 1), x => x],
  ['exp(log x) → x', x => fr(Math.exp(fr(Math.log(x)))), x => x],
  ['√(x·x) → x', x => fr(Math.sqrt(fr(x * x))), x => x],
  ['relu(relu x) → relu x', x => Math.max(0, Math.max(0, x)), x => Math.max(0, x)],
  ['−(−x) → x', x => -(-x), x => x],
];
const VALS = [0, -0, 1, -2.5, fr(0.1), fr(1e-8), fr(3e38), fr(1e20), Infinity, -Infinity, NaN, fr(1.4e-45)];
const show = v => Number.isNaN(v) ? 'NaN' : v === Infinity ? '∞' : v === -Infinity ? '−∞' : Object.is(v, -0) ? '−0' : v === 0 ? '0' : dc((Math.abs(v) >= 1e5 || Math.abs(v) < 1e-3 ? v.toExponential(3) : String(+v.toPrecision(7))).replace(/-/g, '−'));
// opens on x + 0, not on an identity the chapter's Predict asks about
let idI = 1;
seg($('idS'), IDS.map(x => x[0]), idI, i => { idI = i; safe(ident); });
function ident() {
  const [, l, r] = IDS[idI]; let nb = 0, nz = 0;
  const rows = VALS.map(x => {
    const a = l(x), b = r(x), same = Object.is(a, b), eq = a === b; const cls = same ? '' : eq ? 'sz' : 'bad';
    if (cls === 'bad') nb++; if (cls === 'sz') nz++;
    return `<div class="r ${cls}"><span>${show(x)}</span><span>${show(a)}</span><span>${show(b)}</span><span>${same ? '=' : eq ? '±' : '≠'}</span></div>`;
  });
  $('idG').innerHTML = `<div class="r h">${L.idTh.map(h => `<span>${h}</span>`).join('')}</div>` + rows.join('');
  const v = $('idV'); v.className = 'verd ' + (nb ? 'bad' : nz ? 'sz' : 'ok'); v.textContent = nb ? L.idBad(nb) : nz ? L.idSz : L.idOk;
  $('idC').textContent = L.idCap;
}
safe(ident);

/* ================= CSE with and without commutativity ================= */
function cseMine(g0, comm) {
  const G = work(g0), seen = new Map(), rows = [];
  let merged = 0;
  for (const n of G.nodes) {
    if (n.op === 'input' || n.op === 'param') continue;
    const c = comm && (n.op === 'add' || n.op === 'mul'), args = c ? n.args.slice().sort((x, y) => x - y) : n.args;
    const key = n.op + '|' + (n.op === 'const' ? n.value : args.map(a => '%' + a).join(',')) + (n.axis !== undefined && n.axis !== null ? '|axis=' + n.axis : '');
    if (seen.has(key)) { const k = seen.get(key); rows.push([n.id, key, k]); redirect(G, n.id, k); merged++; }
    else { seen.set(key, n.id); rows.push([n.id, key, null]); }
  }
  return {g: G, rows, merged};
}
let cseC = 0;
seg($('cseO'), L.cseO, 0, i => { cseC = i; safe(cseShow); });
function cseShow() {
  const g0 = TC.compile($('cseP').textContent), r = cseMine(g0, cseC === 0), th = L.cseTh;
  $('cseT').innerHTML = `<thead><tr>${th.map(h => `<th>${h}</th>`).join('')}</tr></thead><tbody>` + r.rows.filter(x => g0.nodes[x[0]].op !== 'const').map(([id, key, k]) =>
    `<tr><td class="num">%${id} ${esc(g0.nodes[id].op)}</td><td class="num" style="white-space:normal">${esc(key)}</td><td class="${k === null ? '' : 'ok'}">${k === null ? L.cseNew : L.cseRep(k)}</td></tr>`).join('') + '</tbody>';
  fitH($('cseF'), r.g); TC.draw($('cseG'), r.g, {kernels: false, ghost: deadOps(r.g)});
  $('cseC').textContent = L.cseCap(r.merged, liveOps(r.g));
}

/* ================= decomposition ================= */
const DCP = [`input x[64, 256]\ny = softmax(x, axis=1)\noutput y`, `input x[64, 256]\ny = mean(x, axis=1)\noutput y`, PRE[1]];
let dcp = 0, dcs = 1;
seg($('dcP'), L.dcP, 0, i => { dcp = i; safe(dcShow); });
seg($('dcS'), L.dcS, dcs, i => { dcs = i; safe(dcShow); });
/* The fused softmax and the fused layer norm are the answers of later Predicts (p-softmax in chapter 5, p-ln in
   chapter 16; answers are shared across pages). Until the one in question is answered or opened anyway, the
   fused stage draws no kernel frames and prints no kernel or byte count. */
const dcPeek = {};
function dcShow() {
  const g0 = TC.compile(DCP[dcp]), gd = TC.decompose(g0).g, gf = TC.fuse(gd).g, g = [TC.unfused(g0), TC.unfused(gd), gf][dcs];
  const c = TC.cost(g), pid = dcs === 2 ? ['p-softmax', null, 'p-ln'][dcp] : null, gate = pid && !dcPeek[pid] && !G.answered(pid);
  fitH($('dcF'), g); TC.draw($('dcG'), g, {kernels: dcs === 2 && !gate, kernelNumbers: false});
  $('dcK').innerHTML = [[liveOps(g), L.dcK[0]], [gate ? '?' : c.kernels, L.dcK[1]], [gate ? '?' : fB(c.bytes), L.dcK[2]]].map(a => `<div><b>${a[0]}</b>${a[1]}</div>`).join('');
  if (!gate) { $('dcC').textContent = L.dcCap[dcs]; return; }
  $('dcC').innerHTML = `${L.dcGate[dcp ? 1 : 0]} <button class="btn sm" type="button">${esc(G.t('showAnyway'))}</button>`;
  $('dcC').querySelector('button').onclick = () => { dcPeek[pid] = true; safe(dcShow); };
}

/* ================= the layout pass, one rule at a time ================= */
let rwp = 0, rwr = 2, RG = null, rwLog = [], rwBusy = false;
$('rwR').innerHTML = RULES.map((r, i) => `<button class="btn${i === rwr ? ' on' : ''}" type="button" data-i="${i}" aria-pressed="${i === rwr}">${esc(ruleText(r))}<small>${esc(ru ? r.ru : r.en)}</small></button>`).join('');
$('rwR').onclick = e => { const b = e.target.closest('button'); if (!b) return; rwr = +b.dataset.i; [...$('rwR').children].forEach(c => { c.classList.toggle('on', c === b); c.setAttribute('aria-pressed', c === b); }); rwDraw(); };
seg($('rwP'), L.rwP, 0, i => { rwp = i; rwReset(); });
function rwReset() { RG = TC.compile([PRE[2], PRE[3]][rwp]); if (rwp === 1) RG = TC.fold(RG).g; rwLog = []; rwDraw(); }
function rwDraw() {
  const ms = matches(work(RG), RULES[rwr]), mark = [...new Set(ms.flatMap(m => m.nodes))];
  fitH($('rwF'), RG); TC.draw($('rwG'), RG, {kernels: false, mark, ghost: deadOps(RG)});
  const c = emitted(TC.dce(RG).g), nT = (() => { const s = live(RG); return RG.nodes.filter(n => s.has(n.id) && n.op === 'transpose').length; })();
  $('rwK').innerHTML = [[nT, L.rwK[0]], [c.kernels, L.rwK[1]], [fB(c.bytes), L.rwK[2]]].map(a => `<div><b>${a[0]}</b>${a[1]}</div>`).join('');
  const anyRule = RULES.some(r => matches(work(RG), r).length);
  $('rwL').innerHTML = rwLog.map(l => `<li>${esc(l)}</li>`).join('') + `<li class="none">${esc(!anyRule ? L.rwDone : ms.length ? L.rwMatch(ms.length) : L.rwNone)}</li>`;
  $('rw1').disabled = !ms.length || rwBusy; $('rwA').disabled = !anyRule || rwBusy;
}
// one step: clean the previous step's dead nodes, apply, renumber
function rwStep(rule) {
  const G = work(TC.dce(RG).g), ms = matches(G, rule); if (!ms.length) return false;
  rwLog.push(applyOne(G, rule, ms[0])); const t = topo(G); RG = {nodes: t.nodes, outputs: t.outputs}; return true;
}
$('rw1').onclick = () => { safe(() => { rwStep(RULES[rwr]); rwDraw(); }); };
$('rw0').onclick = () => safe(rwReset);
$('rwA').onclick = () => {
  rwBusy = true;
  const tick = () => safe(() => {
    const r = RULES.find(r => matches(work(TC.dce(RG).g), r).length);
    if (!r) { rwBusy = false; RG = TC.dce(RG).g; rwDraw(); return; }
    rwStep(r); rwDraw();
    if (RM) tick(); else setTimeout(tick, 650);
  });
  tick();
};
['rw1', 'rwA', 'rw0'].forEach((id, i) => { $(id).textContent = ru ? ['Применить один раз', 'Запустить жадный драйвер', 'Сначала'][i] : ['Apply once', 'Run the greedy driver', 'Reset'][i]; });

/* ================= ordering ================= */
let orQ = ['cse', 'dce'];
$('orB').innerHTML = L.orB.map(p => `<button class="btn" type="button" data-p="${p}">+ ${p}</button>`).join('');
$('orB').onclick = e => { const b = e.target.closest('button'); if (b && orQ.length < 14) { orQ.push(b.dataset.p); safe(orShow); } };
$('orX').onclick = () => { orQ = []; safe(orShow); };
$('orF').onchange = () => safe(orShow);
$('orFl').textContent = L.orFl;
const OPRE = [['cse', 'dce'], ['dce', 'cse'], ['simplify', 'fold', 'cse', 'dce'], ['fold', 'simplify', 'cse', 'dce']];
seg($('orS'), L.orS, 0, i => { orQ = OPRE[i].slice(); safe(orShow); });
const sig = g => TC.toText(g, {leaves: true});
function runSeq(g0, seq, fix) {
  let g = g0, rows = [], rounds = 0;
  for (let r = 0; r < (fix ? 8 : 1); r++) {
    const before = sig(g); rounds++;
    for (const p of seq) { g = PASSF[p](g).g; rows.push([p, g]); }
    if (sig(g) === before) break;
  }
  return {g, rows, rounds};
}
function orShow() {
  const g0 = TC.compile($('orP').textContent), fix = $('orF').checked;
  $('orQ').innerHTML = orQ.length ? orQ.map(p => `<span>${p}</span>`).join('') : `<em>${L.orEmpty}</em>`;
  const best = runSeq(g0, ['fold', 'simplify', 'cse', 'dce', 'decompose', 'layout', 'dce'], true).g, bl = liveOps(best);
  if (!orQ.length) { $('orT').innerHTML = ''; $('orC').textContent = L.orBest(bl); return; }
  const r = runSeq(g0, orQ, fix), th = L.orTh;
  const row = (k, p, g) => `<tr><td class="num">${k}</td><td class="num">${p}</td><td class="n">${g.nodes.filter(n => !leaf(n.op)).length}</td><td class="n">${liveOps(g)}</td><td class="n">${emitted(g).kernels}</td></tr>`;
  $('orT').innerHTML = `<thead><tr>${th.map((h, i) => `<th${i > 1 ? ' class="n"' : ''}>${h}</th>`).join('')}</tr></thead><tbody>${row(0, ru ? 'исходный' : 'source', g0)}${r.rows.map((x, i) => row(i + 1, x[0], x[1])).join('')}</tbody>`;
  const lo = liveOps(r.g), dead = r.g.nodes.filter(n => !leaf(n.op)).length - lo;
  $('orC').textContent = L.orBest(bl) + ' ' + (lo === bl && dead === 0 ? L.orSame + (fix ? L.orRounds(r.rounds) : '.') : L.orWorse(lo - bl, dead) + (fix ? L.orRounds(r.rounds) : '.'));
}

/* ================= verification ================= */
const UNSAFE = [
  {match: (G, n, U) => n.op === 'mul' && (isC0(G, n.args[1]) || isC0(G, n.args[0])) && fullUsers(G, n, U) ? {nodes: [n.id], apply: G => mk(G, {op: 'const', value: 0, shape: []})} : null},
  {match: (G, n, U) => n.op === 'sub' && n.args[0] === n.args[1] && fullUsers(G, n, U) ? {nodes: [n.id], apply: G => mk(G, {op: 'const', value: 0, shape: []})} : null},
  {match: (G, n) => n.op === 'relu' && nd(G, n.args[0]).op === 'add' ? {nodes: [n.id], apply: G => { const [a, b] = nd(G, n.args[0]).args; const ra = mk(G, {op: 'relu', args: [a], shape: nd(G, a).shape.slice()}), rb = mk(G, {op: 'relu', args: [b], shape: nd(G, b).shape.slice()}); return mk(G, {op: 'add', args: [ra, rb], shape: n.shape.slice()}); }} : null},
  {match: (G, n, U) => { if (n.op !== 'add') return null; const l = n.args[0]; if (nd(G, l).op !== 'add' || U[l].length !== 1) return null; const [a, b] = nd(G, l).args, c = n.args[1]; if (sh(G, b) !== sh(G, c)) return null;
    return {nodes: [n.id, l], apply: G => { const bc = mk(G, {op: 'add', args: [b, c], shape: nd(G, b).shape.slice()}); return mk(G, {op: 'add', args: [a, bc], shape: n.shape.slice()}); }}; }},
  {match: (G, n) => n.op === 'softmax' ? {nodes: [n.id], apply: G => { const x = n.args[0], s = n.shape.map((d, i) => i === n.axis ? 1 : d);
    const e = mk(G, {op: 'exp', args: [x], shape: n.shape.slice()}), z = mk(G, {op: 'sum', args: [e], axis: n.axis, shape: s}); return mk(G, {op: 'div', args: [e, z], shape: n.shape.slice()}); }} : null},
];
const isC0 = (G, i) => nd(G, i).op === 'const' && nd(G, i).value === 0;
// a value may become a scalar 0 only if every user is an elementwise binary whose other operand has its full shape
function fullUsers(G, n, U) { if (G.outputs.includes(n.id) || !U[n.id].length) return false; return U[n.id].every(u => { const un = nd(G, u); if (!ELT2.includes(un.op)) return false; const o = un.args[0] === n.id ? un.args[1] : un.args[0]; return o !== n.id && sh(G, o) === sh(G, n.id); }); }
const ULOG = ['x × 0 → 0', 'x − x → 0', 'relu(a + b) → relu(a) + relu(b)', '(a + b) + c → a + (b + c)', 'softmax → exp / sum(exp)'];
const vOn = [false, false, false, false, false];
$('vfU').innerHTML = L.unsafe.map((u, i) => `<label class="un"><input type="checkbox" data-i="${i}"><span>${esc(u)}</span></label>`).join('');
$('vfU').onchange = e => { const c = e.target.closest('input'); if (c) { vOn[+c.dataset.i] = c.checked; safe(verify); } };
let vIn = 0;
seg($('vfI'), L.inputs, 0, i => { vIn = i; safe(verify); });
function unsafePass(g, which) {
  const rules = which.map(i => ({...UNSAFE[i], lhs: ULOG[i].split(' → ')[0], rhs: ULOG[i].split(' → ')[1] || ''}));
  if (!rules.length) return {g, log: []};
  return greedy(g, rules, 40);
}
function verify() {
  const g0 = TC.compile($('vfP').textContent), inp = TC.sample(g0, 11);
  if (vIn === 1) for (const k in inp) inp[k] = inp[k].map(v => v * 100);
  if (vIn === 2) inp.x[5] = NaN;
  if (vIn === 3) inp.r[70] = Infinity;
  const ref = TC.run(g0, inp);
  const seq = [
    ['fold', g => TC.fold(g)],
    ['simplify', g => { const r = TC.simplify(g), u = unsafePass(r.g, [0, 1, 2, 3].filter(i => vOn[i])); return {g: u.g, log: r.log.concat(u.log)}; }],
    ['cse', g => TC.cse(g)], ['dce', g => TC.dce(g)],
    ['decompose', g => { const u = vOn[4] ? unsafePass(g, [4]) : {g, log: []}; const r = TC.decompose(u.g); return {g: r.g, log: u.log.concat(r.log)}; }],
    ['layout', layoutPass], ['dce', g => TC.dce(g)]];
  let g = g0, first = null, worst = 'id';
  const rows = [];
  for (const [name, f] of seq) {
    g = f(g).g; const c = cmp(ref, TC.run(g, inp)), v = verdict(c);
    if ((v === 'bad' || v === 'nan') && !first) first = name;
    if (v === 'tol' && worst === 'id') worst = 'tol';
    rows.push(`<tr><td class="num">${name}</td><td class="n">${liveOps(g)}</td><td class="n">${fD(c)}</td><td class="${v === 'bad' || v === 'nan' ? 'bad' : 'ok'}">${{id: L.vId, tol: L.vTol, bad: L.vBad, nan: L.vNaN}[v]}</td></tr>`);
  }
  const th = L.vfTh;
  $('vfT').innerHTML = `<thead><tr>${th.map((h, i) => `<th${i === 1 || i === 2 ? ' class="n"' : ''}>${h}</th>`).join('')}</tr></thead><tbody>${rows.join('')}</tbody>`;
  const V = $('vfV'); V.className = 'verd ' + (first ? 'bad' : 'ok'); V.textContent = first ? L.vfBad(first) : worst === 'tol' ? L.vfTol : L.vfOk;
}

const ro = new ResizeObserver(() => { safe(hDraw); safe(cseShow); safe(dcShow); safe(rwDraw); });
['gF', 'cseF', 'dcF', 'rwF'].forEach(id => ro.observe($(id)));
safe(cseShow); safe(dcShow); safe(rwReset); safe(orShow); safe(verify);
}
