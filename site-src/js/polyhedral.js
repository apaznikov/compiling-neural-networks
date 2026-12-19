/* Chapter 7: the polyhedral view. Six two-deep loop nests, each with an iteration domain given by affine
   inequalities in N; dependences found by running the nest on a small N and recording every read and
   write (flow, anti, output; distance vectors); an affine schedule T (a 2×2 integer matrix) with optional
   tiling; legality as "every dependence still points forward"; parallel loops; Fourier–Motzkin loop
   generation for the new order, run in the browser against the original order; and a small search for
   tiling hyperplanes in the spirit of Pluto. */
{
const {$, esc, nf, seg, safe, lang, RM, bars} = window.G;
const ru = lang === 'ru';

/* ---------- kernels: domain {a_x, a_y, a_N, c} (a·x + a_N·N + c ≥ 0) and one statement ---------- */
const avg3 = (a, b, c) => (a + b + c) / 3;
const KER = [
  {id: 'matvec', v: ['i', 'k'], en: 'matmul slice', ru: 'срез умножения',
    code: 'for (i = 0; i < N; i++)\n  for (k = 0; k < N; k++)\n    C[i] += A[i][k] * B[k];      // one column of C = A·B',
    dom: [[1, 0, 0, 0], [-1, 0, 1, -1], [0, 1, 0, 0], [0, -1, 1, -1]],
    st: (i, k) => ({r: [`C[${i}]`, `A[${i}][${k}]`, `B[${k}]`], w: `C[${i}]`, f: (c, a, b) => c + a * b})},
  {id: 'stencil', v: ['i', 'j'], en: 'recorded stencil', ru: 'записанный трафарет',
    code: 'for (i = 1; i < N; i++)\n  for (j = 1; j < N - 1; j++)\n    A[i][j] = (A[i-1][j+1] + A[i][j-1]) * 0.5;',
    dom: [[1, 0, 0, -1], [-1, 0, 1, -1], [0, 1, 0, -1], [0, -1, 1, -2]],
    st: (i, j) => ({r: [`A[${i - 1}][${j + 1}]`, `A[${i}][${j - 1}]`], w: `A[${i}][${j}]`, f: (a, b) => (a + b) * 0.5})},
  {id: 'jacobi', v: ['t', 'i'], en: 'Jacobi in time', ru: 'Якоби по времени',
    code: 'for (t = 0; t < N; t++)\n  for (i = 1; i < N - 1; i++)\n    A[t+1][i] = (A[t][i-1] + A[t][i] + A[t][i+1]) / 3;',
    dom: [[1, 0, 0, 0], [-1, 0, 1, -1], [0, 1, 0, -1], [0, -1, 1, -2]],
    st: (t, i) => ({r: [`A[${t}][${i - 1}]`, `A[${t}][${i}]`, `A[${t}][${i + 1}]`], w: `A[${t + 1}][${i}]`, f: avg3})},
  {id: 'seidel', v: ['t', 'i'], en: 'Seidel in place', ru: 'Зейдель на месте',
    code: 'for (t = 0; t < N; t++)\n  for (i = 1; i < N - 1; i++)\n    A[i] = (A[i-1] + A[i] + A[i+1]) / 3;   // one array, updated in place',
    dom: [[1, 0, 0, 0], [-1, 0, 1, -1], [0, 1, 0, -1], [0, -1, 1, -2]],
    st: (t, i) => ({r: [`A[${i - 1}]`, `A[${i}]`, `A[${i + 1}]`], w: `A[${i}]`, f: avg3})},
  {id: 'trisolve', v: ['i', 'j'], en: 'triangular solve', ru: 'треугольная система',
    code: 'for (i = 0; i < N; i++)\n  for (j = 0; j <= i; j++)\n    if (j < i) x[i] -= L[i][j] * x[j];\n    else       x[i] /= L[i][i];',
    dom: [[0, 1, 0, 0], [1, -1, 0, 0], [-1, 0, 1, -1]],
    st: (i, j) => j < i ? {r: [`x[${i}]`, `L[${i}][${j}]`, `x[${j}]`], w: `x[${i}]`, f: (xi, l, xj) => xi - l * xj}
      : {r: [`x[${i}]`, `L[${i}][${i}]`], w: `x[${i}]`, f: (xi, l) => xi / (l + 2)}},
  {id: 'prefix', v: ['i', 'j'], en: '2-D prefix sum', ru: 'двумерная префиксная сумма',
    code: 'for (i = 0; i < N; i++)\n  for (j = 0; j < N; j++)\n    S[i][j] = S[i-1][j] + S[i][j-1] - S[i-1][j-1] + X[i][j];',
    dom: [[1, 0, 0, 0], [-1, 0, 1, -1], [0, 1, 0, 0], [0, -1, 1, -1]],
    st: (i, j) => ({r: [`S[${i - 1}][${j}]`, `S[${i}][${j - 1}]`, `S[${i - 1}][${j - 1}]`, `X[${i}][${j}]`], w: `S[${i}][${j}]`, f: (a, b, c, x) => a + b - c + x})},
];
const kname = k => ru ? k.ru : k.en;
const sci = d => { const [m, e] = d.toExponential(1).split('e'); return `${nf(+m, 1)}e${e}`; };

/* ---------- the domain and its points ---------- */
const inDom = (k, x, y, N) => k.dom.every(c => c[0] * x + c[1] * y + c[2] * N + c[3] >= 0);
function points(k, N) {
  const P = [];
  for (let x = -1; x <= N + 1; x++) for (let y = -1; y <= N + 1; y++) if (inDom(k, x, y, N)) P.push([x, y]);
  return P;   // lexicographic: the original order
}

/* ---------- dependences: run the nest, remember the last writer and the readers of every cell ---------- */
function deps(k, N) {
  const P = points(k, N), last = new Map(), readers = new Map(), D = [], seen = new Set();
  const add = (s, t, type, cell) => { if (s === t) return; const key = s + ',' + t + type; if (seen.has(key)) return; seen.add(key); D.push({s, t, type, cell}); };
  P.forEach((p, idx) => {
    const a = k.st(p[0], p[1]);
    for (const c of a.r) { if (last.has(c)) add(last.get(c), idx, 'flow', c); if (!readers.has(c)) readers.set(c, []); readers.get(c).push(idx); }
    const c = a.w;
    for (const r of readers.get(c) || []) add(r, idx, 'anti', c);
    if (last.has(c)) add(last.get(c), idx, 'output', c);
    last.set(c, idx); readers.set(c, []);
  });
  D.forEach(d => { d.dv = [P[d.t][0] - P[d.s][0], P[d.t][1] - P[d.s][1]]; d.arr = d.cell.replace(/\[.*/, ''); });
  return {P, D};
}

/* ---------- schedules ---------- */
const det = T => T[0][0] * T[1][1] - T[0][1] * T[1][0];
const apply = (T, p) => [T[0][0] * p[0] + T[0][1] * p[1], T[1][0] * p[0] + T[1][1] * p[1]];
const fl = (a, b) => Math.floor(a / b);
function keyOf(T, s, p) { const y = apply(T, p); return s ? [fl(y[0], s), fl(y[1], s), y[0], y[1]] : y; }
function lexCmp(a, b) { for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return a[i] - b[i]; return 0; }
/* evaluate a schedule: violated dependences, parallel levels, time steps */
function evaluate(k, N, T, s) {
  const {P, D} = deps(k, N), K = P.map(p => keyOf(T, s, p)), nl = K[0] ? K[0].length : 2;
  D.forEach(d => { d.dk = K[d.t].map((v, i) => v - K[d.s][i]); d.bad = lexCmp(K[d.t], K[d.s]) <= 0; });
  const par = [];
  for (let l = 0; l < nl; l++) par.push(D.every(d => d.dk.slice(0, l).some(v => v > 0) || d.dk[l] === 0));
  const red = K.map(kk => kk.filter((_, l) => !par[l]));
  const order = P.map((_, i) => i).sort((a, b) => lexCmp(K[a], K[b]));
  const tkeys = [...new Set(red.map(r => r.join(',')))].sort((a, b) => lexCmp(a.split(',').map(Number), b.split(',').map(Number)));
  const tix = new Map(tkeys.map((t, i) => [t, i]));
  const time = red.map(r => tix.get(r.join(',')));
  return {P, D, K, par, order, time, steps: tkeys.length, bad: D.filter(d => d.bad).length};
}

/* ---------- Fourier–Motzkin: loops that scan the transformed domain (|det T| = 1) ---------- */
const gcd = (a, b) => { a = Math.abs(a); b = Math.abs(b); while (b) [a, b] = [b, a % b]; return a; };
// a constraint in the new space: {a: [coef c1, coef c2], n, k}: a·c + n·N + k ≥ 0
function newCons(k, T) {
  const d = det(T), Ti = [[T[1][1] * d, -T[0][1] * d], [-T[1][0] * d, T[0][0] * d]];   // inverse (d = ±1)
  return k.dom.map(c => ({a: [c[0] * Ti[0][0] + c[1] * Ti[1][0], c[0] * Ti[0][1] + c[1] * Ti[1][1]], n: c[2], k: c[3]}));
}
function norm(c) { const g = [c.a[0], c.a[1], c.n, c.k].reduce(gcd, 0) || 1; return {a: [c.a[0] / g, c.a[1] / g], n: c.n / g, k: c.k / g}; }
function eliminate(cs, v) {   // project out variable v
  const lo = cs.filter(c => c.a[v] > 0), hi = cs.filter(c => c.a[v] < 0), out = cs.filter(c => c.a[v] === 0);
  for (const l of lo) for (const h of hi) {
    const m1 = -h.a[v], m2 = l.a[v];
    out.push({a: [m1 * l.a[0] + m2 * h.a[0], m1 * l.a[1] + m2 * h.a[1]], n: m1 * l.n + m2 * h.n, k: m1 * l.k + m2 * h.k});
  }
  const u = new Map(); out.map(norm).forEach(c => u.set(c.a.join() + '|' + c.n + '|' + c.k, c));
  return [...u.values()];
}
// text of an affine expression in the outer variable name `o` (coef co), N and a constant
function affText(co, o, n, kk) {
  const t = [];
  const term = (c, s) => { if (!c) return; const a = Math.abs(c), sg = c < 0 ? '-' : '+'; t.push([sg, (a === 1 ? '' : a + ' * ') + s]); };
  term(co, o); term(n, 'N');
  if (kk || !t.length) t.push([kk < 0 ? '-' : '+', String(Math.abs(kk))]);
  return t.map((p, i) => i === 0 ? (p[0] === '-' ? '-' : '') + p[1] : ` ${p[0]} ${p[1]}`).join('');
}
// bounds on variable v from constraints, given the other variable named o (index ov) or none
function bounds(cs, v, ov, o) {
  const L = [], U = [];
  for (const c of cs) {
    const a = c.a[v]; if (!a) continue;
    const co = ov === null ? 0 : c.a[ov];
    if (ov === null && c.a[1 - v]) continue;
    if (a > 0) { const e = affText(-co, o, -c.n, -c.k); L.push(a === 1 ? e : `ceild(${e}, ${a})`); }
    else { const e = affText(co, o, c.n, c.k); U.push(-a === 1 ? e : `floord(${e}, ${-a})`); }
  }
  const uq = a => [...new Set(a)];
  const mm = (f, a) => a.length === 1 ? a[0] : `${f}(${a.join(', ')})`;
  return {lo: mm('max', uq(L)), hi: mm('min', uq(U)), L: uq(L), U: uq(U)};
}
function codegen(k, T, s, lng) {
  const C = lng === 'c', d = det(T);
  if (Math.abs(d) !== 1) return null;
  const cs = newCons(k, T).map(norm);
  const outer = bounds(eliminate(cs, 1), 0, null, ''), inner = bounds(cs, 1, 0, 'c1');
  const d1 = d, Ti = [[T[1][1] * d1, -T[0][1] * d1], [-T[1][0] * d1, T[0][0] * d1]];
  const comb = (a, b) => [[a, 'c1'], [b, 'c2']].filter(p => p[0]).sort((p, q) => (p[0] < 0) - (q[0] < 0)).map((p, i) => (p[0] < 0 ? (i ? ' - ' : '-') : (i ? ' + ' : '')) + (Math.abs(p[0]) === 1 ? '' : Math.abs(p[0]) + ' * ') + p[1]).join('') || '0';
  const xi = comb(Ti[0][0], Ti[0][1]), yi = comb(Ti[1][0], Ti[1][1]);
  const lt = C ? 'int ' : 'let ';
  const loop = (v, lo, hi, ind) => `${ind}for (${lt}${v} = ${lo}; ${v} <= ${hi}; ${v}++)`;
  const body = ind => `${ind}S(${xi}, ${yi});   // ${k.v[0]} = ${xi}, ${k.v[1]} = ${yi}`;
  const fx = s => C ? s : s.replace(/\bmax\(/g, 'Math.max(').replace(/\bmin\(/g, 'Math.min(');
  if (!s) return fx([loop('c1', outer.lo, outer.hi, ''), loop('c2', inner.lo, inner.hi, '  '), body('    ')].join('\n'));
  const o2 = bounds(eliminate(cs, 0), 1, null, '');
  const mx = (a, b) => `max(${a}, ${b})`, mn = (a, b) => `min(${a}, ${b})`;
  const flat = (f, b, x) => b.length > 1 ? `${f}(${x}, ${b.join(', ')})` : (f === 'max' ? mx(x, b[0]) : mn(x, b[0]));
  const fd = e => /^-?\d+$/.test(e) ? String(Math.floor(+e / s)) : `floord(${e}, ${s})`;
  return fx([loop('t1', fd(outer.lo), fd(outer.hi), ''),
    loop('t2', fd(o2.lo), fd(o2.hi), '  '),
    loop('c1', flat('max', outer.L, `${s} * t1`), flat('min', outer.U, `${s} * t1 + ${s - 1}`), '    '),
    loop('c2', flat('max', inner.L, `${s} * t2`), flat('min', inner.U, `${s} * t2 + ${s - 1}`), '      '),
    body('        ')].join('\n'));
}

/* ---------- running: the original order against the new one ---------- */
function initVal(key) { let h = 2166136261; for (let i = 0; i < key.length; i++) h = Math.imul(h ^ key.charCodeAt(i), 16777619); return 0.25 + ((h >>> 0) % 10000) / 10000; }
function exec(k, seq) {
  const M = new Map(), get = c => M.has(c) ? M.get(c) : initVal(c);
  for (const [x, y] of seq) { const a = k.st(x, y); M.set(a.w, a.f(...a.r.map(get))); }
  return M;
}
function runCheck(k, N, T, s) {
  const P = points(k, N), ref = exec(k, P);
  const src = codegen(k, T, s, 'js');
  let seq = [], how = 'code';
  if (src) {
    const visit = [], fn = new Function('N', 'S', 'floord', 'ceild', src);
    fn(N, (i, j) => visit.push([i, j]), (a, b) => Math.floor(a / b), (a, b) => Math.ceil(a / b));
    seq = visit;
  } else { how = 'sort'; seq = P.slice().sort((a, b) => lexCmp(keyOf(T, s, a), keyOf(T, s, b))); }
  const outside = seq.filter(p => !inDom(k, p[0], p[1], N)).length;
  const got = exec(k, seq.filter(p => inDom(k, p[0], p[1], N)));
  let diff = 0, md = 0;
  for (const [c, v] of ref) { const w = got.get(c); const e = Math.abs(v - (w === undefined ? initVal(c) : w)); if (e > 0) diff++; md = Math.max(md, e); }
  return {visited: seq.length, n: P.length, outside, diff, md, cells: ref.size, how, src};
}

/* ---------- a small search for tiling hyperplanes, in the spirit of Pluto ---------- */
function pluto(k, N) {
  const {D} = deps(k, N), dv = D.map(d => d.dv);
  const cand = [];
  for (let a = -3; a <= 3; a++) for (let b = -3; b <= 3; b++) if (a || b) cand.push([a, b]);
  const score = h => Math.max(...dv.map(d => h[0] * d[0] + h[1] * d[1]));
  const valid = (h, ds) => ds.every(d => h[0] * d[0] + h[1] * d[1] >= 0);
  const pref = (h, g) => (Math.abs(h[0]) + Math.abs(h[1])) - (Math.abs(g[0]) + Math.abs(g[1])) || (Math.min(...h) < 0) - (Math.min(...g) < 0) || g[0] - h[0];
  const best = (ok) => cand.filter(ok).sort((h, g) => score(h) - score(g) || pref(h, g))[0];
  const h1 = best(h => valid(h, dv));
  if (!h1) return null;
  let h2 = best(h => valid(h, dv) && h[0] * h1[1] - h[1] * h1[0] !== 0);
  let band = true;
  if (!h2) { band = false; const rest = dv.filter(d => h1[0] * d[0] + h1[1] * d[1] === 0); h2 = best(h => rest.every(d => h[0] * d[0] + h[1] * d[1] > 0) && h[0] * h1[1] - h[1] * h1[0] !== 0); }
  if (!h2) return null;
  // Pluto prefers unimodular rows; keep only those
  const T = [h1, h2];
  return {T, band, u: [score(h1), score(h2)], par: [dv.every(d => h1[0] * d[0] + h1[1] * d[1] === 0), dv.every(d => (h1[0] * d[0] + h1[1] * d[1]) > 0 || (h2[0] * d[0] + h2[1] * d[1]) === 0)]};
}

/* ---------- strings ---------- */
/* Russian plural forms after a number: pl(n, '1 точка', '2 точки', '5 точек') picks one of the three words */
const pl = (n, one, few, many) => n % 10 === 1 && n % 100 !== 11 ? one : n % 10 >= 2 && n % 10 <= 4 && (n % 100 < 10 || n % 100 >= 20) ? few : many;
const L = ru ? {
  pres: ['исходный', 'перестановка', 'обращение внутреннего', 'скос на 1', 'скос + перестановка', 'скос на 2'],
  tiles: ['без тайлов', 'тайлы 2', 'тайлы 3', 'тайлы 4'],
  play: 'Пуск', pause: 'Пауза', step: 'Шаг', reset: 'Сначала',
  orig: 'исходные координаты', trans: 'после преобразования',
  legal: 'Допустимо: каждая зависимость по-прежнему направлена вперёд.',
  illegal: (b, n) => `НЕДОПУСТИМО: ${b} из ${n} зависимостей теперь направлены назад или в тот же момент (красные стрелки).`,
  sing: 'Матрица вырождена (det = 0), и две точки попадут в один момент. Нужна обратимая матрица.',
  big: d => `|det| = ${Math.abs(d)}, поэтому в образе области есть дыры, и генератору кода нужны шаги; isl это умеет. Порядок и проверки выше остаются верны.`,
  levels: (ls, par) => ls.map((l, i) => `${l}: ${par[i] ? 'параллельный' : 'последовательный'}`).join(' · '),
  steps: (s, n) => `${s} ${pl(s, 'шаг', 'шага', 'шагов')} на ${n} ${pl(n, 'точку', 'точки', 'точек')}, если каждый параллельный цикл выполняется за один шаг`,
  progress: (i, n) => `шаг ${i} из ${n}`,
  types: {flow: 'истинная (flow)', anti: 'антизависимость (anti)', output: 'по выходу (output)'},
  th: ['тип', 'массив', 'векторы расстояний', 'направление', 'сколько'],
  pick: p => `Точка (${p.join(', ')})`,
  pickNone: 'Нажмите на точку в панели «исходные координаты» или выберите её стрелками на клавиатуре, чтобы подсветить её зависимости.',
  reads: 'читает', writes: 'пишет', from: 'зависит от', to: 'от неё зависят',
  run: (r) => r.diff === 0 ? `Совпадает: все ${nf(r.cells)} ${pl(r.cells, 'ячейка равна', 'ячейки равны', 'ячеек равны')} исходному порядку. Посещено ${r.visited} из ${r.n} точек.` : `Отличается: ${r.diff} из ${nf(r.cells)} ячеек расходятся с исходным порядком (до ${sci(r.md)}). Посещено ${r.visited} из ${r.n} точек.`,
  sorted: 'Код с шагами не строится; точки выполнены в порядке сортировки по новому расписанию.',
  count: (n, N) => `${nf(n)} ${pl(n, 'целая точка', 'целые точки', 'целых точек')} при N = ${N}`,
  poly: p => `Число точек как функция N: ${p} (подобрано по трём значениям N и проверено на остальных)`,
  legT: ['ядро', 'перестановка', 'обращение внутр.', 'скос 1', 'тайлы 4', 'скос 1 + тайлы 4'],
  ok: 'да', no: 'нет',
  skew: ['без скоса', 'скос на 1'], skewCap: (b, n) => b ? `${b} из ${n} зависимостей ведут в более ранний тайл, поэтому тайлы нельзя выполнить по порядку.` : `Ни одна из ${n} зависимостей не ведёт в более ранний тайл.`,
  plutoTh: ['ядро', 'плоскости h₁, h₂', 'макс. h·d', 'тайлинг', 'параллельно'], apply: 'в начало главы',
  outer: 'внешний', inner: 'внутренний', none: '—', outside: 'вне области',
  gateA: {'p-swap': 'Этот трафарет — случай вопроса', 'p-par': 'Параллельность циклов префиксной суммы отвечает на'}, gateB: {'p-swap': '«Предскажите» ниже; сначала ответьте на него', 'p-par': 'вопрос «Предскажите» в разделе о параллельных циклах'}, gateShow: 'Показать всё равно', gateOff: 'Пока вы не ответили, проигрывание этого ядра выключено.',
  gateCol: 'Столбец «параллельно» отвечает на', gateColB: 'вопрос «Предскажите» рядом',
} : {
  pres: ['original', 'interchange', 'reverse inner', 'skew by 1', 'skew + interchange', 'skew by 2'],
  tiles: ['no tiles', 'tiles of 2', 'tiles of 3', 'tiles of 4'],
  play: 'Play', pause: 'Pause', step: 'Step', reset: 'Reset',
  orig: 'original coordinates', trans: 'after the transformation',
  legal: 'Legal: every dependence still points forward.',
  illegal: (b, n) => `ILLEGAL: ${b} of ${n} dependences now point backwards or to the same moment (red arrows).`,
  sing: 'The matrix is singular (det = 0), so two points would map to the same moment. It must be invertible.',
  big: d => `|det| = ${Math.abs(d)}, so the image of the domain has holes, and a code generator needs strides, which isl supports. The order and the checks above still hold.`,
  levels: (ls, par) => ls.map((l, i) => `${l}: ${par[i] ? 'parallel' : 'sequential'}`).join(' · '),
  steps: (s, n) => `${s} steps for ${n} points when each parallel loop takes one step`,
  progress: (i, n) => `step ${i} of ${n}`,
  types: {flow: 'flow (true)', anti: 'anti', output: 'output'},
  th: ['type', 'array', 'distance vectors', 'direction', 'count'],
  pick: p => `Point (${p.join(', ')})`,
  pickNone: 'Click a point in the "original coordinates" panel, or move to it with the arrow keys, to highlight its dependences.',
  reads: 'reads', writes: 'writes', from: 'depends on', to: 'needed by',
  run: (r) => r.diff === 0 ? `Equal: all ${nf(r.cells)} cells match the original order. ${r.visited} of ${r.n} points visited.` : `Different: ${r.diff} of ${nf(r.cells)} cells differ from the original order (by up to ${sci(r.md)}). ${r.visited} of ${r.n} points visited.`,
  sorted: 'No loop code without strides; the points ran in the order of the new schedule, sorted.',
  count: (n, N) => `${nf(n)} integer points at N = ${N}`,
  poly: p => `Points as a function of N: ${p} (fitted through three values of N and checked against the others)`,
  legT: ['kernel', 'interchange', 'reverse inner', 'skew 1', 'tiles of 4', 'skew 1 + tiles of 4'],
  ok: 'yes', no: 'no',
  skew: ['no skew', 'skew by 1'], skewCap: (b, n) => b ? `${b} of ${n} dependences lead into an earlier tile, so the tiles cannot run one after another.` : `None of the ${n} dependences leads into an earlier tile.`,
  plutoTh: ['kernel', 'hyperplanes h₁, h₂', 'max h·d', 'tileable', 'parallel'], apply: 'show at top',
  outer: 'outer', inner: 'inner', none: '—', outside: 'outside the domain',
  gateA: {'p-swap': 'This stencil is the case of', 'p-par': 'Which loops of the prefix sum are parallel answers'}, gateB: {'p-swap': 'the Predict below; answer it first', 'p-par': 'the Predict in the section on parallel loops'}, gateShow: 'Show anyway', gateOff: 'Until you answer, playback of this kernel is off.',
  gateCol: 'The "parallel" column answers', gateColB: 'the Predict beside it',
};
const PRES = [[[1, 0], [0, 1]], [[0, 1], [1, 0]], [[1, 0], [0, -1]], [[1, 0], [1, 1]], [[1, 1], [1, 0]], [[1, 0], [2, 1]]];

/* ---------- drawing an iteration space: original on the left, transformed on the right ---------- */
// the notebook design (the preview's <html data-style="notebook">): points are outlined rings on the card,
// filled only when done or running; mono panel titles; thin dashed tile lines
const NB = () => document.documentElement.dataset.style === 'notebook';
function drawSpace(svg, o) {
  const {k, N, T, s, ev, done, cur, pick} = o, nb = NB();
  // two panels side by side when each gets at least ~230 px; a dense figure (o.stack) stacks them below 900 px
  const W = svg.parentElement.clientWidth, stack = (W < 470 || o.stack && W < 900) && o.both !== false, both = o.both !== false;
  const pw = both ? (stack ? W : (W - 24) / 2) : W, ph = Math.min(stack ? W * 0.9 : pw, o.maxH || 420);
  const H = both && stack ? ph * 2 + 30 : ph;
  const panels = [{map: p => p, ox: 0, oy: 0, lab: L.orig, ax: k.v}];
  if (both) panels.push({map: p => apply(T, p), ox: stack ? 0 : pw + 24, oy: stack ? ph + 30 : 0, lab: L.trans, ax: ['c1', 'c2']});
  let out = `<defs>${['mut', 'r', 'b'].map(c => `<marker id="ah-${svg.id}-${c}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M0,0L10,5L0,10z" fill="var(--${c})"/></marker>`).join('')}</defs>`;
  const P = ev.P;
  panels.forEach((pn, pi) => {
    const Q = P.map(pn.map), xs = Q.map(q => q[0]), ys = Q.map(q => q[1]);
    const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    // in the transformed panel each axis gets its own scale, at most 2.5 times the other: a skewed domain, twice
    // as tall as it is wide, would otherwise shrink to a thin strip of tiny points; the sign of every arrow
    // component, and so legality, reads the same. Original coordinates keep one scale, so shapes stay true.
    const pad = 30, fx = (pw - pad - 14) / Math.max(1, x1 - x0), fy = (ph - pad - 34) / Math.max(1, y1 - y0), asp = pi === 1 ? 2.5 : 1;
    const sx = Math.min(fx, fy * asp), sy = Math.min(fy, fx * asp), sc = Math.min(sx, sy);
    const X = x => pn.ox + pad + (x - x0) * sx, Y = y => pn.oy + ph - pad - (y - y0) * sy;
    const r = Math.max(3, Math.min(9, sc * 0.28));
    out += nb ? `<text x="${pn.ox + 2}" y="${pn.oy + 15}" class="lb" style="font:500 13px var(--mono);fill:var(--mut)">${esc(pn.lab)}</text>`
      : `<text x="${pn.ox + 2}" y="${pn.oy + 16}" class="lb" font-weight="600">${esc(pn.lab)}</text>`;
    out += `<text class="ax lb" x="${X((x0 + x1) / 2)}" y="${pn.oy + ph - 5}" text-anchor="middle">${pn.ax[0]} →</text>`;
    out += `<text class="ax" x="${pn.ox + 14}" y="${Y((y0 + y1) / 2)}" text-anchor="middle" transform="rotate(-90 ${pn.ox + 14} ${Y((y0 + y1) / 2)})">${pn.ax[1]} →</text>`;
    if (pi === 1 && s) {
      // tile boundaries stop short of the panel title and the axis names; --mut at half strength stays visible in the dark theme
      const gl = Math.max(pn.ox + 22, X(x0 - 0.5)), gr = Math.min(pn.ox + pw, X(x1 + 0.5)), gt = Math.max(pn.oy + 24, Y(y1 + 0.5)), gb = Math.min(pn.oy + ph - 18, Y(y0 - 0.5));
      const tl = nb ? `stroke="var(--edge)" stroke-opacity=".6" stroke-width="1" stroke-dasharray="4 3"` : `stroke="var(--mut)" stroke-opacity=".45" stroke-width="2"`;
      for (let g = Math.ceil(x0 / s) * s; g <= x1 + 0.5; g += s) if (X(g - 0.5) >= gl) out += `<line x1="${X(g - 0.5)}" x2="${X(g - 0.5)}" y1="${gt}" y2="${gb}" ${tl}/>`;
      for (let g = Math.ceil(y0 / s) * s; g <= y1 + 0.5; g += s) if (Y(g - 0.5) <= gb && Y(g - 0.5) >= gt) out += `<line y1="${Y(g - 0.5)}" y2="${Y(g - 0.5)}" x1="${gl}" x2="${gr}" ${tl}/>`;
    }
    // arrows: one per pair of points
    const pairs = new Map();
    ev.D.forEach(d => { const key = d.s + ',' + d.t; const e = pairs.get(key); pairs.set(key, {d, bad: (e && e.bad) || d.bad}); });
    const hot = pick !== null && pick !== undefined;
    const lines = [], badLines = [];
    for (const {d, bad} of pairs.values()) {
      if (hot && d.s !== pick && d.t !== pick) continue;
      const a = Q[d.s], b = Q[d.t], dx = X(b[0]) - X(a[0]), dy = Y(b[1]) - Y(a[1]), len = Math.hypot(dx, dy) || 1;
      const sh = r + 1;
      const seg = `<line x1="${X(a[0]) + dx / len * sh}" y1="${Y(a[1]) + dy / len * sh}" x2="${X(b[0]) - dx / len * sh}" y2="${Y(b[1]) - dy / len * sh}" stroke="var(--${bad ? 'r' : hot ? 'b' : 'mut'})" stroke-width="${bad ? (nb ? 2 : 2.5) : 1.5}" marker-end="url(#ah-${svg.id}-${bad ? 'r' : hot ? 'b' : 'mut'})"${bad || hot ? '' : ' opacity=".7"'}/>`;
      (bad ? badLines : lines).push(seg);
    }
    out += lines.join('') + badLines.join('');
    P.forEach((p, i) => {
      const q = Q[i], tl = s ? (fl(apply(T, p)[0], s) + fl(apply(T, p)[1], s)) & 1 : 0;
      let fill = tl ? 'var(--off)' : 'var(--s2)';
      if (done && done[i] === 2) fill = 'var(--b)';
      if (done && done[i] === 1) fill = 'var(--y)';
      const sel = i === pick;
      if (nb) {
        // notebook: a ring in the edge colour on the card (or on the darker cell of alternate tiles); done and running
        // points are filled in their colour; the picked point is a wider ink ring
        const st = done && done[i] === 2 ? 'var(--b)' : done && done[i] === 1 ? 'var(--y)' : sel ? 'var(--ink)' : 'var(--edge)';
        const fc = done && done[i] ? st : tl ? 'var(--off)' : 'var(--card)';
        out += `<circle cx="${X(q[0])}" cy="${Y(q[1])}" r="${sel ? r + 2 : r}" fill="${fc}" stroke="${st}" stroke-width="${sel ? 2.5 : 1.5}" data-i="${i}"${pi === 0 && o.onPick ? ' style="cursor:pointer"' : ''}/>`;
        return;
      }
      // the picked point: a thick ink ring (red stays reserved for violated dependences)
      out += `<circle cx="${X(q[0])}" cy="${Y(q[1])}" r="${sel ? r + 3 : r}" fill="${fill}" stroke="var(--ink)" stroke-width="${sel ? 4 : 1.5}" data-i="${i}"${pi === 0 && o.onPick ? ' style="cursor:pointer"' : ''}/>`;
    });
  });
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`); svg.style.height = H + 'px'; svg.parentElement.style.minHeight = H + 'px';
  svg.innerHTML = out;
  if (o.onPick) svg.onclick = e => { const c = e.target.closest('circle'); o.onPick(c ? +c.dataset.i : null); };
  // from the keyboard: the arrow keys walk the points in order, Escape lets go
  if (o.onPick) { svg.tabIndex = 0; svg.onkeydown = e => {
    const d = {ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1}[e.key];
    if (d) { e.preventDefault(); o.onPick(((o.pick ?? (d > 0 ? -1 : 0)) + d + P.length) % P.length); }
    else if (e.key === 'Escape' && o.pick !== null && o.pick !== undefined) o.onPick(o.pick);
  }; }
}

/* ---------- gates ----------
   Two Predicts are answered by states of the hero: the recorded stencil under any new order (p-swap, "may these
   loops be swapped?") and the parallel/sequential line of the 2-D prefix sum (p-par). Until the Predict has an
   answer (common.js fires 'predicted') or the reader opens it, the hero shows the stencil in its original
   coordinates only, hides the prefix sum's loop line and step count, and the Pluto table hides its "parallel"
   column. */
const GATED = {stencil: 'p-swap', prefix: 'p-par'};
const opened = new Set(Object.values(GATED).filter(id => !document.getElementById(id) || window.G.answered(id)));
const gateOf = k => { const id = GATED[k.id]; return id && !opened.has(id) ? id : null; };
function openGate(id) { if (opened.has(id)) return; opened.add(id); safe(hero); safe(plutoTable); }
document.addEventListener('predicted', e => { if (Object.values(GATED).includes(e.detail)) openGate(e.detail); });
document.addEventListener('click', e => { const b = e.target.closest('[data-open-gate]'); if (b) openGate(b.dataset.openGate); });
const gateHTML = (id, a, b, more) => `<span class="gated"><span>${esc(a)} <a href="#${id}">${esc(b)}</a>.${more ? ' ' + esc(more) : ''}</span> <button class="btn sm" type="button" data-open-gate="${id}">${esc(L.gateShow)}</button></span>`;
const I2 = [[1, 0], [0, 1]];

/* ---------- hero ---------- */
let ki = 0, N = 8, T = [[1, 0], [0, 1]], tile = 0, ev = null, done = null, step = 0, playing = false, pick = null, tm = 0;
const tin = [['t00', 0, 0], ['t01', 0, 1], ['t10', 1, 0], ['t11', 1, 1]];
seg($('kS'), KER.map(kname), ki, i => { ki = i; pick = null; hero(); });
seg($('pS'), L.pres, 0, i => { T = PRES[i].map(r => r.slice()); syncT(); hero(); });
seg($('tS'), L.tiles, 0, i => { tile = i ? i + 1 : 0; hero(); });
function syncT() { tin.forEach(([id, r, c]) => { $(id).value = T[r][c]; }); }
tin.forEach(([id, r, c]) => $(id).addEventListener('input', () => { const v = parseInt($(id).value, 10); if (Number.isInteger(v) && Math.abs(v) <= 9) { T[r][c] = v; hero(); } }));
$('nS').oninput = () => { N = +$('nS').value; $('nL').textContent = `N = ${N}`; pick = null; hero(); };
$('nL').textContent = `N = ${N}`;
function hero() {
  const k = KER[ki], g = gateOf(k);
  $('kc').textContent = k.code;
  const d = det(T), st = $('vd');
  $('pl').disabled = $('st').disabled = !!g;
  if (g === 'p-swap') {
    // the stencil in its original coordinates: its arrows, but no new order and no verdict
    ev = evaluate(k, N, I2, 0); resetAnim(false);
    st.className = 'vd'; st.innerHTML = gateHTML(g, L.gateA[g], L.gateB[g], L.gateOff);
    draw(); pickInfo(); safe(codeSec); return;
  }
  if (d === 0) { st.className = 'vd bad'; st.textContent = L.sing; ev = null; return; }
  ev = evaluate(k, N, T, tile);
  resetAnim(false);
  st.className = 'vd ' + (ev.bad ? 'bad' : 'good');
  const lv = tile ? ['t1', 't2', 'c1', 'c2'] : ['c1', 'c2'];
  const loops = g ? gateHTML(g, L.gateA[g], L.gateB[g], L.gateOff) : esc(L.levels(lv, ev.par)) + (ev.bad ? '' : '<br>' + esc(L.steps(ev.steps, ev.P.length)));
  st.innerHTML = `<b>${esc(ev.bad ? L.illegal(ev.bad, ev.D.length) : L.legal)}</b><br>${loops}${Math.abs(d) > 1 ? '<br>' + esc(L.big(d)) : ''}`;
  draw();
  pickInfo();
  safe(codeSec);
}
function draw() { if (!ev) return; const sw = gateOf(KER[ki]) === 'p-swap'; drawSpace($('hG'), {k: KER[ki], N, T: sw ? I2 : T, s: sw ? 0 : tile, ev, done, pick, both: !sw, onPick: i => { pick = pick === i ? null : i; draw(); pickInfo(); }}); }
function pickInfo() {
  const el = $('pk'); if (!ev) return;
  if (pick === null) { el.textContent = L.pickNone; return; }
  const p = ev.P[pick], a = KER[ki].st(p[0], p[1]);
  const inn = ev.D.filter(d => d.t === pick), outD = ev.D.filter(d => d.s === pick);
  const f = d => `${d.type} ${d.cell} (${d.dv.join(', ')})`;
  el.innerHTML = `<b>${esc(L.pick(p))}</b>: ${L.reads} <code>${esc(a.r.join(', '))}</code>, ${L.writes} <code>${esc(a.w)}</code><br>${L.from}: ${inn.length ? esc(inn.map(d => `${f(d)} ← (${ev.P[d.s].join(', ')})`).join('; ')) : '—'}<br>${L.to}: ${outD.length ? esc(outD.map(d => `${f(d)} → (${ev.P[d.t].join(', ')})`).join('; ')) : '—'}`;
}
function resetAnim(redraw = true) { playing = false; clearTimeout(tm); step = 0; done = null; $('pl').textContent = L.play; $('ap').textContent = ev && !gateOf(KER[ki]) ? L.progress(0, ev.steps) : ''; if (redraw) draw(); }
function stepOnce() {
  if (!ev || gateOf(KER[ki])) return false;
  if (step >= ev.steps) return false;
  done = ev.time.map(t => t < step ? 2 : t === step ? 1 : 0);
  step++; $('ap').textContent = L.progress(step, ev.steps); draw();
  return step < ev.steps;
}
$('pl').onclick = () => {
  if (!ev) return;
  if (playing) { playing = false; clearTimeout(tm); $('pl').textContent = L.play; return; }
  if (step >= ev.steps) resetAnim(false);
  if (RM) { while (stepOnce()); return; }
  playing = true; $('pl').textContent = L.pause;
  const go = () => { if (!playing) return; if (stepOnce()) tm = setTimeout(go, Math.max(60, 2400 / ev.steps)); else { playing = false; $('pl').textContent = L.play; } };
  go();
};
$('st').onclick = () => { playing = false; clearTimeout(tm); $('pl').textContent = L.play; if (ev && step >= ev.steps) resetAnim(false); stepOnce(); };
$('rs').onclick = () => resetAnim();
$('st').textContent = L.step; $('rs').textContent = L.reset;
new ResizeObserver(() => safe(draw)).observe($('hF'));
syncT();

/* ---------- domains as inequalities, and the number of points ---------- */
let dk = 4;
seg($('dS'), KER.map(kname), dk, i => { dk = i; safe(domain); });
$('dN').oninput = () => safe(domain);
function ineq(c, v) {
  const t = [];
  [[c[0], v[0]], [c[1], v[1]], [c[2], 'N']].forEach(([a, s]) => { if (a) t.push((a < 0 ? '− ' : t.length ? '+ ' : '') + (Math.abs(a) === 1 ? '' : Math.abs(a)) + s); });
  if (c[3]) t.push((c[3] < 0 ? '− ' : '+ ') + Math.abs(c[3]));
  return t.join(' ') + ' ≥ 0';
}
function domain() {
  const k = KER[dk], n = +$('dN').value, cnt = m => points(k, m).length;
  $('dNL').textContent = `N = ${n}`;
  $('dI').innerHTML = k.dom.map(c => `<div>${esc(ineq(c, k.v))}</div>`).join('');
  const rows = k.dom.map(c => `<tr>${c.slice(0, 3).map(x => `<td class="n">${x}</td>`).join('')}<td class="n">${c[3]}</td></tr>`).join('');
  $('dM').innerHTML = `<thead><tr><th class="n">${k.v[0]}</th><th class="n">${k.v[1]}</th><th class="n">N</th><th class="n">1</th></tr></thead><tbody>${rows}</tbody>`;
  // fit a quadratic through N = 4, 5, 6 and check 7..12
  const f = [4, 5, 6].map(cnt), a2 = (f[2] - 2 * f[1] + f[0]) / 2, a1 = f[1] - f[0] - a2 * 9, a0 = f[0] - a2 * 16 - a1 * 4;
  const okFit = [7, 8, 9, 10, 11, 12].every(m => a2 * m * m + a1 * m + a0 === cnt(m));
  const term = (a, s) => { const h = !Number.isInteger(a), m = Math.abs(h ? a * 2 : a), c = (m === 1 && s ? '' : String(m)) + s; return h ? c + '/2' : c; };
  const terms = []; [[a2, 'N²'], [a1, 'N'], [a0, '']].forEach(([a, s]) => { if (!a) return; terms.push((a < 0 ? '− ' : terms.length ? '+ ' : '') + term(a, s)); });
  $('dC').textContent = L.count(cnt(n), n) + '. ' + (okFit ? L.poly(terms.join(' ')) : '');
  drawSpace($('dG'), {k, N: n, T: [[1, 0], [0, 1]], s: 0, ev: {P: points(k, n), D: []}, both: false, maxH: 300});
}
new ResizeObserver(() => safe(domain)).observe($('dF'));

/* ---------- dependences of one kernel, grouped ---------- */
let pk = 3;
seg($('qS'), KER.map(kname), pk, i => { pk = i; safe(depTable); });
function depTable() {
  const k = KER[pk], {D} = deps(k, 8), g = new Map();
  D.forEach(d => { const key = d.type + '|' + d.arr; if (!g.has(key)) g.set(key, {type: d.type, arr: d.arr, dv: new Set(), n: 0}); const e = g.get(key); e.dv.add(d.dv.join(',')); e.n++; });
  const dir = vs => { const s = [0, 1].map(i => { const xs = vs.map(v => v[i]); return xs.every(x => x > 0) ? '<' : xs.every(x => x === 0) ? '=' : xs.every(x => x < 0) ? '>' : xs.every(x => x >= 0) ? '≤' : xs.every(x => x <= 0) ? '≥' : '*'; }); return `(${s.join(', ')})`; };
  $('qT').innerHTML = `<thead><tr>${L.th.map((h, i) => `<th${i === 4 ? ' class="n"' : ''}>${h}</th>`).join('')}</tr></thead><tbody>` + [...g.values()].map(e => {
    const vs = [...e.dv].map(s => s.split(',').map(Number)).sort((a, b) => lexCmp(a, b));
    const txt = vs.length <= 4 ? vs.map(v => `(${v.join(', ')})`).join(' ') : `(${vs[0].join(', ')}) … (${vs[vs.length - 1].join(', ')}), ${vs.length}`;
    return `<tr><td data-l="${L.th[0]}">${L.types[e.type]}</td><td data-l="${L.th[1]}"><code>${e.arr}</code></td><td data-l="${L.th[2]}" class="mono">${txt}</td><td data-l="${L.th[3]}" class="mono">${dir(vs)}</td><td class="n" data-l="${L.th[4]}">${e.n}</td></tr>`;
  }).join('') + '</tbody>';
  $('qC').textContent = KER[pk].code;
}

/* ---------- legality across kernels and transformations ---------- */
function legality() {
  const TR = [[[[0, 1], [1, 0]], 0], [[[1, 0], [0, -1]], 0], [[[1, 0], [1, 1]], 0], [[[1, 0], [0, 1]], 4], [[[1, 0], [1, 1]], 4]];
  $('gT').innerHTML = `<thead><tr>${L.legT.map(h => `<th>${h}</th>`).join('')}</tr></thead><tbody>` + KER.map(k => `<tr><td data-l="${L.legT[0]}">${esc(kname(k))}</td>` + TR.map(([t, s], j) => {
    const e = evaluate(k, 8, t, s);
    return `<td data-l="${L.legT[j + 1]}">${e.bad ? `<span class="nok">✗ ${e.bad}</span>` : `<span class="yok">✓</span>`}</td>`;
  }).join('') + '</tr>').join('') + '</tbody>';
}

/* ---------- tiling the Jacobi stencil, with and without skew ---------- */
let sk = 0;
seg($('kS2'), L.skew, 0, i => { sk = i; safe(skewW); });
function skewW() {
  const k = KER[2], t = sk ? [[1, 0], [1, 1]] : [[1, 0], [0, 1]], e = evaluate(k, 10, t, 4);
  drawSpace($('sG'), {k, N: 10, T: t, s: 4, ev: e, maxH: 380, stack: true});
  $('sC').textContent = L.skewCap(e.bad, e.D.length);
}
new ResizeObserver(() => safe(skewW)).observe($('sF'));

/* ---------- the Pluto-style search ---------- */
function plutoTable() {
  const open = opened.has('p-par'), sc = $('uT').closest('.scroll');
  let note = $('uGate');
  if (open && note) note.remove();
  if (!open && !note) { note = document.createElement('p'); note.id = 'uGate'; note.innerHTML = gateHTML('p-par', L.gateCol, L.gateColB); (sc || $('uT')).before(note); }
  $('uT').innerHTML = `<thead><tr>${L.plutoTh.map(h => `<th>${h}</th>`).join('')}<th></th></tr></thead><tbody>` + KER.map((k, i) => {
    const r = pluto(k, 8);
    if (!r) return `<tr><td>${esc(kname(k))}</td><td colspan="5">—</td></tr>`;
    const par = !open ? '?' : [r.par[0] ? L.outer : '', r.par[1] ? L.inner : ''].filter(Boolean).join(', ') || L.none;
    return `<tr><td data-l="${L.plutoTh[0]}">${esc(kname(k))}</td><td data-l="${L.plutoTh[1]}" class="mono">(${r.T[0].join(',').replace(/-/g, '−')}) (${r.T[1].join(',').replace(/-/g, '−')})</td><td data-l="${L.plutoTh[2]}" class="mono">${r.u.join(', ')}</td><td data-l="${L.plutoTh[3]}">${r.band ? L.ok : L.no}</td><td data-l="${L.plutoTh[4]}">${par}</td><td><button class="btn" type="button" data-k="${i}">${L.apply}</button></td></tr>`;
  }).join('') + '</tbody>';
}
$('uT').onclick = e => {
  const b = e.target.closest('[data-k]'); if (!b) return;
  const i = +b.dataset.k, r = pluto(KER[i], 8);
  ki = i; T = r.T.map(x => x.slice()); syncT(); tile = r.band ? 4 : 0;
  seg($('kS'), KER.map(kname), ki, j => { ki = j; pick = null; hero(); });
  seg($('tS'), L.tiles, tile ? 3 : 0, j => { tile = j ? j + 1 : 0; hero(); });
  hero(); $('hero-top').scrollIntoView({behavior: RM ? 'auto' : 'smooth'});
};

/* ---------- generated loops for the hero's schedule, run against the original order ---------- */
function codeSec() {
  const k = KER[ki];
  if (gateOf(k) === 'p-swap') { $('gC').textContent = ''; $('gR').className = 'vd'; $('gR').innerHTML = gateHTML('p-swap', L.gateA['p-swap'], L.gateB['p-swap']); return; }
  const d = det(T);
  if (!d) { $('gC').textContent = ''; $('gR').textContent = L.sing; return; }
  const c = codegen(k, T, tile, 'c');
  $('gC').textContent = c ? `// ${kname(k)}; T = [[${T[0].join(', ')}], [${T[1].join(', ')}]]${tile ? `, tiles of ${tile}` : ''}\n` + c : '// ' + L.big(d);
  const r = runCheck(k, N, T, tile);
  $('gR').innerHTML = `<b>${esc(L.run(r))}</b>${r.how === 'sort' ? ' ' + esc(L.sorted) : ''}${r.outside ? ` ⚠ ${r.outside} ${esc(L.outside)}` : ''}`;
  $('gR').className = 'vd ' + (r.diff ? 'bad' : 'good');
}

/* ---------- recorded: the stencil in C (programs/07-polyhedral/skew.c) ---------- */
function recorded() {
  const rows = window.G.rec('07-polyhedral_skew', 'orders');
  if (!rows) { $('rB').innerHTML = `<p class="m">${ru ? 'Запись не найдена.' : 'The record is missing.'}</p>`; ['r1', 'r2', 'r3', 'r4', 'r5'].forEach(id => { $(id).textContent = '?'; }); return; }
  const g = (o, p) => rows.find(r => r.order === o && (p === undefined || r.param === p));
  const o = g('original'), ic = g('interchanged'), sw = g('skewed_interch'), best = rows.filter(r => r.order === 'skewed_tiled').reduce((a, b) => b.ms < a.ms ? b : a);
  $('r1').textContent = nf(ic.max_abs_diff, 2); $('r2').textContent = nf(ic.bit_identical * 100, 1);
  $('r3').textContent = nf(sw.ms / o.ms, 1); $('r4').textContent = best.param.replace('B=', 'B = '); $('r5').textContent = nf(o.ms / best.ms, 1);
  const fast = Math.min(...rows.map(r => r.ms));
  bars($('rB'), rows.map(r => ({label: esc(r.order + (r.param !== '-' ? ' ' + r.param : '')), value: r.ms, text: nf(r.ms, 2) + (r.legal === 'no' ? ' ✗' : ''), cls: r.legal === 'no' ? '' : r.ms === fast ? 'lo' : 'md'})));
}

/* predict: the stencil's distances */
function predictSpan() { const e = evaluate(KER[1], 8, [[0, 1], [1, 0]], 0); $('pB').textContent = ru ? `${e.bad} из ${e.D.length}` : `${e.bad} of the ${e.D.length}`; }

safe(hero); safe(domain); safe(depTable); safe(legality); safe(skewW); safe(plutoTable); safe(recorded); safe(predictSpan);
}
