/* Exercises page: problems for every chapter, checked on the page, and the predictions the reader
   made in the chapters. The problem texts, hints and worked answers are in the page; this file
   holds what checks them: answers computed from formulas, from the toy compiler (window.TC) or
   from the recorded runs (window.REC), never typed. Progress is kept in this browser as cnn.ex.<id>;
   predictions are read from cnn.pred.<id>, where common.js stores them.

   A problem is a .xp element with data-k="num" (inputs with data-f), "mc" (.opts buttons with
   data-o; data-right on the .xp unless the definition computes it) or "tc" (a textarea checked
   by compiling it with the toy compiler). Elements with data-v="<id>.<key>" are filled with
   values the definition computes, including every answer field. */
{
const {$, esc, nf, safe, rec, store, lang} = G;
const TC = window.TC;
const RU = lang === 'ru';
const S = RU ? {
  check: 'Проверить', num: 'Введите число в каждое поле.', pick: 'Выберите ответ.', level: n => `уровень ${n} из 3`,
  solved: 'решено', ofAll: 'задач решено', chDone: 'глав пройдено целиком', predMade: 'прогнозов сделано', predRight: 'прогнозов верных',
  bench: k => `Упражнения на стенде главы 16: решено ${k} из 4.`,
  forget: 'Забыть мои ответы', forgot: 'Решения и прогнозы в этом браузере удалены.',
  fieldOk: 'верно', fieldNo: v => `ожидалось ${v}`, tol: p => `(допуск ±${p} %)`,
  parse: (l, m) => `Программа не компилируется: ${esc(m)}`,
  noRec: 'Записи в этой сборке нет, поэтому задача не проверяется.',
  ov: 'Обзор', you: 'ваш ответ', right: 'верный', none: 'ещё нет', open: 'к вопросу',
  predSum: (m, r, n) => `Сделано прогнозов: ${m} из ${n}, верных: ${r}.`,
  predNone: 'В этом браузере пока нет прогнозов. Они появятся здесь, когда вы ответите на блок «Предскажите» в любой главе.',
  chap: 'Глава', q: 'Вопрос',
} : {
  check: 'Check', num: 'Enter a number in every field.', pick: 'Choose an answer.', level: n => `level ${n} of 3`,
  solved: 'solved', ofAll: 'problems solved', chDone: 'chapters complete', predMade: 'predictions made', predRight: 'predictions right',
  bench: k => `Bench exercises of chapter 16: ${k} of 4 solved.`,
  forget: 'Forget my answers', forgot: 'Solutions and predictions in this browser removed.',
  fieldOk: 'right', fieldNo: v => `expected ${v}`, tol: p => `(within ±${p} %)`,
  parse: (l, m) => `The program does not compile: ${esc(m)}`,
  noRec: 'This build has no such record, so the problem cannot be checked.',
  ov: 'Overview', you: 'your answer', right: 'right', none: 'not yet', open: 'to the question',
  predSum: (m, r, n) => `Predictions made: ${m} of ${n}, right: ${r}.`,
  predNone: 'No predictions in this browser yet. They appear here once you answer a Predict block in any chapter.',
  chap: 'Chapter', q: 'Question',
};
const T = (en, ru) => RU ? ru : en;

/* ---------- helpers ---------- */
const num = el => { const v = parseFloat(String(el.value).replace(/[\s  ]/g, '').replace(',', '.')); return Number.isFinite(v) ? v : null; };
const near = (a, b, tol) => a !== null && (tol ? Math.abs(a - b) <= Math.abs(b) * tol + 1e-12 : Math.abs(a - b) < 1e-9);
const LEAF = new Set(['input', 'param', 'const']);
const ops = g => g.nodes.filter(n => !LEAF.has(n.op)).length;
const tidy = g => TC.decompose(TC.dce(g).g).g;           // the graph fusion sees
const full = g => { const st = TC.pipeline(g); return st[st.length - 1].g; };
const shape = s => `[${s.join(', ')}]`;
const recT = (r, t) => rec(r, t);
const fmtN = (v, d) => nf(v, d);
const tagRec = () => `<span class="tag rec">${G.t('recorded')}</span>`;

/* ---------- the problems ---------- */
const MiB = 1 << 20;
const X = {
/* 1. demands */
'demands-1': {a: () => { const M = 64, K = 1024, N = 4096, f = 2 * M * K * N, b = 4 * (M * K + K * N + M * N); return {f: f / 1e9, i: f / b, b: b / 1e6}; }, tol: {f: .02, i: .02}, d: {f: 3, i: 1, b: 2}},
'demands-2': {a: () => { const I = X['demands-1'].a().i; return {r: 100e12 / 2e12, a: Math.min(100, I * 2)}; }, tol: {r: .02, a: .02}, d: {r: 0, a: 1}},
'demands-3': {a: () => { const d = 4096; let T = 1; while (T * d / (2 * T + d) < 300) T++; return {t: T, i1: (T - 1) * d / (2 * (T - 1) + d), i2: T * d / (2 * T + d)}; }, tol: {t: 0}, d: {t: 0, i1: 1, i2: 1}},
'demands-4': {tc: g => { const c = TC.cost(tidy(g)), I = c.flops / c.bytes; return {ok: I >= 16, msg: T(`Intensity by TC.cost, one kernel per operation: ${nf(c.flops)} FLOPs over ${nf(c.bytes)} bytes = ${nf(I, 2)} FLOP/byte (needed: at least 16).`, `Интенсивность по TC.cost, одно ядро на операцию: ${nf(c.flops)} флопов на ${nf(c.bytes)} байт = ${nf(I, 2)} флоп/байт (нужно не меньше 16).`)}; }},
/* 2. capture */
'capture-3': {a: () => { const r = recT('gpu_recompiles', 'calls'); if (!r) return null; const c = s => r.filter(x => x.setting === s && x.recompiled === 1).length; return {d: c('default'), s: c('static'), m: c('mark_dynamic')}; }, tol: {d: 0, s: 0}, d: {d: 0, s: 0, m: 0}},
/* 3. toyc */
'toyc-1': {a: () => { const g = TC.compile('input a[64, 1]\ninput b[256]\ny = a + b\noutput y'), s = g.nodes[g.outputs[0]].shape; return {r: s[0], c: s[1]}; }, tol: {r: 0, c: 0}},
'toyc-2': {a: () => ({n: ops(TC.compile('input x[64, 128]\nparam W[128, 256]\nparam b[256]\ny = sigmoid(x @ W + b) + tanh(x @ W + b)\noutput y'))}), tol: {n: 0}},
'toyc-3': {a: () => { try { TC.compile('input x[64, 128]\nparam W[128, 256]\nparam b[64]\nh = relu(x @ W)\ny = h + b\noutput y'); return null; } catch (e) { return {l: e.line, m: esc(e.message.replace(/^line \d+: /, ''))}; } }, tol: {l: 0}},
'toyc-4': {tc: g => {
  const o = g.nodes[g.outputs[0]], red = g.nodes.some(n => TC.isRed(n.op)), bc = g.nodes.some(n => n.args.length === 2 && TC.isElt(n.op) && g.nodes[n.args[0]].shape.join() !== g.nodes[n.args[1]].shape.join());
  const ok = o.shape.join() === '32,1' && red && bc;
  return {ok, msg: T(`Output shape ${shape(o.shape)} (needed [32, 1]); a reduction: ${red ? 'yes' : 'no'}; an elementwise operation on operands of different shapes: ${bc ? 'yes' : 'no'}.`,
    `Форма выхода ${shape(o.shape)} (нужно [32, 1]); редукция: ${red ? 'есть' : 'нет'}; поэлементная операция над операндами разных форм: ${bc ? 'есть' : 'нет'}.`)};
}},
/* 4. passes */
'passes-2': {a: () => { const g = TC.compile(P42), c = TC.cse(g); return {n: ops(TC.dce(c.g).g), r: c.log.length, s: ops(g)}; }, tol: {n: 0, r: 0}},
'passes-3': {a: () => { const g = TC.compile(P43), st = TC.pipeline(g, {decompose: false, fuse: false}); return {n: ops(st[st.length - 1].g), f: TC.fold(g).log.length}; }, tol: {n: 0}},
'passes-4': {tc: g => {
  /* the toy CSE sorts the operands of + and × before it builds a key; count what it merges with and without that */
  const sorted = TC.cse(g).log.length, plain = cseNoSort(g);
  return {ok: sorted > plain, msg: T(`CSE merges ${sorted} node${sorted === 1 ? '' : 's'}; without sorting the operands of + and × it would merge ${plain}.`, `CSE сливает узлов: ${sorted}; без сортировки операндов + и × слила бы: ${plain}.`)};
}},
/* 5. fusion */
'fusion-1': {a: () => { const N = 1 << 24, k = 4; return {u: k * 2 * 4 * N / MiB, f: 2 * 4 * N / MiB}; }, tol: {u: .01, f: .01}, d: {u: 0, f: 0}},
'fusion-2': {a: () => { const d = tidy(TC.compile(P52)); return {k: TC.cost(TC.fuse(d).g).kernels, e: TC.cost(TC.fuse(d, {epilogue: false}).g).kernels, u: TC.cost(d).kernels}; }, tol: {k: 0, e: 0}},
'fusion-3': {v: () => { const r = recT('gpu_fusion', 'fusion'); if (!r) return null; const x = r.find(q => q.case === 'softmax_torch' && q.shape === '1024x1024'); return x && {e: nf(x.eager_us, 1), c: nf(x.compiled_us, 1), ek: x.eager_kernels, ck: x.compiled_kernels}; }},
'fusion-4': {tc: g => {
  const d = tidy(g), k = o => TC.cost(TC.fuse(d, o).g).kernels, a = k({}), e = k({elementwise: false}), p = k({prologue: false}), m = k({epilogue: false});
  return {ok: e > a && p > a && m > a, msg: T(`Kernels with all rules: ${a}; with elementwise off: ${e}; prologue off: ${p}; epilogue off: ${m}.`, `Ядер со всеми правилами: ${a}; без поэлементного: ${e}; без пролога: ${p}; без эпилога: ${m}.`)};
}},
/* 6. schedules */
'schedules-1': {a: () => ({t: Math.floor(Math.sqrt(32768 / 12)), b: 3 * 52 * 52 * 4}), tol: {t: 0}, d: {b: 0}},
'schedules-3': {a: () => ({a: lru(16), b: lru(32)}), tol: {a: 0, b: 0}},
'schedules-4': {right: () => { const r = recT('06-schedules_blur', 'schedules'); if (!r) return null; const t = r.filter(x => x.schedule === 'tiled'), b = t.reduce((m, x) => x.ms < m.ms ? x : m); return {'T=8': 'a', 'T=32': 'b', 'T=128': 'c', 'T=512': 'd'}[b.param] || null; },
  v: () => { const r = recT('06-schedules_blur', 'schedules'); if (!r) return null; const t = r.filter(x => x.schedule === 'tiled'), b = t.reduce((m, x) => x.ms < m.ms ? x : m), rr = r.find(x => x.schedule === 'root_rows'), il = r.find(x => x.schedule === 'inline');
    return {best: esc(b.param), ms: nf(b.ms, 2), t: t.map(x => `${esc(x.param)}: ${nf(x.ms, 2)}`).join(', '), rr: nf(rr.ms, 2), il: nf(il.ms, 2)}; }},
/* 7. polyhedral */
'polyhedral-1': {a: () => ({n: 100 * 101 / 2}), tol: {n: 0}},
'polyhedral-3': {a: () => ({f: Math.max(...[[1, -2], [1, 0], [2, -3]].map(([a, b]) => Math.ceil(-b / a)))}), tol: {f: 0}},
'polyhedral-4': {v: () => { const D = [[1, -1], [0, 1]], M = {a: [[0, 1], [1, 0]], b: [[1, 0], [0, -1]], c: [[1, 1], [1, 0]], d: [[-1, 0], [0, 1]]};
  const pos = v => v[0] > 0 || (v[0] === 0 && v[1] > 0);
  const row = k => { const m = M[k], r = D.map(d => [m[0][0] * d[0] + m[0][1] * d[1], m[1][0] * d[0] + m[1][1] * d[1]]); return `${k.toUpperCase()}: ${r.map(v => `(${v.join(', ')})${pos(v) ? ' ✓' : ' ✗'}`).join(' ')}`; };
  return {t: Object.keys(M).map(row).join('<br>')}; }},
/* 8. matmul */
'matmul-1': {a: () => ({p: 3.0 * 16 * 2 * 2}), tol: {p: .01}, d: {p: 0}},
'matmul-2': {a: () => { let m = 1; while ((m + 1) * 3 + 3 + 1 <= 16) m++; return {m}; }, tol: {m: 0}},
'matmul-3': {a: () => ({i: 2 * 8 * 24 / (4 * (8 + 24))}), tol: {i: .02}, d: {i: 2}},
'matmul-4': {a: () => { const r = recT('08-matmul_matmul', 'matmul'), pk = recT('08-matmul_matmul', 'peak_model'); if (!r || !pk) return null; const x = r.find(q => q.version === 'ukr_avx2_omp' && q.n === 2048), p = pk.find(q => q.isa === 'avx2_fma' && q.cores === 8);
  if (!x || !p) return null; return {f: x.gflops / p.gflops * 100, g: nf(x.gflops, 2), ghz: nf(p.ghz, 1), pk: nf(p.gflops, 1)}; }, tol: {f: .02}, d: {f: 1}},
/* 9. mlir */
'mlir-3': {a: () => ({n: 3 * (3 + 2 * 2) + (3 + 2 * 1)}), tol: {n: 0}},
'mlir-4': {a: () => { const r = recT('09-mlir_pipeline', 'asm'), x = r && r.find(q => q.function === 'relu_mm'); return {r: 8 * 32 / 16, f: 8 * 8 * 2, z: x ? x.fma_zmm : '—'}; }, tol: {r: 0, f: 0}},
/* 10. codegen */
'codegen-1': {a: () => ({v: Math.floor(1000 / 32), r: 1000 % 32}), tol: {v: 0, r: 0}},
'codegen-2': {a: () => { let v = 1; while (v * 2 <= 3) v *= 2; return {v}; }, tol: {v: 0}},
'codegen-3': {a: () => { const n = 4096, L = 4, c = (lanes, acc) => Math.max(n / (lanes * acc) * L, n / (lanes * 2)); const s = c(1, 1) / c(8, 4);
  const a = recT('10-codegen_bench_native', 'kernels'), b = recT('10-codegen_bench_fastmath', 'kernels'), x = a && a.find(q => q.kernel === 'dot'), y = b && b.find(q => q.kernel === 'dot');
  return {c1: c(1, 1), c2: c(8, 4), s, r: x && y ? nf(x.ns_per_call / y.ns_per_call, 1) : '—'}; }, tol: {s: .02}, d: {c1: 0, c2: 0, s: 0}},
/* 11. gpu */
'gpu-1': {a: () => { const p = (4096 / 128) ** 2; return {p, w: Math.ceil(p / 68)}; }, tol: {p: 0, w: 0}},
'gpu-2': {a: () => { const b = (128 * 64 + 64 * 128) * 2; return {k: b / 1024, s: Math.floor(65536 / b)}; }, tol: {k: 0, s: 0}},
'gpu-3': {a: () => ({a: 128 * 128 / (4 * 32), b: 128 * 128 / (2 * 32)}), tol: {a: 0, b: 0}},
/* 12. autotune */
'autotune-1': {a: () => ({n: 6 ** 3 * 6 * 4}), tol: {n: 0}},
'autotune-2': {a: () => ({n: 30 * 60 / 0.2e-3}), tol: {n: .01}},
'autotune-3': {a: () => ({n: 36 * (1 - (35 / 36) ** 32)}), tol: {n: .03}, d: {n: 1}},
'autotune-4': {a: () => { const r = recT('gpu_autotune', 'configs'), x = r && r.find(q => q.block_m === 128 && q.block_n === 256 && q.block_k === 128); return {b: (128 * 128 + 128 * 256) * 2, s: x ? esc(String(x.status)) : '—'}; }, tol: {b: 0}},
/* 13. shapes */
'shapes-1': {a: () => { let u = 0, c = 0; for (let b = 1; b <= 64; b++) { u += b; c += Math.ceil(b / 8) * 8; } return {p: (c - u) / c * 100, u, c}; }, tol: {p: .03}, d: {p: 1}},
'shapes-2': {a: () => { const s = 1.27 / 127, q = x => { const v = x / s, f = Math.floor(v), r = v - f; return Math.max(-127, Math.min(127, Math.abs(r - .5) < 1e-9 ? (f % 2 === 0 ? f : f + 1) : Math.round(v))); };
  return {s, a: q(0.031), b: q(-1.27), e: Math.abs(q(0.031) * s - 0.031)}; }, tol: {a: 0, b: 0}, d: {s: 2, e: 4}},
'shapes-3': {a: () => ({m: (1 + 6 / 8) * 2 ** (15 - 7)}), tol: {m: 0}},
'shapes-4': {a: () => { let best = null; for (let k = 1; k <= 64; k++) { const m = Math.ceil(64 / k) + k; if (!best || m < best.m) best = {k, m}; } return best; }, tol: {k: 0, m: 0}},
/* 14. attention */
'attention-1': {a: () => { const r = recT('gpu_attention', 'attention'), x = r && r.find(q => q.method === 'naive' && q.seq === 8192); return {m: 16 * 8192 * 8192 * 2 / MiB, pk: x ? nf(x.peak_mib) : '—'}; }, tol: {m: .01}, d: {m: 0}},
'attention-2': {a: () => { const x = [1, 3, 2, 5], m = 5; return {l: x.reduce((s, v) => s + Math.exp(v - m), 0), al: Math.exp(3 - 5), l1: Math.exp(-2) + 1}; }, tol: {l: .002, al: .005}, d: {l: 4, al: 4, l1: 4}},
'attention-3': {a: () => { const r = recT('gpu_attention', 'attention'), x = r && r.find(q => q.method === 'triton' && q.seq === 4096); if (!x) return null; const f = 16 * 4 * 4096 * 4096 * 64;
  return {t: f / (x.time_us * 1e-6) / 1e12, us: nf(x.time_us, 1), gf: nf(f / 1e9, 1), rt: nf(x.tflops, 1)}; }, tol: {t: .02}, d: {t: 1}},
'attention-4': {a: () => { const b = 2048 / 128; return {k: b * (b + 1) / 2, p: b, all: b * b}; }, tol: {k: 0, p: 0}},
/* 15. compilers */
'compilers-3': {a: () => { const r = recT('gpu_compilers', 'modes'); if (!r) return null; const e = r.find(q => q.mode === 'eager' && q.batch === 1), m = r.find(q => q.mode === 'max-autotune' && q.batch === 1);
  const ro = r.find(q => q.mode === 'reduce-overhead' && q.batch === 1), be = x => x.compile_s / ((e.steady_us - x.steady_us) * 1e-6);
  return {n: be(m), ro: be(ro), cs: nf(m.compile_s, 1), es: nf(e.steady_us, 1), ms: nf(m.steady_us, 1)}; }, tol: {n: .02}, d: {n: 0, ro: 0}},
/* 16. workshop */
'workshop-1': {tc: (g, err) => ({ok: !!err && err.line === 3, msg: err ? T(`The compiler stops: ${esc(err.message)}`, `Компилятор останавливается: ${esc(err.message)}`) : T('The program compiles: no error to find.', 'Программа компилируется: ошибки нет.')}), allowErr: true},
'workshop-2': {tc: g => { const u = TC.cost(tidy(g)).bytes, f = TC.cost(full(g)).bytes; return {ok: f * 4 <= u, msg: T(`Bytes moved: ${nf(u)} unfused, ${nf(f)} after the whole pipeline: ${nf(u / f, 2)} times less (needed: at least 4).`, `Перемещается байт: ${nf(u)} без слияния, ${nf(f)} после всего конвейера: в ${nf(u / f, 2)} раза меньше (нужно не меньше чем в 4).`)}; }},
'workshop-3': {tc: g => { const a = ops(TC.dce(TC.cse(TC.simplify(TC.fold(g).g).g).g).g), b = ops(TC.dce(TC.cse(TC.fold(TC.simplify(g).g).g).g).g);
  return {ok: a !== b, msg: T(`Operations left: ${a} with fold before simplify, ${b} with simplify before fold.`, `Осталось операций: ${a}, если свёртка перед упрощением, и ${b}, если упрощение перед свёрткой.`)}; }},
'workshop-4': {tc: g => {
  const fg = full(g), ks = TC.kernels(fg), n = ks.length;
  const epi = ks.some(k => k.kind === 'matmul' && k.nodes.length > 1);
  const pro = ks.some(k => k.kind === 'reduce' && k.nodes.some(i => TC.isElt(fg.nodes[i].op) && i < k.red));
  return {ok: n === 3 && epi && pro, msg: T(`Kernels: ${n} (needed 3); a matmul with an epilogue: ${epi ? 'yes' : 'no'}; a reduction with a prologue: ${pro ? 'yes' : 'no'}.`, `Ядер: ${n} (нужно 3); матричное умножение с эпилогом: ${epi ? 'есть' : 'нет'}; редукция с прологом: ${pro ? 'есть' : 'нет'}.`)};
}},
};
const P42 = 'input x[64, 128]\nparam W[128, 128]\nparam b[128]\nh = relu(x @ W + b)\nu = relu(x @ W + b) * h\nd = tanh(h)\ny = u + h\noutput y';
const P43 = 'input x[64, 64]\ny = x * (3 - 2) + (4 / 2 - 2)\noutput y';
const P52 = 'input x[64, 256]\nparam W1[256, 256]\nparam b1[256]\nparam W2[256, 64]\nparam b2[64]\nh = relu(x @ W1 + b1)\nz = h @ W2 + b2\ny = softmax(z, axis=1)\noutput y';

/* CSE without canonical operand order: the toy pass, keyed on the operands as written */
function cseNoSort(g0) {
  const g = {nodes: g0.nodes.map(n => ({...n, args: n.args.slice()})), outputs: g0.outputs.slice()}, seen = new Map();
  let k = 0;
  for (const n of g.nodes) {
    if (n.op === 'input' || n.op === 'param') continue;
    const key = n.op + '|' + (n.op === 'const' ? n.value + '|' + n.shape : n.args.join(',')) + '|' + (n.axis ?? '');
    if (seen.has(key)) { const to = seen.get(key); k++; g.nodes.forEach(m => { m.args = m.args.map(a => a === n.id ? to : a); }); }
    else seen.set(key, n.id);
  }
  return k;
}
/* misses of a 32 × 32 float matrix walked down its columns, in a fully associative LRU cache of `lines` 64-byte lines */
function lru(lines) {
  const st = []; let miss = 0;
  for (let j = 0; j < 32; j++) for (let i = 0; i < 32; i++) {
    const ln = (i * 32 + j) >> 4, p = st.indexOf(ln);
    if (p < 0) { miss++; if (st.length === lines) st.pop(); } else st.splice(p, 1);
    st.unshift(ln);
  }
  return miss;
}

/* ---------- progress ---------- */
const solved = id => !!store('ex.' + id);
const all = [...document.querySelectorAll('.xp')];
function progress() {
  const el = $('xProg'); if (!el) return;
  const chs = window.CHAPTERS || [];
  const per = chs.map(c => { const ps = all.filter(p => p.dataset.ch === c.slug); return {c, n: ps.length, k: ps.filter(p => solved(p.id.slice(2))).length}; });
  const k = all.filter(p => solved(p.id.slice(2))).length, done = per.filter(x => x.n && x.k === x.n).length;
  const pr = predStats();
  el.innerHTML = `<div><b>${k} / ${all.length}</b>${S.ofAll}</div><div><b>${done} / ${per.filter(x => x.n).length}</b>${S.chDone}</div><div><b>${pr.m} / ${PRED.length}</b>${S.predMade}</div><div><b>${pr.r}</b>${S.predRight}</div>`;
  const ti = $('xTiles');
  if (ti) ti.innerHTML = per.filter(x => x.n).map(x => `<li class="${x.k === x.n ? 'done' : ''}"><a href="#ex-${x.c.slug}"><span class="n">${x.c.n}</span><span class="t">${esc(x.c[lang][0])}</span><span class="st">${x.k} / ${x.n}</span></a></li>`).join('');
  const b = $('xBench'), w = store('workshop.ex');
  if (b) b.textContent = S.bench(Array.isArray(w) ? w.filter(Boolean).length : 0);
  all.forEach(p => { p.classList.toggle('done', solved(p.id.slice(2))); const s = p.querySelector('.xh .st'); if (s) s.textContent = solved(p.id.slice(2)) ? '✓ ' + S.solved : ''; });
}
function mark(id, ok) { if (ok) store('ex.' + id, 1); progress(); }

/* ---------- values into the text ---------- */
const fmtV = (v, d) => typeof v === 'number' ? nf(v, d ?? (Number.isInteger(v) ? 0 : 2)) : v;
function fill(id, def) {
  const vals = {...(def.a ? def.a() || {} : {}), ...(def.v ? def.v() || {} : {})};
  document.querySelectorAll(`[data-v^="${id}."]`).forEach(el => { const k = el.dataset.v.slice(id.length + 1); if (k in vals) el.innerHTML = fmtV(vals[k], (def.d || {})[k]); });
}

/* ---------- wiring ---------- */
function feedback(box, ok, html) {
  const f = box.querySelector('.fb'); f.hidden = false; f.className = 'fb ' + (ok === null ? '' : ok ? 'ok' : 'no');
  f.innerHTML = (ok === null ? '' : `<b>${ok ? G.t('right') : G.t('notQuite')}</b> `) + html;
}
function setup(box, i) {
  const id = box.id.slice(2), def = X[id] || {}, k = box.dataset.k;
  const nr = box.closest('section').querySelectorAll('.xp');
  const pos = [...nr].indexOf(box) + 1, chn = (window.CHAPTERS || []).find(c => c.slug === box.dataset.ch);
  const lv = +box.dataset.lv || 1;
  box.insertAdjacentHTML('afterbegin', `<div class="xh"><b>${chn ? chn.n + '.' : ''}${pos}</b><span class="lv" title="${S.level(lv)}" aria-label="${S.level(lv)}">${[1, 2, 3].map(j => `<i class="${j <= lv ? 'on' : ''}"></i>`).join('')}</span><span class="st"></span></div>`);
  const act = document.createElement('div'); act.className = 'act';
  act.innerHTML = `<div class="row">${k === 'mc' ? '' : `<button class="btn pri" type="button">${S.check}</button>`}</div><div class="fb" hidden role="status"></div>`;
  const anchor = box.querySelector('.xin, .opts, .tcw');
  anchor.after(act);
  safe(() => fill(id, def));
  if (k === 'num') {
    const go = () => {
      const ans = def.a && def.a();
      if (!ans) { feedback(box, null, S.noRec); return; }
      const ins = [...box.querySelectorAll('input[data-f]')], vals = ins.map(num);
      if (vals.some(v => v === null)) { feedback(box, null, S.num); return; }
      const res = ins.map((el, j) => { const f = el.dataset.f, t = (def.tol || {})[f] ?? .02; return {el, ok: near(vals[j], ans[f], t), v: fmtV(ans[f], (def.d || {})[f]), t}; });
      res.forEach(r => r.el.classList.toggle('bad', !r.ok));
      const ok = res.every(r => r.ok);
      feedback(box, ok, ok ? '' : res.map(r => `${esc(r.el.closest('label').querySelector('span').textContent)}: ${r.ok ? S.fieldOk : S.fieldNo(r.v)}${!r.ok && r.t ? ' ' + S.tol(nf(r.t * 100, r.t < .01 ? 1 : 0)) : ''}`).join('; ') + '.');
      mark(id, ok);
    };
    act.querySelector('.btn').addEventListener('click', go);
    box.querySelectorAll('input[data-f]').forEach(el => el.addEventListener('keydown', e => { if (e.key === 'Enter') go(); }));
  } else if (k === 'mc') {
    const right = def.right ? def.right() : box.dataset.right;
    if (def.right && right) box.dataset.right = right;
    box.querySelector('.opts').addEventListener('click', e => {
      const b = e.target.closest('.btn'); if (!b) return;
      if (!right) { feedback(box, null, S.noRec); return; }
      const o = b.dataset.o;
      box.querySelectorAll('.opts .btn').forEach(x => { x.classList.toggle('on', x === b); x.setAttribute('aria-pressed', x === b); x.classList.toggle('right', o === right && x === b); x.classList.toggle('wrong', x === b && o !== right); });
      feedback(box, o === right, '');
      mark(id, o === right);
    });
  } else if (k === 'tc') {
    const ta = box.querySelector('textarea');
    act.querySelector('.btn').addEventListener('click', () => {
      let g = null, err = null;
      try { g = TC.compile(ta.value); } catch (e) { err = e; }
      if (err && !def.allowErr) { feedback(box, false, S.parse(err.line, err.message)); return; }
      const r = def.tc(g, err);
      feedback(box, r.ok, r.msg); mark(id, r.ok);
    });
  }
}

/* ---------- predictions, collected from every chapter ---------- */
/* The list is generated from the pages' Predict blocks (id, data-right, question and options in both
   languages) and checked against them; regenerate it when a chapter's Predict changes. */
/* PRED:BEGIN generated from site-src/pages/{en,ru}/*.html */
const PRED = [{"ch": "index","id": "p-hook","right": "a","en": ["How much faster is the fused layer?",{"a": "hardly at all: nearly all the time goes into the matmul","b": "about 3 times: three kernels became one","c": "about 1.5 times: two of the three memory round trips are gone"}],"ru": ["Насколько быстрее слитый слой?",{"a": "почти не быстрее: почти всё время уходит на умножение матриц","b": "примерно в 3 раза: три ядра стали одним","c": "примерно в 1,5 раза: два из трёх обращений к памяти исчезли"}]},{"ch": "demands","id": "p-decode","right": "b","en": ["What limits the time of this product?",{"a": "Arithmetic: 33.5 million operations is the larger job","b": "Memory: every weight is read for just two operations","c": "Neither: on a GPU the two take about the same time"}],"ru": ["Что ограничивает время этого произведения?",{"a": "Арифметика: 33,5 миллиона операций — это бо́льшая работа","b": "Память: каждый вес читается ради всего двух операций","c": "Ни то ни другое: на видеокарте они занимают примерно одинаковое время"}]},{"ch": "capture","id": "p-trace","right": "b","en": ["What does the second call do?",{"a": "It raises an error: the input takes a path the trace never saw","b": "It returns a result computed as if the sum were still above 100, without any error","c": "It notices the new path, traces again and returns the right result","d": "It is right: the trace recorded both branches and selects one at run time"}],"ru": ["Что сделает второй вызов?",{"a": "Выдаст ошибку: вход идёт по пути, которого трасса не видела","b": "Вернёт результат, вычисленный так, будто сумма по-прежнему больше 100, без всякой ошибки","c": "Заметит новый путь, трассирует заново и вернёт верный результат","d": "Будет прав: трасса записала обе ветви и выбирает одну при выполнении"}]},{"ch": "toyc","id": "p-twice","right": "c","en": ["How many operations (blocks, not counting inputs) does the parser put in the graph?",{"a": "4: the parser sees the repeat and builds the layer once, then one add","b": "2: one layer and one add, because the two halves have the same text","c": "7: matmul, add and relu twice, then the final add"}],"ru": ["Сколько операций (блоков, не считая входов) парсер поместит в граф?",{"a": "4: парсер заметит повтор, построит слой один раз и добавит одно сложение","b": "2: один слой и одно сложение, ведь у двух половин одинаковый текст","c": "7: matmul, add и relu дважды, затем итоговое сложение"}]},{"ch": "passes","id": "p-exact","right": "c","en": ["Which one is exact in IEEE floating point for every float32 x, a, b, c?",{"a": "x × 0 → 0","b": "x − x → 0","c": "x × 1 → x","d": "(a + b) + c → a + (b + c)"}],"ru": ["Какое из них точно в IEEE-арифметике для любых float32 x, a, b, c?",{"a": "x × 0 → 0","b": "x − x → 0","c": "x × 1 → x","d": "(a + b) + c → a + (b + c)"}]},{"ch": "fusion","id": "p-softmax","right": "b","en": ["How many kernels are left after fusion?",{"a": "1: all five operations work on the same rows","b": "4: only the subtraction and the exponential merge","c": "2: one kernel per reduction"}],"ru": ["Сколько ядер останется после слияния?",{"a": "1: все пять операций работают с одними и теми же строками","b": "4: сливаются только вычитание и экспонента","c": "2: по ядру на редукцию"}]},{"ch": "schedules","id": "p-order","right": "b","en": ["At 256 × 256, in your browser, which order is fastest?",{"a": "i j k: the textbook order, one dot product per element of C","b": "i k j: the inner loop walks along rows of B and C","c": "j k i: the inner loop walks down columns of A and C"}],"ru": ["Какой порядок быстрее всего на 256 × 256 в вашем браузере?",{"a": "i j k: порядок из учебника, одно скалярное произведение на элемент C","b": "i k j: внутренний цикл идёт вдоль строк B и C","c": "j k i: внутренний цикл идёт вниз по столбцам A и C"}]},{"ch": "polyhedral","id": "p-swap","right": "c","en": ["Is it legal to make j the outer loop and i the inner one?",{"a": "yes: the two loops have constant bounds, so any order visits the same points","b": "yes: every value read comes from a row above or a column to the left, and both orders compute those first","c": "no: some point would read A[i-1][j+1] before it is written"}],"ru": ["Допустимо ли сделать j внешним циклом, а i — внутренним?",{"a": "да: у обоих циклов постоянные границы, поэтому любой порядок обходит те же точки","b": "да: каждое прочитанное значение берётся из строки выше или из столбца левее, а оба порядка вычисляют их раньше","c": "нет: какая-то точка прочитает A[i-1][j+1] раньше, чем его запишут"}]},{"ch": "polyhedral","id": "p-par","right": "a","en": ["In the 2-D prefix sum, as written (i outer, j inner), which loop may run in parallel?",{"a": "neither: each loop carries a dependence","b": "the inner j loop: points of one row only read the row above","c": "the outer i loop: rows are independent"}],"ru": ["Какой цикл двумерной префиксной суммы в исходной записи (i внешний, j внутренний) можно выполнять параллельно?",{"a": "никакой: каждый цикл переносит зависимость","b": "внутренний j: точки одной строки читают только строку выше","c": "внешний i: строки независимы"}]},{"ch": "matmul","id": "p-ikj","right": "c","en": ["How much faster is i, k, j on the same machine and size?",{"a": "About the same: the arithmetic is identical","b": "About twice as fast: fewer cache misses on B","c": "Tens of times faster"}],"ru": ["Во сколько раз быстрее i, k, j на той же машине и том же размере?",{"a": "Примерно так же: арифметика одинакова","b": "Примерно вдвое быстрее: меньше промахов кэша по B","c": "В десятки раз быстрее"}]},{"ch": "matmul","id": "p-peak","right": "b","en": ["What fraction of the 8-core 512-bit peak does it reach?",{"a": "Above 90 %: the micro-kernel keeps the FMA units busy","b": "About a third","c": "Below 5 %: memory bandwidth limits it"}],"ru": ["Какую долю 8-ядерного 512-битного пика она достигает?",{"a": "Больше 90 %: микроядро держит блоки FMA занятыми","b": "Около трети","c": "Меньше 5 %: её ограничивает пропускная способность памяти"}]},{"ch": "mlir","id": "p-llvmlines","right": "d","en": ["How many lines does the LLVM-dialect file of the same kernel have?",{"a": "About 30: each linalg op becomes one or two LLVM ops","b": "About 60: the three loop nests add their headers and branches","c": "About 150: loops, plus address arithmetic for every load and store","d": "About 500: loops, address arithmetic, memref descriptors and vectors unrolled row by row"}],"ru": ["Сколько строк в файле того же ядра на диалекте LLVM?",{"a": "Около 30: каждая операция linalg становится одной-двумя операциями LLVM","b": "Около 60: три гнезда циклов добавляют заголовки и переходы","c": "Около 150: циклы плюс адресная арифметика для каждой загрузки и записи","d": "Около 500: циклы, адресная арифметика, дескрипторы memref и векторы, развёрнутые построчно"}]},{"ch": "codegen","id": "p-refused","right": "c","en": ["Which loop did the vectoriser refuse even with -ffast-math?",{"a": "saxpy: x and y might overlap in memory","b": "dot: a sum cannot be split across lanes","c": "recurrence: each element needs the one before it"}],"ru": ["Какой цикл векторизатор отверг даже с -ffast-math?",{"a": "saxpy: x и y могут перекрываться в памяти","b": "dot: сумму нельзя разбить по дорожкам","c": "recurrence: каждому элементу нужен предыдущий"}]},{"ch": "codegen","id": "p-fast","right": "a","en": ["The two builds of dot on 4096 floats, both in the L1 cache. How much faster is the -ffast-math one?",{"a": "More than 10 times","b": "About 2 times: the loads dominate","c": "No faster: the loop was unrolled already"}],"ru": ["Две сборки dot на 4096 float, оба массива в кэше L1. Во сколько раз быстрее сборка с -ffast-math?",{"a": "Больше чем в 10 раз","b": "Примерно в 2 раза: доминируют загрузки","c": "Не быстрее: цикл уже был развёрнут"}]},{"ch": "gpu","id": "p-stages","right": "b","en": ["What happens when the kernel is launched?",{"a": "It fails: the stages do not fit in a Turing block's shared memory","b": "It runs: Triton allocates fewer buffers than num_stages asks for","c": "It runs: tl.dot keeps its operands in registers, so shared memory does not limit it"}],"ru": ["Что случится при запуске ядра?",{"a": "Ошибка: стадии не помещаются в разделяемую память блока Turing","b": "Запустится: Triton выделит меньше буферов, чем просит num_stages","c": "Запустится: tl.dot держит операнды в регистрах, разделяемая память его не ограничивает"}]},{"ch": "autotune","id": "p-grid","right": "b","en": ["On a budget of 32 measurements, which one usually ends with the faster kernel?",{"a": "The grid: it covers the space evenly, random points cluster and leave holes","b": "Random search: it tries more distinct values of the knobs that matter","c": "Neither: two blind searches with the same budget do equally well on average"}],"ru": ["Какая из них при бюджете в 32 замера обычно находит более быстрое ядро?",{"a": "Сетка: она покрывает пространство равномерно, а случайные точки скучиваются и оставляют дыры","b": "Случайный поиск: он пробует больше разных значений тех параметров, которые важны","c": "Ни одна: два слепых поиска с одинаковым бюджетом в среднем равны"}]},{"ch": "shapes","id": "p-buckets","right": "c","en": ["Over all requests, what fraction of the rows the server computes is padding?",{"a": "about half: on average a batch sits halfway up its bucket","b": "under 5 %: most batches are close to a power of two","c": "about a quarter"}],"ru": ["Какая доля всех вычисленных сервером строк — дополнение?",{"a": "около половины: в среднем пакет заполняет свою корзину наполовину","b": "меньше 5 %: большинство пакетов близки к степени двойки","c": "около четверти"}]},{"ch": "attention","id": "p-scores","right": "c","en": ["How much memory does S take?",{"a": "About 96 MiB: as much as Q, K and V together","b": "About 512 MiB: large, but it fits comfortably","c": "About 8 GiB, and the softmax needs a second matrix of the same size"}],"ru": ["Сколько памяти занимает S?",{"a": "Около 96 МиБ: столько же, сколько Q, K и V вместе","b": "Около 512 МиБ: много, но помещается с запасом","c": "Около 8 ГиБ, и softmax нужна вторая матрица того же размера"}]},{"ch": "compilers","id": "p-mm","right": "a","en": ["Which code computes the matrix product?",{"a": "cuBLAS, called as an \"extern kernel\"; a generated Triton kernel does what follows the product","b": "One Triton kernel that Inductor generates for the whole expression","c": "cuDNN, which fuses the matmul, bias and GELU in one call","d": "PyTorch's eager kernels: torch.compile leaves matmuls alone"}],"ru": ["Какой код вычисляет произведение матриц?",{"a": "cuBLAS, вызванный как «внешнее ядро»; то, что следует за произведением, делает порождённое ядро Triton","b": "Одно ядро Triton, которое Inductor порождает для всего выражения","c": "cuDNN, который сливает умножение, смещение и GELU в один вызов","d": "Ядра eager-режима PyTorch: torch.compile не трогает умножения"}]},{"ch": "workshop","id": "p-ln","right": "a","en": ["With all three fusion rules on, how many kernels does toyc emit for layer norm?",{"a": "6: fusion removes about half","b": "1: everything is per row, so everything fuses","c": "2: one kernel per mean, with the elementwise work around it"}],"ru": ["Сколько ядер выдаст toyc для нормализации слоя со всеми тремя правилами слияния?",{"a": "6: слияние убирает около половины","b": "1: всё построчно, значит, всё сливается","c": "2: по ядру на каждое среднее вместе с поэлементной работой вокруг"}]}];
/* PRED:END */
const pick = id => { try { return localStorage.getItem('cnn.pred.' + id); } catch (e) { return null; } };
function predStats() { let m = 0, r = 0; PRED.forEach(p => { const v = pick(p.id); if (v) { m++; if (v === p.right) r++; } }); return {m, r}; }
function preds() {
  const el = $('pS'); if (!el) return;
  const chs = window.CHAPTERS || [], st = predStats();
  if (!st.m) { el.innerHTML = `<p class="m">${S.predNone}</p>` + table(); return; }
  el.innerHTML = `<p>${S.predSum(st.m, st.r, PRED.length)}</p>` + table();
  function table() {
    const rows = PRED.map(p => {
      const c = chs.find(x => x.slug === p.ch), [q, o] = p[lang] || p.en, v = pick(p.id), cls = v ? (v === p.right ? 'ok' : 'no') : '';
      const ch = c ? `${c.n}. ${esc(c[lang][0])}` : S.ov, href = (c ? c.slug : 'index') + '.html#' + encodeURIComponent(p.id);
      const opt = x => x ? `<b>${x.toUpperCase()}</b> ${esc(o[x] || '')}` : `<span class="m">${S.none}</span>`;
      return `<tr class="${cls}"><td data-l="${S.chap}">${ch}</td><td data-l="${S.q}"><a href="${href}">${esc(q)}</a></td><td data-l="${S.you}" class="pk">${opt(v)}</td><td data-l="${S.right}" class="pk">${v ? opt(p.right) : `<span class="m">${S.none}</span>`}</td></tr>`;
    }).join('');
    return `<table class="stack pt"><thead><tr><th>${S.chap}</th><th>${S.q}</th><th>${S.you}</th><th>${S.right}</th></tr></thead><tbody>${rows}</tbody></table>`;
  }
}

/* ---------- start ---------- */
all.forEach((b, i) => safe(() => setup(b, i)));
safe(progress); safe(preds);
const fg = $('xForget');
if (fg) { fg.textContent = S.forget; fg.addEventListener('click', () => {
  try { Object.keys(localStorage).filter(k => k.startsWith('cnn.pred.') || k.startsWith('cnn.ex.')).forEach(k => localStorage.removeItem(k)); } catch (e) {}
  document.querySelectorAll('.xp .fb').forEach(f => { f.hidden = true; });
  document.querySelectorAll('.xp .opts .btn').forEach(b => b.classList.remove('on', 'right', 'wrong'));
  progress(); preds(); const m = $('xMsg'); if (m) { m.hidden = false; m.textContent = S.forgot; }
}); }
}
