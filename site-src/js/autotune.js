/* Chapter 12: autotuning. A matmul kernel is generated in JavaScript for every configuration of a
   five-knob schedule space (three tile sizes, a loop order, an unroll factor), compiled with
   new Function and timed in this browser. Four search strategies (grid, random, simulated
   annealing, a learned cost model) spend the same budget; the hero plots best-so-far and a heat
   map of measured points. Further widgets: one configuration and its code, the size of real
   spaces, a race over seeds, the cost model's predictions, measurement noise, transfer across
   sizes, the cost of tuning, and the recorded C versions of chapter 8 when a record exists.
   Everything here is the chapter's own code on top of window.G; toyc.js has no loop-nest IR. */
{
const {$, esc, nf, seg, safe, lang, store, RM, pl, t, answered} = window.G;
const ru = lang === 'ru';
const L = ru ? {
  strat: ['Сетка', 'Случайный', 'Отжиг', 'Модель'], all: 'Все четыре', go: 'Настроить', stop: 'Стоп', clr: 'Забыть замеры',
  pol: ['1 замер', 'медиана 5', 'лучшая из 3 пачек'], measured: 'конфигураций измерено', best: 'лучшая, ГФЛОП/с', def: 'без настройки, ГФЛОП/с', spd: 'ускорение', ttime: 'время настройки',
  axis: 'Ось', bsf: 'лучшее к этому шагу', meas: 'замер', gf: 'ГФЛОП/с', step: 'номер замера', untuned: 'без настройки',
  start: 'Нажмите «Настроить», и страница будет генерировать, компилировать и замерять ядра в вашем браузере.',
  running: (i, b, s) => `${s}: замер ${i} из ${b}…`, done: (s, c, gf) => `${s}: лучшая конфигурация ${c}, ${gf} ГФЛОП/с.`, stopped: 'Остановлено.',
  cfg: c => `TI=${c[0]} TJ=${c[1]} TK=${c[2]} ${c[3]} U=${c[4]}`, wrong: 'НЕВЕРНЫЙ РЕЗУЛЬТАТ', ok: 'результат верен',
  one: 'Замерить эту конфигурацию', oneR: (gf, ms, e) => `${gf} ГФЛОП/с (${ms} мс на умножение), расхождение с эталоном ${e}.`,
  knobs: ['TI, тайл по i', 'TJ, тайл по j', 'TK, тайл по k', 'порядок циклов', 'U, развёртка'],
  sweep: 'Перебрать всё пространство', sweepR: (i, N, s) => `Перебор: ${i} из ${N}, прошло ${s} с…`, sweepD: (N, s, c, gf) => `Перебраны все ${N} ${pl(SIZE, 'конфигурация', 'конфигурации', 'конфигураций')} за ${s} с. Оптимум: ${c}, ${gf} ГФЛОП/с.`,
  sweepE: (N, s) => `Около ${s} на ${N} ${pl(SIZE, 'конфигурацию', 'конфигурации', 'конфигураций')} при текущем способе замера.`,
  cfgs: 'конфигураций', years: 'лет', days: 'дней', hours: 'часов', mins: 'минут', secs: 'секунд', exTime: 'перебор занял бы',
  race: 'Запустить гонку', raceR: (i, N) => `Гонка: прогон ${i} из ${N}…`, raceD: 'Гонка завершена. Повторные конфигурации берутся из журнала замеров, поэтому шум одинаков для всех стратегий.',
  rH: ['стратегия', 'среднее лучшее, ГФЛОП/с', 'худший прогон', 'лучше сетки', 'от оптимума'], noOpt: 'нужен полный перебор',
  seeds: 'Прогонов на стратегию', fit: 'Обучить модель на замерах', fitR: (n, tr, te, rho) => `Обучено на ${tr} точках, проверено на ${te} отложенных. Ранговая корреляция на отложенных: ρ = ${rho}.`,
  fitNeed: n => `Нужно хотя бы 16 измеренных конфигураций при текущем размере; сейчас ${n}. Запустите настройку наверху.`,
  pred: 'предсказано', train: 'обучение', test: 'проверка', wt: 'Веса признаков (стандартизованных) в модели log t',
  noise: 'Замерить двух лидеров по 30 раз', noiseNeed: 'Сначала запустите настройку наверху: нужны две лучшие конфигурации.', noiseR: 'Замеряю…',
  nk: ['медиана A, мс', 'медиана B, мс', 'разброс A (IQR/медиана)', 'B быстрее A в'], ofRuns: 'доле пар',
  es: (cut, saved, wrong, N) => `В последнем прогоне наверху раннее отсечение (остановить замер, если первый же запуск в 1,5 раза медленнее лучшего) прервало бы ${cut} из ${N} ${pl(N, 'конфигурации', 'конфигураций', 'конфигураций')} и сэкономило бы ${saved} ${pl(saved, 'запуск', 'запуска', 'запусков')}. ${!wrong ? 'Ни одна из отсечённых конфигураций не оказалась бы лучшей.' : wrong === 1 ? 'Одна из отсечённых конфигураций оказалась бы лучшей.' : `${wrong} из отсечённых конфигураций ${pl(wrong, 'оказалась бы лучшей', 'оказались бы лучшими', 'оказались бы лучшими')}.`}`,
  esNeed: 'Здесь появится разбор раннего отсечения после прогона с политикой «медиана 5».',
  tr: 'Перенести пятёрку лучших', trNeed: n => `Нужно хотя бы пять конфигураций, измеренных при n = ${n}. Настройте этот размер наверху.`,
  trH: (a, b) => ['конфигурация', `ГФЛОП/с при n = ${a}`, `место`, `ГФЛОП/с при n = ${b}`, 'место'],
  trR: (a, b, p) => `Лучшая при n = ${a} даёт при n = ${b} ${p} % от лучшей из пятёрки.`,
  costNeed: 'Нажмите «Настроить» в начале страницы: цифры появятся после прогона.', ck: ['время замеров', 'выигрыш за вызов', 'вызовов до окупаемости', ''],
  costR: (s, n) => `Замеры при настройке заняли ${s} с.`,
  noRec: 'В этой сборке нет записи программы programs/08-matmul. Когда в runs/ появится файл 08-matmul_matmul.tsv, здесь встанут рядом версии на C из главы 8 и лучшая конфигурация, найденная на этой странице при n = 256.',
  recNeedJS: 'Настройте наверху размер n = 256, чтобы поставить вашу лучшую конфигурацию рядом с записью.',
  recCap: (n, dev) => `Синие: версии на C из главы 8 при n = ${n}, записаны${dev ? ' на ' + dev : ''}, один поток, если не указано иное. Красная: лучшая конфигурация JavaScript, найденная этой страницей при n = ${n}, в вашем браузере.`,
  jsBest: 'JS, лучшая найденная', logH: ['дата', 'n', 'браузер', 'конфигурация', 'ГФЛОП/с'], logNone: 'Журнал пуст: настройте ядро наверху.',
} : {
  strat: ['Grid', 'Random', 'Annealing', 'Model'], all: 'All four', go: 'Tune', stop: 'Stop', clr: 'Forget measurements',
  pol: ['1 run', 'median of 5', 'best of 3 batches'], measured: 'configurations measured', best: 'best, GFLOP/s', def: 'untuned, GFLOP/s', spd: 'speed-up', ttime: 'tuning time',
  axis: 'Axes', bsf: 'best so far', meas: 'measurement', gf: 'GFLOP/s', step: 'measurement number', untuned: 'untuned',
  start: 'Press Tune, and the page will generate, compile and time kernels in your browser.',
  running: (i, b, s) => `${s}: measurement ${i} of ${b}…`, done: (s, c, gf) => `${s}: best configuration ${c}, ${gf} GFLOP/s.`, stopped: 'Stopped.',
  cfg: c => `TI=${c[0]} TJ=${c[1]} TK=${c[2]} ${c[3]} U=${c[4]}`, wrong: 'WRONG RESULT', ok: 'result correct',
  one: 'Measure this configuration', oneR: (gf, ms, e) => `${gf} GFLOP/s (${ms} ms per product), difference from the reference ${e}.`,
  knobs: ['TI, tile of i', 'TJ, tile of j', 'TK, tile of k', 'loop order', 'U, unroll'],
  sweep: 'Sweep the whole space', sweepR: (i, N, s) => `Sweep: ${i} of ${N}, ${s} s so far…`, sweepD: (N, s, c, gf) => `All ${N} configurations measured in ${s} s. The optimum: ${c}, ${gf} GFLOP/s.`,
  sweepE: (N, s) => `About ${s} for ${N} configurations with the current measurement policy.`,
  cfgs: 'configurations', years: 'years', days: 'days', hours: 'hours', mins: 'minutes', secs: 'seconds', exTime: 'a sweep would take',
  race: 'Run the race', raceR: (i, N) => `Race: run ${i} of ${N}…`, raceD: 'Race finished. A configuration seen before is read from the measurement log, so every strategy sees the same noise.',
  rH: ['strategy', 'mean best, GFLOP/s', 'worst run', 'beats the grid', 'of the optimum'], noOpt: 'needs a full sweep',
  seeds: 'Runs per strategy', fit: 'Fit the model on the measurements', fitR: (n, tr, te, rho) => `Fitted on ${tr} points, checked on ${te} held out. Rank correlation on the held-out points: ρ = ${rho}.`,
  fitNeed: n => `Needs at least 16 configurations measured at the current size; there are ${n}. Run the tuner above.`,
  pred: 'predicted', train: 'training', test: 'held out', wt: 'Feature weights (standardised) in the model of log t',
  noise: 'Time the two leaders 30 times each', noiseNeed: 'Run the tuner above first: this needs the two best configurations.', noiseR: 'Timing…',
  nk: ['median A, ms', 'median B, ms', 'spread of A (IQR/median)', 'B faster than A in'], ofRuns: 'of the pairs',
  es: (cut, saved, wrong, N) => `In the last run above, early stopping (stop timing a configuration whose first run is already 1.5 times slower than the best) would have cut ${cut} of ${N} configurations short and saved ${saved} run${saved === 1 ? '' : 's'}. ${wrong ? `Of the configurations cut short, ${wrong} would have become the best.` : 'None of the configurations cut short would have become the best.'}`,
  esNeed: 'An analysis of early stopping appears here after a run with the "median of 5" policy.',
  tr: 'Transfer the top five', trNeed: n => `Needs at least five configurations measured at n = ${n}. Tune that size above.`,
  trH: (a, b) => ['configuration', `GFLOP/s at n = ${a}`, 'rank', `GFLOP/s at n = ${b}`, 'rank'],
  trR: (a, b, p) => `The best at n = ${a} reaches, at n = ${b}, ${p} % of the best of the five.`,
  costNeed: 'Press Tune at the top of the page: the figures appear after the run.', ck: ['measurement time', 'saved per call', 'calls to pay off', ''],
  costR: (s, n) => `Tuning took ${s} s of measurement.`,
  noRec: 'This build has no record of programs/08-matmul. When runs/ holds 08-matmul_matmul.tsv, this section sets the C versions of chapter 8 beside the best configuration this page finds at n = 256.',
  recNeedJS: 'Tune n = 256 above to set your best configuration beside the record.',
  recCap: (n, dev) => `Blue: C versions of chapter 8 at n = ${n}, recorded${dev ? ' on ' + dev : ''}, one thread unless marked. Red: the best JavaScript configuration this page has found at n = ${n}, in your browser.`,
  jsBest: 'JS, best found', logH: ['date', 'n', 'browser', 'configuration', 'GFLOP/s'], logNone: 'The log is empty: tune a kernel above.',
};

/* ---------- the space ---------- */
const ORD = ['ijk', 'ikj', 'jik', 'jki', 'kij', 'kji'];
const SP = [[4, 8, 16, 32, 64, 128], [8, 16, 32, 64, 128, 256], [4, 8, 16, 32, 64, 128], ORD, [1, 2, 4, 8]];
const NS = [128, 256], DEF = [5, 5, 5, 0, 0];
const SIZE = SP.reduce((s, v) => s * v.length, 1);
const key = c => c.join('');
const vals = c => c.map((x, d) => SP[d][x]);
const cfgText = c => L.cfg(vals(c));
const tiles = (c, n) => ({i: Math.min(SP[0][c[0]], n), j: Math.min(SP[1][c[1]], n), k: Math.min(SP[2][c[2]], n)});

/* The kernel for one configuration: tile loops and point loops in the chosen order, the middle
   point loop unrolled by U and jammed into the innermost one, loads that do not depend on the
   innermost index hoisted out of it, and products that update the same C element summed in one
   statement. n and the tiles are constants in the source, as a JIT specialises them. */
function gen(c, n) {
  const T = tiles(c, n), o = SP[3][c[3]].split(''), [vo, vm, vi] = o, U = Math.min(SP[4][c[4]], T[vm]);
  const out = [`function mm(A, B, C) {   // ${cfgText(c)}, n = ${n}`, '  C.fill(0);'];
  let d = 1; const p = s => out.push('  '.repeat(d) + s);
  for (const v of o) { p(`for (let ${v}0 = 0; ${v}0 < ${n}; ${v}0 += ${T[v]})`); d++; }
  p(`for (let ${vo} = ${vo}0; ${vo} < ${vo}0 + ${T[vo]}; ${vo}++)`); d++;
  p(`for (let ${vm} = ${vm}0; ${vm} < ${vm}0 + ${T[vm]}; ${vm}${U > 1 ? ' += ' + U : '++'}) {`); d++;
  const ex = (v, u) => v === vm && u ? `(${v} + ${u})` : v;
  const idx = (r, q, u) => `${ex(r, u)} * ${n} + ${ex(q, u)}`;
  const loads = new Map(), hoist = [], inner = [], acc = new Map(), cnt = {A: 0, B: 0};
  const ld = (arr, r, q, u) => {
    const s = `${arr}[${idx(r, q, u)}]`;
    if (!loads.has(s)) { const nm = arr.toLowerCase() + cnt[arr]++; loads.set(s, nm); (r === vi || q === vi ? inner : hoist).push(`const ${nm} = ${s};`); }
    return loads.get(s);
  };
  for (let u = 0; u < U; u++) {
    const a = ld('A', 'i', 'k', u), b = ld('B', 'k', 'j', u), t = idx('i', 'j', u);
    if (!acc.has(t)) acc.set(t, []);
    acc.get(t).push(`${a} * ${b}`);
  }
  const tg = [...acc.keys()];
  if (vi === 'k') tg.forEach((t, q) => p(`let s${q} = C[${t}];`));
  hoist.forEach(p);
  p(`for (let ${vi} = ${vi}0; ${vi} < ${vi}0 + ${T[vi]}; ${vi}++) {`); d++;
  inner.forEach(p);
  tg.forEach((t, q) => p(vi === 'k' ? `s${q} += ${acc.get(t).join(' + ')};` : `C[${t}] += ${acc.get(t).join(' + ')};`));
  d--; p('}');
  if (vi === 'k') tg.forEach((t, q) => p(`C[${t}] = s${q};`));
  d--; p('}');
  out.push('}');
  return out.join('\n');
}

/* ---------- data and measurement ---------- */
const DATA = {};
function data(n) {
  if (DATA[n]) return DATA[n];
  let s = 12345;
  const rnd = () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 2 ** 31 - 1; };
  const A = Float32Array.from({length: n * n}, rnd), B = Float32Array.from({length: n * n}, rnd), C = new Float32Array(n * n), R = new Float64Array(n * n);
  for (let i = 0; i < n; i++) for (let k = 0; k < n; k++) { const a = A[i * n + k]; for (let j = 0; j < n; j++) R[i * n + j] += a * B[k * n + j]; }
  return (DATA[n] = {A, B, C, R});
}
const FN = new Map();
function kernel(c, n) { const k = n + ':' + key(c); if (!FN.has(k)) FN.set(k, new Function(gen(c, n) + '\nreturn mm;')()); return FN.get(k); }
const DB = {};   // the measurement log: DB[n|policy] = Map(key -> record)
const db = (n, pol) => DB[n + '|' + pol] || (DB[n + '|' + pol] = new Map());
const median = a => { const s = a.slice().sort((x, y) => x - y), m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };

/* One sample is a batch of back-to-back calls lasting about 4 ms, so that the browser's coarse
   timer (often 0.1 ms or worse) does not dominate; loops are bounded by counts, not by time. */
function calib(f, D) { f(D.A, D.B, D.C); const t0 = performance.now(); f(D.A, D.B, D.C); const t1 = performance.now() - t0; return Math.max(1, Math.min(200, Math.ceil(4 / Math.max(t1, 0.02)))); }
function sample(f, D, reps) { const t0 = performance.now(); for (let r = 0; r < reps; r++) f(D.A, D.B, D.C); return (performance.now() - t0) / reps / 1000; }
function measure(c, n, pol) {
  const log = db(n, pol), k = key(c);
  if (log.has(k)) return {...log.get(k), cached: true};
  const w0 = performance.now(), D = data(n), f = kernel(c, n);
  f(D.A, D.B, D.C);
  let err = 0; for (let i = 0; i < D.R.length; i++) { const e = Math.abs(D.C[i] - D.R[i]); if (e > err) err = e; }
  const reps = calib(f, D);
  let t, samples = [];
  if (pol === 2) t = window.G.timeCPU(() => f(D.A, D.B, D.C));
  else { for (let q = 0; q < (pol === 0 ? 1 : 5); q++) samples.push(sample(f, D, reps)); t = median(samples); }
  t = Math.max(t, 1e-7);   // a timer that did not advance (a throttled or virtual clock)
  const r = {c, t, gf: 2 * n ** 3 / t / 1e9, err, samples, reps, cost: (performance.now() - w0) / 1000};
  log.set(k, r);
  return r;
}
const tick = () => new Promise(r => setTimeout(r, 0));

/* ---------- search strategies: ask (next) and tell ---------- */
function rng(seed) { let a = seed >>> 0 || 1; return () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
function gridLevels(budget, R) {
  const lv = SP.map(() => 1); let prod = 1, grew = true;
  while (grew) { grew = false; for (let d = 0; d < SP.length; d++) if (lv[d] < SP[d].length && prod / lv[d] * (lv[d] + 1) <= budget) { prod = prod / lv[d] * (lv[d] + 1); lv[d]++; grew = true; } }
  /* evenly spread from a random offset; the loop order is a category with no natural order, so its
     values are taken from a random permutation */
  return lv.map((k, d) => {
    const u = R(), perm = SP[d].map((_, i) => i);
    if (d === 3) for (let i = perm.length - 1; i > 0; i--) { const j = Math.floor(R() * (i + 1)); [perm[i], perm[j]] = [perm[j], perm[i]]; }
    return Array.from({length: k}, (_, j) => perm[Math.floor((j + u) * SP[d].length / k)]);
  });
}
function strategy(kind, budget, seed, n) {
  const R = rng(seed * 7919 + kind), seen = new Set(), hist = [];
  const rand = () => SP.map(v => Math.floor(R() * v.length));
  const fresh = () => { for (let t = 0; t < 500; t++) { const c = rand(); if (!seen.has(key(c))) return c; } return null; };
  const neigh = c => { const x = c.slice(), d = Math.floor(R() * SP.length); if (d === 3) x[3] = (x[3] + 1 + Math.floor(R() * 5)) % 6; else x[d] = Math.max(0, Math.min(SP[d].length - 1, x[d] + (R() < 0.5 ? -1 : 1))); return x; };
  const S = {hist, seen, tell(c, t) { hist.push({c, t}); this.told && this.told(c, t); }};
  if (kind === 0) {   // grid: as many evenly spread values per knob as the budget allows, measured in lexicographic order
    const lv = gridLevels(budget, R), pts = [];
    const rec = (d, c) => { if (d === SP.length) { pts.push(c.slice()); return; } for (const v of lv[d]) { c[d] = v; rec(d + 1, c); } };
    rec(0, []);
    let i = 0; S.next = () => i < pts.length ? pts[i++] : null; S.points = pts.length;
  } else if (kind === 1) S.next = fresh;
  else if (kind === 2) {   // simulated annealing over neighbours: one knob moved one step
    let cur = null, curT = 0;
    S.next = () => { if (!cur) return fresh(); for (let t = 0; t < 40; t++) { const x = neigh(cur); if (!seen.has(key(x))) return x; } return fresh(); };
    S.told = (c, t) => { const T = 0.35 * (1 - hist.length / budget) + 0.02; if (!cur || t < curT || R() < Math.exp(-(Math.log(t) - Math.log(curT)) / T)) { cur = c; curT = t; } };
  } else {   // a cost model: random start, then rounds of fit, score many candidates, measure the predicted best
    const init = Math.max(8, Math.round(budget / 4)); let queue = [];
    S.next = () => {
      if (hist.length < init) return fresh();
      if (!queue.length) {
        const m = fitModel(hist.map(h => ({c: h.c, t: h.t})), n);
        const cand = new Map();
        for (let t = 0; t < 600; t++) { const c = rand(); if (!seen.has(key(c))) cand.set(key(c), c); }
        hist.slice().sort((a, b) => a.t - b.t).slice(0, 4).forEach(h => { for (let t = 0; t < 30; t++) { const x = neigh(h.c); if (!seen.has(key(x))) cand.set(key(x), x); } });
        const sc = [...cand.values()].map(c => ({c, p: m.predict(c)})).sort((a, b) => a.p - b.p);
        queue = sc.slice(0, 3).map(s => s.c);
        const ex = fresh(); if (ex && !queue.some(q => key(q) === key(ex))) queue.push(ex);   // one random point per round keeps exploring
      }
      let c = queue.shift(); while (c && seen.has(key(c))) c = queue.shift();
      return c || fresh();
    };
  }
  const nx = S.next; S.next = () => { const c = nx(); if (c) seen.add(key(c)); return c; };
  return S;
}

/* ---------- the cost model: ridge regression of log time on hand-made features ---------- */
const FNAMES = ['log TI', 'log TJ', 'log TK', 'log U', '(log U)²', '(log TI)²', '(log TJ)²', '(log TK)²', 'log footprint', 'footprint > 32 KiB', 'footprint > 256 KiB',
  'i innermost', 'j innermost', 'k innermost', 'i middle', 'j middle', 'k middle', 'log inner tile', 'log U · j inner', 'log U · k inner'];
function feat(c, n) {
  const T = tiles(c, n), o = ORD[c[3]], U = Math.min(SP[4][c[4]], T[o[1]]);
  const li = Math.log2(T.i), lj = Math.log2(T.j), lk = Math.log2(T.k), lu = Math.log2(U), fp = Math.log2(4 * (T.i * T.k + T.k * T.j + T.i * T.j));
  return [li, lj, lk, lu, lu * lu, li * li, lj * lj, lk * lk, fp, Math.max(0, fp - 15), Math.max(0, fp - 18),
    +(o[2] === 'i'), +(o[2] === 'j'), +(o[2] === 'k'), +(o[1] === 'i'), +(o[1] === 'j'), +(o[1] === 'k'), Math.log2(T[o[2]]), lu * (o[2] === 'j'), lu * (o[2] === 'k')];
}
function solve(A, b) {   // Gaussian elimination with partial pivoting
  const n = b.length, M = A.map((r, i) => [...r, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    const v = M[c][c] || 1e-12;
    for (let r = 0; r < n; r++) if (r !== c) { const f = M[r][c] / v; for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k]; }
  }
  return M.map((r, i) => r[n] / (r[i] || 1e-12));
}
function fitModel(pts, n, lambda = 1) {
  const X = pts.map(p => feat(p.c, n)), y = pts.map(p => Math.log(p.t)), F = X[0].length, N = X.length;
  const mu = Array.from({length: F}, (_, j) => X.reduce((s, r) => s + r[j], 0) / N);
  const sd = Array.from({length: F}, (_, j) => Math.sqrt(X.reduce((s, r) => s + (r[j] - mu[j]) ** 2, 0) / N) || 1);
  const ym = y.reduce((s, v) => s + v, 0) / N;
  const Z = X.map(r => r.map((v, j) => (v - mu[j]) / sd[j]));
  const A = Array.from({length: F}, (_, i) => Array.from({length: F}, (_, j) => Z.reduce((s, r) => s + r[i] * r[j], 0) + (i === j ? lambda : 0)));
  const b = Array.from({length: F}, (_, i) => Z.reduce((s, r, k) => s + r[i] * (y[k] - ym), 0));
  const w = solve(A, b);
  return {w, predict: c => ym + feat(c, n).reduce((s, v, j) => s + w[j] * (v - mu[j]) / sd[j], 0)};
}
function spearman(a, b) {
  const rank = v => { const o = v.map((x, i) => [x, i]).sort((p, q) => p[0] - q[0]), r = []; o.forEach((p, i) => { r[p[1]] = i; }); return r; };
  const ra = rank(a), rb = rank(b), n = a.length, m = (n - 1) / 2;
  let sxy = 0, sxx = 0, syy = 0; for (let i = 0; i < n; i++) { sxy += (ra[i] - m) * (rb[i] - m); sxx += (ra[i] - m) ** 2; syy += (rb[i] - m) ** 2; }
  return sxy / Math.sqrt(sxx * syy);
}

/* ---------- drawing helpers ---------- */
// the notebook design (docs/preview) draws hairline axes and rounded marks without black frames
const NB = document.documentElement.dataset.style === 'notebook';
const AXW = NB ? 1 : 3, MK = NB ? 'var(--halo)' : 'var(--ln)';
const SC = ['var(--ink)', 'var(--y)', 'var(--r)', 'var(--b)'], DASH = ['6 5', '', '', ''];
function axes(W, H, m, xmax, ymax, xl, yl) {
  let s = `<line x1="${m.l}" y1="${H - m.b}" x2="${W - m.r}" y2="${H - m.b}" stroke="var(--ln)" stroke-width="${AXW}"/><line x1="${m.l}" y1="${m.t}" x2="${m.l}" y2="${H - m.b}" stroke="var(--ln)" stroke-width="${AXW}"/>`;
  const yt = niceTicks(ymax), xt = niceTicks(xmax);
  yt.forEach(v => { const y = H - m.b - v / ymax * (H - m.t - m.b); s += `<line x1="${m.l}" y1="${y}" x2="${W - m.r}" y2="${y}" stroke="var(--ln2)" stroke-width="1"/><text class="ax" x="${m.l - 6}" y="${y + 4}" text-anchor="end">${nf(v, v < 10 && v % 1 ? 1 : 0)}</text>`; });
  xt.forEach(v => { const x = m.l + v / xmax * (W - m.l - m.r); s += `<text class="ax" x="${x}" y="${H - m.b + 18}" text-anchor="middle">${nf(v)}</text>`; });
  s += `<text class="ax" x="${W - m.r}" y="${H - m.b + 38}" text-anchor="end">${xl}</text><text class="ax" x="${m.l - 40}" y="${m.t - 16}">${yl}</text>`;
  return s;
}
function niceTicks(mx) { if (!(mx > 0 && isFinite(mx))) return [0]; const st = [0.5, 1, 2, 5, 10, 20, 25, 50, 100, 200, 500, 1000, 2000, 5000]; const s = st.find(v => mx / v <= 5) || mx / 4; const r = []; for (let v = 0; v <= mx + 1e-9; v += s) r.push(+v.toFixed(6)); return r; }
function legend(kds, right, dashed) {   // right-aligned, wrapping onto a second row when the chart is narrow
  const lab = kd => kd < 0 ? dashed : L.strat[kd];
  if (dashed) kds = [...kds, -1];
  const w = kds.map(kd => 28 + lab(kd).length * 8.4), rows = [[]];
  let used = 0;
  kds.forEach((kd, i) => { if (used + w[i] > right - 6 && rows[rows.length - 1].length) { rows.push([]); used = 0; } rows[rows.length - 1].push(i); used += w[i]; });
  let s = '';
  rows.forEach((r, ri) => {
    let x = right - r.reduce((a, i) => a + w[i], 0);
    r.forEach(i => { const kd = kds[i], y = 4 + ri * 19;
      s += kd < 0 ? `<line x1="${x}" x2="${x + 14}" y1="${y + 7}" y2="${y + 7}" stroke="var(--mut)" stroke-width="2" stroke-dasharray="3 4"/>` : (NB ? `<rect x="${x}" y="${y + 1}" width="12" height="12" rx="3" fill="${SC[kd]}"/>` : `<rect x="${x}" y="${y}" width="14" height="14" fill="${SC[kd]}" stroke="var(--ln)" stroke-width="2"/>`);
      s += `<text x="${x + 19}" y="${y + 12}" font-size="13">${lab(kd)}</text>`; x += w[i]; });
  });
  return s;
}
const fmtS = s => s < 60 ? nf(s, s < 10 ? 1 : 0) + (ru ? ' с' : ' s') : nf(s / 60, 1) + (ru ? ' мин' : ' min');

/* ---------- hero: the tuner ---------- */
let kind = 2, n = 128, pol = 1, budget = 32, busy = false, stopF = false;
const RUNS = {};   // last run of each strategy at the current size and policy: [{gf, best}]
let lastHist = null, lastDef = null, curKd = 2;
seg($('st'), L.strat, kind, i => { kind = i; });
seg($('sz'), NS.map(v => 'n = ' + v), 0, i => { n = NS[i]; redrawAll(); });
seg($('pol'), L.pol, pol, i => { pol = i; redrawAll(); });
const budUnit = () => { $('budU').textContent = ru ? pl(budget, 'замер', 'замера', 'замеров') : budget === 1 ? 'measurement' : 'measurements'; };
$('bud').oninput = () => { budget = +$('bud').value; $('budV').textContent = budget; budUnit(); };
$('go').textContent = L.go; $('all').textContent = L.all; $('stop').textContent = L.stop; $('clr').textContent = L.clr;
const lock = on => { busy = on; ['go', 'all', 'clr', 'race', 'sweep', 'one', 'noiseB', 'trB'].forEach(id => { if ($(id)) $(id).disabled = on; }); $('stop').disabled = !on; };
lock(false);
$('stop').onclick = () => { stopF = true; };
$('clr').onclick = () => { for (const k in DB) delete DB[k]; for (const k in RUNS) delete RUNS[k]; lastHist = null; redrawAll(); $('cap').textContent = L.start; };

async function tuneOne(kd, seed, onStep) {
  const S = strategy(kd, budget, seed, n), hist = [];
  while (hist.length < budget && !stopF) {
    const c = S.next(); if (!c) break;
    const r = measure(c, n, pol);
    S.tell(c, r.t); hist.push(r);
    if (onStep) onStep(hist, S);
    if (!r.cached) await tick(); else if (hist.length % 8 === 0) await tick();
  }
  return hist;
}
const runKey = () => n + '|' + pol;
async function hero(kinds) {
  if (busy) return; lock(true); stopF = false;
  lastDef = measure(DEF, n, pol);
  for (const kd of kinds) {
    if (stopF) break;
    curKd = kd;
    const hist = await tuneOne(kd, 1, h => { (RUNS[runKey()] = RUNS[runKey()] || {})[kd] = curve(h); lastHist = h; $('cap').textContent = L.running(h.length, budget, L.strat[kd]); if (!RM) drawHero(); });
    if (hist.length) { lastHist = hist; const b = bestOf(hist); $('cap').textContent = L.done(L.strat[kd], cfgText(b.c), nf(b.gf, 2)); saveBest(b); }
  }
  if (stopF) $('cap').textContent = L.stopped;
  lock(false); redrawAll();
}
const bestOf = h => h.reduce((b, r) => r.err < 1e-3 && (!b || r.gf > b.gf) ? r : b, null);
function curve(h) { let b = 0; return h.map(r => { b = Math.max(b, r.gf); return {gf: r.gf, best: b}; }); }
$('go').onclick = () => hero([kind]);
$('all').onclick = () => hero([0, 1, 2, 3]);
{ const gate = document.createElement('p'); gate.className = 'gated'; gate.id = 'allGate';
  const show = () => { $('all').hidden = false; gate.remove(); };
  if (!answered('p-grid')) {
    $('all').hidden = true;
    gate.innerHTML = `<span>${ru ? 'Сравнение всех четырёх стратегий отвечает на' : 'Comparing all four strategies answers'} <a href="#p-grid">${ru ? 'вопрос «Предскажите»' : 'the Predict'}</a> ${ru ? 'ниже, поэтому сначала ответьте на него.' : 'below, so answer it first.'}</span> <button class="btn sm" type="button">${esc(t('showAnyway'))}</button>`;
    gate.querySelector('button').onclick = show; $('goRow').after(gate);
    document.addEventListener('predicted', e => { if (e.detail === 'p-grid') show(); });
  } }

function drawHero() {
  const svg = $('cS'), W = svg.clientWidth || 600, H = svg.clientHeight || 320, m = {l: 46, r: 14, t: 64, b: 44};
  const runs = RUNS[runKey()] || {}, log = db(n, pol);
  const all = Object.values(runs).flat(), def = log.get(key(DEF));
  const ymax = Math.max(1, ...all.map(p => p.gf), def ? def.gf : 0) * 1.12, xmax = Math.max(budget, ...Object.values(runs).map(r => r.length));
  const X = i => m.l + i / xmax * (W - m.l - m.r), Y = v => H - m.b - v / ymax * (H - m.t - m.b);
  let s = axes(W, H, m, xmax, ymax, L.step, L.gf);
  if (def) s += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(def.gf)}" y2="${Y(def.gf)}" stroke="var(--mut)" stroke-width="2" stroke-dasharray="3 4"/>`;
  for (const kd of [0, 1, 2, 3]) {
    const r = runs[kd]; if (!r || !r.length) continue;
    if (lastHist && kd === curKd) r.forEach((p, i) => { s += `<circle cx="${X(i + 1)}" cy="${Y(p.gf)}" r="3.5" fill="${SC[kd]}" stroke="${MK}" stroke-width="1" opacity=".75"/>`; });
    let d = ''; r.forEach((p, i) => { d += `${i ? 'L' : 'M'}${X(i + 1)},${Y(p.best)}${i + 1 < r.length ? ` H${X(i + 2)}` : ''}`; });
    s += `<path d="${d}" fill="none" stroke="${SC[kd]}" stroke-width="${kd === 1 ? 5 : 4}" stroke-dasharray="${DASH[kd]}"/>`;
  }
  s += legend([0, 1, 2, 3].filter(kd => runs[kd]), W - m.r, def ? L.untuned : '');
  svg.innerHTML = s;
  drawHeat(); kv();
}
// the map opens on TI × TJ: order × U, the two knobs the Predict's explanation names, would hint at its answer
let axSel = 1;
const AXES = [[3, 4], [0, 1], [0, 2], [1, 2], [2, 4]];
const AN = ['TI', 'TJ', 'TK', ru ? 'порядок' : 'order', 'U'];
seg($('ax'), AXES.map(a => `${AN[a[0]]} × ${AN[a[1]]}`), axSel, i => { axSel = i; drawHeat(); });
function drawHeat() {
  const svg = $('hS'), [dx, dy] = AXES[axSel], log = [...db(n, pol).values()].filter(r => r.err < 1e-3);
  const W = svg.clientWidth || 500, cols = SP[dx].length, rows = SP[dy].length, ml = 52, mt = 26;
  const cw = Math.max(22, Math.min(64, (W - ml - 8) / cols)), ch = Math.min(40, cw * 0.75), H = mt + rows * ch + 46;
  svg.setAttribute('height', H); svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  const cell = {}; log.forEach(r => { const k = r.c[dx] + ',' + r.c[dy]; if (!cell[k] || r.gf > cell[k].gf) cell[k] = r; });
  const g = Object.values(cell).map(r => Math.log(r.gf)), lo = Math.min(...g), hi = Math.max(...g);
  let s = '';
  for (let y = 0; y < rows; y++) for (let x = 0; x < cols; x++) {
    const r = cell[x + ',' + y], X = ml + x * cw, Y = mt + y * ch;
    if (!r) { s += `<rect x="${X}" y="${Y}" width="${cw - 3}" height="${ch - 3}" fill="${NB ? 'var(--card)' : 'var(--off)'}"${NB ? ' rx="4"' : ''}/>`; continue; }
    const f = hi > lo ? (Math.log(r.gf) - lo) / (hi - lo) : 1;
    s += `<rect x="${X}" y="${Y}" width="${cw - 3}" height="${ch - 3}"${NB ? ' rx="4"' : ''} style="fill:color-mix(in srgb, var(--b) ${Math.round(f * 100)}%, var(--r))"><title>${esc(cfgText(r.c))}: ${nf(r.gf, 2)} GFLOP/s</title></rect>`;
    if (cw > 34) s += `<text x="${X + (cw - 3) / 2}" y="${Y + ch / 2 + 3}" text-anchor="middle" font-size="13" font-family="var(--mono)" fill="var(--on)" pointer-events="none">${nf(r.gf, 1)}</text>`;
  }
  SP[dx].forEach((v, x) => { s += `<text class="ax" x="${ml + x * cw + (cw - 3) / 2}" y="${mt + rows * ch + 16}" text-anchor="middle">${v}</text>`; });
  SP[dy].forEach((v, y) => { s += `<text class="ax" x="${ml - 6}" y="${mt + y * ch + ch / 2 + 2}" text-anchor="end">${v}</text>`; });
  s += `<text class="ax" x="2" y="${mt - 10}">${AN[dy]} ↓</text><text class="ax" x="${ml + cols * cw / 2}" y="${mt + rows * ch + 36}" text-anchor="middle">${AN[dx]} →</text>`;
  svg.innerHTML = s;
  $('hC').textContent = ru ? `Каждая клетка показывает лучший замер среди конфигураций с этими двумя значениями. Синее быстрее, красное медленнее, пустые клетки не измерены. Измерено ${log.length} из ${SIZE}.` : `Each cell shows the best measurement among configurations with these two values. Blue is faster, red slower, and empty cells are unmeasured. ${log.length} of ${SIZE} measured.`;
}
function kv() {
  const log = [...db(n, pol).values()], def = db(n, pol).get(key(DEF)), b = bestOf(log);
  const tt = lastHist ? lastHist.reduce((s, r) => s + r.cost, 0) : 0;
  $('kv').innerHTML = [[log.length, L.measured], [b ? nf(b.gf, 2) : '–', L.best], [def ? nf(def.gf, 2) : '–', L.def], [b && def ? '×' + nf(b.gf / def.gf, 2) : '–', L.spd], [lastHist ? fmtS(tt) : '–', L.ttime]]
    .map(a => `<div><b>${a[0]}</b>${a[1]}</div>`).join('');
}
function redrawAll() { if (typeof gpuView === 'function') safe(gpuView); safe(drawHero); safe(costView); safe(esView); safe(recView); safe(logView); safe(sweepEst); }
new ResizeObserver(() => safe(drawHero)).observe($('cF'));
$('cap').textContent = L.start;
$('budV').textContent = budget; budUnit();

/* ---------- one configuration and its code ---------- */
const cur = [3, 3, 2, 1, 2];
$('knobs').innerHTML = SP.map((v, d) => `<div><label class="lbl" for="k${d}">${L.knobs[d]}</label><select id="k${d}">${v.map((x, i) => `<option value="${i}"${i === cur[d] ? ' selected' : ''}>${x}</option>`).join('')}</select></div>`).join('');
SP.forEach((_, d) => { $('k' + d).onchange = () => { cur[d] = +$('k' + d).value; showCode(); }; });
function showCode() { $('code').textContent = gen(cur, n); $('oneR').textContent = ''; }
$('one').textContent = L.one;
$('one').onclick = () => { if (busy) return; const r = measure(cur, n, pol); $('oneR').innerHTML = `${esc(L.oneR(nf(r.gf, 2), nf(r.t * 1e3, 2), r.err.toExponential(1)))} <span class="tag live">${ru ? 'вживую, ваш браузер' : 'live, your browser'}</span>`; redrawAll(); };
safe(showCode);
$('spN').textContent = nf(SIZE); if ($('spU')) $('spU').textContent = pl(SIZE, 'конфигурация', 'конфигурации', 'конфигураций');

/* ---------- how big real spaces are ---------- */
const binom = (a, b) => { let r = 1; for (let i = 1; i <= b; i++) r = r * (a - b + i) / i; return r; };
function exhaust() {
  const p = +$('exN').value, lv = +$('exL').value, sec = 10 ** +$('exT').value, N = 2 ** p;
  const splits = binom(p + lv - 1, lv - 1), total = splits ** 3 * 6 ** lv * 4 * 2, t = total * sec;
  $('exNV').textContent = N; $('exLV').textContent = lv; $('exTV').textContent = sec < 1 ? nf(sec * 1000) + (ru ? ' мс' : ' ms') : nf(sec, 0) + (ru ? ' с' : ' s');
  const big = v => { if (v < 1e6) return nf(v); const [m, e] = v.toExponential(1).split('e+'); return `${ru ? m.replace('.', ',') : m}·10<sup>${e}</sup>`; };
  const tm = t > 3.15e7 ? [big(t / 3.15e7), L.years] : t > 86400 ? [nf(t / 86400, 1), L.days] : t > 3600 ? [nf(t / 3600, 1), L.hours] : t > 60 ? [nf(t / 60, 1), L.mins] : [nf(t, 1), L.secs];
  $('exK').innerHTML = [[big(splits), ru ? 'разбиений одного цикла' : 'ways to split one loop'], [big(total), L.cfgs], [tm[0] + ' ' + tm[1], L.exTime]].map(a => `<div><b>${a[0]}</b>${a[1]}</div>`).join('');
  $('exF').innerHTML = ru
    ? `${nf(N)} = 2<sup>${p}</sup> раскладывается в произведение ${lv} степеней двойки ${big(splits)} способами (сочетания C(${p + lv - 1}, ${lv - 1})); три цикла: ${big(splits)}³; порядок трёх циклов на каждом из ${lv} уровней: 6<sup>${lv}</sup>; развёртка 4 варианта; векторизовать или нет: 2.`
    : `${nf(N)} = 2<sup>${p}</sup> splits into ${lv} power-of-two factors in ${big(splits)} ways (the binomial C(${p + lv - 1}, ${lv - 1})); three loops: ${big(splits)}³; an order of the three loops at each of ${lv} levels: 6<sup>${lv}</sup>; four unroll factors; vectorise or not: 2.`;
}
['exN', 'exL', 'exT'].forEach(id => $(id).addEventListener('input', () => safe(exhaust)));
safe(exhaust);
function sweepEst() {
  const log = [...db(n, pol).values()].filter(r => !r.cached), c = log.length ? log.reduce((s, r) => s + r.cost, 0) / log.length : (pol === 2 ? 0.45 : n === 128 ? 0.02 : 0.15);
  $('swE').textContent = L.sweepE(nf(SIZE), fmtS(c * SIZE));
}
$('sweep').textContent = L.sweep;
$('sweep').onclick = async () => {
  if (busy) return; lock(true); stopF = false;
  const t0 = performance.now(); let i = 0;
  for (let a = 0; a < SIZE && !stopF; a++) {
    let r = a; const c = SP.map(v => { const x = r % v.length; r = Math.floor(r / v.length); return x; });
    const m = measure(c, n, pol); i++;
    if (!m.cached) { if (i % 4 === 0) { $('swP').textContent = L.sweepR(i, SIZE, nf((performance.now() - t0) / 1000, 0)); await tick(); } }
    if (i % 200 === 0) { safe(drawHeat); await tick(); }
  }
  const b = bestOf([...db(n, pol).values()]);
  $('swP').textContent = stopF ? L.stopped : L.sweepD(nf(SIZE), nf((performance.now() - t0) / 1000, 0), cfgText(b.c), nf(b.gf, 2));
  lock(false); redrawAll(); safe(raceTable);
};

/* ---------- the race: every strategy, several seeds, the same budget ---------- */
let seeds = 5, RACE = null;
seg($('rs'), ['3', '5', '10'], 1, i => { seeds = [3, 5, 10][i]; });
$('race').textContent = L.race;
$('race').onclick = async () => {
  if (busy) return; lock(true); stopF = false;
  const res = {0: [], 1: [], 2: [], 3: []}, N = 4 * seeds; let i = 0;
  for (const kd of [0, 1, 2, 3]) for (let s = 1; s <= seeds && !stopF; s++) {
    $('rP').textContent = L.raceR(++i, N);
    const h = await tuneOne(kd, s + 100);
    res[kd].push(curve(h));
  }
  RACE = {res, n, pol, budget};
  $('rP').textContent = stopF ? L.stopped : L.raceD;
  lock(false); redrawAll(); safe(drawRace); safe(raceTable);
};
function drawRace() {
  const svg = $('rS'), W = svg.clientWidth || 600, H = svg.clientHeight || 300, m = {l: 46, r: 14, t: 64, b: 44};
  if (!RACE) { svg.innerHTML = `<text x="${W / 2}" y="${H / 2}" text-anchor="middle" fill="var(--mut)">${ru ? 'Здесь будут средние кривые после гонки.' : 'Mean curves appear here after a race.'}</text>`; return; }
  const mean = rs => { const len = Math.max(...rs.map(r => r.length)); return Array.from({length: len}, (_, i) => { const v = rs.map(r => (r[Math.min(i, r.length - 1)] || {best: 0}).best); return v.reduce((a, b) => a + b, 0) / v.length; }); };
  const curves = [0, 1, 2, 3].map(k => RACE.res[k].length ? mean(RACE.res[k]) : []);
  const ymax = Math.max(1, ...curves.flat()) * 1.12, xmax = RACE.budget;
  const X = i => m.l + i / xmax * (W - m.l - m.r), Y = v => H - m.b - v / ymax * (H - m.t - m.b);
  let s = axes(W, H, m, xmax, ymax, L.step, (ru ? 'среднее лучшее, ' : 'mean best, ') + L.gf);
  curves.forEach((c, k) => { if (!c.length) return; s += `<path d="${c.map((v, i) => `${i ? 'L' : 'M'}${X(i + 1)},${Y(v)}`).join('')}" fill="none" stroke="${SC[k]}" stroke-width="${k === 1 ? 5 : 4}" stroke-dasharray="${DASH[k]}"/>`; });
  s += legend([0, 1, 2, 3], W - m.r);
  svg.innerHTML = s;
}
function raceTable() {
  if (!RACE) { $('rT').innerHTML = ''; return; }
  const fin = k => RACE.res[k].map(r => r.length ? r[r.length - 1].best : 0), g = fin(0);
  const full = db(RACE.n, RACE.pol).size >= SIZE, opt = full ? bestOf([...db(RACE.n, RACE.pol).values()]).gf : 0;
  $('rT').innerHTML = `<thead><tr>${L.rH.map((h, i) => `<th${i ? ' class="n"' : ''}>${h}</th>`).join('')}</tr></thead><tbody>${[0, 1, 2, 3].map(k => {
    const f = fin(k); if (!f.length) return '';
    const mean = f.reduce((a, b) => a + b, 0) / f.length;
    return `<tr><td>${L.strat[k]}</td><td class="n">${nf(mean, 2)}</td><td class="n">${nf(Math.min(...f), 2)}</td><td class="n">${k ? `${f.filter((v, i) => v > (g[i] || 0)).length} / ${Math.min(f.length, g.length)}` : '–'}</td><td class="n">${full ? nf(mean / opt * 100, 0) + ' %' : L.noOpt}</td></tr>`;
  }).join('')}</tbody>`;
}
new ResizeObserver(() => safe(drawRace)).observe($('rF'));

/* ---------- the cost model on the measurements ---------- */
$('fit').textContent = L.fit;
$('fit').onclick = () => safe(fitView);
function fitView() {
  const pts = [...db(n, pol).values()].filter(r => r.err < 1e-3);
  if (pts.length < 16) { $('fitR').textContent = L.fitNeed(pts.length); fitEmpty(); $('mw').innerHTML = ''; return; }
  const R = rng(pts.length), sh = pts.map(p => [R(), p]).sort((a, b) => a[0] - b[0]).map(x => x[1]), cut = Math.round(sh.length * 0.7);
  const tr = sh.slice(0, cut), te = sh.slice(cut), m = fitModel(tr, n);
  const P = p => 2 * n ** 3 / Math.exp(m.predict(p.c)) / 1e9;
  const rho = spearman(te.map(p => p.gf), te.map(P));
  $('fitR').textContent = L.fitR(pts.length, tr.length, te.length, nf(rho, 2));
  const svg = $('mS'), W = svg.clientWidth || 500, H = svg.clientHeight || 300, mg = {l: 46, r: 14, t: 40, b: 44};
  const mx = Math.max(...pts.map(p => p.gf), ...pts.map(P)) * 1.08;
  const X = v => mg.l + v / mx * (W - mg.l - mg.r), Y = v => H - mg.b - v / mx * (H - mg.t - mg.b);
  let s = axes(W, H, mg, mx, mx, (ru ? 'измерено, ' : 'measured, ') + L.gf, L.pred + ', ' + L.gf);
  s += `<line x1="${X(0)}" y1="${Y(0)}" x2="${X(mx)}" y2="${Y(mx)}" stroke="var(--mut)" stroke-width="2" stroke-dasharray="4 4"/>`;
  tr.forEach(p => { s += `<circle cx="${X(p.gf)}" cy="${Y(Math.min(mx, P(p)))}" r="4" fill="none" stroke="var(--mut)" stroke-width="2"/>`; });
  te.forEach(p => { s += `<rect x="${X(p.gf) - 5}" y="${Y(Math.min(mx, P(p))) - 5}" width="10" height="10" fill="var(--b)" stroke="${MK}" stroke-width="1.5"${NB ? ' rx="2"' : ''}/>`; });
  // the key goes top left, above the diagonal, where a model that ranks well puts no points
  const lx = mg.l + 16;
  s += `<circle cx="${lx}" cy="${mg.t + 8}" r="4" fill="none" stroke="var(--mut)" stroke-width="2"/><text x="${lx + 10}" y="${mg.t + 13}" font-size="13">${L.train}</text><rect x="${lx - 5}" y="${mg.t + 22}" width="10" height="10" fill="var(--b)" stroke="${MK}"${NB ? ' rx="2"' : ''}/><text x="${lx + 10}" y="${mg.t + 32}" font-size="13">${L.test}</text>`;
  svg.innerHTML = s;
  const w = m.w.map((v, i) => ({i, v})).sort((a, b) => Math.abs(b.v) - Math.abs(a.v)).slice(0, 8);
  const wm = Math.max(...w.map(x => Math.abs(x.v)));
  window.G.bars($('mw'), w.map(x => ({label: FNAMES[x.i], value: Math.abs(x.v), text: (x.v > 0 ? '+' : '−') + nf(Math.abs(x.v), 2), cls: x.v > 0 ? '' : 'lo'})), wm);
}
// an empty chart says what fills it, as the race chart does
function fitEmpty() { const v = $('mS'); v.innerHTML = `<text class="ph" x="50%" y="50%" text-anchor="middle" fill="var(--mut)">${L.costNeed}</text>`; window.G.wrapText(v.firstChild, (v.clientWidth || 500) - 24, true); }
safe(fitEmpty);
new ResizeObserver(() => { if ($('mS').querySelector('circle')) safe(fitView); }).observe($('mF'));

/* ---------- noise ---------- */
$('noiseB').textContent = L.noise;
$('noiseB').onclick = async () => {
  const log = [...db(n, pol).values()].filter(r => r.err < 1e-3).sort((a, b) => b.gf - a.gf);
  if (log.length < 2) { $('nP').textContent = L.noiseNeed; return; }
  if (busy) return; lock(true); $('nP').textContent = L.noiseR; await tick();
  const D = data(n), fa = kernel(log[0].c, n), fb = kernel(log[1].c, n), ra = calib(fa, D), rb = calib(fb, D), A = [], B = [];
  for (let q = 0; q < 30; q++) { A.push(sample(fa, D, ra)); B.push(sample(fb, D, rb)); if (q % 5 === 4) await tick(); }
  lock(false);
  NOISE = {A, B, ca: log[0].c, cb: log[1].c};
  $('nP').textContent = `A = ${cfgText(log[0].c)}; B = ${cfgText(log[1].c)}.`;
  safe(drawNoise);
};
let NOISE = null;
function noiseEmpty() { const v = $('nS'); v.innerHTML = `<text x="12" y="36" fill="var(--mut)">${ru ? 'Здесь появятся замеры после нажатия кнопки.' : 'The timings appear here after you press the button.'}</text>`; v.setAttribute('height', 42 + 18 * window.G.wrapText(v.firstChild, (v.clientWidth || 500) - 24)); }
safe(noiseEmpty);
// the placeholders are wrapped again once the web fonts have replaced the fallback
document.fonts.ready.then(() => { if (!$('mS').querySelector('circle')) safe(fitEmpty); if (!NOISE) safe(noiseEmpty); });
function drawNoise() {
  if (!NOISE) return;
  const {A, B} = NOISE, svg = $('nS'), W = svg.clientWidth || 500, H = 180, m = {l: 30, r: 16};
  svg.setAttribute('height', H); svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  const all = [...A, ...B].map(v => v * 1e3), lo = Math.min(...all) * 0.97, hi = Math.max(...all) * 1.03, X = v => m.l + (v * 1e3 - lo) / (hi - lo) * (W - m.l - m.r);
  let s = '';
  [[A, 50, 'A', 'var(--b)'], [B, 110, 'B', 'var(--y)']].forEach(([v, y, nm, col]) => {
    s += `<text x="6" y="${y + 5}" font-weight="800">${nm}</text><line x1="${m.l}" x2="${W - m.r}" y1="${y}" y2="${y}" stroke="var(--ln2)"/>`;
    v.forEach((t, i) => { s += `<circle cx="${X(t)}" cy="${y + ((i % 5) - 2) * 4}" r="4" fill="${col}" stroke="${MK}" stroke-width="1"/>`; });
    const md = median(v); s += `<line x1="${X(md)}" x2="${X(md)}" y1="${y - 18}" y2="${y + 18}" stroke="${NB ? 'var(--ink)' : 'var(--ln)'}" stroke-width="${NB ? 2.5 : 3}"${NB ? ' stroke-linecap="round"' : ''}/>`;
  });
  // round ticks inside [lo, hi], about one per 80 px, with a short mark on a baseline
  const nT = Math.max(2, Math.floor((W - m.l - m.r) / 80)), st = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10].find(v => (hi - lo) / v <= nT) || (hi - lo) / nT;
  const dg = st < 0.01 ? 3 : st < 0.1 ? 2 : st < 1 ? 1 : 0;
  s += `<line x1="${m.l}" x2="${W - m.r}" y1="${H - 40}" y2="${H - 40}" stroke="var(--ln)" stroke-width="${NB ? 1 : 2}"/>`;
  for (let v = Math.ceil(lo / st) * st; v <= hi + 1e-9; v += st) { const x = m.l + (v - lo) / (hi - lo) * (W - m.l - m.r); s += `<line x1="${x}" x2="${x}" y1="${H - 40}" y2="${H - 34}" stroke="var(--ln)" stroke-width="${NB ? 1 : 2}"/><text class="ax" x="${x}" y="${H - 18}" text-anchor="middle">${nf(v, dg)}</text>`; }
  s += `<text class="ax" x="${W - m.r}" y="${H - 2}" text-anchor="end">${ru ? 'мс на умножение' : 'ms per product'}</text>`;
  svg.innerHTML = s;
  const q = (v, p) => { const s2 = v.slice().sort((a, b) => a - b); return s2[Math.floor(p * (s2.length - 1))]; };
  const wins = A.filter((a, i) => B[i] < a).length;
  $('nK').innerHTML = [[nf(median(A) * 1e3, 3), L.nk[0]], [nf(median(B) * 1e3, 3), L.nk[1]], [nf((q(A, 0.75) - q(A, 0.25)) / median(A) * 100, 1) + ' %', L.nk[2]], [`${wins} / 30`, L.nk[3] + ' ' + L.ofRuns]].map(a => `<div><b>${a[0]}</b>${a[1]}</div>`).join('');
}
new ResizeObserver(() => safe(drawNoise)).observe($('nF'));
function esView() {
  const h = lastHist && lastHist.filter(r => r.samples && r.samples.length === 5);
  if (!h || h.length < 4) { $('es').textContent = L.esNeed; return; }
  let best = Infinity, cut = 0, wrong = 0;
  h.forEach(r => { if (r.samples[0] > 1.5 * best) { cut++; if (r.t < best) wrong++; } best = Math.min(best, r.t); });
  $('es').textContent = L.es(cut, cut * 4, wrong, h.length);
}

/* ---------- transfer across sizes ---------- */
$('trB').textContent = L.tr;
$('trB').onclick = async () => {
  const from = n, to = n === 128 ? 256 : 128;
  const top = [...db(from, pol).values()].filter(r => r.err < 1e-3).sort((a, b) => b.gf - a.gf).slice(0, 5);
  if (top.length < 5) { $('trR').textContent = L.trNeed(from); return; }
  if (busy) return; lock(true);
  const res = [];
  for (const r of top) { $('trR').textContent = '…'; await tick(); res.push({c: r.c, a: r.gf, b: measure(r.c, to, pol).gf}); }
  lock(false);
  const rk = res.map(x => x.b).slice().sort((p, q) => q - p);
  $('trT').innerHTML = `<thead><tr>${L.trH(from, to).map((h, i) => `<th${i ? ' class="n"' : ''}>${h}</th>`).join('')}</tr></thead><tbody>${res.map((x, i) => `<tr><td><code>${esc(cfgText(x.c))}</code></td><td class="n">${nf(x.a, 2)}</td><td class="n">${i + 1}</td><td class="n">${nf(x.b, 2)}</td><td class="n">${rk.indexOf(x.b) + 1}</td></tr>`).join('')}</tbody>`;
  $('trR').textContent = L.trR(from, to, nf(res[0].b / rk[0] * 100, 0));
  redrawAll();
};

/* the tuning log kept in this browser: transfer across machines and browsers */
function saveBest(b) {
  const lg = store('autotune.log') || [], ua = navigator.userAgent, br = /Firefox\/\d+/.exec(ua) || /Edg\/\d+/.exec(ua) || /Chrome\/\d+/.exec(ua) || /Version\/\d+.*Safari/.exec(ua);
  lg.unshift({d: new Date().toISOString().slice(0, 10), n, br: br ? br[0].replace(/Version\/(\d+).*/, 'Safari $1') : '?', c: vals(b.c), gf: +b.gf.toFixed(2), pol});
  store('autotune.log', lg.slice(0, 8));
}
function logView() {
  const lg = store('autotune.log') || [];
  $('lgT').innerHTML = lg.length ? `<thead><tr>${L.logH.map((h, i) => `<th${i === 4 || i === 1 ? ' class="n"' : ''}>${h}</th>`).join('')}</tr></thead><tbody>${lg.map(r => `<tr><td>${esc(r.d)}</td><td class="n">${r.n}</td><td>${esc(r.br)}</td><td><code>${esc(L.cfg(r.c))}</code></td><td class="n">${nf(r.gf, 2)}</td></tr>`).join('')}</tbody>` : `<tbody><tr><td class="m">${L.logNone}</td></tr></tbody>`;
}

/* ---------- the cost of tuning ---------- */
function costView() {
  const def = db(n, pol).get(key(DEF)), b = lastHist && bestOf(lastHist);
  if (!lastHist || !def || !b) { $('cK').innerHTML = ''; $('cR').textContent = L.costNeed; return; }
  const tt = lastHist.reduce((s, r) => s + r.cost, 0), save = def.t - b.t;
  $('cK').innerHTML = [[fmtS(tt), L.ck[0]], [nf(save * 1e3, 2) + (ru ? ' мс' : ' ms'), L.ck[1]], [save > 0 ? nf(Math.ceil(tt / save)) : '∞', L.ck[2]]].map(a => `<div><b>${a[0]}</b>${a[1]}</div>`).join('');
  $('cR').textContent = L.costR(nf(tt, 1));
}

/* ---------- recorded: chapter 8's C versions beside the best JS configuration ---------- */
function recView() {
  const rows = window.G.rec('08-matmul_matmul', 'matmul'), el = $('recB');
  if (!rows) { $('recP').textContent = L.noRec; el.innerHTML = ''; return; }
  const at = rows.filter(r => r.n === 256 && r.status === 'ok');
  if (!at.length) { $('recP').textContent = L.noRec; el.innerHTML = ''; return; }
  const meta = window.G.recMeta('08-matmul_matmul') || {}, js = bestOf([...db(256, pol).values()]);
  const items = at.map(r => ({label: r.version + (r.threads > 1 ? ` (${r.threads}${ru ? ' потоков' : ' threads'})` : ''), value: r.gflops, text: nf(r.gflops, 1), cls: 'lo'}));
  if (js) items.push({label: L.jsBest, value: js.gf, text: nf(js.gf, 2), cls: ''});
  window.G.bars(el, items.sort((a, b) => a.value - b.value));
  $('recP').textContent = L.recCap(256, meta['Model name'] || meta.cpu || '') + (js ? '' : ' ' + L.recNeedJS);
}

/* ---------- recorded: the same search on a GPU (Triton matmul configs, cuBLAS, Inductor) ---------- */
const GL = ru ? {
  kv: a => [`работают (из ${a})`, 'лучшая, ТФЛОП/с', 'худшая, ТФЛОП/с', 'cuBLAS, ТФЛОП/с'],
  dist: (ok, all, oor, sp) => `Все ${ok} ${pl(ok, 'работающая конфигурация', 'работающие конфигурации', 'работающих конфигураций')} из ${all}, по убыванию скорости. Синяя — лучшая, у красных вытеснение в память (spill, таких ${sp}), пунктир — cuBLAS. Не запустились из-за нехватки разделяемой памяти (OutOfResources при загрузке ядра): ${oor}.`,
  cfg: r => `${r.block_m}×${r.block_n}×${r.block_k} · ${r.num_warps} · ${r.num_stages}`,
  tH: ['BLOCK M×N×K · warps · stages', 'ТФЛОП/с', 'smem, байт', 'регистров', 'spills'],
  heat: 'Каждая клетка показывает лучшую конфигурацию с этими двумя значениями, в ТФЛОП/с. Синее быстрее.',
  heatS: ' Конвейеризатор Triton на этой видеокарте не работает (глава 11), поэтому разница между клетками одного столбца num_warps, скорее всего, шум замера, а не эффект стадий.',
  stg: (t, w, sm, rg, v, pc, lo, hi) => ` В записи три строки ${t} с ${w} варпами при n = 4096 отличаются только num_stages, занимают одинаковую разделяемую память (${sm} байт) и одинаковое число регистров (${rg} на поток) и всё же дают ${v} ТФЛОП/с при 2, 3 и 4 стадиях. Если стадии здесь ничего не меняют, как показывает глава 11 (конвейеризатор Triton на sm_75 не работает), то этот разброс, ${pc} %, — шум замера; код трёх ядер мы не сравнивали. Он почти так же широк, как весь диапазон пяти самых быстрых конфигураций, от ${lo} до ${hi} ТФЛОП/с, поэтому их порядок этот замер не устанавливает.`,
  mm: (a, pc, w, b, d, t) => `Бенчмарк Inductor замерил библиотечный вызов в ${a} мс, на ${pc} % медленнее, чем тот же вызов при отдельном замере (${b} мс), а своего победителя — в ${w} мс. Отдельный замер библиотеки отличается от победителя всего на ${d} %, так что при таком замере они сравнялись бы; скомпилированное умножение в записи заняло ${t} мс. Выбор max-autotune стоит проверять замером всей модели.`,
  ind: (it, ct, ok) => `Inductor с max-autotune: скомпилированное умножение ${it} мкс, cuBLAS, замеренный тем же способом, ${ct} мкс. ${ok ? 'Собственный замер Inductor поставил шаблон Triton выше библиотечного вызова, а независимый замер показывает обратный порядок.' : 'Здесь независимый замер согласен с выбором Inductor.'}`,
  cmp: (g, gw, b, ng, nb) => `Точек в сетке GPU на один размер: ${ng}, в пространстве браузера: ${nb}. Отношение лучшей конфигурации к худшей на GPU — ×${g} (среди тех, где нет вытеснения в память, — ×${gw}); ${b}`,
  cmpB: r => `в браузере на этой странице сейчас — ×${r}.`, cmpN: 'в браузере запустите настройку наверху, чтобы сравнить.',
  none: 'В этой сборке нет записи gpu_autotune.',
} : {
  kv: a => [`work (of ${a})`, 'best, TFLOP/s', 'worst, TFLOP/s', 'cuBLAS, TFLOP/s'],
  dist: (ok, all, oor, sp) => `All ${ok} working configurations of ${all}, fastest first. Blue is the best, red ones spill registers to local memory (${sp} of them), and the dashed line is cuBLAS. Could not be launched for lack of shared memory (OutOfResources when the kernel is loaded): ${oor}.`,
  cfg: r => `${r.block_m}×${r.block_n}×${r.block_k} · ${r.num_warps} · ${r.num_stages}`,
  tH: ['BLOCK M×N×K · warps · stages', 'TFLOP/s', 'smem, bytes', 'registers', 'spills'],
  heat: 'Each cell shows the best configuration with these two values, in TFLOP/s. Blue is faster.',
  heatS: ' Triton\'s pipeliner does not run on this GPU (chapter 11), so the differences between the cells of one num_warps column are most likely timing noise, not an effect of the stages.',
  stg: (t, w, sm, rg, v, pc, lo, hi) => ` In the record, the three rows of ${t} with ${w} warps at n = 4096 differ only in num_stages, use the same shared memory (${sm} bytes) and the same registers (${rg} per thread), and still measure ${v} TFLOP/s at 2, 3 and 4 stages. If the stages change nothing here, as chapter 11 shows (Triton's pipeliner does not run on sm_75), that spread of ${pc} % is the noise of this timing; the code of the three kernels was not compared. It is nearly as wide as the whole range of the five fastest configurations, from ${lo} to ${hi} TFLOP/s, so this timing does not establish their order.`,
  mm: (a, pc, w, b, d, t) => `Inductor's benchmark timed the library call at ${a} ms, ${pc} % slower than the same call timed on its own (${b} ms), and its winner at ${w} ms. The library call timed on its own is within ${d} % of that winner, so timed that way the two would have tied; the compiled matmul in the record took ${t} ms. Check a max-autotune choice by timing the whole model.`,
  ind: (it, ct, ok) => `Inductor with max-autotune: the compiled matmul ${it} µs, cuBLAS timed the same way ${ct} µs. ${ok ? 'Inductor\'s own benchmark ranked a Triton template above the library call, but the independent timing puts them the other way round.' : 'Here the independent timing agrees with Inductor\'s choice.'}`,
  cmp: (g, gw, b, ng, nb) => `The GPU grid has ${ng} points per size, the browser space ${nb}. On the GPU the best configuration is ${g} times faster than the worst (${gw} times among those that do not spill); ${b}`,
  cmpB: r => `in the browser on this page it is currently ${r} times.`, cmpN: 'in the browser, run the tuner above to compare.',
  none: 'This build has no gpu_autotune record.',
};
let gN = 4096, gAx = 0;
const GAX = [['block_m', 'block_n'], ['block_k', 'num_warps'], ['num_warps', 'num_stages']];
function gpuRows() { const r = window.G.rec('gpu_autotune', 'configs'); return r ? r.filter(x => x.n === gN) : null; }
function gpuView() {
  const all = gpuRows();
  if (!all) { $('gpP').textContent = GL.none; return; }
  const ok = all.filter(r => r.status === 'ok').sort((a, b) => b.tflops - a.tflops), oor = all.filter(r => /^OutOfResources/.test(r.status)).length;
  { const e = $('gpOOR'); if (e && oor > 0) e.textContent = lang === 'ru' ? `${nf(oor)} ${pl(oor, 'крупный тайл', 'крупных тайла', 'крупных тайлов')} не ${pl(oor, 'запускается', 'запускаются', 'запускаются')} вовсе.` : `${oor === 1 ? 'One' : nf(oor)} of the larger tiles cannot run at all.`; }
  const cb = (window.G.rec('gpu_autotune', 'cublas') || []).find(r => r.n === gN), best = ok[0], worst = ok[ok.length - 1];
  const nosp = ok.filter(r => !r.n_spills), sp = ok.length - nosp.length;
  const kl = GL.kv(all.length);
  $('gpK').innerHTML = [[ok.length, kl[0]], [nf(best.tflops, 1), kl[1]], [nf(worst.tflops, 2), kl[2]], [cb ? nf(cb.tflops, 1) : '–', kl[3]]].map(a => `<div><b>${a[0]}</b>${a[1]}</div>`).join('');
  /* distribution */
  const svg = $('gpS'), W = svg.clientWidth || 600, H = svg.clientHeight || 260, m = {l: 46, r: 14, t: 30, b: 44};
  const ymax = Math.max(best.tflops, cb ? cb.tflops : 0) * 1.1, bw = (W - m.l - m.r) / ok.length;
  const Y = v => H - m.b - v / ymax * (H - m.t - m.b);
  let s = axes(W, H, m, ok.length, ymax, ru ? 'конфигурации, по убыванию' : 'configurations, fastest first', ru ? 'ТФЛОП/с' : 'TFLOP/s');
  s += `<path d="M${m.l},${H - m.b}${ok.map((r, i) => `V${Y(r.tflops)}H${m.l + (i + 1) * bw}`).join('')}V${H - m.b}Z" fill="var(--mut)"/>`;
  ok.forEach((r, i) => { const hi = i === 0 || r.n_spills, w = hi ? Math.max(3, bw) : bw; s += `<rect x="${m.l + i * bw + (bw - w) / 2}" y="${Y(r.tflops)}" width="${w}" height="${H - m.b - Y(r.tflops)}" fill="${i === 0 ? 'var(--b)' : r.n_spills ? 'var(--r)' : 'transparent'}"><title>${esc(GL.cfg(r))}: ${nf(r.tflops, 2)}</title></rect>`; });
  if (cb) s += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(cb.tflops)}" y2="${Y(cb.tflops)}" stroke="${NB ? 'var(--ink)' : 'var(--ln)'}" stroke-width="${NB ? 1.5 : 2}" stroke-dasharray="6 4"/><text class="ax lb" x="${W - m.r - 4}" y="${Y(cb.tflops) - 6}" text-anchor="end">cuBLAS</text>`;
  svg.innerHTML = s;
  $('gpP').textContent = GL.dist(ok.length, all.length, oor, sp);
  /* table: the five fastest and the three slowest */
  const tr = r => `<tr><td><code>${esc(GL.cfg(r))}</code></td><td class="n">${nf(r.tflops, 2)}</td><td class="n">${nf(r.smem_bytes)}</td><td class="n">${r.n_regs}</td><td class="n">${r.n_spills ? `<b style="color:var(--r)">${nf(r.n_spills)}</b>` : 0}</td></tr>`;
  $('gpT').innerHTML = `<thead><tr>${GL.tH.map((h, i) => `<th${i ? ' class="n"' : ''}>${h}</th>`).join('')}</tr></thead><tbody>${ok.slice(0, 5).map(tr).join('')}<tr><td colspan="5" class="m">…</td></tr>${ok.slice(-3).map(tr).join('')}</tbody>`;
  /* heat map over two knobs */
  const grid = ok.filter(r => r.block_m <= 128 && r.block_n <= 128), [kx, ky] = GAX[gAx], xs = [...new Set(grid.map(r => r[kx]))].sort((a, b) => a - b), ys = [...new Set(grid.map(r => r[ky]))].sort((a, b) => a - b);
  const cell = {}; grid.forEach(r => { const k = r[kx] + ',' + r[ky]; if (!cell[k] || r.tflops > cell[k].tflops) cell[k] = r; });
  const hv = $('gpH'), HW = hv.clientWidth || 400, ml = 52, mt = 26, cw = Math.max(30, Math.min(80, (HW - ml - 8) / xs.length)), ch = 34, HH = mt + ys.length * ch + 46;
  hv.setAttribute('height', HH); hv.setAttribute('viewBox', `0 0 ${HW} ${HH}`);
  const vv = Object.values(cell).map(r => r.tflops), lo = Math.min(...vv), hi = Math.max(...vv);
  let h = '';
  ys.forEach((y, j) => xs.forEach((x, i) => {
    const r = cell[x + ',' + y], X = ml + i * cw, Yp = mt + j * ch;
    if (!r) { h += `<rect x="${X}" y="${Yp}" width="${cw - 3}" height="${ch - 3}" fill="${NB ? 'var(--card)' : 'var(--off)'}"${NB ? ' rx="4"' : ''}/>`; return; }
    const f = hi > lo ? (r.tflops - lo) / (hi - lo) : 1;
    h += `<rect x="${X}" y="${Yp}" width="${cw - 3}" height="${ch - 3}"${NB ? ' rx="4"' : ''} style="fill:color-mix(in srgb, var(--b) ${Math.round(f * 100)}%, var(--r))"><title>${esc(GL.cfg(r))}</title></rect><text x="${X + (cw - 3) / 2}" y="${Yp + ch / 2 + 3}" text-anchor="middle" font-size="13" font-family="var(--mono)" fill="var(--on)">${nf(r.tflops, 1)}</text>`;
  }));
  xs.forEach((x, i) => { h += `<text class="ax" x="${ml + i * cw + (cw - 3) / 2}" y="${mt + ys.length * ch + 16}" text-anchor="middle">${x}</text>`; });
  ys.forEach((y, j) => { h += `<text class="ax" x="${ml - 6}" y="${mt + j * ch + ch / 2 + 2}" text-anchor="end">${y}</text>`; });
  h += `<text class="ax" x="2" y="${mt - 10}">${ky} ↓</text><text class="ax" x="${ml + xs.length * cw / 2}" y="${mt + ys.length * ch + 36}" text-anchor="middle">${kx} →</text>`;
  hv.innerHTML = h;
  $('gpHC').textContent = GL.heat + (gAx === 2 && stagesSame() ? GL.heatS : '');
  /* against the browser space */
  const bl = [...db(n, pol).values()].filter(r => r.err < 1e-3).map(r => r.gf);
  $('gpC').textContent = GL.cmp(nf(best.tflops / worst.tflops, 0), nf(best.tflops / nosp[nosp.length - 1].tflops, 1), bl.length > 8 ? GL.cmpB(nf(Math.max(...bl) / Math.min(...bl), 1)) : GL.cmpN, nf(new Set(all.map(r => [r.block_m, r.block_n, r.block_k, r.num_warps, r.num_stages].join())).size - all.filter(r => r.block_m > 128 || r.block_n > 128).length), nf(SP.reduce((p, k) => p * k.length, 1)));
  /* Inductor */
  const ind = (window.G.rec('gpu_autotune_inductor', 'inductor') || [])[0];
  if (ind) $('gpI').textContent = GL.ind(nf(ind.time_us, 0), nf(ind.cublas_us, 0), ind.time_us > ind.cublas_us);
}
/* every tile at n = 4096 has the same shared memory and registers at 2, 3 and 4 stages: then the stages compiled to the
   same resources, and the spread among them is the timing's own */
function stagesSame() {
  const r = (window.G.rec('gpu_autotune', 'configs') || []).filter(x => x.n === 4096 && x.status === 'ok'), g = {};
  r.forEach(x => { const k = [x.block_m, x.block_n, x.block_k, x.num_warps].join(); (g[k] = g[k] || new Set()).add(x.smem_bytes + ':' + x.n_regs); });
  return r.length > 0 && Object.values(g).every(s => s.size === 1);
}
/* the best tile's rows at 2, 3 and 4 stages, and Inductor's own timing of the library call (its log, quoted on this page) */
safe(() => {
  const r = (window.G.rec('gpu_autotune', 'configs') || []).filter(x => x.n === 4096 && x.status === 'ok').sort((a, b) => b.tflops - a.tflops);
  if (r.length >= 5) {
    const b = r[0], grp = r.filter(x => x.block_m === b.block_m && x.block_n === b.block_n && x.block_k === b.block_k && x.num_warps === b.num_warps).sort((a, c) => a.num_stages - c.num_stages);
    const hi = Math.max(...grp.map(x => x.tflops)), lo = Math.min(...grp.map(x => x.tflops));
    // stated only while the record bears it out: same resources at every stage count, and a spread close to the top five's range
    if (grp.length === 3 && new Set(grp.map(x => x.smem_bytes + ':' + x.n_regs)).size === 1 && hi - lo >= 0.8 * (r[0].tflops - r[4].tflops)) {
      const v = grp.map(x => nf(x.tflops, 1));
      $('gpStg').textContent = GL.stg(`${b.block_m}×${b.block_n}×${b.block_k}`, b.num_warps, nf(b.smem_bytes), b.n_regs, ru ? `${v[0]}, ${v[1]} и ${v[2]}` : `${v[0]}, ${v[1]} and ${v[2]}`,
        nf(100 * (hi - lo) / lo, 0), nf(r[4].tflops, 1), nf(r[0].tflops, 1));
    }
  }
  const ind = (window.G.rec('gpu_autotune_inductor', 'inductor') || [])[0], a = document.querySelector('.run a[href$="gpu_autotune_inductor.err"]');
  const m = a && /^\s*mm\s+([\d.]+)\s*ms/m.exec(a.closest('.run').querySelector('pre').textContent);
  // the winner is the first row of Inductor's AUTOTUNE table; the sentence says the timing decided the choice only when
  // the library call timed on its own lands closer to that winner than Inductor's own timing of it did
  const w = a && /^\s*(triton_\w+)\s+([\d.]+)\s*ms\s+100\.0%/m.exec(a.closest('.run').querySelector('pre').textContent);
  if (ind && m && w) {
    const mm = +m[1] * 1000, wu = +w[2] * 1000, gap = Math.abs(wu - ind.cublas_us) / ind.cublas_us, own = (mm - ind.cublas_us) / ind.cublas_us;
    if (gap < own) $('gpMm').innerHTML = GL.mm(nf(mm / 1000, 2), nf(100 * own, 0), nf(wu / 1000, 2), nf(ind.cublas_us / 1000, 2), nf(100 * gap, 1), nf(ind.time_us / 1000, 2));
  }
});
seg($('gpN'), ['n = 2048', 'n = 4096'], 1, i => { gN = [2048, 4096][i]; safe(gpuView); });
seg($('gpA'), GAX.map(a => a.join(' × ')), 0, i => { gAx = i; safe(gpuView); });
new ResizeObserver(() => safe(gpuView)).observe($('gpF'));

safe(redrawAll); safe(drawRace); safe(logView);
/* the hero starts working on its own: a short annealing search at n = 128 (not the grid or random search,
   which the Predict below compares); under reduced motion the run is drawn once, at its end */
setTimeout(() => { if (!busy && !lastHist) hero([2]); }, RM ? 1500 : 500);
}
