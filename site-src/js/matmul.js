/* Chapter 8: matmul on a CPU. The ladder of versions timed in the browser (JavaScript, a WebAssembly
   SIMD micro-kernel assembled on the page, Web Workers) beside the recorded C run; a loop-order
   animation; a cache-blocking footprint calculator; a micro-kernel register diagram; a roofline;
   thread scaling and the recorded table. Recorded numbers come from window.REC['08-matmul_matmul']. */
{
const {$, esc, nf, seg, safe, lang, timeCPU, RM, bars, pl} = window.G;
const ru = lang === 'ru';
// the notebook design (the preview's <html data-style="notebook">): mono labels, rounded bars and cells,
// registers as outlined boxes tinted by their role, markers on a halo of the card
const NB = document.documentElement.dataset.style === 'notebook';
const RECN = '08-matmul_matmul';
const MM = window.G.rec(RECN, 'matmul') || [], PK = window.G.rec(RECN, 'peak_model') || [], META = window.G.recMeta(RECN) || {};
const recGF = (v, n) => { const r = MM.find(r => r.version === v && r.n === n); return r && typeof r.gflops === 'number' ? r.gflops : null; };
const recMS = (v, n) => { const r = MM.find(r => r.version === v && r.n === n); return r && typeof r.ms === 'number' ? r.ms : null; };
const peak = (isa, cores) => { const r = PK.find(r => r.isa === isa && r.cores === cores); return r ? r.gflops : null; };
const GHZ = PK.length ? PK[0].ghz : null;
/* the processor's name as the record has it, without the trademark marks, for prose and captions */
const CPU = String(META['Model name'] || '?').replace(/\s*\((R|TM)\)/g, '');
const THR = PK.length ? Math.max(...PK.map(r => r.cores)) : 8;
const pct = x => nf(x * 100, 0) + ' %';
const sci = d => { const [m, e] = d.toExponential(1).split('e'); return `${nf(+m, 1)}e${e}`; };
const fmtGF = x => x >= 100 ? nf(x, 0) : x >= 10 ? nf(x, 1) : nf(x, 2);
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();

const L = ru ? {
  steps: ['наивная: i, j, k', 'порядок циклов: i, k, j', 'блоки под кэш', 'упаковка', 'микроядро в регистрах', 'SIMD', 'потоки'],
  impl: ['JS', 'JS', 'JS, тайлы 64×128×256', 'JS, упакованный тайл B', 'JS, скалярное 4×4', 'WebAssembly, 128 бит, 4×8', w => `WebAssembly в ${w} воркерах`],
  run: 'Запустить лестницу', running: 'Идёт замер…', step: (i, n, s) => `Шаг ${i} из ${n}: ${s}…`,
  done: n => `Готово, n = ${n}. Каждый результат сверен с эталоном во float64 на 8 строках.` + (n === 256 ? ' При n = 256 матрицы могут поместиться в кэш L2 вашего процессора, наивный цикл держит сумму в регистре, а JIT не векторизует, поэтому шаги 2–4 могут не обогнать шаг 1; попробуйте 1024.' : ''),
  slow: 'n = 1024: около полуминуты, наивная версия считается один раз.',
  bestLive: 'ГФЛОП/с, лучшее в браузере', spLive: 'ускорение в браузере', bestRec: n => `ГФЛОП/с, C на ${n} ядрах`, frRec: 'от пика 256-битных <a href="glossary.html#g-fma">FMA</a> на этих ядрах', frHid: 'от пика 256-битных <a href="glossary.html#g-fma">FMA</a>: после ответа на <a href="#p-peak">вопрос «Насколько близко к пику?»</a>',
  notYet: 'ещё не измерено', noWorkers: 'воркеры недоступны', skipped: 'пропущено',
  thStep: 'шаг', thLive: 'браузер', thMs: 'время', thErr: 'ошибка', thRec: n => `C, n = ${n}`,
  cap: (cpu, cc) => `Записано: ${cpu}, ${cc}, один поток, кроме шага 7 (${THR} ${pl(THR, 'поток', 'потока', 'потоков')}). Браузер: JavaScript считает во float64 над массивами float32; WebAssembly — во float32. Вертикальные пунктирные линии — модель пика из записи, парами: 1 ядро и ${THR} ${pl(THR, 'ядро', 'ядра', 'ядер')}; в каждой паре левая линия — 256-битные FMA, правая — 512-битные.`,
  core1: '1 ядро', coreN: n => `${n} ${pl(n, 'ядро', 'ядра', 'ядер')}`,
  ord: {row: 'по строке', col: 'по столбцу', fix: 'не меняется'}, ordS: {row: 'шаг 1: строка кэша используется целиком', col: 'шаг n: новая строка кэша на каждой итерации', fix: 'одно значение, держится в регистре'},
  play: 'Пуск', pause: 'Пауза', stepB: 'Шаг', reset: 'Сначала',
  oCap: (o, i) => `Порядок ${o}: внутренний цикл по ${i}. Красная клетка — текущая итерация, жёлтые — тронутые этим проходом внутреннего цикла.`,
  lines: 'строк кэша за итерацию',
  lev: ['L1 (на ядро): микропанель B KC × NR и микропанель A MR × KC', 'L2 (на ядро): блок A MC × KC', 'L3 (общий): панель B KC × NC'],
  fits: 'помещается', over: 'не помещается',
  bCap: (i, a) => `Интенсивность микроядра 6 × 16: ${i} ФЛОП на байт, загруженный из L1. Каждый элемент упакованного блока A используется ${a} ${pl(+a, 'раз', 'раза', 'раз')}, пока по нему проходят микропанели B.`,
  isas: ['AVX2: 16 × 8', 'AVX-512: 32 × 16', 'NEON: 32 × 4'],
  regs: 'регистров занято', fmas: 'FMA за шаг k', lds: 'загрузок и broadcast за шаг', fpb: 'ФЛОП на байт загрузок', eff: 'доля пика FMA (модель)',
  spill: n => `Нужно ${n} ${pl(n, 'регистр', 'регистра', 'регистров')}, и аккумуляторы не помещаются. Компилятор будет вытеснять их в память (spill), и каждый шаг k добавит загрузки и сохранения.`,
  uCap: (c, l) => `В модели шаг k занимает не меньше max(FMA / 2, загрузки / 2, ${l}) тактов. Модель считает, что есть два устройства FMA, две загрузки за такт (упрощение, ведь у ядра Golden Cove, на котором сделана запись, три порта загрузки по 256 бит) и задержка FMA около ${l} тактов. Каждый аккумулятор обновляется раз за шаг, поэтому эта задержка лежит на каждой цепочке. Здесь шаг занимает ${c} такта.`,
  uPlay: 'Проиграть шаг k', acc: 'аккумуляторы C', bvec: 'B', abc: 'a',
  rfPts: {naive: 'наивная', ikj: 'ikj, блоки, упаковка', ukr: 'микроядра', omp: n => `${n} ${pl(n, 'поток', 'потока', 'потоков')}`},
  rfRoof: 'L1 → регистры', rfAxX: 'ФЛОП на байт (L1 ↔ регистры)', rfAxY: 'ГФЛОП/с',
  ceil: {sc: '1 ядро, скалярные FMA', a2: '1 ядро, 256 бит', a5: '1 ядро, 512 бит', a2n: n => `${n} ${pl(n, 'ядро', 'ядра', 'ядер')}, 256 бит`, a5n: n => `${n} ${pl(n, 'ядро', 'ядра', 'ядер')}, 512 бит`},
  thCap: n => `Полная полоса — идеал, ${n}×. Отношение медиан версии ukr_avx2_omp и ukr_avx2.`,
  rcCap: (sk, t) => `Пустые точки: версия пропущена${sk ? ` (${sk})` : ''}. Пунктир сверху — модель пика: 1 ядро и ${t} ${pl(t, 'ядро', 'ядра', 'ядер')}, 256-битные FMA.`,
  vers: {naive: 'naive', ikj: 'ikj', blocked: 'blocked', packed: 'packed', ukr_c: 'ukr_c', ukr_avx2: 'ukr_avx2', ukr_avx2_omp: 'ukr_avx2_omp'},
  gflops: 'ГФЛОП/с', kib: 'КиБ', mib: 'МиБ', gbs: 'ГБ/с', byte: 'Б',
  gateRows: 'Записанные шаги 2–7 отвечают на', gateWhat: 'вопрос «Предскажите» ниже', gateRowsPk: 'Записанные шаги 5–7 отвечают на', gateWhatPk: 'вопрос «Насколько близко к пику?» ниже', gateShow: 'Показать всё равно', gated: 'C: ? (см. вопрос ниже)',
  missing: 'Запись 08-matmul не найдена: записанные значения не показаны.',
  oneRun: ' (один прогон: повторять его слишком долго)',
} : {
  steps: ['naive: i, j, k', 'loop order: i, k, j', 'cache blocking', 'packing', 'register micro-kernel', 'SIMD', 'threads'],
  impl: ['JS', 'JS', 'JS, 64×128×256 tiles', 'JS, packed B tile', 'JS, scalar 4×4', 'WebAssembly, 128-bit, 4×8', w => `WebAssembly in ${w} workers`],
  run: 'Run the ladder', running: 'Measuring…', step: (i, n, s) => `Step ${i} of ${n}: ${s}…`,
  done: n => `Done, n = ${n}. Every result was checked against a float64 reference on 8 rows.` + (n === 256 ? ' At n = 256 the matrices may fit in your L2 cache, the naive loop keeps its sum in a register and the JIT does not vectorise, so steps 2 to 4 may not beat step 1; try 1024.' : ''),
  slow: 'n = 1024: about half a minute; the naive version is timed once.',
  bestLive: 'GFLOP/s, best in your browser', spLive: 'speed-up in your browser', bestRec: n => `GFLOP/s, C on ${n} cores`, frRec: 'of the 256-bit <a href="glossary.html#g-fma">FMA</a> peak of those cores', frHid: 'of the 256-bit <a href="glossary.html#g-fma">FMA</a> peak: after you answer <a href="#p-peak">“How close to the peak?”</a>',
  notYet: 'not measured yet', noWorkers: 'workers unavailable', skipped: 'skipped',
  thStep: 'step', thLive: 'browser', thMs: 'time', thErr: 'error', thRec: n => `C, n = ${n}`,
  cap: (cpu, cc) => `Recorded: ${cpu}, ${cc}, one thread except step 7 (${THR} threads). Browser: JavaScript computes in float64 on float32 arrays; WebAssembly in float32. The dashed vertical lines are the record's peak model, in pairs: 1 core and ${THR} cores; in each pair the left line is 256-bit FMAs and the right one 512-bit.`,
  core1: '1 core', coreN: n => `${n} cores`,
  ord: {row: 'along a row', col: 'down a column', fix: 'fixed'}, ordS: {row: 'stride 1: the whole cache line is used', col: 'stride n: a new cache line every iteration', fix: 'one value, kept in a register'},
  play: 'Play', pause: 'Pause', stepB: 'Step', reset: 'Reset',
  oCap: (o, i) => `Order ${o}: the inner loop runs over ${i}. Red: the current iteration; yellow: cells this pass of the inner loop has touched.`,
  lines: 'cache lines per iteration',
  lev: ['L1 (per core): B micro-panel KC × NR and A micro-panel MR × KC', 'L2 (per core): A block MC × KC', 'L3 (shared): B panel KC × NC'],
  fits: 'fits', over: 'does not fit',
  bCap: (i, a) => `Intensity of the 6 × 16 micro-kernel: ${i} FLOP per byte loaded from L1. Each element of the packed A block is used ${a} times, once per B micro-panel that sweeps over it.`,
  isas: ['AVX2: 16 × 8', 'AVX-512: 32 × 16', 'NEON: 32 × 4'],
  regs: 'registers used', fmas: 'FMAs per k step', lds: 'loads and broadcasts per step', fpb: 'FLOP per byte loaded', eff: 'of the FMA peak (model)',
  spill: n => `${n} registers are needed, so the accumulators do not fit. The compiler will spill some to memory, and every k step gains loads and stores.`,
  uCap: (c, l) => `In the model a k step takes at least max(FMAs / 2, loads / 2, ${l}) cycles. The model assumes two FMA units, two loads per cycle (a simplification, since the recorded Golden Cove core has three 256-bit load ports) and an FMA latency of about ${l} cycles. Each accumulator is updated once per step, so that latency sits on every chain. Here a step takes ${c} cycles.`,
  uPlay: 'Play one k step', acc: 'C accumulators', bvec: 'B', abc: 'a',
  rfPts: {naive: 'naive', ikj: 'ikj, blocked, packed', ukr: 'micro-kernels', omp: n => `${n} threads`},
  rfRoof: 'L1 → registers', rfAxX: 'FLOP per byte (L1 ↔ registers)', rfAxY: 'GFLOP/s',
  ceil: {sc: '1 core, scalar FMA', a2: '1 core, 256-bit', a5: '1 core, 512-bit', a2n: n => `${n} cores, 256-bit`, a5n: n => `${n} cores, 512-bit`},
  thCap: n => `A full bar is the ideal, ${n}×. The ratio of the medians of ukr_avx2_omp and ukr_avx2.`,
  rcCap: (sk, t) => `Hollow points: version skipped${sk ? ` (${sk})` : ''}. Dashed at the top: the peak model, 1 core and ${t} cores, 256-bit FMAs.`,
  vers: {naive: 'naive', ikj: 'ikj', blocked: 'blocked', packed: 'packed', ukr_c: 'ukr_c', ukr_avx2: 'ukr_avx2', ukr_avx2_omp: 'ukr_avx2_omp'},
  gflops: 'GFLOP/s', kib: 'KiB', mib: 'MiB', gbs: 'GB/s', byte: 'B',
  gateRows: 'Recorded steps 2 to 7 answer', gateWhat: 'the Predict below', gateRowsPk: 'Recorded steps 5 to 7 answer', gateWhatPk: 'the Predict “How close to the peak?” below', gateShow: 'Show anyway', gated: 'C: ? (see the Predict)',
  missing: 'The record 08-matmul is missing: no recorded values are shown.',
  oneRun: ' (one run: it is too slow to repeat)',
};
const CV = ['naive', 'ikj', 'blocked', 'packed', 'ukr_c', 'ukr_avx2', 'ukr_avx2_omp'];

/* ---------- the versions, in JavaScript ---------- */
function mmNaive(n, A, B, C) {
  for (let i = 0; i < n; i++)
    for (let j = 0; j < n; j++) {
      let acc = 0;
      for (let k = 0; k < n; k++) acc += A[i * n + k] * B[k * n + j];
      C[i * n + j] = acc;
    }
}
function mmIkj(n, A, B, C) {
  C.fill(0);
  for (let i = 0; i < n; i++)
    for (let k = 0; k < n; k++) {
      const a = A[i * n + k], ci = i * n, bk = k * n;
      for (let j = 0; j < n; j++) C[ci + j] += a * B[bk + j];
    }
}
const BI = 64, BK = 128, BJ = 256;
function mmBlocked(n, A, B, C) {
  C.fill(0);
  for (let i0 = 0; i0 < n; i0 += BI)
    for (let k0 = 0; k0 < n; k0 += BK)
      for (let j0 = 0; j0 < n; j0 += BJ) {
        const ie = Math.min(i0 + BI, n), ke = Math.min(k0 + BK, n), je = Math.min(j0 + BJ, n);
        for (let i = i0; i < ie; i++)
          for (let k = k0; k < ke; k++) {
            const a = A[i * n + k], ci = i * n, bk = k * n;
            for (let j = j0; j < je; j++) C[ci + j] += a * B[bk + j];
          }
      }
}
const Bt = new Float32Array(BK * BJ);
function mmPacked(n, A, B, C) {
  C.fill(0);
  for (let j0 = 0; j0 < n; j0 += BJ)
    for (let k0 = 0; k0 < n; k0 += BK) {
      const bj = Math.min(BJ, n - j0), bk = Math.min(BK, n - k0);
      for (let k = 0; k < bk; k++) Bt.set(B.subarray((k0 + k) * n + j0, (k0 + k) * n + j0 + bj), k * bj);
      for (let i = 0; i < n; i++) {
        const c = i * n + j0;
        for (let k = 0; k < bk; k++) {
          const a = A[i * n + k0 + k], b = k * bj;
          for (let j = 0; j < bj; j++) C[c + j] += a * Bt[b + j];
        }
      }
    }
}
/* BLIS loops, packed A and B, a scalar 4×4 micro-kernel in sixteen local variables */
const KC = 256, MC = 96, NC = 1024;
const Ap4 = new Float32Array((MC + 4) * KC), Bp4 = new Float32Array((NC + 4) * KC);
function mmUkr(n, A, B, C) {
  C.fill(0);
  for (let jc = 0; jc < n; jc += NC) {
    const nc = Math.min(NC, n - jc);
    for (let pc = 0; pc < n; pc += KC) {
      const kc = Math.min(KC, n - pc);
      for (let jr = 0; jr < nc; jr += 4)
        for (let p = 0; p < kc; p++)
          for (let j = 0; j < 4; j++) Bp4[jr * kc + p * 4 + j] = jr + j < nc ? B[(pc + p) * n + jc + jr + j] : 0;
      for (let ic = 0; ic < n; ic += MC) {
        const mc = Math.min(MC, n - ic);
        for (let ir = 0; ir < mc; ir += 4)
          for (let p = 0; p < kc; p++)
            for (let i = 0; i < 4; i++) Ap4[ir * kc + p * 4 + i] = ir + i < mc ? A[(ic + ir + i) * n + pc + p] : 0;
        for (let jr = 0; jr < nc; jr += 4)
          for (let ir = 0; ir < mc; ir += 4) {
            let c00 = 0, c01 = 0, c02 = 0, c03 = 0, c10 = 0, c11 = 0, c12 = 0, c13 = 0;
            let c20 = 0, c21 = 0, c22 = 0, c23 = 0, c30 = 0, c31 = 0, c32 = 0, c33 = 0;
            let a = ir * kc, b = jr * kc;
            for (let p = 0; p < kc; p++, a += 4, b += 4) {
              const b0 = Bp4[b], b1 = Bp4[b + 1], b2 = Bp4[b + 2], b3 = Bp4[b + 3];
              let x = Ap4[a];
              c00 += x * b0; c01 += x * b1; c02 += x * b2; c03 += x * b3;
              x = Ap4[a + 1];
              c10 += x * b0; c11 += x * b1; c12 += x * b2; c13 += x * b3;
              x = Ap4[a + 2];
              c20 += x * b0; c21 += x * b1; c22 += x * b2; c23 += x * b3;
              x = Ap4[a + 3];
              c30 += x * b0; c31 += x * b1; c32 += x * b2; c33 += x * b3;
            }
            const acc = [c00, c01, c02, c03, c10, c11, c12, c13, c20, c21, c22, c23, c30, c31, c32, c33];
            const mr = Math.min(4, mc - ir), nr = Math.min(4, nc - jr);
            for (let i = 0; i < mr; i++) for (let j = 0; j < nr; j++) C[(ic + ir + i) * n + jc + jr + j] += acc[i * 4 + j];
          }
      }
    }
  }
}

/* ---------- a WebAssembly SIMD micro-kernel, assembled byte by byte ----------
   k(kc, a, b, t): MR rows × NV vectors of 4 floats; a and b are byte addresses of the packed
   micro-panels, t of a scratch block where the accumulators are stored at the end. Per k step:
   NV v128.load of B, MR v128.load32_splat of A (a broadcast), MR·NV f32x4.mul + f32x4.add. */
const leb = v => { const o = []; do { let b = v & 0x7f; v >>>= 7; if (v) b |= 0x80; o.push(b); } while (v); return o; };
function ukrWasm(MR, NV) {
  const SIMD = op => [0xfd, ...leb(op)], acc = (i, j) => 4 + i * NV + j, bv = j => 4 + MR * NV + j, body = [];
  const lg = i => body.push(0x20, ...leb(i)), ls = i => body.push(0x21, ...leb(i));
  body.push(0x03, 0x40);                                                               // loop
  for (let j = 0; j < NV; j++) { lg(2); body.push(...SIMD(0x00), 2, ...leb(16 * j)); ls(bv(j)); }   // b_j = v128.load
  for (let i = 0; i < MR; i++) for (let j = 0; j < NV; j++) {
    lg(acc(i, j)); lg(1); body.push(...SIMD(0x09), 2, ...leb(4 * i));                 // splat a[i]
    lg(bv(j)); body.push(...SIMD(0xe6), ...SIMD(0xe4)); ls(acc(i, j));                // acc += a * b
  }
  lg(1); body.push(0x41, ...leb(4 * MR), 0x6a); ls(1);                                 // a += MR floats
  lg(2); body.push(0x41, ...leb(16 * NV), 0x6a); ls(2);                                // b += NR floats
  lg(0); body.push(0x41, 1, 0x6b, 0x22, 0, 0x0d, 0, 0x0b);                             // br_if (--kc) loop
  for (let i = 0; i < MR; i++) for (let j = 0; j < NV; j++) { lg(3); lg(acc(i, j)); body.push(...SIMD(0x0b), 2, ...leb(16 * (i * NV + j))); }
  body.push(0x0b);
  const fn = [1, ...leb(MR * NV + NV), 0x7b, ...body];
  const sec = (id, c) => [id, ...leb(c.length), ...c], str = s => [s.length, ...[...s].map(c => c.charCodeAt(0))];
  return new Uint8Array([0, 0x61, 0x73, 0x6d, 1, 0, 0, 0, ...sec(1, [1, 0x60, 4, 0x7f, 0x7f, 0x7f, 0x7f, 0]), ...sec(3, [1, 0]),
    ...sec(5, [1, 0, 1]), ...sec(7, [2, ...str('k'), 0, 0, ...str('mem'), 2, 0]), ...sec(10, [1, ...leb(fn.length), ...fn])]);
}
/* the BLIS loops in JS around the wasm kernel: C (M×N) = A (M×K) · B (K×N), everything in the
   instance's memory. Self-contained, so a worker can rebuild it from its source text. */
function simdMM(mod, MR, NV) {
  const NR = 4 * NV, KC = 256, MC = 96, NC = 1024;
  const inst = new WebAssembly.Instance(mod, {}), k = inst.exports.k, mem = inst.exports.mem;
  let key = '', F, oA, oB, oC, oAp, oBp, oT;
  function setup(M, N, K) {
    if (key === M + ',' + N + ',' + K) return;
    oA = 16; oB = oA + M * K; oC = oB + K * N; oAp = oC + M * N; oAp += (4 - oAp % 4) % 4; oBp = oAp + (MC + MR) * KC; oT = oBp + (NC + NR) * KC;
    const need = Math.ceil((oT + MR * NR + 16) * 4 / 65536) - mem.buffer.byteLength / 65536;
    if (need > 0) mem.grow(need);
    F = new Float32Array(mem.buffer); key = M + ',' + N + ',' + K;
  }
  return function mm(M, N, K, A, B, C) {
    setup(M, N, K);
    F.set(A, oA); F.set(B, oB);
    const Cv = F.subarray(oC, oC + M * N); Cv.fill(0);
    for (let jc = 0; jc < N; jc += NC) {
      const nc = Math.min(NC, N - jc);
      for (let pc = 0; pc < K; pc += KC) {
        const kc = Math.min(KC, K - pc);
        for (let jr = 0; jr < nc; jr += NR)
          for (let p = 0; p < kc; p++) {
            const d = oBp + jr * kc + p * NR, s = oB + (pc + p) * N + jc + jr;
            for (let j = 0; j < NR; j++) F[d + j] = jr + j < nc ? F[s + j] : 0;
          }
        for (let ic = 0; ic < M; ic += MC) {
          const mc = Math.min(MC, M - ic);
          for (let ir = 0; ir < mc; ir += MR)
            for (let p = 0; p < kc; p++) {
              const d = oAp + ir * kc + p * MR;
              for (let i = 0; i < MR; i++) F[d + i] = ir + i < mc ? F[oA + (ic + ir + i) * K + pc + p] : 0;
            }
          for (let jr = 0; jr < nc; jr += NR)
            for (let ir = 0; ir < mc; ir += MR) {
              k(kc, (oAp + ir * kc) * 4, (oBp + jr * kc) * 4, oT * 4);
              const mr = Math.min(MR, mc - ir), nr = Math.min(NR, nc - jr);
              for (let i = 0; i < mr; i++) {
                const c = oC + (ic + ir + i) * N + jc + jr, t = oT + i * NR;
                for (let j = 0; j < nr; j++) F[c + j] += F[t + j];
              }
            }
        }
      }
    }
    C.set(Cv);
  };
}
const SMR = 4, SNV = 2;
let wasmMod = null, simd = null;
try { wasmMod = new WebAssembly.Module(ukrWasm(SMR, SNV)); simd = simdMM(wasmMod, SMR, SNV); } catch (e) { wasmMod = null; }

/* Web Workers: each computes a band of rows of C with the same wasm kernel */
const NW = Math.max(1, Math.min(THR, navigator.hardwareConcurrency || 4));
let pool = null;
function workers() {
  if (pool) return pool;
  const src = `const simdMM = ${simdMM.toString()};
let mm, A, B, M, N, K, C;
onmessage = e => { const d = e.data;
  if (d.setup) { if (!mm) mm = simdMM(d.mod, d.MR, d.NV); A = d.A; B = d.B; M = d.M; N = d.N; K = d.K; C = new Float32Array(M * N); postMessage({ok: 1}); return; }
  mm(M, N, K, A, B, C); const out = C.slice(); postMessage({c: out}, [out.buffer]); };`;
  const url = URL.createObjectURL(new Blob([src], {type: 'text/javascript'}));
  pool = Array.from({length: NW}, () => new Worker(url));
  return pool;
}
const ask = (w, msg, tr) => new Promise((res, rej) => { w.onmessage = e => res(e.data); w.onerror = e => rej(e); w.postMessage(msg, tr || []); });
async function parSetup(n, A, B) {
  const ws = workers(), band = Math.ceil(n / NW / SMR) * SMR, bands = [];
  for (let w = 0; w < NW; w++) { const r0 = Math.min(n, w * band), r1 = Math.min(n, r0 + band); bands.push([r0, r1]); }
  await Promise.all(ws.map((w, i) => ask(w, {setup: 1, mod: wasmMod, MR: SMR, NV: SNV, A: A.slice(bands[i][0] * n, bands[i][1] * n), B, M: bands[i][1] - bands[i][0], N: n, K: n})));
  return async C => {
    const rs = await Promise.all(ws.map(w => ask(w, {run: 1})));
    rs.forEach((r, i) => C.set(r.c, bands[i][0] * n));
  };
}

/* ---------- inputs, reference check, timing ---------- */
function inputs(n) {
  let s = 1 >>> 0; const rnd = () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 2147483648 - 1; };
  const A = new Float32Array(n * n), B = new Float32Array(n * n);
  for (let i = 0; i < n * n; i++) A[i] = rnd();
  for (let i = 0; i < n * n; i++) B[i] = rnd();
  return {A, B};
}
function check(n, A, B, C) {
  let err = 0;
  for (let r = 0; r < 8; r++) {
    const i = Math.floor(r * (n - 1) / 7);
    for (let j = 0; j < n; j++) {
      let s = 0; for (let k = 0; k < n; k++) s += A[i * n + k] * B[k * n + j];
      const e = Math.abs(s - C[i * n + j]); if (!(e <= err)) err = e;
    }
  }
  return err;
}
function timeSync(f) {
  const t0 = performance.now(); f(); const t1 = (performance.now() - t0) / 1000;
  if (t1 > 1) return t1;
  if (t1 > 0.08) { let b = t1; for (let r = 0; r < 2; r++) { const s = performance.now(); f(); b = Math.min(b, (performance.now() - s) / 1000); } return b; }
  return timeCPU(f);
}
async function timeAsync(f) {
  await f();
  let best = Infinity, total = 0, r = 0;
  while (r < 3 || (total < 0.3 && r < 20)) { const s = performance.now(); await f(); const t = (performance.now() - s) / 1000; best = Math.min(best, t); total += t; r++; }
  return best;
}

/* ---------- hero: the ladder ---------- */
/* The recorded steps 2 to 7 answer the Predict "swap two loops" below the hero (the ratio of steps 1 and 2 is its
   answer at every n). They stay hidden until that Predict has an answer (common.js fires 'predicted') or the reader
   opens them; the live bars are never hidden. Steps 5 to 7, the recorded best on all cores and its fraction of the
   peak answer the second Predict, p-peak (the best GFLOP/s over the peak the question gives), so they stay hidden
   until that one is answered too; the p-ikj gate's "Show anyway" does not open them. */
const PID = 'p-ikj', PKID = 'p-peak';
let gOpen = !document.getElementById(PID) || window.G.answered(PID);
let pkOpen = !document.getElementById(PKID) || window.G.answered(PKID);
const hid = s => (!gOpen && s > 0) || (!pkOpen && s >= 4);
function gateNote() {
  const old = $('hGate'); if (old) old.remove();
  if (gOpen && pkOpen) return;
  const [rows, what, id] = gOpen ? [L.gateRowsPk, L.gateWhatPk, PKID] : [L.gateRows, L.gateWhat, PID];
  const p = document.createElement('p'); p.className = 'gated'; p.id = 'hGate';
  p.innerHTML = `<span>${esc(rows)} <a href="#${id}">${esc(what)}</a>.</span> <button class="btn sm" type="button">${esc(L.gateShow)}</button>`;
  p.querySelector('button').onclick = () => { if (gOpen) pkOpen = true; else gOpen = true; redraw(); };
  const leg = $('hF').parentElement.querySelector('.leg');
  (leg || $('hF')).after(p);
}
function redraw() { safe(gateNote); safe(hero); safe(table); safe(kv); }
document.addEventListener('predicted', e => { if (e.detail === PID) gOpen = true; if (e.detail === PKID) pkOpen = true; redraw(); });
const NS = [256, 512, 1024];
let hn = 256, live = {}, busy = false;
seg($('hN'), NS.map(String), 0, i => { if (busy) return; hn = NS[i]; live = {}; $('hSt').textContent = hn === 1024 ? L.slow : ''; safe(hero); safe(table); safe(kv); });
const JSF = [mmNaive, mmIkj, mmBlocked, mmPacked, mmUkr, null, null];
$('hRun').textContent = L.run;
$('hRun').onclick = async () => {
  if (busy) return; busy = true; G.busy($('hRun'), true); $('hRun').textContent = L.running;
  const n = hn; live = {}; hero(); table();
  const {A, B} = inputs(n), C = new Float32Array(n * n);
  const pause = () => new Promise(r => setTimeout(r, 30));
  for (let s = 0; s < 7; s++) {
    $('hSt').textContent = L.step(s + 1, 7, L.steps[s]);
    await pause();
    try {
      if (s < 5) { const f = JSF[s]; const t = timeSync(() => f(n, A, B, C)); live[s] = {t, err: check(n, A, B, C)}; }
      else if (s === 5) { if (!simd) throw new Error('wasm'); const t = timeSync(() => simd(n, n, n, A, B, C)); live[s] = {t, err: check(n, A, B, C)}; }
      else { if (!wasmMod) throw new Error('wasm'); const run = await parSetup(n, A, B); const t = await timeAsync(() => run(C)); live[s] = {t, err: check(n, A, B, C)}; }
      live[s].gf = 2 * n ** 3 / live[s].t / 1e9;
    } catch (e) { live[s] = {fail: true}; }
    safe(hero); safe(table); safe(kv);
  }
  $('hSt').textContent = L.done(n);
  busy = false; G.busy($('hRun'), false); $('hRun').textContent = L.run;
};

function logx(v, lo, hi, x0, x1) { return x0 + (Math.log10(v) - Math.log10(lo)) / (Math.log10(hi) - Math.log10(lo)) * (x1 - x0); }
function hero() {
  const fig = $('hF'), svg = $('hG'), W = fig.clientWidth, H = fig.clientHeight;
  if (!W) return;
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  const top = 46, bot = 30, x0 = 6, x1 = W - (W < 500 ? 66 : 84), lo = 0.1, hi = 4000, rh = (H - top - bot) / 7;
  const X = v => logx(Math.max(lo, Math.min(hi, v)), lo, hi, x0, x1);
  let o = '';
  [0.1, 1, 10, 100, 1000].forEach(v => { const x = X(v); o += `<line x1="${x}" x2="${x}" y1="${top - 6}" y2="${H - bot}" stroke="var(--ln2)" stroke-width="1.5"/><text class="ax" x="${x}" y="${H - bot + 18}" text-anchor="${v === 0.1 ? 'start' : 'middle'}">${nf(v, v < 1 ? 1 : 0)}</text>`; });
  o += `<text class="ax" x="${x0}" y="${top - 26}">${L.gflops}</text>`;
  const pk = [[peak('avx2_fma', 1), L.core1, 'end', 10], [peak('avx512_fma', 1), '', ''], [peak('avx2_fma', THR), L.coreN(THR), 'end', 26], [peak('avx512_fma', THR), '', '']];
  pk.forEach(([v, lab, an, dy]) => { if (!v) return; const x = X(v); o += `<line x1="${x}" x2="${x}" y1="${top - 8}" y2="${H - bot}" stroke="var(--ln)" stroke-width="2" stroke-dasharray="5 4"/>`; if (lab) o += `<text class="ax lb" x="${an === 'end' ? x - 4 : x + 4}" y="${top - dy}" text-anchor="${an}">${esc(lab)}</text>`; });
  for (let s = 0; s < 7; s++) {
    const y = top + s * rh, rec = recGF(CV[s], hn), lv = live[s];
    // the step name sits on a halo of the panel colour, so the grid and peak lines stop short of its letters
    o += NB ? `<text x="${x0}" y="${y + 15}" class="lb" style="font:500 13px var(--mono)">${s + 1} ${esc(L.steps[s])}</text>`
      : `<text x="${x0}" y="${y + 15}" class="lb" font-weight="600">${s + 1} ${esc(L.steps[s])}</text>`;
    const bh = Math.min(13, (rh - 22) / 2 - 1), yb = y + 21, yl = yb + bh + 3;
    // values sit on a plate of the panel colour: the dashed peak lines would otherwise show between their digits
    const plate = (x, y, t) => `<rect x="${x - 2}" y="${y - 11}" width="${String(t).length * 7.9 + 4}" height="14" fill="${NB ? 'var(--halo)' : 'var(--s2)'}"/>`;
    const rx = NB ? ' rx="3"' : '';
    if (rec !== null && hid(s)) o += `<text class="ax lb" x="${x0}" y="${yb + bh - 2}">${esc(L.gated)}</text>`;
    else if (rec !== null) o += `<rect x="${x0}" y="${yb}" width="${Math.max(2, X(rec) - x0)}" height="${bh}" fill="var(--b)"${rx}/>${plate(X(rec) + 5, yb + bh - 2, fmtGF(rec))}<text class="ax lb" x="${X(rec) + 5}" y="${yb + bh - 2}" style="fill:var(--b)">${fmtGF(rec)}</text>`;
    else o += `<text class="ax" x="${x0}" y="${yb + bh - 2}">C: ${esc(MM.length ? L.skipped : '—')}</text>`;
    if (lv && lv.gf) o += `<rect x="${x0}" y="${yl}" width="${Math.max(2, X(lv.gf) - x0)}" height="${bh}" fill="var(--r)"${rx}/>${plate(X(lv.gf) + 5, yl + bh - 2, fmtGF(lv.gf))}<text class="ax lb" x="${X(lv.gf) + 5}" y="${yl + bh - 2}" style="fill:var(--r)">${fmtGF(lv.gf)}</text>`;
    else if (lv && lv.fail) o += `<text class="ax" x="${x0}" y="${yl + bh - 2}">${esc(s === 6 ? L.noWorkers : L.notYet)}</text>`;
    else o += `<rect x="${x0}" y="${yl}" width="${(x1 - x0) * 0.22}" height="${bh}" fill="none" stroke="var(--yt)" stroke-width="${NB ? 1.5 : 2}" stroke-dasharray="6 4"${rx}/>`;
  }
  svg.innerHTML = o;
  // the legend's dashed swatch stands for steps not measured yet: shown only while one is on screen
  if ($('hNot')) $('hNot').hidden = Object.keys(live).length >= 7;
}
function table() {
  const h = `<thead><tr><th>${L.thStep}</th><th>${L.thLive}</th><th class="n">${L.gflops}</th><th class="n">${L.thErr}</th><th class="n">${L.thRec(hn)}</th></tr></thead>`;
  const rows = L.steps.map((st, s) => {
    const lv = live[s], rec = recGF(CV[s], hn), im = typeof L.impl[s] === 'function' ? L.impl[s](NW) : L.impl[s];
    return `<tr><td data-l="${L.thStep}">${s + 1} ${esc(st)}</td><td data-l="${L.thLive}">${esc(im)}</td><td class="n" data-l="${L.gflops}">${lv && lv.gf ? fmtGF(lv.gf) : '—'}</td><td class="n" data-l="${L.thErr}">${lv && lv.err !== undefined ? sci(lv.err) : '—'}</td><td class="n" data-l="${L.thRec(hn)}">${rec !== null ? (hid(s) ? '?' : fmtGF(rec)) : '—'}</td></tr>`;
  }).join('');
  $('hT').innerHTML = h + `<tbody>${rows}</tbody>`;
}
function kv() {
  const lv = Object.values(live).filter(x => x.gf), best = lv.length ? Math.max(...lv.map(x => x.gf)) : null;
  const sp = live[0] && live[0].gf && best ? best / live[0].gf : null;
  const rb = recGF('ukr_avx2_omp', hn), p2 = peak('avx2_fma', THR);
  const hk = !gOpen;
  $('hK').innerHTML = [[best ? fmtGF(best) : '—', L.bestLive], [sp ? '×' + nf(sp, 0) : '—', L.spLive], [rb !== null ? (hk || !pkOpen ? '?' : fmtGF(rb)) : '—', L.bestRec(THR)], [rb && p2 ? (hk || !pkOpen ? '?' : pct(rb / p2)) : '—', rb && p2 && !hk && !pkOpen ? L.frHid : L.frRec]]
    .map(a => `<div><b>${a[0]}</b>${a[1]}</div>`).join('');
}
$('hCap').textContent = MM.length ? L.cap(CPU, META.compiler || '?') : L.missing;
new ResizeObserver(() => safe(hero)).observe($('hF'));
safe(gateNote); safe(hero); safe(table); safe(kv);

/* ---------- recorded numbers in prose ---------- */
const times = x => ru ? `${nf(x, 0)} ${pl(Math.round(x), 'раз', 'раза', 'раз')}` : nf(x, 0);
if (!MM.length) document.querySelectorAll('#kCpu, #kGhz, #kP1, #kP8, #bL2, #hX256, #hX1024, #pNaive, #pIkj, #pX, #bIkj512, #bIkj1024, #bBl1024, #kBest, #kFr, #kFr2, #tX2048, #tX256').forEach(e => { e.textContent = '?'; });
else safe(() => {
  const n0 = recMS('naive', 1024), n1 = recMS('ikj', 1024), r0 = MM.find(r => r.version === 'naive' && r.n === 1024);
  $('hX256').textContent = times(recMS('naive', 256) / recMS('ukr_avx2_omp', 256)); $('hX1024').textContent = times(n0 / recMS('ukr_avx2_omp', 1024));
  $('pNaive').textContent = nf(n0, 0); $('pIkj').textContent = nf(n1, 0); $('pX').textContent = times(n0 / n1);
  $('pRuns').textContent = r0 && r0.runs === 1 ? L.oneRun : '';
  $('bIkj512').textContent = nf(recGF('ikj', 512), 0); $('bIkj1024').textContent = nf(recGF('ikj', 1024), 0); $('bBl1024').textContent = nf(recGF('blocked', 1024), 0);
  { const l2 = cacheBytes(META['L2 cache']); $('bL2').textContent = l2 ? nf(l2 / 1048576, l2 % 1048576 ? 1 : 0) : '?'; }
  $('kCpu').textContent = CPU; $('kGhz').textContent = nf(GHZ, 2);
  $('kP1').textContent = nf(peak('avx2_fma', 1), 0); $('kP8').textContent = nf(peak('avx512_fma', THR), 0);
  const b = recGF('ukr_avx2_omp', 2048);
  $('kBest').textContent = nf(b, 0); $('kFr').textContent = pct(b / peak('avx512_fma', THR)); $('kFr2').textContent = pct(b / peak('avx2_fma', THR));
  $('tX2048').textContent = nf(recGF('ukr_avx2_omp', 2048) / recGF('ukr_avx2', 2048), 1); $('tX256').textContent = nf(recGF('ukr_avx2_omp', 256) / recGF('ukr_avx2', 256), 1);
});
safe(() => {
  const hc = navigator.hardwareConcurrency;
  $('tHC').textContent = !hc ? '?' : ru ? `${hc} ${pl(hc, 'логическом процессоре', 'логических процессорах', 'логических процессорах')}` : hc;
  $('tW').textContent = ru ? `${NW} ${pl(NW, 'воркер', 'воркера', 'воркеров')}` : NW;
});

/* ---------- loop order ---------- */
const ORD = ['ijk', 'ikj', 'jik', 'jki', 'kij', 'kji'], N8 = 8;
let ord = 0, ot = 0, otimer = null;
function walkOf(o, inner) {
  const m = {A: ['i', 'k'], B: ['k', 'j'], C: ['i', 'j']}, r = {};
  for (const X in m) r[X] = m[X][1] === inner ? 'row' : m[X][0] === inner ? 'col' : 'fix';
  return r;
}
const linesPer = o => Object.values(walkOf(o, o[2])).reduce((s, w) => s + (w === 'row' ? 1 / 16 : w === 'col' ? 1 : 0), 0);
function idx(o, t) { const v = {}; v[o[0]] = Math.floor(t / 64); v[o[1]] = Math.floor(t / 8) % 8; v[o[2]] = t % 8; return v; }
function drawOrder() {
  const o = ORD[ord], v = idx(o, ot), sweep = [];
  for (let q = ot - (ot % 8); q <= ot; q++) sweep.push(idx(o, q));
  const grid = (id, r, c) => {
    const cell = 120 / N8; let s = '';
    for (let a = 0; a < N8; a++) for (let b = 0; b < N8; b++) {
      const cur = v[r] === a && v[c] === b, sw = sweep.some(u => u[r] === a && u[c] === b);
      // notebook: cells are rounded tiles with a gap of the card between them, and the matrix has no frame
      s += NB ? `<rect x="${b * cell + 1}" y="${a * cell + 1}" width="${cell - 2}" height="${cell - 2}" rx="2" fill="${cur ? 'var(--r)' : sw ? 'var(--y)' : 'var(--off)'}"/>`
        : `<rect x="${b * cell + .5}" y="${a * cell + .5}" width="${cell - 1}" height="${cell - 1}" fill="${cur ? 'var(--r)' : sw ? 'var(--y)' : 'var(--s2)'}" stroke="var(--ln2)" stroke-width="1"/>`;
    }
    if (!NB) s += `<rect x="0.5" y="0.5" width="119" height="119" fill="none" stroke="var(--ln)" stroke-width="2"/>`;
    $(id).innerHTML = s;
  };
  grid('oA', 'i', 'k'); grid('oB', 'k', 'j'); grid('oC', 'i', 'j');
  const w = walkOf(o, o[2]);
  $('oW').innerHTML = ['A', 'B', 'C'].map(X => `<div class="${w[X] === 'row' ? 'row1' : w[X]}"><b>${X}: ${L.ord[w[X]]}</b>${L.ordS[w[X]]}</div>`).join('');
  $('oCap').textContent = L.oCap(o.split('').join(', '), o[2]) + ` (i = ${v.i}, j = ${v.j}, k = ${v.k})`;
}
function orderBars() {
  bars($('oBars'), ORD.map((o, i) => ({label: i === ord ? `<b>▸ ${o.split('').join(', ')}</b>` : o.split('').join(', '), value: linesPer(o), text: nf(linesPer(o), 3), cls: linesPer(o) < 0.2 ? 'lo' : ''})));
}
const stopO = () => { if (otimer) { clearInterval(otimer); otimer = null; } $('oP').textContent = L.play; };
seg($('oO'), ORD.map(o => o.split('').join(', ')), 0, i => { ord = i; ot = 0; stopO(); drawOrder(); orderBars(); });
$('oP').textContent = L.play; $('oS').textContent = L.stepB; $('oR').textContent = L.reset;
$('oP').onclick = () => {
  if (RM) { ot = Math.min(511, ot - (ot % 8) + 8 + 7); if (ot > 511) ot = 0; drawOrder(); return; }
  if (otimer) { stopO(); return; }
  $('oP').textContent = L.pause;
  otimer = setInterval(() => { ot = (ot + 1) % 512; safe(drawOrder); }, 160);
};
$('oS').onclick = () => { stopO(); ot = (ot + 1) % 512; drawOrder(); };
$('oR').onclick = () => { stopO(); ot = 0; drawOrder(); };
safe(drawOrder); safe(orderBars);

/* ---------- blocking footprints ---------- */
function cacheBytes(s) {
  if (!s) return null;
  const m = String(s).match(/([\d.]+)\s*(KiB|MiB|GiB|K|M|G)?(?:.*?\((\d+)\s+instance)?/);
  if (!m) return null;
  const u = {KiB: 1024, K: 1024, MiB: 1048576, M: 1048576, GiB: 1073741824, G: 1073741824}[m[2] || 'KiB'];
  return +m[1] * u / (m[3] ? +m[3] : 1);
}
const CACHE = [cacheBytes(META['L1d cache']), cacheBytes(META['L2 cache']), cacheBytes(META['L3 cache'])];
const fmtB = b => b >= 1048576 ? nf(b / 1048576, b >= 10485760 ? 0 : 1) + ' ' + L.mib : nf(b / 1024, 0) + ' ' + L.kib;
function blocking() {
  const kc = +$('bKC').value, mc = +$('bMC').value, nc = +$('bNC').value, MR = 6, NR = 16;
  $('bKCo').textContent = kc; $('bMCo').textContent = mc; $('bNCo').textContent = nc;
  const fp = [4 * kc * (NR + MR), 4 * mc * kc, 4 * kc * nc];
  $('bLev').innerHTML = fp.map((b, i) => {
    const c = CACHE[i], f = c ? b / c : 0;
    return `<div class="lr"><div class="h"><span>${esc(L.lev[i])}</span><b>${fmtB(b)} / ${c ? fmtB(c) : '?'} · ${f <= 1 ? L.fits : L.over}</b></div><div class="t"><i class="${f > 1 ? 'over' : ''}" style="width:${Math.min(100, Math.max(.5, f * 100)).toFixed(1)}%"></i></div></div>`;
  }).join('');
  $('bCap').textContent = L.bCap(nf(2 * MR * NR / (4 * (MR + NR)), 2), nf(Math.ceil(nc / NR), 0));
}
['bKC', 'bMC', 'bNC'].forEach(id => $(id).addEventListener('input', () => safe(blocking)));
safe(blocking);

/* ---------- micro-kernel registers ---------- */
const ISA = [{regs: 16, lanes: 8, r: 'ymm'}, {regs: 32, lanes: 16, r: 'zmm'}, {regs: 32, lanes: 4, r: 'v'}];
let isa = 0, uPhase = -1, uTimer = null;
seg($('uI'), L.isas, 0, i => { isa = i; uPhase = -1; safe(ukDraw); });
function ukDraw() {
  const I = ISA[isa], MR = +$('uM').value, NV = +$('uN').value, NR = NV * I.lanes;
  $('uMo').textContent = MR; $('uNo').textContent = `${NV} (NR = ${NR})`;
  const used = MR * NV + NV + 1, over = used > I.regs;
  // the figure grows with MR so that every accumulator keeps a 30 px row and a readable name
  const fig = $('uF'), svg = $('uG'), W = fig.clientWidth, H = Math.max(330, 34 + 8 + MR * 30 + 34);
  fig.style.minHeight = H + 'px';
  if (W) {
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    const lx = 46, top = 34, cw = Math.min(110, (W - lx - 8) / NV), ch = Math.min(30, (H - top - 30) / MR);
    if (NB) { svg.innerHTML = ukNB(W, H, MR, NV, I, lx, top, cw, ch); return ukStats(MR, NV, I, used, over); }
    let o = `<text x="${lx}" y="16" font-weight="600">${esc(L.bvec)} (${NV} × ${I.lanes})</text>`;
    const ph = uPhase;   // -1 idle; 0 load B; 1..MR row i-1
    for (let j = 0; j < NV; j++) o += `<rect x="${lx + j * cw + 2}" y="20" width="${cw - 4}" height="${ch * .8}" fill="${ph === 0 ? 'var(--y)' : 'var(--s2)'}" stroke="var(--ln)" stroke-width="2"/><text class="ax" x="${lx + j * cw + cw / 2}" y="${20 + ch * .55}" text-anchor="middle" ${ph === 0 ? 'style="fill:var(--ony)"' : ''}>b${j}</text>`;
    let n = 0;
    for (let i = 0; i < MR; i++) {
      const y = top + 8 + i * ch, act = ph === i + 1;
      // a pill rather than a circle: a10 to a15 are wider than a 24 px circle
      o += `<rect x="${lx / 2 - 19}" y="${y + ch / 2 - 11}" width="38" height="22" rx="11" fill="${act ? 'var(--y)' : 'var(--s2)'}" stroke="var(--ln)" stroke-width="2"/><text class="ax" x="${lx / 2}" y="${y + ch / 2 + 4}" text-anchor="middle" ${act ? 'style="fill:var(--ony)"' : ''}>a${i}</text>`;
      for (let j = 0; j < NV; j++) {
        n++;
        const sp = NV + 1 + n > I.regs;
        o += `<rect x="${lx + j * cw + 2}" y="${y + 2}" width="${cw - 4}" height="${ch - 4}" fill="${sp ? 'var(--r)' : act ? 'var(--y)' : 'var(--b)'}" stroke="var(--ln)" stroke-width="2" ${sp ? 'stroke-dasharray="4 3"' : ''}/>`;
        if (ch >= 16) o += `<text class="ax" x="${lx + j * cw + cw / 2}" y="${y + ch / 2 + 4}" text-anchor="middle" style="fill:${act ? 'var(--ony)' : 'var(--on)'}">c${MR > 9 ? i + ',' + j : '' + i + j}</text>`;
      }
    }
    o += `<text class="ax" x="${lx}" y="${H - 8}">${esc(L.acc)}: ${MR} × ${NV}</text>`;
    svg.innerHTML = o;
  }
  ukStats(MR, NV, I, used, over);
}
function ukStats(MR, NV, I, used, over) {
  const NR = NV * I.lanes;
  const fmas = MR * NV, lds = NV + MR, lat = 4, cyc = Math.max(fmas / 2, lds / 2, lat), eff = fmas / 2 / cyc;
  const fpb = 2 * MR * NR / (4 * (MR + NR));
  $('uK').innerHTML = [[`${used} / ${I.regs}`, L.regs], [fmas, L.fmas], [lds, L.lds], [nf(fpb, 2), L.fpb], [over ? '—' : pct(eff), L.eff]].map(a => `<div><b>${a[0]}</b>${a[1]}</div>`).join('');
  $('uCap').textContent = over ? L.spill(used) : L.uCap(nf(cyc, 1), lat);
}
/* the register diagram in the notebook design: every register an outlined rounded box tinted by its role
   (B vectors and the broadcast in the edge colour, accumulators blue, the step's registers yellow, spilled red
   and dashed), its name in mono in the same hue */
function ukNB(W, H, MR, NV, I, lx, top, cw, ch) {
  const ph = uPhase, box = (x, y, w, h, c, dash, r = 6) => `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${r}" fill="${c}" fill-opacity=".16" stroke="${c}" stroke-width="1.5"${dash ? ' stroke-dasharray="4 3"' : ''}/>`;
  const lab = (x, y, t, c) => `<text x="${x}" y="${y}" text-anchor="middle" style="font:500 13px var(--mono);fill:${c}">${t}</text>`;
  let o = `<text x="${lx}" y="16" style="font:500 13px var(--mono);fill:var(--mut)">${esc(L.bvec)} (${NV} × ${I.lanes})</text>`;
  for (let j = 0; j < NV; j++) { const c = ph === 0 ? 'var(--y)' : 'var(--edge)'; o += box(lx + j * cw + 2, 22, cw - 4, ch * .78, c) + lab(lx + j * cw + cw / 2, 22 + ch * .39 + 4.5, 'b' + j, ph === 0 ? 'var(--y)' : 'var(--ink)'); }
  let n = 0;
  for (let i = 0; i < MR; i++) {
    const y = top + 8 + i * ch, act = ph === i + 1, ca = act ? 'var(--y)' : 'var(--edge)';
    o += box(lx / 2 - 19, y + ch / 2 - 11, 38, 22, ca, false, 11) + lab(lx / 2, y + ch / 2 + 4.5, 'a' + i, act ? 'var(--y)' : 'var(--ink)');
    for (let j = 0; j < NV; j++) {
      n++;
      const sp = NV + 1 + n > I.regs, c = sp ? 'var(--r)' : act ? 'var(--y)' : 'var(--b)';
      o += box(lx + j * cw + 2, y + 2, cw - 4, ch - 4, c, sp, 5);
      // the names take a darker blue and red in the light theme (matmul.css), so they keep 4.5:1 on the tinted fill
      if (ch >= 16) o += lab(lx + j * cw + cw / 2, y + ch / 2 + 4.5, 'c' + (MR > 9 ? i + ',' + j : '' + i + j), sp ? 'var(--ulr,var(--r))' : act ? 'var(--y)' : 'var(--ulb,var(--b))');
    }
  }
  return o + `<text class="ax" x="${lx}" y="${H - 8}">${esc(L.acc)}: ${MR} × ${NV}</text>`;
}
['uM', 'uN'].forEach(id => $(id).addEventListener('input', () => { uPhase = -1; safe(ukDraw); }));
$('uP').textContent = L.uPlay;
$('uP').onclick = () => {
  if (uTimer) clearInterval(uTimer);
  const MR = +$('uM').value;
  if (RM) { uPhase = -1; safe(ukDraw); return; }
  uPhase = 0; safe(ukDraw);
  uTimer = setInterval(() => { uPhase++; if (uPhase > MR) { clearInterval(uTimer); uTimer = null; uPhase = -1; } safe(ukDraw); }, 420);
};
new ResizeObserver(() => safe(ukDraw)).observe($('uF'));
safe(ukDraw);

/* ---------- roofline ---------- */
const RN = [256, 512, 1024, 2048];
let rn = 2048;
seg($('rfN'), RN.map(String), 3, i => { rn = RN[i]; safe(roof); });
$('rfBW').addEventListener('input', () => safe(roof));
function roof() {
  const bw = +$('rfBW').value; $('rfBWo').textContent = bw + ' ' + L.byte;
  const fig = $('rfF'), svg = $('rfG'), W = fig.clientWidth, H = fig.clientHeight;
  if (!W) return;
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  if (!MM.length || !PK.length) { svg.innerHTML = `<text class="ax" x="4" y="24">${esc(L.missing)}</text>`; return; }
  const l = 44, r = 10, t = 12, b = 40, xlo = 0.05, xhi = 20, ylo = 0.2, yhi = 5000;
  const X = v => logx(v, xlo, xhi, l, W - r), Y = v => H - b - (Math.log10(v) - Math.log10(ylo)) / (Math.log10(yhi) - Math.log10(ylo)) * (H - t - b);
  let o = '';
  [0.1, 1, 10].forEach(v => { o += `<line x1="${X(v)}" x2="${X(v)}" y1="${t}" y2="${H - b}" stroke="var(--ln2)"/><text class="ax" x="${X(v)}" y="${H - b + 16}" text-anchor="middle">${nf(v, v < 1 ? 1 : 0)}</text>`; });
  [1, 10, 100, 1000].forEach(v => { o += `<line x1="${l}" x2="${W - r}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--ln2)"/><text class="ax" x="${l - 4}" y="${Y(v) + 4}" text-anchor="end">${nf(v)}</text>`; });
  o += `<text class="ax" x="${W - r}" y="${H - 4}" text-anchor="end">${esc(L.rfAxX)}</text><text class="ax lb" x="${l + 6}" y="${t + 12}">${esc(L.rfAxY)}</text>`;
  const sc = GHZ * 2 * 2, ceils = [[sc, L.ceil.sc, 1], [peak('avx2_fma', 1), L.ceil.a2, 1], [peak('avx512_fma', 1), L.ceil.a5, 1], [peak('avx2_fma', THR), L.ceil.a2n(THR), THR], [peak('avx512_fma', THR), L.ceil.a5n(THR), THR]];
  const gbs = bw * GHZ;
  [[1, 'var(--ink)'], [THR, 'var(--mut)']].forEach(([c, col]) => {
    const B = gbs * c, top = Math.max(...ceils.filter(x => x[2] === c).map(x => x[0]));
    const xr = top / B;
    o += `<line x1="${X(xlo)}" y1="${Y(Math.max(ylo, B * xlo))}" x2="${X(Math.min(xhi, xr))}" y2="${Y(Math.min(top, B * Math.min(xhi, xr)))}" stroke="${col}" stroke-width="${NB ? 2 : 3}"/>`;
  });
  // boxes already taken by text and points: each point label below takes the first free place around its point
  const taken = [], hit = b => taken.some(t => b.x0 < t.x1 && b.x1 > t.x0 && b.y0 < t.y1 && b.y1 > t.y0);
  ceils.forEach(([v, lab, c]) => {
    const xs = v / (gbs * c), tw = (lab.length + 1 + nf(v, 0).length) * 7.9;
    taken.push({x0: W - r - 2 - tw, x1: W - r - 2, y0: Y(v) - 18, y1: Y(v) - 4});
    o += `<line x1="${X(Math.max(xlo, xs))}" x2="${X(xhi)}" y1="${Y(v)}" y2="${Y(v)}" stroke="${c === 1 ? 'var(--ink)' : 'var(--mut)'}" stroke-width="2" stroke-dasharray="${c === 1 ? '0' : '6 4'}"/><text class="ax lb" x="${W - r - 2}" y="${Y(v) - 7}" text-anchor="end">${esc(lab)} ${nf(v, 0)}</text>`;
  });
  // a narrow chart keeps only the number on the slanted roof: the full label would run into the ceiling labels
  o += `<text class="ax lb" x="${X(0.055)}" y="${Y(gbs * 0.055) - 8}" transform="rotate(${-Math.atan2(Y(gbs * 0.055) - Y(gbs * 0.55), X(0.55) - X(0.055)) * 180 / Math.PI} ${X(0.055)} ${Y(gbs * 0.055) - 8})">${W < 560 ? '' : esc(L.rfRoof) + ': '}${nf(gbs, 0)} ${L.gbs}</text>`;
  const ai = {naive: 0.25, ikj: 1 / 6, blocked: 1 / 6, packed: 1 / 6, ukr_c: 2 * 6 * 16 / (4 * 22), ukr_avx2: 2 * 6 * 16 / (4 * 22), ukr_avx2_omp: 2 * 6 * 16 / (4 * 22)};
  const jit = {ikj: 0.9, blocked: 1, packed: 1.1, ukr_c: 0.94, ukr_avx2: 1.06};
  const pts = CV.map(v => ({v, x: ai[v] * (jit[v] || 1), y: recGF(v, rn)})).filter(p => p.y);
  pts.forEach(p => { taken.push({x0: X(p.x) - 8, x1: X(p.x) + 8, y0: Y(p.y) - 8, y1: Y(p.y) + 8}); });
  pts.forEach(p => { const red = ['naive', 'ikj', 'blocked', 'packed'].includes(p.v); o += `<circle cx="${X(p.x)}" cy="${Y(p.y)}" r="6" fill="${red ? 'var(--r)' : 'var(--b)'}" stroke="${NB ? 'var(--halo)' : 'var(--ln)'}" stroke-width="2"/>`; });
  const lab = (x, y, s, an = 'start', dy = -10) => {
    const tw = s.length * 7.4, other = an === 'start' ? 'end' : 'start', cand = [];
    [dy, -10, 20, -24, 34, -38, 48].forEach(d => cand.push([an, d], [other, d]));
    const box = ([a, d]) => { const x0 = a === 'start' ? X(x) + 8 : X(x) - 8 - tw; return {x0, x1: x0 + tw, y0: Y(y) + d - 12, y1: Y(y) + d + 3}; };
    const inside = q => q.x0 >= l && q.x1 <= W - r && q.y0 >= t && q.y1 <= H - b;
    // the first free place; failing that, the place inside the chart that overlaps least
    const over = q => taken.reduce((sum, u) => sum + Math.max(0, Math.min(q.x1, u.x1) - Math.max(q.x0, u.x0)) * Math.max(0, Math.min(q.y1, u.y1) - Math.max(q.y0, u.y0)), 0);
    const [a, d] = cand.find(c => inside(box(c)) && !hit(box(c))) || cand.filter(c => inside(box(c))).sort((p, q) => over(box(p)) - over(box(q)))[0] || cand[0];
    taken.push(box([a, d]));
    return `<text class="lb" x="${X(x) + (a === 'start' ? 8 : -8)}" y="${Y(y) + d}" text-anchor="${a}" font-size="14">${esc(s)}</text>`;
  };
  const g = v => recGF(v, rn);
  if (g('naive')) o += lab(0.25, g('naive'), L.rfPts.naive, 'start', 18);
  if (g('packed')) o += lab(1 / 6, Math.min(g('ikj'), g('blocked'), g('packed')), L.rfPts.ikj, 'start', 24);
  if (g('ukr_avx2')) o += lab(2.18, g('ukr_avx2'), L.rfPts.ukr, 'end', 20);
  if (g('ukr_avx2_omp')) o += lab(2.18, g('ukr_avx2_omp'), L.rfPts.omp(THR), 'end', 4);
  svg.innerHTML = o;
}
new ResizeObserver(() => safe(roof)).observe($('rfF'));
safe(roof);

/* ---------- threads: recorded speed-up ---------- */
if (!MM.length) $('thB').innerHTML = `<p class="m">${esc(L.missing)}</p>`;
else safe(() => {
  bars($('thB'), RN.map(n => { const s = recGF('ukr_avx2_omp', n) / recGF('ukr_avx2', n); return {label: 'n = ' + n, value: s, text: '×' + nf(s, 1), cls: 'lo'}; }), THR);
  $('thCap').textContent = L.thCap(THR);
});

/* ---------- recorded: GFLOP/s against n ---------- */
const SER = [
  {v: 'naive', c: 'var(--r)', d: '6 4', m: 'c'}, {v: 'ikj', c: 'var(--r)', d: '0', m: 's'}, {v: 'blocked', c: 'var(--r)', d: '2 3', m: 't'}, {v: 'packed', c: 'var(--r)', d: '10 3', m: 'd'},
  {v: 'ukr_c', c: 'var(--b)', d: '6 4', m: 'c'}, {v: 'ukr_avx2', c: 'var(--b)', d: '0', m: 's'}, {v: 'ukr_avx2_omp', c: 'var(--ink)', d: '0', m: 'd'}];
const mark = (m, x, y, c, hollow) => {
  const f = hollow ? (NB ? 'var(--halo)' : 'var(--s2)') : c, st = `fill="${f}" stroke="${c}" stroke-width="${NB ? 1.5 : 2}"`;
  if (m === 'c') return `<circle cx="${x}" cy="${y}" r="${NB ? 4.5 : 5}" ${st}/>`;
  if (m === 's') return `<rect x="${x - 5}" y="${y - 5}" width="10" height="10"${NB ? ' rx="2"' : ''} ${st}/>`;
  if (m === 't') return `<polygon points="${x},${y - 6} ${x + 6},${y + 5} ${x - 6},${y + 5}" ${st}/>`;
  return `<polygon points="${x},${y - 6} ${x + 6},${y} ${x},${y + 6} ${x - 6},${y}" ${st}/>`;
};
function recChart() {
  const fig = $('rcF'), svg = $('rcG'), W = fig.clientWidth, H = fig.clientHeight;
  if (!W) return;
  if (!MM.length) { svg.setAttribute('viewBox', `0 0 ${W} 40`); svg.innerHTML = `<text class="ax" x="4" y="24">${esc(L.missing)}</text>`; return; }
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  const l = 44, r = 16, t = 14, b = 40, ylo = 0.2, yhi = 2000;
  // the first and last n sit 14 px inside the plot, clear of the value labels on the left
  const X = n => l + 14 + (Math.log2(n) - 8) / 3 * (W - l - r - 28), Y = v => H - b - (Math.log10(v) - Math.log10(ylo)) / (Math.log10(yhi) - Math.log10(ylo)) * (H - t - b);
  let o = '';
  [1, 10, 100, 1000].forEach(v => { o += `<line x1="${l}" x2="${W - r}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--ln2)"/><text class="ax" x="${l - 4}" y="${Y(v) + 4}" text-anchor="end">${nf(v)}</text>`; });
  RN.forEach(n => { o += `<text class="ax" x="${X(n)}" y="${H - b + 18}" text-anchor="middle">${n}</text>`; });
  o += `<text class="ax" x="${(l + W - r) / 2}" y="${H - 3}" text-anchor="middle">n</text>`;
  // each peak line is named at its right end, above the line, where no series comes close
  [[peak('avx2_fma', 1), L.ceil.a2], [peak('avx2_fma', THR), L.ceil.a2n(THR)]].forEach(([v, lab]) => { if (v) o += `<line x1="${l}" x2="${W - r}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--ln)" stroke-width="2" stroke-dasharray="5 4"/><text class="ax lb" x="${W - r}" y="${Y(v) - 6}" text-anchor="end">${esc(lab)} ${nf(v, 0)}</text>`; });
  SER.forEach(s => {
    const pts = RN.map(n => ({n, g: recGF(s.v, n)})).filter(p => p.g !== null);
    o += `<polyline points="${pts.map(p => `${X(p.n)},${Y(p.g)}`).join(' ')}" fill="none" stroke="${s.c}" stroke-width="2.5" stroke-dasharray="${s.d}"/>`;
    pts.forEach(p => { o += mark(s.m, X(p.n), Y(p.g), s.c, false); });
    RN.filter(n => recGF(s.v, n) === null && MM.some(r => r.version === s.v && r.n === n)).forEach(n => { o += mark(s.m, X(n), H - b - 8, s.c, true); });
  });
  svg.innerHTML = o;
}
$('rcL').innerHTML = SER.map(s => `<span><svg width="34" height="14" aria-hidden="true" style="vertical-align:-2px"><line x1="0" x2="34" y1="7" y2="7" stroke="${s.c}" stroke-width="2.5" stroke-dasharray="${s.d}"/>${mark(s.m, 17, 7, s.c, false)}</svg> ${esc(L.vers[s.v])}</span>`).join('');
$('rcCap').textContent = L.rcCap(MM.filter(r => typeof r.gflops !== 'number').map(r => `${r.version}, n = ${r.n}`).join('; '), THR);
new ResizeObserver(() => safe(recChart)).observe($('rcF'));
safe(recChart);
}
