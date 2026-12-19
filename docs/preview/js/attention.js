/* Chapter 14: attention as a compiler problem. The hero animates attention over tiles of the S x S
   score matrix, naive (S and P through memory) or fused with online softmax (S never leaves the chip),
   with the running maximum and sum of a picked row computed on real numbers and a traffic model.
   Then: a cost model of the naive kernels on the recorded GPU; online softmax step by step on a row
   the reader can change; the IO trade-off of the tile size; toyc's attention program, how far TC.fuse
   gets, and a pattern-matching rewrite of this chapter that replaces the matched subgraph with one
   fused attention node; naive and tiled online-softmax attention in JavaScript, checked against each
   other and against TC.run, timed with G.timeCPU; the recorded GPU runs; and FlexAttention's block
   masks. The rewrite, the tiled attention and every model are this chapter's own, on top of TC. */
{
const {$, esc, nf, seg, safe, lang, RM, rec, recMeta, timeCPU, bars, pl, answered} = window.G, TC = window.TC;
const ru = lang === 'ru';
const TM = ru ? 'модель' : 'model', TL = ru ? 'вживую, ваш браузер' : 'live, your browser', TR = ru ? 'записано' : 'recorded';
const HEADS = 16, D = 64, E = 2;   // as in the recorded run: batch 1, 16 heads, head dim 64, fp16
const BW = 616e9, TF = 54e12, LAUNCH = 5e-6;   // RTX 2080 Ti: memory bandwidth by specification, fp16 tensor rate with fp32 accumulation (about)

const L = ru ? {
  modes: ['слитое, онлайн softmax', 'наивное: S и P в памяти'],
  play: 'Пуск', pause: 'Пауза', step: 'Шаг', reset: 'Сначала',
  kv: ['трафик DRAM: наивное', 'трафик DRAM: слитое', 'пиковая память под S и P', 'на кристалле на программу'],
  phase: ['S = Q·Kᵀ → память', 'S · scale: чтение и запись', 'softmax: чтение S, запись P', 'O = P·V: чтение P'],
  fstep: (j, n) => `блок K/V ${j} из ${n}: его обрабатывает каждая программа (строка блоков Q), а тайл S живёт только в регистрах`,
  nstep: (p, j, n) => `ядро ${p + 1} из 4, «${['S = Q·Kᵀ', 'умножение на scale', 'softmax', 'P·V'][p]}», столбец тайлов ${j} из ${n}`,
  start: 'Нажмите «Пуск» или «Шаг».',
  row: r => `Строка ${r}`, pickRow: 'щёлкните по матрице или выберите строку стрелками',
  gate: 'после ответа на вопрос ниже', gateUp: 'после ответа на вопрос выше', rowLbl: 'Строка матрицы оценок: стрелки вверх и вниз выбирают строку',
  rowF: (m, l, a) => `текущий максимум m = ${m}, сумма l = ${l}, последний множитель α = exp(m_old − m_new) = ${a}`,
  rowDone: (l, d, o) => `Проход окончен, l = ${l}. Прямой расчёт Σ exp(s − max s) даёт то же значение с расхождением ${d}. Выход строки после деления на l отличается от точного softmax·V на ${o}.`,
  rowN: 'В наивном варианте вся строка S сначала записывается в память, потом читается снова.',
  legF: ['считается на кристалле', 'посчитано и выброшено', 'ещё впереди'], legN: ['записано в память', 'читается этим ядром', 'ещё не тронуто'],
  bytes: 'байт', heads: `${HEADS} голов, d = ${D}, fp16`,
  smem: k => `${k} разделяемой памяти`, regs: k => `${k} в регистрах`,
  cost: ['Q·Kᵀ', '× scale', 'softmax', 'P·V', 'слитое'],
  costCap: (r, t) => `Каждое ядро на 2080 Ti занимает максимум из времени памяти (${nf(BW / 1e9)} ГБ/с) и арифметики (около ${nf(TF / 1e12)} ТФЛОП/с, fp16 с накоплением в fp32), плюс 5 мкс на запуск. ${r}${t}`,
  vsRec: (S, rn, rt, a, b) => [` При S = ${S} записанный ниже прогон дал ${rn ? `${rn} для наивного варианта (${a} времени модели) и ` : ''}${rt} для ядра Triton (${b} времени модели)`, '. Модель берёт каждое ядро на полной пропускной способности и пиковой арифметике и считает каждое перечитывание K и V трафиком DRAM.'],
  memB: 'память', cmpB: 'арифметика',
  memBound: f => `Из времени наивного варианта ${f} % уходит на ядра, упирающиеся в память.`,
  ofl: 'наивный exp переполнился: ∞', inf: '∞ (переполнение)',
  oth: ['блок', 'max блока', 'm', 'α = exp(m_old − m)', 'l', 'acc'],
  oCap: (d1, d2) => `Онлайн-результат против прямого softmax: суммы различаются на ${d1}, взвешенные суммы на ${d2}.`,
  oStart: 'Нажмите «Шаг»: один блок за раз.',
  oRows: ['Новая строка', 'Большие числа'],
  ioCap: (s, d) => `S = ${s}, d = ${d}, одна голова, fp16. Чем больше тайл Q, тем реже перечитываются K и V, но тем больше памяти на кристалле нужно программе.`,
  ioY: 'байт DRAM (лог.)', ioX: 'BLOCK_M (тайл Q)', ioOn: 'на кристалле', ioNaive: 'наивное', ioTiled: 'тайлы',
  why: ['ядер', 'промежуточных байт', 'байт всего'],
  whyCap: (k, s) => `Слияние: ${k} ${pl(k, 'ядро', 'ядра', 'ядер')}. Промежуточные значения размера S × S = ${s}: максимум, вычитание с exp, сумма и деление — каждое в своём ядре или между ядрами, потому что редукция — граница слияния.`,
  rw: ['слияние', 'слияние + переписывание этой главы'],
  rwCap: (n) => `Переписывание нашло подграф из ${n} операций (жёлтые) — matmul, масштаб, softmax, matmul — и заменило его одной операцией attention, которую ядро с онлайн softmax вычисляет за один проход. Это не слияние, потому что в новом ядре другие операции.`,
  noMatch: 'Шаблон не найден: переписывание применяется только к softmax(q @ k.T · c) @ v.',
  run: 'Измерить в этом браузере', running: 'Измеряю…',
  lth: ['S', 'наивное', 'тайлы с онлайн softmax', 'наивное / тайлы', 'память под оценки: наивное / тайлы', 'расхождение', 'против интерпретатора'],
  liveCap: d => `Обе версии на JavaScript, одна голова, d = ${D}, float32, тайлы 64 × 64. Наибольшее расхождение между ними ${d}. Под S в наивном варианте выделяется S² чисел, а в тайловом 64 × 64.`,
  liveMod: 'байт через память',
  noRec: 'Записи GPU нет в этой сборке.',
  rth: ['метод', 'S', 'время, мкс', 'ТФЛОП/с', 'пик памяти, МиБ', 'расхождение'],
  beT: ['бэкенд', 'статус', 'ядра'],
  meth: {naive: 'наивное (torch)', compiled: 'torch.compile', sdpa: 'SDPA', triton: 'Triton, онлайн softmax'},
  mods: ['без маски', 'причинная', 'скользящее окно', 'документы', 'ALiBi (score_mod)', 'softcap (score_mod)'],
  flexCap: (f, e, p) => `Блоки ${f} полных, ${p} частичных, ${e} пустых (пропускаются). Ядро считает ${'{0}'}% тайлов.`,
} : {
  modes: ['fused, online softmax', 'naive: S and P through memory'],
  play: 'Play', pause: 'Pause', step: 'Step', reset: 'Reset',
  kv: ['DRAM traffic: naive', 'DRAM traffic: fused', 'peak memory for S and P', 'on chip per program'],
  phase: ['S = Q·Kᵀ → memory', 'S · scale: read and write', 'softmax: read S, write P', 'O = P·V: read P'],
  fstep: (j, n) => `K/V block ${j} of ${n}: every program (a row of Q blocks) processes it, and the S tile lives only in registers`,
  nstep: (p, j, n) => `kernel ${p + 1} of 4, "${['S = Q·Kᵀ', 'multiply by scale', 'softmax', 'P·V'][p]}", column of tiles ${j} of ${n}`,
  start: 'Press Play or Step.',
  row: r => `Row ${r}`, pickRow: 'click the matrix, or focus it and use the arrow keys, to pick a row',
  gate: 'after you answer the Predict below', gateUp: 'after you answer the Predict above', rowLbl: 'Row of the score matrix: the up and down arrow keys pick a row',
  rowF: (m, l, a) => `running maximum m = ${m}, sum l = ${l}, last factor α = exp(m_old − m_new) = ${a}`,
  rowDone: (l, d, o) => `The pass is over, with l = ${l}. Computing Σ exp(s − max s) directly gives the same value to within ${d}. The row's output, divided by l, differs from the exact softmax·V by ${o}.`,
  rowN: 'In the naive version the whole row of S is first written to memory, then read back.',
  legF: ['computed on chip', 'computed and discarded', 'still ahead'], legN: ['written to memory', 'read by this kernel', 'not touched yet'],
  bytes: 'bytes', heads: `${HEADS} heads, d = ${D}, fp16`,
  smem: k => `${k} of shared memory`, regs: k => `${k} in registers`,
  cost: ['Q·Kᵀ', '× scale', 'softmax', 'P·V', 'fused'],
  costCap: (r, t) => `Each kernel on the 2080 Ti takes the longer of its memory time (${nf(BW / 1e9)} GB/s) and its arithmetic time (about ${nf(TF / 1e12)} TFLOP/s, fp16 with fp32 accumulation), plus 5 µs per launch. ${r}${t}`,
  vsRec: (S, rn, rt, a, b) => [` At S = ${S} the record below measured ${rn ? `${rn} for the naive version (${a} the model's time) and ` : ''}${rt} for the Triton kernel (${b} the model's time)`, '. The model takes every kernel at full bandwidth and peak arithmetic and counts every re-read of K and V as DRAM traffic.'],
  memB: 'memory', cmpB: 'arithmetic',
  memBound: f => `${f}% of the naive version's time goes to kernels limited by memory.`,
  ofl: 'naive exp overflowed: ∞', inf: '∞ (overflow)',
  oth: ['block', 'block max', 'm', 'α = exp(m_old − m)', 'l', 'acc'],
  oCap: (d1, d2) => `Online result against direct softmax: the sums differ by ${d1}, the weighted sums by ${d2}.`,
  oStart: 'Press Step: one block at a time.',
  oRows: ['New row', 'Large numbers'],
  ioCap: (s, d) => `S = ${s}, d = ${d}, one head, fp16. A larger Q tile re-reads K and V less often but needs more memory on chip per program.`,
  ioY: 'DRAM bytes (log)', ioX: 'BLOCK_M (Q tile)', ioOn: 'on chip', ioNaive: 'naive', ioTiled: 'tiled',
  why: ['kernels', 'intermediate bytes', 'bytes in all'],
  whyCap: (k, s) => `Fusion: ${k} kernels. Intermediates of size S × S = ${s}: the maximum, the subtraction with exp, the sum and the division each sit in their own kernel or between kernels, because a reduction is a fusion boundary.`,
  rw: ['fusion', 'fusion + this chapter\'s rewrite'],
  rwCap: (n) => `The rewrite found a subgraph of ${n} operations (yellow), matmul, scale, softmax, matmul, and replaced it with one attention operation, which a kernel with online softmax computes in one pass. This is not fusion, because the new kernel performs different operations.`,
  noMatch: 'No match: the rewrite applies only to softmax(q @ k.T · c) @ v.',
  run: 'Measure in this browser', running: 'Measuring…',
  lth: ['S', 'naive', 'tiles, online softmax', 'naive / tiles', 'memory for scores: naive / tiles', 'difference', 'vs the interpreter'],
  liveCap: d => `Both versions in JavaScript, one head, d = ${D}, float32, 64 × 64 tiles. The largest difference between them is ${d}. The naive version allocates S² numbers for S, and the tiled one 64 × 64.`,
  liveMod: 'bytes through memory',
  noRec: 'No GPU record in this build.',
  rth: ['method', 'S', 'time, µs', 'TFLOP/s', 'peak memory, MiB', 'difference'],
  beT: ['backend', 'status', 'kernels'],
  meth: {naive: 'naive (torch ops)', compiled: 'torch.compile', sdpa: 'SDPA', triton: 'Triton, online softmax'},
  mods: ['no mask', 'causal', 'sliding window', 'documents', 'ALiBi (score_mod)', 'softcap (score_mod)'],
};

const U_ = ru ? ['Б', 'КиБ', 'МиБ', 'ГиБ'] : ['B', 'KiB', 'MiB', 'GiB'];
const fmtB = b => b >= 2 ** 30 ? nf(b / 2 ** 30, 1) + ' ' + U_[3] : b >= 2 ** 20 ? nf(b / 2 ** 20, 1) + ' ' + U_[2] : b >= 1024 ? nf(b / 1024, b % 1024 ? 1 : 0) + ' ' + U_[1] : nf(b) + ' ' + U_[0];
// 3.8e-6 in English; 3,8 · 10⁻⁶ in Russian, which writes a decimal comma and no e-notation
const SUP = {'-': '⁻', '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴', '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹'};
const ex = (v, d = 1) => { if (!ru || !isFinite(v)) return v.toExponential(d); const [m, e] = v.toExponential(d).split('e'); return +e === 0 ? nf(+m, d) : `${nf(+m, d)} · 10${String(+e).replace(/./g, c => SUP[c])}`; };
const fx = (v, d = 3) => isFinite(v) ? (Math.abs(v) >= 1e4 || (Math.abs(v) < 1e-3 && v !== 0) ? ex(v, 2) : nf(v, d)).replace(/^-/, '−') : String(v);
const svgW = el => Math.max(200, el.clientWidth);
const si = v => ru ? (v >= 1e9 ? nf(v / 1e9) + ' ГБ' : v >= 1e6 ? nf(v / 1e6) + ' МБ' : v >= 1e3 ? nf(v / 1e3) + ' кБ' : nf(v) + ' Б') : (v >= 1e9 ? nf(v / 1e9) + ' GB' : v >= 1e6 ? nf(v / 1e6) + ' MB' : v >= 1e3 ? nf(v / 1e3) + ' kB' : nf(v) + ' B');
let seed = 1;
const rnd = () => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed / 2 ** 32; };
const gauss = () => { const u = Math.max(1e-9, rnd()), v = rnd(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };

/* ---------- traffic model, per layer of 16 heads ---------- */
function traffic(S, Bq) {
  const sd = S * D, s2 = S * S;
  const naive = HEADS * E * (2 * sd + s2 + 2 * s2 + 2 * s2 + s2 + sd + sd);
  const fused = HEADS * E * (sd + 2 * sd * Math.ceil(S / Bq) + sd);
  return {naive, fused, peakN: HEADS * E * 2 * s2, peakF: 0};
}
function onChip(Bq, Bk) { return {smem: (Bq * D + 2 * Bk * D) * E, regs: (Bq * Bk + Bq * D + 2 * Bq) * 4}; }

/* ---------- hero ---------- */
// the notebook design preview draws the tile matrix and the block mask as tinted, outlined cells
const NB = document.documentElement.dataset.style === 'notebook';
const HATCH = 'repeating-linear-gradient(45deg,color-mix(in srgb,var(--mut) 55%,var(--off)) 0 2px,var(--off) 2px 7px)', PALE_R = 'color-mix(in srgb,var(--r) 45%,var(--s2))';
// notebook swatches: the same tints the matrix uses, over the matrix's own ground
const NB_B = 'color-mix(in srgb,var(--b) 35%,var(--code))', NB_HATCH = 'repeating-linear-gradient(45deg,color-mix(in srgb,var(--mut) 50%,var(--code)) 0 1.5px,var(--code) 1.5px 7px)',
  NB_R1 = 'color-mix(in srgb,var(--r) 20%,var(--code))', NB_R2 = 'color-mix(in srgb,var(--r) 40%,var(--code))';
const HS = [256, 1024, 4096, 16384], HB = [16, 32, 64, 128];
const H = {S: 1024, Bq: 64, Bk: 64, mode: 0};
let st = 0, timer = 0, pickR = 377, rowData = null;
seg($('hSq'), HS.map(String), 1, i => { H.S = HS[i]; reset(); });
seg($('hBq'), HB.map(String), 2, i => { H.Bq = HB[i]; reset(); });
seg($('hBk'), HB.map(String), 2, i => { H.Bk = HB[i]; reset(); });
seg($('hMo'), L.modes, 0, i => { H.mode = i; reset(); });
$('hPlay').textContent = L.play; $('hStep').textContent = L.step; $('hReset').textContent = L.reset;
const steps = () => (H.mode ? 4 : 1) * Math.ceil(H.S / H.Bk);
$('hStep').onclick = () => { stop(); if (st < steps()) st++; draw(); };
$('hReset').onclick = () => { stop(); st = 0; draw(); };
$('hPlay').onclick = () => {
  if (timer) { stop(); return; }
  if (st >= steps()) st = 0;
  if (RM) { st = steps(); draw(); return; }   // reduced motion: the end state at once, no animation
  $('hPlay').textContent = L.pause;
  const n = steps(), per = Math.max(1, Math.round(n / 48));
  timer = setInterval(() => { st = Math.min(n, st + per); safe(draw); if (st >= n) stop(); }, RM ? 700 : 110);
};
function stop() { clearInterval(timer); timer = 0; $('hPlay').textContent = L.play; }
function reset() { stop(); st = 0; pickR = Math.floor(H.S * 0.37); makeRow(); hero(); }

// the picked row's scores on real numbers: q_r and every k_j drawn from N(0, 1), s_j = q·k / sqrt(d); v_j's first 4 dims
function makeRow() {
  seed = 12345 + pickR * 7;
  const q = Float64Array.from({length: D}, gauss);
  seed = 999;
  const s = new Float64Array(H.S), v = [];
  for (let j = 0; j < H.S; j++) { let a = 0; for (let t = 0; t < D; t++) a += q[t] * gauss(); s[j] = a / Math.sqrt(D); v.push([gauss(), gauss()]); }
  const mx = Math.max(...s); let l = 0; const o = [0, 0];
  for (let j = 0; j < H.S; j++) { const p = Math.exp(s[j] - mx); l += p; o[0] += p * v[j][0]; o[1] += p * v[j][1]; }
  rowData = {s, v, mx, l, o: [o[0] / l, o[1] / l]};
}
// running state of online softmax after `blocks` K blocks
function online(blocks) {
  const {s, v} = rowData; let m = -Infinity, l = 0, a = 1; const acc = [0, 0];
  for (let b = 0; b < blocks; b++) {
    const j0 = b * H.Bk, j1 = Math.min(H.S, j0 + H.Bk);
    let bm = -Infinity; for (let j = j0; j < j1; j++) bm = Math.max(bm, s[j]);
    const mn = Math.max(m, bm); a = Math.exp(m - mn);
    l *= a; acc[0] *= a; acc[1] *= a;
    for (let j = j0; j < j1; j++) { const p = Math.exp(s[j] - mn); l += p; acc[0] += p * v[j][0]; acc[1] += p * v[j][1]; }
    m = mn;
  }
  return {m, l, a, acc};
}

function hero() {
  const t = traffic(H.S, H.Bq), oc = onChip(H.Bq, H.Bk);
  // the peak memory answers the Predict below (S and P at S = 16 384): it waits for an answer
  const kv = [[fmtB(t.naive), L.heads], [fmtB(t.fused), ru ? `в ${nf(t.naive / t.fused, 1)} раза меньше` : `×${nf(t.naive / t.fused, 1)} less`], answered('p-scores') ? [fmtB(t.peakN), ru ? 'наивное; у слитого 0' : 'naive; fused: 0'] : ['—', L.gate], [fmtB(oc.smem + oc.regs), `${L.smem(fmtB(oc.smem))}, ${L.regs(fmtB(oc.regs))}`]];
  $('hK').innerHTML = kv.map((x, i) => `<div>${L.kv[i]}<b>${x[0]}</b><small>${esc(x[1])}</small></div>`).join('');
  draw();
}

function draw() {
  const svg = $('hG'), W0 = svgW(svg.parentElement), nQ = Math.ceil(H.S / H.Bq), nK = Math.ceil(H.S / H.Bk);
  const lab = 26, M = Math.min(W0 - lab - 48, 520), sx = M / nK, sy = M / nQ, x0 = lab, y0 = lab;
  // tiles computed and discarded are hatched, so that they never read as the untouched ones (both are grey in the dark theme)
  let o = `<defs><pattern id="hHatch" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="7" height="7" fill="var(--off)"/><line x1="1" y1="0" x2="1" y2="7" stroke="var(--mut)" stroke-width="2" opacity=".55"/></pattern></defs>`;
  // Q blocks on the left, K/V blocks on top (inputs: yellow)
  const qStep = Math.max(1, Math.ceil(nQ / 64)), kStep = Math.max(1, Math.ceil(nK / 64));
  if (NB) {
    o = `<defs><pattern id="hHatch" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><line x1="1" y1="0" x2="1" y2="7" stroke="var(--mut)" stroke-width="1.5" opacity=".5"/></pattern></defs>`;
    const blk = (x, y, w, h) => { const big = Math.min(w, h) > 6; return `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${big ? 2 : 0}" fill="var(--y)" fill-opacity="${big ? .18 : .7}" stroke="var(--y)" stroke-width="${big ? 1 : 0}"/>`; };
    for (let i = 0; i < nQ; i += qStep) o += blk(5, y0 + i * sy + 1, 14, Math.max(1, sy * qStep - 2));
    for (let j = 0; j < nK; j += kStep) o += blk(x0 + j * sx + 1, 5, Math.max(1, sx * kStep - 2), 14);
    o += `<rect x="${x0}" y="${y0}" width="${M}" height="${M}" fill="var(--code)"/>`;
  } else {
  for (let i = 0; i < nQ; i += qStep) o += `<rect x="4" y="${y0 + i * sy}" width="16" height="${Math.max(1, sy * qStep - 1)}" fill="var(--y)" stroke="var(--ln)" stroke-width="${sy * qStep > 6 ? 1.5 : 0}"/>`;
  for (let j = 0; j < nK; j += kStep) o += `<rect x="${x0 + j * sx}" y="4" width="${Math.max(1, sx * kStep - 1)}" height="16" fill="var(--y)" stroke="var(--ln)" stroke-width="${sx * kStep > 6 ? 1.5 : 0}"/>`;
  o += `<rect x="${x0}" y="${y0}" width="${M}" height="${M}" fill="var(--s2)"/>`;
  }
  const leg = $('hLeg');
  if (!H.mode) {
    const j = Math.min(st, nK);   // columns done
    if (j > 0) o += `<rect x="${x0}" y="${y0}" width="${(j - (st <= nK && st > 0 ? 1 : 0)) * sx}" height="${M}" fill="url(#hHatch)"/>`;
    if (st > 0 && st <= nK) o += NB ? `<rect x="${x0 + (st - 1) * sx}" y="${y0}" width="${Math.max(2, sx)}" height="${M}" fill="var(--b)" fill-opacity=".35" stroke="var(--b)" stroke-width="1.5"/>` : `<rect x="${x0 + (st - 1) * sx}" y="${y0}" width="${Math.max(2, sx)}" height="${M}" fill="var(--b)"/>`;
    $('hSt').textContent = st === 0 ? L.start : L.fstep(Math.min(st, nK), nK);
    leg.innerHTML = (NB ? [[NB_B, L.legF[0]], [NB_HATCH, L.legF[1]], ['var(--code)', L.legF[2]]] : [['var(--b)', L.legF[0]], [HATCH, L.legF[1]], ['var(--s2)', L.legF[2]]]).map(([c, t]) => `<span><i style="background:${c}"></i>${esc(t)}</span>`).join('');
  } else {
    const p = Math.min(3, Math.floor(Math.max(0, st - 1) / nK)), j = st === 0 ? 0 : (st - 1) % nK + 1;
    // written to memory: pale red; read back by the current kernel: full red; the current column of tiles: an ink frame
    const written = st === 0 ? 0 : p > 0 ? nK : j;
    if (written) o += `<rect x="${x0}" y="${y0}" width="${written * sx}" height="${M}" fill="var(--r)" opacity="${NB ? .2 : .45}"/>`;
    if (p > 0) o += `<rect x="${x0}" y="${y0}" width="${j * sx}" height="${M}" fill="var(--r)"${NB ? ' opacity=".4"' : ''}/>`;
    if (st > 0) o += `<rect x="${x0 + (j - 1) * sx}" y="${y0}" width="${Math.max(2, sx)}" height="${M}" fill="none" stroke="var(--ink)" stroke-width="${NB ? 1.5 : 3}"/>`;
    $('hSt').textContent = st === 0 ? L.start : L.nstep(p, j, nK) + ' · ' + L.phase[p];
    leg.innerHTML = (NB ? [[NB_R1, L.legN[0]], [NB_R2, L.legN[1]], ['var(--code)', L.legN[2]]] : [[PALE_R, L.legN[0]], ['var(--r)', L.legN[1]], ['var(--s2)', L.legN[2]]]).map(([c, t]) => `<span><i style="background:${c}"></i>${esc(t)}</span>`).join('');
  }
  if (sx >= 4) for (let j = 1; j < nK; j++) o += `<line x1="${x0 + j * sx}" x2="${x0 + j * sx}" y1="${y0}" y2="${y0 + M}" stroke="var(--ln2)" stroke-width="1"/>`;
  if (sy >= 4) for (let i = 1; i < nQ; i++) o += `<line y1="${y0 + i * sy}" y2="${y0 + i * sy}" x1="${x0}" x2="${x0 + M}" stroke="var(--ln2)" stroke-width="1"/>`;
  const ry = y0 + (pickR + 0.5) * M / H.S;
  if (NB) o += `<line x1="${x0}" x2="${x0 + M}" y1="${ry}" y2="${ry}" stroke="var(--y)" stroke-width="2"/><rect x="${x0}" y="${y0}" width="${M}" height="${M}" fill="none" stroke="var(--ln)" stroke-width="1"/>`;
  else {
  o += `<line x1="${x0}" x2="${x0 + M}" y1="${ry}" y2="${ry}" stroke="var(--y)" stroke-width="4"/><line x1="${x0}" x2="${x0 + M}" y1="${ry}" y2="${ry}" stroke="var(--ink)" stroke-width="1.5"/>`;
  o += `<rect x="${x0}" y="${y0}" width="${M}" height="${M}" fill="none" stroke="var(--ln)" stroke-width="3"/>`;
  }
  o += `<text class="ax" x="${x0}" y="${y0 + M + 18}">Q ↓ ${nQ} · K, V → ${nK}</text>`;
  const Hh = y0 + M + 24;
  svg.setAttribute('viewBox', `0 0 ${W0} ${Hh}`); svg.style.height = Hh + 'px'; svg.parentElement.style.minHeight = Hh + 'px';
  svg.innerHTML = o;
  svg.onclick = e => { const r = svg.getBoundingClientRect(), y = (e.clientY - r.top) * Hh / r.height; const rr = Math.floor((y - y0) / M * H.S); if (rr >= 0 && rr < H.S) { pickR = rr; makeRow(); draw(); } };
  svg.setAttribute('aria-valuemax', H.S - 1); svg.setAttribute('aria-valuenow', pickR); svg.setAttribute('aria-valuetext', L.row(pickR));
  rowPanel(nK);
}

function rowPanel(nK) {
  const svg = $('rG'), W0 = svgW(svg.parentElement), Hh = 150, {s} = rowData, n = H.S;
  const blocks = H.mode ? 0 : Math.min(st, nK), state = online(blocks);
  // 22 px on top keep the label m inside the figure; 24 px at the bottom hold the index labels
  const lo = Math.min(...s), hi = Math.max(...s), Y = v => 22 + (hi - v) / (hi - lo || 1) * (Hh - 48), X = j => 4 + j / n * (W0 - 8);
  const B = Math.min(n, Math.max(1, Math.floor(W0 / 2)));
  let o = '';
  if (blocks > 0 && blocks <= nK) o += `<rect x="${X((blocks - 1) * H.Bk)}" y="4" width="${Math.max(2, X(Math.min(n, blocks * H.Bk)) - X((blocks - 1) * H.Bk))}" height="${Hh - 24}" fill="var(--b)" opacity=".25"/>`;
  let path = '';
  for (let b = 0; b < B; b++) { const j0 = Math.floor(b * n / B), j1 = Math.max(j0 + 1, Math.floor((b + 1) * n / B)); let mx = -Infinity, mn = Infinity; for (let j = j0; j < j1; j++) { mx = Math.max(mx, s[j]); mn = Math.min(mn, s[j]); } path += `M${X(j0).toFixed(1)},${Y(mx).toFixed(1)}L${X(j0).toFixed(1)},${Y(mn).toFixed(1)}`; }
  o += `<path d="${path}" stroke="${H.mode ? 'var(--r)' : 'var(--mut)'}" stroke-width="1.5" fill="none"/>`;
  if (blocks) { const m = state.m; o += `<line x1="${X(0)}" x2="${X(Math.min(n, blocks * H.Bk))}" y1="${Y(m)}" y2="${Y(m)}" stroke="var(--b)" stroke-width="3"/><text x="${X(Math.min(n, blocks * H.Bk))}" y="${Y(m) - 6}" class="lb" text-anchor="${blocks * H.Bk > n * .7 ? 'end' : 'start'}" font-size="13">m</text>`; }
  o += `<text class="ax" x="4" y="${Hh - 5}">j = 0</text><text class="ax" x="${W0 - 4}" y="${Hh - 5}" text-anchor="end">${n - 1}</text>`;
  svg.setAttribute('viewBox', `0 0 ${W0} ${Hh}`); svg.style.height = Hh + 'px'; svg.parentElement.style.minHeight = Hh + 'px';
  svg.innerHTML = o;
  $('rL').textContent = `${L.row(pickR)}: s_j = q·k_j / √${D} (${L.pickRow})`;
  let cap;
  if (H.mode) cap = L.rowN;
  else if (!blocks) cap = L.start;
  else if (blocks < nK) cap = L.rowF(fx(state.m), fx(state.l), blocks === 1 ? '—' : fx(state.a, 4));
  else { const d = Math.abs(state.l * Math.exp(state.m - rowData.mx) - rowData.l); const od = Math.max(Math.abs(state.acc[0] / state.l - rowData.o[0]), Math.abs(state.acc[1] / state.l - rowData.o[1])); cap = L.rowDone(fx(state.l), ex(d), ex(od)); }
  $('rC').textContent = cap;
}
new ResizeObserver(() => safe(draw)).observe($('hF'));
// the keyboard picks a row too: the matrix is a slider over its rows, one Q block per arrow press
safe(() => {
  const s = $('hG'); s.tabIndex = 0; s.setAttribute('role', 'slider'); s.setAttribute('aria-label', L.rowLbl); s.setAttribute('aria-valuemin', 0);
  s.addEventListener('keydown', e => {
    const d = {ArrowUp: -H.Bq, ArrowLeft: -H.Bq, ArrowDown: H.Bq, ArrowRight: H.Bq, PageUp: -H.S / 8, PageDown: H.S / 8, Home: -H.S, End: H.S}[e.key];
    if (d === undefined) return; e.preventDefault();
    pickR = Math.max(0, Math.min(H.S - 1, pickR + d)); makeRow(); draw();
  });
});
document.addEventListener('predicted', e => { if (e.detail === 'p-scores') { safe(hero); safe(costW); } });

/* ---------- cost of the naive kernels on the model GPU ---------- */
['cS', 'cD'].forEach(id => $(id).addEventListener('input', () => safe(costW)));
function costW() {
  const S = 2 ** +$('cS').value, d = +$('cD').value; $('cSo').textContent = nf(S); $('cDo').textContent = d;
  const s2 = HEADS * S * S, sd = HEADS * S * d, fl = 2 * HEADS * S * S * d;
  const ks = [
    {f: fl, b: E * (2 * sd + s2)}, {f: s2, b: E * 2 * s2}, {f: 5 * s2, b: E * 2 * s2}, {f: fl, b: E * (s2 + sd + sd)},
  ];
  const fusedB = E * (sd + 2 * sd * Math.ceil(S / 64) + sd);
  const tk = k => Math.max(k.b / BW, k.f / TF) + LAUNCH;
  const times = ks.map(tk), tN = times.reduce((a, b) => a + b, 0), tF = Math.max(fusedB / BW, (2 * fl + 5 * s2) / TF) + LAUNCH;
  const memT = ks.reduce((a, k, i) => a + (k.b / BW > k.f / TF ? times[i] : 0), 0);
  const us = t => t < 1e-3 ? nf(t * 1e6, 0) + (ru ? ' мкс' : ' µs') : nf(t * 1e3, 2) + (ru ? ' мс' : ' ms');
  // the fused bar is red or blue by the same test as the others: which of its two times is longer
  const fMem = fusedB / BW > (2 * fl + 5 * s2) / TF;
  bars($('cB'), [...ks.map((k, i) => ({label: L.cost[i], value: times[i], text: us(times[i]), cls: k.b / BW > k.f / TF ? '' : 'lo'})), {label: L.cost[4], value: tF, text: us(tF), cls: fMem ? '' : 'lo'}]);
  // the model beside the record, where the record has this length (it ran d = 64 only)
  let vs = '';
  const rr = rec('gpu_attention', 'attention') || [], at = m => rr.find(r => r.method === m && r.seq === S && r.status === 'ok' && typeof r.time_us === 'number');
  const rn = at('naive'), rt = at('triton');
  if (d === D && rt) vs = L.vsRec(S, rn ? us(rn.time_us / 1e6) : '', us(rt.time_us / 1e6), rn ? '×' + nf(rn.time_us / 1e6 / tN, 2) : '', '×' + nf(rt.time_us / 1e6 / tF, 2));
  $('cC').innerHTML = `<span class="tag mod">${TM}</span> ` + esc(L.costCap(L.memBound(Math.round(memT / tN * 100)), ru ? ` Наивное: ${us(tN)}, слитое: ${us(tF)}; красные ядра упираются в память, синие — в арифметику.` : ` Naive: ${us(tN)}, fused: ${us(tF)}; red kernels are limited by memory, blue ones by arithmetic.`)) + (vs ? `${esc(vs[0])} <span class="tag rec">${TR}</span>${esc(vs[1])}` : '');
  $('cK').innerHTML = [[nf(4 * HEADS * S * S * d / 1e9, 1) + (ru ? ' ГФЛОП' : ' GFLOP'), ru ? 'ФЛОП' : 'FLOPs'], answered('p-scores') ? [fmtB(E * s2), ru ? 'одна матрица S' : 'one S matrix'] : ['—', (ru ? 'одна матрица S, ' : 'one S matrix, ') + L.gateUp], [nf(fl * 2 / ks.reduce((a, k) => a + k.b, 0), 1), ru ? 'ФЛОП на байт, наивное' : 'FLOP per byte, naive']].map(x => `<div>${x[1]}<b>${x[0]}</b></div>`).join('');
}

/* ---------- online softmax, step by step ---------- */
let oRow = [], oV = [], oB = 4, oStep = 0, oBig = false;
function newRow(big) {
  oBig = big; seed = (seed + 7919) >>> 0;
  oRow = Array.from({length: 12}, () => big ? Math.round(600 + 300 * rnd()) : +(gauss() * 2).toFixed(2));
  oV = Array.from({length: 12}, () => +(gauss()).toFixed(2));
  oStep = 0; onl();
}
seg($('oS'), L.oRows, 0, i => newRow(i === 1));
$('oBk').addEventListener('input', () => { oB = +$('oBk').value; oStep = 0; onl(); });
$('oN').textContent = L.step; $('oR').textContent = L.reset;
$('oN').onclick = () => { if (oStep < Math.ceil(12 / oB)) oStep++; onl(); };
$('oR').onclick = () => { oStep = 0; onl(); };
// the row's values as the page prints numbers: a decimal comma in Russian, a minus sign rather than a hyphen
const nv = v => (v < 0 ? '−' : '') + nf(Math.abs(v), Number.isInteger(v) ? 0 : 2);
function onl() {
  $('oBko').textContent = oB;
  const nb = Math.ceil(12 / oB);
  $('oRow').innerHTML = oRow.map((x, i) => { const b = Math.floor(i / oB); const cls = b < oStep - 1 ? 'rd' : b === oStep - 1 ? 'now' : ''; return `<span class="${cls}${i % oB === 0 && i ? ' brk' : ''}">${nv(x)}<small>v ${nv(oV[i])}</small></span>`; }).join('');
  let m = -Infinity, l = 0, acc = 0; const rows = [];
  for (let b = 0; b < oStep; b++) {
    const xs = oRow.slice(b * oB, (b + 1) * oB), vs = oV.slice(b * oB, (b + 1) * oB), bm = Math.max(...xs), mn = Math.max(m, bm), a = Math.exp(m - mn);
    l = l * a + xs.reduce((s, x) => s + Math.exp(x - mn), 0);
    acc = acc * a + xs.reduce((s, x, i) => s + Math.exp(x - mn) * vs[i], 0);
    rows.push([b + 1, nv(bm), nv(mn), b ? fx(a, 4) : '—', fx(l, 4), fx(acc, 4)]); m = mn;
  }
  $('oT').innerHTML = `<thead><tr>${L.oth.map((h, i) => `<th${i ? ' class="n"' : ''}>${h}</th>`).join('')}</tr></thead><tbody>${rows.map((r, k) => `<tr${k === rows.length - 1 ? ' class="hot"' : ''}>${r.map((c, i) => `<td${i ? ' class="n"' : ''} data-l="${L.oth[i]}">${c}</td>`).join('')}</tr>`).join('')}</tbody>`;
  const mx = Math.max(...oRow), z = oRow.reduce((s, x) => s + Math.exp(x - mx), 0), ov = oRow.reduce((s, x, i) => s + Math.exp(x - mx) * oV[i], 0);
  const naiveZ = oRow.reduce((s, x) => s + Math.exp(x), 0);
  if (oStep < nb) { $('oC').textContent = L.oStart; $('oF').innerHTML = ''; return; }
  const d1 = Math.abs(l - z), d2 = Math.abs(acc / l - ov / z);
  $('oC').textContent = L.oCap(ex(d1), ex(d2));
  $('oF').innerHTML = `<div>${ru ? 'online: acc / l' : 'online: acc / l'}<b>${fx(acc / l, 5)}</b></div><div>softmax · v<b>${fx(ov / z, 5)}</b></div><div>${ru ? 'без вычитания max: Σ exp(x)' : 'without the max: Σ exp(x)'}<b>${isFinite(naiveZ) ? fx(naiveZ, 3) : L.inf}</b></div>`;
}

/* ---------- IO trade-off of the Q tile ---------- */
['iS'].forEach(id => $(id).addEventListener('input', () => safe(io)));
function io() {
  const S = 2 ** +$('iS').value; $('iSo').textContent = nf(S);
  // pt holds the two axis titles above the plot: HBM bytes on the left (logarithmic), on chip on the right (linear)
  const svg = $('iG'), W0 = svgW(svg.parentElement), Hh = 286, pl = 70, pr = 64, pt = 40, pb = 40;
  const Bs = [16, 32, 64, 128, 256, 512];
  const hbm = B => E * (S * D + 2 * S * D * Math.ceil(S / B) + S * D), chip = B => (B * D + 2 * 64 * D) * E + (B * 64 + B * D) * 4;
  const nv = E * (6 * S * S + 4 * S * D);
  const ys = [...Bs.map(hbm), nv], lo = Math.log10(Math.min(...ys)) - 0.2, hi = Math.log10(Math.max(...ys)) + 0.2;
  // the end points sit 12 px inside the plot, clear of the tick labels on both sides
  const X = i => pl + 12 + i / (Bs.length - 1) * (W0 - pl - pr - 24), Y = v => pt + (hi - Math.log10(v)) / (hi - lo) * (Hh - pt - pb);
  // the right scale reaches 384 KiB, above the largest tile's 336 KiB, so no point is cut off at the top
  const cmax = 384 * 1024, YC = v => pt + (1 - Math.min(1, v / cmax)) * (Hh - pt - pb);
  let o = `<text class="ax" x="4" y="16">${L.ioY}</text><text class="ax" x="${W0 - 4}" y="16" text-anchor="end" style="fill:var(--yt)">${L.ioOn}</text>`;
  // ticks at 1 and 3 of every decade: the curves span less than two decades, and one tick alone gives no scale
  for (let e = Math.floor(lo); e <= hi; e++) for (const m of [1, 3]) { const t = m * 10 ** e; if (Math.log10(t) < lo || Math.log10(t) > hi) continue;
    o += `<line x1="${pl}" x2="${W0 - pr}" y1="${Y(t)}" y2="${Y(t)}" stroke="var(--ln2)"/><text class="ax" x="${pl - 6}" y="${Y(t) + 4}" text-anchor="end">${si(t)}</text>`; }
  [0, 128, 256, 384].forEach(k => { o += `<text class="ax" x="${W0 - pr + 6}" y="${YC(k * 1024) + 4}" style="fill:var(--yt)">${k ? k + ' ' + U_[1] : 0}</text>`; });
  o += `<line x1="${pl}" x2="${W0 - pr}" y1="${Y(nv)}" y2="${Y(nv)}" stroke="var(--r)" stroke-width="3" stroke-dasharray="8 5"/>`;
  // the 64 KiB of shared memory: a thin dashed rule, labelled on the right scale
  const y64 = YC(64 * 1024);
  o += `<line x1="${pl}" x2="${W0 - pr}" y1="${y64}" y2="${y64}" stroke="var(--yt)" stroke-width="1.5" stroke-dasharray="3 4"/><text x="${W0 - pr + 6}" y="${y64 + 4}" class="ax" style="fill:var(--yt)">64 ${U_[1]}</text>`;
  o += `<path d="${Bs.map((B, i) => (i ? 'L' : 'M') + X(i) + ',' + YC(chip(B))).join('')}" stroke="var(--yt)" stroke-width="3" fill="none"/>`;
  o += `<path d="${Bs.map((B, i) => (i ? 'L' : 'M') + X(i) + ',' + Y(hbm(B))).join('')}" stroke="var(--b)" stroke-width="4" fill="none"/>`;
  Bs.forEach((B, i) => { o += `<circle cx="${X(i)}" cy="${Y(hbm(B))}" r="5.5" fill="var(--b)" stroke="var(--ln)" stroke-width="2"/><rect x="${X(i) - 5.5}" y="${YC(chip(B)) - 5.5}" width="11" height="11" fill="var(--y)" stroke="var(--ln)" stroke-width="2"/><text class="ax" x="${X(i)}" y="${Hh - pb + 18}" text-anchor="middle">${B}</text>`; });
  o += `<text class="ax" x="${(pl + W0 - pr) / 2}" y="${Hh - 4}" text-anchor="middle">${L.ioX}</text>`;
  /* direct labels where the shape of the curves leaves room at every S: the tiled curve starts
     above the naive line and falls below it at once, so "tiled" goes above its first point and
     "naive" under its line between the third and fifth tile size, where both curves are far below */
  o += `<text x="${X(0) + 10}" y="${Y(hbm(Bs[0])) - 9}" class="lb" fill="var(--b)" font-weight="600">${L.ioTiled}</text>`;
  o += `<text x="${X(3)}" y="${Y(nv) + 19}" text-anchor="middle" class="lb" fill="var(--r)" font-weight="600">${L.ioNaive}</text>`;
  svg.setAttribute('viewBox', `0 0 ${W0} ${Hh}`); svg.style.height = Hh + 'px'; svg.parentElement.style.minHeight = Hh + 'px';
  svg.innerHTML = o;
  $('iC').textContent = L.ioCap(nf(S), D);
}
new ResizeObserver(() => safe(io)).observe($('iF'));

/* ---------- toyc's attention program: fusion, and a rewrite ---------- */
const attSrc = S => `# one attention head
input q[${S}, 64]
input k[${S}, 64]
input v[${S}, 64]
s = q @ k.T * 0.125
p = softmax(s, axis=1)
o = p @ v
output o`;
let wS = 512, wRw = 0;
seg($('wS'), ['128', '512', '2048'], 1, i => { wS = [128, 512, 2048][i]; why(); });
seg($('wR'), L.rw, 0, i => { wRw = i; why(); });
// match softmax(matmul(q, transpose(k)) [* c]) @ v in the decomposed graph; returns the matched ids and q, k, v
function matchAttention(g) {
  const N = g.nodes, op = (id, o) => N[id] && N[id].op === o;
  for (const m2 of N) {
    if (m2.op !== 'matmul') continue;
    const [p, v] = m2.args; if (!op(p, 'div')) continue;
    const [e, z] = N[p].args; if (!op(e, 'exp') || !op(z, 'sum') || N[z].args[0] !== e) continue;
    const sub = N[e].args[0]; if (!op(sub, 'sub')) continue;
    const [x, mx] = N[sub].args; if (!op(mx, 'max') || N[mx].args[0] !== x) continue;
    let mm = x, sc = null;
    if (op(x, 'mul')) { const [a, b] = N[x].args; if (op(b, 'const')) { mm = a; sc = x; } else if (op(a, 'const')) { mm = b; sc = x; } }
    if (!op(mm, 'matmul')) continue;
    const [q, kt] = N[mm].args; if (!op(kt, 'transpose')) continue;
    return {ids: [kt, mm, sc, mx, sub, e, z, p, m2.id].filter(i => i !== null), q, k: N[kt].args[0], v, out: m2.id};
  }
  return null;
}
function rewrite(g, m) {
  // a new graph: the leaves, then one attention node; the matched nodes are gone
  const nodes = [m.q, m.k, m.v].map((id, i) => ({...g.nodes[id], id: i, args: [], group: null}));
  nodes.push({id: 3, op: 'attention', args: [0, 1, 2], shape: g.nodes[m.out].shape.slice(), name: g.nodes[m.out].name || 'o', group: 0});
  return {nodes, outputs: [3]};
}
// a graph figure as tall as its rows need: a long chain is not squeezed, a short one leaves no empty field
function fitFig(fig, g) { const h = Math.max(260, TC.layout(g).rows * 52 + 40) + 'px'; if (fig.style.height !== h) { fig.style.height = h; fig.style.minHeight = h; } }
function why() {
  const g0 = TC.decompose(TC.compile(attSrc(wS))).g, f = TC.fuse(g0).g, c = TC.cost(f), m = matchAttention(g0);
  $('wSrc').textContent = attSrc(wS);
  const svg = $('wG');
  if (wRw && m) {
    const r = rewrite(g0, m), fb = 4 * 4 * wS * 64;   // read q, k, v and write o once, 4 bytes per number, as TC.cost counts
    fitFig($('wF'), r); TC.draw(svg, r, {kernelNumbers: false});
    $('wK').innerHTML = [[1, L.why[0]], ['0 B', L.why[1]], [fmtB(fb), L.why[2]]].map(x => `<div>${x[1]}<b>${x[0]}</b></div>`).join('');
    $('wC').textContent = L.rwCap(m.ids.length);
  } else {
    fitFig($('wF'), f); TC.draw(svg, f);
    $('wK').innerHTML = [[c.kernels, L.why[0]], [fmtB(c.intermediate), L.why[1]], [fmtB(c.bytes), L.why[2]]].map(x => `<div>${x[1]}<b>${x[0]}</b></div>`).join('');
    $('wC').textContent = wRw ? L.noMatch : L.whyCap(c.kernels, `${nf(wS)} × ${nf(wS)}`);
  }
  // the matched subgraph, highlighted on the unfused graph
  if (m) { const u = TC.unfused(g0); fitFig($('wF2'), u); TC.draw($('wG2'), u, {mark: m.ids, kernels: false}); }
  $('wT').textContent = TC.kernels(f).map((k, i) => `kernel ${i + 1}: ${k.nodes.map(id => f.nodes[id].op).join(' → ')}   writes ${k.writes.map(w => '[' + f.nodes[w].shape.join(', ') + ']').join(', ')}`).join('\n');
}
new ResizeObserver(() => safe(why)).observe($('wF'));

/* ---------- live: naive and tiled attention in JavaScript ---------- */
function naiveAtt(q, k, v, S) {
  const s = new Float32Array(S * S), o = new Float32Array(S * D), sc = 1 / Math.sqrt(D);
  for (let i = 0; i < S; i++) for (let j = 0; j < S; j++) { let a = 0; for (let t = 0; t < D; t++) a += q[i * D + t] * k[j * D + t]; s[i * S + j] = a * sc; }
  for (let i = 0; i < S; i++) {
    let m = -Infinity; for (let j = 0; j < S; j++) m = Math.max(m, s[i * S + j]);
    let z = 0; for (let j = 0; j < S; j++) { const e = Math.exp(s[i * S + j] - m); s[i * S + j] = e; z += e; }
    for (let j = 0; j < S; j++) s[i * S + j] /= z;
  }
  for (let i = 0; i < S; i++) for (let j = 0; j < S; j++) { const p = s[i * S + j]; for (let t = 0; t < D; t++) o[i * D + t] += p * v[j * D + t]; }
  return o;
}
function tiledAtt(q, k, v, S, Bq = 64, Bk = 64) {
  const o = new Float32Array(S * D), sc = 1 / Math.sqrt(D);
  const st = new Float32Array(Bq * Bk), acc = new Float32Array(Bq * D), m = new Float32Array(Bq), l = new Float32Array(Bq);
  for (let i0 = 0; i0 < S; i0 += Bq) {
    const bq = Math.min(Bq, S - i0);
    acc.fill(0); m.fill(-Infinity); l.fill(0);
    for (let j0 = 0; j0 < S; j0 += Bk) {
      const bk = Math.min(Bk, S - j0);
      for (let i = 0; i < bq; i++) {
        const qi = (i0 + i) * D; let mx = -Infinity;
        for (let j = 0; j < bk; j++) { let a = 0; const kj = (j0 + j) * D; for (let t = 0; t < D; t++) a += q[qi + t] * k[kj + t]; a *= sc; st[i * Bk + j] = a; if (a > mx) mx = a; }
        const mn = Math.max(m[i], mx), al = Math.exp(m[i] - mn);
        let sum = 0; const ai = i * D;
        for (let t = 0; t < D; t++) acc[ai + t] *= al;
        for (let j = 0; j < bk; j++) { const p = Math.exp(st[i * Bk + j] - mn); sum += p; const vj = (j0 + j) * D; for (let t = 0; t < D; t++) acc[ai + t] += p * v[vj + t]; }
        l[i] = l[i] * al + sum; m[i] = mn;
      }
    }
    for (let i = 0; i < bq; i++) for (let t = 0; t < D; t++) o[(i0 + i) * D + t] = acc[i * D + t] / l[i];
  }
  return o;
}
const LV = [256, 512, 1024], MS = ru ? ' мс' : ' ms';
function liveModel() {
  bars($('lB'), LV.flatMap(S => { const n = E * 2 * (6 * S * S + 4 * S * D), f = 2 * (S * D + 2 * S * D * Math.ceil(S / 64) + S * D) * 2; return [{label: `${ru ? 'наивное' : 'naive'} ${S}`, value: n, text: fmtB(n), cls: 'md'}, {label: `${ru ? 'тайлы' : 'tiles'} ${S}`, value: f, text: fmtB(f), cls: 'md'}]; }));
  $('lBL').innerHTML = `<span class="tag mod">${TM}</span> ${esc(L.liveMod)} (float32)`;
}
$('lR').textContent = L.run;
$('lR').onclick = () => {
  const b = $('lR'); G.busy(b, true); b.textContent = L.running;
  setTimeout(() => {
    try {
      const rows = [], tb = [];
      for (const S of LV) {
        const g = TC.compile(attSrc(S)), inp = TC.sample(g, 5);
        const [q, k, v] = [inp.q, inp.k, inp.v];
        const a = naiveAtt(q, k, v, S), t = tiledAtt(q, k, v, S);
        const d = TC.maxDiff({o: a}, {o: t});
        const ref = S <= 512 ? TC.run(g, inp) : null, dr = ref ? TC.maxDiff({o: ref.o}, {o: t}) : null;
        const tn = timeCPU(() => naiveAtt(q, k, v, S)), tt = timeCPU(() => tiledAtt(q, k, v, S));
        rows.push({S, tn, tt, d, dr});
        tb.push({label: `${ru ? 'наивное' : 'naive'} ${S}`, value: tn, text: nf(tn * 1e3, 1) + MS, cls: ''}, {label: `${ru ? 'тайлы' : 'tiles'} ${S}`, value: tt, text: nf(tt * 1e3, 1) + MS, cls: 'lo'});
      }
      bars($('lB'), tb);
      $('lBL').innerHTML = `<span class="tag live">${TL}</span> ${ru ? 'время одного вызова' : 'time per call'}`;
      $('lT').innerHTML = `<thead><tr>${L.lth.map((h, i) => `<th${i ? ' class="n"' : ''}>${h}</th>`).join('')}</tr></thead><tbody>${rows.map(r => `<tr><td data-l="${L.lth[0]}">${r.S}</td><td class="n" data-l="${L.lth[1]}">${nf(r.tn * 1e3, 1)}${MS}</td><td class="n" data-l="${L.lth[2]}">${nf(r.tt * 1e3, 1)}${MS}</td><td class="n" data-l="${L.lth[3]}">×${nf(r.tn / r.tt, 2)}</td><td class="n" data-l="${L.lth[4]}">${fmtB(r.S * r.S * 4)} / ${fmtB(64 * 64 * 4)}</td><td class="n" data-l="${L.lth[5]}">${ex(r.d)}</td><td class="n" data-l="${L.lth[6]}">${r.dr === null ? '—' : ex(r.dr)}</td></tr>`).join('')}</tbody>`;
      $('lC').textContent = L.liveCap(ex(Math.max(...rows.map(r => r.d))));
    } catch (e) { $('lC').textContent = String(e.message || e); }
    G.busy(b, false); b.textContent = L.run;
  }, 30);
};

/* ---------- recorded: attention four ways on the 2080 Ti ---------- */
const MC = {naive: 'var(--r)', compiled: 'var(--yt)', sdpa: 'var(--b)', triton: 'var(--ink)'};
let rView = 0;
function recorded() {
  const rows = rec('gpu_attention', 'attention'), be = rec('gpu_attention', 'sdpa_backends');
  if (!$('raG')) return;
  if (!rows) { $('raC').textContent = L.noRec; return; }
  seg($('raS'), ru ? ['время', 'пик памяти'] : ['time', 'peak memory'], rView, i => { rView = i; chart(); });
  // each method has its own line and marker, so that the series which coincide (SDPA, torch.compile
  // and Triton use the same amount of memory) all stay visible: a wide blue line, a dashed yellow one
  // with open squares, a thin ink one with diamonds
  const MK = {naive: {w: 3}, compiled: {w: 3, dash: '7 5'}, sdpa: {w: 6}, triton: {w: 2}};
  const mark = (m, x, y) => m === 'compiled' ? `<rect x="${x - 7.5}" y="${y - 7.5}" width="15" height="15" fill="none" stroke="${MC[m]}" stroke-width="2.5"/>`
    : m === 'triton' ? `<path d="M${x} ${y - 5.5}L${x + 5.5} ${y}L${x} ${y + 5.5}L${x - 5.5} ${y}Z" fill="${MC[m]}" stroke="var(--s2)" stroke-width="1"/>`
    : `<circle cx="${x}" cy="${y}" r="${m === 'sdpa' ? 6 : 4.5}" fill="${MC[m]}" stroke="var(--ln)" stroke-width="1.5"/>`;
  const SH = {naive: ru ? 'наивное' : 'naive', compiled: 'compile', sdpa: 'SDPA', triton: 'Triton'};
  function chart() {
    const svg = $('raG'), W0 = svgW(svg.parentElement), Hh = 316, pt = 34, pb = 44;
    const key = rView ? 'peak_mib' : 'time_us', ok = rows.filter(r => r.status === 'ok' && typeof r[key] === 'number' && r[key] > 0);
    const Ss = [...new Set(rows.map(r => r.seq))].sort((a, b) => a - b);
    const v = ok.map(r => r[key]), lo = Math.log10(Math.min(...v)) - .15, hi = Math.log10(Math.max(...v)) + .15;
    // the unit goes in the axis title, so the tick labels stay short and the plot keeps its width on a phone
    const tick = y => rView ? nf(y) : nf(y / 1000, Math.max(0, -Math.round(Math.log10(y / 1000))));
    const ticks = []; for (let e = Math.ceil(lo); e <= hi; e++) ticks.push(10 ** e);
    // the left margin fits the longest tick label; the right one holds the series labels when the chart is wide enough
    const direct = W0 >= 460, pl = 14 + Math.max(...ticks.map(t => tick(t).length)) * 7.9, pr = direct ? 76 : 22;
    const X = s => pl + 14 + Ss.indexOf(s) / (Ss.length - 1) * (W0 - pl - pr - 28), Y = y => pt + (hi - Math.log10(y)) / (hi - lo) * (Hh - pt - pb);
    let o = `<text class="ax" x="4" y="16">${rView ? (ru ? 'пик памяти, МиБ (лог.)' : 'peak memory, MiB (log)') : (ru ? 'время, мс (лог.)' : 'time, ms (log)')}</text>`;
    ticks.forEach(t => { o += `<line x1="${pl}" x2="${W0 - pr}" y1="${Y(t)}" y2="${Y(t)}" stroke="var(--ln2)"/><text class="ax" x="${pl - 6}" y="${Y(t) + 4}" text-anchor="end">${tick(t)}</text>`; });
    Ss.forEach(s => { o += `<text class="ax" x="${X(s)}" y="${Hh - pb + 18}" text-anchor="middle">${s}</text>`; });
    const ends = [];
    ['sdpa', 'compiled', 'naive', 'triton'].forEach(m => {
      const pts = ok.filter(r => r.method === m).sort((a, b) => a.seq - b.seq);
      if (pts.length) o += `<path d="${pts.map((r, i) => (i ? 'L' : 'M') + X(r.seq) + ',' + Y(r[key])).join('')}" stroke="${MC[m]}" stroke-width="${MK[m].w}"${MK[m].dash ? ` stroke-dasharray="${MK[m].dash}"` : ''} fill="none"/>`;
      if (pts.length) ends.push({m, r: pts[pts.length - 1]});
    });
    ['sdpa', 'compiled', 'naive', 'triton'].forEach(m => { ok.filter(r => r.method === m).forEach(r => { o += `<g>${mark(m, X(r.seq), Y(r[key]))}<title>${m} ${r.seq}: ${r[key]}</title></g>`; }); });
    // a length at which a version failed is marked in the band above the plot, clear of every point
    rows.filter(r => r.status !== 'ok').forEach(r => { o += `<text x="${X(r.seq)}" y="${pt - 8}" text-anchor="middle" font-size="13" font-weight="700" fill="${MC[r.method]}">${r.status === 'OOM' ? 'OOM' : '×'}</text>`; });
    // series labels: one that ends before the last length is named above and left of its last point,
    // where only its own rising line is; the others in the right margin, spread to 17 px apart
    const lab = [];
    ends.forEach(({m, r}) => {
      if (r.seq !== Ss[Ss.length - 1]) o += `<text x="${X(r.seq) - 9}" y="${Y(r[key]) - 9}" text-anchor="end" class="lb" font-weight="600" fill="${MC[m]}">${SH[m]}</text>`;
      else if (direct) lab.push({m, y: Y(r[key]) + 4.5, x: X(r.seq)});
    });
    lab.sort((a, b) => a.y - b.y).forEach((l, i, A) => { if (i) l.y = Math.max(l.y, A[i - 1].y + 17); });
    const over = lab.length ? Math.max(0, lab[lab.length - 1].y - (Hh - pb + 4)) : 0;
    lab.forEach(l => { o += `<text x="${l.x + 12}" y="${l.y - over}" class="lb" font-weight="600" fill="${MC[l.m]}">${SH[l.m]}</text>`; });
    o += `<text class="ax" x="${(pl + W0 - pr) / 2}" y="${Hh - 4}" text-anchor="middle">S</text>`;
    svg.setAttribute('viewBox', `0 0 ${W0} ${Hh}`); svg.style.height = Hh + 'px'; svg.parentElement.style.minHeight = Hh + 'px';
    svg.innerHTML = o;
  }
  chart();
  new ResizeObserver(() => safe(chart)).observe($('raF'));
  // the key repeats each series' line and marker
  $('raL').innerHTML = Object.keys(MC).map(m => `<span><svg class="sw" width="34" height="16" aria-hidden="true"><line x1="1" x2="33" y1="8" y2="8" stroke="${MC[m]}" stroke-width="${Math.min(MK[m].w, 4)}"${MK[m].dash ? ' stroke-dasharray="5 3"' : ''}/>${mark(m, 17, 8)}</svg>${esc(L.meth[m])}</span>`).join('');
  const shortK = k => {
    if (!k || k === 'NA') return '—';
    const cnt = new Map();
    String(k).split(';').forEach(x => {
      const n = x.replace(/^void\s+/, '').replace(/\(anonymous namespace\)::/g, '').split(/[<(]/)[0].replace(/^at::native::/, '');
      cnt.set(n, (cnt.get(n) || 0) + 1);
    });
    return [...cnt].map(([n, c]) => `<code>${esc(n)}</code>${c > 1 ? ' ×' + c : ''}`).join(', ');
  };
  if (be && $('raB')) $('raB').innerHTML = `<thead><tr><th>${L.beT[0]}</th><th>${L.beT[1]}</th><th>${L.beT[2]}</th></tr></thead><tbody>${be.map(r => `<tr><td data-l="${L.beT[0]}" style="white-space:nowrap"><code>${esc(r.backend)}</code></td><td data-l="${L.beT[1]}">${esc(String(r.status).replace(/^error: /, ''))}</td><td data-l="${L.beT[2]}" style="overflow-wrap:anywhere">${shortK(r.kernels)}</td></tr>`).join('')}</tbody>`;
  const f = (m, s) => rows.find(r => r.method === m && r.seq === s);
  const set = (id, v) => { const e = $(id); if (e) e.textContent = v; };
  const Smax = Math.max(...rows.filter(r => r.method === 'naive' && r.status === 'ok').map(r => r.seq));
  set('raNmax', nf(Smax));
  const big = Math.max(...rows.map(r => r.seq)), tri = f('triton', big), sd = f('sdpa', big);
  if (tri && tri.status === 'ok') { set('raTbig', nf(tri.time_us / 1000, 1)); set('raTmem', nf(tri.peak_mib, 0)); }
  if (sd && sd.status === 'ok') set('raSbig', nf(sd.time_us / 1000, 1));
  if (tri && tri.status === 'ok') set('raTF', nf(tri.tflops, 1));
  if (sd && sd.status === 'ok') set('raSF', nf(sd.tflops, 1));
  const nv = f('naive', Smax); if (nv) set('raNF', nf(nv.tflops, 1));
  set('raBig', nf(big));
  const n4 = f('naive', 4096), c4 = f('compiled', 4096);
  if (n4 && n4.status === 'ok') set('raN4m', nf(n4.peak_mib, 0));
  if (c4 && c4.status === 'ok') set('raC4m', nf(c4.peak_mib, 0));
}

/* ---------- FlexAttention: block masks ---------- */
let fMod = 1;
seg($('fM'), L.mods, 1, i => { fMod = i; flex(); });
const FS = 2048, FB = 128;
const MODS = [
  {mask: () => true, code: (ru ? '# без mask_mod и score_mod\n' : '# no mask_mod, no score_mod\n') + 'out = flex_attention(q, k, v)'},
  {mask: (q, k) => q >= k, code: 'def causal(b, h, q_idx, kv_idx):\n    return q_idx >= kv_idx\n\nblock_mask = create_block_mask(causal, B=None, H=None, Q_LEN=2048, KV_LEN=2048)\nout = flex_attention(q, k, v, block_mask=block_mask)'},
  {mask: (q, k) => q >= k && q - k < 512, code: 'def sliding_window(b, h, q_idx, kv_idx):\n    return (q_idx >= kv_idx) & (q_idx - kv_idx < 512)\n\nblock_mask = create_block_mask(sliding_window, B=None, H=None, Q_LEN=2048, KV_LEN=2048)\nout = flex_attention(q, k, v, block_mask=block_mask)'},
  {mask: (q, k) => doc(q) === doc(k), code: (ru ? '# doc_id[i]: документ, которому принадлежит токен i (здесь 700, 300, 600, 448 токенов)\n' : '# doc_id[i]: the document token i belongs to (here 700, 300, 600, 448 tokens)\n') + 'def same_document(b, h, q_idx, kv_idx):\n    return doc_id[q_idx] == doc_id[kv_idx]\n\nblock_mask = create_block_mask(same_document, B=None, H=None, Q_LEN=2048, KV_LEN=2048)\nout = flex_attention(q, k, v, block_mask=block_mask)'},
  {mask: () => true, code: (ru ? '# slope[h]: свой наклон для каждой головы\n' : '# slope[h]: one slope per head\n') + 'def alibi(score, b, h, q_idx, kv_idx):\n    return score - slope[h] * (q_idx - kv_idx)\n\nout = flex_attention(q, k, v, score_mod=alibi)'},
  {mask: () => true, code: 'def softcap(score, b, h, q_idx, kv_idx):\n    return 30.0 * torch.tanh(score / 30.0)\n\nout = flex_attention(q, k, v, score_mod=softcap)'},
];
const DOCS = [700, 300, 600, 448];
const doc = i => { let s = 0; for (let d = 0; d < DOCS.length; d++) { s += DOCS[d]; if (i < s) return d; } return DOCS.length - 1; };
function flex() {
  const M = MODS[fMod], n = FS / FB, cls = [];
  let full = 0, part = 0, empty = 0;
  for (let bi = 0; bi < n; bi++) for (let bj = 0; bj < n; bj++) {
    let any = false, all = true;
    for (let i = bi * FB; i < (bi + 1) * FB; i++) for (let j = bj * FB; j < (bj + 1) * FB; j++) { if (M.mask(i, j)) any = true; else all = false; }
    const c = !any ? 0 : all ? 2 : 1; cls.push(c); if (c === 2) full++; else if (c === 1) part++; else empty++;
  }
  const svg = $('fG'), W0 = Math.min(svgW(svg.parentElement), 420), cs = (W0 - 4) / n;
  let o = '';
  if (NB) cls.forEach((c, k) => { const bi = Math.floor(k / n), bj = k % n, h = c === 2 ? 'var(--b)' : c === 1 ? 'var(--y)' : 0;
    o += `<rect x="${2.5 + bj * cs}" y="${2.5 + bi * cs}" width="${cs - 3}" height="${cs - 3}" rx="3" fill="${h || 'none'}" fill-opacity=".28" stroke="${h || 'var(--ln2)'}" stroke-width="1"/>`; });
  else {
  cls.forEach((c, k) => { const bi = Math.floor(k / n), bj = k % n; o += `<rect x="${2 + bj * cs}" y="${2 + bi * cs}" width="${cs - 1.5}" height="${cs - 1.5}" fill="${c === 2 ? 'var(--b)' : c === 1 ? 'var(--y)' : 'var(--off)'}"/>`; });
  o += `<rect x="1" y="1" width="${n * cs + 1}" height="${n * cs + 1}" fill="none" stroke="var(--ln)" stroke-width="2"/>`;
  }
  // which way the blocks run, under the grid
  o += `<text class="ax" x="2" y="${W0 + 18}">${ru ? `Q ↓ ${n} · K, V → ${n}, блоки ${FB} × ${FB}` : `Q ↓ ${n} · K, V → ${n}, blocks of ${FB} × ${FB}`}</text>`;
  const Hf = W0 + 24;
  svg.setAttribute('viewBox', `0 0 ${W0} ${Hf}`); svg.style.height = Hf + 'px'; svg.style.width = W0 + 'px'; svg.parentElement.style.minHeight = Hf + 'px';
  svg.innerHTML = o;
  $('fC').textContent = M.code;
  const pct = Math.round((full + part) / (n * n) * 100);
  $('fK').innerHTML = [[full, ru ? 'полных блоков' : 'full blocks'], [part, ru ? 'частичных' : 'partial'], [empty, ru ? 'пустых, пропущены' : 'empty, skipped'], [pct + '%', ru ? 'тайлов считается' : 'tiles computed']].map(x => `<div>${x[1]}<b>${x[0]}</b></div>`).join('');
}
new ResizeObserver(() => safe(flex)).observe($('fF'));

/* ---------- predict ---------- */
function predict() {
  const S = 16384, b = HEADS * S * S * E;
  $('pSz').textContent = fmtB(b);
  const rows = rec('gpu_attention', 'attention') || [], r = rows.find(x => x.method === 'naive' && x.seq === S);
  if (r) $('pRec').innerHTML = ` ${esc(ru ? (r.status === 'OOM' ? `В записи наивному варианту при S = ${nf(S)} не хватило памяти (OOM).` : r.status === 'ok' ? `В записи наивный вариант при S = ${nf(S)} выполнился, пик памяти ${nf(r.peak_mib, 0)} МиБ.` : `В записи наивный вариант при S = ${nf(S)}: ${r.status}.`)
    : (r.status === 'OOM' ? `In the record the naive version ran out of memory (OOM) at S = ${nf(S)}.` : r.status === 'ok' ? `In the record the naive version ran at S = ${nf(S)}, with a peak of ${nf(r.peak_mib, 0)} MiB.` : `In the record the naive version at S = ${nf(S)}: ${r.status}.`))} <span class="tag rec">${TR}</span>`;
}

makeRow(); safe(hero); safe(costW); newRow(false); safe(io); safe(why); safe(liveModel); safe(recorded); safe(flex); safe(predict);
}
