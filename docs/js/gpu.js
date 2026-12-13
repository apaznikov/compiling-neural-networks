/* Chapter 11: GPU code generation. The hero maps a blocked matmul onto a GPU the way a Triton
   kernel does: programs over the output, waves over the SMs, warps and mma instructions inside a
   program, K steps through shared memory with num_stages buffers, and a model of shared memory,
   registers and occupancy against Turing's limits; it also writes the pseudo-Triton kernel. Then:
   what one warp loads under three thread mappings; the naive kernel toyc emits and the traffic of
   three tilings; the recorded Triton stages (TTIR, TTGIR, LLVM IR, PTX, SASS) with counts read from
   them; a layout explorer (blocked and mma); software pipelining as a timeline; the fragments of
   mma.m16n8k8; the recorded timings; the same tile in Triton, TensorIR and CUTLASS; and a live
   WebGPU run of toyc's one-thread-per-output WGSL against two tiled WGSL kernels written here.
   Everything that is not TC.* is this chapter's own: the mapper's model, the WGSL tilings, the
   layout functions (written from the TritonGPU dialect's layout definitions and the PTX ISA's
   fragment tables). */
{
const {$, esc, nf, seg, safe, lang, RM, rec, recMeta, gpu, timeIt, pass, hl} = window.G, TC = window.TC;
const ru = lang === 'ru';
const META = recMeta('gpu_codegen') || recMeta('gpu_attention') || {};
const SMS = +META.sms || 68;
const KIB = 1024, SMEM = 64 * KIB, REGS = 65536, MAXW = 32, MAXB = 16;

const L = ru ? {
  sizes: n => `${n}`, dts: ['fp16', 'fp32'],
  kv: ['программ', 'волн на ' + SMS + ' SM', 'разделяемой памяти на блок', 'занятость', 'загрузок на выход', 'регистров на поток'],
  occ: (w, b) => `${w} из 32 варпов (${b} блок${b === 1 ? '' : b < 5 ? 'а' : 'ов'})`,
  none: 'не помещается',
  tail: (p, f) => `последняя волна заполнена на ${p}%`,
  step: (s, n) => `шаг k ${s + 1} из ${n}`,
  play: 'Пуск', pause: 'Пауза', stepB: 'Шаг k',
  gridT: 'Выход C: программы, окрашенные по волнам', zoomT: 'Одна программа: варпы, инструкции mma, полосы A и B',
  pick: (m, n) => `программа (pid_m = ${m}, pid_n = ${n})`,
  masked: 'вне матрицы: маска',
  leg: ['волна', 'последняя неполная волна', 'выбранная программа', 'вне матрицы (маска)'],
  legK: ['считается', 'в полёте (следующие стадии)', 'готово'],
  oneBuf: (S, b) => `один буфер на sm_75; ${S} при конвейере: ${b}`, oneBuf1: 'один буфер',
  lim: ['Разделяемая память на блок', 'Регистров на поток (модель)', 'Варпов на SM', 'Блоков на SM'],
  limCap: 'Пределы SM с вычислительной способностью 7.5 (Turing) из документации CUDA: 64 КиБ разделяемой памяти, 64 K 32-битных регистров, 32 варпа и 16 блоков на SM, до 255 регистров на поток.',
  cap: (o) => `Модель: ${o}`,
  bad: {smem: 'не хватает разделяемой памяти: Triton не запустит ядро (OutOfResources при загрузке)', regs: 'аккумулятор не помещается в 255 регистров: вытеснение в локальную память', ok: 'конфигурация помещается'},
  fma: 'FMA на CUDA-ядрах (в Turing нет тензорных ядер для fp32)',
  mmaPer: (c) => `${c} mma.m16n8k8 на варп за шаг k`,
  maps: ['toyc: j быстрее всего', 'i быстрее всего', 'плитка 4 × 8'],
  coA: 'A: столбец k', coB: 'B: строка k', sectors: 'секторов по 32 байта', useful: 'полезных байт',
  coCap: (a, b, e) => `Варп из 32 потоков на одном шаге k запрашивает ${a} + ${b} секторов по 32 байта; из них полезны ${e}% байт.`,
  nv: ['потоков', 'загрузок из глобальной памяти на поток', 'байт запрошено', 'минимум байт'],
  trf: ['toyc: поток на выход', 'тайл 16 × 16 в разделяемой памяти', 'блок 64 × 64, 4 × 4 на поток', 'Triton 64 × 64 (как в записи)', 'Triton 128 × 128'],
  trfCap: n => `Байты, которые ядра запрашивают из глобальной памяти при n = ${n}, без учёта кэшей. Минимум — прочитать A и B и записать C по разу.`,
  lay: ['blocked', 'mma (аккумулятор)', 'dot_op A'],
  layPick: 'Выберите элемент тайла.',
  layEl: (r, c, w, l, k) => `Элемент (${r}, ${c}): варп ${w}, поток ${l}, ${k}.`,
  reg: k => `его регистр №${k} в потоке`,
  fromRec: 'параметры из записанного TTGIR',
  fromDef: 'параметры по умолчанию (записи TTGIR нет)',
  pipeRows: ['буфер', 'mma'],
  pipeCap: (t, b, s, sm) => `${t} тактов на ${b} шагов k (модель); ${s} буфер${s === 1 ? '' : s < 5 ? 'а' : 'ов'} в разделяемой памяти, ${sm} КиБ для тайла 64 × 64 × 32 fp16.`,
  pipeK: ['тактов всего', 'тактов на шаг', 'простой mma'],
  lane: l => `поток ${l}`,
  frag: ['A: 16 × 8', 'B: 8 × 8', 'C, D: 16 × 8'],
  fragCap: (l, a, b, c) => `Поток ${l} (groupID ${l >> 2}, threadID_in_group ${l & 3}) держит A: ${a}; B: ${b}; C: ${c}.`,
  three: ['Triton', 'TVM TensorIR', 'CUTLASS'],
  threeCap: ['Ядро Triton для тайла из главного рисунка: то, что пишет программист. Варпы, раскладки, разделяемая память и mma — дело компилятора.', 'Набросок расписания в API TensorIR (tvm.tir.Schedule), не запуск: цикл разбивается на блоки и варпы, привязывается к blockIdx и threadIdx, A и B кэшируются в разделяемой памяти, внутренний блок заменяется на mma (tensorize). MetaSchedule ищет такие расписания сам.', 'Набросок инстанциации шаблона CUTLASS 2.x (device::Gemm), не запуск: тайл блока, тайл варпа и форма инструкции — параметры шаблона; на Sm75 главный цикл двухстадийный.'],
  run: 'Запустить на GPU', running: 'Считаю…', press: 'WebGPU в браузере есть. Нажмите «Запустить на GPU»: три ядра по очереди, каждое сверяется с TC.run и замеряется.',
  kn: ['toyc: поток на выход', 'тайл 16 × 16 в workgroup-памяти', 'блок 64 × 64, 4 × 4 на поток'],
  lth: ['ядро', 'время', 'GFLOP/s', 'расхождение с TC.run'],
  liveCap: (n, d) => `n = ${n}. Все три ядра сверены с интерпретатором toyc (TC.run) на одних входах; наибольшее расхождение ${d}.`,
  noGPU: 'WebGPU в этом браузере недоступен: ядра выше можно прочитать, но не запустить. Пунктир — модель трафика.',
  mdl: 'модель: байт из глобальной памяти',
  slow: 'Проверка через TC.run на JavaScript займёт несколько секунд.',
  recT: ['n', 'Triton, мкс', 'cuBLAS, мкс', 'Triton, TFLOP/s', 'cuBLAS, TFLOP/s', 'Triton / cuBLAS'],
  noRec: 'Записи GPU нет в этой сборке.',
} : {
  sizes: n => `${n}`, dts: ['fp16', 'fp32'],
  kv: ['programs', 'waves on ' + SMS + ' SMs', 'shared memory per block', 'occupancy', 'loads per output', 'registers per thread'],
  occ: (w, b) => `${w} of 32 warps (${b} block${b === 1 ? '' : 's'})`,
  none: 'does not fit',
  tail: (p) => `the last wave is ${p}% full`,
  step: (s, n) => `k step ${s + 1} of ${n}`,
  play: 'Play', pause: 'Pause', stepB: 'k step',
  gridT: 'Output C: programs coloured by wave', zoomT: 'One program: warps, mma instructions, the A and B panels',
  pick: (m, n) => `program (pid_m = ${m}, pid_n = ${n})`,
  masked: 'outside the matrix: masked',
  leg: ['wave', 'last partial wave', 'picked program', 'outside the matrix (masked)'],
  legK: ['being computed', 'in flight (next stages)', 'done'],
  oneBuf: (S, b) => `one buffer on sm_75; ${S} if pipelined: ${b}`, oneBuf1: 'one buffer',
  lim: ['Shared memory per block', 'Registers per thread (model)', 'Warps per SM', 'Blocks per SM'],
  limCap: 'Limits of an SM of compute capability 7.5 (Turing) from the CUDA documentation: 64 KiB of shared memory, 64 K 32-bit registers, 32 warps and 16 blocks per SM, at most 255 registers per thread.',
  cap: (o) => `Model: ${o}`,
  bad: {smem: 'not enough shared memory: Triton refuses to launch it (OutOfResources at load)', regs: 'the accumulator does not fit in 255 registers: spills to local memory', ok: 'the configuration fits'},
  fma: 'FMA on the CUDA cores (Turing has no tensor cores for fp32)',
  mmaPer: (c) => `${c} mma.m16n8k8 per warp per k step`,
  maps: ['toyc: j fastest', 'i fastest', '4 × 8 tile'],
  coA: 'A: column k', coB: 'B: row k', sectors: '32-byte sectors', useful: 'useful bytes',
  coCap: (a, b, e) => `One warp of 32 threads, one step of k, asks for ${a} + ${b} sectors of 32 bytes; ${e}% of those bytes are used.`,
  nv: ['threads', 'global loads per thread', 'bytes requested', 'minimum bytes'],
  trf: ['toyc: one thread per output', '16 × 16 tile in shared memory', '64 × 64 block, 4 × 4 per thread', 'Triton 64 × 64 (as recorded)', 'Triton 128 × 128'],
  trfCap: n => `Bytes the kernels request from global memory at n = ${n}, caches ignored. The minimum reads A and B and writes C once.`,
  lay: ['blocked', 'mma (accumulator)', 'dot_op A'],
  layPick: 'Pick an element of the tile.',
  layEl: (r, c, w, l, k) => `Element (${r}, ${c}): warp ${w}, lane ${l}, ${k}.`,
  reg: k => `its register no. ${k} in that thread`,
  fromRec: 'parameters from the recorded TTGIR',
  fromDef: 'default parameters (no recorded TTGIR)',
  pipeRows: ['buffer', 'mma'],
  pipeCap: (t, b, s, sm) => `${t} cycles for ${b} k steps (model); ${s} buffer${s === 1 ? '' : 's'} in shared memory, ${sm} KiB for a 64 × 64 × 32 fp16 tile.`,
  pipeK: ['cycles in all', 'cycles per step', 'mma idle'],
  lane: l => `lane ${l}`,
  frag: ['A: 16 × 8', 'B: 8 × 8', 'C, D: 16 × 8'],
  fragCap: (l, a, b, c) => `Lane ${l} (groupID ${l >> 2}, threadID_in_group ${l & 3}) holds A: ${a}; B: ${b}; C: ${c}.`,
  three: ['Triton', 'TVM TensorIR', 'CUTLASS'],
  threeCap: ['The Triton kernel for the hero\'s tile: what the programmer writes. Warps, layouts, shared memory and mma are the compiler\'s business.', 'A sketch of a schedule in TensorIR\'s API (tvm.tir.Schedule), not a run: the loops are split into blocks and warps, bound to blockIdx and threadIdx, A and B are cached in shared memory, and the inner block is replaced by mma (tensorize). MetaSchedule searches for such schedules itself.', 'A sketch of a CUTLASS 2.x template instantiation (device::Gemm), not a run: the block tile, warp tile and instruction shape are template parameters; on Sm75 the main loop has two stages.'],
  run: 'Run on the GPU', running: 'Running…', press: 'This browser has WebGPU. Press Run on the GPU: the three kernels run in turn, each checked against TC.run and timed.',
  kn: ['toyc: one thread per output', '16 × 16 tile in workgroup memory', '64 × 64 block, 4 × 4 per thread'],
  lth: ['kernel', 'time', 'GFLOP/s', 'difference from TC.run'],
  liveCap: (n, d) => `n = ${n}. All three kernels are checked against toyc's interpreter (TC.run) on the same inputs; largest difference ${d}.`,
  noGPU: 'WebGPU is not available in this browser: the kernels above can be read but not run. The dashed bars are the traffic model.',
  mdl: 'model: bytes from global memory',
  slow: 'Checking with TC.run in JavaScript takes a few seconds.',
  recT: ['n', 'Triton, µs', 'cuBLAS, µs', 'Triton, TFLOP/s', 'cuBLAS, TFLOP/s', 'Triton / cuBLAS'],
  noRec: 'No GPU record in this build.',
};

const U_ = ru ? ['Б', 'КиБ', 'МиБ', 'ГиБ'] : ['B', 'KiB', 'MiB', 'GiB'];
const fmtB = b => b >= 2 ** 30 ? nf(b / 2 ** 30, 1) + ' ' + U_[3] : b >= 2 ** 20 ? nf(b / 2 ** 20, 1) + ' ' + U_[2] : b >= 1024 ? nf(b / 1024, b % 1024 ? 1 : 0) + ' ' + U_[1] : nf(b) + ' ' + U_[0];
const cdiv = (a, b) => Math.ceil(a / b);
const svgW = el => Math.max(200, el.clientWidth);
// the notebook design (docs/preview) draws these figures as rounded marks without heavy frames
const NB = document.documentElement.dataset.style === 'notebook';

/* ---------- the model of one configuration ---------- */
// Warps split the tile so that each warp's part stays as square as possible (in units of the 16 x 8 instruction).
function warpSplit(BM, BN, W) {
  let wm = 1, wn = 1;
  while (wm * wn < W) {
    const canM = BM / (wm * 2) >= 16, canN = BN / (wn * 2) >= 8;
    if (canM && (BM / wm >= BN / wn || !canN)) wm *= 2; else if (canN) wn *= 2; else break;
  }
  return [wm, wn];
}
function model(c) {
  const {n, BM, BN, BK, W, S, dt} = c, e = dt === 'fp16' ? 2 : 4;
  const gm = cdiv(n, BM), gn = cdiv(n, BN), P = gm * gn, nk = cdiv(n, BK);
  // Triton 3.2 runs its pipelining pass only for compute capability 8.0 and newer: on sm_75 the loop keeps
  // one buffer per operand whatever num_stages says (recorded: the same shared memory for 2, 3 and 4 stages)
  const stage = (BM * BK + BK * BN) * e, smemP = Math.max(1, S) * stage, smem = c.pipe ? smemP : stage;
  const thr = 32 * W;
  // registers: the fp32 accumulator, the tiles of A and B held in registers on their way to shared memory,
  // the operand fragments of one k step, and about 40 for addresses, indices and loop state
  const acc = BM * BN / thr, stg = (BM * BK + BK * BN) * e / 4 / thr, frag = (BM + BN) * 8 * e / 4 / thr;
  const regs = Math.ceil(acc + stg + frag + 40);
  const regA = Math.min(255, Math.ceil(regs / 8) * 8);
  const bSm = smem > SMEM ? 0 : Math.min(MAXB, Math.floor(MAXW / W), Math.floor(SMEM / smem), Math.floor(REGS / (regA * thr)));
  const per = SMS * bSm, waves = bSm ? P / per : Infinity;
  const [wm, wn] = warpSplit(BM, BN, W);
  const wtM = BM / wm, wtN = BN / wn;
  const mma = dt === 'fp16' ? Math.max(1, wtM / 16) * Math.max(1, wtN / 8) * (BK / 8) : 0;
  return {e, gm, gn, P, nk, stage, smem, smemP, regs, bSm, per, waves, wm, wn, wtM, wtN, mma, thr,
    loads: n / BN + n / BM, ai: 2 * BM * BN / ((BM + BN) * e), spill: regs > 255, nosmem: smem > SMEM,
    fill: bSm ? Math.round(100 * (P - Math.floor(P / per) * per || per) / per) : 0};
}

function recCfg(c) {
  const rows = rec('gpu_autotune', 'configs') || [];
  return c.dt === 'fp16' ? rows.find(r => +r.n === c.n && +r.block_m === c.BM && +r.block_n === c.BN && +r.block_k === c.BK && +r.num_warps === c.W && +r.num_stages === c.S) : null;
}
/* ---------- hero ---------- */
const H = {n: 1024, BM: 64, BN: 64, BK: 32, W: 4, S: 2, dt: 'fp16'}, NS = [1000, 1024, 2048, 4096], BS = [16, 32, 64, 128, 256], KS = [16, 32, 64, 128], WS = [1, 2, 4, 8], SS = [1, 2, 3, 4];
let pick = [0, 0], ks = 0, timer = 0;
seg($('hN'), NS.map(String), NS.indexOf(H.n), i => { H.n = NS[i]; resetK(); hero(); });
seg($('hBM'), BS.map(String), BS.indexOf(H.BM), i => { H.BM = BS[i]; resetK(); hero(); });
seg($('hBN'), BS.map(String), BS.indexOf(H.BN), i => { H.BN = BS[i]; resetK(); hero(); });
seg($('hBK'), KS.map(String), KS.indexOf(H.BK), i => { H.BK = KS[i]; resetK(); hero(); });
seg($('hW'), WS.map(String), WS.indexOf(H.W), i => { H.W = WS[i]; hero(); });
seg($('hS'), SS.map(String), SS.indexOf(H.S), i => { H.S = SS[i]; hero(); });
seg($('hD'), L.dts, 0, i => { H.dt = L.dts[i]; hero(); });
function resetK() { ks = 0; const m = model(H); pick = [Math.min(pick[0], m.gm - 1), Math.min(pick[1], m.gn - 1)]; }
$('hPlay').textContent = L.play; $('hStep').textContent = L.stepB;
$('hStep').onclick = () => { stop(); ks = (ks + 1) % model(H).nk; zoom(); };
$('hPlay').onclick = () => {
  if (timer) { stop(); return; }
  $('hPlay').textContent = L.pause;
  timer = setInterval(() => { ks = (ks + 1) % model(H).nk; safe(zoom); }, RM ? 900 : 320);
};
function stop() { clearInterval(timer); timer = 0; $('hPlay').textContent = L.play; }

function hero() {
  const m = model(H);
  const occW = m.bSm * H.W;
  const kv = [
    [nf(m.P), `${m.gm} × ${m.gn}`],
    [m.bSm ? nf(m.waves, m.waves < 10 ? 2 : 1) : '—', m.bSm ? L.tail(m.fill) : L.none],
    [fmtB(m.smem), H.S > 1 ? L.oneBuf(H.S, fmtB(m.smemP)) : L.oneBuf1],
    [m.bSm ? Math.round(occW / MAXW * 100) + '%' : '—', m.bSm ? L.occ(occW, m.bSm) : L.none],
    [nf(m.loads, m.loads < 10 ? 1 : 0), `${nf(2 * H.n)} ${ru ? 'у наивного' : 'naive'}`],
    [String(m.regs), m.spill ? ru ? 'больше 255' : 'over 255' : ru ? 'из 255' : 'of 255'],
  ];
  $('hK').innerHTML = kv.map((x, i) => `<div>${L.kv[i]}<b>${x[0]}</b><small>${esc(x[1])}</small></div>`).join('');
  // limits
  const lim = [[m.smem, SMEM, fmtB(m.smem) + ' / 64 ' + U_[1]], [m.regs, 255, m.regs + ' / 255'], [occW, MAXW, occW + ' / 32'], [m.bSm, MAXB, m.bSm + ' / 16']];
  $('hL').innerHTML = lim.map((x, i) => `<div class="lr"><div class="h"><span>${L.lim[i]}</span><b>${x[2]}</b></div><div class="t"><i class="${x[0] > x[1] ? 'over' : ''}" style="width:${Math.min(100, x[0] / x[1] * 100).toFixed(1)}%"></i></div></div>`).join('');
  const st = m.nosmem ? L.bad.smem : m.spill ? L.bad.regs : L.bad.ok;
  const inst = H.dt === 'fp16' ? L.mmaPer(m.mma) : L.fma;
  $('hC').innerHTML = `<span class="tag mod">${ru ? 'модель' : 'model'}</span> <b>${esc(st)}</b>. ${esc(ru ? `Варпы делят тайл ${m.wm} × ${m.wn}, у каждого ${m.wtM} × ${m.wtN}; ${inst}. Из глобальной памяти — ${nf(m.ai, 1)} флопа на байт.` : `Warps split the tile ${m.wm} × ${m.wn}, ${m.wtM} × ${m.wtN} each; ${inst}. ${nf(m.ai, 1)} flops per byte from global memory.`)}`;
  const rr = recCfg(H);
  if (rr) $('hC').innerHTML += ` <span class="tag rec">${ru ? 'записано' : 'recorded'}</span> ${esc(rr.status !== 'ok' ? (ru ? `n = ${H.n} на 2080 Ti: ошибка при загрузке, ${rr.status.split(',')[0]}.` : `n = ${H.n} on the 2080 Ti: failed at load, ${rr.status.split(',')[0]}.`) : ru ? `n = ${H.n} на 2080 Ti: ${fmtB(+rr.smem_bytes)} разделяемой памяти, ${rr.n_regs} регистров${+rr.n_spills ? `, сброс в локальную память (n_spills = ${nf(+rr.n_spills)})` : ''}, ${nf(rr.tflops, 1)} TFLOP/s.` : `n = ${H.n} on the 2080 Ti: ${fmtB(+rr.smem_bytes)} of shared memory, ${rr.n_regs} registers${+rr.n_spills ? `, spills to local memory (n_spills = ${nf(+rr.n_spills)})` : ''}, ${nf(rr.tflops, 1)} TFLOP/s.`)}`;
  $('hCode').textContent = tritonText(H, m);
  grid(); zoom(); safe(three);
}

function grid() {
  const svg = $('hG1'), m = model(H), W0 = svgW(svg.parentElement), pad = 22, S = W0 - pad - 4;
  const ext = Math.max(m.gm * H.BM, m.gn * H.BN), sc = S / ext, X = c => pad + c * sc, Y = r => pad + r * sc;
  let o = `<defs><pattern id="hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="6" stroke="var(--${NB ? 'mut' : 'ink'})" stroke-width="${NB ? 1.5 : 2}" opacity=".55"/></pattern></defs>`;
  o += `<rect x="${X(0)}" y="${Y(0)}" width="${m.gn * H.BN * sc}" height="${m.gm * H.BM * sc}" fill="var(--${NB ? 'card' : 's2'})"${NB ? ' rx="4"' : ''}/>`;
  if (m.bSm) {
    const per = m.per, last = Math.floor((m.P - 1) / per), partial = m.P % per !== 0;
    for (let pn = 0; pn < m.gn; pn++) {
      let r = 0;
      while (r < m.gm) {
        const w = Math.floor((r + pn * m.gm) / per);
        let r2 = r; while (r2 < m.gm && Math.floor((r2 + pn * m.gm) / per) === w) r2++;
        const tailW = w === last && partial && last > 0;
        o += `<rect x="${X(pn * H.BN)}" y="${Y(r * H.BM)}" width="${H.BN * sc}" height="${(r2 - r) * H.BM * sc}" fill="var(--${tailW ? 'r' : 'b'})" opacity="${tailW ? .8 : w % 2 ? .45 : .9}"/>`;
        r = r2;
      }
    }
  }
  const cellPx = Math.min(H.BM, H.BN) * sc;
  if (cellPx >= 4) {
    for (let i = 1; i < m.gm; i++) o += `<line x1="${X(0)}" x2="${X(m.gn * H.BN)}" y1="${Y(i * H.BM)}" y2="${Y(i * H.BM)}" stroke="var(--${NB ? 'halo' : 's2'})" stroke-width="1"/>`;
    for (let j = 1; j < m.gn; j++) o += `<line y1="${Y(0)}" y2="${Y(m.gm * H.BM)}" x1="${X(j * H.BN)}" x2="${X(j * H.BN)}" stroke="var(--${NB ? 'halo' : 's2'})" stroke-width="1"/>`;
  }
  if (H.n < ext) {
    o += `<rect x="${X(H.n)}" y="${Y(0)}" width="${(m.gn * H.BN - H.n) * sc}" height="${m.gm * H.BM * sc}" fill="url(#hatch)"/>`;
    o += `<rect x="${X(0)}" y="${Y(H.n)}" width="${H.n * sc}" height="${(m.gm * H.BM - H.n) * sc}" fill="url(#hatch)"/>`;
  }
  const [pm, pn] = pick;
  o += `<rect x="${X(pn * H.BN)}" y="${Y(pm * H.BM)}" width="${Math.max(4, H.BN * sc)}" height="${Math.max(4, H.BM * sc)}" fill="var(--y)" ${NB ? 'rx="2" stroke="var(--halo)" stroke-width="1.5"' : 'stroke="var(--ink)" stroke-width="3"'}/>`;
  o += NB ? `<rect x="${X(0) - .5}" y="${Y(0) - .5}" width="${H.n * sc + 1}" height="${H.n * sc + 1}" rx="4" fill="none" stroke="var(--edge)" stroke-width="1"/>`
    : `<rect x="${X(0)}" y="${Y(0)}" width="${H.n * sc}" height="${H.n * sc}" fill="none" stroke="var(--ln)" stroke-width="3"/>`;
  if (!m.bSm) o += `<text class="lb" x="${X(H.n / 2)}" y="${Y(H.n / 2) + 5}" text-anchor="middle" font-weight="700" fill="var(--r)">${L.none}</text>`;
  o += `<text class="ax" x="${X(0)}" y="14">pid_n → ${m.gn}</text><text class="ax" x="6" y="${Y(0)}" transform="rotate(90 6 ${Y(0)})">pid_m → ${m.gm}</text>`;
  svg.setAttribute('viewBox', `0 0 ${W0} ${W0}`); svg.style.height = W0 + 'px'; svg.parentElement.style.minHeight = W0 + 'px';
  svg.innerHTML = o;
  svg.onclick = e => {
    const r = svg.getBoundingClientRect(), x = (e.clientX - r.left) * W0 / r.width, y = (e.clientY - r.top) * W0 / r.height;
    const c = Math.floor((x - pad) / sc / H.BN), rr = Math.floor((y - pad) / sc / H.BM);
    if (c >= 0 && c < m.gn && rr >= 0 && rr < m.gm) { pick = [rr, c]; grid(); zoom(); }
  };
  $('hPk').textContent = L.pick(pm, pn) + (pm * H.BM + H.BM > H.n || pn * H.BN + H.BN > H.n ? ' · ' + L.masked : '');
}

function zoom() {
  const svg = $('hG2'), m = model(H), W0 = svgW(svg.parentElement);
  const Lk = Math.round(W0 * 0.34), gap = 10, T = W0 - Lk - gap - 4;
  const tw = T * H.BN / Math.max(H.BM, H.BN), th = T * H.BM / Math.max(H.BM, H.BN);
  const x0 = Lk + gap, y0 = Lk + gap;
  let o = '';
  // K window: at most one chunk per 6 px
  const V = Math.max(4, Math.floor(Lk / 7)), k0 = m.nk <= V ? 0 : Math.max(0, Math.min(ks - 2, m.nk - V)), kn = Math.min(m.nk, V), cw = Lk / kn;
  const kcol = NB ? c => c < ks ? 'color-mix(in srgb,var(--mut) 40%,var(--card))' : c === ks ? 'var(--y)' : 'var(--card)'
    : c => c < ks ? 'var(--off)' : c === ks ? 'var(--y)' : 'var(--s2)';
  const sep = NB ? 'stroke="var(--halo)" stroke-width="1"' : 'stroke="var(--ln)" stroke-width="1"';
  for (let q = 0; q < kn; q++) {
    const c = k0 + q, f = kcol(c);
    o += `<rect x="${q * cw}" y="${y0}" width="${cw}" height="${th}" fill="${f}" ${sep}/>`;
    o += `<rect x="${x0}" y="${q * cw}" width="${tw}" height="${cw}" fill="${f}" ${sep}/>`;
  }
  if (!NB) o += `<rect x="0" y="${y0}" width="${Lk}" height="${th}" fill="none" stroke="var(--ln)" stroke-width="3"/><rect x="${x0}" y="0" width="${tw}" height="${Lk}" fill="none" stroke="var(--ln)" stroke-width="3"/>`;
  o += `<text x="4" y="${y0 - 6}" class="ax">A ${H.BM} × K</text><text x="${x0 - 6}" y="${Math.round(Lk / 2)}" class="ax" text-anchor="end">B K × ${H.BN}</text>`;
  if (k0 > 0) o += `<text x="2" y="${y0 + th + 16}" class="ax">… k ${k0 * H.BK}</text>`;
  // the tile: mma instruction grid, warps
  if (H.dt === 'fp16') {
    const ix = 8 * tw / H.BN, iy = 16 * th / H.BM;
    if (ix >= 3.5) for (let c = 8; c < H.BN; c += 8) o += `<line x1="${x0 + c * tw / H.BN}" x2="${x0 + c * tw / H.BN}" y1="${y0}" y2="${y0 + th}" stroke="var(--ln2)" stroke-width="1"/>`;
    if (iy >= 3.5) for (let r = 16; r < H.BM; r += 16) o += `<line y1="${y0 + r * th / H.BM}" y2="${y0 + r * th / H.BM}" x1="${x0}" x2="${x0 + tw}" stroke="var(--ln2)" stroke-width="1"/>`;
  }
  const ww = tw / m.wn, wh = th / m.wm;
  for (let a = 0; a < m.wm; a++) for (let b = 0; b < m.wn; b++) {
    const w = a * m.wn + b;
    o += `<rect x="${x0 + b * ww}" y="${y0 + a * wh}" width="${ww}" height="${wh}" fill="var(--b)" opacity="${w === 0 ? .32 : .12}" ${NB ? 'rx="4" stroke="var(--halo)" stroke-width="2"' : 'stroke="var(--ln)" stroke-width="2.5"'}/>`;
    if (ww > 26 && wh > 18) o += `<text x="${x0 + b * ww + ww / 2}" y="${y0 + a * wh + wh / 2 + 5}" text-anchor="middle" class="lb" font-weight="700">w${w}</text>`;
  }
  o += NB ? `<rect x="${x0 + .5}" y="${y0 + .5}" width="${tw - 1}" height="${th - 1}" rx="4" fill="none" stroke="var(--edge)" stroke-width="1"/>`
    : `<rect x="${x0}" y="${y0}" width="${tw}" height="${th}" fill="none" stroke="var(--ln)" stroke-width="3"/>`;
  o += `<text x="${x0}" y="${y0 + th + 18}" class="ax">C ${H.BM}×${H.BN}${H.dt === 'fp16' && tw > 150 ? ', mma 16×8' : ''}</text>`;
  const Hh = y0 + th + 26;
  svg.setAttribute('viewBox', `0 0 ${W0} ${Hh}`); svg.style.height = Hh + 'px'; svg.parentElement.style.minHeight = Hh + 'px';
  svg.innerHTML = o;
  $('hKs').textContent = L.step(ks, m.nk);
}

function tritonText(c, m) {
  const ru2 = ru;
  return `# ${ru2 ? 'сгенерировано по выбранной конфигурации' : 'written from the configuration above'}
@triton.jit
def matmul_kernel(a_ptr, b_ptr, c_ptr, M, N, K, ...,
                  BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)          # 0 .. ${m.gm - 1}
    pid_n = tl.program_id(1)          # 0 .. ${m.gn - 1}
    offs_m = pid_m * ${c.BM} + tl.arange(0, ${c.BM})
    offs_n = pid_n * ${c.BN} + tl.arange(0, ${c.BN})
    offs_k = tl.arange(0, ${c.BK})
    acc = tl.zeros((${c.BM}, ${c.BN}), dtype=tl.float32)   # ${nf(m.regs)} ${ru2 ? 'регистров на поток (модель)' : 'registers per thread (model)'}
    for k in range(0, ${m.nk}):                           # ${m.nk} ${ru2 ? 'шагов k' : 'k steps'}
        a = tl.load(a_ptrs, mask=...)   # ${c.BM}×${c.BK} ${c.dt}: ${fmtB(c.BM * c.BK * m.e)}
        b = tl.load(b_ptrs, mask=...)   # ${c.BK}×${c.BN} ${c.dt}: ${fmtB(c.BK * c.BN * m.e)}
        acc = tl.dot(a, b, acc)         # ${c.dt === 'fp16' ? `${m.mma} mma.m16n8k8 ${ru2 ? 'на варп' : 'per warp'}` : (ru2 ? 'FMA на CUDA-ядрах' : 'FMA on CUDA cores')}
        a_ptrs += ${c.BK} * stride_ak
        b_ptrs += ${c.BK} * stride_bk
    tl.store(c_ptrs, acc.to(tl.${c.dt === 'fp16' ? 'float16' : 'float32'}), mask=...)

grid = (${m.gm}, ${m.gn})            # ${nf(m.P)} ${ru2 ? 'программ' : 'programs'}
matmul_kernel[grid](..., BLOCK_M=${c.BM}, BLOCK_N=${c.BN}, BLOCK_K=${c.BK},
                    num_warps=${c.W}, num_stages=${c.S})
# ${ru2 ? 'разделяемая память на sm_75: один буфер' : 'shared memory on sm_75: one buffer'}, ${fmtB(m.smem)} ${ru2 ? 'из' : 'of'} 64 ${U_[1]}${m.nosmem ? (ru2 ? ' — НЕ ПОМЕЩАЕТСЯ' : ' — DOES NOT FIT') : ''}${c.S > 1 ? `\n# ${ru2 ? `num_stages=${c.S} работает с sm_80: ${c.S} буфера, ${fmtB(m.smemP)}` : `num_stages=${c.S} takes effect from sm_80: ${c.S} buffers, ${fmtB(m.smemP)}`}` : ''}`;
}
new ResizeObserver(() => { safe(grid); safe(zoom); }).observe($('hF1'));

/* ---------- coalescing: what one warp asks for in one step of k ---------- */
let cmap = 0;
seg($('coS'), L.maps, 0, i => { cmap = i; coal(); });
const MAPS = [t => [0, t], t => [t, 0], t => [t >> 3, t & 7]];
const MAPW = ['let i = gid.x / N; let j = gid.x % N;', 'let i = gid.x % N; let j = gid.x / N;', 'let i = 4u * tile_i + lane / 8u; let j = 8u * tile_j + lane % 8u;'];
function coal() {
  const N = 1024, f = MAPS[cmap], A = new Set(), B = new Set();
  for (let t = 0; t < 32; t++) { const [i, j] = f(t); A.add(i); B.add(j); }
  // A[i][0] for each touched row i: one 32-byte sector each; B[0][j]: sectors of 8 consecutive floats
  const secA = A.size, secB = new Set([...B].map(j => j >> 3)).size, sec = secA + secB, el = A.size + B.size;
  const eff = Math.round(el * 4 / (sec * 32) * 100);
  $('coK').innerHTML = `<div>${L.coA}<b>${secA}</b></div><div>${L.coB}<b>${secB}</b></div><div>${ru ? 'разных элементов' : 'distinct elements'}<b>${el}</b></div>`;
  $('coC').textContent = L.coCap(secA, secB, eff);
  $('coW').textContent = MAPW[cmap];
  const svg = $('coG'), W0 = svgW(svg.parentElement), gap = 26;
  const cs = Math.max(5, Math.min(12, Math.floor((W0 - gap - 8) / 40)));
  const panels = [['A', 32, 8, (r, c) => c === 0 && A.has(r), (r, c) => c < 8 && A.has(r)], ['B', 8, 32, (r, c) => r === 0 && B.has(c), (r, c) => r === 0 && B.has(c) || r === 0 && [...B].some(j => j >> 3 === c >> 3)]];
  let o = '', x = 4;
  panels.forEach(([lab, R, C, on, sect]) => {
    o += `<text x="${x}" y="14" class="ax">${lab}</text>`;
    for (let r = 0; r < R; r++) for (let c = 0; c < C; c++) o += `<rect x="${x + c * cs}" y="${22 + r * cs}" width="${cs - 1}" height="${cs - 1}" fill="${on(r, c) ? 'var(--b)' : sect(r, c) ? 'var(--y)' : NB ? 'var(--card)' : 'var(--off)'}"${NB ? ' rx="1.5"' : ''}/>`;
    x += C * cs + gap;
  });
  const Hh = 22 + 32 * cs + 4;
  svg.setAttribute('viewBox', `0 0 ${W0} ${Hh}`); svg.style.height = Hh + 'px'; svg.parentElement.style.minHeight = Hh + 'px';
  svg.innerHTML = o;
  void N;
}
new ResizeObserver(() => safe(coal)).observe($('coF'));

/* ---------- toyc's naive kernel and the traffic of three tilings ---------- */
let nvN = 1024;
const NVN = [256, 512, 1024];
seg($('nvS'), NVN.map(String), 2, i => { nvN = NVN[i]; naive(); });
const mmSrc = n => `input A[${n}, ${n}]\nparam B[${n}, ${n}]\nC = A @ B\noutput C`;
function naive() {
  const n = nvN, g = TC.compile(mmSrc(n)), k = TC.codegenWGSL(g)[0];
  $('nvC').textContent = `// dispatch: ceil(${k.threads} / 64) = ${cdiv(k.threads, 64)} workgroups\n` + k.src;
  const req = 2 * n ** 3 * 4 + n * n * 4, min = 3 * n * n * 4;
  $('nvK').innerHTML = [[nf(k.threads), L.nv[0]], [nf(2 * n), L.nv[1]], [fmtB(req), L.nv[2]], [fmtB(min), L.nv[3]]].map(x => `<div>${x[1]}<b>${x[0]}</b></div>`).join('');
  const C4 = n * n * 4, items = [
    [L.trf[0], 2 * n ** 3 * 4 + C4], [L.trf[1], 2 * n ** 3 * 4 / 16 + C4], [L.trf[2], n ** 3 * 4 * (2 / 64) + C4], [L.trf[4] + ' (fp16)', n ** 3 * 2 * (2 / 128) + n * n * 2]];
  window.G.bars($('nvB'), items.map(([l, v], i) => ({label: esc(l), value: Math.log10(v / min) + 0.3, text: fmtB(v), cls: i ? 'lo' : ''})));
  $('nvBC').textContent = L.trfCap(n) + (ru ? ' Шкала логарифмическая.' : ' Logarithmic scale.');
}

/* ---------- layouts ---------- */
const LAYD = {blocked: {spt: [1, 8], tpw: [4, 8], wpc: [4, 1], ord: [1, 0]}, mma: {wpc: [2, 2]}};
let layMode = 0, layPick = [0, 0], layRows = 64, layCols = 64;
function parseTTGIR() {
  const pre = document.querySelector('.stg[data-s="ttgir"] pre');
  if (!pre) return null;
  const t = pre.textContent, out = {};
  const b = t.match(/#blocked\d*\s*=\s*#\w+\.blocked<\{sizePerThread = \[(\d+), (\d+)\], threadsPerWarp = \[(\d+), (\d+)\], warpsPerCTA = \[(\d+), (\d+)\], order = \[(\d+), (\d+)\]/);
  if (b) out.blocked = {spt: [+b[1], +b[2]], tpw: [+b[3], +b[4]], wpc: [+b[5], +b[6]], ord: [+b[7], +b[8]], text: b[0]};
  const mm = t.match(/#mma\d*\s*=\s*#\w+\.nvidia_mma<\{versionMajor = (\d+), versionMinor = (\d+), warpsPerCTA = \[(\d+), (\d+)\][^}]*instrShape = \[(\d+), (\d+)\]/);
  if (mm) out.mma = {wpc: [+mm[3], +mm[4]], ver: +mm[1], instr: [+mm[5], +mm[6]], text: mm[0]};
  return out;
}
const RECL = parseTTGIR() || {};
const LB = RECL.blocked || LAYD.blocked, LM = RECL.mma || LAYD.mma;
seg($('laS'), L.lay, 0, i => { layMode = i; layPick = [0, 0]; layout(); });
function owner(r, c) {
  if (layMode === 0) {
    const {spt, tpw, wpc, ord} = LB, x = [r, c], td = [0, 0], wd = [0, 0];
    for (let d = 0; d < 2; d++) { const cta = spt[d] * tpw[d] * wpc[d], xx = x[d] % cta; td[d] = Math.floor(xx / spt[d]) % tpw[d]; wd[d] = Math.floor(xx / (spt[d] * tpw[d])) % wpc[d]; }
    const lane = td[ord[0]] + td[ord[1]] * tpw[ord[0]], warp = wd[ord[0]] + wd[ord[1]] * wpc[ord[0]];
    // register index: position within the thread's elements, row-major over its repetitions
    const reps = [Math.max(1, layRows / (spt[0] * tpw[0] * wpc[0])), Math.max(1, layCols / (spt[1] * tpw[1] * wpc[1]))];
    const rr = Math.floor(r / (spt[0] * tpw[0] * wpc[0])), rc = Math.floor(c / (spt[1] * tpw[1] * wpc[1]));
    const reg = ((rr * reps[1] + rc) * spt[0] + r % spt[0]) * spt[1] + c % spt[1];
    return {warp, lane, reg};
  }
  const [wm, wn] = LM.wpc;
  if (layMode === 1) {
    const warp = (Math.floor(r / 16) % wm) * wn + Math.floor(c / 8) % wn, rr = r % 16, cc = c % 8;
    const lane = (rr % 8) * 4 + (cc >> 1), rep = Math.floor(r / (16 * wm)) * Math.ceil(layCols / (8 * wn)) + Math.floor(c / (8 * wn));
    return {warp, lane, reg: rep * 4 + (rr >= 8 ? 2 : 0) + (cc & 1)};
  }
  // dot operand A (16 x 8 per mma on Turing, k = 8): rows split over warps like the accumulator, every warp in a row holds the same A
  const warp = (Math.floor(r / 16) % wm) * wn, rr = r % 16, cc = c % 8;
  const lane = (rr % 8) * 4 + (cc >> 1), rep = Math.floor(r / (16 * wm)) * (layCols / 8) + Math.floor(c / 8);
  return {warp, lane, reg: rep * 4 + (rr >= 8 ? 2 : 0) + (cc & 1)};
}
function layout() {
  layRows = 64; layCols = layMode === 2 ? 32 : 64;
  const svg = $('laG'), W0 = svgW(svg.parentElement), cs = Math.max(7, Math.floor(Math.min(14, (W0 - 8) / layCols))), WC = ['var(--b)', 'var(--y)', 'var(--hs)', 'var(--hp)'];
  let o = '';
  for (let r = 0; r < layRows; r++) for (let c = 0; c < layCols; c++) {
    const w = owner(r, c), sel = layPick && (() => { const p = owner(...layPick); return p.lane === w.lane && p.warp === w.warp; })();
    o += `<rect x="${c * cs}" y="${r * cs}" width="${cs - 1}" height="${cs - 1}" fill="${WC[w.warp % 4]}" opacity="${sel ? 1 : w.lane === 0 ? .95 : .25 + .5 * (w.lane % 8) / 8}"${sel ? ' stroke="var(--ink)" stroke-width="2"' : ''} data-r="${r}" data-c="${c}"/>`;
  }
  const Hh = layRows * cs;
  svg.setAttribute('viewBox', `0 0 ${layCols * cs} ${Hh}`); svg.style.width = layCols * cs + 'px'; svg.style.height = Hh + 'px'; svg.parentElement.style.minHeight = Hh + 'px';
  svg.innerHTML = o;
  svg.onclick = e => { const t = e.target.closest('rect'); if (!t) return; layPick = [+t.dataset.r, +t.dataset.c]; layout(); };
  const src = (layMode === 0 ? RECL.blocked : RECL.mma) ? L.fromRec : L.fromDef;
  const p = layMode === 0 ? LB : LM;
  const desc = layMode === 0 ? `#blocked: sizePerThread = [${p.spt}], threadsPerWarp = [${p.tpw}], warpsPerCTA = [${p.wpc}], order = [${p.ord}]` : layMode === 1 ? `#mma: versionMajor = 2, warpsPerCTA = [${p.wpc}], instrShape = [16, 8]` : `#dot_op<{opIdx = 0, parent = #mma}>, k = 8 per instruction`;
  $('laD').textContent = desc; $('laSrc').textContent = src;
  if (layPick) { const w = owner(...layPick); $('laC').textContent = L.layEl(layPick[0], layPick[1], w.warp, w.lane, L.reg(w.reg)); }
  else $('laC').textContent = L.layPick;
}
new ResizeObserver(() => safe(layout)).observe($('laF'));

/* ---------- software pipelining ---------- */
let pS = 2;
seg($('ppS'), ['1', '2', '3', '4'], 1, i => { pS = i + 1; pipe(); });
['ppL', 'ppC'].forEach(id => $(id).addEventListener('input', () => safe(pipe)));
function pipe() {
  const Lt = +$('ppL').value, C = +$('ppC').value, B = 8;
  $('ppLo').textContent = Lt; $('ppCo').textContent = C;
  // load i is issued when its buffer frees, i.e. once mma (i - S) is done (S = 1: after mma i-1), and arrives Lt later
  const ld = [], mm = [];
  for (let i = 0; i < B; i++) {
    const free = i >= pS ? mm[i - pS][1] : 0;   // the buffer load i fills was last read by mma i - S
    const issue = Math.max(free, i ? ld[i - 1][0] + 2 : 0);
    ld.push([issue, issue + Lt]);
    const s = Math.max(ld[i][1], i ? mm[i - 1][1] : 0);
    mm.push([s, s + C]);
  }
  const T = mm[B - 1][1], idle = T - B * C;
  const svg = $('ppG'), W0 = svgW(svg.parentElement), lw = 74, sc = (W0 - lw - 8) / T, rh = 26, rows = pS + 1;
  let o = '';
  for (let q = 0; q < pS; q++) o += `<text x="0" y="${q * rh + 18}" class="ax">${L.pipeRows[0]} ${q}</text>`;
  o += `<text x="0" y="${pS * rh + 22}" class="ax">${L.pipeRows[1]}</text>`;
  ld.forEach(([a, b], i) => { const y = (i % pS) * rh + 3; o += `<rect x="${lw + a * sc}" y="${y}" width="${Math.max(1, (b - a) * sc)}" height="${rh - 6}" fill="var(--y)" ${NB ? 'rx="3" stroke="var(--halo)" stroke-width="1"' : 'stroke="var(--ln)" stroke-width="1.5"'}/>`; if ((b - a) * sc > 16) o += `<text x="${lw + a * sc + 4}" y="${y + rh - 11}" font-size="13" fill="var(--ony)">${i}</text>`; });
  mm.forEach(([a, b], i) => { const y = pS * rh + 6; o += `<rect x="${lw + a * sc}" y="${y}" width="${Math.max(1, (b - a) * sc)}" height="${rh - 4}" fill="var(--b)" ${NB ? 'rx="3" stroke="var(--halo)" stroke-width="1"' : 'stroke="var(--ln)" stroke-width="1.5"'}/>`; if ((b - a) * sc > 14) o += `<text x="${lw + a * sc + 3}" y="${y + rh - 9}" font-size="13" fill="var(--on)">${i}</text>`; });
  // a time axis under the rows: 0 at the first load, the total at the end of the last mma
  const ya = rows * rh + 6, Hh = ya + 24;
  const axs = NB ? 'stroke="var(--edge)" stroke-width="1"' : 'stroke="var(--ln)" stroke-width="2"';
  o += `<line x1="${lw}" x2="${lw + T * sc}" y1="${ya}" y2="${ya}" ${axs}/><line x1="${lw}" x2="${lw}" y1="${ya}" y2="${ya + 5}" ${axs}/><line x1="${lw + T * sc}" x2="${lw + T * sc}" y1="${ya}" y2="${ya + 5}" ${axs}/>`;
  o += `<text class="ax" x="${lw}" y="${ya + 19}">0</text><text class="ax" x="${lw + T * sc}" y="${ya + 19}" text-anchor="end">${T} ${ru ? 'тактов' : 'cycles'}</text>`;
  svg.setAttribute('viewBox', `0 0 ${W0} ${Hh}`); svg.style.height = Hh + 'px'; svg.parentElement.style.minHeight = Hh + 'px';
  svg.innerHTML = o;
  $('ppK').innerHTML = [[nf(T), L.pipeK[0]], [nf(T / B, 0), L.pipeK[1]], [Math.round(idle / T * 100) + '%', L.pipeK[2]]].map(x => `<div>${x[1]}<b>${x[0]}</b></div>`).join('');
  $('ppCap').textContent = L.pipeCap(nf(T), B, pS, pS * 8);
}
new ResizeObserver(() => safe(pipe)).observe($('ppF'));

/* ---------- mma.m16n8k8 fragments (PTX ISA, matrix fragments for mma.m16n8k8, .f16) ---------- */
let fLane = 0;
const fragA = l => [0, 1, 2, 3].map(i => [(l >> 2) + (i >= 2 ? 8 : 0), (l & 3) * 2 + (i & 1)]);
const fragB = l => [0, 1].map(i => [(l & 3) * 2 + i, l >> 2]);
const fragC = fragA;
$('frL').addEventListener('input', () => { fLane = +$('frL').value; frag(); });
function frag() {
  $('frLo').textContent = fLane;
  const svg = $('frG'), W0 = svgW(svg.parentElement);
  const cs = Math.max(8, Math.min(18, Math.floor((W0 - 40) / 24))), mats = [[16, 8, fragA], [8, 8, fragB], [16, 8, fragC]];
  let o = '', x = 0;
  mats.forEach(([R, Cn, f], q) => {
    const mine = f(fLane).map(p => p.join());
    o += `<text x="${x}" y="14" class="ax">${['A', 'B', 'C'][q]} ${R}×${Cn}</text>`;
    for (let r = 0; r < R; r++) for (let c = 0; c < Cn; c++) {
      let lanes = 0; for (let l = 0; l < 32; l++) if (f(l).some(p => p[0] === r && p[1] === c)) lanes = l;
      const on = mine.includes(r + ',' + c);
      o += `<rect x="${x + c * cs}" y="${22 + r * cs}" width="${cs - 1}" height="${cs - 1}" fill="${on ? 'var(--y)' : NB ? ((lanes >> 2) % 2 ? 'color-mix(in srgb,var(--mut) 30%,var(--card))' : 'var(--card)') : (lanes >> 2) % 2 ? 'var(--off)' : 'var(--s1)'}" stroke="${on ? 'var(--ink)' : 'none'}" stroke-width="${NB ? 1.5 : 2}"${NB ? ' rx="2"' : ''} data-l="${lanes}"/>`;
    }
    x += Cn * cs + 16;
  });
  const Hh = 22 + 16 * cs + 4;
  svg.setAttribute('viewBox', `0 0 ${x} ${Hh}`); svg.style.width = x + 'px'; svg.style.height = Hh + 'px'; svg.parentElement.style.minHeight = Hh + 'px';
  svg.innerHTML = o;
  svg.onclick = e => { const t = e.target.closest('rect'); if (t) { fLane = +t.dataset.l; $('frL').value = fLane; frag(); } };
  const s = a => a.map(p => `(${p[0]}, ${p[1]})`).join(' ');
  $('frC').textContent = L.fragCap(fLane, s(fragA(fLane)), s(fragB(fLane)), s(fragC(fLane)));
}
new ResizeObserver(() => safe(frag)).observe($('frF'));

/* ---------- one tile, three tools ---------- */
let tool = 0;
seg($('thS'), L.three, 0, i => { tool = i; three(); });
function three() {
  const c = H, m = model(H);
  const T = [
    tritonText(c, m),
    `# TensorIR (tvm.tir.Schedule), ${ru ? 'набросок' : 'a sketch'}: C[i, j] += A[i, k] * B[k, j], ${c.dt}
sch = tvm.tir.Schedule(Matmul)
blk = sch.get_block("C")
i, j, k = sch.get_loops(blk)
i0, i1, i2 = sch.split(i, factors=[None, ${m.wm}, ${m.wtM}])   # block, warp, ${ru ? 'внутри варпа' : 'inside a warp'}
j0, j1, j2 = sch.split(j, factors=[None, ${m.wn}, ${m.wtN}])
k0, k1 = sch.split(k, factors=[None, ${c.BK}])
sch.reorder(i0, j0, i1, j1, k0, k1, i2, j2)
sch.bind(i0, "blockIdx.y")
sch.bind(j0, "blockIdx.x")
sch.bind(sch.fuse(i1, j1), "threadIdx.y")                # ${c.W} ${ru ? 'варпа' : 'warps'}
A_sh = sch.cache_read(blk, 0, "shared")                  # ${c.BM}×${c.BK} ${ru ? 'на шаг' : 'per step'}
B_sh = sch.cache_read(blk, 1, "shared")
sch.compute_at(A_sh, k0)
sch.compute_at(B_sh, k0)
# ... ${ru ? 'кооперативная загрузка, затем' : 'cooperative fetch, then'} tensorize ${ru ? 'внутреннего' : 'the inner'} 16×8×8 ${ru ? 'блока' : 'block'} ${ru ? 'в' : 'into'} mma
`,
    `// CUTLASS 2.x, ${ru ? 'набросок' : 'a sketch'}
using Gemm = cutlass::gemm::device::Gemm<
    cutlass::half_t, cutlass::layout::RowMajor,      // A
    cutlass::half_t, cutlass::layout::RowMajor,      // B
    cutlass::half_t, cutlass::layout::RowMajor,      // C
    float,                                           // ${ru ? 'аккумулятор' : 'accumulator'}
    cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm75,
    cutlass::gemm::GemmShape<${c.BM}, ${c.BN}, ${c.BK}>,               // ${ru ? 'тайл блока' : 'threadblock tile'}
    cutlass::gemm::GemmShape<${m.wtM}, ${m.wtN}, ${c.BK}>,               // ${ru ? 'тайл варпа' : 'warp tile'}: ${c.W} ${ru ? 'варпа' : 'warps'}
    cutlass::gemm::GemmShape<16, 8, 8>,                // mma.m16n8k8
    cutlass::epilogue::thread::LinearCombination<cutlass::half_t, 8, float, float>,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
    2>;                                              // ${ru ? 'стадии: на Sm75 — две' : 'stages: two on Sm75'}
`];
  $('thC').dataset.hl = ['python', 'python', 'cuda'][tool];
  $('thC').textContent = T[tool];
  $('thCap').textContent = L.threeCap[tool] + (c.dt === 'fp32' && tool ? (ru ? ' (Набросок для fp16: в главном рисунке выбран fp32.)' : ' (The sketch is for fp16: the hero is set to fp32.)') : '');
}

/* ---------- live: WebGPU ---------- */
const wgslTiled = n => `// 16 × 16 tile of C per workgroup, A and B staged through workgroup (shared) memory
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> B: array<f32>;
@group(0) @binding(2) var<storage, read_write> C: array<f32>;
const N = ${n}u;
const T = 16u;
var<workgroup> As: array<f32, 256>;
var<workgroup> Bs: array<f32, 256>;
@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let row = wg.y * T + lid.y;
  let col = wg.x * T + lid.x;
  var acc = 0.0;
  for (var t = 0u; t < N; t += T) {
    As[lid.y * T + lid.x] = A[row * N + t + lid.x];      // each thread loads one element
    Bs[lid.y * T + lid.x] = B[(t + lid.y) * N + col];
    workgroupBarrier();                                   // the tile is complete
    for (var k = 0u; k < T; k++) { acc += As[lid.y * T + k] * Bs[k * T + lid.x]; }
    workgroupBarrier();                                   // everyone is done with it
  }
  C[row * N + col] = acc;
}`;
const wgslReg = n => `// 64 × 64 tile of C per workgroup of 256 threads, 4 × 4 outputs per thread in registers,
// K in steps of 16 through workgroup memory
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> B: array<f32>;
@group(0) @binding(2) var<storage, read_write> C: array<f32>;
const N = ${n}u;
const BK = 16u;
var<workgroup> As: array<f32, 1024>;   // [k][m]: A tile stored transposed
var<workgroup> Bs: array<f32, 1024>;   // [k][n]
@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) lid: vec3u,
        @builtin(local_invocation_index) li: u32) {
  let r0 = wg.y * 64u;
  let c0 = wg.x * 64u;
  var acc: array<f32, 16>;
  for (var t = 0u; t < N; t += BK) {
    for (var q = 0u; q < 4u; q++) {                       // 1024 elements of each tile, 4 per thread
      let e = li + q * 256u;
      let am = e / 16u; let ak = e % 16u;
      As[ak * 64u + am] = A[(r0 + am) * N + t + ak];
      let bk = e / 64u; let bn = e % 64u;
      Bs[bk * 64u + bn] = B[(t + bk) * N + c0 + bn];
    }
    workgroupBarrier();
    for (var k = 0u; k < BK; k++) {
      let a = vec4f(As[k * 64u + lid.y], As[k * 64u + lid.y + 16u], As[k * 64u + lid.y + 32u], As[k * 64u + lid.y + 48u]);
      let b = vec4f(Bs[k * 64u + lid.x], Bs[k * 64u + lid.x + 16u], Bs[k * 64u + lid.x + 32u], Bs[k * 64u + lid.x + 48u]);
      for (var i = 0u; i < 4u; i++) {                      // an outer product: 16 multiply-adds per 8 loads
        acc[i * 4u + 0u] += a[i] * b[0]; acc[i * 4u + 1u] += a[i] * b[1];
        acc[i * 4u + 2u] += a[i] * b[2]; acc[i * 4u + 3u] += a[i] * b[3];
      }
    }
    workgroupBarrier();
  }
  for (var i = 0u; i < 4u; i++) {
    for (var j = 0u; j < 4u; j++) { C[(r0 + lid.y + 16u * i) * N + c0 + lid.x + 16u * j] = acc[i * 4u + j]; }
  }
}`;
let lvN = 512;
seg($('lvS'), ['256', '512', '1024'], 1, i => { lvN = [256, 512, 1024][i]; lvShow(); });
let lvK = 1;
seg($('lvK'), L.kn, 1, i => { lvK = i; lvShow(); });
function lvShow() {
  const n = lvN;
  $('lvC').textContent = lvK === 0 ? TC.codegenWGSL(TC.compile(mmSrc(n)))[0].src : lvK === 1 ? wgslTiled(n) : wgslReg(n);
  if (!lvRes || lvRes.n !== n) lvBars(null);
}
let lvRes = null;
function lvBars(res) {
  const n = lvN, req = [2 * n ** 3 * 4, 2 * n ** 3 * 4 / 16, n ** 3 * 4 * 2 / 64].map(b => b + n * n * 4);
  const items = L.kn.map((k, i) => res ? {label: esc(k), value: res.t[i], text: res.t[i] * 1e3 < 1 ? nf(res.t[i] * 1e6, 0) + ' µs' : nf(res.t[i] * 1e3, 2) + ' ms', cls: i ? 'lo' : ''}
    : {label: esc(k), value: req[i], text: fmtB(req[i]), cls: 'md'});
  window.G.bars($('lvB'), items);
  $('lvBL').innerHTML = res ? `<span class="tag live">${ru ? 'вживую, ваш браузер' : 'live, your browser'}</span> ${ru ? 'время одного запуска' : 'time per run'}` : `<span class="tag mod">${ru ? 'модель' : 'model'}</span> ${L.mdl}`;
}
$('lvR').textContent = L.run;
$('lvR').onclick = async () => {
  const btn = $('lvR'), st = $('lvSt');
  btn.disabled = true; btn.textContent = L.running;
  try {
    const G = await gpu(st);
    if (!G) { $('lvT').innerHTML = ''; st.innerHTML += ' ' + esc(L.noGPU); return; }
    if (lvN >= 1024) st.innerHTML += ' ' + esc(L.slow);
    await new Promise(r => setTimeout(r, 30));
    const n = lvN, dev = G.dev, g = TC.compile(mmSrc(n)), inp = TC.sample(g, 7), ref = TC.run(g, inp);
    const refC = ref[Object.keys(ref)[0]], U = GPUBufferUsage, sz = n * n * 4;
    const mk = (data, usage) => { const b = dev.createBuffer({size: sz, usage}); if (data) dev.queue.writeBuffer(b, 0, data); return b; };
    const bA = mk(inp.A, U.STORAGE | U.COPY_DST), bB = mk(inp.B, U.STORAGE | U.COPY_DST), bC = mk(null, U.STORAGE | U.COPY_SRC | U.COPY_DST), rb = mk(null, U.MAP_READ | U.COPY_DST);
    const ks = [[TC.codegenWGSL(g)[0].src, cdiv(n * n, 64)], [wgslTiled(n), [n / 16, n / 16]], [wgslReg(n), [n / 64, n / 64]]];
    const t = [], d = [];
    try {
      for (const [code, groups] of ks) {
        dev.pushErrorScope('validation');
        const mod = dev.createShaderModule({code}), info = await mod.getCompilationInfo(), er = info.messages.find(x => x.type === 'error');
        if (er) throw new Error(`WGSL ${er.lineNum}: ${er.message}`);
        const pipe = dev.createComputePipeline({layout: 'auto', compute: {module: mod, entryPoint: 'main'}});
        const bg = dev.createBindGroup({layout: pipe.getBindGroupLayout(0), entries: [bA, bB, bC].map((b, i) => ({binding: i, resource: {buffer: b}}))});
        const run = pass(pipe, bg, groups);
        const ve = await dev.popErrorScope(); if (ve) throw new Error(ve.message);
        const enc = dev.createCommandEncoder(); enc.clearBuffer(bC); run(enc); enc.copyBufferToBuffer(bC, 0, rb, 0, sz); dev.queue.submit([enc.finish()]);
        await rb.mapAsync(GPUMapMode.READ); const got = new Float32Array(rb.getMappedRange().slice(0)); rb.unmap();
        d.push(TC.maxDiff({c: refC}, {c: got}));
        t.push(await timeIt(dev, run));
      }
    } finally { [bA, bB, bC, rb].forEach(b => b.destroy()); }
    lvRes = {n, t};
    lvBars(lvRes);
    $('lvT').innerHTML = `<thead><tr>${L.lth.map((h, i) => `<th${i ? ' class="n"' : ''}>${h}</th>`).join('')}</tr></thead><tbody>${L.kn.map((k, i) => `<tr><td data-l="${L.lth[0]}">${esc(k)}</td><td class="n" data-l="${L.lth[1]}">${nf(t[i] * 1e3, 3)} ms</td><td class="n" data-l="${L.lth[2]}">${nf(2 * n ** 3 / t[i] / 1e9, 1)}</td><td class="n" data-l="${L.lth[3]}">${d[i].toExponential(1)}</td></tr>`).join('')}</tbody>`;
    $('lvCap').textContent = L.liveCap(n, Math.max(...d).toExponential(1));
  } catch (e) { st.innerHTML += ' ' + esc(e.message || String(e)); }
  finally { btn.disabled = false; btn.textContent = L.run; }
};
$('lvSt').innerHTML = navigator.gpu ? esc(L.press) : window.G.t('noWebGPU');

/* ---------- predict: does 128 x 128 x 64, three stages, fit? ---------- */
function predict() {
  const m = model({n: 4096, BM: 128, BN: 128, BK: 64, W: 8, S: 3, dt: 'fp16', pipe: true});
  $('pS3').textContent = fmtB(m.smemP);
  const rows = rec('gpu_autotune', 'configs') || [];
  const r = rows.filter(x => +x.n === 4096 && +x.block_m === 128 && +x.block_n === 128 && +x.block_k === 64 && +x.num_warps === 8);
  const r3 = r.find(x => +x.num_stages === 3), bad = rows.find(x => +x.n === 4096 && x.status !== 'ok');
  if (!r3) return;
  const sm = [...new Set(r.map(x => fmtB(+x.smem_bytes)))].join(', ');
  $('pRec').innerHTML = ` <span class="tag rec">${ru ? 'записано' : 'recorded'}</span> ` + esc(ru
    ? `На 2080 Ti эта конфигурация работает: ${nf(r3.tflops, 1)} TFLOP/s, ${fmtB(+r3.smem_bytes)} разделяемой памяти, и столько же (${sm}) при 2 и 4 стадиях.${bad ? ` Ошибку получает только тайл, которому и одного буфера мало: ${bad.block_m} × ${bad.block_n} × ${bad.block_k} просит ${nf(+bad.status.match(/Required: (\d+)/)[1])} байт и падает с OutOfResources при загрузке.` : ''}`
    : `On the 2080 Ti this configuration runs: ${nf(r3.tflops, 1)} TFLOP/s with ${fmtB(+r3.smem_bytes)} of shared memory, the same (${sm}) at 2 and 4 stages.${bad ? ` Only a tile too large for even one buffer fails: ${bad.block_m} × ${bad.block_n} × ${bad.block_k} asks for ${nf(+bad.status.match(/Required: (\d+)/)[1])} bytes and raises OutOfResources at load.` : ''}`);
}

/* ---------- recorded: Triton against cuBLAS ---------- */
function recorded() {
  const mm = rec('gpu_codegen', 'matmul'), sm = rec('gpu_codegen', 'softmax');
  const el = $('rcT'); if (!el) return;
  if (!mm) { el.innerHTML = `<tbody><tr><td>${esc(L.noRec)}</td></tr></tbody>`; return; }
  ['fp16', 'fp32'].forEach(dt => {
    const rows = mm.filter(r => r.dtype === dt);
    window.G.bars($('rcB' + dt), rows.flatMap(r => [
      {label: `Triton ${r.n}`, value: r.triton_tflops, text: nf(r.triton_tflops, 1) + ' TFLOP/s', cls: 'lo'},
      {label: `cuBLAS ${r.n}`, value: r.cublas_tflops, text: nf(r.cublas_tflops, 1) + ' TFLOP/s', cls: 'ref'}]), Math.max(...mm.filter(r => r.dtype === 'fp16').map(r => Math.max(r.triton_tflops, r.cublas_tflops))));
  });
  el.innerHTML = `<thead><tr><th>dtype</th>${[0, 1, 2, 5].map(k => `<th class="n">${L.recT[k]}</th>`).join('')}</tr></thead><tbody>${mm.map(r => `<tr><td data-l="dtype">${r.dtype}</td><td class="n" data-l="${L.recT[0]}">${r.n}</td><td class="n" data-l="${L.recT[1]}">${nf(r.triton_us, 0)}</td><td class="n" data-l="${L.recT[2]}">${nf(r.cublas_us, 0)}</td><td class="n" data-l="${L.recT[5]}">${nf(r.cublas_us / r.triton_us * 100, 0)}%</td></tr>`).join('')}</tbody>`;
  if (sm && $('rcS')) window.G.bars($('rcS'), sm.flatMap(r => [
    {label: `Triton ${r.cols}`, value: r.triton_gbps, text: nf(r.triton_gbps, 0) + ' GB/s', cls: 'lo'},
    {label: `torch ${r.cols}`, value: r.torch_gbps, text: nf(r.torch_gbps, 0) + ' GB/s', cls: 'ref'}]), 616);
  const f = (dt, n) => mm.find(r => r.dtype === dt && r.n === n);
  const set = (id, v) => { const e = $(id); if (e) e.textContent = v; };
  const a = f('fp16', 4096), b = f('fp32', 4096);
  if (a) { set('rc16t', nf(a.triton_tflops, 1)); set('rc16c', nf(a.cublas_tflops, 1)); set('rc16p', nf(a.cublas_us / a.triton_us * 100, 0)); }
  if (b) { set('rc32t', nf(b.triton_tflops, 1)); set('rc32c', nf(b.cublas_tflops, 1)); }
  const at = rec('gpu_autotune', 'configs'), cb = rec('gpu_autotune', 'cublas'), ind = rec('gpu_autotune_inductor', 'inductor');
  if (!at || !$('atB')) return;
  const N = 4096, all = at.filter(r => +r.n === N), ok = all.filter(r => r.status === 'ok').sort((x, y) => y.tflops - x.tflops);
  const nm = r => `${r.block_m}×${r.block_n}×${r.block_k}, ${r.num_warps}w, ${r.num_stages}s`;
  const ours = ok.find(r => +r.block_m === 64 && +r.block_n === 64 && +r.block_k === 32 && +r.num_warps === 4 && +r.num_stages === 2);
  const sp = ok.filter(r => +r.n_spills > 0), worst = ok[ok.length - 1];
  const c = cb && cb.find(r => +r.n === N), ii = ind && ind.find(r => +r.n === N);
  const items = ok.slice(0, 5).map(r => ({label: nm(r), value: +r.tflops, text: nf(+r.tflops, 1), cls: 'lo'}));
  if (ours) items.push({label: nm(ours) + (ru ? ' (IR выше)' : ' (the IR above)'), value: +ours.tflops, text: nf(+ours.tflops, 1), cls: 'md'});
  if (worst) items.push({label: nm(worst), value: +worst.tflops, text: nf(+worst.tflops, 1), cls: ''});
  if (c) items.push({label: 'cuBLAS', value: +c.tflops, text: nf(+c.tflops, 1), cls: 'ref'});
  if (ii) items.push({label: ru ? 'Inductor, max-autotune' : 'Inductor, max-autotune', value: +ii.tflops, text: nf(+ii.tflops, 1), cls: 'ref'});
  window.G.bars($('atB'), items, Math.max(...items.map(x => x.value)));
  $('atK').innerHTML = [[ru ? 'конфигураций' : 'configurations', all.length], ['OutOfResources', all.length - ok.length], [ru ? 'со сбросом регистров' : 'with spills', sp.length]].map(x => `<div>${x[0]}<b>${x[1]}</b></div>`).join('');
  if (ok[0]) { set('atBest', nm(ok[0])); set('atBestT', nf(+ok[0].tflops, 1)); }
  if (c) set('atCub', nf(+c.tflops, 1));
  if (ii) { set('atInd', nf(+ii.tflops, 1)); set('atIndC', nf(+ii.cublas_us / +ii.time_us * 100, 0)); }
  if (worst) { set('atWorst', nm(worst)); set('atWorstT', nf(+worst.tflops, 2)); set('atWorstS', nf(+worst.n_spills)); }
  const g = all.filter(r => r.status === 'ok'), s3 = new Set(g.map(r => `${r.block_m},${r.block_n},${r.block_k},${r.num_warps}:${r.smem_bytes}`)), s0 = new Set(g.map(r => `${r.block_m},${r.block_n},${r.block_k},${r.num_warps}`));
  set('atSame', s3.size === s0.size ? (ru ? 'одинакова' : 'is the same') : (ru ? 'не всегда одинакова' : 'is not always the same'));
}

/* ---------- the recorded stages: one at a time, with counts read from the text ---------- */
const STG = ['ttir', 'ttgir', 'llir', 'ptx', 'sass'];
let stg = 0;
function stages() {
  const boxes = [...document.querySelectorAll('.stg')];
  if (!boxes.length) return;
  const have = STG.filter(s => boxes.some(b => b.dataset.s === s));
  seg($('stS'), have.map(s => s.toUpperCase()), 0, i => { stg = i; showStage(have); });
  showStage(have);
}
const COUNT = {
  ttir: [['tt.load', /tt\.load/g], ['tt.dot', /tt\.dot\b/g], ['tt.store', /tt\.store/g], ['scf.for', /scf\.for/g]],
  ttgir: [['#blocked', /^#blocked\d*\s*=/gm], ['#shared', /^#shared\d*\s*=/gm], ['#mma', /^#mma\d*\s*=/gm], ['local_alloc', /local_alloc/g], ['convert_layout', /convert_layout/g], ['async_copy', /async_copy/g], ['tt.dot', /tt\.dot\b/g]],
  llir: [['define', /^define/gm], ['mma (inline asm)', /mma\.sync/g], ['ldmatrix', /ldmatrix/g], ['barrier', /barrier/g], ['addrspace(3)', /addrspace\(3\)/g]],
  ptx: [['mma.sync', /mma\.sync/g], ['ldmatrix', /ldmatrix/g], ['ld.global', /ld\.global/g], ['st.shared', /st\.shared/g], ['bar.sync', /bar\.sync/g], ['cp.async', /cp\.async/g]],
  sass: [['HMMA', /HMMA/g], ['LDSM', /LDSM/g], ['LDG', /\bLDG/g], ['STS', /\bSTS/g], ['BAR', /\bBAR\b/g]],
};
function showStage(have) {
  const s = have[stg];
  document.querySelectorAll('.stg').forEach(b => { b.hidden = b.dataset.s !== s; });
  document.querySelectorAll('.stx').forEach(b => { b.hidden = b.dataset.s !== s; });
  const box = document.querySelector(`.stg[data-s="${s}"] pre`), t = box ? box.textContent : '';
  const lines = t.split('\n').length;
  const c = (COUNT[s] || []).map(([k, rx]) => [k, (t.match(rx) || []).length]);
  $('stK').innerHTML = `<div>${ru ? 'строк' : 'lines'}<b>${nf(lines)}</b></div>` + c.map(([k, v]) => `<div>${esc(k)}<b>${v}</b></div>`).join('');
}

/* ---------- start ---------- */
const sm = $('hSms'); if (sm) sm.textContent = SMS;
safe(hero); safe(coal); safe(naive); safe(layout); safe(pipe); safe(frag); safe(lvShow); safe(predict); safe(recorded); safe(stages);
}
