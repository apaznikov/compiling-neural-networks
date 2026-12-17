/* Chapter 10: code generation. A vectoriser for the toy compiler's elementwise kernels (pseudo-assembly
   for a scalar and a vector loop, with a remainder loop or a masked tail, and a lane animation); a
   dependence-distance tester; a latency model of reductions beside the recorded dot benchmark; an
   explainer for the recorded assembly; SLP packing of a 4×4 register tile; type legalisation; and the
   vector and matrix instruction sets. The pseudo-assembly generator is this chapter's own, built on
   TC.compile, TC.fuse and TC.kernels; toyc.js has no machine-code back end. */
{
const {$, esc, nf, seg, safe, lang, RM, bars, t, answered} = window.G, TC = window.TC;
const ru = lang === 'ru';
// the notebook design (docs/preview) draws the figures as rounded marks without black frames
const NB = document.documentElement.dataset.style === 'notebook';
const rec = (b, k) => { const r = (window.G.rec('10-codegen_bench_' + b, 'kernels') || []).find(r => r.kernel === k); return r || null; };
const BUILDS = ['scalar', 'sse2', 'native', 'fastmath'], KERNELS = ['saxpy', 'dot', 'ukr4x4', 'recurrence'];
const PK = window.G.rec('08-matmul_matmul', 'peak_model') || [];
const GHZ = PK.length ? PK[0].ghz : 4.6;
const MISSING = ru ? 'Запись не найдена.' : 'The record is missing.';
const NS = ru ? 'нс' : 'ns';
const dec = s => ru ? String(s).replace('.', ',') : String(s);
/* The recorded bars of the latency model answer the Predict p-fast beside them: they stay hidden until it is
   answered, or until the reader opens them anyway. */
let peek = false;
const showRec = () => peek || answered('p-fast');

const L = ru ? {
  pre: ['saxpy', 'relu(x·w + b)', 'масштаб и сдвиг', 'сигмоида'],
  tgt: ['SSE2: 4 float', 'AVX2: 8 float', 'AVX-512: 16 float'],
  rem: ['скалярный остаток', 'маска (AVX-512)'],
  play: 'Пуск', pause: 'Пауза', step: 'Шаг',
  vit: 'векторных итераций', rit: 'итераций остатка', insS: 'инструкций, скалярно', insV: 'инструкций, векторно',
  needElt: 'Нужна одна поэлементная операция над одномерными тензорами одной длины (или числами формы [1]).',
  phaseV: (i, n) => `векторная итерация ${i} из ${n}`, phaseR: (i, n) => `остаток: элемент ${i} из ${n}`, phaseM: 'последняя итерация с маской', phaseDone: 'цикл завершён', phase0: 'нажмите «Пуск» или «Шаг»',
  vecL: (w, t) => `Векторный цикл: ${w} элементов за итерацию (${t})`,
  maskOnly: 'Маски есть в AVX-512, предикаты — в SVE. В SSE2 и AVX2 остаток обрабатывает скалярный цикл.',
  lane: 'дорожка',
  dCap: (d, w, ok, m) => ok ? `d = ${d} ≥ VF = ${w}: каждое значение, которое читает группа, записано предыдущей группой. Векторизовать можно. Наибольшая безопасная ширина, равная степени двойки, — ${m}.` : `d = ${d} < VF = ${w}: красные дорожки читают элементы, которые эта же векторная итерация ещё только вычисляет. Нельзя.${m ? ` Безопасна ширина до ${m}.` : ' При d = 1, как в recurrence, безопасной ширины нет.'}`,
  done: 'вычислено раньше', same: 'вычисляется в этой же итерации', reads: 'читает a[i − d]', writes: 'пишет a[i]',
  lCap: (k, w, ns) => `${k} ${window.G.pl(k, 'цепочка', 'цепочки', 'цепочек')} по ${w} ${window.G.pl(w, 'дорожке', 'дорожки', 'дорожек')}: модель даёт ${ns} нс на вызов при ${nf(GHZ, 1)} ГГц (максимальная частота из записи главы 8), если на такт выполняется не больше двух FMA и двух векторных загрузок (допущение модели).`,
  gate: `Записанные полосы отвечают на <a href="#p-fast">вопрос «Предскажите»</a> в этом разделе, поэтому сначала ответьте на него.`,
  model: 'модель', recB: b => `запись: ${b}`,
  seq: 'сумма по порядку (float32)', par: '32 частичные суммы (float32)', diff: 'разница',
  rCap: 'Сумма 4096 произведений входов из bench.c, посчитанная в браузере двумя порядками с округлением до float32 после каждой операции. Обе суммы корректно округлены на каждом шаге и различаются только порядком сложения.',
  sse: (a, b, ca, cb) => `Один результат в записи оказался неожиданным. Сборка sse2 функции dot (${a} нс на элемент) быстрее сборки native (${b} нс), хотя обе скалярные. При модельной частоте это около ${ca} и ${cb} такта на элемент. Native сливает умножение и сложение в одну FMA, а sse2 выполняет mulss и отдельный addss, поэтому в цепочке стоит только сложение. README записи предполагает, что у отдельного сложения задержка меньше, чем у FMA, но задержек запись не измеряла.`,
  exPick: 'Выберите строку листинга.',
  bCap: 'нс на элемент (для ukr4x4 — на шаг k), медиана 7 серий. Синим отмечена лучшая сборка для каждого ядра.',
  kern: {saxpy: 'saxpy', dot: 'dot', ukr4x4: 'ukr4x4', recurrence: 'recurrence'},
  sw: ['скалярно', '4 дорожки', '8 дорожек'], sCol: ' Один цвет — клетки, которые вычисляет одна векторная FMA.',
  sFma: 'FMA за шаг k', sShuf: 'загрузок и перестановок за шаг', sAcc: 'регистров-аккумуляторов',
  sCap: ['Каждое из 16 умножений-сложений — отдельная скалярная инструкция.', 'Строка i блока — один регистр из 4: b[0..3] загружается как есть, a[i] размножается (broadcast) на все дорожки. Четыре FMA за шаг.', 'Две строки блока в одном регистре из 8, как в записанном ассемблере: b[0..3] дублируется в обе половины (vbroadcastf128), a[i] и a[i+1] раскладываются как [a0 a0 a0 a0 a1 a1 a1 a1] (vpermps). Две FMA за шаг.'],
  uCap: 'ukr4x4, ГФЛОП/с по сборкам. Сборка scalar, без векторизации, выполняет 16 скалярных FMA за шаг. Сборка native использует упаковку по две строки C на регистр из ассемблера выше. Сборка fastmath векторизует ещё и цикл по k.',
  gReg: 'регистров на значение', gIns: 'инструкций на одну fmuladd', gUse: 'дорожек занято',
  gCap: (n, w, r) => n >= w ? `<${n} x float> не помещается в регистр из ${w}: легализация типов делит значение на ${r} регистр${r === 1 ? '' : r < 5 ? 'а' : 'ов'}, и каждая операция над ним становится ${r} машинн${r === 1 ? 'ой инструкцией' : 'ыми инструкциями'}.` : `<${n} x float> уже регистра: значение расширяется до ${w} дорожек, лишние не используются.`,
  zH: ['набор', 'ширина', 'float32 на регистр', 'регистры', 'особенности'],
  zRows: [
    ['SSE / SSE2 (x86)', '128 бит', '4', '16 xmm', 'нет FMA, нет broadcast из памяти в SSE2'],
    ['AVX2 + FMA (x86)', '256 бит', '8', '16 ymm', 'FMA, broadcast, gather'],
    ['AVX-512 (x86)', '512 бит', '16', '32 zmm + 8 масок k0–k7', 'маска на каждую дорожку'],
    ['NEON (AArch64)', '128 бит', '4', '32 v', 'FMA (fmla)'],
    ['SVE / SVE2 (AArch64)', '128–2048 бит, степень двойки', 'VL / 32', '32 z + 16 предикатов p', 'код не зависит от длины вектора'],
    ['RVV (RISC-V)', 'задаёт реализация', 'VLEN / 32 × LMUL', '32 v', 'длина задаётся vsetvli'],
    ['AMX (x86)', 'тайл до 16 × 64 байт', 'тайл 16 × 16 float32', '8 тайлов tmm', 'TDPBF16PS, TDPBSSD: умножение тайлов'],
    ['SME (AArch64)', 'SVL/8 × SVL/8 байт, массив ZA', 'тайл SVL/32 × SVL/32', 'ZA + регистры SVE', 'FMOPA: внешнее произведение в тайл'],
    ['Тензорные ядра (GPU)', 'на варп', 'фрагменты по потокам', 'регистры потоков', 'mma.sync: m16n8k8 на sm_75, m16n8k16 с sm_80'],
  ],
  zB: [['скалярная FMA', 2], ['SSE2 mulps или addps', 4], ['NEON fmla, 4 дорожки', 8], ['AVX2 vfmadd…ps ymm', 16], ['AVX-512 vfmadd…ps zmm', 32], ['SME FMOPA fp32, SVL = 512', 512], ['тензорное ядро, mma m16n8k16 fp16, sm_80+ (варп)', 4096], ['AMX TDPBF16PS, полные тайлы', 16384]],
  zCap: 'Флопы = 2 × число умножений-сложений; формы взяты из документации: 16 × 16 × 32 bf16-пар для полного тайла AMX, внешнее произведение 16 × 16 для SME при SVL = 512 бит, 16 × 8 × 16 для mma.sync на sm_80 и новее (на sm_75 — 16 × 8 × 8). Это работа одной инструкции, а не число таких инструкций, которое ядро выдаёт за такт.',
} : {
  pre: ['saxpy', 'relu(x·w + b)', 'scale and shift', 'sigmoid'],
  tgt: ['SSE2: 4 floats', 'AVX2: 8 floats', 'AVX-512: 16 floats'],
  rem: ['scalar remainder', 'mask (AVX-512)'],
  play: 'Play', pause: 'Pause', step: 'Step',
  vit: 'vector iterations', rit: 'remainder iterations', insS: 'instructions, scalar', insV: 'instructions, vectorised',
  needElt: 'This needs a single elementwise kernel over 1-D tensors of one length (or numbers of shape [1]).',
  phaseV: (i, n) => `vector iteration ${i} of ${n}`, phaseR: (i, n) => `remainder: element ${i} of ${n}`, phaseM: 'the last iteration, masked', phaseDone: 'the loop is done', phase0: 'press Play or Step',
  vecL: (w, t) => `Vectorised loop: ${w} elements per iteration (${t})`,
  maskOnly: 'AVX-512 has masks, and SVE has predicates. With SSE2 and AVX2 the tail is a scalar loop.',
  lane: 'lane',
  dCap: (d, w, ok, m) => ok ? `d = ${d} ≥ VF = ${w}: every value the group reads was written by an earlier group. Vectorising is legal. The largest safe width that is a power of two is ${m}.` : `d = ${d} < VF = ${w}: the red lanes read elements this same vector iteration is still computing. Not legal.${m ? ` Widths up to ${m} are safe.` : ' No width is safe at d = 1, as in recurrence.'}`,
  done: 'computed earlier', same: 'computed in this same iteration', reads: 'reads a[i − d]', writes: 'writes a[i]',
  lCap: (k, w, ns) => `${k} chain${k === 1 ? '' : 's'} of ${w} lane${w === 1 ? '' : 's'}: the model gives ${ns} ns per call at ${nf(GHZ, 1)} GHz (the maximum clock in chapter 8's record), assuming at most two FMAs and two vector loads per cycle.`,
  gate: `The recorded bars answer <a href="#p-fast">the Predict</a> in this section, so answer it first.`,
  model: 'model', recB: b => `recorded: ${b}`,
  seq: 'sum in order (float32)', par: '32 partial sums (float32)', diff: 'difference',
  rCap: 'The sum of the 4096 products of bench.c\'s inputs, computed in your browser in two orders, rounding to float32 after each operation. Both sums are rounded correctly at every step. They differ only in the order of the additions.',
  sse: (a, b, ca, cb) => `One recorded result is unexpected. The sse2 build of dot (${a} ns per element) is faster than the native build (${b} ns), although both are scalar. At the model clock that is about ${ca} and ${cb} cycles per element. Native fuses the multiply and add into one FMA, while sse2 does a mulss and a separate addss, so only the add is on the chain. The record's README suggests a shorter latency for the separate add than for the FMA, but the record measured no latencies.`,
  exPick: 'Pick a line of the listing.',
  bCap: 'ns per element (per k step for ukr4x4), median of 7 batches. Blue marks the best build for each kernel.',
  kern: {saxpy: 'saxpy', dot: 'dot', ukr4x4: 'ukr4x4', recurrence: 'recurrence'},
  sw: ['scalar', '4 lanes', '8 lanes'], sCol: ' One colour marks the cells one vector FMA computes.',
  sFma: 'FMAs per k step', sShuf: 'loads and shuffles per step', sAcc: 'accumulator registers',
  sCap: ['Each of the 16 multiply-adds is its own scalar instruction.', 'Row i of the block is one register of 4: b[0..3] is loaded as it is, a[i] is broadcast to every lane. Four FMAs per step.', 'Two rows of the block in one register of 8, as in the recorded assembly: b[0..3] is duplicated into both halves (vbroadcastf128), a[i] and a[i+1] are spread as [a0 a0 a0 a0 a1 a1 a1 a1] (vpermps). Two FMAs per step.'],
  uCap: 'ukr4x4, GFLOP/s per build. The scalar build, without vectorisation, does 16 scalar FMAs per step. The native build uses the two-rows-per-register packing in the assembly above. The fastmath build also vectorises the k loop.',
  gReg: 'registers per value', gIns: 'instructions per fmuladd', gUse: 'lanes in use',
  gCap: (n, w, r) => n >= w ? `<${n} x float> does not fit a register of ${w}: type legalisation splits the value into ${r} register${r === 1 ? '' : 's'}, and every operation on it becomes ${r} machine instruction${r === 1 ? '' : 's'}.` : `<${n} x float> is narrower than a register: the value is widened to ${w} lanes, and the extra ones go unused.`,
  zH: ['set', 'width', 'float32 per register', 'registers', 'notes'],
  zRows: [
    ['SSE / SSE2 (x86)', '128 bits', '4', '16 xmm', 'no FMA, no broadcast from memory in SSE2'],
    ['AVX2 + FMA (x86)', '256 bits', '8', '16 ymm', 'FMA, broadcast, gather'],
    ['AVX-512 (x86)', '512 bits', '16', '32 zmm + 8 masks k0–k7', 'a mask bit per lane'],
    ['NEON (AArch64)', '128 bits', '4', '32 v', 'FMA (fmla)'],
    ['SVE / SVE2 (AArch64)', '128–2048 bits, a power of two', 'VL / 32', '32 z + 16 predicates p', 'code independent of the vector length'],
    ['RVV (RISC-V)', 'set by the implementation', 'VLEN / 32 × LMUL', '32 v', 'length set by vsetvli'],
    ['AMX (x86)', 'tile up to 16 × 64 bytes', 'tile of 16 × 16 float32', '8 tiles tmm', 'TDPBF16PS, TDPBSSD: tile multiply'],
    ['SME (AArch64)', 'SVL/8 × SVL/8 bytes, the ZA array', 'tile SVL/32 × SVL/32', 'ZA + SVE registers', 'FMOPA: outer product into a tile'],
    ['Tensor cores (GPU)', 'per warp', 'fragments spread over threads', 'thread registers', 'mma.sync: m16n8k8 on sm_75, m16n8k16 from sm_80'],
  ],
  zB: [['scalar FMA', 2], ['SSE2 mulps or addps', 4], ['NEON fmla, 4 lanes', 8], ['AVX2 vfmadd…ps ymm', 16], ['AVX-512 vfmadd…ps zmm', 32], ['SME FMOPA fp32, SVL = 512', 512], ['tensor core, mma m16n8k16 fp16, sm_80+ (warp)', 4096], ['AMX TDPBF16PS, full tiles', 16384]],
  zCap: 'FLOPs = 2 × multiply-adds, from the documented shapes: 16 × 16 × 32 bf16 pairs for a full AMX tile, a 16 × 16 outer product for SME at SVL = 512 bits, 16 × 8 × 16 for mma.sync on sm_80 and later (16 × 8 × 8 on sm_75). This counts the work of one instruction, not how many such instructions a core issues per cycle.',
};

/* ---------- the vectoriser ---------- */
const PRE = [
  n => `# y = a * x + y\ninput x[${n}]\ninput y[${n}]\nparam a[1]\nz = a * x + y\noutput z`,
  n => `input x[${n}]\nparam w[${n}]\nparam b[${n}]\nh = relu(x * w + b)\noutput h`,
  n => `input x[${n}]\nh = (x - 0.5) * 2\noutput h`,
  n => `input x[${n}]\ny = sigmoid(x)\noutput y`,
];
const TG = [{w: 4, fma: false, sse: true, r: 'xmm', name: 'SSE2'}, {w: 8, fma: true, r: 'ymm', name: 'AVX2'}, {w: 16, fma: true, r: 'zmm', name: 'AVX-512', mask: true}];
let tg = 1, remMode = 0, preI = 0, K = null, ph = 0, timer = null;
const src = $('src');
src.value = PRE[0](37);
seg($('vPre'), L.pre, 0, i => { preI = i; src.value = PRE[i](+$('vN').value); stop(); ph = 0; safe(build); });
seg($('vT'), L.tgt, 1, i => { tg = i; if (!TG[tg].mask && remMode) { remMode = 0; segRem(); } stop(); ph = 0; safe(build); });
function segRem() { seg($('vR'), L.rem, remMode, i => { if (i === 1 && !TG[tg].mask) { remMode = 0; segRem(); $('vMsg').innerHTML = `<p class="cap">${esc(L.maskOnly)}</p>`; return; } remMode = i; stop(); ph = 0; safe(build); }); }
segRem();
$('vNo').textContent = $('vN').value;
$('vN').addEventListener('input', () => {
  const n = +$('vN').value; $('vNo').textContent = n;
  src.value = src.value.split('\n').map(l => /^\s*(input|param)\b/.test(l) ? l.replace(/\[(\d+)\]/, (m, d) => d === '1' ? m : `[${n}]`) : l).join('\n');
  stop(); ph = 0; safe(build);
});
src.addEventListener('input', () => { stop(); ph = 0; safe(build); });

/* pseudo-assembly for one elementwise kernel; mode 'S' scalar, 'V' vector, 'M' masked vector */
function gen(g, k, T, mode) {
  const vec = mode !== 'S', N = k.N, R = vec ? T.r : 'xmm', ps = vec ? 'ps' : 'ss';
  const v = s => (T.sse ? '' : 'v') + s, hoist = [], body = [];
  let reg = 0; const nr = () => `%${R}${reg++}`;
  const ptr = {}; const PR = ['%rdi', '%rsi', '%rdx', '%rcx', '%r8', '%r9'];
  k.leaves.concat([k.root]).forEach((id, i) => { if (!(id in ptr)) ptr[id] = PR[Object.keys(ptr).length] || `%r${10 + i}`; });
  const mk = mode === 'M' ? ' {%k1} {z}' : '';
  const memo = {}, uses = {};
  const nd = id => g.nodes[id];
  const ins = (arr, op, args, c) => arr.push(`    ${op.padEnd(14)}${args}${c ? '   # ' + c : ''}`);
  const constReg = (val, c) => {
    const key = 'c' + val; if (memo[key]) return memo[key];
    const r = nr();
    if (vec && T.sse) ins(hoist, 'movaps', `.LC${Object.keys(memo).length}(%rip), ${r}`, c || `{${val}, …}`);
    else if (vec) ins(hoist, v('broadcastss'), `.LC${Object.keys(memo).length}(%rip), ${r}`, c || `${val} in every lane`);
    else ins(hoist, v('movss'), `.LC${Object.keys(memo).length}(%rip), ${r}`, c || String(val));
    return (memo[key] = r);
  };
  const zero = () => { if (memo.zero) return memo.zero; const r = nr(); ins(hoist, v('xorps'), T.sse ? `${r}, ${r}` : `${r}, ${r}, ${r}`, '0'); return (memo.zero = r); };
  const own = new Set();   // registers whose value has no other reader: SSE2 may overwrite them
  const bin = (op, a, b, c) => {   // d = a op b
    if (T.sse && own.has(a)) { ins(body, op + ps, `${b}, ${a}`, c); return a; }
    const d = nr();
    if (T.sse) { ins(body, 'movaps', `${a}, ${d}`); ins(body, op + ps, `${b}, ${d}`, c); }
    else ins(body, v(op + ps), `${b}, ${a}, ${d}`, c);
    return d;
  };
  const call = (fn, a) => {
    const name = vec ? `_ZGV${{4: 'b', 8: 'd', 16: 'e'}[T.w]}N${T.w}v_${fn}f` : fn + 'f';
    if (a !== `%${R}0`) ins(body, T.sse ? 'movaps' : v('movaps'), `${a}, %${R}0`, ru ? 'аргумент в регистре 0' : 'argument in register 0');
    ins(body, 'call', name, vec ? (ru ? 'векторная версия из библиотеки (имя libmvec), если компилятору её назвали; живые регистры сохраняются вокруг вызова (не показано)' : 'a vector version from a math library (libmvec\'s name), if the compiler was told of one; live registers are saved around the call (not shown)') : (ru ? 'живые регистры сохраняются вокруг вызова (не показано)' : 'live registers are saved around the call (not shown)'));
    const d = nr(); ins(body, T.sse ? 'movaps' : v('movaps'), `%${R}0, ${d}`); return d;
  };
  function e(id) {
    const n = nd(id);
    if (memo[id]) return memo[id];
    if (n.op === 'const') return constReg(+n.value.toPrecision(6));
    if (n.op === 'input' || n.op === 'param') {
      const r = nr(), one = n.shape.reduce((a, b) => a * b, 1) === 1;
      if (one) {
        if (vec && T.sse) { ins(hoist, 'movss', `(${ptr[id]}), ${r}`, n.name); ins(hoist, 'shufps', `$0, ${r}, ${r}`, ru ? 'размножить на 4 дорожки' : 'copy to all 4 lanes'); }
        else ins(hoist, vec ? v('broadcastss') : v('movss'), `(${ptr[id]}), ${r}`, vec ? (ru ? `${n.name} во всех дорожках` : `${n.name} in every lane`) : n.name);
      } else {
        ins(body, vec ? v('movups') : v('movss'), `(${ptr[id]},%rax,4), ${r}${mk}`, vec ? `${n.name}[i … i+${T.w - 1}]` : `${n.name}[i]`);
        if (k.nodes.reduce((c, i) => c + nd(i).args.filter(a => a === id).length, 0) === 1) own.add(r);
      }
      return (memo[id] = r);
    }
    const A = n.args;
    const isMul = a => nd(a).op === 'mul' && k.set.has(a);
    if (n.op === 'add' && T.fma && (isMul(A[0]) || isMul(A[1]))) {
      const m = isMul(A[0]) ? A[0] : A[1], o = m === A[0] ? A[1] : A[0];
      const p = e(nd(m).args[0]), q = e(nd(m).args[1]), r = e(o);
      const nU = k.nodes.reduce((c, i) => c + nd(i).args.filter(a => a === o).length, 0);
      const mine = k.set.has(o) || (nd(o).op !== 'const' && nd(o).shape.reduce((x, y) => x * y, 1) !== 1 && nU === 1);
      let d = r;
      if (!mine) { d = nr(); ins(body, v('movaps'), `${r}, ${d}`); }
      ins(body, v('fmadd231' + ps), `${q}, ${p}, ${d}`, `${d.slice(1)} = ${p.slice(1)} * ${q.slice(1)} + ${d.slice(1)}`);
      return (memo[id] = d);
    }
    let d;
    switch (n.op) {
      case 'add': d = bin('add', e(A[0]), e(A[1])); break;
      case 'sub': d = bin('sub', e(A[0]), e(A[1])); break;
      case 'mul': d = bin('mul', e(A[0]), e(A[1])); break;
      case 'div': d = bin('div', e(A[0]), e(A[1])); break;
      case 'relu': d = bin('max', e(A[0]), zero(), 'max(x, 0)'); break;
      case 'neg': d = bin('xor', e(A[0]), constReg('-0.0', ru ? 'знаковый бит' : 'the sign bit')); break;
      case 'sqrt': { const a = e(A[0]); d = nr(); ins(body, v('sqrt' + ps), T.sse ? `${a}, ${d}` : `${a}, ${d}`); break; }
      case 'exp': case 'log': case 'tanh': d = call(n.op, e(A[0])); break;
      case 'sigmoid': { const a = e(A[0]); const ng = bin('xor', a, constReg('-0.0', ru ? 'знаковый бит' : 'the sign bit'), '−x'); const ex = call('exp', ng); const one = constReg(1); const s = bin('add', ex, one); d = bin('div', one, s, '1 / (1 + exp(−x))'); break; }
      case 'gelu': { const a = e(A[0]); d = call('gelu_approx_', a); break; }
      default: throw new Error(n.op);
    }
    own.add(d);
    return (memo[id] = d);
  }
  const out = e(k.root);
  ins(body, vec ? v('movups') : v('movss'), `${out}, (${ptr[k.root]},%rax,4)${mode === 'M' ? ' {%k1}' : ''}`, vec ? `${g.nodes[k.root].name || 'out'}[i … i+${T.w - 1}]` : `${g.nodes[k.root].name || 'out'}[i]`);
  return {hoist, body, regs: reg};
}
function analyse() {
  const g0 = TC.compile(src.value), g = TC.fuse(g0).g, ks = TC.kernels(g);
  if (ks.length !== 1 || ks[0].kind !== 'elementwise') throw new Error(L.needElt);
  const k = ks[0], root = g.nodes[k.root];
  if (root.shape.length !== 1) throw new Error(L.needElt);
  const N = root.shape[0], set = new Set(k.nodes);
  const leaves = [...new Set(k.nodes.flatMap(i => g.nodes[i].args).filter(a => !set.has(a) && g.nodes[a].op !== 'const'))];
  leaves.forEach(a => { const s = g.nodes[a].shape.reduce((x, y) => x * y, 1); if (s !== 1 && s !== N) throw new Error(L.needElt); });
  return {g, k: {...k, N, set, leaves}};
}
function build() {
  try { K = analyse(); $('vMsg').innerHTML = ''; }
  catch (e) { K = null; $('vMsg').innerHTML = `<div class="err">${esc(e.message)}</div>`; $('vAs').textContent = ''; $('vAv').textContent = ''; $('vK').innerHTML = ''; lanes(); return; }
  const {g, k} = K, T = TG[tg], N = k.N, w = T.w, nv = Math.floor(N / w), rem = N - nv * w, masked = remMode === 1 && T.mask;
  const S = gen(g, k, T, 'S'), V = gen(g, k, T, 'V'), M = masked ? gen(g, k, T, 'M') : null;
  K.T = T; K.nv = nv; K.rem = rem; K.masked = masked;
  const pad = (op, a, c) => `    ${op.padEnd(14)}${a}${c ? '   # ' + c : ''}`;
  const sL = [pad('xorl', '%eax, %eax', 'i = 0'), ...S.hoist, '.Lscalar:', ...S.body, pad('incq', '%rax', 'i += 1'), pad('cmpq', `$${N}, %rax`), pad('jb', '.Lscalar')];
  const vL = [pad('xorl', '%eax, %eax', 'i = 0'), ...V.hoist, `.Lvector:${nv ? '' : (ru ? '                       # 0 раз: n < ' : '                       # runs 0 times: n < ') + w}`];
  const vStart = vL.length; vL.push(...V.body, pad('addq', `$${w}, %rax`, `i += ${w}`), pad('cmpq', `$${nv * w}, %rax`, ru ? `n, округлённое вниз до кратного ${w}` : `n rounded down to a multiple of ${w}`), pad('jb', '.Lvector'));
  const vEnd = vL.length;
  let rStart = vL.length;
  if (rem && !masked) {
    const S2 = gen(g, k, T, 'S');
    vL.push(...S2.hoist.map(l => l)); rStart = vL.length;
    vL.push(`.Lremainder:${ru ? '                    # осталось ' : '                    # left over: '}${rem}`, ...S2.body, pad('incq', '%rax'), pad('cmpq', `$${N}, %rax`), pad('jb', '.Lremainder'));
  } else if (rem && masked) {
    rStart = vL.length;
    vL.push(ru ? `    # последние ${rem}: одна итерация с маской` : `    # the last ${rem}: one masked iteration`, pad('movl', `$${(2 ** rem - 1)}, %r11d`, `(1 << ${rem}) − 1`), pad('kmovw', '%r11d, %k1', ru ? 'маска дорожек' : 'lane mask'), ...M.body);
  } else vL.push(ru ? '    # остатка нет: n кратно ' + w : '    # no remainder: n is a multiple of ' + w);
  const rEnd = vL.length;
  K.lines = {sL, vL, vStart, vEnd, rStart, rEnd};
  const loopS = 3, cntS = 1 + S.hoist.length + N * (S.body.length + loopS);
  const cntV = 1 + V.hoist.length + nv * (V.body.length + 3) + (rem ? (masked ? 2 + M.body.length : gen(g, k, T, 'S').hoist.length + rem * (S.body.length + 3)) : 0);
  $('vK').innerHTML = [[nv, L.vit], [masked ? (rem ? 1 : 0) : rem, L.rit], [nf(cntS), L.insS], [nf(cntV), L.insV]].map(a => `<div><b>${a[0]}</b>${a[1]}</div>`).join('');
  $('vAvL').textContent = L.vecL(w, T.name);
  try { $('vC').textContent = TC.codegenC(g); } catch (e) { $('vC').textContent = ''; }
  showAsm(); lanes();
}
/* AT&T assembly, one line at a time: label, mnemonic, registers, immediates and the trailing comment
   take the classes the build gives recorded assembly (G.hl has no assembly mode) */
function hlAsm(l) {
  const h = l.indexOf('#'), code = h < 0 ? l : l.slice(0, h), com = h < 0 ? '' : l.slice(h);
  const m = code.match(/^(\s*)(\.\w+:|[a-z][a-z0-9]*)?([\s\S]*)$/);
  const head = m[2] ? `<span class="${m[2].endsWith(':') ? 'p' : 'k'}">${esc(m[2])}</span>` : '';
  const ops = esc(m[3]).replace(/%\w+/g, r => `<span class="v">${r}</span>`).replace(/\$-?\w+/g, n => `<span class="n">${n}</span>`);
  return m[1] + head + ops + (com ? `<span class="c">${esc(com)}</span>` : '');
}
function showAsm() {
  if (!K) return;
  const {sL, vL, vStart, vEnd, rStart, rEnd} = K.lines, p = phase();
  $('vAs').innerHTML = sL.map(hlAsm).join('\n');
  $('vAv').innerHTML = vL.map((l, i) => { const hot = (p.kind === 'V' && i >= vStart && i < vEnd) || ((p.kind === 'R' || p.kind === 'M') && i >= rStart && i < rEnd); return hot ? `<span class="hot">${hlAsm(l)}</span>` : hlAsm(l); }).join('\n');
}
function steps() { if (!K) return 0; return K.nv + (K.rem ? (K.masked ? 1 : K.rem) : 0); }
function phase() {
  if (!K || ph === 0) return {kind: '0'};
  if (ph <= K.nv) return {kind: 'V', i: ph};
  if (ph > steps()) return {kind: 'D'};
  return K.masked ? {kind: 'M'} : {kind: 'R', i: ph - K.nv};
}
function lanes() {
  const fig = $('vF'), svg = $('vG'), W = fig.clientWidth, H = fig.clientHeight;
  if (!W) return;
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  if (!K) { svg.innerHTML = ''; $('vSt').textContent = ''; return; }
  const {N} = K.k, w = K.T.w, nb = Math.ceil(N / w), p = phase();
  const gap = 10, avail = W - 4;
  let cs = Math.min(30, Math.floor(avail / w)), per, rows;
  for (; cs >= 8; cs--) { per = Math.max(1, Math.floor((avail + gap) / (w * cs + gap))); rows = Math.ceil(nb / per); if (rows * (cs + gap) + 8 <= 420) break; }
  per = Math.max(1, Math.floor((avail + gap) / (w * cs + gap))); rows = Math.ceil(nb / per);
  const want = Math.max(80, rows * (cs + gap) + 8);
  if (Math.abs(fig.clientHeight - want) > 1) { fig.style.minHeight = want + 'px'; fig.style.height = want + 'px'; }
  svg.setAttribute('viewBox', `0 0 ${W} ${want}`);   // the new height, not the one measured before the resize
  let o = '';
  for (let b = 0; b < nb; b++) {
    const bx = 2 + (b % per) * (w * cs + gap), by = 4 + Math.floor(b / per) * (cs + gap);
    const full = b < K.nv;
    for (let l = 0; l < w; l++) {
      const i = b * w + l, x = bx + l * cs;
      let fill = 'var(--s2)', txt = 'var(--ink)', dash = '';
      if (i >= N) { if (!K.masked) continue; fill = 'var(--off)'; dash = 'stroke-dasharray="3 3"'; }
      else if (full) { if (ph > b) { fill = (p.kind === 'V' && p.i === b + 1) ? 'var(--y)' : 'var(--b)'; txt = (p.kind === 'V' && p.i === b + 1) ? 'var(--ony)' : 'var(--on)'; } }
      else if (K.masked) { if (ph > K.nv) { fill = p.kind === 'M' ? 'var(--y)' : 'var(--b)'; txt = p.kind === 'M' ? 'var(--ony)' : 'var(--on)'; } }
      else { const j = i - K.nv * w + 1; if (ph - K.nv >= j) { fill = (p.kind === 'R' && p.i === j) ? 'var(--y)' : 'var(--r)'; txt = (p.kind === 'R' && p.i === j) ? 'var(--ony)' : 'var(--on)'; } }
      if (NB) {
        // an idle lane is a tile of the card's next green; a masked lane a dashed ring
        const f = fill === 'var(--s2)' ? 'var(--card)' : fill === 'var(--off)' ? 'none' : fill;
        o += `<rect x="${x + 1.5}" y="${by + 1.5}" width="${cs - 3}" height="${cs - 3}" rx="4" fill="${f}" ${dash ? 'stroke="var(--mut)" stroke-width="1" ' + dash : ''}/>`;
      } else
      o += `<rect x="${x + .5}" y="${by + .5}" width="${cs - 1}" height="${cs - 1}" fill="${fill}" stroke="var(--ln)" stroke-width="1.5" ${dash}/>`;
      // 16 lanes on a phone leave 18 px cells: two-digit indices still fit at 12 px
      if (i < N && (cs >= 22 || cs >= 18 && i < 100)) o += `<text x="${x + cs / 2}" y="${by + cs / 2 + 4}" text-anchor="middle" style="font:500 ${cs >= 22 ? 13 : 12}px var(--mono);fill:${txt}">${i}</text>`;
    }
    // one vector register: a thin rounded outline round its lanes
    o += NB ? `<rect x="${bx - 1}" y="${by - 1}" width="${w * cs + 2}" height="${cs + 2}" rx="6" fill="none" stroke="var(--edge)" stroke-width="1"/>`
      : `<rect x="${bx}" y="${by}" width="${w * cs}" height="${cs}" fill="none" stroke="var(--ln)" stroke-width="3"/>`;
  }
  svg.innerHTML = o;
  const n = steps();
  $('vSt').textContent = p.kind === '0' ? L.phase0 : p.kind === 'V' ? L.phaseV(p.i, K.nv) : p.kind === 'R' ? L.phaseR(p.i, K.rem) : p.kind === 'M' ? L.phaseM : L.phaseDone;
  void n;
}
function stop() { if (timer) { clearInterval(timer); timer = null; } $('vP').textContent = L.play; }
$('vP').textContent = L.play; $('vS').textContent = L.step;
$('vP').onclick = () => {
  if (timer) { stop(); return; }
  if (RM) { ph = steps() + 1; safe(showAsm); safe(lanes); return; }
  if (ph > steps()) ph = 0;
  $('vP').textContent = L.pause;
  timer = setInterval(() => { ph++; if (ph > steps()) stop(); safe(showAsm); safe(lanes); }, 420);
};
$('vS').onclick = () => { stop(); ph = ph > steps() ? 0 : ph + 1; safe(showAsm); safe(lanes); };
new ResizeObserver(() => safe(lanes)).observe($('vF'));
safe(build);

/* ---------- recorded numbers in prose ---------- */
safe(() => {
  const a = rec('native', 'dot'), b = rec('fastmath', 'dot');
  if (!a || !b) { ['fNat', 'fFast', 'fX'].forEach(id => { $(id).textContent = '?'; }); $('fX').closest('p').insertAdjacentHTML('beforeend', ` <span class="m">${MISSING}</span>`); return; }
  $('fNat').textContent = nf(a.ns_per_call, 0); $('fFast').textContent = nf(b.ns_per_call, 0); $('fX').textContent = nf(a.ns_per_call / b.ns_per_call, 0);
});

/* ---------- dependence distance ---------- */
let dv = 8;
seg($('dV'), ['4', '8', '16'], 1, i => { dv = [4, 8, 16][i]; safe(dep); });
$('dD').addEventListener('input', () => safe(dep));
function dep() {
  const d = +$('dD').value; $('dDo').textContent = d;
  const fig = $('dF'), svg = $('dG'), W = fig.clientWidth, H = fig.clientHeight;
  const ok = d >= dv, safeW = d >= 2 ? 2 ** Math.floor(Math.log2(d)) : 0;
  $('dCap').textContent = L.dCap(d, dv, ok, safeW);
  if (!W) return;
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  const cs = Math.min(40, (W - 8) / dv), x0 = 4, yS = 30, yD = H - cs - 64;
  let o = `<text x="${x0}" y="${yS - 8}" class="ax">${esc(L.reads)}</text><text x="${x0}" y="${yD + cs + 18}" class="ax">${esc(L.writes)}, i = i0 … i0+${dv - 1}</text>`;
  for (let l = 0; l < dv; l++) {
    const inSame = l - d >= 0, x = x0 + l * cs, col = inSame ? 'var(--r)' : 'var(--b)';
    if (NB) o += `<rect x="${x + 2}" y="${yS}" width="${cs - 4}" height="${cs - 4}" rx="4" fill="${col}"/><rect x="${x + 2}" y="${yD + 1}" width="${cs - 4}" height="${cs - 4}" rx="4" fill="var(--card)"/>`;
    else {
    o += `<rect x="${x + 1}" y="${yS}" width="${cs - 2}" height="${cs - 2}" fill="${col}" stroke="var(--ln)" stroke-width="1.5"/>`;
    o += `<rect x="${x + 1}" y="${yD}" width="${cs - 2}" height="${cs - 2}" fill="var(--s2)" stroke="var(--ln)" stroke-width="2"/>`;
    }
    // a narrow cell (16 lanes on a phone) drops the plus sign and keeps the offset at 12 px
    const big = cs >= 26, fs = big ? 13 : 12, sg = big ? '+' : '';
    if (cs >= 17) { o += `<text x="${x + cs / 2}" y="${yS + cs / 2 + 4}" text-anchor="middle" style="font:500 ${fs}px var(--mono);fill:var(--on)">${l - d >= 0 ? sg : ''}${l - d}</text><text x="${x + cs / 2}" y="${yD + cs / 2 + 4}" text-anchor="middle" style="font:500 ${fs}px var(--mono)">${sg}${l}</text>`; }
    o += `<line x1="${x + cs / 2}" y1="${yS + cs - (NB ? 4 : 0)}" x2="${x + cs / 2}" y2="${yD - 2}" stroke="${col}" stroke-width="${NB ? 1.5 : 2}"/>`;
  }
  o += NB ? `<rect x="${x0 - 1}" y="${yD - 2}" width="${dv * cs + 2}" height="${cs}" rx="7" fill="none" stroke="var(--edge)" stroke-width="1"/>`
    : `<rect x="${x0}" y="${yD - 1}" width="${dv * cs}" height="${cs}" fill="none" stroke="var(--ln)" stroke-width="3"/>`;
  svg.innerHTML = o + `<g transform="translate(${x0},${H - 24})"><rect y="-11" width="12" height="12" ${NB ? 'rx="3" ' : ''}fill="var(--b)"/><text x="16" y="0" class="ax">${esc(L.done)}</text></g><g transform="translate(${x0},${H - 4})"><rect y="-11" width="12" height="12" ${NB ? 'rx="3" ' : ''}fill="var(--r)"/><text x="16" y="0" class="ax">${esc(L.same)}</text></g>`;
}
new ResizeObserver(() => safe(dep)).observe($('dF'));
safe(dep);

/* ---------- reduction: latency model and recorded dot ---------- */
let lw = 1;
seg($('lW'), ['1', '4', '8', '16'], 0, i => { lw = [1, 4, 8, 16][i]; safe(lat); });
['lK', 'lL'].forEach(id => $(id).addEventListener('input', () => safe(lat)));
function lat() {
  const k = +$('lK').value, Lc = +$('lL').value, n = 4096; $('lKo').textContent = k; $('lLo').textContent = Lc;
  const vf = n / lw, cyc = Math.max(vf / k * Lc, vf / 2, vf * 2 / 2) + (k * lw > 1 ? Math.log2(k * lw) * Lc : 0), ns = cyc / GHZ;
  $('lCap').textContent = L.lCap(k, lw, nf(ns, 0));
  const fig = $('lF'), svg = $('lG'), W = fig.clientWidth, H = fig.clientHeight;
  if (!W) return;
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  const shown = showRec();
  $('lGate').hidden = shown;
  if (!shown && !$('lGate').innerHTML) $('lGate').innerHTML = `<span>${L.gate}</span> <button class="btn sm" type="button">${esc(t('showAnyway'))}</button>`;
  const items = [{l: L.model, v: ns, m: true}, ...BUILDS.map(b => ({l: L.recB(b), v: shown && rec(b, 'dot') ? rec(b, 'dot').ns_per_call : 0, b, hid: !shown}))];
  // the label column is as wide as the longest label, so a wider font never pushes one past the edge
  svg.innerHTML = items.map(i => `<text font-size="14">${esc(i.l)}</text>`).join('');
  const lw0 = Math.max(...[...svg.children].map(t => t.getComputedTextLength()));
  const mx = Math.max(...items.map(i => i.v)) * 1.05, lx = Math.min(lw0 + 16, W * 0.45), rh = (H - 10) / items.length, x1 = W - 64;
  let o = '';
  items.forEach((it, i) => {
    const y = 5 + i * rh, bw = Math.max(2, it.v / mx * (x1 - lx)), bh = Math.min(24, rh - 8);
    o += `<text x="${lx - 8}" y="${y + bh / 2 + 5}" text-anchor="end" font-size="14">${esc(it.l)}</text>`;
    // the model's bar is an outline with a faint fill, the recorded ones solid; both rounded
    if (it.hid) { o += `<text class="ax" x="${lx + 6}" y="${y + bh / 2 + 5}">?</text>`; return; }
    if (NB) o += it.m ? `<rect x="${lx + .75}" y="${y + .75}" width="${bw - 1.5}" height="${bh - 1.5}" rx="4" fill="color-mix(in srgb,var(--y) 22%,transparent)" stroke="var(--y)" stroke-width="1.5" stroke-dasharray="5 3"/>`
      : `<rect x="${lx}" y="${y}" width="${bw}" height="${bh}" rx="4" fill="${it.b === 'fastmath' ? 'var(--b)' : 'var(--r)'}"/>`;
    else o += it.m ? `<rect x="${lx}" y="${y}" width="${bw}" height="${bh}" fill="var(--y)" stroke="var(--ln)" stroke-width="2" stroke-dasharray="6 3"/>` : `<rect x="${lx}" y="${y}" width="${bw}" height="${bh}" fill="${it.b === 'fastmath' ? 'var(--b)' : 'var(--r)'}" stroke="var(--ln)" stroke-width="2"/>`;
    o += `<text class="ax" x="${lx + bw + 6}" y="${y + bh / 2 + 5}">${it.v ? nf(it.v, 0) + ' ' + NS : (ru ? 'нет записи' : 'no record')}</text>`;
  });
  svg.innerHTML = o;
}
$('lGate').addEventListener('click', e => { if (!e.target.closest('button')) return; peek = true; safe(lat); });
document.addEventListener('predicted', e => { if (e.detail === 'p-fast') safe(lat); });
new ResizeObserver(() => safe(lat)).observe($('lF'));
document.fonts.ready.then(() => safe(lat));
safe(lat);
safe(() => {
  const f = Math.fround, n = 4096, x = new Float32Array(n), y = new Float32Array(n);
  for (let i = 0; i < n; i++) { x[i] = f((i % 7) * 0.001); y[i] = f((i % 5) * 0.001); }
  let s = 0; for (let i = 0; i < n; i++) s = f(s + f(x[i] * y[i]));
  const p = new Float32Array(32); for (let i = 0; i < n; i++) p[i % 32] = f(p[i % 32] + f(x[i] * y[i]));
  const q = [0, 1, 2, 3].map(a => { const r = new Float32Array(8); for (let l = 0; l < 8; l++) r[l] = p[a * 8 + l]; return r; });
  const v = new Float32Array(8); for (let l = 0; l < 8; l++) v[l] = f(f(q[0][l] + q[1][l]) + f(q[2][l] + q[3][l]));
  const t = f(f(f(v[0] + v[4]) + f(v[2] + v[6])) + f(f(v[1] + v[5]) + f(v[3] + v[7])));
  $('rK').innerHTML = [[dec(s.toPrecision(9)), L.seq], [dec(t.toPrecision(9)), L.par], [dec(Math.abs(s - t).toExponential(1)), L.diff]].map(a => `<div><b style="font-size:20px">${a[0]}</b>${a[1]}</div>`).join('');
  $('rCap').innerHTML = `<span class="tag mod">${L.model}</span> ` + esc(L.rCap);
  const a = rec('sse2', 'dot'), b = rec('native', 'dot');
  if (!a || !b) { $('sseCap').textContent = MISSING; return; }
  const [s1, ...rest] = L.sse(nf(a.ns_per_element, 2), nf(b.ns_per_element, 2), nf(a.ns_per_element * GHZ, 1), nf(b.ns_per_element * GHZ, 1)).split(/(?<=scalar\.|скалярные\.) /);
  $('sseCap').innerHTML = esc(s1) + ` <span class="tag rec">${ru ? 'записано' : 'recorded'}</span> ` + esc(rest.join(' '));
});

/* ---------- recorded kernels × builds ---------- */
safe(() => {
  const el = $('bB');
  if (!KERNELS.some(k => BUILDS.some(b => rec(b, k)))) { el.innerHTML = `<p class="m">${MISSING}</p>`; return; }
  el.innerHTML = KERNELS.map(k => `<div class="lbl" style="margin-top:10px">${esc(L.kern[k])}</div><div id="bB_${k}"></div>`).join('');
  KERNELS.forEach(k => {
    const rs = BUILDS.map(b => ({b, r: rec(b, k)})).filter(x => x.r), best = Math.min(...rs.map(x => x.r.ns_per_element));
    bars($('bB_' + k), rs.map(x => ({label: x.b, value: x.r.ns_per_element, text: nf(x.r.ns_per_element, 3) + ' ' + NS, cls: x.r.ns_per_element === best ? 'lo' : ''})));
  });
  $('bCap').textContent = L.bCap;
});

/* ---------- assembly explainer ---------- */
const FILES = ['saxpy', 'saxpy_sse2', 'recurrence', 'dot_fastmath'];
const NOTES = ru ? {
  saxpy: [[3, 4, 'Если n ≤ 0, сразу на выход.'], [6, 9, 'Если n < 32, векторный цикл не выполнится ни разу: прыжок к скалярному остатку с i = 0.'], [11, 12, 'n, округлённое вниз до кратного 32: столько элементов пройдёт векторный цикл.'], [13, 13, 'Множитель a размножается на все 8 дорожек ymm1, один раз до цикла.'], [14, 18, 'Граница цикла в байтах, (n / 32) · 128, и смещение, начиная с 0.'], [19, 34, 'Векторный цикл: 4 регистра по 8 float = 32 элемента за итерацию (ширина 8, чередование 4 в замечании). Четыре FMA независимы, поэтому идут одновременно.'], [35, 36, 'Если n кратно 32, остатка нет.'], [37, 43, 'Скалярный остаток: по одному элементу, vfmadd213ss — скалярная FMA.'], [44, 46, 'vzeroupper обнуляет верхние половины ymm перед возвратом: Intel рекомендует это перед кодом SSE, чтобы избежать штрафа перехода.']],
  saxpy_sse2: [[6, 9, 'Векторный шаг здесь 8: два регистра по 4.'], [13, 14, 'В SSE2 нет broadcast: shufps $0 копирует дорожку 0 во все четыре.'], [20, 33, 'Векторный цикл: movups грузят по 4 float; FMA нет, поэтому mulps и отдельный addps.'], [36, 43, 'Скалярный остаток: mulss и addss.']],
  recurrence: [[3, 4, 'Цикл начинается с i = 1; при n < 2 делать нечего.'], [6, 6, 'x[0] загружается один раз: дальше предыдущее значение живёт в xmm1.'], [16, 35, 'Не векторизовано, только развёрнуто на 8: каждая vfmadd213ss читает xmm1, записанный предыдущей. Цепочка зависимостей длиной n, по одному элементу на задержку FMA.'], [43, 48, 'Остаток развёртки: те же скалярные шаги.']],
  dot_fastmath: [[6, 7, 'Векторный путь, если n ≥ 32.'], [21, 25, 'Четыре векторных аккумулятора обнуляются: 32 частичные суммы.'], [26, 37, 'Векторный цикл: четыре независимые цепочки FMA по 8 дорожек.'], [38, 40, 'После цикла: четыре аккумулятора складываются в один.'], [41, 46, 'Горизонтальная сумма 8 дорожек: верхняя половина к нижней, затем перестановки внутри 128 бит; в конце скаляр в xmm0.'], [49, 54, 'Скалярный остаток.']],
} : {
  saxpy: [[3, 4, 'If n ≤ 0, return at once.'], [6, 9, 'If n < 32, the vector loop would not run even once: jump to the scalar remainder with i = 0.'], [11, 12, 'n rounded down to a multiple of 32: the elements the vector loop covers.'], [13, 13, 'The factor a is broadcast to all 8 lanes of ymm1, once, before the loop.'], [14, 18, 'The loop bound in bytes, (n / 32) · 128, and the byte offset, starting at 0.'], [19, 34, 'The vector loop: 4 registers of 8 floats = 32 elements per iteration (width 8, interleave 4 in the remark). The four FMAs are independent, so they run at the same time.'], [35, 36, 'If n is a multiple of 32, there is no remainder.'], [37, 43, 'The scalar remainder: one element at a time; vfmadd213ss is a scalar FMA.'], [44, 46, 'vzeroupper clears the upper halves of the ymm registers before returning, as Intel recommends before SSE code, to avoid a transition penalty.']],
  saxpy_sse2: [[6, 9, 'The vector step here is 8: two registers of 4.'], [13, 14, 'SSE2 has no broadcast: shufps $0 copies lane 0 into all four.'], [20, 33, 'The vector loop: movups loads 4 floats; there is no FMA, so a mulps and a separate addps.'], [36, 43, 'The scalar remainder: mulss and addss.']],
  recurrence: [[3, 4, 'The loop starts at i = 1; with n < 2 there is nothing to do.'], [6, 6, 'x[0] is loaded once: from then on the previous value lives in xmm1.'], [16, 35, 'Not vectorised, only unrolled by 8: every vfmadd213ss reads the xmm1 the previous one wrote. A dependence chain n long, one element per FMA latency.'], [43, 48, 'The rest of the unrolling: the same scalar steps.']],
  dot_fastmath: [[6, 7, 'The vector path if n ≥ 32.'], [21, 25, 'Four vector accumulators are zeroed: 32 partial sums.'], [26, 37, 'The vector loop: four independent FMA chains of 8 lanes.'], [38, 40, 'After the loop the four accumulators are added into one.'], [41, 46, 'The horizontal sum of 8 lanes: the upper half onto the lower, then shuffles within 128 bits; at the end a scalar in xmm0.'], [49, 54, 'The scalar remainder.']],
};
const GLOSS = ru ? [
  [/^v?movups/, 'загрузка или сохранение вектора float без требования выравнивания'], [/^v?movss/, 'загрузка или сохранение одного float'], [/^v?movaps/, 'копия вектора между регистрами'], [/^v?movsd/, 'загрузка 8 байт: два float'],
  [/^vbroadcastss/, 'один float во все дорожки'], [/^vbroadcastf128/, '128 бит (4 float) в обе половины регистра'], [/^vfmadd\d+ss/, 'скалярная FMA: умножение и сложение одной инструкцией с одним округлением; цифры 132/213/231 говорят, какие операнды умножаются, какой прибавляется; комментарий clang выписывает формулу'], [/^vfmadd\d+ps/, 'векторная FMA по всем дорожкам; формула — в комментарии clang'],
  [/^(v)?mulps/, 'умножение векторов'], [/^(v)?addps/, 'сложение векторов'], [/^(v)?mul(ss)/, 'умножение одного float'], [/^(v)?addss/, 'сложение одного float'], [/^vxorps|^xorps/, 'исключающее ИЛИ с самим собой: идиома обнуления регистра'], [/^vpermps/, 'перестановка дорожек по вектору индексов'],
  [/^vextractf128/, 'верхние 128 бит ymm в xmm'], [/^vshufpd|^shufps/, 'перестановка дорожек по маске'], [/^vmovshdup/, 'копия нечётных дорожек в чётные'], [/^xorl|^xorq/, 'обнуление целого регистра'], [/^testl|^testq/, 'проверка на ноль или знак'], [/^cmp/, 'сравнение'], [/^j/, 'условный или безусловный переход'], [/^and/, 'побитовое И: округление вниз до кратного степени двойки'], [/^sh[lr]/, 'сдвиг: умножение или деление на степень двойки'], [/^subq\s+\$-128/, 'прибавить 128: −128 помещается в один байт, +128 — нет'], [/^add|^inc|^sub/, 'целочисленное сложение или вычитание'], [/^lea/, 'вычисление адреса'], [/^movl|^movq/, 'копирование целого'], [/^vzeroupper/, 'обнуление верхних половин ymm'], [/^ret/, 'возврат'], [/^\.L/, 'метка базового блока; «Inner Loop Header» отмечает заголовок цикла'],
] : [
  [/^v?movups/, 'loads or stores a vector of floats, no alignment required'], [/^v?movss/, 'loads or stores one float'], [/^v?movaps/, 'copies a vector between registers'], [/^v?movsd/, 'loads 8 bytes: two floats'],
  [/^vbroadcastss/, 'one float into every lane'], [/^vbroadcastf128/, '128 bits (4 floats) into both halves of a register'], [/^vfmadd\d+ss/, 'scalar FMA: multiply and add in one instruction with one rounding; the digits 132/213/231 say which operands are multiplied and which is added; clang\'s comment spells out the formula'], [/^vfmadd\d+ps/, 'vector FMA over every lane; the formula is in clang\'s comment'],
  [/^(v)?mulps/, 'vector multiply'], [/^(v)?addps/, 'vector add'], [/^(v)?mulss/, 'multiplies one float'], [/^(v)?addss/, 'adds one float'], [/^vxorps|^xorps/, 'exclusive or with itself: the idiom for zeroing a register'], [/^vpermps/, 'permutes lanes by an index vector'],
  [/^vextractf128/, 'the upper 128 bits of a ymm into an xmm'], [/^vshufpd|^shufps/, 'permutes lanes by an immediate mask'], [/^vmovshdup/, 'copies the odd lanes into the even ones'], [/^xorl|^xorq/, 'zeroes an integer register'], [/^testl|^testq/, 'tests for zero or sign'], [/^cmp/, 'compares'], [/^j/, 'a conditional or unconditional jump'], [/^and/, 'bitwise and: rounds down to a multiple of a power of two'], [/^sh[lr]/, 'a shift: multiplies or divides by a power of two'], [/^subq\s+\$-128/, 'adds 128: −128 fits in one byte, +128 does not'], [/^add|^inc|^sub/, 'integer add or subtract'], [/^lea/, 'computes an address'], [/^movl|^movq/, 'copies an integer'], [/^vzeroupper/, 'clears the upper halves of the ymm registers'], [/^ret/, 'returns'], [/^\.L/, 'a basic-block label; "Inner Loop Header" marks a loop\'s header'],
];
let exF = 0;
function exSetup() {
  document.querySelectorAll('#exL > div').forEach(div => {
    const code = div.querySelector('pre code'); if (!code || code.dataset.split) return;
    code.dataset.split = '1';
    code.innerHTML = code.innerHTML.split('\n').map((h, i) => `<span data-l="${i + 1}" role="button" tabindex="${i ? -1 : 0}">${h || ' '}</span>`).join('');
    code.setAttribute('aria-label', ru ? 'Строки листинга: стрелки вверх и вниз переходят по строкам, Enter или пробел объясняет строку' : 'Lines of the listing: the up and down arrows move between lines, Enter or Space explains one');
    const go = s => { code.querySelectorAll('span[data-l]').forEach(x => { x.tabIndex = x === s ? 0 : -1; }); s.focus(); };
    code.addEventListener('click', e => { const s = e.target.closest('span[data-l]'); if (s) { go(s); exPick(div.dataset.f, +s.dataset.l, code); } });
    code.addEventListener('keydown', e => {
      const s = e.target.closest('span[data-l]'); if (!s) return;
      if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); exPick(div.dataset.f, +s.dataset.l, code); }
      else if (e.key === 'ArrowDown' || e.key === 'ArrowUp') { const n = e.key === 'ArrowDown' ? s.nextElementSibling : s.previousElementSibling; if (n && n.dataset.l) { e.preventDefault(); go(n); } }
    });
  });
}
function exPick(f, ln, code) {
  const spans = [...code.querySelectorAll('span[data-l]')], t = spans[ln - 1].textContent.trim();
  const nt = (NOTES[f] || []).find(n => ln >= n[0] && ln <= n[1]);
  spans.forEach((s, i) => { s.classList.toggle('on', i === ln - 1); s.classList.toggle('grp', !!nt && i + 1 >= nt[0] && i + 1 <= nt[1]); });
  const mn = t.split(/\s+/)[0] || '', gl = GLOSS.find(g => g[0].test(t.startsWith('.L') ? t : mn + (t.includes('$-128') ? ' ' + t.split(/\s+/).slice(1).join(' ') : '')));
  $('exN').innerHTML = `<p><code>${esc(t)}</code></p>${gl ? `<p><b>${esc(mn)}</b>: ${esc(gl[1])}.</p>` : ''}${nt ? `<p>${esc(nt[2])}</p>` : ''}`;
}
seg($('exS'), FILES, 0, i => { exF = i; document.querySelectorAll('#exL > div').forEach(d => { d.hidden = d.dataset.f !== FILES[i]; }); $('exN').textContent = L.exPick; });
$('exN').textContent = L.exPick;
safe(exSetup);

/* ---------- SLP packing of the 4×4 tile ---------- */
let sw = 2;
// four groups need four fills; red is left out, since on this site it means slow or illegal
const FILL = NB ? ['var(--b)', 'var(--y)', 'var(--mint)', 'var(--pink)'] : ['var(--b)', 'var(--y)', 'var(--off)', 'var(--ink)'], TXT = NB ? ['var(--on)', 'var(--on)', 'var(--on)', 'var(--on)'] : ['var(--on)', 'var(--ony)', 'var(--ink)', 'var(--bg)'];
seg($('sW'), L.sw, 2, i => { sw = i; safe(slp); });
function slp() {
  const fig = $('sF'), svg = $('sG'), W = fig.clientWidth, H = fig.clientHeight;
  const grp = (i, j) => sw === 0 ? i * 4 + j : sw === 1 ? i : i >> 1;
  if (W) {
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    const cw = Math.min(150, (W - 8) / 4), ch = Math.min(52, (H - 10) / 4);
    let o = '';
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) {
      const gI = grp(i, j), c = sw === 0 ? 'var(--s2)' : FILL[gI % 4], t = sw === 0 ? 'var(--ink)' : TXT[gI % 4];
      o += NB ? `<rect x="${4 + j * cw + 2}" y="${4 + i * ch + 2}" width="${cw - 4}" height="${ch - 4}" rx="6" fill="${sw === 0 ? 'var(--card)' : c}"/>`
        : `<rect x="${4 + j * cw + 1}" y="${4 + i * ch + 1}" width="${cw - 2}" height="${ch - 2}" fill="${c}" stroke="var(--ln)" stroke-width="2"/>`;
      // 12 mono characters need about 7.9 px each at 13 px; a narrow cell takes them on two lines
      const fs = cw < 80 ? 13 : 14, x = 4 + j * cw + cw / 2, y = 4 + i * ch + ch / 2, two = 12 * fs * 0.61 > cw - 8;
      o += `<text x="${x}" y="${two ? y - 3 : y + 5}" text-anchor="middle" style="font:500 ${fs}px var(--mono);fill:${t}">${two ? `<tspan x="${x}">c${i}${j} +=</tspan><tspan x="${x}" dy="16">a${i}·b${j}</tspan>` : `c${i}${j} += a${i}·b${j}`}</text>`;
    }
    svg.innerHTML = o;
  }
  const fm = [16, 4, 2][sw], sh = ['4 + 4', '1 + 4', '1 + 2 + 2'][sw], ac = [16, 4, 2][sw];
  $('sK').innerHTML = [[fm, L.sFma], [sh, L.sShuf], [ac, L.sAcc]].map(a => `<div><b>${a[0]}</b>${a[1]}</div>`).join('');
  $('sCap').innerHTML = `<span class="tag mod">${L.model}</span> ` + esc(L.sCap[sw] + (sw ? L.sCol : ''));
}
new ResizeObserver(() => safe(slp)).observe($('sF'));
safe(slp);
safe(() => {
  $('uK').innerHTML = BUILDS.map(b => { const r = rec(b, 'ukr4x4'); return `<div><b>${r ? nf(r.gflops, 1) : '—'}</b>${b}</div>`; }).join('');
  $('uCap').innerHTML = `<span class="tag rec">${ru ? "записано" : "recorded"}</span> ` + esc(L.uCap);
});

/* ---------- type legalisation ---------- */
const GN = [1, 2, 4, 8, 16, 32, 64], GT = [{w: 4, r: 'xmm', n: 'SSE: 128'}, {w: 8, r: 'ymm', n: 'AVX2: 256'}, {w: 16, r: 'zmm', n: 'AVX-512: 512'}];
let gt = 2;
seg($('gT'), GT.map(t => t.n), 2, i => { gt = i; safe(legal); });
$('gN').addEventListener('input', () => safe(legal));
function legal() {
  const N = GN[+$('gN').value], T = GT[gt], r = Math.ceil(N / T.w);
  $('gNo').textContent = `<${N} x float>`;
  $('gK').innerHTML = [[r, L.gReg], [r, L.gIns], [`${Math.min(N, r * T.w)} / ${r * T.w}`, L.gUse]].map(a => `<div><b>${a[0]}</b>${a[1]}</div>`).join('');
  $('gCap').textContent = L.gCap(N, T.w, r);
  const fig = $('gF'), svg = $('gG'), W = fig.clientWidth;
  if (!W) return;
  const tot = r * T.w, perRow = Math.min(tot, 32), cs = Math.min(24, (W - 8) / perRow), rows = Math.ceil(tot / perRow), H = rows * (cs + 14) + 16;
  // the height is fixed before the view box, so the drawing is never scaled to a stale height
  fig.style.minHeight = H + 'px';
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  let o = '';
  for (let i = 0; i < tot; i++) {
    const x = 4 + (i % perRow) * cs, y = 6 + Math.floor(i / perRow) * (cs + 14);
    if (NB) o += `<rect x="${x + 1.5}" y="${y + 2}" width="${cs - 3}" height="${cs - 4}" rx="2" fill="${i < N ? 'var(--b)' : 'none'}" ${i < N ? '' : 'stroke="var(--mut)" stroke-width="1"'}/>`;
    else
    o += `<rect x="${x + .5}" y="${y}" width="${cs - 1}" height="${cs}" fill="${i < N ? 'var(--b)' : 'var(--off)'}" stroke="var(--mut)" stroke-width="1"/>`;   // --mut: unused lanes stay visible in the dark theme
  }
  for (let q = 0; q < r; q++) {
    const i0 = q * T.w, x = 4 + (i0 % perRow) * cs, y = 6 + Math.floor(i0 / perRow) * (cs + 14);
    o += NB ? `<rect x="${x + .5}" y="${y + .5}" width="${T.w * cs - 1}" height="${cs - 1}" rx="5" fill="none" stroke="var(--edge)" stroke-width="1"/>`
      : `<rect x="${x}" y="${y}" width="${T.w * cs}" height="${cs}" fill="none" stroke="var(--ln)" stroke-width="3"/>`;
    if (T.w * cs > 40) o += `<text class="ax" x="${x + 3}" y="${y + cs + 12}">${T.r}${q}</text>`;
  }
  svg.innerHTML = o;
}
new ResizeObserver(() => safe(legal)).observe($('gF'));
safe(legal);

/* ---------- the zoo ---------- */
safe(() => {
  $('zT').innerHTML = `<thead><tr>${L.zH.map(h => `<th>${esc(h)}</th>`).join('')}</tr></thead><tbody>${L.zRows.map(r => `<tr>${r.map((c, i) => `<td data-l="${esc(L.zH[i])}">${esc(c)}</td>`).join('')}</tr>`).join('')}</tbody>`;
  bars($('zB'), L.zB.map(([l, v], i) => ({label: esc(l), value: Math.log2(v) + 1, text: nf(v), cls: i >= 5 ? 'lo' : ''})), Math.log2(16384) + 1);
  $('zCap').textContent = L.zCap;
});
}
