/* Chapter 1: what a network asks of a computer. A transformer block on a roofline (hero), tensor
   sizes, a layer cost calculator checked against TC.cost, an adjustable roofline, the block's ops
   in a table, batch size against intensity, the few-ops picture with the toy compiler's own block,
   and a live roofline of the reader's browser with the toy compiler's kernels placed on it. */
{
const {$, esc, nf, seg, safe, lang, timeCPU, pl} = window.G, TC = window.TC;
const ru = lang === 'ru';
// the notebook design preview draws markers as outlined pills with mono numbers; the print design keeps its blocks
const NB = document.documentElement.dataset.style === 'notebook';

/* ---------- units ---------- */
const U = ru ? {fl: 'ФЛОП', b: 'Б', s: 'с', rate: 'ФЛОП/с', bw: 'Б/с'} : {fl: 'FLOP', b: 'B', s: 's', rate: 'FLOP/s', bw: 'B/s'};
const PFX = ru ? ['', 'к', 'М', 'Г', 'Т', 'П', 'Э'] : ['', 'k', 'M', 'G', 'T', 'P', 'E'];
function si(v, unit, d) {
  if (!isFinite(v)) return '—';
  if (v === 0) return '0 ' + unit;
  let k = 0; while (Math.abs(v) >= 999.5 && k < PFX.length - 1) { v /= 1000; k++; }
  return nf(v, d ?? (v < 10 ? 2 : v < 100 ? 1 : 0)) + ' ' + PFX[k] + unit;
}
// a count of elements in Russian prose takes words (тыс., млн, млрд); axis ticks keep the short prefixes
const PFXN = ['', 'тыс.', 'млн', 'млрд', 'трлн'];
function siN(v) {
  if (!ru) return si(v, '');
  let k = 0; while (Math.abs(v) >= 999.5 && k < PFXN.length - 1) { v /= 1000; k++; }
  return nf(v, v < 10 ? 2 : v < 100 ? 1 : 0) + (k ? ' ' + PFXN[k] : '');
}
// a model number's tag, at the end of the caption it qualifies
const MOD = `<span class="tag mod">${ru ? 'модель' : 'model'}</span>`;
const capM = (el, text) => { el.innerHTML = esc(text) + ' ' + MOD; };
const fF = v => si(v, U.fl), fB = v => si(v, U.b), fR = v => si(v, U.rate), fBW = v => si(v, U.bw);
function fT(s) {
  if (!isFinite(s)) return '—';
  if (s < 1e-6) return nf(s * 1e9, s < 1e-8 ? 2 : 1) + (ru ? ' нс' : ' ns');
  if (s < 1e-3) return nf(s * 1e6, s < 1e-5 ? 2 : 1) + (ru ? ' мкс' : ' µs');
  if (s < 1) return nf(s * 1e3, s < 1e-2 ? 2 : 1) + (ru ? ' мс' : ' ms');
  return nf(s, 2) + (ru ? ' с' : ' s');
}
const fI = v => v < 0.1 ? nf(v, 3) : v < 10 ? nf(v, 2) : nf(v, v < 100 ? 1 : 0);

const L = ru ? {
  modes: ['Предзаполнение (промпт)', 'Декодирование (1 токен)', 'Шаг обучения'],
  devs: ['Процессор', 'Видеокарта', 'Ваш браузер'],
  devNote: ['условный 32-ядерный серверный процессор, fp32: около 4 ТФЛОП/с и 0,3 ТБ/с', 'видеокарта для центров обработки данных поколения Hopper (H100 SXM), bf16 на матричных блоках: около 1000 ТФЛОП/с и 3,3 ТБ/с', 'ваш браузер, один поток JavaScript, измерено ниже, в разделе «Roofline вашего браузера»'],
  ops: ['Нормализация слоя', 'Проекция QKV', 'Оценки Q·Kᵀ', 'Softmax', 'P·V', 'Выходная проекция', 'Остаточное сложение', 'Нормализация слоя', 'FFN вверх', 'GELU', 'FFN вниз', 'Остаточное сложение'],
  short: ['LN', 'QKV', 'QKᵀ', 'softmax', 'PV', 'out', 'add', 'LN', 'up', 'GELU', 'down', 'add'],
  kFl: 'операций с плавающей точкой', kB: 'байт через память', kT: 'время блока', kMem: 'времени в операциях, упирающихся в память',
  kAct: 'активаций хранится для обратного прохода',
  cap: (m, n, sh, top) => `${m}: ${n} из 12 операций упираются в память и занимают ${sh} времени блока. Дольше всех выполняются ${top}.`,
  capGate: m => `${m}: какая крыша ограничивает эти операции, спрашивает <a href="#p-decode">вопрос «Предскажите»</a> выше; итог появится, когда вы на него ответите.`, decodeWait: 'Режим «Декодирование» — это случай из вопроса «Предскажите» выше, и все графики страницы показали бы ответ. Сначала ответьте на вопрос.', gateKv: 'после ответа на вопрос выше',
  axX: 'арифметическая интенсивность, ФЛОП на байт', axXs: 'ФЛОП на байт', axY: 'достижимо, ФЛОП/с', ridge: 'точка излома',
  memR: 'упор в память', cmpR: 'упор в вычисления',
  th: ['', 'операция', 'ФЛОП', 'байты', 'ФЛОП/байт', 'время', 'упор в', 'доля времени'],
  mem: 'память', cmp: 'вычисления',
  needMeasure: 'Сначала измерьте браузер в разделе «Roofline вашего браузера».',
  tsPre: ['Матрица весов 7B-модели', 'Пакет изображений', 'Кэш KV, 32 слоя, 4096 токенов', 'Активации слоя'],
  tsTypes: ['fp32', 'bf16', 'int8 / fp8'], tsEl: 'элементов', tsBy: 'байт', tsBad: 'Введите размеры через запятую, например 4096, 4096.',
  levels: [['Кэш L1 ядра процессора', 48 * 1024, '48 КиБ'], ['Разделяемая память блока на GPU (H100; на Turing 64 КиБ, больше 48 КиБ по запросу)', 227 * 1024, '227 КиБ'], ['Кэш L2 ядра процессора', 2 * 1024 * 1024, '2 МиБ'], ['Кэш L2 видеокарты (H100)', 50 * 1024 * 1024, '50 МиБ'], ['Память видеокарты (H100)', 80e9, '80 ГБ'], ['Оперативная память сервера', 1e12, '1 ТБ']],
  fits: 'помещается', nofit: 'не помещается',
  tsCap: (b, lv) => lv ? `Тензор в ${b} помещается целиком начиная с уровня «${lv}».` : `Тензор в ${b} не помещается даже в память одного сервера.`,
  layers: ['Полносвязный', 'Свёртка (im2col)', 'Внимание', 'Нормализация слоя', 'Softmax', 'Эмбеддинг'],
  p: {M: 'M (строки x)', K: 'K', N: 'N (выходы)', Nb: 'пакет N', C: 'каналы C', H: 'высота H', W: 'ширина W', Co: 'фильтры Cout', k: 'ядро k', st: 'шаг', B: 'пакет B', Ls: 'длина L', h: 'головы h', dh: 'размер головы', R: 'строки', Cn: 'столбцы', V: 'словарь V', d: 'ширина d', T: 'токенов'},
  lcFl: 'ФЛОП', lcBy: 'байт минимум', lcI: 'ФЛОП на байт',
  lcRidge: (i, c, g) => `Интенсивность ${fI(i)}: на модели процессора (точка излома ${fI(c)}) — ${i >= c ? 'упор в вычисления' : 'упор в память'}, на модели видеокарты (точка излома ${fI(g)}) — ${i >= g ? 'упор в вычисления' : 'упор в память'}.`,
  toy: (f, b, r) => `Игрушечный компилятор, по ядру на операцию: ${f}, ${b} через память (×${r} к минимуму), потому что промежуточные значения ходят через память.`,
  toyNo: 'У игрушечного компилятора нет свёрток и выборки по индексам, поэтому для этого слоя проверки нет.',
  attnFused: (b) => `Без материализации матрицы оценок (слитое внимание): ${b}.`,
  rlKv: ['точка излома, ФЛОП/байт', 'достижимо', 'доля пика', 'упор в'],
  btKv: ['токенов до точки излома процессора', 'токенов до точки излома видеокарты'],
  btCap: (d) => `Полносвязный слой d × d при d = ${d}, bf16 на видеокарте и fp32 на процессоре (s — байт на элемент). Внимание при декодировании не зависит от пакета (здесь у каждой головы запросов свои ключи и значения).`,
  btDense: 'полносвязный слой', btAttn: 'внимание при декодировании', btX: 'токенов за шаг', btY: 'ФЛОП на байт',
  foRows: ['операции', 'ФЛОП', 'время'], foCap: (n, s, a, x) => `${n} из 12 операций упираются в память. Они делают ${s} всех ФЛОП, но занимают ${a} времени. Если бы они ничего не стоили, блок ускорился бы не более чем в ${x} раза.`,
  foTh: ['вид ядер', 'ядер', 'ФЛОП', 'байты', 'время'], foKinds: {matmul: 'умножение матриц', reduce: 'редукция', elementwise: 'поэлементное'},
  foTCap: (n, m) => `${n} ${pl(n, 'ядро', 'ядра', 'ядер')}, из них ${m} — умножения матриц. Время рассчитано по модели процессора из раздела о roofline. Это fp32, потому что игрушечный компилятор считает 4 байта на элемент. Размеры игрушечные, 128 токенов и d = 256, поэтому на модели видеокарты даже умножения упёрлись бы в память.`,
  lvRun: 'Измерить этот браузер', lvRunning: 'Измеряю…',
  lvKv: ['пропускная способность памяти', 'то же из кэша', 'умножений-сложений', 'точка излома, ФЛОП/байт'],
  lvCap: (r) => `Измерено: один поток JavaScript, float32 в памяти, арифметика в float64. Ядра игрушечного компилятора (в скобках — доля от потолка roofline при их интенсивности): ${r}.`,
  lvTry: 'Нажмите «Измерить», измерение займёт пару секунд. Пунктир — модель процессора из раздела о roofline.',
  kn: ['matmul 128³', 'relu 1M', 'softmax 256×1024', 'layer norm 256×1024'],
  pfx: 'достигнуто',
} : {
  modes: ['Prefill (a prompt)', 'Decode (1 token)', 'Training step'],
  devs: ['CPU', 'GPU', 'Your browser'],
  devNote: ['an illustrative 32-core server CPU, fp32: about 4 TFLOP/s and 0.3 TB/s', 'a data-centre GPU of the Hopper generation (H100 SXM), bf16 on matrix units: about 1000 TFLOP/s and 3.3 TB/s', 'your browser, one JavaScript thread, measured below in "Your browser\'s roofline"'],
  ops: ['Layer norm', 'QKV projection', 'Scores Q·Kᵀ', 'Softmax', 'P·V', 'Output projection', 'Residual add', 'Layer norm', 'FFN up', 'GELU', 'FFN down', 'Residual add'],
  short: ['LN', 'QKV', 'QKᵀ', 'softmax', 'PV', 'out', 'add', 'LN', 'up', 'GELU', 'down', 'add'],
  kFl: 'floating-point operations', kB: 'bytes through memory', kT: 'time of one block', kMem: 'of the time in memory-bound operations',
  kAct: 'of activations kept for backward',
  cap: (m, n, sh, top) => `${m}: ${n} of 12 operations are memory-bound and take ${sh} of the block's time. The longest are ${top}.`,
  capGate: m => `${m}: which roof limits these operations is what <a href="#p-decode">the Predict</a> above asks; the count appears once you have answered it.`, decodeWait: 'Decode is the case the Predict above asks about, and every chart on this page would show the answer. Answer it first.', gateKv: 'after you answer the Predict above',
  axX: 'arithmetic intensity, FLOP per byte', axXs: 'FLOP per byte', axY: 'attainable, FLOP/s', ridge: 'ridge',
  memR: 'memory-bound', cmpR: 'compute-bound',
  th: ['', 'operation', 'FLOPs', 'bytes', 'FLOP/byte', 'time', 'bound by', 'share of time'],
  mem: 'memory', cmp: 'compute',
  needMeasure: 'Measure the browser first, in "Your browser\'s roofline".',
  tsPre: ['A weight matrix of a 7B model', 'An image batch', 'KV cache, 32 layers, 4096 tokens', 'One layer\'s activations'],
  tsTypes: ['fp32', 'bf16', 'int8 / fp8'], tsEl: 'elements', tsBy: 'bytes', tsBad: 'Type sizes separated by commas, for example 4096, 4096.',
  levels: [['CPU core L1 cache', 48 * 1024, '48 KiB'], ['GPU shared memory of one block (H100; 64 KiB on Turing, above 48 KiB on request)', 227 * 1024, '227 KiB'], ['CPU core L2 cache', 2 * 1024 * 1024, '2 MiB'], ['GPU L2 cache (H100)', 50 * 1024 * 1024, '50 MiB'], ['GPU memory (H100)', 80e9, '80 GB'], ['Server main memory', 1e12, '1 TB']],
  fits: 'fits', nofit: 'does not fit',
  tsCap: (b, lv) => lv ? `A tensor of ${b} first fits whole in the level "${lv}".` : `A tensor of ${b} does not fit even in one server's memory.`,
  layers: ['Dense', 'Conv (im2col)', 'Attention', 'Layer norm', 'Softmax', 'Embedding'],
  p: {M: 'M (rows of x)', K: 'K', N: 'N (outputs)', Nb: 'batch N', C: 'channels C', H: 'height H', W: 'width W', Co: 'filters Cout', k: 'kernel k', st: 'stride', B: 'batch B', Ls: 'length L', h: 'heads h', dh: 'head size', R: 'rows', Cn: 'columns', V: 'vocabulary V', d: 'width d', T: 'tokens'},
  lcFl: 'FLOPs', lcBy: 'bytes at least', lcI: 'FLOP per byte',
  lcRidge: (i, c, g) => `Intensity ${fI(i)}: on the CPU model (ridge ${fI(c)}) ${i >= c ? 'compute-bound' : 'memory-bound'}, on the GPU model (ridge ${fI(g)}) ${i >= g ? 'compute-bound' : 'memory-bound'}.`,
  toy: (f, b, r) => `Toy compiler, one kernel per operation: ${f}, ${b} through memory (×${r} the minimum), because intermediate values go through memory.`,
  toyNo: 'The toy compiler has no convolution and no indexed lookup, so this layer has no check.',
  attnFused: (b) => `Without materialising the score matrix (fused attention): ${b}.`,
  rlKv: ['ridge, FLOP/byte', 'attainable', 'of the peak', 'bound by'],
  btKv: ['tokens to reach the CPU ridge', 'tokens to reach the GPU ridge'],
  btCap: (d) => `A dense layer d × d with d = ${d}, bf16 on the GPU and fp32 on the CPU (s is bytes per element). Decode attention does not depend on the batch (here every query head has its own keys and values).`,
  btDense: 'dense layer', btAttn: 'decode attention', btX: 'tokens per step', btY: 'FLOP per byte',
  foRows: ['operations', 'FLOPs', 'time'], foCap: (n, s, a, x) => `${n} of 12 operations are memory-bound. They do ${s} of the FLOPs but take ${a} of the time. If they cost nothing, the block would be at most ${x} times faster.`,
  foTh: ['kind of kernel', 'kernels', 'FLOPs', 'bytes', 'time'], foKinds: {matmul: 'matrix product', reduce: 'reduction', elementwise: 'elementwise'},
  foTCap: (n, m) => `${n} kernels, ${m} of them matrix products. Times are for the CPU model of the roofline section. They are in fp32 because the toy compiler counts 4 bytes per element. The sizes are toy ones, 128 tokens and d = 256, so on the GPU model even the products would be memory-bound.`,
  lvRun: 'Measure this browser', lvRunning: 'Measuring…',
  lvKv: ['memory bandwidth', 'the same from cache', 'multiply-adds', 'ridge, FLOP/byte'],
  lvCap: (r) => `Measured: one JavaScript thread, float32 in memory, float64 arithmetic. The toy compiler's kernels (in brackets, the share of the roof at their intensity): ${r}.`,
  lvTry: 'Press Measure, which takes a couple of seconds. The dashed line is the CPU model of the roofline section.',
  kn: ['matmul 128³', 'relu 1M', 'softmax 256×1024', 'layer norm 256×1024'],
  pfx: 'reached',
};

/* ---------- devices (model parameters; the browser's is measured) ---------- */
const DEV = [{P: 4e12, BW: 3e11, s: 4}, {P: 1e15, BW: 3.3e12, s: 2}, null];
let browser = null;
const dev = i => i === 2 ? browser : DEV[i];

/* ---------- a log-log roofline ---------- */
// width of a bold 13px label, measured with the page's font
const twc = document.createElement('canvas').getContext('2d');
function tw(t) { twc.font = '700 13px ' + getComputedStyle(document.body).getPropertyValue('--sans'); return twc.measureText(t).width; }
function roof(svg, o) {
  const W = svg.clientWidth || 600, H = svg.clientHeight || 380, m = {l: 70, r: 18, t: 14, b: 44};
  const [x0, x1] = o.xr, [y0, y1] = o.yr, lg = Math.log10;
  const X = v => m.l + (lg(v) - lg(x0)) / (lg(x1) - lg(x0)) * (W - m.l - m.r);
  const Y = v => H - m.b - (lg(v) - lg(y0)) / (lg(y1) - lg(y0)) * (H - m.t - m.b);
  const cl = (v, a, b) => Math.max(a, Math.min(b, v));
  let s = '';
  for (let e = Math.ceil(lg(x0)); e <= lg(x1); e++) {
    const x = X(10 ** e);
    s += `<line x1="${x}" y1="${m.t}" x2="${x}" y2="${H - m.b}" stroke="var(--ln2)" stroke-width="1"/>`;
    if (W > 420 || e % 2 === 0) s += `<text class="ax" x="${x}" y="${H - m.b + 18}" text-anchor="middle">${e >= 3 ? '10' + '⁰¹²³⁴⁵⁶⁷⁸⁹'[e] : e >= 0 ? 10 ** e : nf(10 ** e, -e)}</text>`;
  }
  for (let e = Math.ceil(lg(y0)); e <= lg(y1); e++) {
    const y = Y(10 ** e);
    s += `<line x1="${m.l}" y1="${y}" x2="${W - m.r}" y2="${y}" stroke="var(--ln2)" stroke-width="1"/>`;
    if ((e - Math.ceil(lg(y0))) % ((H < 330 || lg(y1) - lg(y0) > 7) ? 2 : 1) === 0) s += `<text class="ax" x="${m.l - 6}" y="${y + 4}" text-anchor="end">${si(10 ** e, '', 0).trim()}</text>`;
  }
  s += `<text class="ax" x="${(m.l + W - m.r) / 2}" y="${H - 8}" text-anchor="middle">${W < 460 ? L.axXs : L.axX}</text>`;
  s += `<text class="ax" transform="translate(14 ${(m.t + H - m.b) / 2}) rotate(-90)" text-anchor="middle">${L.axY}</text>`;
  for (const r of o.roofs) {
    const ridge = r.P / r.BW, xa = x0, xb = cl(ridge, x0, x1);
    const pts = [[X(xa), Y(cl(r.BW * xa, y0, y1))], [X(xb), Y(cl(Math.min(r.P, r.BW * xb), y0, y1))], [X(x1), Y(cl(Math.min(r.P, r.BW * x1), y0, y1))]];
    s += `<polyline points="${pts.map(p => p.join(',')).join(' ')}" fill="none" stroke="${r.color || 'var(--ln)'}" stroke-width="${r.dash ? 2.5 : 4}"${r.dash ? ' stroke-dasharray="7 6"' : ''}/>`;
    if (!r.dash && ridge > x0 && ridge < x1) {
      s += `<line x1="${X(ridge)}" y1="${Y(r.P)}" x2="${X(ridge)}" y2="${H - m.b}" stroke="var(--mut)" stroke-width="1.5" stroke-dasharray="4 4"/>`;
      const rr = X(ridge) + 100 > W - m.r;
      s += `<text class="lb" x="${X(ridge) + (rr ? -6 : 6)}" y="${H - m.b - 8}" font-size="13" fill="var(--mut)"${rr ? ' text-anchor="end"' : ''}>${L.ridge} ${fI(ridge)}</text>`;
      // the two regions are always named, so the colours of the markers are labelled in the picture:
      // above the roof when there is room, else just under its flat part
      // side by side when they fit; else the second one goes low in its own region, right of the ridge,
      // where markers (which sit on or under the roof) and their labels do not reach
      const room = Y(cl(r.P, y0, y1)) - m.t, one = tw(L.memR) + tw(L.cmpR) + 24 < W - m.l - m.r;
      const ly = room > 40 ? m.t + 16 : Y(cl(r.P, y0, y1)) + 24, ly2 = one ? ly : H - m.b - 28;
      s += `<text class="lb" x="${m.l + 8}" y="${ly}" font-size="13" fill="var(--r)" font-weight="700">${L.memR}</text>`;
      s += `<text class="lb" x="${W - m.r - 8}" y="${ly2}" font-size="13" fill="var(--b)" font-weight="700" text-anchor="end">${L.cmpR}</text>`;
    }
    if (r.label) s += `<text class="lb" x="${W - m.r - 6}" y="${Y(cl(r.P, y0, y1)) - 7}" font-size="13" text-anchor="end" fill="${r.color || 'var(--ink)'}">${esc(r.label)}</text>`;
  }
  /* Markers. Operations that land on the same spot share one marker that names all of them
     ("2, 9, 11"), so a pile-up never runs off the chart; a marker that still collides with
     another is moved down, with a leader line to a dot at its true position. */
  const sz = o.big ? 24 : 20, cw = NB ? 7.8 : 8;
  const raw = (o.pts || []).map(p => ({...p, px: X(cl(p.I, x0, x1)), ry: Y(cl(p.perf, y0, y1))})).sort((a, b) => a.px - b.px || a.ry - b.ry);
  const pts = [];
  for (const p of raw) {
    const q = p.n !== undefined && pts.find(c => c.cls === p.cls && c.n !== undefined && Math.abs(c.px0 - p.px) < sz * 0.7 && Math.abs(c.ry - p.ry) < sz * 0.7);
    if (q) { q.ns.push(p.n); q.titles.push(p.title || p.txt); continue; }
    pts.push({...p, px0: p.px, ns: p.n !== undefined ? [p.n] : [], titles: [p.title || p.txt]});
  }
  pts.forEach(p => { p.n = p.ns.length ? p.ns.sort((a, b) => a - b).join(', ') : undefined; p.w = p.n !== undefined ? Math.max(NB ? sz + 8 : sz, String(p.n).length * cw + (NB ? 18 : 10)) : sz; });
  const placed = [];
  for (const p of pts) {
    let py = p.ry; const lo = H - m.b - p.w / 2;
    // keep a wide marker inside the plot
    p.px = Math.max(m.l + p.w / 2 + 2, Math.min(W - m.r - p.w / 2 - 2, p.px0));
    const hit = y => placed.some(q => Math.abs(q.px - p.px) < (q.w + p.w) / 2 + 2 && Math.abs(q.py - y) < sz + 2);
    while (hit(py) && py < lo) py += sz + 3;
    if (hit(py)) { py = p.ry; while (hit(py)) py -= sz + 3; }
    placed.push({px: p.px, py, w: p.w}); p.py = py;
    if (py !== p.ry || p.px !== p.px0) s += NB ? `<line x1="${p.px0}" y1="${p.ry}" x2="${p.px}" y2="${py}" stroke="var(--edge)" stroke-width="1"/><circle cx="${p.px0}" cy="${p.ry}" r="3.5" fill="var(--edge)"/>`
      : `<line x1="${p.px0}" y1="${p.ry}" x2="${p.px}" y2="${py}" stroke="var(--ln)" stroke-width="1.5"/><circle cx="${p.px0}" cy="${p.ry}" r="4" fill="var(--ln)"/>`;
  }
  const labs = [];
  for (const p of pts) {
    const py = p.py;
    const f = p.cls === 'b' ? 'var(--b)' : p.cls === 'y' ? 'var(--y)' : 'var(--r)', t = p.cls === 'y' ? 'var(--ony)' : 'var(--on)';
    if (NB) {
      // a pill on the card's colour, outlined and numbered in the marker's colour
      s += `<g><title>${esc(p.titles.join('\n'))}</title><rect x="${p.px - p.w / 2}" y="${py - sz / 2}" width="${p.w}" height="${sz}" rx="${sz / 2}" fill="var(--halo)" stroke="${f}" stroke-width="1.5"/>`;
      if (p.n !== undefined) s += `<text x="${p.px}" y="${py + 4.5}" text-anchor="middle" font-family="var(--mono)" font-size="13" font-weight="500" fill="${f}">${p.n}</text>`;
    } else {
      s += `<g><title>${esc(p.titles.join('\n'))}</title><rect x="${p.px - p.w / 2}" y="${py - sz / 2}" width="${p.w}" height="${sz}" fill="${f}" stroke="var(--ln)" stroke-width="2.5"/>`;
      if (p.n !== undefined) s += `<text x="${p.px}" y="${py + 5}" text-anchor="middle" font-size="13" font-weight="700" fill="${t}">${p.n}</text>`;
    }
    if (p.txt) {
      // the label goes below and to the right of its marker, where a roof (rising or flat) never runs;
      // near the right edge it goes to the left, and a label that would sit on another one moves down
      const tw0 = tw(p.txt), right = p.px + p.w / 2 + 4 + tw0 < W - m.r;
      // flipped to the left it would run into a rising roof below, so it goes above the marker instead
      let ly = right ? py + sz / 2 + 12 : py - sz / 2 - 6;
      const lx = right ? p.px + p.w / 2 - 4 : p.px - p.w / 2 + 4, x0l = right ? lx : lx - tw0;
      while (labs.some(b => b.x0 < x0l + tw0 && x0l < b.x1 && Math.abs(b.y - ly) < 15)) ly += 15;
      labs.push({x0: x0l, x1: x0l + tw0, y: ly});
      s += `<text class="lb" x="${lx}" y="${ly}" font-size="13"${right ? '' : ' text-anchor="end"'}>${esc(p.txt)}</text>`;
    }
    s += '</g>';
  }
  svg.innerHTML = s;
}

/* ---------- the transformer block model ---------- */
const S = {mode: 0, dev: 1, B: 0, L: 11, d: 4096};
const DS = [768, 2048, 4096, 8192];
function block(c) {
  const {B, L: Ls, d, mode, s} = c, dh = d <= 768 ? 64 : 128, h = d / dh;
  const dec = mode === 1, Lq = dec ? 1 : Ls, Lk = Ls, T = B * Lq, Sc = B * h * Lq * Lk;
  const ln = [7 * T * d, s * (2 * T * d + 2 * d)];
  const raw = [
    ['mem', ...ln],
    ['mm', 6 * T * d * d, s * (T * d + 3 * d * d + 3 * T * d)],
    ['mm', 2 * B * Lq * Lk * d, s * (T * d + B * Lk * d + Sc)],
    ['mem', 5 * Sc, s * 2 * Sc],
    ['mm', 2 * B * Lq * Lk * d, s * (Sc + B * Lk * d + T * d)],
    ['mm', 2 * T * d * d, s * (2 * T * d + d * d)],
    ['mem', T * d, s * 3 * T * d],
    ['mem', ...ln],
    ['mm', 8 * T * d * d, s * (T * d + 4 * d * d + 4 * T * d)],
    ['mem', 10 * 4 * T * d, s * 8 * T * d],
    ['mm', 8 * T * d * d, s * (4 * T * d + 4 * d * d + T * d)],
    ['mem', T * d, s * 3 * T * d],
  ];
  const k = mode === 2 ? 3 : 1;
  const act = mode === 2 ? s * (19 * T * d + 2 * Sc) : 0;
  return {ops: raw.map((r, i) => ({i, name: L.ops[i], sh: L.short[i], F: r[1] * k, By: r[2] * k})), act, T};
}
function evalBlock(dv) {
  const b = block({B: 2 ** S.B, L: 2 ** S.L, d: S.d, mode: S.mode, s: dv.s}), ridge = dv.P / dv.BW;
  b.ops.forEach(o => { o.I = o.F / o.By; o.t = Math.max(o.F / dv.P, o.By / dv.BW); o.cb = o.I >= ridge; o.perf = Math.min(dv.P, o.I * dv.BW); });
  b.t = b.ops.reduce((a, o) => a + o.t, 0); b.ridge = ridge;
  return b;
}

/* ---------- hero ---------- */
function hero() {
  let di = S.dev; if (di === 2 && !browser) di = 1;
  const dv = dev(di), b = evalBlock(dv);
  roof($('rfG'), {xr: [0.1, 1e5], yr: [dv.P / 1e5, dv.P * 10], roofs: [{P: dv.P, BW: dv.BW}], big: true,
    pts: b.ops.map(o => ({I: o.I, perf: o.perf, n: o.i + 1, cls: o.cb ? 'b' : 'r', title: `${o.i + 1}. ${o.name}: ${fF(o.F)}, ${fB(o.By)}, ${fI(o.I)} FLOP/B`}))});
  // a segment is numbered only when the number fits inside it at this width
  const bw = $('hBar').clientWidth || 500;
  $('hBar').innerHTML = b.ops.map(o => { const w = o.t / b.t * 100; return `<i class="${o.cb ? 'cb' : ''}" style="width:${w}%" title="${o.i + 1}. ${esc(o.name)}: ${fT(o.t)}">${w * bw / 100 >= String(o.i + 1).length * 8 + 8 ? o.i + 1 : ''}</i>`; }).join('');
  $('hLg').innerHTML = b.ops.map(o => `<span><b>${o.i + 1}</b>${esc(o.name)}</span>`).join('');
  const mem = b.ops.filter(o => !o.cb), memT = mem.reduce((a, o) => a + o.t, 0) / b.t;
  // decode is the Predict's own case (p-decode): its verdict and its memory-bound share wait for an answer
  const gq = S.mode === 1 && !G.answered('p-decode');
  const kv = [[fF(b.ops.reduce((a, o) => a + o.F, 0)), L.kFl], [fB(b.ops.reduce((a, o) => a + o.By, 0)), L.kB], [fT(b.t), L.kT], gq ? ['—', `${L.kMem} (${L.gateKv})`] : [nf(memT * 100, 0) + '%', L.kMem]];
  if (S.mode === 2) kv.splice(3, 0, [fB(b.act), L.kAct]);
  $('hKv').innerHTML = kv.map(a => `<div><b>${a[0]}</b>${a[1]}</div>`).join('');
  const top = b.ops.slice().sort((x, y) => y.t - x.t).slice(0, 2).map(o => `${o.name} (${nf(o.t / b.t * 100, 0)}%)`).join(ru ? ' и ' : ' and ');
  const dn = ' ' + (ru ? 'Устройство: ' : 'Device: ') + L.devNote[di] + '.';
  if (gq) $('hCap').innerHTML = L.capGate(esc(L.modes[S.mode])) + esc(dn);
  else $('hCap').textContent = L.cap(L.modes[S.mode], mem.length, nf(memT * 100, 0) + '%', top) + dn;
  $('hBo').textContent = 2 ** S.B; $('hLo').textContent = nf(2 ** S.L);
  blockTable(b, di); few(b);
}
/* The mode and device keys appear twice (hero and table). A pick updates both groups in place, so the
   button the reader pressed keeps keyboard focus (rebuilding them dropped focus to the page). */
const syncSeg = (el, cur) => [...el.children].forEach((c, i) => { c.classList.toggle('on', i === cur); c.setAttribute('aria-pressed', i === cur); });
/* Decode is the Predict's own case (p-decode): every chart on the page would answer it, so the mode waits for an
   answer or for "Show anyway"; the note replaces the caption until then. */
let peekDecode = false;
const modePick = i => {
  if (i === 1 && !peekDecode && !G.answered('p-decode')) {
    syncSeg($('hMode'), S.mode); syncSeg($('bkMode'), S.mode);
    $('hCap').innerHTML = `<span>${L.decodeWait}</span> <button class="btn" type="button" id="decPeek">${G.t('showAnyway')}</button>`;
    $('decPeek').onclick = () => { peekDecode = true; modePick(1); };
    return;
  }
  S.mode = i; syncSeg($('hMode'), i); syncSeg($('bkMode'), i); safe(hero);
};
seg($('hMode'), L.modes, S.mode, modePick); seg($('bkMode'), L.modes, S.mode, modePick);
const devPick = i => { if (i === 2 && !browser) { $('hCap').textContent = L.needMeasure; i = S.dev; } S.dev = i; syncSeg($('hDev'), i); syncSeg($('bkDev'), i); safe(hero); };
seg($('hDev'), L.devs, S.dev, devPick); seg($('bkDev'), L.devs, S.dev, devPick);
function renderDevs() { [$('hDev'), $('bkDev')].forEach(el => { el.children[2].disabled = !browser; }); }
renderDevs();
seg($('hD'), DS.map(String), DS.indexOf(S.d), i => { S.d = DS[i]; safe(hero); });
$('hB').addEventListener('input', e => { S.B = +e.target.value; safe(hero); });
$('hL').addEventListener('input', e => { S.L = +e.target.value; safe(hero); });
document.addEventListener('predicted', e => { if (e.detail === 'p-decode') safe(hero); });

/* ---------- predict numbers ---------- */
safe(() => { const F = 2 * 4096 * 4096, By = 2 * 4096 * 4096, tc = F / 1e15, tm = By / 3.3e12; $('pC').textContent = fT(tc); $('pM').textContent = fT(tm); const r = Math.round(tm / tc); $('pR').textContent = nf(r, 0) + (ru ? ' ' + pl(r, 'раз', 'раза', 'раз') : ''); });

/* ---------- tensors ---------- */
const TSP = [['4096, 11008', 1], ['32, 3, 224, 224', 0], ['32, 2, 4096, 4096', 1], ['16384, 4096', 1]];
let tsT = 1;
seg($('tsP'), L.tsPre, 0, i => { $('tsS').value = TSP[i][0]; tsT = TSP[i][1]; seg($('tsT'), L.tsTypes, tsT, j => { tsT = j; safe(tensors); }); safe(tensors); });
seg($('tsT'), L.tsTypes, tsT, j => { tsT = j; safe(tensors); });
$('tsS').addEventListener('input', () => safe(tensors));
function tensors() {
  const d = $('tsS').value.split(',').map(x => x.trim()).filter(Boolean).map(Number);
  if (!d.length || d.some(x => !Number.isInteger(x) || x < 1) || d.length > 6) { $('tsKv').innerHTML = ''; $('tsL').innerHTML = ''; $('tsC').textContent = L.tsBad; return; }
  const n = d.reduce((a, b) => a * b, 1), b = n * [4, 2, 1][tsT];
  $('tsKv').innerHTML = `<div><b>${fB(b)}</b>${L.tsBy}</div><div><b>${siN(n)}</b>${L.tsEl}</div>`;
  let first = null;
  $('tsL').innerHTML = L.levels.map(([nm, sz, szt]) => { const f = b <= sz; if (f && !first) first = nm; return `<div class="${f ? 'fit' : ''}"><span>${esc(nm)} · ${ru ? 'около' : 'about'} ${szt}</span><span>${f ? L.fits : L.nofit}</span></div>`; }).join('');
  capM($('tsC'), L.tsCap(fB(b), first));
}
safe(tensors);

/* ---------- layer calculator ---------- */
const LAY = [
  {p: [['M', 2048], ['K', 4096], ['N', 4096]]},
  {p: [['Nb', 32], ['C', 64], ['H', 56], ['W', 56], ['Co', 64], ['k', 3], ['st', 1]]},
  {p: [['B', 1], ['Ls', 2048], ['h', 32], ['dh', 128]]},
  {p: [['R', 2048], ['Cn', 4096]]},
  {p: [['R', 2048], ['Cn', 4096]]},
  {p: [['T', 2048], ['V', 32000], ['d', 4096]]},
];
let lk = 0, ls = 1; const lv = LAY.map(l => Object.fromEntries(l.p));
function lcParams() {
  $('lcP').innerHTML = LAY[lk].p.map(([k]) => `<div><label class="lbl" for="lc_${k}">${esc(L.p[k])}</label><input type="number" id="lc_${k}" min="1" step="1" value="${lv[lk][k]}"></div>`).join('');
  LAY[lk].p.forEach(([k]) => $('lc_' + k).addEventListener('input', e => { const v = Math.round(+e.target.value); if (v >= 1) { lv[lk][k] = v; safe(layer); } }));
}
seg($('lcK'), L.layers, 0, i => { lk = i; lcParams(); safe(layer); });
seg($('lcS'), ['4 (fp32)', '2 (bf16)', '1 (int8)'], ls, i => { ls = i; safe(layer); });
function layer() {
  const v = lv[lk], s = [4, 2, 1][ls];
  let F, E, fx, toy = null, extra = '';
  if (lk === 0) {
    const {M, K, N} = v; F = 2 * M * K * N + M * N; E = M * K + K * N + N + M * N;
    fx = ru ? `ФЛОП = 2·M·K·N + M·N (смещение)\nбайты = s·(M·K + K·N + N + M·N)` : `FLOPs = 2·M·K·N + M·N (bias)\nbytes = s·(M·K + K·N + N + M·N)`;
    toy = `input x[${M}, ${K}]\nparam W[${K}, ${N}]\nparam b[${N}]\ny = x @ W + b\noutput y`;
  } else if (lk === 1) {
    const {Nb, C, H, W, Co, k, st} = v, p = Math.floor(k / 2), Ho = Math.floor((H + 2 * p - k) / st) + 1, Wo = Math.floor((W + 2 * p - k) / st) + 1;
    const M = Nb * Ho * Wo, K = C * k * k; F = 2 * M * K * Co; E = Nb * C * H * W + Co * K + M * Co;
    fx = `${ru ? 'выход' : 'out'}: ${Nb}×${Co}×${Ho}×${Wo}, ${ru ? 'дополнение' : 'padding'} ${p}\nim2col: [N·Ho·Wo, C·k²] = [${nf(M)}, ${nf(K)}] @ [${nf(K)}, ${Co}]\n${ru ? 'ФЛОП' : 'FLOPs'} = 2·(N·Ho·Wo)·(C·k²)·Cout\n${ru ? 'байты' : 'bytes'} = s·(N·C·H·W + Cout·C·k² + N·Cout·Ho·Wo)`;
    extra = (ru ? `Если im2col-матрицу записать в память, это ещё ${fB(s * M * K)} записи и столько же чтения: в ${nf(K / C / st / st, 1)} раза больше, чем сам вход.` : `If the im2col matrix is written to memory, that is another ${fB(s * M * K)} written and read back: ${nf(K / C / st / st, 1)} times the input itself.`) + ' ';
  } else if (lk === 2) {
    const {B, Ls, h, dh} = v, d = h * dh, Sc = B * h * Ls * Ls; F = 4 * B * Ls * Ls * d + 5 * Sc; E = 4 * B * Ls * d + 4 * Sc;
    fx = ru ? `два умножения: 2 · 2·B·h·L²·dh,  softmax: 5·B·h·L²\nбайты = s·(Q, K, V, O: 4·B·L·d\n         + оценки записаны, прочитаны, записаны, прочитаны: 4·B·h·L²)` : `two products: 2 · 2·B·h·L²·dh,  softmax: 5·B·h·L²\nbytes = s·(Q, K, V, O: 4·B·L·d\n         + scores written, read, written, read: 4·B·h·L²)`;
    extra = L.attnFused(fB(s * 4 * B * Ls * d)) + ' ';
    if (h === 1 && B === 1) toy = `input q[${Ls}, ${dh}]\ninput k[${Ls}, ${dh}]\ninput v[${Ls}, ${dh}]\np = softmax(q @ k.T, axis=1)\no = p @ v\noutput o`;
    else toy = `# one head of one sequence\ninput q[${Ls}, ${dh}]\ninput k[${Ls}, ${dh}]\ninput v[${Ls}, ${dh}]\np = softmax(q @ k.T, axis=1)\no = p @ v\noutput o`;
  } else if (lk === 3) {
    const {R, Cn} = v; F = 7 * R * Cn; E = 2 * R * Cn + 2 * Cn;
    fx = ru ? `ФЛОП ≈ 7 на элемент (среднее, вычитание, квадрат, сумма,\n        нормировка, масштаб, сдвиг)\nбайты = s·(2·строки·столбцы + 2·столбцы)` : `FLOPs ≈ 7 per element (mean, subtract, square, sum,\n        normalise, scale, shift)\nbytes = s·(2·rows·cols + 2·cols)`;
    toy = `input x[${R}, ${Cn}]\nparam g[${Cn}]\nparam c[${Cn}]\nmu = mean(x, axis=1)\nd = x - mu\nv = mean(d * d, axis=1)\ny = d / sqrt(v + 0.00001) * g + c\noutput y`;
  } else if (lk === 4) {
    const {R, Cn} = v; F = 5 * R * Cn; E = 2 * R * Cn;
    fx = ru ? `ФЛОП ≈ 5 на элемент (максимум, вычитание, exp, сумма, деление)\nбайты = s·2·строки·столбцы` : `FLOPs ≈ 5 per element (max, subtract, exp, sum, divide)\nbytes = s·2·rows·cols`;
    toy = `input x[${R}, ${Cn}]\ny = softmax(x, axis=1)\noutput y`;
  } else {
    const {T, V, d} = v; F = 0; E = T * d * 2; extra = (ru ? `Таблица: ${fB(s * V * d)}, но читаются только ${nf(T)} строк.` : `The table is ${fB(s * V * d)}, but only ${nf(T)} rows of it are read.`) + ' ';
    fx = ru ? `ФЛОП = 0\nбайты = s·(T·d прочитано + T·d записано) + 4·T (индексы)` : `FLOPs = 0\nbytes = s·(T·d read + T·d written) + 4·T (indices)`;
  }
  const By = s * E + (lk === 5 ? 4 * v.T : 0), I = F / By;
  $('lcKv').innerHTML = `<div><b>${fF(F)}</b>${L.lcFl}</div><div><b>${fB(By)}</b>${L.lcBy}</div><div><b>${fI(I)}</b>${L.lcI}</div>`;
  $('lcF').textContent = fx;
  let toyTxt = L.toyNo;
  if (toy) safe(() => {
    const g = TC.unfused(TC.decompose(TC.compile(toy)).g), c = TC.cost(g), sc = s / 4;
    toyTxt = L.toy(fF(c.flops), fB(c.bytes * sc), nf(c.bytes * sc / By, 1));
  });
  capM($('lcC'), extra + L.lcRidge(I, DEV[0].P / DEV[0].BW, DEV[1].P / DEV[1].BW) + ' ' + toyTxt);
}
lcParams(); safe(layer);

/* ---------- adjustable roofline ---------- */
const rl = {P: 15, B: 12.5, I: 0};
function rlSet(i) { const d = dev(i); if (!d) { $('rlKv').innerHTML = ''; return; } rl.P = Math.log10(d.P); rl.B = Math.log10(d.BW); $('rlP').value = rl.P; $('rlB').value = rl.B; safe(rline); }
seg($('rlDev'), L.devs, 1, i => { if (i === 2 && !browser) { $('rlKv').innerHTML = `<div><b>—</b>${L.needMeasure}</div>`; return; } rlSet(i); });
rlSet(1);
['rlP', 'rlB', 'rlI'].forEach(id => $(id).addEventListener('input', e => { rl[id.slice(2)] = +e.target.value; safe(rline); }));
function rline() {
  const P = 10 ** rl.P, BW = 10 ** rl.B, I = 10 ** rl.I, at = Math.min(P, I * BW), cb = I >= P / BW;
  $('rlPo').textContent = fR(P); $('rlBo').textContent = fBW(BW); $('rlIo').textContent = fI(I);
  roof($('rlG'), {xr: [0.01, 1e4], yr: [1e7, 1e17], roofs: [{P, BW}], pts: [{I, perf: at, cls: cb ? 'b' : 'r', txt: fR(at)}]});
  $('rlKv').innerHTML = [[fI(P / BW), L.rlKv[0]], [fR(at), L.rlKv[1]], [nf(at / P * 100, at / P < 0.1 ? 1 : 0) + '%', L.rlKv[2]], [cb ? L.cmp : L.mem, L.rlKv[3]]].map(a => `<div><b>${a[0]}</b>${a[1]}</div>`).join('');
}
safe(rline);

/* ---------- the block as a table ---------- */
function blockTable(b) {
  const th = L.th;
  $('bkT').innerHTML = `<thead><tr>${th.map((h, i) => `<th${i > 1 ? ' class="n"' : ''}>${h}</th>`).join('')}</tr></thead><tbody>` + b.ops.map(o =>
    `<tr class="${o.cb ? 'cb' : 'mb'}"><td data-l="#">${o.i + 1}</td><td data-l="${th[1]}">${esc(o.name)}</td><td class="n" data-l="${th[2]}">${fF(o.F)}</td><td class="n" data-l="${th[3]}">${fB(o.By)}</td><td class="n" data-l="${th[4]}">${fI(o.I)}</td><td class="n" data-l="${th[5]}">${fT(o.t)}</td><td data-l="${th[6]}">${o.cb ? L.cmp : L.mem}</td><td class="n" data-l="${th[7]}">${nf(o.t / b.t * 100, 1)}%</td></tr>`).join('') + '</tbody>';
}

/* ---------- batch size ---------- */
let btd = 12;
$('btD').addEventListener('input', e => { btd = +e.target.value; safe(batch); });
function batch() {
  const svg = $('btG'), W = svg.clientWidth || 600, H = svg.clientHeight || 320, m = {l: 74, r: 14, t: 14, b: 44}, d = 2 ** btd;
  $('btDo').textContent = nf(d);
  const x0 = 1, x1 = 16384, y0 = 0.1, y1 = 1e4, lg = Math.log10;
  const X = v => m.l + (lg(v) - lg(x0)) / (lg(x1) - lg(x0)) * (W - m.l - m.r), Y = v => H - m.b - (lg(v) - lg(y0)) / (lg(y1) - lg(y0)) * (H - m.t - m.b);
  const Id = (T, s) => 2 * T * d * d / (s * (2 * T * d + d * d));
  let s = '';
  // the last tick ends at the edge rather than running past it
  for (let e = 0; e <= 4; e++) { const x = X(10 ** e), end = x + 26 > W; s += `<line x1="${x}" y1="${m.t}" x2="${x}" y2="${H - m.b}" stroke="var(--ln2)"/><text class="ax" x="${end ? W - 2 : x}" y="${H - m.b + 18}" text-anchor="${end ? 'end' : 'middle'}">${nf(10 ** e)}</text>`; }
  for (let e = -1; e <= 4; e++) { const y = Y(10 ** e); s += `<line x1="${m.l}" y1="${y}" x2="${W - m.r}" y2="${y}" stroke="var(--ln2)"/><text class="ax" x="${m.l - 6}" y="${y + 4}" text-anchor="end">${e >= 0 ? nf(10 ** e) : nf(0.1, 1)}</text>`; }
  s += `<text class="ax" x="${(m.l + W - m.r) / 2}" y="${H - 8}" text-anchor="middle">${L.btX}</text>`;
  s += `<text class="ax" transform="translate(14 ${(m.t + H - m.b) / 2}) rotate(-90)" text-anchor="middle">${L.btY}</text>`;
  const cross = [];
  let labs = '', legend = '';  // the ridge labels go on top of the curves, with their halo; the key is HTML under the figure
  DEV.slice(0, 2).forEach((dv, k) => {
    const r = dv.P / dv.BW, y = Y(r);
    s += `<line x1="${m.l}" y1="${y}" x2="${W - m.r}" y2="${y}" stroke="var(--mut)" stroke-width="2" stroke-dasharray="6 5"/>`;
    // the GPU ridge is named above the left end of its line, the CPU ridge below the right end: there the
    // curves are below and above them respectively; a label too long for the width takes two lines
    const t = `${L.ridge}: ${L.devs[k]} (${fI(r)})`, two = tw(t) > (W - m.l - m.r) * 0.4, ln = two ? t.split(': ') : [t];
    const lx = k ? m.l + 6 : W - m.r - 6, an = k ? '' : ' text-anchor="end"';
    labs += ln.map((u, j) => `<text class="lb" x="${lx}" y="${k ? y - 6 - (ln.length - 1 - j) * 16 : y + 18 + j * 16}" font-size="13" fill="var(--mut)"${an}>${esc(u) + (two && !j ? ':' : '')}</text>`).join('');
    let T = null; for (let t = 1; t <= 1 << 20; t++) if (Id(t, dv.s) >= r) { T = t; break; }
    cross.push(T);
  });
  [[4, 'var(--b)', 'fp32, s = 4'], [2, 'var(--ln)', 'bf16, s = 2']].forEach(([sb, col, lab], k) => {
    const pts = []; for (let i = 0; i <= 120; i++) { const T = x0 * (x1 / x0) ** (i / 120); pts.push(`${X(T)},${Y(Math.max(y0, Id(T, sb)))}`); }
    s += `<polyline points="${pts.join(' ')}" fill="none" stroke="${col}" stroke-width="4"/>`;
    legend += `<span><i style="background:${col}"></i>${L.btDense}, ${lab}</span>`;
  });
  // decode attention: a yellow line edged in ink, so that it stands out on the light paper too
  const ya = Y(2 / 2);
  s += NB ? `<line x1="${m.l}" y1="${ya}" x2="${W - m.r}" y2="${ya}" stroke="var(--y)" stroke-width="2.5"/>`
    : `<line x1="${m.l}" y1="${ya}" x2="${W - m.r}" y2="${ya}" stroke="var(--ln)" stroke-width="7"/><line x1="${m.l}" y1="${ya}" x2="${W - m.r}" y2="${ya}" stroke="var(--y)" stroke-width="4"/>`;
  legend += `<span><i style="background:var(--y)"></i>${L.btAttn}, bf16</span><span><i class="dash"></i>${L.ridge}</span>`;
  svg.innerHTML = s + labs;
  $('btK').innerHTML = legend;
  $('btKv').innerHTML = cross.map((T, k) => `<div><b>${T ? nf(T) : '> ' + nf(1 << 20)}</b>${L.btKv[k]}</div>`).join('');
  capM($('btC'), L.btCap(nf(d)));
}

/* ---------- few ops, much time ---------- */
function few(b) {
  const mem = b.ops.filter(o => !o.cb), F = b.ops.reduce((a, o) => a + o.F, 0);
  const rows = [[b.ops.map(o => [1, o.cb])], [b.ops.map(o => [o.F, o.cb])], [b.ops.map(o => [o.t, o.cb])]];
  $('foB').innerHTML = rows.map((r, k) => {
    const v = r[0], tot = v.reduce((a, x) => a + x[0], 0), mb = v.filter(x => !x[1]).reduce((a, x) => a + x[0], 0) / tot;
    return `<div><span class="lbl">${L.foRows[k]}</span><div class="stk"><i style="width:${mb * 100}%">${mb > .14 ? nf(mb * 100, 0) + '%' : ''}</i><i class="cb" style="width:${(1 - mb) * 100}%">${1 - mb > .14 ? nf((1 - mb) * 100, 0) + '%' : ''}</i></div></div>`;
  }).join('');
  const fs = mem.reduce((a, o) => a + o.F, 0) / F, ts = mem.reduce((a, o) => a + o.t, 0) / b.t;
  capM($('foC'), L.foCap(mem.length, nf(fs * 100, 1) + '%', nf(ts * 100, 1) + '%', ts > 0.999 ? '∞' : nf(1 / (1 - ts), 1)));
}
const TOYBLOCK = `input x[128, 256]
param g1[256]
param c1[256]
param Wq[256, 64]
param Wk[256, 64]
param Wv[256, 64]
param Wo[64, 256]
param g2[256]
param c2[256]
param W1[256, 1024]
param W2[1024, 256]
m1 = mean(x, axis=1)
d1 = x - m1
n1 = d1 / sqrt(mean(d1 * d1, axis=1) + 0.00001) * g1 + c1
p = softmax((n1 @ Wq) @ (n1 @ Wk).T * 0.125, axis=1)
h = x + (p @ (n1 @ Wv)) @ Wo
m2 = mean(h, axis=1)
d2 = h - m2
n2 = d2 / sqrt(mean(d2 * d2, axis=1) + 0.00001) * g2 + c2
y = h + gelu(n2 @ W1) @ W2
output y`;
function toyFew() {
  const g = TC.unfused(TC.decompose(TC.compile(TOYBLOCK)).g), c = TC.cost(g), dv = DEV[0];
  const by = {}; let tt = 0;
  c.per.forEach(k => { const t = Math.max(k.flops / dv.P, k.bytes / dv.BW); tt += t; const o = by[k.kind] = by[k.kind] || {n: 0, f: 0, b: 0, t: 0}; o.n++; o.f += k.flops; o.b += k.bytes; o.t += t; });
  const th = L.foTh;
  $('foT').innerHTML = `<thead><tr>${th.map((h, i) => `<th${i ? ' class="n"' : ''}>${h}</th>`).join('')}</tr></thead><tbody>` + ['matmul', 'reduce', 'elementwise'].filter(k => by[k]).map(k => {
    const o = by[k]; return `<tr><td>${L.foKinds[k]}</td><td class="n">${o.n}</td><td class="n">${nf(o.f / c.flops * 100, 1)}%</td><td class="n">${nf(o.b / c.bytes * 100, 1)}%</td><td class="n">${nf(o.t / tt * 100, 1)}%</td></tr>`;
  }).join('') + '</tbody>';
  $('foTC').textContent = L.foTCap(c.kernels, by.matmul ? by.matmul.n : 0);
}
safe(toyFew);

/* ---------- live: this browser's roofline ---------- */
let sink = 0, live = null;
function lvDraw() {
  const P = browser ? browser.P : DEV[0].P / 1000, BW = browser ? browser.BW : DEV[0].BW / 30;
  const roofs = [{P: DEV[0].P, BW: DEV[0].BW, dash: true, color: 'var(--mut)', label: L.devs[0] + (ru ? ', модель' : ', model')}];
  if (browser) roofs.push({P, BW, label: L.devs[2]});
  // the kernels are numbered markers, named in the caption: four names beside four close points would collide
  roof($('lvG'), {xr: [0.01, 1e3], yr: [1e7, 1e14], roofs, pts: (live || []).map((p, i) => ({I: p.I, perf: p.perf, cls: 'y', n: i + 1, title: `${i + 1}. ${p.name}: ${fR(p.perf)}`}))});
}
$('lvR').textContent = L.lvRun; $('lvC').textContent = L.lvTry;
$('lvR').onclick = () => {
  G.busy($('lvR'), true); $('lvR').textContent = L.lvRunning;
  setTimeout(() => safe(() => {
    const sum = a => { let s0 = 0, s1 = 0, s2 = 0, s3 = 0; for (let i = 0; i < a.length; i += 4) { s0 += a[i]; s1 += a[i + 1]; s2 += a[i + 2]; s3 += a[i + 3]; } return s0 + s1 + s2 + s3; };
    const big = new Float32Array(1 << 24).fill(1), small = new Float32Array(1 << 13).fill(1);
    const tb = timeCPU(() => { sink += sum(big); }), ts = timeCPU(() => { sink += sum(small); });
    const N = 1 << 20;
    const fma = () => { let a = 1, b = 1.1, c = 1.2, d = 1.3, e = 1.4, f = 1.5, g = 1.6, h = 1.7; const m = 0.9999999, k = 1e-7; for (let i = 0; i < N; i++) { a = a * m + k; b = b * m + k; c = c * m + k; d = d * m + k; e = e * m + k; f = f * m + k; g = g * m + k; h = h * m + k; } return a + b + c + d + e + f + g + h; };
    const tf = timeCPU(() => { sink += fma(); });
    browser = {P: 16 * N / tf, BW: 4 * big.length / tb, s: 4, BWc: 4 * small.length / ts};
    const progs = [
      `input a[128, 128]\ninput b[128, 128]\ny = a @ b\noutput y`,
      `input x[1024, 1024]\ny = relu(x)\noutput y`,
      `input x[256, 1024]\ny = softmax(x, axis=1)\noutput y`,
      `input x[256, 1024]\nparam g[1024]\nparam c[1024]\nmu = mean(x, axis=1)\nd = x - mu\nv = mean(d * d, axis=1)\ny = d / sqrt(v + 0.00001) * g + c\noutput y`];
    live = progs.map((p, i) => {
      const g = TC.unfused(TC.decompose(TC.compile(p)).g), c = TC.cost(g), inp = TC.sample(g, 5), {fn} = TC.compileJS(g);
      const args = g.nodes.filter(n => n.op === 'input' || n.op === 'param').map(n => inp[n.name]);
      const t = timeCPU(() => { const r = fn(...args); sink += r[Object.keys(r)[0]][0]; });
      return {name: L.kn[i], I: c.flops / c.bytes, perf: c.flops / t};
    });
    $('lvKv').innerHTML = [[fBW(browser.BW), L.lvKv[0]], [fBW(browser.BWc), L.lvKv[1]], [fR(browser.P), L.lvKv[2]], [fI(browser.P / browser.BW), L.lvKv[3]]].map(a => `<div><b>${a[0]}</b>${a[1]}</div>`).join('');
    $('lvC').textContent = L.lvCap(live.map((p, i) => `${i + 1}. ${p.name} ${L.pfx} ${fR(p.perf)} (${nf(p.perf / Math.min(browser.P, p.I * browser.BW) * 100, 0)}%)`).join('; '));
    lvDraw(); renderDevs();
    G.busy($('lvR'), false); $('lvR').textContent = L.lvRun;
  }), 40);
};

const ro = new ResizeObserver(() => { safe(hero); safe(rline); safe(batch); safe(lvDraw); });
['rfF', 'rlF', 'btF', 'lvF'].forEach(id => ro.observe($(id)));
safe(hero); safe(batch); safe(lvDraw);
}
