/* Chapter 18: serving language models. The hero is a model of the memory of a decoder with chapter 1's shapes:
   weights and KV cache against the card's memory. Then the recorded runs of programs/gpu/serving.py and turing.py
   (runs/2026-12-20-nn): decode with and without a cache, the cache against its formula, batched decode steps, the
   fragmentation model and a picture of pages and block tables, the decode-attention kernel on contiguous and paged
   caches (rows with at least 512 MiB of K and V), a bytes-and-FLOPs model of an int4 weight-only product with the
   recorded cuBLAS and dequantise-first arms, a model of static and continuous batching beside the recorded
   schedules, and what runs on sm_75. Every recorded number is read from window.REC. */
{
const {$, esc, nf, seg, safe, lang, rec, bars} = window.G, G = window.G;
const ru = lang === 'ru';
const TR = ru ? 'записано' : 'recorded', TM = ru ? 'модель' : 'model';
const MiB = 2 ** 20;
// chapter 1's shapes (and the recorded model's): d_model, query heads, head size, d_ff of the gated MLP; fp16
const D = 4096, H = 32, HD = 128, FF = 11008, E = 2;
const CARD = 10821;   // MiB free on the RTX 2080 Ti in the run's nvidia-smi listing (11264 in total, 443 reserved)
const BW = 616e9, PEAK = 54e12;   // the card's specified bandwidth, and about 54 TFLOP/s fp16 with fp32 accumulation (as in chapter 14)
const L = ru ? {
  kv: ['КиБ кэша на токен', 'МиБ кэша на пакет', 'МиБ весов', 'последовательностей такой длины поместится'],
  hC: (w, c, f) => `Веса ${w} МиБ, кэш ${c} МиБ из ${nf(CARD)} МиБ свободной памяти карты (11 264 МиБ всего, 443 зарезервировано). ${f}`,
  fits: 'Помещается.', over: o => `Не помещается: на ${o} МиБ больше, чем есть на карте.`,
  axT: 'время шага, мс (лог.)', axS: 'токенов в кэше', axB: 'размер пакета', axTok: 'токенов в секунду',
  bSel: ['время шага', 'токенов в секунду'],
  kT: ['способ', 'пакет', 'токенов', 'по формуле, МиБ', 'занято, МиБ', 'занято / формула', 'пик, МиБ', 'источник'],
  lay: {preallocated: 'выделен сразу', concatenated: 'torch.cat по токену', paged16: 'страницы по 16'},
  src: {preallocated: 'распределитель', concatenated: 'распределитель', paged16: 'таблицы блоков'},
  frag: {reserve_max_len: 'резерв на макс. длину', paged16: 'страницы по 16', paged32: 'страницы по 32', paged64: 'страницы по 64'},
  layout: {contiguous: 'сплошной кэш', paged16: 'страницы по 16', paged64: 'страницы по 64', sdpa_repeat: 'SDPA с повтором голов'},
  cfg: (k, b, s) => `${k} ${G.pl(k, 'голова', 'головы', 'голов')} KV, пакет ${b}, ${nf(s)} ${G.pl(s, 'токен', 'токена', 'токенов')}`,
  aCap: d => ` Прогон ${d}. Ядро внимания одного шага декодирования, 32 головы запросов по 128, fp16; время и эффективная пропускная способность для K и V.`,
  skip: 'пропущено',
  iK: ['МиБ fp16', 'МиБ int4', 'ГФЛОП', 'ФЛОП на байт, fp16', 'ФЛОП на байт, int4'],
  iC: m => `Вес 4096 × 11008. Время по модели: максимум из байт на ${nf(BW / 1e9)} ГБ/с и ФЛОП на ${nf(PEAK / 1e12)} ТФЛОП/с. Распаковку модель не учитывает. M = ${m}.`,
  iT: ['форма K × N', 'cuBLAS fp16 при M = 1, мкс', 'ГБ/с', '«деквантовать, затем умножить» / cuBLAS при M ≤ 16'],
  tl: ['статическое', 'непрерывное'], tlC: (m, s, ss) => `Восемь запросов, четыре слота: ${s} шагов, ${ss} шагов слотов (${m}).`,
  tT: ['проба', 'результат', 'мкс', 'fp16, мкс'], tD: ['вход tl.dot', 'результат', 'mma', 'fma'],
  noRec: 'Записи в этой сборке нет.',
} : {
  kv: ['KiB of cache per token', 'MiB of cache for the batch', 'MiB of weights', 'sequences of this length fit'],
  hC: (w, c, f) => `Weights ${w} MiB, cache ${c} MiB of the card's ${nf(CARD)} MiB of free memory (11,264 MiB in all, 443 reserved). ${f}`,
  fits: 'It fits.', over: o => `It does not fit: ${o} MiB more than the card has.`,
  axT: 'step time, ms (log)', axS: 'cached tokens', axB: 'batch size', axTok: 'tokens per second',
  bSel: ['step time', 'tokens per second'],
  kT: ['layout', 'batch', 'tokens', 'formula, MiB', 'allocated, MiB', 'allocated / formula', 'peak, MiB', 'source'],
  lay: {preallocated: 'allocated at once', concatenated: 'torch.cat per token', paged16: 'pages of 16'},
  src: {preallocated: 'allocator', concatenated: 'allocator', paged16: 'block tables'},
  frag: {reserve_max_len: 'reserve the maximum', paged16: 'pages of 16', paged32: 'pages of 32', paged64: 'pages of 64'},
  layout: {contiguous: 'contiguous cache', paged16: 'pages of 16', paged64: 'pages of 64', sdpa_repeat: 'SDPA, heads repeated'},
  cfg: (k, b, s) => `${k} KV heads, batch ${b}, ${nf(s)} tokens`,
  aCap: d => ` Run of ${d}. The attention of one decode step, 32 query heads of 128, fp16; time and effective K/V bandwidth.`,
  skip: 'skipped',
  iK: ['MiB, fp16', 'MiB, int4', 'GFLOP', 'FLOP per byte, fp16', 'FLOP per byte, int4'],
  iC: m => `A 4096 × 11008 weight. Model time: the larger of the bytes at ${nf(BW / 1e9)} GB/s and the FLOPs at ${nf(PEAK / 1e12)} TFLOP/s. The model leaves out the unpacking. M = ${m}.`,
  iT: ['shape K × N', 'cuBLAS fp16 at M = 1, µs', 'GB/s', 'dequantise-then-multiply / cuBLAS at M ≤ 16'],
  tl: ['static', 'continuous'], tlC: (m, s, ss) => `Eight requests, four slots: ${s} steps, ${ss} slot-steps (${m}).`,
  tT: ['probe', 'result', 'µs', 'fp16, µs'], tD: ['tl.dot input', 'result', 'mma', 'fma'],
  noRec: 'This build has no such record.',
};
const set = (id, v) => { const el = $(id); if (el) el.textContent = v; };
const svgW = el => Math.max(200, el.clientWidth);
const tag = (k, t) => `<span class="tag ${k}">${t}</span>`;
const thead = h => `<thead><tr>${h.map(x => `<th>${x}</th>`).join('')}</tr></thead>`;
const td = (h, i, v) => `<td data-l="${h[i]}">${v}</td>`;

/* ---------- model: weights and cache ---------- */
const weightMiB = (layers, kvh) => layers * (D * H * HD + 2 * D * kvh * HD + H * HD * D + 3 * D * FF + 2 * D) * E / MiB;
const kvPerTok = (layers, kvh) => 2 * layers * kvh * HD * E;
const S = {L: 0, K: 0};
const LAY = [4, 32], KVH = [8, 32];
function hero() {
  const T = 2 ** +$('hT').value, B = 2 ** +$('hB').value, layers = LAY[S.L], kvh = KVH[S.K];
  set('hTo', nf(T)); set('hBo', nf(B));
  $('hT').setAttribute('aria-valuetext', `${nf(T)} ${ru ? 'токенов' : 'tokens'}`); $('hB').setAttribute('aria-valuetext', `${nf(B)} ${ru ? G.pl(B, 'последовательность', 'последовательности', 'последовательностей') : B === 1 ? 'sequence' : 'sequences'}`);
  const w = weightMiB(layers, kvh), per = kvPerTok(layers, kvh), c = per * T * B / MiB, free = CARD - w;
  const fit = Math.max(0, Math.floor(free * MiB / (per * T)));
  $('hK').innerHTML = [[nf(per / 1024), L.kv[0]], [nf(c, c < 10 ? 1 : 0), L.kv[1]], [nf(w), L.kv[2]], [nf(fit), L.kv[3]]].map(x => `<div><b>${x[0]}</b>${x[1]}</div>`).join('');
  $('hC').innerHTML = tag('mod', TM) + ' ' + esc(L.hC(nf(w), nf(c, c < 10 ? 1 : 0), w + c <= CARD ? L.fits : L.over(nf(w + c - CARD))));
  const svg = $('hG'), W0 = svgW(svg.parentElement), Hh = 210, x0 = 10, x1 = W0 - 10, mx = Math.max(CARD, w + c);
  const X = v => x0 + v / mx * (x1 - x0);
  let o = `<rect x="${x0}" y="60" width="${X(CARD) - x0}" height="70" fill="var(--off)" rx="6"/>`;
  o += `<rect x="${x0}" y="60" width="${X(w) - x0}" height="70" fill="var(--b)" rx="6"/>`;
  o += `<rect x="${X(w)}" y="60" width="${Math.max(1.5, X(w + c) - X(w))}" height="70" fill="var(--y)"/>`;
  o += `<line x1="${X(CARD)}" x2="${X(CARD)}" y1="40" y2="150" stroke="var(--ink)" stroke-width="2" stroke-dasharray="5 4"/>`;
  o += `<text class="lb" x="${Math.min(X(CARD) - 4, x1)}" y="34" text-anchor="end" font-size="13" fill="var(--ink)">${ru ? 'свободная память' : 'free memory'}, ${nf(CARD)} ${ru ? 'МиБ' : 'MiB'}</text>`;
  o += `<text class="lb" x="${x0 + 6}" y="172" font-size="13" fill="var(--ink)">${ru ? 'веса' : 'weights'} ${nf(w)}</text>`;
  o += `<text class="lb" x="${x1}" y="192" text-anchor="end" font-size="13" fill="var(--ink)">${ru ? 'кэш KV' : 'KV cache'} ${nf(c, c < 10 ? 1 : 0)}</text>`;
  svg.setAttribute('viewBox', `0 0 ${W0} ${Hh}`); svg.style.height = Hh + 'px';
  svg.innerHTML = o;
}
function heroInit() {
  seg($('hL'), LAY.map(String), S.L, i => { S.L = i; hero(); });
  seg($('hH'), KVH.map(String), S.K, i => { S.K = i; hero(); });
  ['hT', 'hB'].forEach(id => $(id).addEventListener('input', () => safe(hero)));
  hero();
  new ResizeObserver(() => safe(hero)).observe($('hF'));
}

/* ---------- a small log-log line chart ---------- */
function lines(svg, series, xs, opt) {
  const W0 = svgW(svg.parentElement), Hh = 300, pt = 28, pb = 44;
  const v = series.flatMap(s => s.pts.map(p => p[1])), lo = Math.log10(Math.min(...v)) - .12, hi = Math.log10(Math.max(...v)) + .12;
  const ticks = []; for (let e = Math.ceil(lo * 2) / 2; e <= hi; e += .5) ticks.push(10 ** e);
  const fmt = t => nf(t, t < 10 ? 1 : 0), pl = 14 + Math.max(...ticks.map(t => fmt(t).length)) * 7.9, pr = 16;
  const X = x => pl + 10 + Math.log2(x / xs[0]) / Math.log2(xs[xs.length - 1] / xs[0]) * (W0 - pl - pr - 20);
  const Y = y => pt + (hi - Math.log10(y)) / (hi - lo) * (Hh - pt - pb);
  let o = `<text class="ax" x="4" y="16">${opt.yl}</text>`;
  ticks.forEach(t => { o += `<line x1="${pl}" x2="${W0 - pr}" y1="${Y(t)}" y2="${Y(t)}" stroke="var(--ln2)"/><text class="ax" x="${pl - 6}" y="${Y(t) + 4}" text-anchor="end">${fmt(t)}</text>`; });
  xs.forEach((x, i) => { if (W0 > 420 || i % 2 === 0 || i === xs.length - 1) o += `<text class="ax" x="${X(x)}" y="${Hh - pb + 18}" text-anchor="middle">${nf(x)}</text>`; });
  o += `<text class="ax" x="${(pl + W0 - pr) / 2}" y="${Hh - 4}" text-anchor="middle">${opt.xl}</text>`;
  series.forEach(s => {
    o += `<path d="${s.pts.map((p, i) => (i ? 'L' : 'M') + X(p[0]) + ',' + Y(p[1])).join('')}" fill="none" stroke="${s.c}" stroke-width="3"/>`;
    s.pts.forEach(p => { o += `<circle cx="${X(p[0])}" cy="${Y(p[1])}" r="4.5" fill="${s.c}" stroke="var(--ln)" stroke-width="1"><title>${nf(p[0])}: ${nf(p[1], 2)}</title></circle>`; });
  });
  svg.setAttribute('viewBox', `0 0 ${W0} ${Hh}`); svg.style.height = Hh + 'px';
  svg.innerHTML = o;
}

/* ---------- recorded: decode with and without the cache ---------- */
function decode() {
  const r = rec('gpu_serving', 'decode');
  if (!r) { set('dCap', L.noRec); return; }
  const a = r[0], b = r[r.length - 1], date = window.REC.gpu_serving.date;
  set('pC', nf((b.cache_ms / a.cache_ms - 1) * 100, 1));
  set('dC0', nf(a.cache_ms, 2)); set('dC1', nf(b.cache_ms, 2)); set('dN0', nf(a.nocache_ms, 2)); set('dN1', nf(b.nocache_ms, 1));
  set('dS0', nf(a.speedup, 2)); set('dS1', nf(b.speedup, 1)); set('dP', nf(b.prefill_tok_per_s, 0));
  const dts = r.map(x => x.decode_tok_per_s);
  set('dD0', nf(Math.min(...dts), 0)); set('dD1', nf(Math.max(...dts), 0)); set('dPr', nf(b.prefill_tok_per_s / b.decode_tok_per_s, 0));
  set('dE', Math.max(...r.map(x => Math.max(x.attn_max_rel_diff, x.hidden_max_rel_diff))).toFixed(4).replace('.', ru ? ',' : '.'));
  const draw = () => lines($('dG'), [{c: 'var(--r)', pts: r.map(x => [x.seq, x.nocache_ms])}, {c: 'var(--b)', pts: r.map(x => [x.seq, x.cache_ms])}], r.map(x => x.seq), {yl: L.axT, xl: L.axS});
  draw(); new ResizeObserver(() => safe(draw)).observe($('dF'));
  $('dCap').innerHTML = tag('rec', TR) + ' ' + esc(ru ? `Пакет 1, медиана по событиям CUDA; прогон ${date}.` : `Batch 1, median of CUDA-event samples; run of ${date}.`);
  // latency: the time to the first token is the prefill of the prompt; the time per output token is one decode step
  const h = ru ? ['промпт, токенов', 'до первого токена, мс', 'на следующий токен, мс', 'токенов в секунду на пользователя'] : ['prompt, tokens', 'first token, ms', 'each next token, ms', 'tokens per second per user'];
  if ($('ltT')) $('ltT').innerHTML = thead(h) + '<tbody>' + r.map(x => `<tr>${td(h, 0, nf(x.seq))}${td(h, 1, nf(x.prefill_ms, 1))}${td(h, 2, nf(x.cache_ms, 2))}${td(h, 3, nf(1000 / x.cache_ms, 0))}</tr>`).join('') + '</tbody>';
  if ($('ltC')) $('ltC').innerHTML = tag('rec', TR) + ' ' + esc(ru ? `Вычислено из таблицы decode прогона ${date}: prefill_ms и cache_ms, пакет 1.` : `Computed from the decode table of the run of ${date}: prefill_ms and cache_ms, batch 1.`);
  const ka = rec('gpu_kt_attention', 'attention'), kr = (q, sq) => (ka || []).find(x => x.layout === 'contiguous' && x.kv_heads === 8 && x.batch === 1 && x.seq === sq);
  if (kr(0, 4096) && kr(0, 1024)) { set('pA', nf(kr(0, 4096).graph_us_med, 0)); set('pA0', nf(kr(0, 1024).graph_us_med, 0)); }
}

/* ---------- recorded: the cache against its formula ---------- */
function kvmem() {
  const r = rec('gpu_serving', 'kv_memory');
  if (!r) { set('kCap', L.noRec); return; }
  const h = L.kT;
  $('kT').innerHTML = thead(h) + '<tbody>' + r.map(x => `<tr>${td(h, 0, esc(L.lay[x.layout] || x.layout))}${td(h, 1, x.batch)}${td(h, 2, nf(x.tokens))}${td(h, 3, nf(x.model_mib, 0))}${td(h, 4, nf(x.allocated_mib, 2))}${td(h, 5, nf(x.allocated_over_model, 4))}${td(h, 6, typeof x.peak_mib === 'number' && x.layout !== 'paged16' ? nf(x.peak_mib, 2) : '—')}${td(h, 7, L.src[x.layout])}</tr>`).join('') + '</tbody>';
  const P = r.filter(x => x.layout === 'preallocated'), C = r.filter(x => x.layout === 'concatenated');
  const rng = (a, d) => { const lo = nf(Math.min(...a), d), hi = nf(Math.max(...a), d); return lo === hi ? lo : `${lo}–${hi}`; };
  set('kP', rng(P.map(x => x.allocated_over_model), 4)); set('kC', rng(C.map(x => x.allocated_over_model), 4));
  set('kCp', rng(C.map(x => x.peak_mib / x.model_mib), 2));
  $('kCap').innerHTML = tag('rec', TR) + ' ' + esc(ru ? `Прогон ${window.REC.gpu_serving.date}. Для страниц «занято» посчитано по таблицам блоков, а не взято у распределителя.` : `Run of ${window.REC.gpu_serving.date}. For pages, "allocated" is computed from the block tables, not read from the allocator.`);
}

/* ---------- recorded: batched decode steps ---------- */
let bView = 0;
function batch() {
  const r = rec('gpu_serving', 'decode_batch');
  if (!r) { set('bCap', L.noRec); return; }
  const a = r[0], b = r[r.length - 1];
  set('pB', nf(b.step_ms / a.step_ms, 2)); set('bS0', nf(a.step_ms, 2)); set('bS1', nf(b.step_ms, 2));
  set('bT0', nf(a.tok_per_s, 0)); set('bT1', nf(b.tok_per_s, 0)); set('bTr', nf(b.tok_per_s / a.tok_per_s, 1));
  set('bG0', nf(Math.min(...r.map(x => x.gb_per_s)), 0)); set('bG1', nf(Math.max(...r.map(x => x.gb_per_s)), 0));
  const draw = () => lines($('bG'), [{c: 'var(--b)', pts: r.map(x => [x.batch, bView ? x.tok_per_s : x.step_ms])}], r.map(x => x.batch), {yl: bView ? L.axTok + (ru ? ' (лог.)' : ' (log)') : L.axT, xl: L.axB});
  seg($('bSel'), L.bSel, bView, i => { bView = i; draw(); });
  draw(); new ResizeObserver(() => safe(draw)).observe($('bF'));
  $('bCap').innerHTML = tag('rec', TR) + ' ' + esc(ru ? `1024 токена в кэше каждой последовательности; прогон ${window.REC.gpu_serving.date}.` : `1024 cached tokens per sequence; run of ${window.REC.gpu_serving.date}.`);
}

/* ---------- model: pages and block tables; recorded fragmentation model ---------- */
function pages() {
  const svg = $('pgG'); if (!svg) return;
  const W0 = svgW(svg.parentElement), cols = 8, rows = 3, n = cols * rows, page = 16;
  const seqs = [{n: 'A', len: 37, c: 'var(--b)'}, {n: 'B', len: 70, c: 'var(--y)'}, {n: 'C', len: 21, c: 'var(--r)'}];
  // pages handed out in a fixed scattered order, as a pool that has served other requests would hand them out
  const order = [5, 17, 2, 11, 20, 8, 14, 0, 22, 9, 3, 16, 6, 19];
  let k = 0;
  seqs.forEach(s => { s.pages = Array.from({length: Math.ceil(s.len / page)}, () => order[k++]); });
  const owner = {}; seqs.forEach(s => s.pages.forEach((p, i) => { owner[p] = {s, i, fill: Math.min(page, s.len - i * page)}; }));
  const side = W0 >= 520, gw = side ? Math.min(W0 * 0.58, 380) : W0, cw = gw / cols, ch = 42, y0 = 26;
  let o = `<text class="ax" x="0" y="16">${ru ? 'пул страниц по 16 токенов' : 'pool of 16-token pages'}</text>`;
  for (let p = 0; p < n; p++) {
    const x = (p % cols) * cw, y = y0 + Math.floor(p / cols) * (ch + 6), w = owner[p];
    o += `<rect x="${x + 2}" y="${y}" width="${cw - 4}" height="${ch}" rx="5" fill="none" stroke="var(--ln2)"/>`;
    if (w) o += `<rect x="${x + 2}" y="${y + 14}" width="${(cw - 4) * w.fill / page}" height="${ch - 14}" rx="4" fill="${w.s.c}" opacity=".85"/><text x="${x + cw / 2}" y="${y + ch - 8}" text-anchor="middle" font-size="13" font-weight="600" fill="var(--ink)" class="lb">${w.s.n}${w.i}</text>`;
    o += `<text class="ax" x="${x + 6}" y="${y + 11}" font-size="10">${p}</text>`;
  }
  const gh = y0 + rows * (ch + 6), tx = side ? gw + 20 : 0, ty = side ? y0 : gh + 14;
  o += `<text class="ax" x="${tx}" y="${ty + 4}">${ru ? 'таблицы блоков' : 'block tables'}</text>`;
  seqs.forEach((s, j) => { o += `<text x="${tx}" y="${ty + 26 + j * 22}" font-size="13" fill="var(--ink)" style="font-family:var(--mono)">${s.n}, ${s.len} ${ru ? 'ток.' : 'tok'}: ${s.pages.join(' ')}</text>`; });
  const H2 = Math.max(gh, ty + 26 + seqs.length * 22) + 4;
  svg.setAttribute('viewBox', `0 0 ${W0} ${H2}`); svg.style.height = H2 + 'px'; svg.parentElement.style.minHeight = H2 + 'px';
  svg.innerHTML = o;
}
function frag() {
  const r = rec('gpu_serving', 'fragmentation');
  if (!r) return;
  bars($('fB'), r.map(x => ({label: esc(L.frag[x.scheme] || x.scheme), value: x.utilisation, text: nf(x.utilisation * 100, 1) + ' %', cls: x.scheme === 'reserve_max_len' ? '' : 'lo'})), 1);
  const R = r.find(x => x.scheme === 'reserve_max_len'), P = r.filter(x => x.scheme !== 'reserve_max_len');
  set('fR', nf(R.utilisation * 100, 1));
  set('fP', P.map(x => nf(x.utilisation * 100, 1)).join(ru ? ', ' : ', ').replace(/, ([^,]*)$/, ru ? ' и $1' : ' and $1'));
  // Think it through: the full model on a 24 GB card
  const w = weightMiB(32, 8), free = 24 * 1024 - w, nres = Math.floor(free / 512), x = P.find(q => q.scheme === 'paged16').utilisation / R.utilisation;
  set('thW', nf(w, 0)); set('thF', nf(free, 0)); set('thR', nres); set('thU0', nf(R.utilisation * 100, 0)); set('thU1', nf(P.find(q => q.scheme === 'paged16').utilisation * 100, 0));
  const nreq = free / 512 * x, held = r0 => free * r0;   // the cache memory a step reads: the share that holds tokens
  const b0 = w + nres * 512 * R.utilisation, b1 = w + held(P.find(q => q.scheme === 'paged16').utilisation);   // reserved requests' memory, or the pool
  set('thX', nf(x, 1)); set('thX2', nf(nreq / nres, 1)); set('thN', Math.floor(nreq));
  set('thB0', nf(b0, 0)); set('thB1', nf(b1, 0)); set('thBr', nf(b1 / b0, 2)); set('thT', nf((nreq / nres) / (b1 / b0), 2));
  set('thX3', nf(x, 1)); set('thRu', nf(nres * 512, 0)); set('thF2', nf(free, 0));
}

/* ---------- recorded: decode attention (rows with at least 512 MiB of K and V) ---------- */
let aCfg = 0;
function attn() {
  const r = rec('gpu_serving', 'decode_attention');
  if (!r) { set('aCap', L.noRec); return; }
  const big = r.filter(x => x.kv_mib >= 512), ok = big.filter(x => x.status === 'ok');
  const key = x => `${x.kv_heads}/${x.batch}/${x.seq}`, cfgs = [...new Set(ok.map(key))];
  const get = (lay, k) => ok.find(x => x.layout === lay && key(x) === k);
  const rat = lay => cfgs.map(k => get(lay, k) && get(lay, k).time_us / get('contiguous', k).time_us).filter(Boolean);
  const rg = (a, d) => [nf(Math.min(...a), d), nf(Math.max(...a), d)];
  const cg = ok.filter(x => x.layout === 'contiguous').map(x => x.gb_per_s), [c0, c1] = rg(cg, 0);
  set('aC0', c0); set('aC1', c1);
  const p64 = rg(rat('paged64'), 2), p16 = rg(rat('paged16'), 2), sd = rg(rat('sdpa_repeat'), 1);
  set('aP64', `${p64[0]}–${p64[1]}`); set('aP16', `${p16[0]}–${p16[1]}`); set('aS0', sd[0]); set('aS1', sd[1]);
  // 32 key-value heads against 8, both rows in the table shown
  const g = cfgs.filter(k => k.startsWith('8/')).map(k => { const [, b, s] = k.split('/'), o = get('contiguous', `32/${b}/${s}`); return o ? o.time_us / get('contiguous', k).time_us : null; }).filter(Boolean);
  set('aG', g.map(v => nf(v, 2)).join(ru ? ' и ' : ' and '));
  const draw = () => {
    const k = cfgs[aCfg], rows = big.filter(x => key(x) === k);
    bars($('aB'), rows.map(x => ({label: esc(L.layout[x.layout] || x.layout) + (x.status === 'ok' ? `, ${nf(x.gb_per_s, 0)} ${ru ? 'ГБ/с' : 'GB/s'}` : ''), value: x.status === 'ok' ? x.time_us : 0,
      text: x.status === 'ok' ? `${nf(x.time_us, 0)} ${ru ? 'мкс' : 'µs'}` : L.skip, cls: x.layout === 'sdpa_repeat' ? '' : 'lo'})));
  };
  seg($('aSel'), cfgs.map(k => { const [a, b, s] = k.split('/').map(Number); return esc(L.cfg(a, b, s)); }), aCfg, i => { aCfg = i; draw(); });
  draw();
  $('aCap').innerHTML = tag('rec', TR) + esc(L.aCap(window.REC.gpu_serving.date));
}

/* ---------- int4: a model of bytes and FLOPs, and the recorded cuBLAS and dequantise-first arms ---------- */
function int4model() {
  const M = 2 ** +$('iM').value, K = 4096, N = 11008;
  set('iMo', nf(M));
  const b16 = 2 * K * N + 2 * M * K + 2 * M * N, b4 = K * N / 2 + 2 * K * N / 128 + 2 * M * K + 2 * M * N, f = 2 * M * K * N;
  $('iK').innerHTML = [[nf(b16 / MiB, 1), L.iK[0]], [nf(b4 / MiB, 1), L.iK[1]], [nf(f / 1e9, 2), L.iK[2]], [nf(f / b16, 1), L.iK[3]], [nf(f / b4, 1), L.iK[4]]].map(x => `<div><b>${x[0]}</b>${x[1]}</div>`).join('');
  const t = b => Math.max(b / BW, f / PEAK) * 1e6, t16 = t(b16), t4 = t(b4);
  bars($('iB'), [{label: 'fp16', value: t16, text: nf(t16, 1) + (ru ? ' мкс' : ' µs'), cls: ''}, {label: 'int4', value: t4, text: nf(t4, 1) + (ru ? ' мкс' : ' µs'), cls: 'lo'}]);
  $('iC').innerHTML = tag('mod', TM) + ' ' + esc(L.iC(nf(M)));
}
function int4rec() {
  const r = rec('gpu_int4', 'int4');
  if (!r) { set('iTc', L.noRec); return; }
  const shapes = [...new Set(r.map(x => `${x.K}x${x.N}`))], h = L.iT;
  const f1 = shapes.map(s => r.find(x => `${x.K}x${x.N}` === s && x.M === 1 && x.arm === 'torch_fp16'));
  const dq = s => r.filter(x => `${x.K}x${x.N}` === s && x.M <= 16 && x.arm === 'torch_dequant_then_matmul').map(x => x.time_us / r.find(y => y.K === x.K && y.N === x.N && y.M === x.M && y.arm === 'torch_fp16').time_us);
  $('iT').innerHTML = thead(h) + '<tbody>' + shapes.map((s, i) => { const d = dq(s); return `<tr>${td(h, 0, s.replace('x', ' × '))}${td(h, 1, nf(f1[i].time_us, 1))}${td(h, 2, nf(f1[i].gb_per_s, 0))}${td(h, 3, `${nf(Math.min(...d), 1)}–${nf(Math.max(...d), 1)}`)}</tr>`; }).join('') + '</tbody>';
  const g = f1.map(x => x.gb_per_s), all = shapes.flatMap(dq);
  set('iF0', nf(Math.min(...g), 0)); set('iF1', nf(Math.max(...g), 0)); set('iD0', nf(Math.min(...all), 0)); set('iD1', nf(Math.max(...all), 0));
  $('iTc').innerHTML = tag('rec', TR) + ' ' + esc(ru ? `Прогон ${window.REC.gpu_int4.date}. Время одного вызова, медиана по событиям CUDA.` : `Run of ${window.REC.gpu_int4.date}. Time per call, median of CUDA-event samples.`);
}

/* ---------- static and continuous batching: a model of a few requests, and the recorded schedules ---------- */
let tlMode = 0;
const REQ = [5, 9, 3, 7, 4, 8, 2, 6];   // decode steps of eight requests, a small example
function schedule(cont) {
  const slots = 4, rows = Array.from({length: slots}, () => []);
  let wait = REQ.map((n, i) => ({i, n})), act = [], step = 0;
  while (wait.length || act.length) {
    if (cont || !act.length) { while (wait.length && act.length < slots) { const r = wait.shift(); const free = [...Array(slots).keys()].find(s => !act.some(a => a.slot === s)); act.push({...r, slot: free, done: 0}); } }
    rows.forEach((row, s) => { const a = act.find(q => q.slot === s); row.push(a ? (a.done < a.n ? a.i : -2) : -1); });
    act.forEach(a => { if (a.done < a.n) a.done++; });
    step++;
    if (cont) act = act.filter(a => a.done < a.n);
    else if (act.every(a => a.done >= a.n)) act = [];
  }
  return {rows, step, slotSteps: rows.reduce((s, r) => s + r.filter(v => v !== -1).length, 0)};
}
function timeline() {
  const svg = $('tlG'); if (!svg) return;
  const sc = schedule(tlMode === 1), W0 = svgW(svg.parentElement), cw = Math.min(26, (W0 - 60) / sc.step), ch = 30, x0 = 54;
  const C = ['var(--b)', 'var(--y)', 'var(--r)', 'var(--mut)'];
  let o = '';
  sc.rows.forEach((row, s) => {
    o += `<text class="ax" x="0" y="${20 + s * (ch + 6) + ch / 2 + 4}">${ru ? 'слот' : 'slot'} ${s + 1}</text>`;
    row.forEach((v, j) => {
      const x = x0 + j * cw, y = 20 + s * (ch + 6);
      if (v >= 0) o += `<rect x="${x + 1}" y="${y}" width="${cw - 2}" height="${ch}" rx="4" fill="${C[v % 4]}" opacity="${v < 4 ? .9 : .55}"><title>${ru ? 'запрос' : 'request'} ${v + 1}</title></rect>${cw >= 17 ? `<text x="${x + cw / 2}" y="${y + ch / 2 + 5}" text-anchor="middle" font-size="12" fill="var(--ink)" class="lb">${v + 1}</text>` : ''}`;
      else if (v === -2) o += `<rect x="${x + 1}" y="${y}" width="${cw - 2}" height="${ch}" rx="4" fill="none" stroke="var(--ln2)" stroke-dasharray="3 3"/>`;
    });
  });
  const Hh = 20 + sc.rows.length * (ch + 6) + 24;
  o += `<text class="ax" x="${x0}" y="${Hh - 4}">${ru ? 'шаги декодирования →' : 'decode steps →'}</text>`;
  svg.setAttribute('viewBox', `0 0 ${W0} ${Hh}`); svg.style.height = Hh + 'px'; svg.parentElement.style.minHeight = Hh + 'px';
  svg.innerHTML = o;
  $('tlC').innerHTML = tag('mod', TM) + ' ' + esc(L.tlC(L.tl[tlMode], sc.step, sc.slotSteps)) + (ru ? ' Пунктир: закончившийся запрос, который всё ещё вычисляется, пока не кончится его группа.' : ' Dashed: a finished request, still computed until its group ends.');
}
function batchingRec() {
  const r = rec('gpu_serving', 'batching');
  seg($('tlS'), L.tl, tlMode, i => { tlMode = i; timeline(); });
  timeline(); new ResizeObserver(() => safe(timeline)).observe($('tlF'));
  if (!r) return;
  const s = r.find(x => x.mode === 'static'), c = r.find(x => x.mode === 'continuous');
  set('sS0', nf(s.decode_steps)); set('sSs0', nf(s.slot_steps)); set('sU', nf(s.useful_tokens)); set('sS1', nf(c.decode_steps)); set('sSs1', nf(c.slot_steps));
  set('sR', nf(c.useful_tok_per_s / s.useful_tok_per_s, 2)); set('sT1', nf(c.useful_tok_per_s, 0)); set('sT0', nf(s.useful_tok_per_s, 0));
  set('sRs', nf(s.decode_steps / c.decode_steps, 2)); set('sP', c.prefills); set('sP0', s.prefills);
}

/* ---------- recorded: what runs on sm_75 ---------- */
function turing() {
  const p = rec('gpu_turing', 'probes'), d = rec('gpu_turing', 'triton_dot');
  if (!p) { set('tC', L.noRec); return; }
  const num = v => typeof v === 'number' ? nf(v, 1) : '—';
  $('tT').innerHTML = thead(L.tT) + '<tbody>' + p.map(x => `<tr>${td(L.tT, 0, `<code>${esc(x.probe)}</code>`)}${td(L.tT, 1, esc(x.status))}${td(L.tT, 2, num(x.time_us))}${td(L.tT, 3, num(x.fp16_time_us))}</tr>`).join('') + '</tbody>';
  if (d) $('tD').innerHTML = thead(L.tD) + '<tbody>' + d.map(x => `<tr>${td(L.tD, 0, `<code>${esc(x.input)}</code>`)}${td(L.tD, 1, `<span style="overflow-wrap:anywhere">${esc(x.status)}</span>`)}${td(L.tD, 2, esc(String(x.mma)))}${td(L.tD, 3, esc(String(x.fma)))}</tr>`).join('') + '</tbody>';
  const bf = p.find(x => x.probe === 'bf16_matmul_4096'), i8 = p.find(x => x.probe.startsWith('int8_int_mm'));
  if (bf) set('tB', nf(bf.time_us / bf.fp16_time_us, 1));
  const ie = (d || []).find(x => x.input === 'fp32 ieee'); if (ie) set('tF', nf(ie.fma));
  if (i8) set('tI', nf(i8.time_us / i8.fp16_time_us, 1));
  $('tC').innerHTML = tag('rec', TR) + ' ' + esc(ru ? `turing.py, прогон ${window.REC.gpu_turing.date}.` : `turing.py, run of ${window.REC.gpu_turing.date}.`);
}

/* ---------- the supplementary run (runs/2026-12-20-nn-b): kernel-level times, drawn only when its records are in the
   build. Graph time (the kernels replayed as a CUDA graph) is the kernel figure; wall time per call is shown beside it
   where the host's launch cost is the point. Conclusions are written in the prose once the run's README states them. */
const ARMS = ['torch_fp16', 'torch_dequant_then_matmul', 'triton_fp16', 'triton_int4'];
const ARMC = {torch_fp16: 'var(--b)', torch_dequant_then_matmul: 'var(--r)', triton_fp16: 'var(--mut)', triton_int4: 'var(--y)'};
let kiShape = 0;
function ktInt4() {
  const r = rec('gpu_kt_int4', 'int4'); if (!r || !$('kiW')) return;
  $('kiW').hidden = false;
  const shapes = [...new Set(r.map(x => `${x.K}x${x.N}`))];
  const draw = () => {
    const sh = shapes[kiShape], rows = r.filter(x => `${x.K}x${x.N}` === sh && typeof x.graph_us_med === 'number' && x.config_source !== 'fixed' && !(x.K === 4096 && x.N === 4096 && [1, 2, 16].includes(x.M)));   // the Triton arms at their autotuned configuration; the fixed one is a control
    const Ms = [...new Set(rows.map(x => x.M))].sort((a, b) => a - b);
    lines($('kiG'), ARMS.map(a => ({c: ARMC[a], pts: rows.filter(x => x.arm === a).sort((p, q) => p.M - q.M).map(x => [x.M, x.graph_us_med])})).filter(q => q.pts.length), Ms,
      {yl: ru ? 'время ядер (граф CUDA), мкс (лог.)' : 'kernel time (CUDA graph), µs (log)', xl: 'M'});
    $('kiC').innerHTML = tag('rec', TR) + ' ' + esc((ru ? `Прогон ${window.REC.gpu_kt_int4.date}, вес ${sh.replace('x', ' × ')}${sh === '4096x4096' ? '; без строк M = 1, 2 и 16, смешанных с холодным стартом' : ''}. ` : `Run of ${window.REC.gpu_kt_int4.date}, weight ${sh.replace('x', ' × ')}${sh === '4096x4096' ? '; without the rows at M = 1, 2 and 16, confounded by the cold start' : ''}. `)
      ) + ' ' + ARMS.map(a => `<span style="white-space:nowrap"><i style="display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:5px;vertical-align:-1px;background:${ARMC[a]}"></i><code>${a}</code></span>`).join(' ');
  };
  seg($('kiS'), shapes.map(x => x.replace('x', ' × ')), kiShape, i => { kiShape = i; draw(); });
  draw(); new ResizeObserver(() => safe(draw)).observe($('kiF'));
}
let kaCfg = 0;
function ktAttn() {
  const r = rec('gpu_kt_attention', 'attention'); if (!r || !$('kaW')) return;
  $('kaW').hidden = false;
  const key = x => `${x.kv_heads}/${x.batch}/${x.seq}`, cfgs = [...new Set(r.map(key))];
  const draw = () => {
    const rows = r.filter(x => key(x) === cfgs[kaCfg]);
    bars($('kaB'), rows.flatMap(x => x.status !== 'ok' ? [{label: esc(L.layout[x.layout] || x.layout), value: 0, text: esc(String(x.status)), cls: ''}] : [
      {label: esc(L.layout[x.layout] || x.layout) + (ru ? ', ядра' : ', kernels'), value: x.graph_us_med, text: `${nf(x.graph_us_med, 0)} ${ru ? 'мкс' : 'µs'}`, cls: 'lo'},
      {label: esc(L.layout[x.layout] || x.layout) + (ru ? ', вызов' : ', per call'), value: x.wall_us_med, text: `${nf(x.wall_us_med, 0)} ${ru ? 'мкс' : 'µs'}`, cls: ''}]));
    $('kaC').innerHTML = tag('rec', TR) + ' ' + esc(ru ? `Прогон ${window.REC.gpu_kt_attention.date}: время ядер, повторённых графом CUDA, и время вызова из Python.` : `Run of ${window.REC.gpu_kt_attention.date}: kernel time replayed as a CUDA graph, and time per call from Python.`);
  };
  // seventeen sizes: a list, not a row of buttons
  $('kaS').innerHTML = `<label class="lbl" for="kaSel">${ru ? 'Размер' : 'Size'}</label><select id="kaSel">${cfgs.map((k, i) => { const [a, b, c] = k.split('/').map(Number); return `<option value="${i}"${i === kaCfg ? ' selected' : ''}>${esc(L.cfg(a, b, c))}</option>`; }).join('')}</select>`;
  $('kaSel').addEventListener('change', e => { kaCfg = +e.target.value; draw(); });
  draw();
}

/* the figures the prose quotes from the supplementary run; nothing here is drawn when its records are absent */
function ktText() {
  const r = rec('gpu_kt_int4', 'int4'), a = rec('gpu_kt_attention', 'attention'), cb = rec('gpu_kt_cublas_kernels', 'cublas');
  const g = x => x.graph_us_med, rg = (v, d) => [nf(Math.min(...v), d), nf(Math.max(...v), d)];
  if (r) {
    const auto = r.filter(x => x.config_source !== 'fixed');
    const at = (K, N, M, arm) => auto.find(x => x.K === K && x.N === N && x.M === M && x.arm === arm);
    const sp = (K, N, M) => g(at(K, N, M, 'torch_fp16')) / g(at(K, N, M, 'triton_int4'));
    set('kS1', nf(sp(4096, 11008, 1), 2)); set('kS2', nf(sp(11008, 4096, 1), 2)); set('kS4', nf(sp(4096, 4096, 4), 2)); set('kS8', nf(sp(4096, 4096, 8), 2));
    set('kS96', nf(sp(11008, 4096, 96), 2)); set('kS128', nf(sp(11008, 4096, 128), 2));
    const shapes = [...new Set(r.map(x => `${x.K}x${x.N}`))].map(k => k.split('x').map(Number)), Ms = [...new Set(r.map(x => x.M))].filter(M => M <= 32);
    const fp = (K, N, M) => g(at(K, N, M, 'torch_fp16')) / g(at(K, N, M, 'triton_fp16')), conf = (K, N, M) => K === 4096 && N === 4096 && [1, 2, 16].includes(M);
    const cr = shapes.flatMap(([K, N]) => Ms.filter(M => !conf(K, N, M)).map(M => fp(K, N, M))), [c0, c1] = rg(cr, 2); set('kC0', c0); set('kC1', c1);
    const cr2 = shapes.flatMap(([K, N]) => [64, 128].map(M => fp(K, N, M))), [c2, c3] = rg(cr2, 2); set('kC2', c2); set('kC3', c3);
    set('kW0', nf(Math.min(...r.filter(x => /^triton_/.test(x.arm)).map(x => x.wall_us_med)), 0));
    const sq = r.filter(x => x.K === 4096 && x.N === 4096 && (x.M === 4 || x.M === 8) && /^triton_/.test(x.arm)).map(g), [s0, s1] = rg(sq, 0); set('kWg0', s0); set('kWg1', s1);
    // cuBLAS's kernel at M = 1 on each shape, its name shortened to the function
    const kname = k => String(k).replace(/^std::enable_if<.*?>::type /, '').replace(/^void /, '').split('<')[0];
    const gm = shapes.map(([K, N]) => { const x = at(K, N, 1, 'torch_fp16'); return x ? `${K} × ${N}: ${kname(x.main_kernel)}` : null; }).filter(Boolean);
    set('kGm', gm.join('; '));
    set('kWc', nf(Math.max(...r.filter(x => x.arm === 'torch_fp16').map(x => (x.wall_us_med / x.graph_us_med - 1) * 100)), 0));
  }
  if (cb && $('kN')) {
    const h = ru ? ['K × N', 'M', 'ядро'] : ['K × N', 'M', 'kernel'];
    $('kN').innerHTML = thead(h) + '<tbody>' + cb.filter(x => !/^Memset/.test(x.kernel)).map(x => `<tr>${td(h, 0, `${x.K} × ${x.N}`)}${td(h, 1, x.M)}${td(h, 2, `<code style="overflow-wrap:anywhere">${esc(x.kernel)}</code>`)}</tr>`).join('') + '</tbody>';
  }
  if (a) {
    const ok = a.filter(x => x.status === 'ok'), key = x => `${x.kv_heads}/${x.batch}/${x.seq}`, get = (l, k) => ok.find(x => x.layout === l && key(x) === k);
    const slow = x => x.kv_heads === 8 && x.batch === 1 && x.seq === 16384, cp = x => x.layout === 'contiguous' || x.layout === 'paged64';
    const bw = ok.filter(x => x.kv_mib >= 64 && cp(x) && !slow(x)).map(x => x.gb_per_s), [b0, b1] = rg(bw, 0); set('kaA0', b0); set('kaA1', b1);
    set('kaX', ok.filter(x => cp(x) && slow(x)).map(x => nf(x.gb_per_s, 0)).join(ru ? ' и ' : ' and '));
    set('kaK', ok.filter(x => cp(x) && slow(x)).map(x => nf(x.kv_mib * MiB / (x.main_kernel_us * 1e-6) / 1e9, 0)).join(ru ? ' и ' : ' and '));
    const cmb = [['contiguous', '8/1/1024', '4'], ['contiguous', '8/1/4096', '16'], ['paged16', '8/1/1024', '4']].map(([l, k, m]) => { const x = get(l, k); return x && x.main_kernel === 'combine_kernel' ? `${nf(x.main_kernel_us, 1)} ${ru ? 'из' : 'of'} ${nf(g(x), 1)} ${ru ? 'мкс' : 'µs'} (${L.layout[l]}, ${m} ${ru ? 'МиБ' : 'MiB'})` : null; }).filter(Boolean);
    set('kaCb', cmb.join('; '));
    // per call, this run against the first: the median ratio over every row both runs measured
    const old = [...(rec('gpu_serving', 'decode_attention') || []).filter(x => x.status === 'ok').map(x => { const y = get(x.layout, key(x)); return y ? y.wall_us_med / x.time_us : null; }),
      ...(rec('gpu_int4', 'int4') || []).map(x => { const y = r && r.find(z => z.K === x.K && z.N === x.N && z.M === x.M && z.arm === x.arm && z.config_source !== 'fixed'); return y ? y.wall_us_med / x.time_us : null; })].filter(v => v).sort((p, q) => p - q);
    if (old.length) set('kaMed', nf(old[Math.floor(old.length / 2)], 2));
    const big = [...new Set(ok.filter(x => x.kv_mib >= 64).map(key))];
    const p16 = big.map(k => get('paged16', k) && g(get('paged16', k)) / g(get('contiguous', k))).filter(Boolean), [p0, p1] = rg(p16, 2); set('kaP0', p0); set('kaP1', p1);
    const pairs = big.filter(k => k.startsWith('8/')).map(k => { const [, b, sq] = k.split('/'), o = get('contiguous', `32/${b}/${sq}`), e = get('contiguous', k); return o && e && o.kv_mib >= 64 ? g(o) / g(e) : null; }).filter(Boolean);
    set('kaG', pairs.map(v => nf(v, 2)).join(ru ? ', ' : ', '));
    const sm = ok.filter(x => x.layout === 'contiguous').sort((p, q) => p.kv_mib - q.kv_mib)[0];
    if (sm) { set('kaS0', nf(g(sm), 0)); set('kaS1', nf(sm.wall_us_med, 0)); const p = get('paged16', key(sm)); if (p) set('kaP4', nf(g(p), 0)); }
    const m16 = get('contiguous', '8/1/4096'); if (m16) { set('ka16', nf(g(m16), 0)); set('ka16g', nf(m16.gb_per_s, 0)); }
  }
}

safe(heroInit); safe(decode); safe(kvmem); safe(batch); safe(pages); safe(frag); safe(attn); safe(batchingRec); safe(turing); safe(int4rec); safe(ktInt4); safe(ktAttn); safe(ktText);
safe(() => { $('iM').addEventListener('input', () => safe(int4model)); int4model(); });
new ResizeObserver(() => safe(pages)).observe($('pgF'));
}
