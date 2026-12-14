/* Shared helpers for every page: formatting, segmented controls, predictions,
   copy buttons, recorded data, WebGPU setup and timing. Exposed as window.G. */
{
const lang = document.documentElement.lang || 'en';
const T = (window.I18N || {});
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const nf = (v, d = 0) => Number(v).toLocaleString(lang === 'ru' ? 'ru-RU' : 'en-US', {minimumFractionDigits: d, maximumFractionDigits: d});
const safe = f => { try { return f(); } catch (e) { console.error(e); } };
const RM = matchMedia('(prefers-reduced-motion: reduce)').matches;
const t = (k, ...a) => { let s = T[k] || k; a.forEach((v, i) => { s = s.replace('{' + i + '}', v); }); return s; };

function seg(el, items, cur, on) {
  el.classList.add('seg');
  el.innerHTML = items.map((x, i) => `<button class="btn${i === cur ? ' on' : ''}" data-i="${i}" aria-pressed="${i === cur}">${x}</button>`).join('');
  el.onclick = e => {
    const b = e.target.closest('button'); if (!b || b.disabled) return;
    [...el.children].forEach(c => { c.classList.toggle('on', c === b); c.setAttribute('aria-pressed', c === b); });
    on(+b.dataset.i);
  };
}

/* Highlighting for code the widgets write at run time: the same token classes as highlight.py.
   A <pre data-hl="toy|c|llvm|wgsl|mlir|python|cuda|ptx"> is highlighted whenever its text changes; a code box
   the build highlighted keeps its language when a widget replaces its text. */
const W_ = s => s.split(' ');
const C_KW = W_('if else for while do return break continue switch case default struct class template typename const constexpr static inline volatile using namespace auto sizeof __global__ __device__ __host__ __shared__ __restrict__ __forceinline__ unsigned signed true false nullptr enum union extern goto');
const C_TY = W_('void int float double char bool long short half size_t dim3 float2 float4 int4 uint uint32_t int64_t cudaStream_t cudaEvent_t');
const HL = {
  cuda: {kw: C_KW, ty: C_TY, bi: W_('threadIdx blockIdx blockDim gridDim warpSize'), com: '//[^\\n]*|/\\*[\\s\\S]*?\\*/', pre: '#\\s*\\w+[^\\n]*', fn: true},
  wgsl: {kw: W_('fn var let const if else for loop while return break continue struct override switch case default true false'),
    ty: W_('f32 f16 u32 i32 bool vec2 vec3 vec4 vec2f vec3f vec4f vec3u vec2u vec4u mat4x4f array atomic ptr storage uniform workgroup read_write read function private'), com: '//[^\\n]*', attr: '@\\w+', fn: true},
  python: {kw: W_('def return if elif else for while in not and or import from as with class lambda yield None True False pass break continue try except finally raise is global'), com: '#[^\\n]*', attr: '@[\\w.]+', fn: true, sq: true},
  mlir: {kw: W_('func return scf affine linalg arith memref tensor gpu vector for yield ins outs to step iter_args'), ty: W_('f32 f16 i32 i64 index memref tensor'), com: '//[^\\n]*',
    attr: '%[\\w#]+|\\^\\w+|#[\\w.]+', extra: [['t', '![\\w.]+'], ['k', '\\b[a-z_]+(?:\\.[a-z_]+)+\\b']]},
  js: {kw: W_('const let var function return for if else new of in true false null undefined while break continue'), com: '//[^\\n]*|/\\*[\\s\\S]*?\\*/', fn: true, sq: true},
  toy: {kw: W_('input output param let def return'), com: '#[^\\n]*', fn: true},
  llvm: {kw: W_('define declare ret br label call load store getelementptr inbounds alloca phi icmp fcmp fadd fsub fmul fdiv add sub mul sdiv shl lshr and or xor select zext sext trunc bitcast insertelement extractelement shufflevector fneg tail nsw nuw fast align to'),
    ty: W_('void i1 i8 i16 i32 i64 float double half bfloat ptr x'), com: ';[^\\n]*', attr: '%[\\w.]+|@[\\w.]+|![\\w.]+|#\\d+'},
  c: {kw: C_KW, ty: C_TY, com: '//[^\\n]*|/\\*[\\s\\S]*?\\*/', pre: '#\\s*\\w+[^\\n]*', fn: true},
  ptx: {kw: W_('bra ret exit'), com: '//[^\\n]*', pre: '\\.\\w+', attr: '@!?%\\w+|%\\w+(?:\\.[xyzw]\\b)?', extra: [['k', '\\b[a-z]+(?:\\.[a-z0-9]+)+\\b']]},
};
function hl(code, lang) {
  const sp = HL[lang]; if (!sp) return esc(code);
  const parts = [['c', sp.com], ['s', '"(?:\\\\.|[^"\\\\])*"' + (sp.sq ? "|'(?:\\\\.|[^'\\\\])*'" : '')]];
  if (sp.pre) parts.push(['p', sp.pre]);
  if (sp.attr) parts.push(['v', sp.attr]);
  (sp.extra || []).forEach(e => parts.push(e));
  parts.push(['n', '\\b(?:0x[0-9a-fA-F]+|\\d+\\.?\\d*(?:[eE][-+]?\\d+)?[fuUlL]*)\\b'], ['w', '[A-Za-z_]\\w*']);
  const rx = new RegExp(parts.map(p => '(' + p[1] + ')').join('|'), 'gm');
  const kw = new Set(sp.kw || []), ty = new Set(sp.ty || []), bi = new Set(sp.bi || []);
  let out = '', pos = 0, m;
  while ((m = rx.exec(code))) {
    out += esc(code.slice(pos, m.index));
    let gi = 1; while (m[gi] === undefined) gi++;
    let k = parts[gi - 1][0];
    if (k === 'w') k = kw.has(m[0]) ? 'k' : ty.has(m[0]) ? 't' : bi.has(m[0]) ? 'v' : sp.fn && code[rx.lastIndex] === '(' ? 'f' : '';
    out += k ? `<span class="${k}">${esc(m[0])}</span>` : esc(m[0]);
    pos = rx.lastIndex;
  }
  return out + esc(code.slice(pos));
}
/* Listings that wrap long lines instead of scrolling: the same rule as highlight.py's WRAP and
   wrap_lines. Each line becomes a <span class="ln"> holding its own newline, so textContent and Copy
   are unchanged; the hanging indent of a wrapped line is the line's indent plus --h columns. */
const WRAP = {cuda: 3, c: 3, wgsl: 3, mlir: 3, js: 3, llvm: 3, toy: 2, python: 2, shell: 2};
function wrapLines(markup) {
  const out = []; let line = [], open = null;
  const flush = nl => {
    const text = line.join('').replace(/<[^>]+>/g, ''), ind = text.length - text.replace(/^ +/, '').length;
    const body = line.join('').replace(/^((?:<span[^>]*>)?)( +)/, '$1<span class="in">$2</span>');
    out.push(`<span class="ln" style="--i:${ind}">${body}${open ? '</span>' : ''}${nl ? '\n' : ''}</span>`);
  };
  markup.split(/(<[^>]+>)/).forEach(tok => {
    if (tok.startsWith('<')) { line.push(tok); open = tok.startsWith('</') ? null : tok; return; }
    tok.split('\n').forEach((part, k) => { if (k) { flush(true); line = open ? [open] : []; } line.push(part); });
  });
  flush(false);
  return out.join('');
}
function autoHL() {
  document.querySelectorAll('pre').forEach(p => { const c = p.querySelector(':scope > code[class^="lang-"]'); if (c && !p.dataset.hl && HL[c.className.slice(5)]) p.dataset.hl = c.className.slice(5); });
  const run = p => {
    const lang = p.dataset.hl, t = p.textContent;
    if (!HL[lang] || !t.trim()) return;
    // our own output still in place and unchanged: done (a widget that rewrites the same text
    // replaces it, and then it is highlighted again); spans someone else wrote are left alone
    if (p._hlc && p._hlc.parentNode === p) { if (p._hl === lang + t) return; }
    else if (p.querySelector('span')) return;
    p._hl = lang + t;
    p.classList.toggle('wrap', !!WRAP[lang]); if (WRAP[lang]) p.style.setProperty('--h', WRAP[lang]);
    p.innerHTML = `<code class="lang-${lang}">${WRAP[lang] ? wrapLines(hl(t, lang)) : hl(t, lang)}</code>`; p._hlc = p.firstChild;
  };
  document.querySelectorAll('pre[data-hl]').forEach(p => { run(p); new MutationObserver(() => run(p)).observe(p, {childList: true, attributes: true, attributeFilter: ['data-hl']}); });
}

/* Recorded data: window.REC[program] = {run, meta, tables: {name: [rows]}} from data.js */
function rec(prog, table) {
  const r = (window.REC || {})[prog];
  return r && r.tables[table] ? r.tables[table] : null;
}
function recMeta(prog) { const r = (window.REC || {})[prog]; return r ? r.meta : null; }

/* Predictions: .predict blocks with data-right; answers kept in this browser for the exercises page */
function predicts() {
  document.querySelectorAll('.predict').forEach(box => {
    const id = box.id, right = box.dataset.right, ans = box.querySelector('.ans');
    const pick = (o, save) => {
      box.querySelectorAll('.opts .btn').forEach(b => {
        b.classList.toggle('on', b.dataset.o === o);
        b.classList.toggle('right', b.dataset.o === right);
        b.classList.toggle('wrong', b.dataset.o === o && o !== right);
      });
      if (ans) { ans.hidden = false; const v = ans.querySelector('.verdict'); if (v) v.textContent = o === right ? t('right') : t('notQuite'); }
      if (save) try { localStorage.setItem('cnn.pred.' + id, o); } catch (e) {}
    };
    box.querySelector('.opts')?.addEventListener('click', e => { const b = e.target.closest('.btn'); if (b) pick(b.dataset.o, true); });
    try { const o = localStorage.getItem('cnn.pred.' + id); if (o) pick(o, false); } catch (e) {}
  });
}

function copies() {
  document.querySelectorAll('.copy').forEach(b => b.addEventListener('click', async () => {
    const pre = b.closest('.codebox').querySelector('pre');
    try { await navigator.clipboard.writeText(pre.textContent); b.textContent = t('copied'); }
    catch (e) { b.textContent = t('copyFailed'); }
    setTimeout(() => { b.textContent = t('copy'); }, 1600);
  }));
}

/* WebGPU: one device per page, created on first use. status(html) reports progress. */
let gpuP = null;
function gpu(status) {
  if (gpuP) return gpuP;
  gpuP = (async () => {
    const say = h => status && (status.innerHTML = h);
    if (!navigator.gpu) { say(t('noWebGPU')); return null; }
    try {
      const ad = await navigator.gpu.requestAdapter({powerPreference: 'high-performance'});
      if (!ad) { say(t('noAdapter')); return null; }
      const feats = ['timestamp-query', 'subgroups'].filter(f => ad.features.has(f));
      const dev = await ad.requestDevice({requiredFeatures: feats});
      const inf = ad.info || {};
      const name = [inf.vendor, inf.architecture, inf.description].filter(Boolean).join(' · ') || t('unnamedGPU');
      dev.lost.then(i => { gpuP = null; say(t('deviceLost') + ' ' + esc(i.message || '')); });
      say(t('webgpuOK', esc(name)));
      return {dev, name, info: inf, limits: ad.limits};
    } catch (e) { say(t('webgpuFail') + ' ' + esc(e.message || e)); return null; }
  })();
  return gpuP;
}

/* Time `run(reps)` (which submits work and awaits queue completion); best of 3, ~150 ms each. */
async function timeIt(dev, encode) {
  const go = async R => {
    const enc = dev.createCommandEncoder();
    for (let r = 0; r < R; r++) encode(enc);
    const cb = enc.finish(), t0 = performance.now();
    dev.queue.submit([cb]); await dev.queue.onSubmittedWorkDone();
    return (performance.now() - t0) / 1000;
  };
  await go(1);
  const t1 = await go(1), R = Math.max(1, Math.min(64, Math.ceil(.15 / Math.max(t1, 1e-5))));
  let best = 1e9;
  for (let k = 0; k < 3; k++) best = Math.min(best, await go(R) / R);
  return best;
}

/* Time a CPU function in this browser: repeat it until ~120 ms pass, best of 3 rounds, seconds per call. */
function timeCPU(f) {
  f();
  let t0 = performance.now(), n = 0;
  do { f(); n++; } while (performance.now() - t0 < 30);
  const R = Math.max(1, Math.round(n * 120 / Math.max(1, performance.now() - t0)));
  let best = Infinity;
  for (let k = 0; k < 3; k++) { t0 = performance.now(); for (let r = 0; r < R; r++) f(); best = Math.min(best, (performance.now() - t0) / R); }
  return best / 1000;
}

/* A compute pass that dispatches `pipe` with `bg` over `groups` workgroups. */
function pass(pipe, bg, groups) {
  return enc => { const p = enc.beginComputePass(); p.setPipeline(pipe); p.setBindGroup(0, bg); p.dispatchWorkgroups(...[].concat(groups)); p.end(); };
}

/* Horizontal bar rows: items [{label, value, text, cls}] */
function bars(el, items, max) {
  const mx = max || Math.max(...items.map(i => i.value), 1e-12);
  el.classList.add('bars');
  el.innerHTML = items.map(i => `<div class="br"><span>${i.label}</span><div class="t"><i class="${i.cls || ''}" style="width:${Math.max(.5, i.value / mx * 100).toFixed(1)}%"></i></div><span class="v">${i.text}</span></div>`).join('');
}

function store(key, val) { try { if (val === undefined) return JSON.parse(localStorage.getItem('cnn.' + key)); localStorage.setItem('cnn.' + key, JSON.stringify(val)); } catch (e) { return null; } }

/* A one-line SVG <text> that does not fit `room` pixels is broken into lines at spaces (centred on its y when
   `center` is set), so a
   message in a figure is never cut off by the figure's edge whatever the font's width. */
function wrapText(t, room, center = false, lh = 18) {
  const words = t.textContent.split(' '), x = t.getAttribute('x');
  if (t.getComputedTextLength() <= room || words.length < 2) return 1;
  t.textContent = '';
  let line = [], tsp = null, n = 0;
  const start = () => { tsp = document.createElementNS('http://www.w3.org/2000/svg', 'tspan'); tsp.setAttribute('x', x); if (n++) tsp.setAttribute('dy', lh); t.appendChild(tsp); };
  start();
  for (const w of words) {
    tsp.textContent = [...line, w].join(' ');
    if (line.length && tsp.getComputedTextLength() > room) { tsp.textContent = line.join(' '); line = [w]; start(); tsp.textContent = w; }
    else line.push(w);
  }
  if (center) t.firstChild.setAttribute('dy', -(n - 1) * lh / 2);
  return n;
}
window.G = {$, esc, nf, safe, RM, t, lang, seg, rec, recMeta, gpu, timeIt, timeCPU, pass, bars, store, hl, wrapText};
document.addEventListener('DOMContentLoaded', () => { safe(predicts); safe(copies); safe(autoHL); });
}
