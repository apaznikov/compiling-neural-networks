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
  // a widget that redraws its control group from its own handler must not drop the keyboard focus on <body>
  const had = el.contains(document.activeElement) ? document.activeElement.dataset.i : undefined;
  el.innerHTML = items.map((x, i) => `<button class="btn${i === cur ? ' on' : ''}" data-i="${i}" aria-pressed="${i === cur}">${x}</button>`).join('');
  if (had !== undefined) el.querySelector(`[data-i="${had}"]`)?.focus({preventScroll: true});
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
/* Predictions. A .predict block (data-right) records the reader's FIRST choice: later clicks show the
   other explanations but never change what was recorded, so the exercises page's tally means something.
   An element with data-gate="<predict id>" (a hero's recorded number, a listing that holds the answer)
   stays hidden behind a one-line note until that Predict has an answer, or until the reader opens it
   anyway. Answers live in localStorage; when storage is blocked they live in this page only. */
const MEM = {};
function pget(id) { try { const v = localStorage.getItem('cnn.pred.' + id); if (v !== null) return v; } catch (e) {} return MEM[id] || null; }
function pset(id, o) { MEM[id] = o; try { localStorage.setItem('cnn.pred.' + id, o); } catch (e) {} }
const answered = id => pget(id) !== null;
function openGates(id) {
  document.querySelectorAll(`[data-gate="${id}"]`).forEach(el => { el.hidden = false; if (el._note) { el._note.remove(); el._note = null; } });
  document.dispatchEvent(new CustomEvent('predicted', {detail: id}));
}
function gates() {
  document.querySelectorAll('[data-gate]').forEach(el => {
    const id = el.dataset.gate, box = document.getElementById(id);
    if (!box) { console.error('data-gate names no Predict:', id); return; }
    if (answered(id)) return;
    el.hidden = true;
    const n = document.createElement('p'); n.className = 'gated';
    n.innerHTML = `<span>${t('gateNote', `<a href="#${id}">${esc(t('gatePredict'))}</a>`)}</span> <button class="btn sm" type="button">${esc(t('showAnyway'))}</button>`;
    n.querySelector('button').onclick = () => { el.hidden = false; n.remove(); el._note = null; if (!el.hasAttribute('tabindex')) el.tabIndex = -1; el.focus(); };
    el.before(n); el._note = n;
  });
}
function predicts() {
  document.querySelectorAll('.predict').forEach(box => {
    const id = box.id, right = box.dataset.right, ans = box.querySelector('.ans');
    /* the option's letter is read as its own word ("A. 4: the parser…"), and the options form a group named by the
       question, so a reader who tabs straight to an option hears what is asked */
    const q = box.querySelector(':scope > p'), opts = box.querySelector('.opts');
    if (q && opts) { if (!q.id) q.id = id + '-q'; opts.setAttribute('role', 'group'); opts.setAttribute('aria-labelledby', q.id); }
    box.querySelectorAll('.opts .btn > b:first-child').forEach(b => { if (!(b.nextSibling && b.nextSibling.classList && b.nextSibling.classList.contains('vh'))) b.insertAdjacentHTML('afterend', '<span class="vh">. </span>'); });
    /* the answer is a live region that exists before its text: a wrapper stays rendered and announces, the
       explanation inside it is what was hidden (some screen readers skip a region that appears with its content) */
    let live = null;
    if (ans) { live = document.createElement('div'); live.setAttribute('role', 'status'); live.setAttribute('aria-live', 'polite'); ans.before(live); live.append(ans); }
    const letter = o => (box.querySelector(`.opts .btn[data-o="${o}"] b`) || {}).textContent || o.toUpperCase();
    const show = (o, first) => {
      box.querySelectorAll('.opts .btn').forEach(b => {
        b.classList.toggle('on', b.dataset.o === o);
        b.classList.toggle('right', b.dataset.o === right);
        b.classList.toggle('wrong', b.dataset.o === o && o !== right);
        b.setAttribute('aria-pressed', b.dataset.o === o);
      });
      if (ans) {
        if (ans.hidden) { ans.hidden = false; }
        const v = ans.querySelector('.verdict');
        if (v) v.textContent = first === right ? t('right') : t('notQuiteIs', letter(right));
        let f = ans.querySelector('.first');
        if (o !== first) {
          if (!f) { f = document.createElement('p'); f.className = 'first'; ans.prepend(f); }
          f.textContent = t('firstAnswer', letter(first));
        } else if (f) f.remove();
      }
    };
    box.querySelector('.opts')?.addEventListener('click', e => {
      const b = e.target.closest('.btn'); if (!b) return;
      const had = pget(id);
      if (had === null) { pset(id, b.dataset.o); openGates(id); }
      show(b.dataset.o, had === null ? b.dataset.o : had);
    });
    const o = pget(id); if (o) show(o, o);
  });
  gates();
}

function copies() {
  document.querySelectorAll('.copy').forEach(b => {
    /* every Copy button is named by its listing ("Copy twice.toy"), and the result is said in a status beside it */
    const lab = (b.closest('.bar').querySelector('a, span') || {}).textContent || '';
    if (lab.trim()) b.setAttribute('aria-label', t('copy') + ' ' + lab.trim());
    const st = document.createElement('span'); st.className = 'vh'; st.setAttribute('role', 'status'); b.after(st);
    b._st = st;
  });
  document.querySelectorAll('.copy').forEach(b => b.addEventListener('click', async () => {
    const pre = b.closest('.codebox').querySelector('pre');
    try { await navigator.clipboard.writeText(pre.textContent); b.textContent = t('copied'); b._st.textContent = t('copied'); }
    catch (e) { b.textContent = t('copyFailed'); b._st.textContent = t('copyFailed'); }
    setTimeout(() => { b.textContent = t('copy'); b._st.textContent = ''; }, 1600);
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

function pl(n, one, few, many) {
  if (lang !== 'ru') return Math.abs(n) === 1 ? one : few;
  if (!Number.isInteger(n)) return few;
  const a = Math.abs(n) % 100, b = a % 10;
  return a > 10 && a < 20 ? many : b === 1 ? one : b >= 2 && b <= 4 ? few : many;
}

const SMEM = {};
/* Forget stored answers: every key under cnn.<prefix> in localStorage and in the in-memory fallbacks (predictions
   and store()), so a reset also works when storage is blocked. Returns how many keys went. */
function forget(prefixes) {
  let n = 0;
  const hit = k => prefixes.some(p => k === p || k.startsWith(p));
  try { Object.keys(localStorage).filter(k => k.startsWith('cnn.') && hit(k.slice(4))).forEach(k => { localStorage.removeItem(k); n++; }); } catch (e) {}
  Object.keys(SMEM).filter(hit).forEach(k => { delete SMEM[k]; n++; });
  Object.keys(MEM).filter(id => hit('pred.' + id)).forEach(id => { delete MEM[id]; n++; });
  return n;
}
/* Whether this browser lets the page keep anything between visits. */
function storable() { try { localStorage.setItem('cnn.probe', '1'); localStorage.removeItem('cnn.probe'); return true; } catch (e) { return false; } }
function store(key, val) { try { if (val === undefined) { const v = localStorage.getItem('cnn.' + key); return v === null ? (key in SMEM ? SMEM[key] : null) : JSON.parse(v); } SMEM[key] = val; localStorage.setItem('cnn.' + key, JSON.stringify(val)); } catch (e) { return val === undefined ? (key in SMEM ? SMEM[key] : null) : undefined; } }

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
    if (line.length && tsp.getComputedTextLength() > room) { tsp.textContent = line.join(' ') + ' '; line = [w]; start(); tsp.textContent = w; }  // the trailing space keeps words apart in textContent (screen readers, copy)
    else line.push(w);
  }
  if (center) t.firstChild.setAttribute('dy', -(n - 1) * lh / 2);
  return n;
}
/* Keyboard focus survives a control that is redrawn. Many widgets rebuild their buttons (or rows) from the click
   handler, so the element that had the focus is gone and the focus falls to <body>: the next Tab starts again at the
   top of the group and a screen reader announces nothing. After any activation, if the activated element has left
   the document and nothing else took the focus, the focus goes to its replacement: in the same parent, when that
   parent was kept and only its children redrawn, the element of the same kind with the same data-i / data-o / data-k,
   else the same text, else the same position; when the parent went too, only a same-key element inside the nearest
   ancestor with an id. A control that removes itself (a note's "Show anyway") is left alone. */
function keepFocus() {
  const key = el => el.dataset.i ?? el.dataset.o ?? el.dataset.k ?? el.dataset.l ?? null;
  document.addEventListener('click', e => {
    const b = e.target.closest && e.target.closest('button, [role=button], [tabindex], summary');
    if (!b || b === document.body || !b.parentElement) return;
    const par = b.parentElement, host = par.closest('[id]');
    const sel = b.tagName.toLowerCase() + (b.getAttribute('role') ? `[role="${b.getAttribute('role')}"]` : '');
    const k = key(b), txt = b.textContent.trim(), idx = [...par.querySelectorAll(':scope > ' + sel)].indexOf(b);
    requestAnimationFrame(() => {
      if (b.isConnected) return;
      const a = document.activeElement;
      if (a && a !== document.body && a.isConnected) return;
      let t = null;
      if (par.isConnected) {
        const c = [...par.querySelectorAll(':scope > ' + sel)];
        t = (k !== null && c.find(x => key(x) === k)) || c.find(x => x.textContent.trim() === txt) || c[idx];
      } else if (k !== null && host) {
        const h = document.getElementById(host.id);
        t = h && [...h.querySelectorAll(sel)].find(x => key(x) === k);
      }
      if (t) t.focus({preventScroll: true});
    });
  }, true);
}

/* A box that scrolls sideways (a recorded log, a wide table) is reachable by keyboard in every browser, not only in
   Chromium, and is named for a screen reader after the record it shows. */
function scrollers() {
  document.querySelectorAll('.run pre, .scroll, .tw').forEach(el => {
    if (el.scrollWidth <= el.clientWidth + 1 || el.hasAttribute('tabindex')) return;
    el.tabIndex = 0;
    const name = el.getAttribute('aria-label') || el.closest('.run')?.querySelector('.rh a')?.textContent || el.querySelector('caption')?.textContent || '';
    if (name.trim() && !el.getAttribute('role')) { el.setAttribute('role', 'region'); el.setAttribute('aria-label', name.trim()); }
  });
}

/* The header. The theme button switches between the light and dark themes and keeps the choice under cnn.theme
   (an inline script in <head> applies it before the first paint; without storage it lasts for this page);
   widgets that paint a canvas listen for 'themechange'. The chapter menu closes on Escape and on a click
   elsewhere. The other language's link carries the section in view, since both languages share section ids. */
const SUN = '<svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg>';
const MOON = '<svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><path d="M20 14.5A8 8 0 0 1 9.5 4a8 8 0 1 0 10.5 10.5z"/></svg>';
function theme() {
  const root = document.documentElement, btn = document.querySelector('.theme-btn');
  if (!btn) return;
  const eff = () => root.getAttribute('data-theme') || (matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark');
  const label = () => { const dark = eff() === 'dark'; btn.innerHTML = dark ? MOON : SUN; btn.setAttribute('aria-label', t(dark ? 'themeToLight' : 'themeToDark')); };
  label();
  btn.addEventListener('click', () => {
    const next = eff() === 'dark' ? 'light' : 'dark';
    root.setAttribute('data-theme', next);
    try { localStorage.setItem('cnn.theme', next); } catch (e) {}
    label(); document.dispatchEvent(new CustomEvent('themechange', {detail: next}));
  });
  matchMedia('(prefers-color-scheme: light)').addEventListener('change', label);
}
function shell() {
  const menu = document.querySelector('.top details.chap');
  if (menu) {
    document.addEventListener('keydown', e => { if (e.key === 'Escape' && menu.open) { menu.open = false; menu.querySelector('summary').focus(); } });
    document.addEventListener('click', e => { if (menu.open && !menu.contains(e.target)) menu.open = false; });
    menu.addEventListener('focusout', e => { if (menu.open && e.relatedTarget && !menu.contains(e.relatedTarget)) menu.open = false; });
  }
  document.querySelectorAll('.top a.lsw').forEach(a => a.addEventListener('click', () => {
    let id = '';
    if (window.scrollY > 200) document.querySelectorAll('main h2[id], main h3[id]').forEach(h => { if (h.getBoundingClientRect().top < 160) id = h.id; });
    if (!id && location.hash) id = location.hash.slice(1);
    a.href = a.href.split('#')[0] + (id ? '#' + id : '');
  }));
}

/* A button that is working (a run, a measurement) stays focusable: busy(b, true) marks it aria-disabled and busy, and
   clicks on a busy button are stopped before its handler, so the keyboard keeps its place instead of falling to <body>
   as it would on a disabled button. */
function busy(b, on) { b.setAttribute('aria-disabled', on ? 'true' : 'false'); if (on) b.dataset.busy = '1'; else delete b.dataset.busy; }
document.addEventListener('click', e => { const b = e.target.closest && e.target.closest('[data-busy]'); if (b) { e.stopImmediatePropagation(); e.preventDefault(); } }, true);
window.G = {$, esc, nf, safe, RM, t, lang, seg, rec, recMeta, gpu, timeIt, timeCPU, pass, bars, store, forget, storable, hl, wrapText, pl, answered, pget, busy};
document.addEventListener('DOMContentLoaded', () => { safe(predicts); safe(copies); safe(autoHL); safe(keepFocus); safe(theme); safe(shell); });
window.addEventListener('load', () => safe(scrollers));
}
