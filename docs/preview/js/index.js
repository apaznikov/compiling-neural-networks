/* Landing page: the hero graph at three stages, the fusion hook measured in the reader's browser, the chapter map. */
{
const {$, esc, nf, seg, safe, lang, timeCPU, pl} = window.G, TC = window.TC;
/* a graph figure grows with the number of rows of its graph, so that nodes keep a readable height (the CSS min-height stays the floor) */
const fitH = (fig, g) => { const h = TC.layout(g).rows * 48 + 64 + 'px'; if (fig.style.height !== h) fig.style.height = h; };
const ru = lang === 'ru';
const L = ru ? {
  stages: ['Как написано', 'После проходов', 'После слияния'],
  cap: [c => `Как написано, у каждой операции своё ядро, всего ${c.kernels} ${pl(c.kernels, 'ядро', 'ядра', 'ядер')}. Softmax пока одна операция.`, c => `Softmax разложен на max, sub, exp, sum и div, и получается ${c.kernels} ${pl(c.kernels, 'ядро', 'ядра', 'ядер')}.`, c => `Слияние: у каждого ядра свой цвет (два цвета чередуются), ядро из нескольких операций обведено красной рамкой. Осталось ${c.kernels} ${pl(c.kernels, 'ядро', 'ядра', 'ядер')}, и через память проходит ${kb(c.intermediate)} промежуточных данных.`],
  progs: ['Полносвязный слой', 'Нормализация слоя'], three: k => `${k} ${pl(k, 'ядро', 'ядра', 'ядер')}`, one: k => `${k} ${pl(k, 'ядро', 'ядра', 'ядер')}`,
  run: 'Запустить обе версии в этом браузере', running: 'Считаю…', model: 'модель: оценка по байтам и операциям', live: 'вживую, ваш браузер',
  res: (a, b, s) => `Без слияния ${a}, со слиянием ${b}, ускорение ×${s}. Результаты обеих версий совпадают с эталонным интерпретатором.`,
  needs: 'нужна глава', needsP: 'нужны главы', ex: ['Упражнения', 'Задачи с проверкой и ваши прогнозы.'],
  newT: 'новое',
  smGate: 'После слияния; softmax оставлен одной операцией. Сколько ядер дают его пять операций, спрашивает <a href="fusion.html#p-softmax">вопрос «Предскажите» главы 5</a>; здесь они появятся, когда вы на него ответите.',
  runGate: 'Сначала ответьте на вопрос «Предскажите» или нажмите «Показать всё равно».',
  lnQ: '? ядер', lnGate: 'Сколько ядер даёт нормализация слоя после слияния, спрашивает <a href="workshop.html#p-ln">вопрос «Предскажите» главы 16</a>; здесь число появится, когда вы на него ответите.',
} : {
  stages: ['As written', 'After the passes', 'Fused'],
  cap: [c => `As written, each operation is a kernel of its own, ${c.kernels} kernels in all. Softmax is still one operation.`, c => `Softmax is decomposed into max, sub, exp, sum and div, which gives ${c.kernels} kernels.`, c => `Fused: one colour per kernel, two colours taking turns, and a red frame round each kernel of several operations. ${c.kernels} kernels are left, and ${kb(c.intermediate)} of intermediate data pass through memory.`],
  progs: ['Dense layer', 'Layer norm'], three: k => `${k} kernels`, one: k => k === 1 ? '1 kernel' : `${k} kernels`,
  run: 'Run both in this browser', running: 'Running…', model: 'model: estimate from bytes and operations', live: 'live, your browser',
  res: (a, b, s) => `Unfused ${a}, fused ${b}: ×${s}. Both versions agree with the reference interpreter.`,
  needs: 'needs chapter', needsP: 'needs chapters', ex: ['Exercises', 'Graded problems and your predictions.'],
  newT: 'new',
  smGate: 'Fused, with softmax kept as one operation. How many kernels its five operations become is what <a href="fusion.html#p-softmax">the Predict of chapter 5</a> asks; they appear here once you have answered it.',
  runGate: 'Answer the Predict first, or press Show anyway.',
  lnQ: '? kernels', lnGate: 'How many kernels layer norm fuses into is what <a href="workshop.html#p-ln">the Predict of chapter 16</a> asks; the number appears here once you have answered it.',
};
function kb(b) { return b >= 1 << 20 ? nf(b / (1 << 20), 1) + (ru ? ' МиБ' : ' MiB') : nf(b / 1024, 0) + (ru ? ' КиБ' : ' KiB'); }

/* hero: a two-layer network at three stages */
const MLP = 'input x[32, 64]\nparam W1[64, 128]\nparam b1[128]\nparam W2[128, 10]\nh = gelu(x @ W1 + b1)\ny = softmax(h @ W2, axis=1)\noutput y';
const g0 = TC.compile(MLP), st = TC.pipeline(g0), stages = [TC.unfused(g0), TC.unfused(st[st.length - 2].g), st[st.length - 1].g];
// opens on the decomposed graph. Chapter 5's Predict (p-softmax) asks how many kernels softmax's five operations
// become; until it is answered (answers are shared across pages) or opened anyway, the fused view keeps softmax as
// one operation and prints no kernel count
const SMX = 'p-softmax', whole = (s => s[s.length - 1].g)(TC.pipeline(g0, {decompose: false}));
let hs = 1, smPeek = false;
const smHidden = () => !smPeek && !G.answered(SMX);
function hero() {
  const gate = hs === 2 && smHidden(), g = gate ? whole : stages[hs];
  fitH($('hF'), g); TC.draw($('hG'), g, {kernels: hs === 2, kernelNumbers: false});
  if (!gate) { $('hC').textContent = L.cap[hs](TC.cost(g)); return; }
  $('hC').innerHTML = `${L.smGate} <button class="btn sm" type="button">${esc(G.t('showAnyway'))}</button>`;
  $('hC').querySelector('button').onclick = () => { smPeek = true; safe(hero); const c = $('hC'); c.tabIndex = -1; c.focus(); };
}
seg($('hS'), L.stages, hs, i => { hs = i; safe(hero); });
const ro = new ResizeObserver(() => safe(hero)); ro.observe($('hF'));

/* hook: unfused against fused, in this browser */
const PROGS = [
  'input x[256, 512]\nparam W[512, 512]\nparam b[512]\nh = relu(x @ W + b)\noutput h',
  'input x[1024, 1024]\nparam g[1024]\nparam s[1024]\nmu = mean(x, axis=1)\nd = x - mu\nv = mean(d * d, axis=1)\ny = d / sqrt(v + 0.00001) * g + s\noutput y'];
let kp = 0;
const built = PROGS.map(src => {
  const g = TC.compile(src), d = TC.decompose(g).g, un = TC.unfused(d), fu = TC.fuse(d).g;
  return {g, un, fu, cu: TC.cost(un), cf: TC.cost(fu), live: null};
});
const est = c => c.flops / 1.5e9 + c.bytes / 6e9;   // a rough JavaScript machine: 1.5 GFLOP/s, 6 GB/s
/* Chapter 16's Predict (p-ln) asks how many kernels layer norm fuses into; until it is answered (answers are shared
   across pages) or opened anyway, the layer-norm tab labels the fused bar "? kernels" */
let lnPeek = false, busy = false;
function hook() {
  const b = built[kp], lv = b.live, lnGate = kp === 1 && !lnPeek && !G.answered('p-ln');
  const rows = [
    {label: L.three(b.cu.kernels), value: lv ? lv[0] : est(b.cu), text: lv ? fmtT(lv[0]) : '≈ ' + fmtT(est(b.cu)), cls: lv ? '' : 'md'},
    {label: lnGate ? L.lnQ : L.one(b.cf.kernels), value: lv ? lv[1] : est(b.cf), text: lv ? fmtT(lv[1]) : '≈ ' + fmtT(est(b.cf)), cls: lv ? 'lo' : 'md'}];
  G.bars($('kB'), rows);
  const gw = $('kG');
  if (gw._ln) { gw._ln.remove(); gw._ln = null; }
  if (lnGate && !gw.hidden) {
    const n = document.createElement('p'); n.className = 'gated';
    n.innerHTML = `<span>${L.lnGate}</span> <button class="btn sm" type="button">${esc(G.t('showAnyway'))}</button>`;
    n.querySelector('button').onclick = () => { lnPeek = true; safe(hook); const k = $('kB'); k.tabIndex = -1; k.focus(); };
    gw.after(n); gw._ln = n;
  }
  $('kC').innerHTML = lv ? `<span class="tag live">${L.live}</span> ${esc(L.res(fmtT(lv[0]), fmtT(lv[1]), nf(lv[0] / lv[1], 2)))}` : `<span class="tag mod">${L.model}</span>`;
  runState();
}
seg($('kS'), L.progs, kp, i => { kp = i; safe(hook); });
$('kR').textContent = L.run;
/* Run goes through the Predict's gate: the measurement answers p-hook, so until the Predict is answered or its
   "Show anyway" pressed, Run is aria-disabled and only says so; it never opens the bars itself. While it runs, it
   stays focusable (aria-disabled and a guard rather than the disabled property), so the keyboard keeps its place. */
function runOpen() { return !$('kG').hidden; }
function runState() { $('kR').setAttribute('aria-disabled', String(busy || !runOpen())); }
$('kR').onclick = () => {
  const btn = $('kR');
  if (busy) return;
  if (!runOpen()) { $('kC').textContent = L.runGate; return; }
  busy = true; runState(); btn.textContent = L.running;
  setTimeout(() => safe(() => {
    const b = built[kp], inp = TC.sample(b.g, 5), ref = TC.run(b.g, inp);
    const fa = TC.compileJS(b.un).fn, fb = TC.compileJS(b.fu).fn;
    const args = gr => gr.nodes.filter(n => n.op === 'input' || n.op === 'param').map(n => inp[n.name]);
    const A = args(b.un), B = args(b.fu);
    if (TC.maxDiff(ref, fa(...A)) > 1e-3 || TC.maxDiff(ref, fb(...B)) > 1e-3) throw new Error('mismatch');
    b.live = [timeCPU(() => fa(...A)), timeCPU(() => fb(...B))];
    hook();
  }), 30);
  setTimeout(() => { busy = false; runState(); btn.textContent = L.run; }, 60);
};
function fmtT(s) { return s < 1e-3 ? nf(s * 1e6, 0) + (ru ? ' мкс' : ' µs') : nf(s * 1e3, s < 0.01 ? 2 : 1) + (ru ? ' мс' : ' ms'); }
document.addEventListener('predicted', () => safe(hook));
// the bars open by their own Predict, its "Show anyway" or the Run button: the layer-norm note follows them
new MutationObserver(() => safe(hook)).observe($('kG'), {attributes: true, attributeFilter: ['hidden']});
safe(hook);

const mins = c => (window.MINS || {})[c.slug] ? `<span class="min">${lang === 'ru' ? 'около' : 'about'} ${window.MINS[c.slug]} ${lang === 'ru' ? 'мин' : 'min'}</span>` : '';
/* exercise minutes per level, as the goals paragraph states them (level 1 about 5, level 2 about 10, level 3 about 20) */
const LVMIN = {1: 5, 2: 10, 3: 20}, EXLV = window.EXLV || {};
const exMin = Object.entries(EXLV).reduce((t, [lv, n]) => t + (LVMIN[lv] || 0) * n, 0), exN = Object.values(EXLV).reduce((a, b) => a + b, 0);
const hm = m => ru ? `${Math.floor(m / 60)}\u00a0ч ${m % 60}\u00a0мин` : `${Math.floor(m / 60)}\u00a0h ${m % 60}\u00a0min`;
/* chapter map; a chapter that builds on earlier ones names them (the stretches of the instructors' page) */
const NEEDS = {4: [3], 5: [3], 8: [6], 9: [6, 8], 11: [8], 14: [5], 17: [1, 13], 18: [1, 14]};
safe(() => {
  const nd = c => { const n = NEEDS[c.n]; return n ? `<span class="d nd">${n.length > 1 ? L.needsP : L.needs} ${n.join(ru ? ' и ' : ' and ')}</span>` : ''; };
  $('cM').innerHTML = (window.CHAPTERS || []).map(c => `<li class="${c.new ? 'new' : ''}"><a href="${c.slug}.html"><span class="n">${c.n}</span><span class="t">${esc(c[lang][0])}</span><span class="d">${esc(c[lang][1])}</span>${nd(c)}${mins(c)}</a></li>`).join('')
    + `<li><a href="exercises.html"><span class="n">${ru ? 'Упр' : 'Ex'}</span><span class="t">${L.ex[0]}</span><span class="d">${L.ex[1]}</span>${exMin ? `<span class="min">${ru ? 'около' : 'about'} ${hm(exMin)}</span>` : ''}</a></li>`;
  // the totals under the map: reading from the chapters' minutes, exercises from their levels (window.EXLV)
  const rd = Object.values(window.MINS || {}).reduce((a, b) => a + b, 0), nch = Object.keys(window.MINS || {}).length;
  if (rd && exMin) {
    const t = document.createElement('p'); t.className = 'm'; t.id = 'cTot';
    t.textContent = ru ? `Все ${nch} ${pl(nch, 'глава читается', 'главы читаются', 'глав читаются')} примерно за ${hm(rd)}, а ${exN} ${pl(exN, 'упражнение занимает', 'упражнения занимают', 'упражнений занимают')} около ${hm(exMin)}.`
      : `Reading all ${nch} chapters takes about ${hm(rd)}, and the ${exN} exercises about ${hm(exMin)}.`;
    $('cM').after(t);
  }
});
}
