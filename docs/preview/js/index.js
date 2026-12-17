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
  needs: 'нужна глава', needsP: 'нужны главы', ex: ['Упражнения', 'Задачи с проверкой и ваши предсказания.'],
  newT: 'новое',
  smGate: 'После слияния; softmax оставлен одной операцией. Сколько ядер дают его пять операций, спрашивает <a href="fusion.html#p-softmax">вопрос «Предскажите» главы 5</a>; здесь они появятся, когда вы на него ответите.',
} : {
  stages: ['As written', 'After the passes', 'Fused'],
  cap: [c => `As written, each operation is a kernel of its own, ${c.kernels} kernels in all. Softmax is still one operation.`, c => `Softmax is decomposed into max, sub, exp, sum and div, which gives ${c.kernels} kernels.`, c => `Fused: one colour per kernel, two colours taking turns, and a red frame round each kernel of several operations. ${c.kernels} kernels are left, and ${kb(c.intermediate)} of intermediate data pass through memory.`],
  progs: ['Dense layer', 'Layer norm'], three: k => `${k} kernels`, one: k => k === 1 ? '1 kernel' : `${k} kernels`,
  run: 'Run both in this browser', running: 'Running…', model: 'model: estimate from bytes and operations', live: 'live, your browser',
  res: (a, b, s) => `Unfused ${a}, fused ${b}: ×${s}. Both versions agree with the reference interpreter.`,
  needs: 'needs chapter', needsP: 'needs chapters', ex: ['Exercises', 'Graded problems and your predictions.'],
  newT: 'new',
  smGate: 'Fused, with softmax kept as one operation. How many kernels its five operations become is what <a href="fusion.html#p-softmax">the Predict of chapter 5</a> asks; they appear here once you have answered it.',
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
  $('hC').querySelector('button').onclick = () => { smPeek = true; safe(hero); };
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
function hook() {
  const b = built[kp], lv = b.live;
  const rows = [
    {label: L.three(b.cu.kernels), value: lv ? lv[0] : est(b.cu), text: lv ? fmtT(lv[0]) : '≈ ' + fmtT(est(b.cu)), cls: lv ? '' : 'md'},
    {label: L.one(b.cf.kernels), value: lv ? lv[1] : est(b.cf), text: lv ? fmtT(lv[1]) : '≈ ' + fmtT(est(b.cf)), cls: lv ? 'lo' : 'md'}];
  G.bars($('kB'), rows);
  $('kC').innerHTML = lv ? `<span class="tag live">${L.live}</span> ${esc(L.res(fmtT(lv[0]), fmtT(lv[1]), nf(lv[0] / lv[1], 2)))}` : `<span class="tag mod">${L.model}</span>`;
}
seg($('kS'), L.progs, kp, i => { kp = i; safe(hook); });
$('kR').textContent = L.run;
$('kR').onclick = () => {
  const btn = $('kR'); btn.disabled = true; btn.textContent = L.running;
  // the reader chose to measure: the bars, hidden until the Predict is answered, show the measurement
  const gw = $('kG'); if (gw.hidden) { gw.hidden = false; if (gw._note) { gw._note.remove(); gw._note = null; } }
  setTimeout(() => safe(() => {
    const b = built[kp], inp = TC.sample(b.g, 5), ref = TC.run(b.g, inp);
    const fa = TC.compileJS(b.un).fn, fb = TC.compileJS(b.fu).fn;
    const args = gr => gr.nodes.filter(n => n.op === 'input' || n.op === 'param').map(n => inp[n.name]);
    const A = args(b.un), B = args(b.fu);
    if (TC.maxDiff(ref, fa(...A)) > 1e-3 || TC.maxDiff(ref, fb(...B)) > 1e-3) throw new Error('mismatch');
    b.live = [timeCPU(() => fa(...A)), timeCPU(() => fb(...B))];
    hook(); btn.disabled = false; btn.textContent = L.run;
  }), 30);
};
function fmtT(s) { return s < 1e-3 ? nf(s * 1e6, 0) + (ru ? ' мкс' : ' µs') : nf(s * 1e3, s < 0.01 ? 2 : 1) + (ru ? ' мс' : ' ms'); }
safe(hook);

const mins = c => (window.MINS || {})[c.slug] ? `<span class="min">${lang === 'ru' ? 'около' : 'about'} ${window.MINS[c.slug]} ${lang === 'ru' ? 'мин' : 'min'}</span>` : '';
/* chapter map; a chapter that builds on earlier ones names them (the stretches of the instructors' page) */
const NEEDS = {4: [3], 5: [3], 8: [6], 9: [6, 8], 11: [8], 14: [5]};
safe(() => {
  const nd = c => { const n = NEEDS[c.n]; return n ? `<span class="d nd">${n.length > 1 ? L.needsP : L.needs} ${n.join(ru ? ' и ' : ' and ')}</span>` : ''; };
  $('cM').innerHTML = (window.CHAPTERS || []).map(c => `<li class="${c.new ? 'new' : ''}"><a href="${c.slug}.html"><span class="n">${c.n}</span><span class="t">${esc(c[lang][0])}</span><span class="d">${esc(c[lang][1])}</span>${nd(c)}${mins(c)}</a></li>`).join('')
    + `<li><a href="exercises.html"><span class="n">Ex</span><span class="t">${L.ex[0]}</span><span class="d">${L.ex[1]}</span></a></li>`;
});
}
