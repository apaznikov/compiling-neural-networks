/* Landing page: the hero graph at three stages, the fusion hook measured in the reader's browser, the chapter map. */
{
const {$, esc, nf, seg, safe, lang, timeCPU} = window.G, TC = window.TC;
/* a graph figure grows with the number of rows of its graph, so that nodes keep a readable height (the CSS min-height stays the floor) */
const fitH = (fig, g) => { const h = TC.layout(g).rows * 48 + 64 + 'px'; if (fig.style.height !== h) fig.style.height = h; };
const ru = lang === 'ru';
const L = ru ? {
  stages: ['Как написано', 'После проходов', 'После слияния'],
  cap: [c => `Как написано: ${c.kernels} ядер, по одному на операцию; softmax ещё одна операция.`, c => `Softmax разложен на max, sub, exp, sum и div; ${c.kernels} ядер.`, c => `Слияние: у каждого ядра свой цвет (два цвета чередуются), ядро из нескольких операций обведено красной рамкой. Ядер осталось: ${c.kernels}; промежуточных данных через память ${kb(c.intermediate)}.`],
  progs: ['Полносвязный слой', 'Нормализация слоя'], three: k => `${k} ядер`, one: k => k === 1 ? '1 ядро' : `${k} ядра`,
  run: 'Запустить обе версии в этом браузере', running: 'Считаю…', model: 'модель: оценка по байтам и операциям', live: 'вживую, ваш браузер',
  res: (a, b, s) => `Без слияния ${a}, со слиянием ${b}: ускорение ×${s}. Результаты обеих версий совпадают с интерпретатором.`,
  newT: 'новое',
} : {
  stages: ['As written', 'After the passes', 'Fused'],
  cap: [c => `As written: ${c.kernels} kernels, one per operation; softmax is still one operation.`, c => `Softmax decomposed into max, sub, exp, sum and div; ${c.kernels} kernels.`, c => `Fused: one colour per kernel, two colours taking turns, and a red frame round each kernel of several operations. ${c.kernels} kernels are left; ${kb(c.intermediate)} of intermediates through memory.`],
  progs: ['Dense layer', 'Layer norm'], three: k => `${k} kernels`, one: k => k === 1 ? '1 kernel' : `${k} kernels`,
  run: 'Run both in this browser', running: 'Running…', model: 'model: estimate from bytes and operations', live: 'live, your browser',
  res: (a, b, s) => `Unfused ${a}, fused ${b}: ×${s}. Both versions agree with the interpreter.`,
  newT: 'new',
};
function kb(b) { return b >= 1 << 20 ? nf(b / (1 << 20), 1) + (ru ? ' МиБ' : ' MiB') : nf(b / 1024, 0) + (ru ? ' КиБ' : ' KiB'); }

/* hero: a two-layer network at three stages */
const MLP = 'input x[32, 64]\nparam W1[64, 128]\nparam b1[128]\nparam W2[128, 10]\nh = gelu(x @ W1 + b1)\ny = softmax(h @ W2, axis=1)\noutput y';
const g0 = TC.compile(MLP), st = TC.pipeline(g0), stages = [TC.unfused(g0), TC.unfused(st[st.length - 2].g), st[st.length - 1].g];
let hs = 2;
function hero() { fitH($('hF'), stages[hs]); TC.draw($('hG'), stages[hs], {kernels: hs === 2, kernelNumbers: false}); $('hC').textContent = L.cap[hs](TC.cost(stages[hs])); }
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
function fmtT(s) { return s < 1e-3 ? nf(s * 1e6, 0) + ' µs' : nf(s * 1e3, s < 0.01 ? 2 : 1) + ' ms'; }
safe(hook);

/* chapter map */
safe(() => {
  $('cM').innerHTML = (window.CHAPTERS || []).map(c => `<li class="${c.new ? 'new' : ''}"><a href="${c.slug}.html"><span class="n">${c.n}</span><span class="t">${esc(c[lang][0])}</span><span class="d">${esc(c[lang][1])}</span></a></li>`).join('')
    + `<li><a href="exercises.html"><span class="n">Ex</span><span class="t">${ru ? 'Упражнения' : 'Exercises'}</span><span class="d">${ru ? 'Задачи с проверкой и ваши предсказания.' : 'Graded problems and your predictions.'}</span></a></li>`;
});
}
