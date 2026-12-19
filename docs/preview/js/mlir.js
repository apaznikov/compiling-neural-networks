/* Chapter 9: tensor IRs and MLIR. The hero is a ladder over the recorded stages of
   programs/09-mlir/pipeline.py (runs/<date>/09-mlir_*): IR, passes, operations by dialect and a
   line diff against the stage it was made from. Then: what each level shows, the dialects across
   the stages, an annotated linalg.generic, an indexing-map explorer, the toy compiler's graph as
   linalg text (a generator of this chapter, on top of window.TC), a bufferisation widget, the
   tiles of the transform schedule, and the recorded timings. */
{
const {$, esc, nf, seg, safe, lang, rec, recMeta, bars, RM, hl, t, pl, answered} = window.G, TC = window.TC;
const ru = lang === 'ru';
const REC = '09-mlir_pipeline';
const ST = rec(REC, 'stages') || [], RUNS = rec(REC, 'runs') || [], ASM = rec(REC, 'asm') || [], META = recMeta(REC) || {};
const byName = Object.fromEntries(ST.map(s => [s.stage, s]));
const DIAL = ['linalg', 'tensor', 'bufferization', 'memref', 'scf', 'affine', 'vector', 'arith', 'math', 'llvm'];
const isMlir = s => s && /\.mlir$/.test(s.file);
const other = s => isMlir(s) ? s.ops - DIAL.reduce((a, d) => a + (+s[d] || 0), 0) : 0;
/* The Predict asks how long stage 10 is, so the counts of rungs 10 to 12 (and their IR) stay behind the
   course's gate until it is answered or the reader opens them anyway. */
const GATE = 'p-llvmlines';
let peek = false;
const gated = s => !peek && +s.stage.slice(0, 2) >= 10 && !answered(GATE);
const MISSING = ru ? 'Запись не найдена.' : 'The record is missing.';
const L = ru ? {
  path: {naive: 'наивный путь', scheduled: 'путь с расписанием', both: 'общее начало', view: 'боковая ветвь'},
  from: s => `из ${s}`, lines: 'строк', ops: 'операций', ins: 'инструкций', opsN: n => `${n} ${pl(n, 'операция', 'операции', 'операций')}`, hidden: 'число скрыто до ответа', lh: ['стадия', 'операции по диалектам', 'операций'],
  other: 'прочее', views: ['IR', 'Что изменилось'],
  diffH: (a, b) => `Изменения: ${a} → ${b}`,
  diffSum: (p, m, u) => `+${p} добавлено, −${m} удалено, ${u} без изменений. Синие строки появились, красные исчезли.`,
  noDiffFirst: 'Начало пути: kernel.mlir, прочитанный и напечатанный mlir-opt без проходов. Сравнивать не с чем.',
  noDiffLang: 'Это уже другой язык, построчное сравнение со стадией выше ничего не скажет; сравните на глаз.',
  irCap: (n, f) => `${n} ${pl(n, 'строка', 'строки', 'строк')}. Файл записи: ${f}.`,
  insNote: k => k === 'll' ? 'Инструкции LLVM IR: это уже не MLIR, диалектов нет.' : 'Инструкции x86: это уже не MLIR, диалектов нет.',
  first: 'исходный kernel.mlir, без проходов',
  sched: 'Расписание (transform-диалект), которое применил этот шаг:',
  desc: {
    '01_linalg': 'Ядро в том виде, как оно написано: fill, именованный matmul и generic для смещения и relu, всё на тензорах (значениях). Циклов и памяти ещё нет.',
    '02_generic': 'Боковая ветвь: --linalg-generalize-named-ops переписывает fill и matmul в linalg.generic, и становятся видны отображения индексов и итератор редукции, которые у них были неявно.',
    '03_bufferized': 'Наивный путь. One-Shot Bufferize превращает тензоры в memref (буферы), и каждая операция пишет на месте в %arg3, буфер результата.',
    '04_loops': 'Наивный путь. --convert-linalg-to-loops даёт три гнезда scf.for со скалярными загрузками и сохранениями, тройной цикл из учебника.',
    '04_affine': 'Боковая ветвь: те же циклы как affine.for. Границы и индексы в них — аффинные функции переменных цикла, и такая форма нужна полиэдральному анализу (глава 7).',
    '05_tiled': 'Путь с расписанием. Transform-диалект режет эпилог на тайлы 8 × 32, вносит fill и matmul в те же циклы и режет k по 8. Код всё ещё работает с тензорами, и срезы извлекаются и вставляются как значения.',
    '06_vectorized': 'Тайлы фиксированного размера становятся векторными операциями. Тайл matmul превращается в один vector.contract над vector<8x8> и vector<8x32>, а смещение и relu работают с vector<8x32>.',
    '07_outerproduct': 'vector.contract понижается до восьми vector.outerproduct. Каждое умножает столбец блока A на строку блока B и прибавляет к аккумулятору 8 × 32.',
    '08_vec_bufferized': 'One-Shot Bufferize на векторном коде: срезы тензоров становятся memref.subview матрицы C, передачи (transfer) читают и пишут память.',
    '09_hoisted': 'Чтение и запись аккумулятора вынесены из цикла по k. Аккумулятор передаётся через iter_args как vector<8x32xf32> и живёт в регистрах.',
    '10_llvm_dialect': 'Всё понижено до диалекта llvm. Циклы стали блоками и переходами, memref — дескрипторами (указатель, выровненный указатель, смещение, размеры, шаги), а векторы — массивами vector<32xf32>.',
    '11_llvm_ir': 'mlir-translate печатает диалект llvm как LLVM IR, вход оптимизатора и генератора кода самого LLVM.',
    '12_asm': 'llc -O3 под этот процессор: ассемблер x86 с 512-битными FMA (vfmadd231ps на регистрах zmm).',
  },
} : {
  path: {naive: 'naive path', scheduled: 'scheduled path', both: 'shared start', view: 'side branch'},
  from: s => `from ${s}`, lines: 'lines', ops: 'operations', ins: 'instructions', opsN: n => `${n} ${n === 1 ? 'operation' : 'operations'}`, hidden: 'count hidden until you answer', lh: ['stage', 'operations by dialect', 'ops'],
  other: 'other', views: ['IR', 'What changed'],
  diffH: (a, b) => `Changes: ${a} → ${b}`,
  diffSum: (p, m, u) => `+${p} added, −${m} removed, ${u} unchanged. Blue lines appeared, red lines went away.`,
  noDiffFirst: 'The start: kernel.mlir, parsed and printed back by mlir-opt with no passes. Nothing to compare with.',
  noDiffLang: 'A different language from the stage above; a line diff would say nothing. Compare by eye.',
  irCap: (n, f) => `${n} lines. Record file: ${f}.`,
  insNote: k => k === 'll' ? 'LLVM IR instructions: this is no longer MLIR and has no dialects.' : 'x86 instructions: this is no longer MLIR and has no dialects.',
  first: 'kernel.mlir as written, no passes',
  sched: 'The schedule (transform dialect) this step applied:',
  desc: {
    '01_linalg': 'The kernel as written: a fill, a named matmul and a generic for the bias and the relu, all on tensors (values). There are no loops and no memory yet.',
    '02_generic': 'A side branch: --linalg-generalize-named-ops rewrites the fill and the matmul as linalg.generic, showing the indexing maps and the reduction iterator they carried implicitly.',
    '03_bufferized': 'Naive path. One-Shot Bufferize turns tensors into memrefs (buffers), and every op writes in place into %arg3, the result\'s buffer.',
    '04_loops': 'Naive path. --convert-linalg-to-loops produces three nests of scf.for with scalar loads and stores, the textbook triple loop.',
    '04_affine': 'A side branch: the same loops as affine.for, whose bounds and subscripts are affine functions of the loop variables, the form polyhedral analysis wants (chapter 7).',
    '05_tiled': 'Scheduled path. The transform dialect tiles the epilogue into 8 × 32 tiles, fuses the fill and the matmul into the same loops, and tiles k by 8. The code still works on tensors, and slices are extracted and inserted as values.',
    '06_vectorized': 'Fixed-size tiles become vector operations. The matmul tile is one vector.contract on vector<8x8> and vector<8x32>, and the bias and the relu work on vector<8x32>.',
    '07_outerproduct': 'vector.contract is lowered to eight vector.outerproduct ops. Each multiplies a column of the A block by a row of the B block into the 8 × 32 accumulator.',
    '08_vec_bufferized': 'One-Shot Bufferize on the vector code: tensor slices become memref.subview of C, and the transfers read and write memory.',
    '09_hoisted': 'The accumulator\'s read and write move out of the k loop. The accumulator is carried through iter_args as a vector<8x32xf32>, in registers.',
    '10_llvm_dialect': 'Everything is lowered to the llvm dialect. Loops are blocks and branches, memrefs are descriptors (pointer, aligned pointer, offset, sizes, strides), and vectors are arrays of vector<32xf32>.',
    '11_llvm_ir': 'mlir-translate prints the llvm dialect as LLVM IR, the input of LLVM\'s own optimiser and code generator.',
    '12_asm': 'llc -O3 for this CPU: x86 assembly with 512-bit FMAs (vfmadd231ps on zmm registers).',
  },
};
const short = s => s.replace(/^\d+_/, '').replace(/_/g, ' ');
const usedD = DIAL.filter(d => ST.some(s => +s[d] > 0));
const segs = s => isMlir(s) ? [...usedD.map(d => [d, +s[d] || 0]), ['other', other(s)]].filter(x => x[1] > 0) : [['ins', s.ops]];
const stageText = name => { const el = document.querySelector(`#hIR .stg[data-s="${name}"] pre`); return el ? el.textContent : ''; };

/* ---------- hero: the ladder ---------- */
let cur = ST.length ? ST[0].stage : null, view = 0;
{ const m = location.hash.match(/^#stage=(\w+?)(-diff)?$/); if (m && byName[m[1]]) { cur = m[1]; view = m[2] ? 1 : 0; } }
const maxOps = Math.max(...ST.map(s => s.ops), 2);
function ladder() {
  $('hL').innerHTML = `<div class="lh" aria-hidden="true"><span></span><span></span><span>${L.lh[0]}</span><span>${L.lh[1]}</span><span>${L.lh[2]}</span></div>` + ST.map((s, i) => {
    const w = Math.log(Math.max(s.ops, 1)) / Math.log(maxOps) * 100;
    const bar = segs(s).map(([d, c]) => `<i class="d-${d}" style="width:${(c / s.ops * 100).toFixed(2)}%"></i>`).join('');
    const q = gated(s);
    return `<button type="button" data-s="${s.stage}" aria-pressed="${s.stage === cur}" class="${s.stage === cur ? 'on' : ''}" title="${esc(L.path[s.path] || s.path)}"><span class="pth ${s.path}"></span><span class="n">${s.stage.slice(0, 2)}</span><span>${esc(short(s.stage))}</span>`
      + (q ? `<span class="mb q"></span><span class="o q" aria-label="${L.hidden}">?</span>` : `<span class="mb" style="width:${w.toFixed(1)}%">${bar}</span><span class="o" aria-label="${L.opsN(s.ops)}">${s.ops}</span>`) + '</button>';
  }).join('');
}
$('hL').addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; cur = b.dataset.s; safe(hero); $('hL').querySelector(`button[data-s="${cur}"]`)?.focus({preventScroll: true});
  if (innerWidth <= 900) document.querySelector('.hero .panel.mark').scrollIntoView({block: 'start', behavior: RM ? 'auto' : 'smooth'}); });
function passesOf(cmd) {
  const t = cmd.split(' '), out = [];
  t.forEach((x, i) => { if (i === 0 || x.startsWith('-') || !out.length) out.push(x); else out[out.length - 1] += ' ' + x; });
  return out;
}
const diffOK = s => isMlir(s) && byName[s.input] && isMlir(byName[s.input]);
function hero() {
  if (!ST.length) { $('hL').innerHTML = `<p class="m">${MISSING}</p>`; return; }
  const s = byName[cur]; if (!s) return;
  ladder();
  const q = gated(s);
  $('hGate').hidden = !q;
  if (q) $('hGate').innerHTML = `<span>${t('gateNote', `<a href="#${GATE}">${esc(t('gatePredict'))}</a>`)}</span> <button class="btn sm" type="button">${esc(t('showAnyway'))}</button>`;
  $('hT').textContent = s.stage;
  $('hF').textContent = `${L.path[s.path] || s.path} · ${s.input === 'kernel.mlir' ? L.first : L.from(s.input)}`;
  $('hS').textContent = L.desc[s.stage] || '';
  $('hP').innerHTML = passesOf(s.command).map((p, i) => `<li class="${i === 0 ? 'tool' : ''}">${esc(p)}</li>`).join('');
  const sf = (s.command.match(/(schedule_\w+\.mlir)/) || [])[1];
  document.querySelectorAll('#hIR .sch').forEach(el => { el.hidden = el.dataset.f !== sf; });
  // operations by dialect
  const sg = segs(s);
  const dn = d => d === 'ins' ? L.ins : d === 'other' ? L.other : d;
  $('hB').hidden = $('hG').hidden = q;
  $('hB').innerHTML = q ? '' : sg.map(([d, c]) => `<i class="d-${d}" style="width:${(c / s.ops * 100).toFixed(2)}%" title="${dn(d)}: ${c}"></i>`).join('');
  $('hB').setAttribute('aria-label', q ? L.hidden : sg.map(([d, c]) => `${dn(d)} ${c}`).join(', '));
  $('hG').innerHTML = q ? '' : isMlir(s) ? sg.map(([d, c]) => `<span><i class="sw d-${d}"></i>${d === 'other' ? L.other : d} ${c}</span>`).join('') + `<span>· ${L.ops} ${s.ops}</span>`
    : `<span><i class="sw d-ins"></i>${s.ops} ${L.ins}</span><span>${L.insNote(s.file.endsWith('.ll') ? 'll' : 's')}</span>`;
  // IR or diff
  const can = diffOK(s);
  if (!can) view = 0;
  seg($('hV'), L.views, view, i => { view = i; safe(hero); });
  $('hV').children[1].disabled = !can;
  $('hN').parentElement.hidden = !(can && view === 1);
  document.querySelectorAll('#hIR .stg').forEach(el => { el.hidden = q || view === 1 || el.dataset.s !== cur; });
  $('hD').hidden = q || view !== 1;
  if (q) { $('hV').hidden = true; $('hN').parentElement.hidden = true; $('hC').textContent = ''; return; }
  $('hV').hidden = false;
  if (view === 1) diff(byName[s.input], s);
  else $('hC').textContent = !can && s.input !== 'kernel.mlir' && !isMlir(s) ? L.noDiffLang + ' ' + L.irCap(s.lines, s.file) : s.input === 'kernel.mlir' ? L.noDiffFirst + ' ' + L.irCap(s.lines, s.file) : L.irCap(s.lines, s.file);
}
const norm = l => $('hN').checked ? l.trim().replace(/%(?!c\d+\b|cst\b)[A-Za-z_]*\d*(?:_\d+)?\b/g, '%·').replace(/\^bb\d+/g, '^bb·').replace(/#map\d*/g, '#map·') : l.trim();
function diff(a, b) {
  const A = stageText(a.stage).replace(/\n+$/, '').split('\n'), B = stageText(b.stage).replace(/\n+$/, '').split('\n');
  const ka = A.map(norm), kb = B.map(norm), n = A.length, m = B.length;
  const T = new Uint16Array((n + 1) * (m + 1));
  for (let i = n - 1; i >= 0; i--) for (let j = m - 1; j >= 0; j--)
    T[i * (m + 1) + j] = ka[i] === kb[j] ? T[(i + 1) * (m + 1) + j + 1] + 1 : Math.max(T[(i + 1) * (m + 1) + j], T[i * (m + 1) + j + 1]);
  const out = []; let i = 0, j = 0, p = 0, q = 0, u = 0;
  while (i < n || j < m) {
    if (i < n && j < m && ka[i] === kb[j]) { out.push(['', B[j]]); i++; j++; u++; }
    else if (j < m && (i >= n || T[i * (m + 1) + j + 1] >= T[(i + 1) * (m + 1) + j])) { out.push(['add', B[j]]); j++; p++; }
    else { out.push(['del', A[i]]); i++; q++; }
  }
  $('hDh').innerHTML = `<span class="tag rec">${ru ? 'записано' : 'recorded'}</span> ${esc(L.diffH(a.stage, b.stage))}`;
  $('hDp').innerHTML = '<code>' + out.map(([c, t]) => `<span class="dl ${c}">${c === 'add' ? '+ ' : c === 'del' ? '− ' : '  '}${hl(t, 'mlir')}</span>`).join('') + '</code>';
  $('hC').textContent = L.diffSum(p, q, u);
}
$('hN').addEventListener('change', () => safe(hero));
$('hGate').addEventListener('click', e => { if (!e.target.closest('button')) return; peek = true; safe(hero); });
document.addEventListener('predicted', e => { if (e.detail === GATE) safe(hero); });
safe(hero);

/* predict: lines and arguments of the LLVM-dialect stage */
safe(() => {
  const a = byName['01_linalg'], b = byName['10_llvm_dialect'];
  if (!a || !b) { document.querySelectorAll('.rL1').forEach(el => { el.textContent = '?'; }); return; }
  document.querySelectorAll('.rL1').forEach(el => { el.textContent = a.lines; });
  $('pL1').textContent = a.lines; $('pL2').textContent = b.lines; $('pLx').textContent = Math.round(b.lines / a.lines);
  const sig = (stageText('10_llvm_dialect').match(/llvm\.func @relu_mm\(([^)]*)\)/) || [])[1] || '';
  $('pArgs').textContent = (sig.match(/%arg\d+/g) || []).length;
});

/* ---------- what each level shows ---------- */
const LV = ru ? ['linalg на тензорах', 'linalg на memref', 'циклы scf', 'vector', 'диалект llvm', 'ассемблер'] : ['linalg on tensors', 'linalg on memrefs', 'scf loops', 'vector', 'llvm dialect', 'assembly'];
const KR = ru ? [
  ['Это умножение матриц', 'yyppnn', 'linalg.matmul сообщает это одним словом. В циклах проход должен узнать узор из загрузок, умножения и сложения (распознавание идиом). После векторизации это vector.contract (стадия 06) или внешние произведения, которые ещё можно узнать. В LLVM остаются только fmuladd.', 'Нужно: вызову библиотеки, тайлингу, специфичному для matmul, матричным блокам.'],
  ['Какое измерение редуцируется', 'yyppnn', 'Это видно из iterator_types. В циклах анализ зависимостей должен показать, что все итерации по k читают и пишут один и тот же элемент C (глава 7). Ниже это просто цепочка сложений.', 'Нужно: распараллеливанию, тайлингу редукций, split-k.'],
  ['Где каждое значение лежит в памяти', 'nyyyyy', 'У тензоров нет адреса, и где они лежат, решает буферизация. Начиная с memref, каждая операция называет свой буфер.', 'Нужно: обновлению на месте, выносу из цикла, планированию памяти (глава 13).'],
  ['Порядок циклов и размеры тайлов', 'nnyyyy', 'В linalg они ещё не решены. У операции есть пространство итераций, но нет порядка циклов. Тайлинг записывает их как scf.for с шагами.', 'Нужно: модели локальности, автотюнингу (глава 12).'],
  ['Ширина векторов и блок регистров', 'nnnyyy', 'vector<8x32xf32> фиксирует регистровый блок. LLVM выбирает инструкции, а в ассемблере видны имена регистров.', 'Нужно: распределению регистров, выбору инструкций.'],
  ['Какие машинные инструкции', 'nnnnpy', 'В диалекте llvm операции и встроенные функции не зависят от машины (llvm.intr.fmuladd); llc выбирает vfmadd231ps на регистрах zmm для своего процессора.', 'Нужно: планированию инструкций, модели производительности ядра.'],
] : [
  ['This is a matrix product', 'yyppnn', 'linalg.matmul says it in one word. In loops a pass must recognise the pattern of loads, a multiply and an add (idiom recognition). After vectorisation it is a vector.contract (stage 06) or outer products, which are still recognisable. In LLVM only fmuladd intrinsics are left.', 'Needed by: a library call, matmul-specific tiling, matrix units.'],
  ['Which dimension is a reduction', 'yyppnn', 'iterator_types say it. In loops, dependence analysis has to show that every iteration of k reads and writes the same element of C (chapter 7). Lower down it is a chain of adds.', 'Needed by: parallelisation, tiling a reduction, split-k.'],
  ['Where each value lives in memory', 'nyyyyy', 'Tensors have no address, and bufferisation decides where they live. From memrefs on, every op names its buffer.', 'Needed by: in-place updates, hoisting, memory planning (chapter 13).'],
  ['Loop order and tile sizes', 'nnyyyy', 'Linalg has not decided them yet. The op has an iteration space but no loop order. Tiling writes them down as scf.for loops with steps.', 'Needed by: a locality model, autotuning (chapter 12).'],
  ['Vector width and register blocks', 'nnnyyy', 'vector<8x32xf32> fixes the register block. LLVM picks the instructions, and the assembly names the registers.', 'Needed by: register allocation, instruction selection.'],
  ['Which machine instructions', 'nnnnpy', 'The llvm dialect has target-neutral operations and intrinsics (llvm.intr.fmuladd); llc picks vfmadd231ps on zmm registers for its CPU.', 'Needed by: instruction scheduling, a performance model of the kernel.'],
];
let kr = 1;
function kgrid() {
  const C = {y: 'yes', p: 'part', n: 'no'}, W = ru ? {y: 'явно', p: 'анализом', n: 'нет'} : {y: 'explicit', p: 'by analysis', n: 'no'};
  $('kT').querySelector('thead').innerHTML = `<tr><th>${ru ? 'Факт' : 'Fact'}</th>${LV.map(l => `<th>${l}</th>`).join('')}</tr>`;
  $('kT').querySelector('tbody').innerHTML = KR.map((r, i) => `<tr class="${i === kr ? 'on' : ''}" data-i="${i}"><td><button type="button" class="kb" data-i="${i}" aria-pressed="${i === kr}">${r[0]}</button></td>${[...r[1]].map((c, j) => `<td><span class="kc ${C[c]}" title="${LV[j]}: ${W[c]}" aria-label="${LV[j]}: ${W[c]}"></span></td>`).join('')}</tr>`).join('');
  const r = KR[kr];
  $('kD').innerHTML = `<b>${r[0]}</b><p style="margin:6px 0">${esc(r[2])}</p><p class="m" style="margin:0">${esc(r[3])}</p>`;
}
const kpick = e => { const tr = e.target.closest('tr[data-i]'); if (!tr) return; const kb = !!e.target.closest('.kb'); kr = +tr.dataset.i; kgrid(); if (kb) $('kT').querySelector(`.kb[data-i="${kr}"]`)?.focus(); };
$('kT').addEventListener('click', kpick);
safe(kgrid);

/* ---------- dialects across the stages ---------- */
safe(() => {
  const ms = ST.filter(isMlir), rows = [...usedD, 'other'];
  if (!ms.length) { $('lfT').innerHTML = `<p class="m">${MISSING}</p>`; return; }
  const val = (s, d) => d === 'other' ? other(s) : +s[d] || 0;
  const mx = Math.max(...ms.flatMap(s => rows.map(d => val(s, d))), 1);
  $('lfT').innerHTML = `<table><thead><tr><th style="writing-mode:horizontal-tb;transform:none"></th>${ms.map(s => `<th>${s.stage}</th>`).join('')}</tr></thead><tbody>`
    + `<tr class="pth-row"><td></td>${ms.map(s => `<td><span class="pth ${s.path}" style="display:inline-block" title="${esc(L.path[s.path])}"></span></td>`).join('')}</tr>`
    + rows.map(d => `<tr><td>${d === 'other' ? L.other : d}</td>${ms.map(s => { const v = val(s, d); if (!v) return '<td><span class="z">·</span></td>'; const z = Math.round(6 + 14 * Math.log(v + 1) / Math.log(mx + 1)); return `<td><span class="cell"><i class="d-${d}" style="width:${z}px;height:${z}px"></i>${v}</span></td>`; }).join('')}</tr>`).join('')
    + '</tbody></table>';
});

/* ---------- anatomy of an operation ---------- */
const AN = [
  ['#map = affine_map<(d0, d1) -> (d1)>\n#map1 = affine_map<(d0, d1) -> (d0, d1)>', 'alias'], ['\n…\n', null],
  ['%2', 'result'], [' = ', null], ['linalg.generic', 'name'], [' {', null], ['indexing_maps = [#map, #map1]', 'maps'], [',\n                     ', null],
  ['iterator_types = ["parallel", "parallel"]', 'iters'], ['}\n    ', null], ['ins(%arg2 : tensor<256xf32>)', 'ins'], [' ', null], ['outs(%1 : tensor<256x256xf32>)', 'outs'], [' ', null], ['{', 'region'], ['\n', null],
  ['^bb0(%in: f32, %out: f32):', 'block'], ['\n  ', null], ['%3 = arith.addf %out, %in : f32', 'body'], ['\n  %4 = arith.maximumf %3, ', null], ['%cst', 'capture'], [' : f32\n  ', null],
  ['linalg.yield %4 : f32', 'yield'], ['\n', null], ['}', 'region'], [' ', null], ['-> tensor<256x256xf32>', 'type'],
];
const AD = ru ? {
  alias: ['Псевдонимы атрибутов', 'Принтер выносит повторяющиеся атрибуты в начало файла и даёт им имена (#map, #map1). Это только запись, и #map обозначает affine_map<(d0, d1) -> (d1)>.'],
  result: ['Результат', 'SSA-значение, которое определяет операция. На тензорах generic возвращает новый тензор. После буферизации (стадия 03) результата нет, и операция пишет в буфер.'],
  name: ['Имя операции', 'диалект.операция. Диалект linalg задаёт её смысл, верификатор и печатную форму. Без этого диалекта mlir-opt прочитал бы её только в общей записи.'],
  maps: ['Атрибут: отображения индексов', 'По одному affine_map на операнд: из индексов цикла (d0, d1) в индексы элемента. Смещение читается по (d1), один и тот же элемент для всех строк, и так выражается расширение формы (broadcast). Атрибуты известны при компиляции и хранятся в операции, а не вычисляются.'],
  iters: ['Атрибут: типы итераторов', 'Оба измерения parallel. Разные (d0, d1) пишут разные элементы результата, и их можно выполнять в любом порядке и параллельно.'],
  ins: ['Входные операнды', 'Значения, которые читает операция, с их типами. Тензор смещения tensor<256xf32>.'],
  outs: ['Выходной операнд (назначение)', 'Тензор, из которого строится результат: его форма и начальные значения. Здесь это результат matmul, и тело читает его как %out. В стиле передачи назначения результат при буферизации может занять буфер этого операнда.'],
  region: ['Регион', 'Операция содержит регион с вложенным кодом. У generic один регион с одним блоком, который описывает, что сделать с одним элементом.'],
  block: ['Блок и его аргументы', 'Блок начинается меткой ^bb0 и аргументами, по одному скаляру на операнд (%in из смещения, %out из назначения). Через них тело получает элементы, не зная о циклах.'],
  body: ['Операция другого диалекта', 'Внутри тела работают операции arith над f32. Диалекты свободно смешиваются в одном модуле, и linalg описывает обход, а arith — арифметику.'],
  capture: ['Значение снаружи региона', '%cst определён выше, в функции. Регион generic не изолирован от окружения и может читать внешние значения; регион func.func изолирован.'],
  yield: ['Терминатор', 'Каждый блок кончается терминатором. linalg.yield отдаёт значение элемента результата.'],
  type: ['Тип результата', 'В tensor<256x256xf32> форма и тип элемента известны статически. Типы тоже определяются диалектами. tensor, memref и vector — встроенные типы (builtin), а !llvm.ptr — тип диалекта llvm.'],
} : {
  alias: ['Attribute aliases', 'The printer moves repeated attributes to the top of the file and names them (#map, #map1). This is notation only, and #map stands for affine_map<(d0, d1) -> (d1)>.'],
  result: ['Result', 'The SSA value the operation defines. On tensors the generic returns a new tensor. After bufferisation (stage 03) it has no result and writes into a buffer instead.'],
  name: ['Operation name', 'dialect.operation. The linalg dialect defines its meaning, its verifier and its pretty form. An mlir-opt without that dialect could read it only in the generic syntax.'],
  maps: ['Attribute: indexing maps', 'One affine_map per operand, from the loop indices (d0, d1) to the element\'s indices. The bias is read at (d1), the same element for every row, and this is the broadcast. Attributes are compile-time data stored in the operation, not computed.'],
  iters: ['Attribute: iterator types', 'Both dimensions are parallel. Different (d0, d1) write different elements of the result, so they may run in any order, or at once.'],
  ins: ['Input operands', 'The values the operation reads, with their types. The bias is a tensor<256xf32>.'],
  outs: ['Output operand (destination)', 'The tensor the result is built from: its shape and initial values. Here it is the matmul\'s result, which the body reads as %out. In destination-passing style, bufferisation may give the result this operand\'s buffer.'],
  region: ['Region', 'The operation holds a region, nested code. A generic has one region with one block, which says what to do with one element.'],
  block: ['Block and its arguments', 'A block starts with a label, ^bb0, and arguments, one scalar per operand (%in from the bias, %out from the destination). Through them the body receives elements without knowing about loops.'],
  body: ['An operation of another dialect', 'The body uses arith operations on f32. Dialects mix freely in one module, with linalg describing the traversal and arith the arithmetic.'],
  capture: ['A value from outside the region', '%cst is defined above, in the function. A generic\'s region is not isolated from above and may read outer values; the region of a func.func is isolated.'],
  yield: ['Terminator', 'Every block ends with a terminator. linalg.yield hands back the value of the result\'s element.'],
  type: ['Result type', 'In tensor<256x256xf32> the shape and the element type are static. Types come from dialects too. tensor, memref and vector are builtin types, and !llvm.ptr belongs to the llvm dialect.'],
};
let an = 'maps';
function anatomy() {
  $('anP').innerHTML = AN.map(([t, k]) => k ? `<span class="pt${k === an ? ' on' : ''}" data-k="${k}" tabindex="0" role="button" aria-pressed="${k === an}">${hl(t, 'mlir')}</span>` : hl(t, 'mlir')).join('');
  const d = AD[an]; $('anD').innerHTML = `<b>${esc(d[0])}</b><p style="margin:6px 0 0">${esc(d[1])}</p>`;
}
const anPick = e => { const p = e.target.closest('.pt'); if (!p) return; an = p.dataset.k; anatomy(); const n = document.querySelector(`#anP .pt[data-k="${an}"]`); n && n.focus(); };
$('anP').addEventListener('click', anPick);
$('anP').addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); anPick(e); } });
safe(anatomy);

/* ---------- indexing maps ---------- */
const IX = [
  {k: 'matmul', it: ['parallel', 'parallel', 'reduction'], ops: [['A', 'ins', [4, 4], d => [d[0], d[2]], '(d0, d2)'], ['B', 'ins', [4, 4], d => [d[2], d[1]], '(d2, d1)'], ['C', 'outs', [4, 4], d => [d[0], d[1]], '(d0, d1)']], body: 'C[d0,d1] += A[d0,d2] × B[d2,d1]'},
  {k: ru ? 'смещение + relu' : 'bias + relu', it: ['parallel', 'parallel'], ops: [['bias', 'ins', [4], d => [d[1]], '(d1)'], ['C', 'outs', [4, 4], d => [d[0], d[1]], '(d0, d1)']], body: 'C[d0,d1] = max(C[d0,d1] + bias[d1], 0)'},
  {k: 'fill', it: ['parallel', 'parallel'], ops: [['zero', 'ins', [], d => [], '()'], ['C', 'outs', [4, 4], d => [d[0], d[1]], '(d0, d1)']], body: 'C[d0,d1] = zero'},
  {k: 'transpose', it: ['parallel', 'parallel'], ops: [['X', 'ins', [4, 4], d => [d[1], d[0]], '(d1, d0)'], ['Y', 'outs', [4, 4], d => [d[0], d[1]], '(d0, d1)']], body: 'Y[d0,d1] = X[d1,d0]'},
  {k: ru ? 'максимум строки' : 'row max', it: ['parallel', 'reduction'], ops: [['X', 'ins', [4, 4], d => [d[0], d[1]], '(d0, d1)'], ['m', 'outs', [4], d => [d[0]], '(d0)']], body: 'm[d0] = max(m[d0], X[d0,d1])'},
];
let ixo = 0, ixd = [0, 0, 0], timer = null;
seg($('ixO'), IX.map(o => o.k), 0, i => { ixo = i; ixd = [0, 0, 0]; stop(); ixDraw(); });
function ixDraw() {
  const o = IX[ixo], R = o.it.length, dn = Array.from({length: R}, (_, i) => 'd' + i).join(', ');
  $('ixM').textContent = `indexing_maps = [\n${o.ops.map((p, i) => `  affine_map<(${dn}) -> ${p[4]}>${i < o.ops.length - 1 ? ',' : ' '}   // ${p[0]} (${p[1]})`).join('\n')}\n]\niterator_types = [${o.it.map(t => `"${t}"`).join(', ')}]`;
  $('ixS').innerHTML = o.it.map((t, i) => `<div class="sl"><label for="ix${i}">d${i}</label><input type="range" id="ix${i}" min="0" max="3" value="${ixd[i]}"><output>${ixd[i]}</output></div>`).join('');
  o.it.forEach((_, i) => $('ix' + i).addEventListener('input', e => { ixd[i] = +e.target.value; stop(); ixDraw(); }));
  const d = ixd.slice(0, R), lin = d.reduce((a, v) => a * 4 + v, 0);
  // output cells written so far (lexicographic order, last index fastest)
  const done = new Set(); for (let x = 0; x <= lin; x++) { const dd = []; let y = x; for (let i = R - 1; i >= 0; i--) { dd[i] = y % 4; y = Math.floor(y / 4); } done.add(o.ops[o.ops.length - 1][3](dd).join()); }
  $('ixG').innerHTML = o.ops.map(([n, io, sh, f, mt]) => {
    const at = f(d).join(), out = io === 'outs';
    const rows = sh.length === 2 ? sh[0] : 1, cols = sh.length === 2 ? sh[1] : sh.length === 1 ? sh[0] : 1;
    let cells = '';
    for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
      const key = sh.length === 2 ? `${r},${c}` : sh.length === 1 ? String(c) : '';
      cells += `<span class="${key === at ? (out ? 'wr' : 'rd') : out && done.has(key) ? 'done' : ''}"></span>`;
    }
    return `<div class="opd"><span class="lbl">${n}<small>${io} · ${mt}</small></span><div class="gr" style="grid-template-columns:repeat(${cols},24px)">${cells}</div></div>`;
  }).join('');
  const red = o.it.map((t, i) => t === 'reduction' ? 'd' + i : null).filter(Boolean);
  $('ixC').innerHTML = `<span class="it">${o.it.map((t, i) => `<span class="${t === 'reduction' ? 'r' : 'p'}">d${i}=${d[i]}</span>`).join(' ')}</span> · <code>${esc(o.body)}</code><br>` + (red.length
    ? (ru ? `Вдоль ${red.join(', ')} все итерации пишут в один и тот же элемент выхода (синий), поэтому это измерение — редукция. Её нельзя раздать потокам без отдельного сложения частичных сумм.` : `Along ${red.join(', ')} every iteration writes the same output element (blue), so the dimension is a reduction. It cannot be split across threads without combining partial results.`)
    : (ru ? 'Все измерения параллельные, потому что каждая точка пространства пишет свой элемент выхода. Жёлтым показано, что читается.' : 'Every dimension is parallel, because each point of the space writes its own output element. Yellow is what is read.'));
}
function step() { const R = IX[ixo].it.length; for (let i = R - 1; i >= 0; i--) { if (ixd[i] < 3) { ixd[i]++; break; } ixd[i] = 0; } ixDraw(); }
function stop() { if (timer) { clearInterval(timer); timer = null; } $('ixP').textContent = ru ? 'Пуск' : 'Play'; }
$('ixN').textContent = ru ? 'Следующая итерация' : 'Next iteration';
$('ixN').onclick = () => { stop(); step(); };
$('ixP').onclick = () => { if (timer) return stop(); if (RM) { step(); return; } timer = setInterval(() => safe(step), 380); $('ixP').textContent = ru ? 'Стоп' : 'Stop'; };
stop();
safe(ixDraw);

/* The toy compiler's graph as linalg on tensors. This generator is the chapter's own (toyc.js has
   no MLIR back end). softmax and mean are decomposed first; with fuse on, each kernel of TC.fuse
   becomes one linalg.generic (after a linalg.matmul or linalg.transpose when the kernel has one). */
function toLinalg(TC, g0, opt = {}) {
  let g = TC.decompose(g0).g;
  g = opt.fuse ? TC.fuse(g).g : TC.unfused(g);
  const N = g.nodes, ks = TC.kernels(g);
  const ty = s => s.length ? `tensor<${s.join('x')}xf32>` : 'f32';
  const fmt = v => { let s = String(+Math.fround(v).toPrecision(7)); if (!/[.eE]/.test(s)) s += '.0'; if (/e/.test(s) && !/\./.test(s.split('e')[0])) s = s.replace('e', '.0e'); return s.replace('e+', 'e+').replace(/e(\d)/, 'e+$1'); };
  // names: inputs keep their own; computed values their program name when it is unique
  const cnt = {}; N.forEach(n => { if (n.name) cnt[n.name] = (cnt[n.name] || 0) + 1; });
  const ok = s => /^[A-Za-z_][\w$.]*$/.test(s) && !/^(t|in|out|e|init|cst|v)\d+$/.test(s);
  const nm = id => { const n = N[id]; return n.name && cnt[n.name] === 1 && ok(n.name) ? '%' + n.name : '%v' + id; };
  const consts = new Map(), head = [], body = [];
  const cst = v => { const k = fmt(v); if (!consts.has(k)) { const c = '%cst' + consts.size; consts.set(k, c); head.push(`  ${c} = arith.constant ${k} : f32`); } return consts.get(k); };
  const NINF = () => { if (!consts.has('-inf')) { const c = '%cst' + consts.size; consts.set('-inf', c); head.push(`  ${c} = arith.constant 0xFF800000 : f32  // -inf`); } return consts.get('-inf'); };
  let tmp = 0, maps = [];
  const mapOf = (ins, outRank) => { const d = Array.from({length: outRank}, (_, i) => 'd' + i).join(', '); return `affine_map<(${d}) -> (${ins.join(', ')})>`; };
  // the indexing map of an operand of shape s read in an iteration space of shape S (numpy broadcasting)
  const operandMap = (s, S) => { const off = S.length - s.length; return mapOf(s.map((x, i) => x === 1 && S[i + off] !== 1 ? '0' : 'd' + (i + off)), S.length); };
  // scalar body of one node; env maps node id to the SSA value holding its element
  function scalar(n, env, lines) {
    const a = n.args.map(x => N[x].op === 'const' ? cst(N[x].value) : env[x]);
    const t = () => '%t' + (tmp++);
    const op = (o, ...xs) => { const r = t(); lines.push(`${r} = ${o} ${xs.join(', ')} : f32`); return r; };
    switch (n.op) {
      case 'add': return op('arith.addf', a[0], a[1]);
      case 'sub': return op('arith.subf', a[0], a[1]);
      case 'mul': return op('arith.mulf', a[0], a[1]);
      case 'div': return op('arith.divf', a[0], a[1]);
      case 'neg': return op('arith.negf', a[0]);
      case 'relu': return op('arith.maximumf', a[0], cst(0));
      case 'exp': case 'log': case 'tanh': case 'sqrt': return op('math.' + n.op, a[0]);
      case 'sigmoid': { const e = op('math.exp', op('arith.negf', a[0])); return op('arith.divf', cst(1), op('arith.addf', cst(1), e)); }
      case 'gelu': { const x = a[0], x3 = op('arith.mulf', op('arith.mulf', x, x), x), in_ = op('arith.addf', x, op('arith.mulf', cst(0.044715), x3));
        const th = op('math.tanh', op('arith.mulf', cst(0.7978846), in_)); return op('arith.mulf', op('arith.mulf', cst(0.5), x), op('arith.addf', cst(1), th)); }
    }
    throw new Error('no scalar form for ' + n.op);
  }
  const outVal = {};  // node id -> SSA tensor value
  const val = id => N[id].op === 'input' || N[id].op === 'param' ? '%' + N[id].name : outVal[id];
  const stats = {generic: 0, matmul: 0, fill: 0, transpose: 0, empty: 0};
  function empty(S, tag) { stats.empty++; const e = '%e' + tag; body.push(`  ${e} = tensor.empty() : ${ty(S)}`); return e; }
  // one linalg.generic computing `ids` (elementwise nodes, then at most one reduction) in one loop nest
  function generic(ids) {
    const inK = new Set(ids), last = N[ids[ids.length - 1]], red = TC.isRed(last.op) ? last : null;
    const S = red ? N[red.args[0]].shape : last.shape;
    const ext = [...new Set(ids.flatMap(i => N[i].args).filter(a => !inK.has(a) && N[a].op !== 'const'))];
    const env = {}, args = ext.map((x, i) => '%in' + (tmp++));
    ext.forEach((x, i) => { env[x] = args[i]; });
    const out = '%out' + (tmp++), lines = [];
    for (const i of ids) {
      const n = N[i];
      if (n === red) {
        const r = '%t' + (tmp++);
        lines.push(`${r} = ${n.op === 'max' ? 'arith.maximumf' : 'arith.addf'} ${env[n.args[0]]}, ${out} : f32`);
        env[i] = r;
      } else env[i] = scalar(n, env, lines);
    }
    const res = nm(last.id), outS = last.shape;
    const iters = S.map((_, d) => red && d === red.axis ? '"reduction"' : '"parallel"');
    const imaps = ext.map(x => operandMap(N[x].shape, S));
    const omap = red ? mapOf(S.map((_, d) => d === red.axis ? '0' : 'd' + d), S.length) : operandMap(outS, S);
    let init = empty(outS, last.id);
    if (red) { stats.fill++; const f = '%init' + last.id; body.push(`  ${f} = linalg.fill ins(${red.op === 'max' ? NINF() : cst(0)} : f32) outs(${init} : ${ty(outS)}) -> ${ty(outS)}`); init = f; }
    stats.generic++;
    const what = ids.map(i => N[i].op).join(' → ');
    body.push(`  // ${what}`);
    body.push(`  ${res} = linalg.generic {indexing_maps = [${[...imaps, omap].join(', ')}],`);
    body.push(`      iterator_types = [${iters.join(', ')}]}`);
    body.push(`      ${ext.length ? `ins(${ext.map(val).join(', ')} : ${ext.map(x => ty(N[x].shape)).join(', ')}) ` : ''}outs(${init} : ${ty(outS)}) {`);
    body.push(`  ^bb0(${[...args, out].map(a => a + ': f32').join(', ')}):`);
    lines.forEach(l => body.push('    ' + l));
    body.push(`    linalg.yield ${env[last.id]} : f32`);
    body.push(`  } -> ${ty(outS)}`);
    outVal[last.id] = res;
  }
  for (const k of ks) {
    const ids = k.nodes.slice();
    const rest = [];
    for (const i of ids) {
      const n = N[i];
      if (n.op === 'matmul') {
        const [a, b] = n.args, S = n.shape, e = empty(S, i), f = '%init' + i;
        stats.fill++; stats.matmul++;
        body.push(`  ${f} = linalg.fill ins(${cst(0)} : f32) outs(${e} : ${ty(S)}) -> ${ty(S)}`);
        body.push(`  ${nm(i)} = linalg.matmul ins(${val(a)}, ${val(b)} : ${ty(N[a].shape)}, ${ty(N[b].shape)}) outs(${f} : ${ty(S)}) -> ${ty(S)}`);
        outVal[i] = nm(i);
      } else if (n.op === 'transpose') {
        const a = n.args[0], e = empty(n.shape, i);
        stats.transpose++;
        body.push(`  ${nm(i)} = linalg.transpose ins(${val(a)} : ${ty(N[a].shape)}) outs(${e} : ${ty(n.shape)}) permutation = [1, 0]`);
        outVal[i] = nm(i);
      } else rest.push(i);
    }
    if (!rest.length) continue;
    // one generic for the kernel when only its last node leaves it; otherwise one generic per node
    const leaves = rest.filter(i => k.writes.includes(i));
    if (leaves.length === 1 && leaves[0] === rest[rest.length - 1]) generic(rest);
    else rest.forEach(i => generic([i]));
  }
  const ins = N.filter(n => n.op === 'input' || n.op === 'param');
  const outs = g.outputs;
  const sig = `func.func @model(${ins.map(n => `%${n.name}: ${ty(n.shape)}`).join(', ')}) -> ${outs.length === 1 ? ty(N[outs[0]].shape) : '(' + outs.map(o => ty(N[o].shape)).join(', ') + ')'} {`;
  const ret = `  return ${outs.map(val).join(', ')} : ${outs.map(o => ty(N[o].shape)).join(', ')}`;
  const text = [sig, ...head, ...body, ret, '}'].join('\n');
  return {text, stats, kernels: ks.length};
}

/* ---------- the toy compiler's graph in linalg ---------- */
const TCP = [
`${ru ? '# один полносвязный слой' : '# one dense layer'}
input x[64, 128]
param W[128, 256]
param b[256]
h = relu(x @ W + b)
output h`,
`${ru ? '# двухслойный перцептрон' : '# a two-layer perceptron'}
input x[32, 64]
param W1[64, 128]
param b1[128]
param W2[128, 10]
h = gelu(x @ W1 + b1)
y = softmax(h @ W2, axis=1)
output y`,
`${ru ? '# нормализация слоя по каждой строке' : '# layer normalisation over each row'}
input x[64, 256]
param g[256]
param s[256]
mu = mean(x, axis=1)
d = x - mu
v = mean(d * d, axis=1)
y = d / sqrt(v + 0.00001) * g + s
output y`,
`${ru ? '# одна голова внимания' : '# one attention head'}
input q[64, 32]
input k[64, 32]
input v[64, 32]
p = softmax(q @ k.T * 0.17677, axis=1)
o = p @ v
output o`];
let tcFuse = 0;
$('tcS').value = TCP[0];
seg($('tcP'), ru ? ['Полносвязный слой', 'Двухслойная сеть', 'Нормализация слоя', 'Голова внимания'] : ['Dense layer', 'Two-layer MLP', 'Layer norm', 'Attention head'], 0, i => { $('tcS').value = TCP[i]; safe(tcRun); });
seg($('tcF'), ru ? ['без слияния', 'со слиянием'] : ['unfused', 'fused'], 0, i => { tcFuse = i; safe(tcRun); });
function tcRun() {
  let g;
  try { g = TC.compile($('tcS').value); $('tcE').textContent = ''; }
  catch (e) { $('tcE').textContent = e.message; return; }
  const r = toLinalg(TC, g, {fuse: tcFuse === 1});
  $('tcO').textContent = r.text;
  $('tcK').innerHTML = [[r.stats.generic, 'linalg.generic'], [r.stats.matmul, 'linalg.matmul'], [r.stats.fill, 'linalg.fill'], [r.stats.transpose, 'linalg.transpose'], [r.text.split('\n').length, ru ? pl(r.text.split('\n').length, 'строка', 'строки', 'строк') : 'lines']]
    .map(a => `<div><b>${a[0]}</b>${a[1]}</div>`).join('');
}
$('tcS').addEventListener('input', () => safe(tcRun));
safe(tcRun);

/* ---------- bufferisation: in place or a new buffer ---------- */
const T256 = 'memref<256x256xf32>';
const BODY = '      …  // the bias and relu, as in stage 03';
const BZ = [
  {ret: [], fill: '%arg3', mm: '%arg3', gen: '%arg3', copy: null},
  {ret: ['%C'], fill: '%alloc', mm: '%alloc', gen: '%alloc', copy: null},
  {ret: ['%1'], fill: '%arg3', mm: '%arg3', gen: '%alloc', copy: ['%arg3', '%alloc']},
  {ret: ['%C', '%1'], fill: '%alloc', mm: '%alloc', gen: '%alloc_0', copy: ['%alloc', '%alloc_0']},
];
let bz = 0;
seg($('bzT'), ru ? ['только результат', '+ исходный %C', '+ результат matmul %1', '+ оба'] : ['only the result', '+ the original %C', '+ the matmul result %1', '+ both'], 0, i => { bz = i; safe(bzDraw); });
function bzDraw() {
  const b = BZ[bz], rets = ['%2', ...b.ret];
  const map = {'%C': '%arg3', '%1': b.mm, '%2': b.gen};
  const allocs = [...new Set([b.fill, b.gen].filter(x => x.startsWith('%alloc')))];
  const lines = [
    `func.func @f(%arg0: ${T256}, %arg1: ${T256}, %arg2: memref<256xf32>, %arg3: ${T256}) -> ${rets.length > 1 ? '(' + rets.map(() => T256).join(', ') + ')' : T256} {`,
    '  %cst = arith.constant 0.000000e+00 : f32'];
  if (b.fill !== '%arg3') lines.push(`  ${b.fill} = memref.alloc() alignment = 64 : ${T256}`);
  lines.push(`  linalg.fill ins(%cst : f32) outs(${b.fill} : ${T256})`);
  lines.push(`  linalg.matmul ins(%arg0, %arg1 : ${T256}, ${T256}) outs(${b.mm} : ${T256})`);
  if (b.copy) { lines.push(`  ${b.copy[1]} = memref.alloc() alignment = 64 : ${T256}`); lines.push(`  memref.copy ${b.copy[0]}, ${b.copy[1]} : ${T256} to ${T256}`); }
  lines.push(`  linalg.generic {indexing_maps = [#map, #map1], iterator_types = ["parallel", "parallel"]} ins(%arg2 : memref<256xf32>) outs(${b.gen} : ${T256}) {`, BODY, '  }');
  lines.push(`  return ${rets.map(r => map[r]).join(', ')} : ${rets.map(() => T256).join(', ')}`, '}');
  $('bzO').textContent = lines.join('\n');
  const cls = x => x === '%arg3' ? 'arg' : 'al';
  const row = (k, v, extra = '') => `<div class="r"><span>${k}</span><div class="bf"><span class="${cls(v)}">${v}</span>${extra}</div></div>`;
  $('bzV').innerHTML = row('%0 fill', b.fill) + row('%1 matmul', b.mm) + row('%2 generic', b.gen, b.copy ? `<span class="cp">${ru ? 'копия из' : 'copy of'} ${b.copy[0]}</span>` : '')
    + `<div class="r"><span>return</span><div class="bf">${rets.map(r => `<span class="${cls(map[r])}">${r} → ${map[r]}</span>`).join('')}</div></div>`;
  const C = ru ? [
    'Никто не читает старые значения, поэтому все три операции пишут на месте в буфер %C (%arg3), как в записанной стадии 03.',
    'Исходный %C ещё нужен, поэтому fill не может затереть его буфер и получает новый. Копировать не нужно, потому что fill не читает своё назначение.',
    'Результат matmul нужен и после generic, а generic читает своё назначение (%out). Поэтому generic получает новый буфер, и туда сначала копируется результат matmul.',
    'Действуют обе причины сразу. fill и matmul получают новый буфер, а generic — ещё один, с копией, и буферов становится три вместо одного.',
  ] : [
    'Nobody reads the old values, so all three ops write in place into %C\'s buffer (%arg3), as in the recorded stage 03.',
    'The original %C is still needed, so the fill may not overwrite its buffer and gets a new one. No copy is needed, because the fill does not read its destination.',
    'The matmul result is needed after the generic, and the generic reads its destination (%out). The generic therefore gets a new buffer, and the matmul result is copied into it first.',
    'Both reasons apply at once. The fill and the matmul get a new buffer, and the generic gets another one with a copy, so there are three buffers instead of one.',
  ];
  $('bzC').textContent = C[bz];
}
safe(bzDraw);

/* ---------- tiles of the transform schedule ---------- */
let tile = [5, 3], kk = 0;
function tiles() {
  const svg = $('tlG'), W = $('tlF').clientWidth, H = $('tlF').clientHeight;
  if (!W) return;
  const g = 12, lab = 22, s = Math.min((W - g - lab) / 2, (H - g - lab * 2) / 2), x0 = lab + (W - lab - 2 * s - g) / 2, y0 = lab;
  const ax = x0, ay = y0 + s + g, bx = x0 + s + g, by = y0, cx = bx, cy = ay, u = s / 256;
  const [ti, tj] = tile, K = kk * 8;
  let h = '';
  const box = (x, y, w, hh, f, extra = '') => `<rect x="${x}" y="${y}" width="${w}" height="${hh}" fill="${f}" ${extra}/>`;
  // the notebook design draws the matrices as rounded tiles of the card's next green, without frames
  const NB = document.documentElement.dataset.style === 'notebook';
  if (NB) h += [[ax, ay], [bx, by], [cx, cy]].map(([x, y]) => box(x, y, s, s, 'var(--card)', 'rx="6"')).join('');
  else h += box(ax, ay, s, s, 'var(--s2)', 'stroke="var(--ln)" stroke-width="3"') + box(bx, by, s, s, 'var(--s2)', 'stroke="var(--ln)" stroke-width="3"') + box(cx, cy, s, s, 'var(--s2)', 'stroke="var(--ln)" stroke-width="3"');
  // tile grid in C
  for (let r = 1; r < 32; r++) h += `<line x1="${cx}" x2="${cx + s}" y1="${cy + r * 8 * u}" y2="${cy + r * 8 * u}" stroke="var(--ln2)" stroke-width="1"/>`;
  for (let c = 1; c < 8; c++) h += `<line y1="${cy}" y2="${cy + s}" x1="${cx + c * 32 * u}" x2="${cx + c * 32 * u}" stroke="var(--ln2)" stroke-width="1"/>`;
  // panels
  if (NB) {
    // panels as a soft yellow band, the current blocks and the C tile as solid rounded marks
    const pan = 'fill="color-mix(in srgb,var(--y) 16%,transparent)" stroke="var(--y)" stroke-opacity=".55" stroke-width="1"';
    h += `<rect x="${ax}" y="${ay + ti * 8 * u}" width="${s}" height="${8 * u}" rx="2" ${pan}/>`;
    h += `<rect x="${bx + tj * 32 * u}" y="${by}" width="${32 * u}" height="${s}" rx="2" ${pan}/>`;
    h += box(ax + K * u, ay + ti * 8 * u, 8 * u, 8 * u, 'var(--y)', 'rx="2"');
    h += box(bx + tj * 32 * u, by + K * u, 32 * u, 8 * u, 'var(--y)', 'rx="2"');
    h += box(cx + tj * 32 * u, cy + ti * 8 * u, 32 * u, 8 * u, 'var(--b)', 'rx="2"');
  } else {
  h += box(ax, ay + ti * 8 * u, s, 8 * u, 'color-mix(in srgb,var(--y) 45%,transparent)');
  h += box(bx + tj * 32 * u, by, 32 * u, s, 'color-mix(in srgb,var(--y) 45%,transparent)');
  h += box(ax + K * u, ay + ti * 8 * u, 8 * u, 8 * u, 'var(--y)', 'stroke="var(--ln)" stroke-width="2"');
  h += box(bx + tj * 32 * u, by + K * u, 32 * u, 8 * u, 'var(--y)', 'stroke="var(--ln)" stroke-width="2"');
  h += box(cx + tj * 32 * u, cy + ti * 8 * u, 32 * u, 8 * u, 'var(--b)', 'stroke="var(--ln)" stroke-width="2"');
  }
  h += `<text x="${ax + s / 2}" y="${ay + s + 18 > H ? ay - 6 : ay + s + 18}" text-anchor="middle" class="ax">A 256×256</text>`;
  h += `<text x="${bx + s / 2}" y="${by - 6}" text-anchor="middle" class="ax">B 256×256</text>`;
  h += `<text x="${cx + s / 2}" y="${cy + s + 18}" text-anchor="middle" class="ax">${W < 520 ? 'C' : `C · ${ru ? 'тайл' : 'tile'} [${ti * 8}:${ti * 8 + 8}, ${tj * 32}:${tj * 32 + 32}]`}</text>`;
  h += `<rect x="${cx}" y="${cy}" width="${s}" height="${s}" fill="transparent" style="cursor:pointer" data-c="1" tabindex="0" role="button" aria-label="${ru ? 'Тайл C: стрелки выбирают другой' : 'C tile: the arrow keys pick another'}"/>`;
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  svg.innerHTML = h;
  svg.onclick = e => {
    const r = svg.getBoundingClientRect(), x = e.clientX - r.left - cx, y = e.clientY - r.top - cy;
    if (x < 0 || y < 0 || x > s || y > s) return;
    tile = [Math.min(31, Math.floor(y / u / 8)), Math.min(7, Math.floor(x / u / 32))]; safe(tiles);
  };
  svg.onkeydown = e => {
    const d = {ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1]}[e.key];
    if (!d || !e.target.closest('[data-c]')) return;
    e.preventDefault(); tile = [Math.max(0, Math.min(31, tile[0] + d[0])), Math.max(0, Math.min(7, tile[1] + d[1]))]; safe(tiles);
    svg.querySelector('[data-c]')?.focus();
  };
  $('tlKo').textContent = kk;
  $('tlV').innerHTML = [[256, ru ? 'тайлов 8 × 32 в C' : '8 × 32 tiles in C'], [32, ru ? 'шагов k по 8 на тайл' : 'k steps of 8 per tile'], [8 * 8 * 2, ru ? 'FMA на 512-битных регистрах zmm за шаг k' : 'FMAs on 512-bit zmm registers per k step'], [16, ru ? 'регистров zmm под аккумулятор' : 'zmm registers hold the accumulator']]
    .map(a => `<div><b>${a[0]}</b>${a[1]}</div>`).join('');
  $('tlC').innerHTML = `<span class="tag mod">${ru ? 'модель' : 'model'}</span> ` + (ru
    ? `Шаг k = ${kk}: блок A [${ti * 8}:${ti * 8 + 8}, ${K}:${K + 8}] (8 × 8) и блок B [${K}:${K + 8}, ${tj * 32}:${tj * 32 + 32}] (8 × 32) дают восемь внешних произведений. Каждое добавляет к аккумулятору 8 строк по 32 числа. Строка из 32 float занимает два 512-битных регистра по 16 чисел, отсюда 8 × 8 × 2 = 128 FMA за шаг и 8 × 2 = 16 регистров под аккумулятор. Нажмите на C, чтобы выбрать другой тайл.`
    : `k step ${kk}: the A block [${ti * 8}:${ti * 8 + 8}, ${K}:${K + 8}] (8 × 8) and the B block [${K}:${K + 8}, ${tj * 32}:${tj * 32 + 32}] (8 × 32) make eight outer products. Each adds 8 rows of 32 numbers to the accumulator. A row of 32 floats fills two 512-bit registers of 16, hence 8 × 8 × 2 = 128 FMAs per step and 8 × 2 = 16 registers for the accumulator. Click C to pick another tile.`);
}
$('tlK').addEventListener('input', e => { kk = +e.target.value; safe(tiles); });
new ResizeObserver(() => safe(tiles)).observe($('tlF'));
safe(tiles);

/* ---------- recorded runs ---------- */
safe(() => {
  if (!RUNS.length) { $('rcB').innerHTML = `<p class="m">${MISSING}</p>`; return; }
  const name = ru ? {naive_loops: 'наивные циклы', tiled_vectorized: 'тайлы + векторы', tiled_vectorized_hoisted: 'тайлы + векторы + вынос'} : {naive_loops: 'naive loops', tiled_vectorized: 'tiled + vectorised', tiled_vectorized_hoisted: 'tiled + vectorised + hoisted'};
  bars($('rcB'), RUNS.map(r => ({label: name[r.variant] || r.variant, value: r.gflops, text: nf(r.gflops, r.gflops < 10 ? 2 : 1), cls: r.variant === 'naive_loops' ? '' : 'lo'})));
  const R = Object.fromEntries(RUNS.map(r => [r.variant, r]));
  const a = R.naive_loops, b = R.tiled_vectorized, c = R.tiled_vectorized_hoisted, allOk = [a, b, c].every(r => r.status === "ok");
  $('rcC').innerHTML = `<span class="tag rec">${ru ? 'записано' : 'recorded'}</span> ` + (ru
    ? `${nf(a.reps)} ${pl(+a.reps, 'вызов', 'вызова', 'вызовов')} на одном ядре процессора, одно измерение (не медиана). Мс на вызов: ${[a, b, c].map(r => nf(r.ms_per_call, 3)).join('; ')}. Контрольная сумма совпадает с numpy до ${Number(c.rel_err).toExponential(1).replace('.', ',')} во всех трёх${allOk ? '' : ` (${[a, b, c].map(r => r.status).join(', ')})`}.`
    : `${a.reps} calls on one core, one run (not a median). Milliseconds per call: ${[a, b, c].map(r => nf(r.ms_per_call, 3)).join(', ')}. The checksum agrees with numpy to ${Number(c.rel_err).toExponential(1)} in all three${allOk ? '' : ` (${[a, b, c].map(r => r.status).join(', ')})`}.`);
  const asm = ASM[0] || {}, zOnly = +asm.fma_ymm === 0 && +asm.fma_xmm === 0;
  $('rcK').innerHTML = [['×' + nf(b.gflops / a.gflops, 0), ru ? 'тайлы и векторы против наивных циклов' : 'tiled and vectorised over naive'], ['×' + nf(c.gflops / b.gflops, 2), ru ? 'вынос аккумулятора' : 'hoisting the accumulator'], [asm.fma_zmm ?? '–', ru ? 'FMA на zmm в ассемблере' : 'zmm FMAs in the assembly']]
    .map(x => `<div><b>${x[0]}</b>${x[1]}</div>`).join('');
  $('rcM').textContent = ru
    ? `mlir-opt: ${(META.mlir_opt_version || '').replace(/\.$/, '')}; llc -mcpu=${META.llc_host_cpu || ''}; запуск: ${(META.runner || '').replace(/pinned to CPU (\d+)/, 'привязан к процессору $1')}.`
    : `mlir-opt: ${(META.mlir_opt_version || '').replace(/\.$/, '')}; llc -mcpu=${META.llc_host_cpu || ''}; run: ${META.runner || ''}.`;
  $('rcF').innerHTML = ru
    ? `Модель тайла выше даёт 8 × 8 × 2 = 128 FMA на шаг k. В записанном ассемблере функции <code>relu_mm</code> их <b>${asm.fma_zmm}</b>, ${zOnly ? 'все на 512-битных регистрах zmm' : `на 512-битных регистрах zmm, ${asm.fma_ymm} на ymm и ${asm.fma_xmm} на xmm`}. Весь шаг k развёрнут и встречается один раз <span class="tag rec">записано</span>. Код, который выполнил JIT в замерах, не сохранялся; что он делает тот же выбор, видно лишь косвенно, по скорости.`
    : `The tile model above gives 8 × 8 × 2 = 128 FMAs per k step. The recorded assembly of <code>relu_mm</code> contains <b>${asm.fma_zmm}</b> FMAs, ${zOnly ? 'all on 512-bit zmm registers' : `on 512-bit zmm registers, with ${asm.fma_ymm} on ymm and ${asm.fma_xmm} on xmm`}. That is one k step, fully unrolled, and it appears once <span class="tag rec">recorded</span>. The code the JIT ran in the timings was not dumped; that it makes the same choice is inferred only from its speed.`;
});
}
