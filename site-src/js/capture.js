/* Chapter 2: from model to graph. A small Python subset, interpreted on the page, run under six
   capture mechanisms (eager, torch.jit.trace, torch.fx.symbolic_trace, jax.make_jaxpr, TorchDynamo,
   torch.export) with stand-in values that record operations into graphs the toy compiler can draw.
   Widgets: the live tracer (hero), what a stand-in knows, loops unrolled or kept as an operation,
   Dynamo's rewritten function, a guard and cache simulator, export with symbolic dimensions, and
   the comparison table, every cell of which is computed by running the tracer.

   Built in this script on top of window.TC (toyc.js has none of it): the Python-subset lexer,
   parser and interpreter, the capture modes, guards and symbolic sizes, graph breaks, the cond and
   fori_loop operations with subgraphs, graph replay, and printing a captured graph as a toy program.
   The tensor arithmetic of the toy operations is TC.run on one-node graphs, so numbers agree with
   the toy compiler's reference interpreter. */
{
const G0 = window.G || {lang: 'en'}, TC = window.TC;
const ru = G0.lang === 'ru';

/* ================= messages ================= */
const M = ru ? {
  tooBig: 'Граф слишком велик для этой страницы (больше 600 узлов).', steps: 'Слишком много шагов: бесконечный цикл?', depth: 'Слишком глубокая рекурсия.',
  noFn: 'В программе нет функции: напишите def model(...).', args: n => `Функция ждёт ${n} ${(G0.pl || ((k, a, b, c) => c))(n, 'аргумент', 'аргумента', 'аргументов')}, а в строке вызова их другое число.`,
  trWarnBool: 'TracerWarning: тензор превращён в bool Python; трасса запомнит выбранную ветвь как константу.',
  trWarnNum: 'TracerWarning: тензор превращён в число Python; дальше оно войдёт в трассу константой.',
  bakeBranch: b => `ветвь выбрана при трассировке (${b ? 'True' : 'False'}); вторая ветвь в граф не попала`,
  bakeNum: v => `значение ${v} вошло в граф как константа`,
  sideT: 'побочный эффект: выполнен один раз, при трассировке; в графе его нет',
  sideE: 'побочный эффект: в экспортированный граф не входит',
  brJump: 'разрыв графа: generic_jump TensorVariable() — переход зависит от значения тензора',
  brItem: 'разрыв графа: Tensor.item — значение уходит из графа в Python',
  brPrint: 'разрыв графа: print нельзя записать в граф',
  pyGap: 'граф сейчас не открыт: print выполняется в Python до следующего графа, лишнего разрыва нет',
  unroll: n => `цикл развёрнут: ${n} ${(G0.pl || ((k, a, b, c) => c))(n, 'проход', 'прохода', 'проходов')}, в графе цикла нет`,
  guardInt: (n, v) => `охранное условие: ${n} == ${v}`, guardGlob: (n, v) => `охранное условие: глобальная ${n} == ${v}`, guardFloat: (n, v) => `охранное условие: ${n} == ${v} (число специализировано)`,
  guardSym: t => `решение по размеру: охранное условие ${t}`,
  specInt: (n, v) => `целый аргумент ${n} = ${v} специализирован: вошёл в граф константой`,
  unbacked: 'значение неизвестно при экспорте: символ u0 (unbacked)',
  condNo: m => `cond здесь не поддержан: ${m === 'trace' ? 'torch.jit.trace' : 'torch.fx'} не понимает операций высшего порядка (torch.cond рассчитан на torch.compile и torch.export)`,
  loopNo: 'fori_loop есть только в JAX (jax.lax.fori_loop); у PyTorch есть прототип while_loop, на этой странице он не моделируется',
  condShape: 'ветви cond возвращают разные формы',
  condBreak: 'внутри ветви cond разрыв графа недопустим: ветви должны захватываться целиком',
  breakEx: 'torch.export: разрыв графа здесь — ошибка; экспорт выдаёт один граф или ничего',
  viol: 'нарушение ограничения',
} : {
  tooBig: 'The graph is too large for this page (over 600 nodes).', steps: 'Too many steps: an infinite loop?', depth: 'Recursion too deep.',
  noFn: 'The program has no function: write def model(...).', args: n => `The function takes ${n} arguments; the call line passes a different number.`,
  trWarnBool: 'TracerWarning: a tensor was converted to a Python bool; the trace keeps the branch taken as a constant.',
  trWarnNum: 'TracerWarning: a tensor was converted to a Python number; it enters the trace as a constant.',
  bakeBranch: b => `branch decided while tracing (${b ? 'True' : 'False'}); the other branch is not in the graph`,
  bakeNum: v => `the value ${v} entered the graph as a constant`,
  sideT: 'side effect: ran once, while tracing; it is not in the graph',
  sideE: 'side effect: not part of the exported graph',
  brJump: 'graph break: generic_jump TensorVariable(), a jump on a tensor\'s value',
  brItem: 'graph break: Tensor.item, the value leaves the graph for Python',
  brPrint: 'graph break: print cannot be recorded in a graph',
  pyGap: 'no graph is open here: print runs in Python before the next graph, with no extra break',
  unroll: n => `loop unrolled: ${n} iteration${n === 1 ? '' : 's'}, no loop in the graph`,
  guardInt: (n, v) => `guard: ${n} == ${v}`, guardGlob: (n, v) => `guard: global ${n} == ${v}`, guardFloat: (n, v) => `guard: ${n} == ${v} (number specialised)`,
  guardSym: t => `decision on a size: guard ${t}`,
  specInt: (n, v) => `int argument ${n} = ${v} specialised: it entered the graph as a constant`,
  unbacked: 'value unknown at export time: symbol u0 (unbacked)',
  condNo: m => `cond is not supported here: ${m === 'trace' ? 'torch.jit.trace' : 'torch.fx'} does not handle higher-order operations (torch.cond is meant for torch.compile and torch.export)`,
  loopNo: 'fori_loop exists only in JAX (jax.lax.fori_loop); PyTorch has a prototype while_loop, not modelled on this page',
  condShape: 'the branches of cond return different shapes',
  condBreak: 'a graph break inside a cond branch is not allowed: both branches must be captured whole',
  breakEx: 'torch.export: a graph break here is an error; export produces one graph or nothing',
  viol: 'constraint violation',
};
/* errors raised by the tools themselves: wording as the tools print it (checked against the
   recorded runs where a record exists, see the Recorded section) */
const E = {
  fxBool: 'torch.fx.proxy.TraceError: symbolically traced variables cannot be used as inputs to control flow',
  fxInt: "TypeError: 'Proxy' object cannot be interpreted as an integer",
  jaxBool: s => `TracerBoolConversionError: Attempted boolean conversion of traced array with shape bool[${s}].`,
  jaxConc: 'ConcretizationTypeError: Abstract tracer value encountered where concrete value is expected',
  trInt: "RuntimeError: Type 'int' cannot be traced. Only Tensors and (possibly nested) Lists, Dicts, and Tuples of Tensors can be traced",
  exBool: 'torch._dynamo.exc.UserError: Dynamic control flow is not supported at the moment. Please use functorch.experimental.control_flow.cond to explicitly capture the control flow.',
  exUnb: 'torch.export: could not guard on data-dependent expression u0 (unbacked): the value is unknown at export time',
  amb: 'RuntimeError: Boolean value of Tensor with more than one value is ambiguous',
};

/* ================= lexer and parser for a Python subset ================= */
class PyErr extends Error { constructor(msg, line, tool) { super(msg); this.line = line; this.tool = !!tool; } }
function lex(src) {
  const toks = [], lines = src.replace(/\t/g, '    ').split('\n'), ind = [0];
  let depth = 0;
  for (let li = 0; li < lines.length; li++) {
    const line = lines[li], ln = li + 1;
    let i = 0;
    if (depth === 0) {
      const w = /^ */.exec(line)[0].length, rest = line.slice(w).trim();
      if (!rest || rest[0] === '#') continue;
      if (w > ind[ind.length - 1]) { ind.push(w); toks.push({t: 'IND', line: ln}); }
      else while (w < ind[ind.length - 1]) { ind.pop(); toks.push({t: 'DED', line: ln}); }
      if (w !== ind[ind.length - 1]) throw new PyErr('IndentationError: unindent does not match any outer indentation level', ln);
      i = w;
    }
    while (i < line.length) {
      const c = line[i], r = line.slice(i);
      if (c === ' ') { i++; continue; }
      if (c === '#') break;
      let m;
      if ((m = /^(\d+\.?\d*(?:[eE][-+]?\d+)?|\.\d+)/.exec(r))) { toks.push({t: 'NUM', v: +m[0], int: /^\d+$/.test(m[0]), line: ln}); i += m[0].length; continue; }
      if ((m = /^[A-Za-z_]\w*/.exec(r))) { toks.push({t: 'NAME', v: m[0], line: ln}); i += m[0].length; continue; }
      if (c === '"' || c === "'") { const j = line.indexOf(c, i + 1); if (j < 0) throw new PyErr('SyntaxError: unterminated string literal', ln); toks.push({t: 'STR', v: line.slice(i + 1, j), line: ln}); i = j + 1; continue; }
      if ((m = /^(\*\*|\/\/|==|!=|<=|>=|\+=|-=|\*=|\/=|->|[-+*\/@%<>=(),:\[\].])/.exec(r))) {
        const v = m[0]; if (v === '(' || v === '[') depth++; if (v === ')' || v === ']') depth = Math.max(0, depth - 1);
        toks.push({t: 'OP', v, line: ln}); i += v.length; continue;
      }
      throw new PyErr(`SyntaxError: invalid character '${c}'`, ln);
    }
    if (depth === 0) toks.push({t: 'NL', line: ln});
  }
  while (ind.length > 1) { ind.pop(); toks.push({t: 'DED', line: lines.length}); }
  toks.push({t: 'EOF', line: lines.length});
  return toks;
}
function parse(src) {
  const T = lex(src);
  let p = 0;
  const pk = () => T[p], nx = () => T[p++];
  const is = (t, v) => T[p].t === t && (v === undefined || T[p].v === v);
  const want = (t, v) => { if (!is(t, v)) throw new PyErr(`SyntaxError: expected ${v || t}`, T[p].line); return nx(); };
  const KW = new Set(['def', 'return', 'if', 'elif', 'else', 'for', 'in', 'while', 'pass', 'and', 'or', 'not', 'True', 'False', 'None']);
  function block() {
    want('OP', ':');
    if (!is('NL')) { const s = simple(); return [s]; }
    nx(); want('IND');
    const body = [];
    while (!is('DED') && !is('EOF')) body.push(stmt());
    if (is('DED')) nx();
    return body;
  }
  function simple() {
    const line = pk().line;
    let s;
    if (is('NAME', 'return')) { nx(); s = {k: 'return', e: is('NL') ? null : exprList(), line}; }
    else if (is('NAME', 'pass')) { nx(); s = {k: 'pass', line}; }
    else if (is('NAME') && !KW.has(pk().v) && T[p + 1].t === 'OP' && ['=', '+=', '-=', '*=', '/='].includes(T[p + 1].v)) {
      const name = nx().v, op = nx().v; s = {k: 'assign', name, op: op === '=' ? null : op[0], e: exprList(), line};
    } else s = {k: 'expr', e: exprList(), line};
    if (!is('EOF')) want('NL');
    return s;
  }
  function stmt() {
    const line = pk().line;
    if (is('NAME', 'def')) {
      nx(); const name = want('NAME').v; want('OP', '('); const params = [];
      while (!is('OP', ')')) { params.push(want('NAME').v); if (is('OP', ',')) nx(); }
      nx(); if (is('OP', '->')) { nx(); expr(); }
      return {k: 'def', name, params, body: block(), line};
    }
    if (is('NAME', 'if')) {
      nx(); const cond = expr(), body = block(); let orelse = [];
      if (is('NAME', 'elif')) { T[p] = {...T[p], v: 'if'}; orelse = [stmt()]; }
      else if (is('NAME', 'else')) { nx(); orelse = block(); }
      return {k: 'if', cond, body, orelse, line};
    }
    if (is('NAME', 'for')) { nx(); const v = want('NAME').v; want('NAME', 'in'); const it = expr(); return {k: 'for', v, it, body: block(), line}; }
    if (is('NAME', 'while')) { nx(); const cond = expr(); return {k: 'while', cond, body: block(), line}; }
    return simple();
  }
  function exprList() { const e = expr(); if (!is('OP', ',')) return e; const items = [e]; while (is('OP', ',')) { nx(); if (is('NL') || is('EOF')) break; items.push(expr()); } return {k: 'tuple', items, line: e.line}; }
  function expr() { return or_(); }
  function or_() { let a = and_(); while (is('NAME', 'or')) { const line = nx().line; a = {k: 'bool', op: 'or', a, b: and_(), line}; } return a; }
  function and_() { let a = not_(); while (is('NAME', 'and')) { const line = nx().line; a = {k: 'bool', op: 'and', a, b: not_(), line}; } return a; }
  function not_() { if (is('NAME', 'not')) { const line = nx().line; return {k: 'un', op: 'not', a: not_(), line}; } return cmp(); }
  function cmp() { let a = arith(); if (is('OP') && ['<', '>', '<=', '>=', '==', '!='].includes(pk().v)) { const t = nx(); a = {k: 'cmp', op: t.v, a, b: arith(), line: t.line}; } return a; }
  function arith() { let a = term(); while (is('OP', '+') || is('OP', '-')) { const t = nx(); a = {k: 'bin', op: t.v, a, b: term(), line: t.line}; } return a; }
  function term() { let a = unary(); while (is('OP') && ['*', '/', '@', '//', '%'].includes(pk().v)) { const t = nx(); a = {k: 'bin', op: t.v, a, b: unary(), line: t.line}; } return a; }
  function unary() { if (is('OP', '-') || is('OP', '+')) { const t = nx(); const a = unary(); return t.v === '-' ? {k: 'un', op: '-', a, line: t.line} : a; } return power(); }
  function power() { const a = postfix(); if (is('OP', '**')) { const t = nx(); return {k: 'bin', op: '**', a, b: unary(), line: t.line}; } return a; }
  function postfix() {
    let e = atom();
    for (;;) {
      if (is('OP', '(')) {
        const line = nx().line, args = [], kw = {};
        while (!is('OP', ')')) {
          if (is('NAME') && T[p + 1].t === 'OP' && T[p + 1].v === '=') { const k = nx().v; nx(); kw[k] = expr(); } else args.push(expr());
          if (is('OP', ',')) nx(); else if (!is('OP', ')')) throw new PyErr('SyntaxError: expected , or )', pk().line);
        }
        nx(); e = {k: 'call', f: e, args, kw, line};
      } else if (is('OP', '.')) { const line = nx().line; e = {k: 'attr', o: e, name: want('NAME').v, line}; }
      else if (is('OP', '[')) { const line = nx().line; const i = expr(); want('OP', ']'); e = {k: 'index', o: e, i, line}; }
      else return e;
    }
  }
  function atom() {
    const t = pk();
    if (t.t === 'NUM') { nx(); return {k: 'num', v: t.v, int: t.int, line: t.line}; }
    if (t.t === 'STR') { nx(); return {k: 'str', v: t.v, line: t.line}; }
    if (t.t === 'NAME') {
      if (t.v === 'True' || t.v === 'False' || t.v === 'None') { nx(); return {k: 'const', v: t.v === 'True' ? true : t.v === 'False' ? false : null, line: t.line}; }
      if (KW.has(t.v)) throw new PyErr(`SyntaxError: unexpected '${t.v}'`, t.line);
      nx(); return {k: 'name', v: t.v, line: t.line};
    }
    if (t.t === 'OP' && t.v === '(') {
      nx(); if (is('OP', ')')) { nx(); return {k: 'tuple', items: [], line: t.line}; }
      const e = expr();
      if (is('OP', ',')) { const items = [e]; while (is('OP', ',')) { nx(); if (is('OP', ')')) break; items.push(expr()); } want('OP', ')'); return {k: 'tuple', items, line: t.line}; }
      want('OP', ')'); return e;
    }
    throw new PyErr(`SyntaxError: unexpected ${t.t === 'EOF' ? 'end of program' : t.t === 'NL' ? 'end of line' : `'${t.v}'`}`, t.line);
  }
  const body = [];
  while (!is('EOF')) body.push(stmt());
  return body;
}

/* ================= values ================= */
const UN = new Set(['neg', 'relu', 'exp', 'log', 'tanh', 'sigmoid', 'sqrt', 'gelu']);
const BIN = new Set(['add', 'sub', 'mul', 'div']);
const CMP = {'>': 'gt', '<': 'lt', '>=': 'ge', '<=': 'le', '==': 'eq', '!=': 'ne'};
const CMPF = {gt: (a, b) => a > b, lt: (a, b) => a < b, ge: (a, b) => a >= b, le: (a, b) => a <= b, eq: (a, b) => a === b, ne: (a, b) => a !== b};
const RED = new Set(['sum', 'max', 'mean']);
const TOY = new Set([...UN, ...BIN, 'matmul', 'transpose', 'sum', 'max', 'mean', 'softmax', 'const', 'input']);
const size = s => s.reduce((a, b) => a * b, 1);
class Tensor { constructor(shape, data) { this.shape = shape; this.data = data; this.seg = null; this.node = null; this.hint = null; this.dsrc = null; this.isInt = false; } }
class Sym { constructor(e, val) { this.e = e; this.val = val; } }
class Num { constructor(v, hint) { this.v = v; this.hint = hint; } }
class Fn { constructor(name, params, body, scope) { this.name = name; this.params = params; this.body = body; this.scope = scope; } }
class Bi { constructor(name, f) { this.name = name; this.f = f; } }
class Mod { constructor(name, attrs) { this.name = name; this.attrs = attrs; } }
class Shape { constructor(dims) { this.dims = dims; } }
class Range { constructor(lo, hi) { this.lo = lo; this.hi = hi; } }
class Scope { constructor(parent) { this.v = new Map(); this.parent = parent; } get(n) { return this.v.has(n) ? this : this.parent ? this.parent.get(n) : null; } }

/* symbolic sizes: expression trees over the input dimensions of a graph */
const symDim = (ph, d) => ({k: 'dim', ph, d});
function evalE(e, f) {
  if (e.k === 'c') return e.v;
  if (e.k === 'dim') { const s = f.shapes[e.ph]; return s ? s[e.d] : NaN; }
  const a = evalE(e.a, f), b = evalE(e.b, f);
  switch (e.op) { case '+': return a + b; case '-': return a - b; case '*': return a * b; case '//': return Math.floor(a / b); case '%': return a % b; }
  return CMPF[CMP[e.op]](a, b);
}
function strE(e, nm) {
  if (e.k === 'c') return String(e.v);
  if (e.k === 'dim') return nm(e.ph, e.d);
  return `${strE(e.a, nm)} ${e.op} ${strE(e.b, nm)}`;
}
const depsE = (e, out = new Set()) => { if (e.k === 'dim') out.add(e.ph + ':' + e.d); else if (e.a) { depsE(e.a, out); depsE(e.b, out); } return out; };
const toE = x => x instanceof Sym ? x.e : {k: 'c', v: +x};
const symVal = x => x instanceof Sym ? x.val : x instanceof Num ? x.v : x;

/* ---------- tensor arithmetic: TC.run on a one-node graph for the toy operations ---------- */
function bshape(a, b, line) {
  const n = Math.max(a.length, b.length), out = [];
  for (let d = 0; d < n; d++) {
    const x = a[a.length - n + d] ?? 1, y = b[b.length - n + d] ?? 1;
    if (x !== y && x !== 1 && y !== 1) throw new PyErr(`RuntimeError: The size of tensor a (${x}) must match the size of tensor b (${y}) at non-singleton dimension ${d}`, line, true);
    out.push(Math.max(x, y));
  }
  return out;
}
const normAx = (ax, r, line) => { const a = ax === undefined || ax === null ? r - 1 : ax < 0 ? ax + r : ax; if (a < 0 || a >= r) throw new PyErr(`IndexError: Dimension out of range (got ${ax})`, line, true); return a; };
const HO = new Set(['cond', 'scan', 'while']);
function shapeRule(op, ss, at, line) {
  if (HO.has(op)) return at.shape.slice();
  if (op === 'item') return [];
  if (UN.has(op)) return ss[0].slice();
  if (BIN.has(op) || CMPF[op]) return bshape(ss[0], ss[1], line);
  if (op === 'where') return bshape(bshape(ss[0], ss[1], line), ss[2], line);
  if (op === 'matmul') {
    const [a, b] = ss;
    if (a.length !== 2 || b.length !== 2) throw new PyErr('RuntimeError: this page multiplies matrices only (two 2-D tensors)', line);
    if (a[1] !== b[0]) throw new PyErr(`RuntimeError: mat1 and mat2 shapes cannot be multiplied (${a[0]}x${a[1]} and ${b[0]}x${b[1]})`, line, true);
    return [a[0], b[1]];
  }
  if (op === 'transpose') { if (ss[0].length !== 2) throw new PyErr('RuntimeError: .T on this page needs a matrix', line); return [ss[0][1], ss[0][0]]; }
  if (RED.has(op) || op === 'softmax') { at.axis = normAx(at.axis, ss[0].length, line); return op === 'softmax' ? ss[0].slice() : ss[0].map((d, i) => i === at.axis ? 1 : d); }
  throw new PyErr(`unknown operation ${op}`, line);
}
function compute(op, xs, shape, at) {
  if (op === 'item') return Float32Array.from(xs[0].data);
  if (CMPF[op] || op === 'where') {
    const N = size(shape), out = new Float32Array(N), st = strides(shape), bs = xs.map(x => bidx(x.shape, shape));
    for (let i = 0; i < N; i++) {
      let r = i; const ix = xs.map(() => 0);
      for (let d = 0; d < shape.length; d++) { const q = Math.floor(r / st[d]); r -= q * st[d]; bs.forEach((b, k) => { ix[k] += q * b[d]; }); }
      const v = xs.map((x, k) => x.data[ix[k]]);
      out[i] = op === 'where' ? (v[0] ? v[1] : v[2]) : CMPF[op](v[0], v[1]) ? 1 : 0;
    }
    return out;
  }
  const nodes = xs.map((x, i) => ({id: i, op: 'input', args: [], shape: x.shape, name: 'a' + i}));
  nodes.push({id: xs.length, op, args: xs.map((_, i) => i), shape, axis: at.axis, name: 'out'});
  return TC.run({nodes, outputs: [xs.length]}, Object.fromEntries(xs.map((x, i) => ['a' + i, x.data]))).out;
}
function strides(s) { const st = s.map(() => 1); for (let d = s.length - 2; d >= 0; d--) st[d] = st[d + 1] * s[d + 1]; return st; }
function bidx(s, S) { const st = strides(s), off = S.length - s.length; return S.map((d, i) => (i < off || s[i - off] === 1) ? 0 : st[i - off]); }
function dsrcRule(op, ds, ss, shape, at) {
  const bc = () => shape.map((n, d) => { for (let k = 0; k < ss.length; k++) { const s = ss[k], o = shape.length - s.length; if (d >= o && s[d - o] === n && n !== 1) return ds[k][d - o]; } return {k: 'c', v: n}; });
  if (UN.has(op) || op === 'item' || op === 'softmax') return ds[0].slice();
  if (BIN.has(op) || CMPF[op] || op === 'where') return bc();
  if (op === 'matmul') return [ds[0][0], ds[1][1]];
  if (op === 'transpose') return [ds[0][1], ds[0][0]];
  if (RED.has(op)) return ds[0].map((x, i) => i === at.axis ? {k: 'c', v: 1} : x);
  return shape.map(n => ({k: 'c', v: n}));
}

/* deterministic inputs: randn(...) in the call line draws from a small generator */
function rng(seed) { let s = seed >>> 0; return () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 2 ** 31 - 1; }; }

/* ================= the interpreter, with a capture mode ================= */
const MODES = ['eager', 'trace', 'fx', 'jax', 'dynamo', 'export'];
function capture(src, argsSrc, mode, opt = {}) {
  const traced = mode !== 'eager', hasData = mode !== 'fx' && mode !== 'jax';
  const st = {events: [], out: [], segs: [], cur: null, steps: 0, line: 0, key: 'entry', unroll: {}, breaks: [], viol: [], depth: 0, launched: [], inSub: 0, baked: 0, warn: 0, params: []};
  const ev = (kind, text, line = st.line) => { if (!st.events.some(e => e.kind === kind && e.text === text && e.line === line)) st.events.push({kind, text, line}); };
  const dyn = opt.dyn || {};
  const isDyn = (ph, d) => !!(dyn[ph] && dyn[ph][d]);

  /* ---- graph segments ---- */
  function newSeg(key) { return {key, g: {nodes: [], outputs: []}, inputs: [], imports: new Map(), guards: [], symG: [], facts: {shapes: {}, ints: {}, globals: {}, floats: {}}, names: new Set(), lines: new Set(), brk: null}; }
  function seg() { if (!st.cur) { st.cur = newSeg(st.key); st.segs.push(st.cur); } return st.cur; }
  function rec(op, args, shape, extra = {}) {
    const S = seg();
    if (S.g.nodes.length > 600) throw new PyErr(M.tooBig, st.line);
    const n = {id: S.g.nodes.length, op, args, shape, line: st.line, ...extra};
    S.g.nodes.push(n);
    if (op !== 'input' && op !== 'const') S.lines.add(st.line);
    return n.id;
  }
  function uniq(S, base) { base = String(base || 'v').replace(/\W/g, '_'); if (/^\d/.test(base)) base = 'v' + base; let n = base, k = 0; while (S.names.has(n)) n = `${base}_${++k}`; S.names.add(n); return n; }
  function placeholder(S, name, t, extra = {}) {
    const nm = uniq(S, name);
    const id = rec('input', [], t.shape.slice(), {name: nm, ...extra, ds: t.shape.map((_, d) => symDim(nm, d))});
    S.inputs.push({name: nm, t});
    S.facts.shapes[nm] = t.shape.slice();
    return {id, name: nm};
  }
  function imp(t) {
    const S = seg();
    if (t.seg === S) return t.node;
    if (S.imports.has(t)) return S.imports.get(t);
    const {id, name} = placeholder(S, t.hint || 'v', t, t.isInt ? {scalar: true} : {});
    S.imports.set(t, id);
    if (!S.sub && t.seg && !t.seg.g.outputs.includes(t.node)) t.seg.g.outputs.push(t.node);
    S.dsrc = S.dsrc || new Map(); S.dsrc.set(t, t.shape.map((_, d) => symDim(name, d)));
    return id;
  }
  function dsrcIn(t) {
    if (!traced || !t.dsrc) return t.shape.map(n => ({k: 'c', v: n}));
    const S = seg();
    if (t.seg === S) return t.dsrc;
    imp(t); return S.dsrc.get(t);
  }
  function constNode(v) { return rec('const', [], [], {value: v}); }

  /* ---- tensor operations ---- */
  function argOf(x) {
    if (x instanceof Tensor) return {t: x};
    if (typeof x === 'number' || typeof x === 'boolean') return {c: +x};
    if (x instanceof Sym) return {c: x.val, sym: x};
    if (x instanceof Num) return {c: x.v, num: x};
    throw new PyErr(`TypeError: unsupported operand type: ${tname(x)}`, st.line);
  }
  function top(op, xs, at = {}) {
    const A = xs.map(argOf), ss = A.map(a => a.t ? a.t.shape : []);
    const shape = shapeRule(op, ss, at, st.line);
    let data = null;
    if (hasData && !HO.has(op) && A.every(a => a.t ? a.t.data : true)) data = compute(op, A.map(a => a.t ? {shape: a.t.shape, data: a.t.data} : {shape: [], data: Float32Array.of(a.c)}), shape, at);
    const out = new Tensor(shape, data);
    if (!traced) { st.launched.push({op, shape, line: st.line}); return out; }
    if (st.launched.length > 5000) throw new PyErr(M.steps, st.line);
    const ds = A.map(a => a.t ? dsrcIn(a.t) : []);
    if (mode === 'export') unifyCheck(op, A, ds, ss);
    const args = A.map(a => {
      if (a.t) return imp(a.t);
      if (a.num && mode === 'dynamo') { const S = seg(), nm = a.num.hint || 's'; if (!(nm in S.facts.floats)) { S.facts.floats[nm] = a.c; S.guards.push(gFloat(nm, a.c)); ev('guard', M.guardFloat(nm, fmt(a.c))); } }
      if (a.num && mode === 'trace') { st.baked++; ev('bake', M.bakeNum(fmt(a.c))); }
      return constNode(a.c);
    });
    const ex = {}; if (at.axis !== undefined) ex.axis = at.axis; if (at.sub) ex.sub = at.sub; if (at.n !== undefined) ex.n = at.n;
    out.node = rec(op, args, shape, ex); out.seg = seg();
    out.dsrc = dsrcRule(op, ds, ss, shape, at);
    out.seg.g.nodes[out.node].ds = out.dsrc;
    st.launched.push({op, shape, line: st.line});
    return out;
  }
  const gFloat = (nm, v) => ({kind: 'float', text: `L['${nm}'] == ${fmt(v)}`, check: f => f.floats[nm] === v});

  /* export: two sizes an operation needs equal, one of them a symbolic dimension */
  function unifyCheck(op, A, ds, ss) {
    const pairs = [];
    if (op === 'matmul') pairs.push([ds[0][1], ds[1][0]]);
    else if (BIN.has(op) || CMPF[op] || op === 'where') {
      const R = Math.max(...ss.map(s => s.length));
      for (let d = 0; d < R; d++) {
        const xs = ss.map((s, k) => ({n: s[s.length - R + d], e: ds[k][ds[k].length - R + d]})).filter(x => x.n !== undefined && x.e && !(x.e.k === 'c' && x.e.v === 1));
        for (let k = 1; k < xs.length; k++) pairs.push([xs[0].e, xs[k].e]);
      }
    }
    for (const [a, b] of pairs) {
      if (!a || !b) continue;
      const da = a.k === 'dim' && isDyn(a.ph, a.d), db = b.k === 'dim' && isDyn(b.ph, b.d);
      if (!da && !db) continue;
      if (da && db) { if (dyn[a.ph][a.d].name !== dyn[b.ph][b.d].name) addViol('eq', `${dname(a)} == ${dname(b)}`, ru ? `обе стороны должны совпадать: объявите для ${a.ph}.size(${a.d}) и ${b.ph}.size(${b.d}) один и тот же Dim` : `the two must be equal: give ${a.ph}.size(${a.d}) and ${b.ph}.size(${b.d}) the same Dim`); continue; }
      const s = da ? a : b, o = da ? b : a, v = o.k === 'c' ? o.v : evalE(o, {shapes: Object.fromEntries(st.segs.flatMap(S => S.inputs.map(i => [i.name, i.t.shape])))});
      addViol('spec', `${dname(s)} == ${v}`, ru ? `${s.ph}.size(${s.d}) объявлен динамическим, но операция ${op} требует, чтобы он был равен ${v}: экспорт специализирует его` : `${s.ph}.size(${s.d}) is marked dynamic, but ${op} needs it to equal ${v}: export specialises it`);
    }
  }
  const dname = e => e.k === 'dim' ? (isDyn(e.ph, e.d) ? dyn[e.ph][e.d].name : `${e.ph}.size(${e.d})`) : String(e.v);
  function addViol(kind, text, why) { if (!st.viol.some(v => v.text === text)) st.viol.push({kind, text, why, line: st.line}); ev('viol', `${M.viol}: ${text}`); }

  /* ---- decisions Python makes about stand-in values ---- */
  function symGuard(sb, outcome) {
    const S = seg();
    S.symG.push({e: sb.e, outcome});
    if (mode === 'dynamo') ev('guard', M.guardSym(strE(sb.e, (ph, d) => `${ph}.size(${d})`) + (outcome ? '' : ' is False')));
    if (mode === 'export') {
      const ds = [...depsE(sb.e)].map(k => k.split(':')).filter(([ph, d]) => isDyn(ph, +d));
      if (!ds.length) return;
      const [ph, d] = ds[0], D = dyn[ph][+d];
      const ok = [];
      for (let v = D.min; v <= Math.min(D.max, D.min + 5000); v++) { const f = {shapes: {}}; for (const S2 of st.segs) for (const i of S2.inputs) f.shapes[i.name] = i.t.shape.slice(); f.shapes[ph] = f.shapes[ph].slice(); f.shapes[ph][+d] = v; if (!!evalE(sb.e, f) === outcome) ok.push(v); }
      const all = ok.length === Math.min(D.max, D.min + 5000) - D.min + 1;
      if (!all) {
        const txt = strE(sb.e, (p, dd) => isDyn(p, dd) ? dyn[p][dd].name : `${p}.size(${dd})`) + (outcome ? '' : ' is False');
        const lo = ok.length ? Math.min(...ok) : null, hi = ok.length ? Math.max(...ok) : null;
        addViol('range', txt, ok.length ? (ru ? `не все значения ${D.name} в [${D.min}, ${D.max}] удовлетворяют охранному условию ${txt}; подойдёт Dim("${D.name}", min=${lo}, max=${hi})` : `not all values of ${D.name} in [${D.min}, ${D.max}] satisfy the guard ${txt}; Dim("${D.name}", min=${lo}, max=${hi}) would`) : (ru ? `ни одно значение ${D.name} не проходит охранное условие ${txt}` : `no value of ${D.name} passes the guard ${txt}`));
      }
    }
  }
  function graphBreak(reason, kind, t) {
    if (st.inSub) throw new PyErr(M.condBreak, st.line);
    if (mode === 'export') throw new PyErr(M.breakEx + ' (' + reason + ')', st.line);
    const S = st.cur;
    if (S && t && t.seg === S && !S.g.outputs.includes(t.node)) S.g.outputs.push(t.node);
    if (S) S.brk = {line: st.line, reason, kind};
    st.breaks.push({line: st.line, reason, kind, seg: S ? st.segs.indexOf(S) : -1});
    ev('break', reason);
    st.cur = null; st.key = `L${st.line}`;
  }
  function truth(v) {
    if (v instanceof Tensor) {
      if (size(v.shape) !== 1) throw new PyErr(E.amb, st.line, true);
      switch (mode) {
        case 'eager': return v.data[0] !== 0;
        case 'trace': { const b = v.data[0] !== 0; st.warn++; st.baked++; ev('warn', M.trWarnBool); ev('bake', M.bakeBranch(b)); return b; }
        case 'fx': throw new PyErr(E.fxBool, st.line, true);
        case 'jax': throw new PyErr(E.jaxBool(v.shape.join(',')), st.line, true);
        case 'export': throw new PyErr(v.unbacked ? E.exUnb : E.exBool, st.line, true);
        case 'dynamo': { graphBreak(M.brJump, 'jump', v); const b = v.data[0] !== 0; st.key = `L${st.line}:${b}`; return b; }
      }
    }
    if (v instanceof Sym) { const b = !!v.val; if (v.e.k === 'cmp' || v.e.k === 'bin' && CMP[v.e.op]) symGuard(v, b); return b; }
    if (v instanceof Num) return v.v !== 0;
    if (v instanceof Shape) return v.dims.length > 0;
    if (Array.isArray(v)) return v.length > 0;
    return !!v;
  }
  function concreteInt(v, what) {
    if (v instanceof Tensor) {
      if (mode === 'fx') throw new PyErr(E.fxInt, st.line, true);
      if (mode === 'jax') throw new PyErr(E.jaxConc + ` (${what})`, st.line, true);
      return item(v);
    }
    if (v instanceof Sym) { symGuard(new Sym({k: 'cmp', op: '==', a: v.e, b: {k: 'c', v: v.val}}, true), true); return v.val; }
    if (v instanceof Num) return v.v;
    if (typeof v !== 'number' || !Number.isInteger(v)) throw new PyErr(`TypeError: '${tname(v)}' object cannot be interpreted as an integer`, st.line);
    return v;
  }
  function item(t) {
    if (size(t.shape) !== 1) throw new PyErr('RuntimeError: a Tensor with more than one element cannot be converted to Scalar', st.line, true);
    switch (mode) {
      case 'eager': return t.data[0];
      case 'trace': st.warn++; ev('warn', M.trWarnNum); return new Num(t.data[0], null);
      case 'fx': return top('item', [t]);
      case 'jax': throw new PyErr(E.jaxConc + ' (.item())', st.line, true);
      case 'export': { const r = top('item', [t]); r.unbacked = true; ev('info', M.unbacked); return r; }
      case 'dynamo': graphBreak(M.brItem, 'call', t); return new Num(t.data[0], null);
    }
  }
  const fmt = v => { const a = Math.abs(v); return a !== 0 && (a < 1e-3 || a >= 1e5) ? v.toExponential(3) : String(+v.toPrecision(5)); };
  function show(v) {
    if (v instanceof Tensor) {
      if (mode === 'fx') return `Proxy(${v.seg && v.seg.g.nodes[v.node] ? (v.seg.g.nodes[v.node].name || v.seg.g.nodes[v.node].op + '_' + v.node) : 'v'})`;
      if (mode === 'jax') return `Traced<ShapedArray(${v.isInt ? 'int32' : 'float32'}[${v.shape.join(',')}])>with<DynamicJaxprTrace>`;
      if (mode === 'export') return `FakeTensor(size=(${v.shape.join(', ')}))`;
      if (size(v.shape) === 1) return `tensor(${fmt(v.data[0])})`;
      return `tensor(size=[${v.shape.join(', ')}], [${Array.from(v.data.slice(0, 3), fmt).join(', ')}, …])`;
    }
    if (v instanceof Sym) return String(v.val);
    if (v instanceof Num) return fmt(v.v);
    if (v instanceof Shape) return `torch.Size([${v.dims.map(show).join(', ')}])`;
    if (Array.isArray(v)) return `(${v.map(show).join(', ')}${v.length === 1 ? ',' : ''})`;
    if (v === null || v === undefined) return 'None';
    if (v === true) return 'True'; if (v === false) return 'False';
    if (typeof v === 'number') return Number.isInteger(v) ? String(v) : fmt(v);
    if (v instanceof Fn || v instanceof Bi) return `<function ${v.name}>`;
    return String(v);
  }
  function doPrint(args) {
    const text = args.map(show).join(' ');
    if (mode === 'dynamo') {
      // with no graph open (right after another break) there is nothing to split: the call just
      // runs in Python before the next graph, and torch._dynamo.explain records no extra break
      if (st.cur) graphBreak(M.brPrint, 'call'); else ev('info', M.pyGap);
      st.out.push({text, when: 'run', line: st.line}); return null;
    }
    if (mode === 'eager') { st.out.push({text, when: 'run', line: st.line}); return null; }
    st.out.push({text, when: 'trace', line: st.line});
    ev('side', mode === 'export' ? M.sideE : M.sideT);
    return null;
  }

  /* ---- higher-order operations: cond and fori_loop ---- */
  function traceSub(fn, operands, names) {
    const save = st.cur; const S = newSeg('sub'); S.sub = true; st.cur = S; st.inSub++;
    try {
      const vals = operands.map((o, i) => {
        if (!(o instanceof Tensor)) return o;
        const t = new Tensor(o.shape.slice(), o.data); t.isInt = o.isInt;
        const {id, name} = placeholder(S, names[i] || o.hint || 'arg', t, o.isInt ? {scalar: true} : {});
        t.seg = S; t.node = id; t.hint = name; t.dsrc = o.shape.map((_, d) => symDim(name, d));
        S.imports.set(o, id); return t;
      });
      let r = callV(fn, vals, {});
      if (!(r instanceof Tensor)) r = top('mul', [vals.find(v => v instanceof Tensor) || 0, 0]);
      const oid = r.seg === S ? r.node : imp(r);
      S.g.outputs.push(oid);
      return {S, r};
    } finally { st.cur = save; st.inSub--; }
  }
  function lifted(sub, declared) { return [...sub.S.imports.keys()].filter(o => !declared.includes(o)); }
  function condOp(pred, tf, ff, ops) {
    ops = Array.isArray(ops) ? ops : [ops];
    if (!(pred instanceof Tensor)) return callV(truth(pred) ? tf : ff, ops, {});
    if (mode === 'eager') return callV(pred.data[0] !== 0 ? tf : ff, ops, {});
    if (mode === 'trace' || mode === 'fx') throw new PyErr(M.condNo(mode), st.line);
    const names = (tf.params || []).slice();
    const a = traceSub(tf, ops, names), b = traceSub(ff, ops, names);
    if (a.r.shape.join() !== b.r.shape.join()) throw new PyErr(M.condShape + ` ([${a.r.shape}] / [${b.r.shape}])`, st.line);
    const extra = [...new Set([...lifted(a, ops), ...lifted(b, ops)])];
    const args = [pred, ...ops.filter(o => o instanceof Tensor), ...extra];
    const r = top('cond', args, {sub: {[`true: ${tf.name}`]: a.S.g, [`false: ${ff.name}`]: b.S.g}, shape: a.r.shape});
    if (hasData && pred.data) r.data = pred.data[0] !== 0 ? a.r.data : b.r.data;
    return r;
  }
  function loopOp(lo, hi, body, init) {
    if (mode !== 'jax' && mode !== 'eager') throw new PyErr(M.loopNo, st.line);
    if (mode === 'eager') { let v = init; for (let i = concreteInt(lo); i < concreteInt(hi); i++) v = callV(body, [i, v], {}); return v; }
    const stat = typeof lo === 'number' && typeof hi === 'number';
    const iT = new Tensor([], null); iT.isInt = true; iT.hint = (body.params || [])[0] || 'i';
    const sub = traceSub(body, [iT, init], body.params || ['i', 'v']);
    const extra = lifted(sub, [iT, init]);
    const args = [...(stat ? [] : [lo, hi].filter(x => x instanceof Tensor)), init, ...extra];
    return top(stat ? 'scan' : 'while', args, {sub: {body: sub.S.g}, shape: init.shape, n: stat ? hi - lo : undefined});
  }

  /* ---- builtins and modules ---- */
  const ax = (kw, pos) => { const a = kw.axis ?? kw.dim ?? pos; return a === undefined || a === null ? undefined : concreteInt(a, 'axis'); };
  function reduce(op, x, kw, pos) {
    if (!(x instanceof Tensor)) throw new PyErr(`TypeError: ${op}() expects a tensor`, st.line);
    let a = ax(kw, pos);
    if (a !== undefined) return top(op, [x], {axis: a});
    if (op === 'mean') { let r = x; for (let d = x.shape.length - 1; d >= 0; d--) r = top('sum', [r], {axis: d}); return top('div', [r, size(x.shape)]); }
    let r = x; for (let d = x.shape.length - 1; d >= 0; d--) r = top(op, [r], {axis: d}); return r;
  }
  const U1 = op => new Bi(op, a => top(op, [a[0]]));
  const fns = {
    relu: U1('relu'), exp: U1('exp'), log: U1('log'), tanh: U1('tanh'), sigmoid: U1('sigmoid'), sqrt: U1('sqrt'), gelu: U1('gelu'),
    softmax: new Bi('softmax', (a, kw) => top('softmax', [a[0]], {axis: ax(kw, a[1])})),
    sum: new Bi('sum', (a, kw) => a[0] instanceof Tensor ? reduce('sum', a[0], kw, a[1]) : (a[0] || []).reduce((s, x) => binop('+', s, x), 0)),
    mean: new Bi('mean', (a, kw) => reduce('mean', a[0], kw, a[1])),
    max: new Bi('max', (a, kw) => a[0] instanceof Tensor ? reduce('max', a[0], kw, a[1]) : a.reduce((m, x) => symVal(x) > symVal(m) ? x : m)),
    min: new Bi('min', a => a.reduce((m, x) => symVal(x) < symVal(m) ? x : m)),
    matmul: new Bi('matmul', a => top('matmul', [a[0], a[1]])),
    transpose: new Bi('transpose', a => top('transpose', [a[0]])),
    where: new Bi('where', a => top('where', [a[0], a[1], a[2]])),
    cond: new Bi('cond', a => condOp(a[0], a[1], a[2], a.length > 4 ? a.slice(3) : a[3])),
    fori_loop: new Bi('fori_loop', a => loopOp(a[0], a[1], a[2], a[3])),
    print: new Bi('print', a => doPrint(a)),
    range: new Bi('range', a => a.length === 1 ? new Range(0, concreteInt(a[0], 'range')) : new Range(concreteInt(a[0], 'range'), concreteInt(a[1], 'range'))),
    len: new Bi('len', a => a[0] instanceof Tensor ? (mode === 'fx' ? sizeProxy(a[0], 0) : shapeOf(a[0]).dims[0]) : a[0] instanceof Shape ? a[0].dims.length : a[0].length),
    float: new Bi('float', a => a[0] instanceof Tensor ? item(a[0]) : symVal(a[0])),
    int: new Bi('int', a => a[0] instanceof Tensor ? item(a[0]) : a[0] instanceof Sym ? a[0] : Math.trunc(symVal(a[0]))),
    bool: new Bi('bool', a => truth(a[0])),
    abs: new Bi('abs', a => Math.abs(symVal(a[0]))), round: new Bi('round', a => { const p = 10 ** (a[1] || 0); return Math.round(symVal(a[0]) * p) / p; }),
  };
  const torch = new Mod('torch', {...fns, cond: fns.cond}), F = new Mod('F', fns), lax = new Mod('lax', {cond: fns.cond, fori_loop: fns.fori_loop});
  const jnp = new Mod('jnp', fns), nn = new Mod('nn', {functional: F});
  torch.attrs.nn = nn;
  const builtins = {...fns, torch, F, jnp, np: jnp, lax, jax: new Mod('jax', {numpy: jnp, lax, nn: F})};

  function sizeProxy(t, d) { const r = new Tensor([], null); r.isInt = true; r.node = rec('size', [imp(t)], [], {axis: d}); r.seg = seg(); r.dsrc = []; return r; }
  function shapeOf(t) {
    if (mode === 'fx') return new Shape(t.shape.map((_, d) => ({lazy: () => sizeProxy(t, d)})));
    if (mode === 'dynamo' || mode === 'export') { const ds = dsrcIn(t); return new Shape(t.shape.map((n, d) => ds[d].k === 'c' ? n : new Sym(ds[d], n))); }
    return new Shape(t.shape.slice());
  }
  function getattr(o, name) {
    if (o instanceof Mod) { if (name in o.attrs) return o.attrs[name]; throw new PyErr(`AttributeError: module '${o.name}' has no attribute '${name}' (on this page)`, st.line); }
    if (o instanceof Tensor) {
      if (name === 'shape') return shapeOf(o);
      if (name === 'T') return top('transpose', [o]);
      if (name === 'item') return new Bi('item', () => item(o));
      if (name === 'size') return new Bi('size', a => { const s = shapeOf(o); return a.length ? dimAt(s, concreteInt(a[0], 'size')) : s; });
      if (name === 'dim' || name === 'ndim') return name === 'dim' ? new Bi('dim', () => o.shape.length) : o.shape.length;
      if (['sum', 'mean', 'max'].includes(name)) return new Bi(name, (a, kw) => reduce(name, o, kw, a[0]));
      if (name === 'softmax') return new Bi(name, (a, kw) => top('softmax', [o], {axis: ax(kw, a[0])}));
      if (UN.has(name)) return new Bi(name, () => top(name, [o]));
      throw new PyErr(`AttributeError: 'Tensor' object has no attribute '${name}' (on this page)`, st.line);
    }
    throw new PyErr(`AttributeError: '${tname(o)}' object has no attribute '${name}'`, st.line);
  }
  function dimAt(s, i) { const x = s.dims[i < 0 ? i + s.dims.length : i]; if (x === undefined) throw new PyErr('IndexError: tuple index out of range', st.line); return x && x.lazy ? x.lazy() : x; }
  const tname = v => v instanceof Tensor ? 'Tensor' : v instanceof Shape ? 'Size' : v instanceof Fn || v instanceof Bi ? 'function' : v === null || v === undefined ? 'NoneType' : typeof v === 'number' ? (Number.isInteger(v) ? 'int' : 'float') : typeof v === 'string' ? 'str' : Array.isArray(v) ? 'tuple' : v instanceof Num ? 'float' : typeof v;

  /* ---- expressions ---- */
  function binop(op, a, b) {
    if (a instanceof Tensor || b instanceof Tensor) {
      const m = {'+': 'add', '-': 'sub', '*': 'mul', '/': 'div', '@': 'matmul'}[op];
      if (!m) throw new PyErr(`operator ${op} on tensors is not supported on this page`, st.line);
      return top(m, [a, b]);
    }
    if (a instanceof Sym || b instanceof Sym) {
      const va = symVal(a), vb = symVal(b);
      const v = {'+': va + vb, '-': va - vb, '*': va * vb, '//': Math.floor(va / vb), '%': va % vb}[op];
      if (v === undefined) return op === '/' ? va / vb : va ** vb;
      return new Sym({k: 'bin', op, a: toE(a), b: toE(b)}, v);
    }
    const x = symVal(a), y = symVal(b);
    if (typeof x === 'string' || typeof y === 'string') { if (op === '+') return String(x) + String(y); throw new PyErr('TypeError: unsupported operand for str', st.line); }
    if (typeof x !== 'number' && typeof x !== 'boolean' || typeof y !== 'number' && typeof y !== 'boolean') throw new PyErr(`TypeError: unsupported operand type(s) for ${op}: '${tname(a)}' and '${tname(b)}'`, st.line);
    switch (op) { case '+': return x + y; case '-': return x - y; case '*': return x * y; case '/': if (y === 0) throw new PyErr('ZeroDivisionError: division by zero', st.line); return x / y; case '//': return Math.floor(x / y); case '%': return x % y; case '**': return x ** y; }
    throw new PyErr(`TypeError: unsupported operand type(s) for ${op}`, st.line);
  }
  function compare(op, a, b) {
    if (a instanceof Tensor || b instanceof Tensor) return top(CMP[op], [a, b]);
    if (a instanceof Sym || b instanceof Sym) return new Sym({k: 'cmp', op, a: toE(a), b: toE(b)}, CMPF[CMP[op]](symVal(a), symVal(b)));
    return CMPF[CMP[op]](symVal(a), symVal(b));
  }
  function lookup(name, sc) {
    const s = sc.get(name);
    if (s) {
      const v = s.v.get(name);
      if (!s.parent && mode === 'dynamo' && (typeof v === 'number' || typeof v === 'boolean')) {
        const S = seg();
        if (!(name in S.facts.globals)) { S.facts.globals[name] = v; S.guards.push({kind: 'global', text: `G['${name}'] == ${show(v)}`, check: f => f.globals[name] === v}); ev('guard', M.guardGlob(name, show(v))); }
      }
      return v;
    }
    if (name in builtins) return builtins[name];
    throw new PyErr(`NameError: name '${name}' is not defined`, st.line);
  }
  function evalX(e, sc) {
    switch (e.k) {
      case 'num': return e.v;
      case 'str': return e.v;
      case 'const': return e.v;
      case 'name': return lookup(e.v, sc);
      case 'tuple': return e.items.map(x => evalX(x, sc));
      case 'bin': return binop(e.op, evalX(e.a, sc), evalX(e.b, sc));
      case 'cmp': return compare(e.op, evalX(e.a, sc), evalX(e.b, sc));
      case 'un': { const a = evalX(e.a, sc); if (e.op === 'not') return !truth(a); if (a instanceof Tensor) return top('neg', [a]); if (a instanceof Sym) return binop('-', 0, a); return -symVal(a); }
      case 'bool': { const a = evalX(e.a, sc); const t = truth(a); return e.op === 'and' ? (t ? evalX(e.b, sc) : a) : (t ? a : evalX(e.b, sc)); }
      case 'attr': return getattr(evalX(e.o, sc), e.name);
      case 'index': { const o = evalX(e.o, sc), i = evalX(e.i, sc); if (o instanceof Shape) return dimAt(o, concreteInt(i, 'index')); if (Array.isArray(o)) return o[concreteInt(i, 'index')]; throw new PyErr('TypeError: indexing tensors is not supported on this page', st.line); }
      case 'call': {
        const f = evalX(e.f, sc), args = e.args.map(x => evalX(x, sc)), kw = {};
        for (const k in e.kw) kw[k] = evalX(e.kw[k], sc);
        return callV(f, args, kw);
      }
    }
    throw new PyErr('SyntaxError', e.line);
  }
  function callV(f, args, kw) {
    if (f instanceof Bi) return f.f(args, kw);
    if (f instanceof Fn) {
      if (++st.depth > 40) throw new PyErr(M.depth, st.line);
      const sc = new Scope(f.scope), line = st.line;
      f.params.forEach((p, i) => sc.v.set(p, p in kw ? kw[p] : args[i]));
      if (f.params.some((p, i) => args[i] === undefined && !(p in kw))) throw new PyErr(`TypeError: ${f.name}() missing an argument`, st.line);
      try { const r = exec(f.body, sc); return r ? r.ret : null; } finally { st.depth--; st.line = line; }
    }
    throw new PyErr(`TypeError: '${tname(f)}' object is not callable`, st.line);
  }
  function hint(v, name) {
    if (v instanceof Tensor) {
      v.hint = name;
      if (traced && v.seg && v.seg === st.cur) { const n = v.seg.g.nodes[v.node]; if (n.op !== 'input' && !n.name) n.name = uniq(v.seg, name); }
    } else if (v instanceof Num) v.hint = name;
  }
  /* does an expression read a size (x.shape, x.size(…))? */
  function usesShape(e) {
    if (!e || typeof e !== 'object') return false;
    if (e.k === 'attr' && e.name === 'shape') return true;
    if (e.k === 'call' && e.f && e.f.k === 'attr' && e.f.name === 'size') return true;
    return ['a', 'b', 'o', 'i', 'f'].some(k => usesShape(e[k])) || (e.args || e.items || []).some(usesShape);
  }
  function exec(stmts, sc) {
    for (const s of stmts) {
      if (++st.steps > 20000) throw new PyErr(M.steps, s.line);
      st.line = s.line;
      switch (s.k) {
        case 'def': sc.v.set(s.name, new Fn(s.name, s.params, s.body, sc)); break;
        case 'assign': { let v = evalX(s.e, sc); if (s.op) v = binop(s.op, lookup(s.name, sc), v); sc.v.set(s.name, v); hint(v, s.name); break; }
        case 'expr': evalX(s.e, sc); break;
        case 'pass': break;
        case 'return': return {ret: s.e ? evalX(s.e, sc) : null};
        case 'if': {
          const cv = evalX(s.cond, sc), c = truth(cv); st.line = s.line;
          // a trace decides an if on a size like any other: the branch taken is all the graph keeps (no warning is claimed)
          if (mode === 'trace' && !(cv instanceof Tensor) && usesShape(s.cond)) { st.baked++; ev('bake', M.bakeBranch(c)); }
          const r = exec(c ? s.body : s.orelse, sc); if (r) return r; break;
        }
        case 'for': {
          const it = evalX(s.it, sc);
          if (!(it instanceof Range)) throw new PyErr(Array.isArray(it) ? 'only for … in range(…) loops are supported on this page' : `TypeError: '${tname(it)}' object is not iterable`, s.line);
          let n = 0;
          for (let i = it.lo; i < it.hi; i++) { st.line = s.line; sc.v.set(s.v, i); n++; const r = exec(s.body, sc); if (r) { if (traced) ev('unroll', M.unroll(n), s.line); return r; } }
          if (traced) ev('unroll', M.unroll(n), s.line);
          break;
        }
        case 'while': {
          let n = 0;
          for (;;) { st.line = s.line; if (!truth(evalX(s.cond, sc))) break; if (++n > 1000) throw new PyErr(M.steps, s.line); const r = exec(s.body, sc); if (r) return r; }
          if (traced) ev('unroll', M.unroll(n), s.line);
          break;
        }
      }
    }
    return null;
  }

  /* ---- run ---- */
  const res = {mode, ok: false, error: null, segs: [], events: st.events, out: st.out, breaks: st.breaks, viol: st.viol, launched: st.launched, value: null, params: [], st};
  let fn = null, ast;
  const glob = new Scope(null);
  try {
    ast = parse(src);
    exec(ast, glob);
    const defs = ast.filter(s => s.k === 'def');
    if (!defs.length) throw new PyErr(M.noFn, 1);
    fn = glob.v.get((defs.find(d => d.name === 'model') || defs[defs.length - 1]).name);
    res.fnName = fn.name; res.fnLine = (defs.find(d => d.name === fn.name)).line;
    // the call line: arguments, evaluated eagerly with randn(...) drawing deterministic data
    let k = 0; const R = rng(opt.seed || 7);
    const call = opt.argv || evalArgs(argsSrc, R, () => k++);
    if (call.length !== fn.params.length) throw new PyErr(M.args(fn.params.length), res.fnLine);
    res.args = call;
    const vals = call.map((v, i) => {
      const p = fn.params[i];
      if (!traced) return v;
      if (v instanceof Tensor) {
        const S = seg(), t = new Tensor(v.shape.slice(), hasData ? v.data : null);
        const {id, name} = placeholder(S, p, t); t.seg = S; t.node = id; t.hint = p; t.dsrc = t.shape.map((_, d) => symDim(name, d));
        return t;
      }
      if (typeof v === 'number') {
        if (mode === 'trace') throw new PyErr(E.trInt, res.fnLine, true);
        if (mode === 'fx' || mode === 'jax') { const S = seg(), t = new Tensor([], null); t.isInt = true; const {id} = placeholder(S, p, t, {scalar: true}); t.seg = S; t.node = id; t.hint = p; t.dsrc = []; return t; }
        if (mode === 'dynamo') { const S = seg(); S.facts.ints[p] = v; S.guards.push({kind: 'int', text: `L['${p}'] == ${v}`, check: f => f.ints[p] === v}); ev('guard', M.guardInt(p, v), res.fnLine); }
        if (mode === 'export') ev('info', M.specInt(p, v), res.fnLine);
        return v;
      }
      return v;
    });
    st.line = res.fnLine;
    const r = callV(fn, vals, {});
    res.value = r;
    // outputs: every tensor returned leaves the graph that computed it
    const outs = Array.isArray(r) ? r : [r];
    for (const t of outs) if (t instanceof Tensor && traced) {
      if (st.cur && t.seg !== st.cur && t.seg) { if (!t.seg.g.outputs.includes(t.node)) t.seg.g.outputs.push(t.node); }
      else { const id = imp(t); const S = seg(); if (!S.g.outputs.includes(id)) S.g.outputs.push(id); }
    }
    res.ok = true;
  } catch (e) {
    if (!(e instanceof PyErr)) { e = new PyErr(String(e && e.message || e), st.line); }
    res.error = {msg: e.message, line: e.line, tool: e.tool};
  }
  res.segs = st.segs.filter(S => S.g.nodes.some(n => n.op !== 'input' && n.op !== 'const'));
  res.segs.forEach((S, i) => { S.index = i; S.guardsAll = guardsOf(S); });
  return res;
}
function evalArgs(s, R, next) {
  const out = [];
  const parts = splitTop(s);
  for (const p of parts) {
    const m = /^\s*(-?)\s*(randn|ones|zeros)\s*\(([^)]*)\)\s*(?:\*\s*(-?[\d.]+))?\s*$/.exec(p);
    if (m) {
      const dims = m[3].split(',').map(x => x.trim()).filter(Boolean).map(Number);
      if (dims.some(d => !Number.isInteger(d) || d < 1 || d > 512)) throw new PyErr(ru ? 'Размеры в строке вызова: целые от 1 до 512.' : 'Sizes in the call line: integers from 1 to 512.', 0);
      if (size(dims) > 262144) throw new PyErr(ru ? 'Тензор в строке вызова слишком велик для страницы.' : 'A tensor in the call line is too large for this page.', 0);
      const sg = m[1] ? -1 : 1, sc = m[4] ? +m[4] : 1; next();
      const d = Float32Array.from({length: size(dims)}, () => m[2] === 'randn' ? sg * sc * R() : sg * sc * (m[2] === 'ones' ? 1 : 0));
      out.push(new Tensor(dims, d));
    } else if (/^\s*-?\d+(\.\d+)?\s*$/.test(p)) out.push(+p);
    else throw new PyErr((ru ? 'Строка вызова: ожидаются randn(…), ones(…), zeros(…) или числа, а не ' : 'Call line: expected randn(…), ones(…), zeros(…) or numbers, not ') + p.trim(), 0);
  }
  return out;
}
function splitTop(s) { const out = []; let d = 0, cur = ''; for (const c of s) { if (c === '(') d++; if (c === ')') d--; if (c === ',' && !d) { out.push(cur); cur = ''; } else cur += c; } if (cur.trim()) out.push(cur); return out; }

/* the guards Dynamo would install for one graph: each input tensor's dtype and sizes, plus the
   values the trace read (ints, globals, specialised floats) */
function guardsOf(S, dynDims) {
  const gs = [];
  for (const i of S.inputs) {
    if (i.t.isInt) continue;
    const dd = dynDims && dynDims[i.name] || new Set(), sh = i.t.shape;
    const txt = `check_tensor(L['${i.name}'], float32, size=[${sh.map((n, d) => dd.has(d) ? 'None' : n).join(', ')}])`;
    // check_tensor accepts any size on a dynamic dimension; the size's own guard (2 <= size) is the one that fails for 0 or 1
    gs.push({kind: 'tensor', text: txt, name: i.name, check: f => { const s = f.shapes[i.name]; return !!s && s.length === sh.length && s.every((n, d) => dd.has(d) || n === sh[d]); }});
    dd.forEach(d => gs.push({kind: 'dyn', text: `2 <= L['${i.name}'].size()[${d}]`, check: f => { const s = f.shapes[i.name]; return !!s && s[d] >= 2; }}));
  }
  return gs.concat(S.guards);
}

/* replay a captured graph on new inputs (what a cached trace does) */
function replay(g, inputs) {
  const val = [];
  for (const n of g.nodes) {
    if (n.op === 'input') { const v = inputs[n.name]; if (!v) throw new Error('missing input ' + n.name); val.push(v); continue; }
    if (n.op === 'const') { val.push({shape: [], data: Float32Array.of(n.value)}); continue; }
    const A = n.args.map(a => val[a]);
    if (n.op === 'size') { val.push({shape: [], data: Float32Array.of(A[0].shape[n.axis])}); continue; }
    if (n.op === 'cond') {
      const keys = Object.keys(n.sub), b = A[0].data[0] !== 0, sub = n.sub[keys[b ? 0 : 1]];
      const ins = {}; sub.nodes.filter(m => m.op === 'input').forEach((m, i) => { ins[m.name] = A[i + 1]; });
      const r = replay(sub, ins); val.push(r[0]); continue;
    }
    const at = {axis: n.axis};
    const shape = shapeRule(n.op, A.map(a => a.shape), at, n.line);
    val.push({shape, data: compute(n.op, A, shape, at)});
  }
  return g.outputs.map(o => val[o]);
}

/* the captured graph as a program in the toy language, when it uses only the toy's operations */
function toToy(g) {
  if (g.nodes.some(n => !TOY.has(n.op) || n.scalar || (n.op === 'input' && !n.shape.length))) return null;
  const nm = {}, used = new Set(), lines = [], fixedOut = new Set(g.outputs);
  const name = (n, base) => { let b = String(base).replace(/\W/g, '_'); if (['input', 'output', 'param', 'relu', 'exp', 'log', 'tanh', 'sigmoid', 'sqrt', 'gelu', 'sum', 'max', 'mean', 'softmax', 'transpose', 'matmul'].includes(b)) b += '_'; let s = b, k = 0; while (used.has(s)) s = `${b}${++k}`; used.add(s); return s; };
  const ref = id => { const n = g.nodes[id]; return n.op === 'const' ? String(n.value) : nm[id]; };
  for (const n of g.nodes) {
    if (n.op === 'const') continue;
    if (n.op === 'input') { nm[n.id] = name(n, n.name); lines.push(`input ${nm[n.id]}[${n.shape.join(', ')}]`); continue; }
    const a = n.args.map(ref);
    const e = BIN.has(n.op) ? `${a[0]} ${{add: '+', sub: '-', mul: '*', div: '/'}[n.op]} ${a[1]}` : n.op === 'matmul' ? `${a[0]} @ ${a[1]}` : n.op === 'neg' ? `-${a[0]}` : n.op === 'transpose' ? `${a[0]}.T` : RED.has(n.op) || n.op === 'softmax' ? `${n.op}(${a[0]}, axis=${n.axis})` : `${n.op}(${a[0]})`;
    nm[n.id] = name(n, n.name || 't' + n.id);
    lines.push(`${nm[n.id]} = ${e}`);
  }
  void fixedOut;
  lines.push(`output ${g.outputs.map(o => nm[o]).join(', ')}`);
  return lines.join('\n');
}
/* SSA text with the subgraphs of cond and loop operations indented under them */
function ssa(g, ind = '') {
  const base = TC.toText(g).split('\n');
  const out = [];
  for (const line of base) {
    out.push(ind + line);
    const m = /^%(\d+) = (cond|scan|while)\b/.exec(line);
    if (m) { const n = g.nodes[+m[1]]; for (const k in n.sub) { out.push(`${ind}    ${k} {`); out.push(ssa(n.sub[k], ind + '      ')); out.push(`${ind}    }`); } }
  }
  out.push(ind + (ind ? 'yield ' : 'return ') + g.outputs.map(o => '%' + o).join(', '));
  return out.join('\n');
}

window.CAP = {capture, parse, lex, replay, toToy, ssa, guardsOf, MODES, evalE, strE, size, PyErr, Tensor, evalArgs, rng};
}

/* ================= the page ================= */
{
if (typeof document === 'undefined' || !document.getElementById('src')) { /* engine only (tests) */ }
else {
const {$, esc, nf, seg, safe, lang, pl} = window.G, TC = window.TC, C = window.CAP;
/* a graph figure grows with the number of rows of its graph, so that nodes keep a readable height (the CSS min-height stays the floor) */
const fitH = (fig, g) => { const h = TC.layout(g).rows * 48 + 64 + 'px'; if (fig.style.height !== h) fig.style.height = h; };
const ru = lang === 'ru';
const L = ru ? {
  modes: ['eager', 'torch.jit.trace', 'torch.fx', 'jax.make_jaxpr', 'TorchDynamo', 'torch.export'],
  modeShort: ['eager', 'jit.trace', 'fx', 'JAX', 'Dynamo', 'export'],
  modeHow: [
    'Eager: каждая операция выполняется, как только Python до неё дошёл. Графа нет.',
    'torch.jit.trace: функция выполняется один раз на настоящих тензорах; записывается каждая выполненная операция. Решения Python остаются в трассе константами.',
    'torch.fx.symbolic_trace: функция выполняется на объектах Proxy без данных и без форм, и каждая операция над Proxy записывается.',
    'jax.make_jaxpr: функция выполняется на абстрактных значениях, у которых известны форма и тип, но не содержимое.',
    'TorchDynamo: интерпретирует байткод функции, записывает в граф то, что может, остальное оставляет Python и ставит охранные условия.',
    'torch.export: тот же захват, что у Dynamo, но разрыв графа считается ошибкой, поэтому результат — один граф или ничего.'],
  graph: k => `граф ${k}`, ops: n => `${n} опер.`, noGraph: 'графа нет', brk: 'разрыв',
  kv: ['операции в графах', 'графы', 'охранные условия', 'предупреждения, разрывы, ошибки'],
  eagerFig: n => `Eager: ${n} ${pl(n, 'операция запущена', 'операции запущены', 'операций запущено')} по одной, по мере того как Python до них доходил. Ничего не записано.`,
  ok: m => `Захвачено (${m}).`, err: (l, m) => `Строка ${l}: ${m}`, errArgs: m => `Строка вызова: ${m}`,
  printed: ['при выполнении', 'при трассировке'], none: 'ничего не напечатано',
  toyGate: k1 => `Игрушечный компилятор читает эту программу обратно. После конвейера глав 4–5 без слияния получается ${k1} ${pl(k1, 'ядро', 'ядра', 'ядер')}. Число ядер после слияния зависит от того, как сливается softmax, а об этом спрашивает <a href="fusion.html#p-softmax">вопрос «Предскажите» главы 5</a>.`,
  irNone: 'Граф не записан.', toyOk: (k1, k2) => `Игрушечный компилятор читает эту программу обратно. После конвейера глав 4–5 получается ${k1} ${pl(k1, 'ядро', 'ядра', 'ядер')} без слияния и ${k2} после слияния.`,
  toyNo: 'В графе есть операции, которых нет в игрушечном языке (сравнения, where, cond, item, size), или скалярный вход, поэтому в виде игрушечной программы его не записать. Текст графа выше полный.',
  dead: 'Пунктиром показаны значения, которые вычислены, но не идут ни в один выход, и их читает Python.',
  presets: ['Чистый перцептрон', 'if по значению', 'if по форме', 'Цикл Python', 'print и .item()', 'where вместо if', 'cond вместо if'],
  trGraph: 'Граф трассировки появится, когда вы ответите на вопрос «Предскажите» выше (или нажмёте «Показать всё равно» в листинге).', trGate: 'Что трассировка делает с этой строкой, спрашивает <a href="#p-trace">вопрос «Предскажите»</a> выше; её сообщения появятся, когда вы на него ответите.',
  trHow: 'torch.jit.trace: функция выполняется один раз на настоящих тензорах; записывается каждая выполненная операция.',
  knTh: 'Выражение', knCap: 'Каждая ячейка получена запуском этого трассировщика: x = randn(8, 64).',
  knVal: 'значение', knNode: 'узел графа', knBrk: 'разрыв графа', knErr: 'ошибка', knPrint: 'напечатано',
  lpM: ['цикл Python', 'lax.fori_loop'], lpK: ['операций в графе', 'узлов с подграфами', 'итераций'],
  lpCap: (m, n) => m ? `fori_loop: тело записано один раз, как подграф операции scan (границы известны при трассировке). Граф не растёт с n = ${n}.` : `Цикл Python выполняется при трассировке, и в граф попадает каждая итерация. При n = ${n} граф повторяет тело ${n} ${pl(n, 'раз', 'раза', 'раз')}.`,
  dyNone: 'В этой программе разрывов нет, поэтому Dynamo заменяет вызов одним скомпилированным графом под охранными условиями.',
  dyErr: 'Сначала исправьте программу в начале страницы.',
  dyHead: 'набросок того, что строит Dynamo (не его вывод)', dyFirst: 'компилируется, когда ветвь впервые выполнится',
  gsP: ['gelu(x @ W + b)', 'if по форме', 'if по значению', 'глобальная n'],
  gsS: ['по умолчанию', 'dynamic=False', 'mark_dynamic(x, 0)'],
  gsVary: ['', '', 'вызвать с x / 10', 'вызвать с n = 4'],
  gsTh: ['вызов', 'вход', 'Dynamo', 'почему', 'torch.jit.trace'],
  hit: k => `взят граф ${k} из кэша`, comp: 'компиляция', recomp: 'перекомпиляция', limit: 'предел кэша: дальше eager',
  first: 'первый вызов', failed: g => `не выполнено охранное условие ${g}`, newBranch: 'новая ветвь: продолжение ещё не компилировалось',
  trOk: 'верно', trBad: d => `неверно: расхождение ${d}`, trErr: 'ошибка формы', trFirst: 'трассировка',
  gsK: (n, c) => `Элементов в кэше: ${n}; компиляций: ${c}.`, gsCache: 'Кэш (элементы и их охранные условия)',
  mdErr: 'ошибка компиляции', mdWhy: 'размер 1 специализируется, а mark_dynamic по текущей документации PyTorch «Dynamic Shapes» (новее записанной версии) в таком случае завершается ошибкой; maybe_mark_dynamic специализировал бы размер без ошибки',
  zero: 'размер 0 виджет не моделирует', zeroDy: 'не моделируется',
  exP: ['слой со смещением', 'if по форме', 'сумма двух входов'], exStatic: 'статический',
  exOk: 'Экспорт пройдёт: все охранные условия выполняются на всём диапазоне.', exBad: n => `Экспорт откажет: ${n} ${pl(n, 'нарушение', 'нарушения', 'нарушений')} ограничений.`,
  exRange: 'диапазоны', exErr: 'Экспорт не удался: ',
  cmRows: ['torch.jit.trace', 'torch.fx', 'jax.make_jaxpr', 'TorchDynamo', 'torch.export'],
  cmCell: {graph: 'один граф', spec: 'граф, но значение или решение зашито', side: 'граф; побочный эффект выпал', brk: n => `${n} ${pl(n, 'граф', 'графа', 'графов')}, разрывы`, err: 'ошибка', op: 'граф с операцией потока управления'},
  cmCap: 'Нажмите ячейку, чтобы открыть этот случай в трассировщике наверху.',
  rcTh: ['настройка', 'вызов', 'пакет', 'записано: новый граф', 'модель страницы'],
  rcMissing: 'Записи gpu_recompiles в этой сборке нет, поэтому таблица пуста.',
} : {
  modes: ['eager', 'torch.jit.trace', 'torch.fx', 'jax.make_jaxpr', 'TorchDynamo', 'torch.export'],
  modeShort: ['eager', 'jit.trace', 'fx', 'JAX', 'Dynamo', 'export'],
  modeHow: [
    'Eager: each operation runs as soon as Python reaches it. There is no graph.',
    'torch.jit.trace: the function runs once on real tensors and every operation it executes is recorded. Python\'s decisions stay in the trace as constants.',
    'torch.fx.symbolic_trace: the function runs on Proxy objects with no data and no shapes, and every operation on a Proxy is recorded.',
    'jax.make_jaxpr: the function runs on abstract values, whose shape and type are known and whose contents are not.',
    'TorchDynamo: interprets the function\'s bytecode, records what it can into a graph, leaves the rest to Python and installs guards.',
    'torch.export: the same capture as Dynamo, but a graph break is an error, so the result is one graph or nothing.'],
  graph: k => `graph ${k}`, ops: n => `${n} op${n === 1 ? '' : 's'}`, noGraph: 'no graph', brk: 'break',
  kv: ['operations in graphs', 'graphs', 'guards', 'warnings, breaks, errors'],
  eagerFig: n => `Eager: ${n} operations launched one at a time, as Python reached them. Nothing is recorded.`,
  ok: m => `Captured (${m}).`, err: (l, m) => `Line ${l}: ${m}`, errArgs: m => `Call line: ${m}`,
  printed: ['when run', 'while tracing'], none: 'nothing printed',
  toyGate: k1 => `The toy compiler reads this program back. After the pipeline of chapters 4–5 it has ${k1} kernels unfused. How many are left after fusion depends on how softmax fuses, which is what <a href="fusion.html#p-softmax">the Predict of chapter 5</a> asks.`,
  irNone: 'No graph was recorded.', toyOk: (k1, k2) => `The toy compiler reads this program back. After the pipeline of chapters 4–5 it has ${k1} kernels unfused and ${k2} fused.`,
  toyNo: 'The graph has operations the toy language lacks (comparisons, where, cond, item, size), or a scalar input, so it cannot be written as a toy program. The graph text above is complete.',
  dead: 'Dashed nodes are computed but are not part of any output, and Python reads them.',
  presets: ['A clean MLP', 'if on a value', 'if on a shape', 'A Python loop', 'print and .item()', 'where instead of if', 'cond instead of if'],
  trGraph: 'The traced graph appears once you answer the Predict above (or press "Show anyway" in the listing).', trGate: 'What the trace does with this line is what <a href="#p-trace">the Predict</a> above asks; its messages appear once you have answered it.',
  trHow: 'torch.jit.trace: the function runs once on real tensors and every operation it executes is recorded.',
  knTh: 'Expression', knCap: 'Every cell comes from running this tracer: x = randn(8, 64).',
  knVal: 'value', knNode: 'a graph node', knBrk: 'graph break', knErr: 'error', knPrint: 'printed',
  lpM: ['Python loop', 'lax.fori_loop'], lpK: ['operations in the graph', 'nodes with subgraphs', 'iterations'],
  lpCap: (m, n) => m ? `fori_loop: the body is recorded once, as the subgraph of a scan operation (the bounds are known while tracing). The graph does not grow with n = ${n}.` : `The Python loop runs while tracing, and every iteration lands in the graph. With n = ${n} the graph repeats the body ${n} times.`,
  dyNone: 'This program has no graph break, so Dynamo replaces the call with one compiled graph under guards.',
  dyErr: 'Fix the program at the top of the page first.',
  dyHead: 'a sketch of what Dynamo builds (not its output)', dyFirst: 'compiled the first time this branch runs',
  gsP: ['gelu(x @ W + b)', 'if on a shape', 'if on a value', 'a global n'],
  gsS: ['default', 'dynamic=False', 'mark_dynamic(x, 0)'],
  gsVary: ['', '', 'call with x / 10', 'call with n = 4'],
  gsTh: ['call', 'input', 'Dynamo', 'why', 'torch.jit.trace'],
  hit: k => `reuses graph ${k} from the cache`, comp: 'compile', recomp: 'recompile', limit: 'cache limit: eager from now on',
  first: 'first call', failed: g => `guard failed: ${g}`, newBranch: 'new branch: its continuation was never compiled',
  trOk: 'right', trBad: d => `wrong: off by ${d}`, trErr: 'shape error', trFirst: 'traced',
  gsK: (n, c) => `Cache entries: ${n}; compilations: ${c}.`, gsCache: 'The cache (entries and their guards)',
  mdErr: 'compile error', mdWhy: 'size 1 is specialised, and the current PyTorch documentation "Dynamic Shapes" (newer than the recorded version) says mark_dynamic fails when its dimension gets specialised; maybe_mark_dynamic would specialise it without an error',
  zero: 'this widget does not model size 0', zeroDy: 'not modelled',
  exP: ['layer with a bias', 'if on a shape', 'sum of two inputs'], exStatic: 'static',
  exOk: 'Export succeeds: every guard holds over the whole range.', exBad: n => `Export fails: ${n} constraint violation${n === 1 ? '' : 's'}.`,
  exRange: 'ranges', exErr: 'Export failed: ',
  cmRows: ['torch.jit.trace', 'torch.fx', 'jax.make_jaxpr', 'TorchDynamo', 'torch.export'],
  cmCell: {graph: 'one graph', spec: 'a graph, a value or decision baked in', side: 'a graph; side effect dropped', brk: n => `${n} graphs, breaks`, err: 'error', op: 'a graph with a control-flow op'},
  cmCap: 'Pick a cell to open that case in the tracer at the top.',
  rcTh: ['setting', 'call', 'batch', 'recorded: new graph', 'this page\'s model'],
  rcMissing: 'The record gpu_recompiles is missing from this build, so the table is empty.',
};

const PRE = [
[`def model(x, W1, W2):
    h = gelu(x @ W1)
    return softmax(h @ W2, axis=1)`, 'randn(8, 64), randn(64, 128), randn(128, 10)'],
[`def model(x, W):
    h = relu(x @ W)
    if h.sum() > 100:      # ${ru ? 'зависит от данных' : 'depends on the data'}
        h = h / 2
    return tanh(h)`, 'randn(8, 64), randn(64, 32)'],
[`def model(x, W):
    h = x @ W
    if x.shape[0] > 4:     # ${ru ? 'зависит от формы' : 'depends on a shape'}
        h = relu(h)
    return h`, 'randn(8, 64), randn(64, 32)'],
[`n = 3                      # ${ru ? 'глобальная переменная' : 'a global'}

def model(x, W):
    h = x
    for i in range(n):
        h = tanh(h @ W)
    return h`, 'randn(8, 32), randn(32, 32)'],
[`def model(x, W):
    h = relu(x @ W)
    s = h.sum().item()     # ${ru ? 'число float в Python' : 'a Python float'}
    print("sum", s)
    return h / s`, 'randn(8, 64), randn(64, 32)'],
[`def model(x, W):
    h = relu(x @ W)
    big = h.sum() > 100
    return where(big, h / 2, h)`, 'randn(8, 64), randn(64, 32)'],
[`def half(h):
    return h / 2

def keep(h):
    return h

def model(x, W):
    h = relu(x @ W)
    h = cond(h.sum() > 100, half, keep, (h,))
    return tanh(h)`, 'randn(8, 64), randn(64, 32)'],
];

/* ---------------- hero: the live tracer ---------------- */
let mode = 4, pick = 0, last = null, preI = 1;
/* The Predict p-trace asks what a jit trace does on data that would take the other branch. Until it is answered,
   the trace's warnings and baked-in decisions in the listing, and the sentence about decisions in the mode note,
   wait behind a note (the listing below the Predict is one click away from it). */
let trPeek = false, smPeek = false;
const trHidden = () => mode === 1 && !trPeek && !G.answered('p-trace');
const SRC = $('src'), ARGS = $('args');
function setPreset(i, m) {
  preI = i; SRC.value = PRE[i][0]; ARGS.value = PRE[i][1];
  [...$('pre').children].forEach((b, k) => { b.classList.toggle('on', k === i); b.setAttribute('aria-pressed', k === i); });
  if (m !== undefined) { mode = m; [...$('mode').children].forEach((b, k) => { b.classList.toggle('on', k === m); b.setAttribute('aria-pressed', k === m); }); }
  pick = 0; run();
}
seg($('pre'), L.presets, 1, i => setPreset(i));
seg($('mode'), L.modes, mode, i => { mode = i; pick = 0; run(); });
const liveIds = g => { const s = new Set(), q = [...g.outputs]; while (q.length) { const i = q.pop(); if (s.has(i)) continue; s.add(i); q.push(...g.nodes[i].args); } return s; };
function run() {
  const r = C.capture(SRC.value, ARGS.value, C.MODES[mode]);
  last = r;
  if (pick >= r.segs.length) pick = 0;
  // message
  const M = $('msg');
  if (r.error) { M.className = 'err'; M.innerHTML = esc(r.error.line ? L.err(r.error.line, r.error.msg) : L.errArgs(r.error.msg)); }
  else { M.className = 'ok'; M.textContent = trHidden() ? L.trHow : L.modeHow[mode]; }
  // printed output
  $('out').innerHTML = r.out.length ? r.out.map(o => `<div><span class="w8">${L.printed[o.when === 'run' ? 0 : 1]}</span><code>${esc(o.text)}</code></div>`).join('') : `<div class="m">${L.none}</div>`;
  // segments strip
  const parts = [];
  if (mode === 0) parts.push(`<span class="sg none">${L.noGraph}</span>`);
  // while p-trace is open, the trace's operation and warning counts would give its answer away (the division is recorded)
  const hid = trHidden();
  r.segs.forEach((S, i) => {
    const nops = S.g.nodes.filter(n => n.op !== 'input' && n.op !== 'const').length;
    parts.push(`<button class="btn sg${i === pick ? ' on' : ''}" data-i="${i}" type="button">${L.graph(i + 1)} · ${L.ops(hid ? '?' : nops)}</button>`);
    if (S.brk) parts.push(`<span class="sg br" title="${esc(S.brk.reason)}">${L.brk} · ${S.brk.line}</span>`);
  });
  if (r.error) parts.push(`<span class="sg er">✕ ${r.error.line || ''}</span>`);
  $('segs').innerHTML = parts.join('');
  draw();
  // key figures
  const ops = r.segs.reduce((s, S) => s + S.g.nodes.filter(n => n.op !== 'input' && n.op !== 'const').length, 0);
  const guards = mode === 4 ? r.segs.reduce((s, S) => s + S.guardsAll.length, 0) : 0;
  const att = r.events.filter(e => ['warn', 'bake', 'break', 'side', 'viol'].includes(e.kind)).length + (r.error ? 1 : 0);
  $('kv').innerHTML = [[hid ? '?' : mode ? ops : r.launched.length + '*', L.kv[0]], [r.segs.length, L.kv[1]], [mode === 4 ? guards : '—', L.kv[2]], [hid ? '?' : att, L.kv[3]]].map(([v, l]) => `<div><b>${v}</b>${l}</div>`).join('');
  listing(r);
  irShow();
  safe(dyShow);
}
$('segs').addEventListener('click', e => { const b = e.target.closest('[data-i]'); if (b) { pick = +b.dataset.i; [...$('segs').querySelectorAll('[data-i]')].forEach(x => x.classList.toggle('on', +x.dataset.i === pick)); draw(); irShow(); } });
function draw() {
  const svg = $('gG'), r = last;
  if (trHidden()) { svg.innerHTML = `<text x="20" y="40" class="ax">${esc(L.trGraph)}</text>`; return; }  // the traced graph is p-trace's answer
  if (!r) return;
  if (mode === 0) {
    $('gF').style.height = '';
    // the sentence under the list is wrapped to the width of the figure, never cut
    const W = svg.clientWidth || 600, H = svg.clientHeight || 400, n = r.launched.length, rows = Math.min(n, 12);
    const words = L.eagerFig(n).split(' '), per = Math.max(16, Math.floor((W - 24) / 7.9)), lines = [''];
    for (const w of words) { const c = lines[lines.length - 1]; if (c && (c + ' ' + w).length > per) lines.push(w); else lines[lines.length - 1] = c ? c + ' ' + w : w; }
    const bh = Math.min(30, (H - 40 - lines.length * 17) / Math.max(rows, 1) - 6);
    // the notebook design preview draws each launch as an outlined, rounded row; the print design keeps its blocks
    const nb = document.documentElement.dataset.style === 'notebook';
    let s = r.launched.slice(0, 12).map((o, i) => (nb
      ? `<rect x="${W * 0.18}" y="${20 + i * (bh + 6)}" width="${W * 0.64}" height="${bh}" rx="8" fill="none" stroke="var(--frame)" stroke-width="1"/>`
      : `<rect x="${W * 0.18}" y="${20 + i * (bh + 6)}" width="${W * 0.64}" height="${bh}" fill="var(--s2)" stroke="var(--ln)" stroke-width="2"/>`) + `<text x="${W / 2}" y="${20 + i * (bh + 6) + bh / 2 + 5}" text-anchor="middle" font-family="var(--mono)" font-size="13">${i + 1}. ${esc(o.op)} → [${o.shape}]</text>`).join('');
    if (n > 12) s += `<text x="${W / 2}" y="${20 + 12 * (bh + 6) + 14}" text-anchor="middle" class="ax">+ ${n - 12}</text>`;
    s += lines.map((t, i) => `<text x="${W / 2}" y="${H - 14 - (lines.length - 1 - i) * 17}" text-anchor="middle" class="ax">${esc(t)}</text>`).join('');
    svg.innerHTML = s; return;
  }
  const S = r.segs[pick];
  if (!S) { svg.innerHTML = `<text x="20" y="40" class="ax">${esc(L.irNone)}</text>`; return; }
  const g = S.g.outputs.length ? S.g : {...S.g, outputs: [S.g.nodes.length - 1]};
  const live = liveIds(g), ghost = g.nodes.filter(n => !live.has(n.id) && n.op !== 'input' && n.op !== 'const').map(n => n.id);
  const mark = S.brk && S.brk.kind === 'jump' ? [g.outputs[0]] : [];
  fitH($('gF'), g); TC.draw(svg, g, {ghost, mark, nodeW: 104});
}
function listing(r) {
  const lines = SRC.value.split('\n'), segOf = {};
  r.segs.forEach((S, i) => S.lines.forEach(l => { (segOf[l] = segOf[l] || []).push(i + 1); }));
  const evs = {};
  r.events.forEach(e => (evs[e.line] = evs[e.line] || []).push(e));
  if (r.error && r.error.line) (evs[r.error.line] = evs[r.error.line] || []).push({kind: 'error', text: r.error.msg});
  const ICON = {warn: '!', bake: '■', break: '⟂', side: '↯', guard: '?', unroll: '↻', info: 'i', viol: '✕', error: '✕'};
  const hide = trHidden();
  $('lst').innerHTML = lines.map((t, i) => {
    const n = i + 1, sg = segOf[n] || [];
    const chips = sg.map(k => `<i class="c${k % 2 ? 1 : 2}">${k}</i>`).join('');
    const all = evs[n] || [], shown = hide ? all.filter(e => e.kind !== 'warn' && e.kind !== 'bake') : all;
    const gate = hide && shown.length < all.length ? `<div class="ev info gq"><b>?</b><span>${L.trGate}</span> <button class="btn sm" type="button">${esc(G.t('showAnyway'))}</button></div>` : '';
    const ev = shown.map(e => `<div class="ev ${e.kind}"><b>${ICON[e.kind] || '·'}</b>${esc(e.text)}</div>`).join('') + gate;
    return `<div class="ln${(evs[n] || []).some(e => e.kind === 'error' || e.kind === 'break') ? ' hot' : ''}"><span class="no">${n}</span><span class="ch">${chips}</span><code>${esc(t) || ' '}</code></div>${ev}`;
  }).join('');
}
$('lst').addEventListener('click', e => { if (e.target.closest('.gq button')) { trPeek = true; safe(run); } });
document.addEventListener('predicted', e => { if (e.detail === 'p-trace') safe(run); });
function irShow() {
  const r = last, S = r && r.segs[pick];
  $('ir').textContent = S ? C.ssa(S.g) + (r.segs.length > 1 ? `\n// ${L.graph(pick + 1)} / ${r.segs.length}` : '') : L.irNone;
  const toy = S && C.toToy(S.g.outputs.length ? S.g : {...S.g, outputs: [S.g.nodes.length - 1]});
  if (toy) {
    $('toy').textContent = toy;
    try {
      // both counts after the same passes (decomposition included), so that they differ only by fusion; with a
      // softmax in the program the fused count would give chapter 5's Predict (p-softmax) by subtraction
      const g = TC.compile(toy), st = TC.pipeline(g), k1 = TC.kernels(TC.unfused(st[st.length - 2].g)).length, k2 = TC.kernels(st[st.length - 1].g).length;
      const dead = S.g.nodes.some(n => !liveIds(S.g).has(n.id) && n.op !== 'const' && n.op !== 'input') ? ' ' + esc(L.dead) : '';
      const gate = g.nodes.some(n => n.op === 'softmax') && !smPeek && !G.answered('p-softmax');
      $('toyC').innerHTML = (gate ? L.toyGate(k1) : esc(L.toyOk(k1, k2))) + dead + (gate ? ` <button class="btn sm" type="button">${esc(G.t('showAnyway'))}</button>` : '');
      if (gate) $('toyC').querySelector('button').onclick = () => { smPeek = true; safe(irShow); };
    } catch (e) { $('toyC').textContent = String(e.message); }
  } else { $('toy').textContent = '—'; $('toyC').textContent = S ? L.toyNo : ''; }
}
let tmr = null;
const later = () => { clearTimeout(tmr); tmr = setTimeout(() => safe(run), 180); };
SRC.addEventListener('input', later); ARGS.addEventListener('input', later);
setPreset(1, 4);

/* ---------------- predict: a trace replayed on other data ---------------- */
safe(() => {
  const [src] = PRE[1];
  const R = C.rng(7), a = C.evalArgs('randn(8, 64), randn(64, 32)', R, () => 0);
  const tr = C.capture(src, '', 'trace', {argv: a});
  const neg = [new C.Tensor(a[0].shape, a[0].data.map(v => v / 10)), a[1]];
  const eager = C.capture(src, '', 'eager', {argv: neg}).value;
  const rep = C.replay(tr.segs[0].g, {x: {shape: neg[0].shape, data: neg[0].data}, W: {shape: a[1].shape, data: a[1].data}})[0];
  let d = 0, m = 0; for (let i = 0; i < rep.data.length; i++) { d = Math.max(d, Math.abs(rep.data[i] - eager.data[i])); m = Math.max(m, Math.abs(eager.data[i])); }
  const s1 = C.capture(src, '', 'eager', {argv: a});
  void s1;
  $('pD').textContent = nf(d, 3); $('pM').textContent = nf(m, 3);
});

/* ---------------- what a stand-in knows ---------------- */
const pyStr = v => v === true ? 'True' : v === false ? 'False' : String(v);
const PROBES = [
  ['x.shape[0]', 'return x.shape[0]'],
  ['x.shape[0] > 4', 'return x.shape[0] > 4'],
  ['bool(x.sum() > 0)', 'return bool(x.sum() > 0)'],
  ['x.sum().item()', 'return x.sum().item()'],
  ['print(x.mean())', 'print(x.mean())\n    return x'],
];
function knows() {
  const head = `<thead><tr><th>${L.knTh}</th>${L.modeShort.slice(1).map(m => `<th>${m}</th>`).join('')}</tr></thead>`;
  const rows = PROBES.map(([lab, body]) => {
    const cells = [1, 2, 3, 4, 5].map(m => {
      const r = C.capture(`def f(x):\n    ${body}`, 'randn(8, 64)', C.MODES[m]);
      if (r.error) return `<td class="k er" data-l="${L.modeShort[m]}"><b>${L.knErr}</b><small>${esc(r.error.msg.split(':')[0])}</small></td>`;
      if (r.out.length) return `<td class="k sd" data-l="${L.modeShort[m]}"><b>${L.knPrint}${r.breaks.length ? ' · ' + L.knBrk : ''}</b><small>${esc(r.out[0].text)}</small></td>`;
      if (r.breaks.length) return `<td class="k bk" data-l="${L.modeShort[m]}"><b>${L.knBrk}</b><small>${esc(pyStr(r.value instanceof C.Tensor ? '' : (r.value && r.value.v !== undefined ? +r.value.v.toPrecision(4) : r.value)))}</small></td>`;
      const v = r.value;
      if (v instanceof C.Tensor) { const S = r.segs[0], n = S && S.g.nodes[S.g.outputs[0]]; return `<td class="k nd" data-l="${L.modeShort[m]}"><b>${L.knNode}</b><small>${n ? esc(n.op) : ''}</small></td>`; }
      const txt = v && v.val !== undefined ? v.val : v && v.v !== undefined ? +v.v.toPrecision(4) : v;
      void 0;
      const warn = r.events.some(e => e.kind === 'warn');
      return `<td class="k vl${warn ? ' wn' : ''}" data-l="${L.modeShort[m]}"><b>${L.knVal}${warn ? ' !' : ''}</b><small>${esc(pyStr(txt))}</small></td>`;
    });
    return `<tr><td><code>${esc(lab)}</code></td>${cells.join('')}</tr>`;
  });
  $('knT').innerHTML = head + `<tbody>${rows.join('')}</tbody>`;
}
safe(knows);

/* ---------------- loops: unrolled or kept ---------------- */
let lpM = 0;
seg($('lpM'), L.lpM, 0, i => { lpM = i; safe(loops); });
$('lpN').addEventListener('input', () => safe(loops));
function loops() {
  const n = +$('lpN').value; $('lpNv').textContent = n;
  const src = lpM ? `def model(x, W):\n    def step(i, h):\n        return tanh(h @ W)\n    return fori_loop(0, ${n}, step, x)` : `def model(x, W):\n    h = x\n    for i in range(${n}):\n        h = tanh(h @ W)\n    return h`;
  $('lpS').textContent = src;
  const r = C.capture(src, 'randn(8, 32), randn(32, 32)', 'jax');
  const g = r.segs[0].g;
  fitH($('lpF'), g); TC.draw($('lpG'), g, {nodeW: 96});
  const ops = g.nodes.filter(x => x.op !== 'input' && x.op !== 'const').length, sub = g.nodes.filter(x => x.sub).length;
  $('lpK').innerHTML = [[ops, L.lpK[0]], [sub, L.lpK[1]], [n, L.lpK[2]]].map(([v, l]) => `<div><b>${v}</b>${l}</div>`).join('');
  $('lpC').textContent = L.lpCap(lpM, n);
  $('lpI').textContent = C.ssa(g);
}
safe(loops);

/* ---------------- Dynamo: the rewritten function ---------------- */
function dyShow() {
  const r = C.capture(SRC.value, ARGS.value, 'dynamo');
  const lines = SRC.value.split('\n');
  if (r.error) { $('dyL').innerHTML = ''; $('dyP').textContent = L.dyErr; return; }
  const segOf = {}; r.segs.forEach((S, i) => S.lines.forEach(l => { (segOf[l] = segOf[l] || []).push(i + 1); }));
  const brk = new Set(r.breaks.map(b => b.line));
  $('dyL').innerHTML = lines.map((t, i) => { const n = i + 1, ks = segOf[n] || []; return `<div class="ln${brk.has(n) ? ' hot' : ''}"><span class="no">${n}</span><span class="ch">${ks.map(k => `<i class="c${k % 2 ? 1 : 2}">${k}</i>`).join('')}${brk.has(n) ? '<i class="py">py</i>' : ''}</span><code>${esc(t) || ' '}</code></div>`; }).join('');
  const fn = C.parse(SRC.value).find(s => s.k === 'def' && s.name === r.fnName);
  const out = [`# ${L.dyHead}`, `def ${fn.name}(${fn.params.join(', ')}):`];
  const ins = S => S.inputs.map(i => i.name).join(', ');
  const outs = S => S.g.outputs.map(o => S.g.nodes[o].name || `t${o}`);
  const pad = (a, c) => a + ' '.repeat(Math.max(2, 40 - a.length)) + '# ' + c;
  const lineW = ru ? 'строка' : 'line', grW = ru ? 'граф' : 'graph';
  if (!r.breaks.length) {
    out.push(pad(`    return __compiled_graph_1(${ins(r.segs[0] || {inputs: []})})`, L.dyNone));
    $('dyP').textContent = out.join('\n'); return;
  }
  for (let bi = 0; bi < r.breaks.length; bi++) {
    const b = r.breaks[bi], S = r.segs.find(x => x.brk && x.brk.line === b.line), text = (lines[b.line - 1] || '').trim();
    if (S) out.push(pad(`    ${outs(S).map((o, i) => b.kind === 'jump' && i === 0 ? '__c' : o).join(', ')} = __compiled_graph_${S.index + 1}(${ins(S)})`, `${grW} ${S.index + 1}`));
    if (b.kind === 'jump') {
      const t = r.segs.find(x => x.key === `L${b.line}:true`), f = r.segs.find(x => x.key === `L${b.line}:false`);
      out.push(pad('    if __c:', `${lineW} ${b.line}: ${text}`));
      out.push(pad(`        return __resume_${b.line}_true(${t ? ins(t) : '…'})`, t ? `${grW} ${t.index + 1}` : L.dyFirst));
      out.push(pad(`    return __resume_${b.line}_false(${f ? ins(f) : '…'})`, f ? `${grW} ${f.index + 1}` : L.dyFirst));
      break;
    }
    out.push(pad(`    ${text}`, `Python, ${lineW} ${b.line}`));
    if (bi === r.breaks.length - 1) {
      const nx = r.segs.find(x => x.key === `L${b.line}`);
      out.push(nx ? pad(`    return __resume_${b.line}(${ins(nx)})`, `${grW} ${nx.index + 1}`) : '    …');
    }
  }
  $('dyP').textContent = out.join('\n');
}

/* ---------------- guards and the cache ---------------- */
const GSP = [
  [`def model(x, W, b):\n    return gelu(x @ W + b)`, B => `randn(${B}, 256), randn(256, 512), randn(512)`],
  [`def model(x, W):\n    h = x @ W\n    if x.shape[0] > 4:\n        h = relu(h)\n    return h`, B => `randn(${B}, 64), randn(64, 32)`],
  [`def model(x, W):\n    h = relu(x @ W)\n    if h.sum() > 100:\n        h = h / 2\n    return tanh(h)`, B => `randn(${B}, 64), randn(64, 32)`],
  [`n = 3\n\ndef model(x, W):\n    h = x\n    for i in range(n):\n        h = tanh(h @ W)\n    return h`, B => `randn(${B}, 32), randn(32, 32)`],
];
let gsP = 0, gsS = 0, gsCalls = [], gsCache = null, gsTrace = null, gsFrame = null, gsComp = 0;
seg($('gsP'), L.gsP, 0, i => { gsP = i; gsReset(); });
seg($('gsS'), L.gsS, 0, i => { gsS = i; gsReset(); });
function gsReset() {
  gsCalls = []; gsCache = new Map(); gsTrace = null; gsFrame = new Map(); gsComp = 0;
  $('gsVw').hidden = !L.gsVary[gsP]; $('gsVl').textContent = L.gsVary[gsP];
  $('gsCode').textContent = GSP[gsP][0];
  gsRender();
}
/* one call under torch.compile: run Dynamo's capture on these inputs, then for each graph it
   produces look up the cache entries at that code location and test their guards */
function gsCall(B, vary) {
  // size 0 is outside the model: say so instead of running some other size
  if (B === 0) { gsCalls.push({B, vary, steps: [], zero: true}); gsRender(); return; }
  let src = GSP[gsP][0];
  if (vary && gsP === 3) src = src.replace('n = 3', 'n = 4');
  const argv = C.evalArgs(GSP[gsP][1](B), C.rng(11 + B), () => 0);
  if (vary && gsP === 2) argv[0] = new C.Tensor(argv[0].shape, argv[0].data.map(v => v / 10));
  const r = C.capture(src, '', 'dynamo', {argv});
  const eager = C.capture(src, '', 'eager', {argv});
  const row = {B, vary, steps: []};
  // sizes 0 and 1 are specialised; a dimension marked with mark_dynamic that gets specialised is an error
  if (gsS === 2 && B < 2) row.steps.push({kind: 'mdfail', why: L.mdWhy});
  for (const S of row.steps.length ? [] : r.segs) {
    const key = S.key, ents = gsCache.get(key) || [];
    const f = S.facts;
    let hit = -1, why = '';
    for (let i = 0; i < ents.length; i++) {
      const bad = ents[i].guards.find(g => !g.check(f));
      if (!bad) { hit = i; break; }
      why = bad.text;
    }
    if (hit >= 0) { row.steps.push({kind: 'hit', k: ents[hit].id, key}); continue; }
    if (ents.length >= 8) { row.steps.push({kind: 'limit', key}); continue; }
    // which dimensions are dynamic in the new entry
    const dyn = {};
    if (gsS === 2) { const x = S.inputs.find(i => i.name === 'x'); if (x) dyn.x = new Set([0]); }
    if (gsS === 0 && gsFrame.has(key)) {
      const prev = gsFrame.get(key);
      for (const i of S.inputs) { const p = prev[i.name]; if (!p) continue; const d = new Set(prev.dyn[i.name] || []); i.t.shape.forEach((n, k) => { if (p[k] !== n) d.add(k); }); i.t.shape.forEach((n, k) => { if (n < 2) d.delete(k); }); if (d.size) dyn[i.name] = d; }
    }
    if (!gsFrame.has(key)) gsFrame.set(key, {...f.shapes, dyn: {}});
    Object.keys(dyn).forEach(k => { gsFrame.get(key).dyn[k] = [...new Set([...(gsFrame.get(key).dyn[k] || []), ...dyn[k]])]; });
    const guards = C.guardsOf(S, dyn);
    // decisions made on sizes that are now symbolic become guards of their own
    const dynSet = new Set(Object.entries(dyn).flatMap(([k, s]) => [...s].map(d => k + ':' + d)));
    for (const sg of S.symG) {
      const deps = [...depsOf(sg.e)];
      if (!deps.some(d => dynSet.has(d))) continue;
      const txt = C.strE(sg.e, (ph, d) => dynSet.has(ph + ':' + d) ? `L['${ph}'].size()[${d}]` : String(f.shapes[ph][d]));
      guards.push({kind: 'sym', text: sg.outcome ? txt : `not (${txt})`, check: ff => !!C.evalE(sg.e, ff) === sg.outcome});
    }
    const id = ++gsComp;
    ents.push({id, guards, dyn}); gsCache.set(key, ents);
    row.steps.push({kind: ents.length > 1 ? 'recomp' : gsCalls.length && key !== 'entry' ? 'new' : 'comp', k: id, why: ents.length > 1 ? why : '', key});
  }
  // torch.jit.trace: traced on the first call, then replayed without any check
  if (!gsTrace) { const t = C.capture(src, '', 'trace', {argv}); gsTrace = t.ok ? t.segs[0] : null; row.tr = 'first'; }
  else if (gsTrace) {
    try {
      const ins = {}; gsTrace.inputs.forEach((i, k) => { ins[i.name] = {shape: argv[k].shape, data: argv[k].data}; });
      const out = C.replay(gsTrace.g, ins)[0];
      let d = 0; for (let i = 0; i < out.data.length; i++) d = Math.max(d, Math.abs(out.data[i] - eager.value.data[i]));
      row.tr = d < 1e-4 ? 'ok' : d;
    } catch (e) { row.tr = 'err'; }
  }
  gsCalls.push(row);
  gsRender();
}
function depsOf(e, out = new Set()) { if (e.k === 'dim') out.add(e.ph + ':' + e.d); else if (e.a) { depsOf(e.a, out); depsOf(e.b, out); } return out; }
function gsRender() {
  const th = L.gsTh;
  const rows = gsCalls.map((r, i) => {
    const dy = r.zero ? L.zeroDy : r.steps.map(s => s.kind === 'hit' ? `<span class="hit">${L.hit(s.k)}</span>` : s.kind === 'limit' ? `<span class="cmp">${L.limit}</span>` : s.kind === 'mdfail' ? `<span class="cmp">${L.mdErr}</span>` : `<span class="cmp">${s.kind === 'recomp' ? L.recomp : L.comp} → ${s.k}</span>`).join('<br>');
    const why = r.zero ? L.zero : r.steps.map(s => s.kind === 'hit' ? '' : s.kind === 'mdfail' ? s.why : s.why ? L.failed(s.why) : s.kind === 'new' ? L.newBranch : i === 0 || s.key === 'entry' ? L.first : '').filter(Boolean).join('; ');
    const tr = r.zero ? '—' : r.tr === 'first' ? L.trFirst : r.tr === 'ok' ? `<span class="hit">${L.trOk}</span>` : r.tr === 'err' ? `<span class="cmp">${L.trErr}</span>` : `<span class="cmp">${L.trBad(nf(r.tr, 3))}</span>`;
    return `<tr><td class="n" data-l="${th[0]}">${i + 1}</td><td data-l="${th[1]}"><code>x[${r.B}, …]${r.vary ? (gsP === 3 ? ', n = 4' : ' / 10') : ''}</code></td><td data-l="${th[2]}">${dy}</td><td data-l="${th[3]}"><small>${esc(why)}</small></td><td data-l="${th[4]}">${tr}</td></tr>`;
  });
  $('gsT').innerHTML = `<thead><tr>${th.map((h, i) => `<th${i === 0 ? ' class="n"' : ''}>${h}</th>`).join('')}</tr></thead><tbody>${rows.join('')}</tbody>`;
  const ents = [...gsCache.values()].flat();
  $('gsK').textContent = L.gsK(ents.length, gsComp);
  $('gsE').innerHTML = [...gsCache.entries()].map(([key, es]) => es.map(e => `<div class="ent"><b>${e.id}</b><span class="m">${key === 'entry' ? 'model' : `resume ${esc(key)}`}</span><ul>${e.guards.map(g => `<li class="${g.kind}">${esc(g.text)}</li>`).join('')}</ul></div>`).join('')).join('');
}
$('gsC').addEventListener('click', () => safe(() => { const v = $('gsB').value.trim(); gsCall(v === '' ? 8 : Math.max(0, Math.min(256, Math.round(+v) || 0)), $('gsV').checked); }));
$('gsR').addEventListener('click', () => safe(() => { gsReset(); [4, 8, 16, 7, 33, 8].forEach(B => gsCall(B, false)); }));
$('gsX').addEventListener('click', () => safe(gsReset));
safe(() => { gsReset(); [4, 8, 16, 7, 33, 8].forEach(B => gsCall(B, false)); });

/* ---------------- export with symbolic dimensions ---------------- */
const EXP = [
  [`def model(x, W, b):\n    return relu(x @ W + b)`, 'randn(8, 64), randn(64, 32), randn(32)', {x: {0: 'batch'}}],
  [`def model(x, W):\n    h = x @ W\n    if x.shape[0] > 4:\n        h = relu(h)\n    return h`, 'randn(8, 64), randn(64, 32)', {x: {0: 'batch'}}],
  [`def model(x, y):\n    return tanh(x) + y`, 'randn(8, 16), randn(8, 16)', {x: {0: 'batch'}, y: {0: 'seq'}}],
];
let exP = 0, exSel = {};
seg($('exP'), L.exP, 0, i => { exP = i; exSel = JSON.parse(JSON.stringify(EXP[i][2])); exUI(); });
function exUI() {
  const [src, args] = EXP[exP];
  $('exCode').textContent = src;
  const fn = C.parse(src).find(s => s.k === 'def');
  const argv = C.evalArgs(args, C.rng(3), () => 0);
  $('exD').innerHTML = fn.params.map((p, i) => argv[i].shape.map((n, d) => {
    const v = (exSel[p] || {})[d] || '';
    return `<label class="dm"><span><code>${p}.size(${d})</code> = ${n}</span><select data-p="${p}" data-d="${d}"><option value=""${!v ? ' selected' : ''}>${L.exStatic}</option><option value="batch"${v === 'batch' ? ' selected' : ''}>Dim("batch")</option><option value="seq"${v === 'seq' ? ' selected' : ''}>Dim("seq")</option></select></label>`;
  }).join('')).join('');
  exRun();
}
$('exD').addEventListener('change', e => { const s = e.target.closest('select'); if (!s) return; const p = s.dataset.p, d = +s.dataset.d; exSel[p] = exSel[p] || {}; if (s.value) exSel[p][d] = s.value; else delete exSel[p][d]; exRun(); });
['exB0', 'exB1', 'exS0', 'exS1'].forEach(id => $(id).addEventListener('input', () => safe(exRun)));
function exRun() {
  const [src, args] = EXP[exP];
  const rg = {batch: [+$('exB0').value, +$('exB1').value], seq: [+$('exS0').value, +$('exS1').value]};
  $('exBv').textContent = `[${rg.batch[0]}, ${rg.batch[1]}]`; $('exSv').textContent = `[${rg.seq[0]}, ${rg.seq[1]}]`;
  const dyn = {};
  for (const p in exSel) for (const d in exSel[p]) { const nm = exSel[p][d]; (dyn[p] = dyn[p] || {})[d] = {name: nm, min: Math.min(...rg[nm]), max: Math.max(...rg[nm])}; }
  const r = C.capture(src, args, 'export', {dyn, seed: 3});
  const S = r.segs[0];
  const nm = e => e && e.k === 'dim' && dyn[e.ph] && dyn[e.ph][e.d] ? dyn[e.ph][e.d].name : null;
  const used = new Set();
  const sig = S ? S.inputs.map(i => `${i.name}: f32[${i.t.shape.map((n, d) => { const s = dyn[i.name] && dyn[i.name][d]; if (s) used.add(s.name); return s ? s.name : n; }).join(', ')}]`).join('\n') : '';
  const ranges = [...used].map(u => `${u}: [${Math.min(...rg[u])}, ${Math.max(...rg[u])}]`).join('\n');
  let txt = '';
  if (S) {
    const g2 = {nodes: S.g.nodes.map(n => ({...n, shape: n.ds ? n.ds.map((e, k) => nm(e) || n.shape[k]) : n.shape})), outputs: S.g.outputs};
    txt = `# ${ru ? 'входы' : 'inputs'}\n${sig}\n# ${L.exRange}\n${ranges || '—'}\n# ${ru ? 'граф' : 'graph'}\n${C.ssa(g2)}`;
  }
  $('exO').textContent = txt;
  const V = $('exV');
  if (r.error) { V.className = 'verd bad'; V.textContent = L.exErr + r.error.msg; $('exL').innerHTML = ''; return; }
  V.className = 'verd ' + (r.viol.length ? 'bad' : 'ok');
  V.textContent = r.viol.length ? L.exBad(r.viol.length) : L.exOk;
  $('exL').innerHTML = r.viol.map(v => `<li><code>${esc(v.text)}</code> ${esc(v.why)}</li>`).join('');
}
exSel = JSON.parse(JSON.stringify(EXP[0][2])); safe(exUI);

/* ---------------- the comparison table, computed ---------------- */
function compare() {
  const cols = L.presets;
  const head = `<thead><tr><th></th>${cols.map(c => `<th>${esc(c)}</th>`).join('')}</tr></thead>`;
  const body = [1, 2, 3, 4, 5].map(m => `<tr><th scope="row">${L.cmRows[m - 1]}</th>${PRE.map(([src, args], i) => {
    const r = C.capture(src, args, C.MODES[m]);
    let cls, txt;
    if (r.error) { cls = 'er'; txt = L.cmCell.err; }
    else if (r.segs.length > 1) { cls = 'bk'; txt = L.cmCell.brk(r.segs.length); }
    else if (r.events.some(e => e.kind === 'bake' || e.kind === 'warn')) { cls = 'sp'; txt = L.cmCell.spec; }
    else if (r.events.some(e => e.kind === 'side' || e.kind === 'break')) { cls = 'sp'; txt = r.events.some(e => e.kind === 'break') ? L.cmCell.brk(Math.max(1, r.segs.length)) : L.cmCell.side; }
    else if (r.segs[0] && r.segs[0].g.nodes.some(n => n.sub)) { cls = 'op'; txt = L.cmCell.op; }
    else { cls = 'gr'; txt = L.cmCell.graph; }
    return `<td class="${cls}" data-l="${esc(cols[i])}"><button type="button" data-p="${i}" data-m="${m}">${txt}</button></td>`;
  }).join('')}</tr>`).join('');
  $('cmT').innerHTML = head + `<tbody>${body}</tbody>`;
}
$('cmT').addEventListener('click', e => { const b = e.target.closest('button[data-p]'); if (!b) return; setPreset(+b.dataset.p, +b.dataset.m); document.querySelector('header.hero').scrollIntoView({behavior: window.G.RM ? 'auto' : 'smooth'}); });
safe(compare);

/* ---------------- recorded: the same functions on this page's tracer ---------------- */
const RX = [
  ['branchy', `def branchy(x):\n    y = tanh(x)\n    if y.sum() > 0:\n        return y * 2\n    return y - 1`, 'randn(32, 128)'],
  ['with_item', `def with_item(x):\n    y = relu(x) + 1\n    s = y.sum().item()\n    print("sum", round(s, 3))\n    return y / s`, 'randn(32, 128)'],
];
function rxTable() {
  if (!$('rxT')) return;
  const th = ru ? ['функция', 'режим', 'графов', 'разрывов', 'операции по графам'] : ['function', 'mode', 'graphs', 'breaks', 'operations per graph'];
  const rows = [];
  for (const [name, src, args] of RX) for (const m of ['fx', 'dynamo', 'export']) {
    const r = C.capture(src, args, m);
    const ops = r.ok ? r.segs.map((S, i) => `${i + 1}: ${S.g.nodes.filter(n => !['input', 'param', 'const'].includes(n.op)).map(n => n.op).join(', ')}`).join('<br>') : `<small>${esc(r.error.msg)}</small>`;
    rows.push(`<tr><td data-l="${th[0]}"><code>${name}</code></td><td data-l="${th[1]}">${L.cmRows[C.MODES.indexOf(m) - 1]}</td><td data-l="${th[2]}">${r.ok ? r.segs.length : '—'}</td><td data-l="${th[3]}">${r.ok ? r.breaks.length : '—'}</td><td data-l="${th[4]}">${ops}</td></tr>`);
  }
  $('rxT').innerHTML = `<thead><tr>${th.map(h => `<th>${h}</th>`).join('')}</tr></thead><tbody>${rows.join('')}</tbody>`;
}
safe(rxTable);

/* ---------------- recorded: recompilations against the simulator ---------------- */
function rcTable() {
  const rows = window.G.rec('gpu_recompiles', 'calls');
  if (!$('rcT')) return;
  if (!rows) { console.error('record missing: gpu_recompiles'); $('rcC').textContent = L.rcMissing; return; }
  const SET = {default: 0, static: 1, mark_dynamic: 2};
  const model = {};
  const save = [gsP, gsS];
  gsP = 0;
  for (const [k, si] of Object.entries(SET)) {
    gsS = si; gsReset();
    rows.filter(r => r.setting === k).sort((a, b) => a.call - b.call).forEach(r => gsCall(r.batch, false));
    model[k] = gsCalls.map(c => c.steps.some(s => s.kind !== 'hit'));
  }
  [gsP, gsS] = save; gsReset(); [4, 8, 16, 7, 33, 8].forEach(B => gsCall(B, false));
  const th = L.rcTh, yes = ru ? 'да' : 'yes', no = ru ? 'нет' : 'no';
  let agree = 0;
  const body = rows.map(r => {
    const m = model[r.setting][r.call], rc = r.recompiled === 1;
    if (m === rc) agree++;
    return `<tr><td data-l="${th[0]}"><code>${esc(r.setting)}</code></td><td class="n" data-l="${th[1]}">${r.call + 1}</td><td class="n" data-l="${th[2]}">${r.batch}</td><td data-l="${th[3]}">${rc ? `<b class="cmp">${yes}</b>` : no}</td><td data-l="${th[4]}">${m ? `<b class="cmp">${yes}</b>` : no}${m === rc ? '' : ' ≠'}</td></tr>`;
  }).join('');
  $('rcT').innerHTML = `<thead><tr>${th.map(h => `<th>${h}</th>`).join('')}</tr></thead><tbody>${body}</tbody>`;
  const bs = rows.map(r => +r.batch), lo = Math.min(...bs), hi = Math.max(...bs);
  $('rcC').textContent = ru ? `Совпадает ${agree} из ${rows.length} вызовов. Запись покрывает пакеты от ${lo} до ${hi}. Размеров 0 и 1 в ней нет. Размер 1 виджет моделирует по документации PyTorch, а размер 0 не моделирует.`
    : `${agree} of ${rows.length} calls agree. The record covers batch sizes ${lo} to ${hi}. Sizes 0 and 1 are not in it. The widget models size 1 from the PyTorch documentation and leaves size 0 out.`;
}
safe(rcTable);

/* the PyTorch version the records were made with, from the record's own meta line */
safe(() => { const m = window.G.recMeta('gpu_recompiles'), v = m && m.torch && m.torch.match(/^\d+\.\d+/); if (v) document.querySelectorAll('.torchv').forEach(el => { el.textContent = v[0]; }); });

const ro = new ResizeObserver(() => { safe(draw); safe(loops); });
['gF', 'lpF'].forEach(id => ro.observe($(id)));
}
}
