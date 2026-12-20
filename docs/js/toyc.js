/* toyc: the course's toy tensor compiler, small enough to read in one sitting.

   source --parse--> AST --lower--> graph IR --passes--> graph --codegen--> JS, C or WGSL

   The language:
     input x[64, 128]          a tensor the caller passes in
     param W[128, 256]         a weight (also passed in; kept apart only for the reader)
     h = relu(x @ W + b)       expressions: + - * / @, unary minus, .T, numbers, calls
     y = softmax(h, axis=1)
     output y                  what the program returns
   Calls: relu exp log tanh sigmoid sqrt gelu sum max mean softmax transpose.
   Reductions keep the reduced axis with length 1 (as numpy's keepdims=True), so
   x - max(x, axis=1) broadcasts without a reshape. Elementwise ops broadcast as numpy does.

   A graph is {nodes: [...], outputs: [id]}; a node is {id, op, args: [id], shape: [int],
   name, value (const), axis, group}. Every pass returns a new graph and a log; nothing
   mutates its input, so a widget can keep each stage and compare them.
   grad(g) adds the backward graph (reverse-mode differentiation); its nodes may use three
   operations the language does not have: step (1 where x > 0, else 0), dgelu (the derivative
   of gelu) and expand (broadcast a value to the node's shape).
   Exposed as window.TC; the Python twin in programs/toyc/ must give the same answers. */
{
const ELT1 = ['neg', 'relu', 'exp', 'log', 'tanh', 'sigmoid', 'sqrt', 'gelu'];
const ELT2 = ['add', 'sub', 'mul', 'div'];
const RED = ['sum', 'max', 'mean'];
const ELTG = ['step', 'dgelu', 'expand'];   // made only by grad
const SYM = {add: '+', sub: '−', mul: '×', div: '÷', matmul: '@', neg: '−x'};
const isElt = op => ELT1.includes(op) || ELT2.includes(op) || ELTG.includes(op);
const isRed = op => RED.includes(op);
const isLeaf = op => op === 'input' || op === 'param' || op === 'const';

/* ---------- parsing ---------- */
function lex(src) {
  const toks = [], rx = /[ \t\r]*(?:(#[^\n]*)|(\d+\.?\d*(?:[eE][-+]?\d+)?)|([A-Za-z_]\w*)|(\.T\b)|(\n)|(\S))/gy;
  let m, line = 1;
  rx.lastIndex = 0;
  while (rx.lastIndex < src.length && (m = rx.exec(src))) {
    if (m[1]) continue;
    if (m[2]) toks.push({t: 'num', v: +m[2], line});
    else if (m[3]) toks.push({t: 'id', v: m[3], line});
    else if (m[4]) toks.push({t: 'op', v: '.T', line});
    else if (m[5]) { toks.push({t: 'nl', line}); line++; }
    else if (m[6]) toks.push({t: 'op', v: m[6], line});
  }
  toks.push({t: 'nl', line}, {t: 'eof', line});
  return toks;
}

class ParseError extends Error { constructor(msg, line) { super(`line ${line}: ${msg}`); this.line = line; } }

function parse(src) {
  const T = lex(src); let i = 0;
  const peek = () => T[i], next = () => T[i++];
  const isOp = v => peek().t === 'op' && peek().v === v;
  const expect = (v, what) => { const k = next(); if (k.t !== 'op' || k.v !== v) throw new ParseError(`expected ${what || `'${v}'`}`, k.line); };
  const stmts = [];
  function dims() {
    expect('['); const d = [];
    do { const k = next(); if (k.t !== 'num' || !Number.isInteger(k.v) || k.v < 1) throw new ParseError('a dimension must be a positive integer', k.line); d.push(k.v); }
    while (isOp(',') && next());
    expect(']'); return d;
  }
  function primary() {
    const k = next();
    if (k.t === 'num') return {k: 'num', v: k.v, line: k.line};
    if (k.t === 'op' && k.v === '(') { const e = expr(); expect(')'); return e; }
    if (k.t === 'id') {
      if (isOp('(')) {
        next(); const args = [], kw = {};
        if (!isOp(')')) do {
          if (peek().t === 'id' && T[i + 1].t === 'op' && T[i + 1].v === '=') { const n = next().v; next(); const v = next(); if (v.t === 'op' && v.v === '-') { const w = next(); kw[n] = -w.v; } else kw[n] = v.v; }
          else args.push(expr());
        } while (isOp(',') && next());
        expect(')');
        return {k: 'call', f: k.v, args, kw, line: k.line};
      }
      return {k: 'name', v: k.v, line: k.line};
    }
    throw new ParseError(k.t === 'nl' || k.t === 'eof' ? 'the expression ends too early' : `unexpected '${k.v}'`, k.line);
  }
  function postfix() { let e = primary(); while (isOp('.T')) { next(); e = {k: 'call', f: 'transpose', args: [e], kw: {}, line: e.line}; } return e; }
  function unary() { if (isOp('-')) { const l = next().line; return {k: 'un', op: 'neg', a: unary(), line: l}; } return postfix(); }
  function term() {
    let e = unary();
    while (isOp('*') || isOp('/') || isOp('@')) { const o = next(); e = {k: 'bin', op: {'*': 'mul', '/': 'div', '@': 'matmul'}[o.v], a: e, b: unary(), line: o.line}; }
    return e;
  }
  function expr() {
    let e = term();
    while (isOp('+') || isOp('-')) { const o = next(); e = {k: 'bin', op: o.v === '+' ? 'add' : 'sub', a: e, b: term(), line: o.line}; }
    return e;
  }
  while (peek().t !== 'eof') {
    if (peek().t === 'nl') { next(); continue; }
    const k = next();
    if (k.t !== 'id') throw new ParseError(`a line starts with a name, not '${k.v}'`, k.line);
    if (k.v === 'input' || k.v === 'param') { const n = next(); if (n.t !== 'id') throw new ParseError(`${k.v} needs a name`, n.line); stmts.push({k: k.v, name: n.v, dims: dims(), line: k.line}); }
    else if (k.v === 'output') { const names = []; do { const n = next(); if (n.t !== 'id') throw new ParseError('output needs a name', n.line); names.push(n.v); } while (isOp(',') && next()); stmts.push({k: 'output', names, line: k.line}); }
    else { expect('=', `'=' after ${k.v}`); stmts.push({k: 'let', name: k.v, e: expr(), line: k.line}); }
    const e = next(); if (e.t !== 'nl') throw new ParseError(`unexpected '${e.v}' at the end of the line`, e.line);
  }
  return stmts;
}

/* ---------- shapes ---------- */
function bcast(a, b, line) {
  const n = Math.max(a.length, b.length), out = [];
  for (let d = 0; d < n; d++) {
    const x = a[a.length - n + d] ?? 1, y = b[b.length - n + d] ?? 1;
    if (x !== y && x !== 1 && y !== 1) throw new ParseError(`shapes [${a}] and [${b}] do not broadcast`, line);
    out.push(Math.max(x, y));
  }
  return out;
}
function normAxis(ax, r) { const a = ax ?? r - 1; return a < 0 ? a + r : a; }
function shapeOf(op, s, n, line) {
  if (ELT1.includes(op)) return s[0].slice();
  if (ELT2.includes(op)) return bcast(s[0], s[1], line);
  if (op === 'matmul') {
    const [a, b] = s;
    if (a.length !== 2 || b.length !== 2) throw new ParseError('@ multiplies two matrices', line);
    if (a[1] !== b[0]) throw new ParseError(`@: [${a}] times [${b}]: inner sizes ${a[1]} and ${b[0]} differ`, line);
    return [a[0], b[1]];
  }
  if (op === 'transpose') { if (s[0].length !== 2) throw new ParseError('.T needs a matrix', line); return [s[0][1], s[0][0]]; }
  if (isRed(op) || op === 'softmax') {
    const ax = normAxis(n.axis, s[0].length);
    if (ax < 0 || ax >= s[0].length) throw new ParseError(`axis ${n.axis} is out of range`, line);
    n.axis = ax;
    return op === 'softmax' ? s[0].slice() : s[0].map((d, i) => i === ax ? 1 : d);
  }
  throw new ParseError(`unknown operation ${op}`, line);
}
const size = s => s.reduce((a, b) => a * b, 1);

/* ---------- lowering: AST to graph ---------- */
const CALL1 = new Set([...ELT1, 'transpose']), CALLR = new Set([...RED, 'softmax']);
function lower(stmts) {
  const nodes = [], env = {}, outputs = [];
  const add = (n, line) => {
    n.id = nodes.length; n.line = line;
    if (!isLeaf(n.op)) n.shape = shapeOf(n.op, n.args.map(a => nodes[a].shape), n, line);
    nodes.push(n); return n.id;
  };
  function ex(e) {
    if (e.k === 'num') return add({op: 'const', args: [], value: e.v, shape: []}, e.line);
    if (e.k === 'name') { if (!(e.v in env)) throw new ParseError(`${e.v} is not defined`, e.line); return env[e.v]; }
    if (e.k === 'un') return add({op: e.op, args: [ex(e.a)]}, e.line);
    if (e.k === 'bin') return add({op: e.op, args: [ex(e.a), ex(e.b)]}, e.line);
    if (e.k === 'call') {
      if (CALL1.has(e.f)) { if (e.args.length !== 1) throw new ParseError(`${e.f} takes one tensor`, e.line); return add({op: e.f, args: [ex(e.args[0])]}, e.line); }
      if (CALLR.has(e.f)) { if (e.args.length !== 1) throw new ParseError(`${e.f} takes one tensor and axis=`, e.line); return add({op: e.f, args: [ex(e.args[0])], axis: e.kw.axis}, e.line); }
      if (e.f === 'matmul') { if (e.args.length !== 2) throw new ParseError('matmul takes two tensors', e.line); return add({op: 'matmul', args: e.args.map(ex)}, e.line); }
      throw new ParseError(`unknown function ${e.f}`, e.line);
    }
  }
  for (const s of stmts) {
    if (s.k === 'input' || s.k === 'param') { if (s.name in env) throw new ParseError(`${s.name} is defined twice`, s.line); env[s.name] = add({op: s.k, args: [], shape: s.dims, name: s.name}, s.line); }
    else if (s.k === 'let') { const id = ex(s.e); const n = nodes[id]; if (isLeaf(n.op) && n.op !== 'const') env[s.name] = id; else { if (!n.name) n.name = s.name; env[s.name] = id; } }
    else for (const nm of s.names) { if (!(nm in env)) throw new ParseError(`${nm} is not defined`, s.line); outputs.push(env[nm]); }
  }
  if (!outputs.length) { const last = nodes.length - 1; if (last >= 0) outputs.push(last); }
  return {nodes, outputs};
}
function compile(src) { return lower(parse(src)); }

/* ---------- graph helpers ---------- */
const clone = g => ({nodes: g.nodes.map(n => ({...n, args: n.args.slice(), shape: n.shape.slice()})), outputs: g.outputs.slice()});
function users(g) { const u = g.nodes.map(() => []); g.nodes.forEach(n => n.args.forEach(a => u[a].push(n.id))); return u; }
/* renumber nodes 0..n-1 in topological order, dropping the ones not kept */
function compact(g, keep) {
  const map = {}, nodes = [];
  g.nodes.forEach(n => { if (keep(n)) { map[n.id] = nodes.length; nodes.push({...n, id: nodes.length, was: n.was ?? n.id}); } });
  nodes.forEach(n => { n.args = n.args.map(a => map[a]); });
  return {nodes, outputs: g.outputs.map(o => map[o])};
}
function redirect(g, from, to) { g.nodes.forEach(n => { n.args = n.args.map(a => a === from ? to : a); }); g.outputs = g.outputs.map(o => o === from ? to : o); }
const label = (g, id) => { const n = g.nodes[id]; return n.name || (n.op === 'const' ? String(n.value) : '%' + id); };

/* ---------- passes ---------- */
// fold: operations on constants become constants
function fold(g0) {
  const g = clone(g0), log = [];
  const F = {neg: x => -x, relu: x => Math.max(0, x), exp: Math.exp, log: Math.log, tanh: Math.tanh, sigmoid: x => 1 / (1 + Math.exp(-x)), sqrt: Math.sqrt,
    gelu: x => 0.5 * x * (1 + Math.tanh(0.7978845608 * (x + 0.044715 * x ** 3))), add: (a, b) => a + b, sub: (a, b) => a - b, mul: (a, b) => a * b, div: (a, b) => a / b};
  for (const n of g.nodes) if (F[n.op] && n.args.every(a => g.nodes[a].op === 'const')) {
    const v = F[n.op](...n.args.map(a => g.nodes[a].value));
    log.push(`%${n.id} = ${n.op}(${n.args.map(a => g.nodes[a].value).join(', ')}) folds to ${+v.toPrecision(6)}`);
    Object.assign(n, {op: 'const', value: Math.fround(v), args: []});
  }
  return {g, log};
}
// simplify: algebraic identities that hold exactly in floating point (x*1, x+0, x/1, relu(relu x), --x, (x.T).T)
function simplify(g0) {
  const g = clone(g0), log = [];
  const isC = (id, v) => g.nodes[id].op === 'const' && g.nodes[id].value === v;
  for (const n of g.nodes) {
    let to = null, why = '';
    const [a, b] = n.args;
    if (n.op === 'mul' && isC(b, 1) && sameShape(g, n, a)) { to = a; why = 'x × 1 = x'; }
    else if (n.op === 'mul' && isC(a, 1) && sameShape(g, n, b)) { to = b; why = '1 × x = x'; }
    else if ((n.op === 'add' || n.op === 'sub') && isC(b, 0) && sameShape(g, n, a)) { to = a; why = `x ${n.op === 'add' ? '+' : '−'} 0 = x`; }
    else if (n.op === 'add' && isC(a, 0) && sameShape(g, n, b)) { to = b; why = '0 + x = x'; }
    else if (n.op === 'div' && isC(b, 1) && sameShape(g, n, a)) { to = a; why = 'x ÷ 1 = x'; }
    else if (n.op === 'relu' && g.nodes[a].op === 'relu') { to = a; why = 'relu(relu(x)) = relu(x)'; }
    else if (n.op === 'neg' && g.nodes[a].op === 'neg') { to = g.nodes[a].args[0]; why = '−(−x) = x'; }
    else if (n.op === 'transpose' && g.nodes[a].op === 'transpose') { to = g.nodes[a].args[0]; why = '(xᵀ)ᵀ = x'; }
    if (to !== null) { log.push(`%${n.id}: ${why}`); if (n.name && !g.nodes[to].name) g.nodes[to].name = n.name; redirect(g, n.id, to); }
  }
  return {g, log};
}
const sameShape = (g, n, a) => g.nodes[a].shape.join() === n.shape.join();
// cse: two nodes with the same operation on the same arguments compute the same value
function cse(g0) {
  const g = clone(g0), log = [], seen = new Map();
  for (const n of g.nodes) {
    if (n.op === 'input' || n.op === 'param') continue;
    const comm = n.op === 'add' || n.op === 'mul';
    const args = comm ? n.args.slice().sort((x, y) => x - y) : n.args;
    // the shape is part of the key: grad makes sums and expands of one value to different shapes
    const key = n.op + '|' + (n.op === 'const' ? n.value + '|' + n.shape : args.join(',')) + '|' + (n.axis ?? '') + '|' + n.shape;
    if (seen.has(key)) { const k = seen.get(key); log.push(`%${n.id} repeats %${k} (${n.op}): its users now read %${k}`); if (n.name && !g.nodes[k].name) g.nodes[k].name = n.name; redirect(g, n.id, k); }
    else seen.set(key, n.id);
  }
  return {g, log};
}
// dce: keep what an output needs; inputs and params always stay
function dce(g0) {
  const live = new Set(), st = [...g0.outputs];
  while (st.length) { const i = st.pop(); if (live.has(i)) continue; live.add(i); st.push(...g0.nodes[i].args); }
  const log = g0.nodes.filter(n => !live.has(n.id) && n.op !== 'input' && n.op !== 'param' && n.op !== 'const').map(n => `%${n.id} (${n.op}${n.name ? ' ' + n.name : ''}) is never used`);
  return {g: compact(g0, n => live.has(n.id) || n.op === 'input' || n.op === 'param'), log};
}
// decompose: composite operations become primitive ones the code generator knows
function decompose(g0) {
  const log = [], nodes = [], map = {};
  const put = (n) => { n.id = nodes.length; nodes.push(n); return n.id; };
  for (const n of g0.nodes) {
    const a = n.args.map(x => map[x]), sh = n.shape, line = n.line;
    if (n.op === 'softmax') {
      const s = sh.map((d, i) => i === n.axis ? 1 : d);
      const m = put({op: 'max', args: [a[0]], axis: n.axis, shape: s, line});
      const d = put({op: 'sub', args: [a[0], m], shape: sh, line});
      const e = put({op: 'exp', args: [d], shape: sh, line});
      const z = put({op: 'sum', args: [e], axis: n.axis, shape: s, line});
      map[n.id] = put({op: 'div', args: [e, z], shape: sh, name: n.name, line});
      log.push(`softmax %${n.id} → max, sub, exp, sum, div (subtracting the maximum keeps exp from overflowing)`);
    } else if (n.op === 'mean') {
      const z = put({op: 'sum', args: [a[0]], axis: n.axis, shape: sh, line});
      const c = put({op: 'const', args: [], value: g0.nodes[n.args[0]].shape[n.axis], shape: [], line});
      map[n.id] = put({op: 'div', args: [z, c], shape: sh, name: n.name, line});
      log.push(`mean %${n.id} → sum, div`);
    } else map[n.id] = put({...n, args: a, shape: sh.slice()});
  }
  return {g: {nodes, outputs: g0.outputs.map(o => map[o])}, log};
}
/* fuse: assign every computed node a kernel (group). Rules, in order:
   - a matmul starts a kernel; elementwise users of the same shape join it as its epilogue;
   - a reduction joins the kernel of its elementwise producer when that producer has no other user
     (a prologue), otherwise starts one;
   - an elementwise node joins its producer's kernel when it has the producer's shape, the producer
     is not a reduction and has no other user; otherwise it starts a kernel.
   In every case a node joins a kernel only if none of its other producers is computed by a later one.
   A value leaves its kernel (is written to memory) when a node outside the kernel or an output reads it. */
function fuse(g0, opt = {}) {
  const g = clone(g0), log = [], U = users(g);
  let next = 0;
  for (const n of g.nodes) {
    if (isLeaf(n.op)) { n.group = null; continue; }
    let host = null;
    if (opt.off !== true) {
      const prods = n.args.map(a => g.nodes[a]).filter(p => p.group !== null && p.group !== undefined);
      for (const p of prods) {
        // kernels run in order, so a node may join p's kernel only if its other producers are computed by then
        if (prods.some(q => q.group > p.group)) continue;
        const single = U[p.id].length === 1 && !g.outputs.includes(p.id);
        if (isElt(n.op) && p.shape.join() === n.shape.join() && !isRed(p.op) && single && (opt.epilogue !== false || p.op !== 'matmul') && (opt.elementwise !== false || p.op === 'matmul')) { host = p.group; break; }
        if (isRed(n.op) && isElt(p.op) && single && opt.prologue !== false && !groupHasRed(g, p.group) && !groupHasMatmul(g, p.group)) { host = p.group; break; }
      }
    }
    if (host === null) n.group = next++;
    else { n.group = host; log.push(`%${n.id} (${n.op}) joins kernel ${host + 1}`); }
  }
  return {g, log};
}
const groupHasRed = (g, k) => g.nodes.some(n => n.group === k && isRed(n.op));
const groupHasMatmul = (g, k) => g.nodes.some(n => n.group === k && n.op === 'matmul');
function unfused(g0) { const g = clone(g0); let k = 0; g.nodes.forEach(n => { n.group = isLeaf(n.op) ? null : k++; }); return g; }

/* grad: reverse-mode differentiation as a graph transform. It returns one graph (the joint graph)
   that computes the forward outputs and then the gradient of the sum of the first output's elements
   with respect to every param (every input when there is no param); the gradients are appended to
   the outputs, named d<name>. softmax and mean are decomposed first. Going over the forward nodes
   from the last to the first, each node's adjoint dy (the sum of what its users contributed: a value
   used several times receives one contribution per use) feeds one rule per operation, which adds
   contributions to the node's arguments. An adjoint smaller than its value stands for its broadcast
   to the value's shape; one larger than its value (the value was broadcast) is summed back over the
   broadcast axes. Nodes made here carry bwd: true. */
const RULE = {add: 'dx += dy; dz += dy', sub: 'dx += dy; dz += −dy', mul: 'dx += dy × z; dz += dy × x',
  div: 'dx += dy ÷ z; dz += −(dy × y) ÷ z', neg: 'dx += −dy', relu: 'dx += dy × step(y)', exp: 'dx += dy × y',
  log: 'dx += dy ÷ x', tanh: 'dx += dy × (1 − y × y)', sigmoid: 'dx += dy × y × (1 − y)', sqrt: 'dx += dy × 0.5 ÷ y',
  gelu: "dx += dy × gelu'(x)", matmul: 'dx += dy @ zᵀ; dz += xᵀ @ dy', transpose: 'dx += dyᵀ',
  sum: 'dx += dy, broadcast over the summed axis', max: 'dx += dy where x equals the maximum, 0 elsewhere'};
function grad(g0) {
  let g = g0;
  const log = [];
  if (g.nodes.some(n => n.op === 'softmax' || n.op === 'mean')) { const r = decompose(g); g = r.g; log.push(...r.log); }
  const nodes = g.nodes.map(n => { const m = {...n, args: n.args.slice(), shape: n.shape.slice()}; delete m.group; return m; });
  const nf = nodes.length, sh = id => nodes[id].shape, lab = id => label({nodes}, id);
  const put = (op, args, shape, from, extra = {}) => { const id = nodes.length; nodes.push({...extra, op, args, shape: shape.slice(), id, line: nodes[from].line, bwd: true}); return id; };
  const cst = (v, from) => put('const', [], [], from, {value: v});
  const bin = (op, a, b, from) => put(op, [a, b], bcast(sh(a), sh(b), nodes[from].line), from);
  const un = (op, a, from) => put(op, [a], sh(a), from);
  const tr = (a, from) => put('transpose', [a], [sh(a)[1], sh(a)[0]], from);
  const mm = (a, b, from) => put('matmul', [a, b], [sh(a)[0], sh(b)[1]], from);
  const names = new Set(nodes.filter(n => n.name).map(n => n.name));
  const dname = nm => { let d = 'd' + nm; while (names.has(d)) d = 'd' + d; names.add(d); return d; };
  const params = nodes.filter(n => n.op === 'param'), wrt = (params.length ? params : nodes.filter(n => n.op === 'input')).map(n => n.id);
  // a node needs a gradient when it is a wrt leaf or computed from one
  const rg = nodes.map(() => false);
  for (const n of nodes) rg[n.id] = wrt.includes(n.id) || (!isLeaf(n.op) && n.args.some(a => rg[a]));
  const adj = {}, give = (a, v) => { if (rg[a] && nodes[a].op !== 'const') (adj[a] = adj[a] || []).push(v); };
  // the adjoint of node i: its contributions added; summed over broadcast axes; with exact, expanded to i's shape
  function total(i, exact) {
    const cs = adj[i];
    let t = cs[0];
    for (const c of cs.slice(1)) t = bin('add', t, c, i);
    if (cs.length > 1) log.push(`${lab(i)} has ${cs.length} uses: their contributions are added`);
    const T = sh(t), X = nodes[i].shape, r = T.length;
    if (X.length <= r) {
      const Xp = [...Array(r - X.length).fill(1), ...X];
      let axes = T.map((d, k) => k).filter(k => T[k] !== 1 && Xp[k] === 1);
      if (!axes.length && r > X.length && exact) axes = [0];
      // the last sum takes the value's own shape when it holds as many elements (the same layout)
      axes.forEach((ax, j) => { const s = sh(t).map((d, k) => k === ax ? 1 : d); t = put('sum', [t], j === axes.length - 1 && size(s) === size(X) ? X : s, i, {axis: ax}); });
      if (axes.length) log.push(`${lab(i)} was broadcast: its adjoint is summed over axis ${axes.join(', ')}`);
    }
    if (exact && sh(t).join() !== X.join()) t = put('expand', [t], X, i);
    return t;
  }
  const out = g.outputs[0];
  if (rg[out]) { adj[out] = [cst(1, out)]; log.push(`seed: d${lab(out)} = 1, so the result is the gradient of the sum of ${lab(out)}`); }
  for (let i = nf - 1; i >= 0; i--) {
    const n = nodes[i];
    if (!adj[i] || isLeaf(n.op)) continue;
    if (!(n.op in RULE)) throw new Error(`grad: no rule for ${n.op}`);
    // exact: a matmul or a transpose needs dy in full; so does an elementwise op that broadcast an argument,
    // whose contribution to that argument is summed over the output's shape
    const dy = total(i, n.op === 'matmul' || n.op === 'transpose' || (ELT2.includes(n.op) && n.args.some(a => sh(a).join() !== n.shape.join())));
    if (nodes[dy].bwd && nodes[dy].op !== 'const' && !nodes[dy].name && n.name) nodes[dy].name = dname(n.name);
    const [x, z] = n.args;
    log.push(`%${i} ${n.op}${n.name ? ' ' + n.name : ''}: ${RULE[n.op]}`);
    switch (n.op) {
      case 'add': give(x, dy); give(z, dy); break;
      case 'sub': give(x, dy); if (rg[z]) give(z, un('neg', dy, i)); break;
      case 'mul': if (rg[x]) give(x, bin('mul', dy, z, i)); if (rg[z]) give(z, bin('mul', dy, x, i)); break;
      case 'div': if (rg[x]) give(x, bin('div', dy, z, i)); if (rg[z]) give(z, un('neg', bin('div', bin('mul', dy, i, i), z, i), i)); break;
      case 'neg': give(x, un('neg', dy, i)); break;
      case 'relu': give(x, bin('mul', dy, un('step', i, i), i)); break;
      case 'exp': give(x, bin('mul', dy, i, i)); break;
      case 'log': give(x, bin('div', dy, x, i)); break;
      case 'tanh': give(x, bin('mul', dy, bin('sub', cst(1, i), bin('mul', i, i, i), i), i)); break;
      case 'sigmoid': give(x, bin('mul', dy, bin('mul', i, bin('sub', cst(1, i), i, i), i), i)); break;
      case 'sqrt': give(x, bin('div', bin('mul', dy, cst(0.5, i), i), i, i)); break;
      case 'gelu': give(x, bin('mul', dy, un('dgelu', x, i), i)); break;
      case 'matmul': if (rg[x]) give(x, mm(dy, tr(z, i), i)); if (rg[z]) give(z, mm(tr(x, i), dy, i)); break;
      case 'transpose': give(x, tr(dy, i)); break;
      case 'sum': give(x, dy); break;
      case 'max': give(x, bin('mul', dy, bin('sub', cst(1, i), un('step', bin('sub', i, x, i), i), i), i)); break;
    }
  }
  const grads = wrt.map(w => {
    const t = adj[w] ? total(w, true) : put('expand', [cst(0, w)], nodes[w].shape, w);
    if (!adj[w]) log.push(`${lab(w)}: the output does not depend on it, its gradient is 0`);
    if (!nodes[t].name) nodes[t].name = dname(nodes[w].name);
    return t;
  });
  const saved = [...new Set(nodes.filter(n => n.bwd).flatMap(n => n.args).filter(a => a < nf && nodes[a].op !== 'const'))].sort((a, b) => a - b);
  log.push(`the backward nodes read ${saved.length} forward value${saved.length === 1 ? '' : 's'}: ${saved.map(lab).join(', ') || 'none'}`);
  return {g: {nodes, outputs: [...g.outputs, ...grads]}, log};
}

/* kernels: for each group, its nodes, its root (the last node), the values it reads from memory and the ones it writes */
function kernels(g0) {
  const g = g0.nodes.some(n => n.group !== undefined) ? g0 : unfused(g0), U = users(g), ks = [];
  g.nodes.forEach(n => { if (n.group === null || n.group === undefined) return; (ks[n.group] = ks[n.group] || {id: n.group, nodes: []}).nodes.push(n.id); });
  return ks.filter(Boolean).map(k => {
    const inK = new Set(k.nodes);
    const reads = [...new Set(k.nodes.flatMap(i => g.nodes[i].args).filter(a => !inK.has(a) && g.nodes[a].op !== 'const'))];
    const root = k.nodes[k.nodes.length - 1];
    // the root is always stored: a value nobody reads (when DCE did not run) still needs a buffer
    const writes = k.nodes.filter(i => g.outputs.includes(i) || U[i].some(u => !inK.has(u)) || i === root);
    const red = k.nodes.find(i => isRed(g.nodes[i].op)), mm = k.nodes.find(i => g.nodes[i].op === 'matmul');
    return {...k, reads, writes, root, kind: mm !== undefined ? 'matmul' : red !== undefined ? 'reduce' : 'elementwise', red, mm};
  });
}

/* cost: arithmetic and memory traffic per kernel, 4 bytes per element, each read and write counted once */
function cost(g0) {
  const g = g0.nodes.some(n => n.group !== undefined) ? g0 : unfused(g0), ks = kernels(g);
  const flopsOf = n => n.op === 'matmul' ? 2 * n.shape[0] * n.shape[1] * g.nodes[n.args[0]].shape[1]
    : isRed(n.op) ? size(g.nodes[n.args[0]].shape) : n.op === 'transpose' || n.op === 'expand' ? 0 : size(n.shape) * ({exp: 4, log: 4, tanh: 6, sigmoid: 6, gelu: 10, dgelu: 16, sqrt: 2, div: 1}[n.op] || 1);
  const per = ks.map(k => {
    const flops = k.nodes.reduce((s, i) => s + flopsOf(g.nodes[i]), 0);
    const bytes = 4 * (k.reads.reduce((s, i) => s + size(g.nodes[i].shape), 0) + k.writes.reduce((s, i) => s + size(g.nodes[i].shape), 0));
    return {id: k.id, kind: k.kind, nodes: k.nodes, flops, bytes};
  });
  const inter = ks.reduce((s, k) => s + k.writes.filter(i => !g.outputs.includes(i)).reduce((t, i) => t + 4 * size(g.nodes[i].shape), 0), 0);
  return {kernels: per.length, flops: per.reduce((s, k) => s + k.flops, 0), bytes: per.reduce((s, k) => s + k.bytes, 0), intermediate: inter, per};
}

/* plan: give every written value a buffer, reusing a buffer once its last reader has run.
   Kernels run in order; a buffer is reused by a later value of equal or smaller size (best fit). */
function plan(g0) {
  const g = g0.nodes.some(n => n.group !== undefined) ? g0 : unfused(g0), ks = kernels(g);
  const lastUse = {}; ks.forEach((k, t) => k.reads.forEach(r => { lastUse[r] = t; }));
  g.outputs.forEach(o => { lastUse[o] = Infinity; });
  const bufs = [], assign = {}, log = [];
  let naive = 0;
  ks.forEach((k, t) => {
    for (const w of k.writes) {
      const bytes = 4 * size(g.nodes[w].shape); naive += bytes;
      const free = bufs.filter(b => b.freeAt < t && b.bytes >= bytes).sort((a, b) => a.bytes - b.bytes)[0];
      if (free) { free.freeAt = lastUse[w] ?? t; assign[w] = free.id; log.push(`${label(g, w)} reuses buffer ${free.id}`); }
      else { const b = {id: bufs.length, bytes, freeAt: lastUse[w] ?? t}; bufs.push(b); assign[w] = b.id; }
    }
  });
  return {assign, buffers: bufs.map(b => ({id: b.id, bytes: b.bytes})), naive, planned: bufs.reduce((s, b) => s + b.bytes, 0), log};
}

/* ---------- the reference interpreter ---------- */
function strides(s) { const st = s.map(() => 1); for (let d = s.length - 2; d >= 0; d--) st[d] = st[d + 1] * s[d + 1]; return st; }
// index into a tensor of shape s from a multi-index over the (possibly larger) shape S, with broadcasting
function bidx(s, S) { const st = strides(s), off = S.length - s.length; return S.map((d, i) => (i < off || s[i - off] === 1) ? 0 : st[i - off]); }
const UN = {neg: x => -x, relu: x => x > 0 ? x : 0, exp: Math.exp, log: Math.log, tanh: Math.tanh, sigmoid: x => 1 / (1 + Math.exp(-x)), sqrt: Math.sqrt,
  gelu: x => 0.5 * x * (1 + Math.tanh(0.7978845608 * (x + 0.044715 * x * x * x))), step: x => x > 0 ? 1 : 0,
  // the derivative of the tanh form of gelu above
  dgelu: x => { const t = Math.tanh(0.7978845608 * (x + 0.044715 * x * x * x)); return 0.5 * (1 + t) + 0.5 * x * (1 - t * t) * 0.7978845608 * (1 + 0.134145 * x * x); }};
const BIN = {add: (a, b) => a + b, sub: (a, b) => a - b, mul: (a, b) => a * b, div: (a, b) => a / b};
function run(g, inputs) {
  const val = [];
  for (const n of g.nodes) {
    const S = n.shape, N = size(S), A = n.args.map(a => val[a]);
    if (n.op === 'input' || n.op === 'param') { const t = inputs[n.name]; if (!t || t.length !== N) throw new Error(`input ${n.name} needs ${N} numbers`); val.push(Float32Array.from(t)); continue; }
    if (n.op === 'const') { val.push(Float32Array.of(n.value)); continue; }
    const out = new Float32Array(N);
    if (UN[n.op]) { const f = UN[n.op], a = A[0]; for (let i = 0; i < N; i++) out[i] = f(a[i]); }
    else if (n.op === 'expand') {
      const sa = bidx(g.nodes[n.args[0]].shape, S), st = strides(S);
      for (let i = 0; i < N; i++) { let ia = 0, r = i; for (let d = 0; d < S.length; d++) { const q = Math.floor(r / st[d]); r -= q * st[d]; ia += q * sa[d]; } out[i] = A[0][ia]; }
    }
    else if (BIN[n.op]) {
      const f = BIN[n.op], sa = bidx(g.nodes[n.args[0]].shape, S), sb = bidx(g.nodes[n.args[1]].shape, S), st = strides(S);
      for (let i = 0; i < N; i++) { let ia = 0, ib = 0, r = i; for (let d = 0; d < S.length; d++) { const q = Math.floor(r / st[d]); r -= q * st[d]; ia += q * sa[d]; ib += q * sb[d]; } out[i] = f(A[0][ia], A[1][ib]); }
    } else if (n.op === 'matmul') {
      const [M, Nn] = S, K = g.nodes[n.args[0]].shape[1], a = A[0], b = A[1];
      for (let i = 0; i < M; i++) for (let j = 0; j < Nn; j++) { let acc = 0; for (let k = 0; k < K; k++) acc = Math.fround(acc + Math.fround(a[i * K + k] * b[k * Nn + j])); out[i * Nn + j] = acc; }
    } else if (n.op === 'transpose') { const [r, c] = g.nodes[n.args[0]].shape; for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) out[j * r + i] = A[0][i * c + j]; }
    else if (isRed(n.op) || n.op === 'softmax') {
      const s = g.nodes[n.args[0]].shape, ax = n.axis, st = strides(s), L = s[ax], a = A[0];
      const outer = size(s) / L;
      for (let o = 0; o < outer; o++) {
        const base = Math.floor(o / st[ax]) * st[ax] * L + (o % st[ax]);
        let m = -Infinity, z = 0;
        for (let l = 0; l < L; l++) { const x = a[base + l * st[ax]]; if (x > m) m = x; z += x; }
        if (n.op === 'softmax') { let e = 0; for (let l = 0; l < L; l++) e += Math.exp(a[base + l * st[ax]] - m); for (let l = 0; l < L; l++) out[base + l * st[ax]] = Math.exp(a[base + l * st[ax]] - m) / e; }
        else out[o] = n.op === 'max' ? m : n.op === 'sum' ? z : z / L;
      }
    } else throw new Error(`run: unknown op ${n.op}`);
    val.push(out);
  }
  return Object.fromEntries(g.outputs.map(o => [label(g, o), val[o]]));
}
// deterministic test data: a small linear congruential generator, values in [-1, 1)
function sample(g, seed = 1) {
  let s = seed >>> 0; const rnd = () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 2 ** 31 - 1; };
  return Object.fromEntries(g.nodes.filter(n => n.op === 'input' || n.op === 'param').map(n => [n.name, Float32Array.from({length: size(n.shape)}, rnd)]));
}

/* ---------- code generation ---------- */
// scalar expression for node id inside kernel k at loop index variables; values outside the kernel are loads
function scalar(g, k, id, at, lang) {
  const n = g.nodes[id], inK = new Set(k.nodes);
  if (n.op === 'const') return lang === 'wgsl' ? fmtF(n.value) + '' : fmtF(n.value) + (lang === 'c' ? 'f' : '');
  if (!inK.has(id) || (isRed(n.op) && id !== k.red) ) return at(id);
  if (n.op === 'matmul') return 'acc';
  if (isRed(n.op)) return 'acc';
  const A = n.args.map(a => scalar(g, k, a, at, lang));
  const fn = {js: {exp: 'Math.exp', log: 'Math.log', tanh: 'Math.tanh', sqrt: 'Math.sqrt'}, c: {exp: 'expf', log: 'logf', tanh: 'tanhf', sqrt: 'sqrtf'}, wgsl: {exp: 'exp', log: 'log', tanh: 'tanh', sqrt: 'sqrt'}}[lang];
  const zero = lang === 'wgsl' ? '0.0' : lang === 'c' ? '0.0f' : '0';
  switch (n.op) {
    case 'add': return `(${A[0]} + ${A[1]})`; case 'sub': return `(${A[0]} - ${A[1]})`;
    case 'mul': return `(${A[0]} * ${A[1]})`; case 'div': return `(${A[0]} / ${A[1]})`;
    case 'neg': return `(-${A[0]})`;
    case 'relu': return lang === 'js' ? `Math.max(${A[0]}, 0)` : lang === 'c' ? `fmaxf(${A[0]}, 0.0f)` : `max(${A[0]}, 0.0)`;
    case 'sigmoid': return lang === 'wgsl' ? `(1.0 / (1.0 + exp(-${A[0]})))` : `(1${lang === 'c' ? '.0f' : ''} / (1${lang === 'c' ? '.0f' : ''} + ${fn.exp}(-${A[0]})))`;
    case 'gelu': { const h = lang === 'c' ? 'f' : ''; return `(0.5${h} * ${A[0]} * (1${lang === 'js' ? '' : '.0' + h} + ${fn.tanh}(0.7978846${h} * (${A[0]} + 0.044715${h} * ${A[0]} * ${A[0]} * ${A[0]}))))`; }
    case 'transpose': return at(id);
    case 'expand': return A[0];
    case 'step': return lang === 'wgsl' ? `select(0.0, 1.0, ${A[0]} > 0.0)` : lang === 'c' ? `(${A[0]} > 0.0f ? 1.0f : 0.0f)` : `(${A[0]} > 0 ? 1 : 0)`;
    case 'dgelu': { const h = lang === 'c' ? 'f' : '', one = lang === 'js' ? '1' : '1.0' + h, x = A[0], t = `${fn.tanh}(0.7978846${h} * (${x} + 0.044715${h} * ${x} * ${x} * ${x}))`;
      return `(0.5${h} * (${one} + ${t}) + 0.5${h} * ${x} * (${one} - ${t} * ${t}) * 0.7978846${h} * (${one} + 0.134145${h} * ${x} * ${x}))`; }
    default: return `${fn[n.op]}(${A[0]})`;
  }
  void zero;
}
// the shortest decimal (6 to 9 significant digits) that reads back as the same float32
const shortF = v => { const f = Math.fround(v); if (!isFinite(f) || f === 0) return f; for (let p = 6; p < 9; p++) { const d = +f.toPrecision(p); if (Math.fround(d) === f) return d; } return +f.toPrecision(9); };
const fmtF = v => { const s = String(shortF(v)); return /[.eE]/.test(s) || !isFinite(v) ? s : s + '.0'; };

/* one kernel as a loop nest. Elementwise: one loop over the output; matmul: i, j, k with the
   epilogue on acc; reduce: outer loop over the kept elements, inner loop over the reduced axis
   with the prologue computed per element. Index arithmetic is written out in full. */
function emitKernel(g, k, lang, name) {
  const nd = id => g.nodes[id], root = nd(k.root), I = lang === 'js' ? 'let' : lang === 'c' ? 'int' : 'var', F = lang === 'js' ? 'let' : lang === 'c' ? 'float' : 'var';
  const buf = id => '_' + id;
  const lines = [];
  const loadAt = (id, S, idx, flat) => {   // load value id with broadcasting, multi-index idx (array of strings) over shape S
    const s = nd(id).shape; if (!s.length || size(s) === 1) return `${buf(id)}[0]`;
    if (flat && s.length === S.length && s.join() === S.join()) return `${buf(id)}[${flat}]`;
    const bs = bidx(s, S); const terms = idx.map((v, d) => bs[d] ? (bs[d] === 1 ? v : `${v} * ${bs[d]}`) : null).filter(Boolean);
    return `${buf(id)}[${terms.join(' + ') || 0}]`;
  };
  const split = (S, flat) => { const st = strides(S); return S.map((d, i) => i === S.length - 1 ? (S.length === 1 ? flat : `${flat} % ${d}`) : i === 0 ? `${st[0] === 1 ? flat : `(${flat} / ${st[0]})`}` : `((${flat} / ${st[i]}) % ${d})`)
    .map(e => lang === 'js' && /\//.test(e) ? e.replace(/\((\w+) \/ (\d+)\)/g, '(($1 / $2) | 0)') : e); };
  if (k.kind === 'elementwise') {
    const S = root.shape, N = size(S), tr = k.nodes.find(i => nd(i).op === 'transpose');
    const idx = lang === 'wgsl' ? 'i' : 'i';
    const at = id => { if (nd(id).op === 'transpose') { const [r, c] = nd(nd(id).args[0]).shape; return `${buf(nd(id).args[0])}[(${idx} % ${r}) * ${c} + ${lang === 'js' ? `((${idx} / ${r}) | 0)` : `(${idx} / ${r})`}]`; } return loadAt(id, S, split(S, idx), idx); };
    void tr;
    if (lang === 'wgsl') lines.push(`  let i = gid.x;`, `  if (i >= ${N}u) { return; }`);
    else lines.push(lang === 'js' ? `for (let i = 0; i < ${N}; i++) {` : `for (int i = 0; i < ${N}; i++) {`);
    const pad = lang === 'wgsl' ? '  ' : '  ';
    for (const id of k.nodes) if (k.writes.includes(id) || id === k.root) {
      lines.push(`${pad}${buf(id)}[i] = ${scalar(g, k, id, at, lang)};`);
    }
    if (lang !== 'wgsl') lines.push('}');
    return {lines, threads: N};
  }
  if (k.kind === 'matmul') {
    const m = nd(k.mm), [M, N] = m.shape, K = nd(m.args[0]).shape[1], [A, B] = m.args;
    const at = id => loadAt(id, [M, N], ['i', 'j']);
    const body = [];
    const ep = k.nodes.filter(i => i !== k.mm);
    const outs = k.nodes.filter(i => k.writes.includes(i) || i === k.root);
    if (lang === 'wgsl') body.push(`  let i = gid.x / ${N}u; let j = gid.x % ${N}u;`, `  if (i >= ${M}u) { return; }`, `  var acc = 0.0;`, `  for (var k = 0u; k < ${K}u; k++) { acc += ${buf(A)}[i * ${K}u + k] * ${buf(B)}[k * ${N}u + j]; }`);
    else body.push(`for (${I} i = 0; i < ${M}; i++)`, `  for (${I} j = 0; j < ${N}; j++) {`, `    ${F} acc = 0;`, `    for (${I} k = 0; k < ${K}; k++) acc += ${buf(A)}[i * ${K} + k] * ${buf(B)}[k * ${N} + j];`);
    const p = lang === 'wgsl' ? '  ' : '    ';
    for (const id of outs) body.push(`${p}${buf(id)}[i * ${N} + j] = ${id === k.mm ? 'acc' : scalar(g, k, id, at, lang)};`);
    if (ep.length && lang !== 'wgsl') body.splice(4, 0, `    // epilogue: ${ep.map(i => nd(i).op).join(', ')} on acc, still in a register`);
    if (lang !== 'wgsl') body.push('  }');
    return {lines: body, threads: M * N};
  }
  // reduction kernel
  const r = nd(k.red), src = r.args[0], s = nd(src).shape, ax = r.axis, st = strides(s), L = s[ax], outer = size(s) / L;
  const init = r.op === 'max' ? (lang === 'js' ? '-Infinity' : lang === 'c' ? '-INFINITY' : '-3.4e38') : (lang === 'wgsl' ? '0.0' : '0');
  // element l of row o: rows are contiguous when the reduced axis is the last one
  const elem = st[ax] === 1 ? `o * ${L} + l` : `${lang === 'js' ? `((o / ${st[ax]}) | 0)` : `(o / ${st[ax]})`} * ${st[ax] * L} + o % ${st[ax]} + l * ${st[ax]}`;
  const elemJ = elem;
  const at = id => { const sh = nd(id).shape; if (size(sh) === size(s)) return `${buf(id)}[e]`; return loadAt(id, s, split(s, 'e'), 'e'); };
  const pro = scalar(g, k, src, at, lang);
  const comb = r.op === 'max' ? (lang === 'js' ? `acc = Math.max(acc, ${pro});` : lang === 'c' ? `acc = fmaxf(acc, ${pro});` : `acc = max(acc, ${pro});`) : `acc += ${pro};`;
  const lines2 = [];
  if (lang === 'wgsl') lines2.push(`  let o = gid.x;`, `  if (o >= ${outer}u) { return; }`, `  var acc = ${init};`, `  for (var l = 0u; l < ${L}u; l++) {`, `    let e = ${elem.replace(/(\d+)/g, '$1u')};`, `    ${comb}`, `  }`);
  else lines2.push(`for (${I} o = 0; o < ${outer}; o++) {`, `  ${F} acc = ${init};`, `  for (${I} l = 0; l < ${L}; l++) {`, `    ${I} e = ${elemJ};`, `    ${comb}`, `  }`);
  const p = lang === 'wgsl' ? '  ' : '  ';
  for (const id of k.nodes.filter(i => k.writes.includes(i) && i !== k.red)) lines2.splice(lines2.length - (lang === 'wgsl' ? 3 : 2), 0, `    ${buf(id)}[e] = ${scalar(g, k, id, at, lang)};`);
  lines2.push(`${p}${buf(k.red)}[o] = acc${r.op === 'mean' ? ` / ${L}` : ''};`);
  if (lang !== 'wgsl') lines2.push('}');
  return {lines: lines2, threads: outer};
}

function prepare(g0) {
  let g = g0;
  if (g.nodes.some(n => n.op === 'softmax' || n.op === 'mean')) g = decompose(g).g;
  if (!g.nodes.some(n => n.group !== undefined && n.group !== null)) g = unfused(g);
  return g;
}

function codegenJS(g0) {
  const g = prepare(g0), ks = kernels(g), out = [];
  const ins = g.nodes.filter(n => n.op === 'input' || n.op === 'param');
  out.push(`// generated by toyc: ${ks.length} kernel${ks.length === 1 ? '' : 's'}`);
  out.push(`function model(${ins.map(n => n.name).join(', ')}) {`);
  ins.forEach(n => out.push(`  const _${n.id} = ${n.name};   // ${n.op} [${n.shape}]`));
  ks.forEach((k, t) => {
    k.writes.forEach(w => out.push(`  const _${w} = new Float32Array(${size(g.nodes[w].shape)});`));
    out.push(`  // kernel ${t + 1}: ${k.nodes.map(i => g.nodes[i].op).join(' → ')}`);
    emitKernel(g, k, 'js').lines.forEach(l => out.push('  ' + l));
  });
  out.push(`  return {${g.outputs.map(o => `${JSON.stringify(label(g, o))}: _${o}`).join(', ')}};`, '}');
  return out.join('\n');
}
function compileJS(g) { const src = codegenJS(g); return {src, fn: new Function(src + '\nreturn model;')()}; }

function codegenC(g0) {
  const g = prepare(g0), ks = kernels(g), out = ['#include <math.h>', '', `// generated by toyc: ${ks.length} kernel${ks.length === 1 ? '' : 's'}`];
  const ins = g.nodes.filter(n => n.op === 'input' || n.op === 'param');
  const tmp = ks.flatMap(k => k.writes.filter(w => !g.outputs.includes(w)));
  out.push(`void model(${[...ins.map(n => `const float *restrict _${n.id} /* ${n.name} */`), ...g.outputs.map(o => `float *restrict _${o} /* ${label(g, o)} */`), ...tmp.map(t => `float *restrict _${t}`)].join(',\n           ')}) {`);
  ks.forEach((k, t) => { out.push(`  // kernel ${t + 1}: ${k.nodes.map(i => g.nodes[i].op).join(' → ')}`); emitKernel(g, k, 'c').lines.forEach(l => out.push('  ' + l)); });
  out.push('}');
  return out.join('\n');
}
function codegenWGSL(g0) {
  const g = prepare(g0), ks = kernels(g);
  return ks.map((k, t) => {
    const used = [...new Set([...k.reads, ...k.writes])];
    const decl = used.map((id, b) => `@group(0) @binding(${b}) var<storage, ${k.writes.includes(id) ? 'read_write' : 'read'}> _${id}: array<f32>;`);
    const e = emitKernel(g, k, 'wgsl');
    return {id: t, bindings: used, threads: e.threads,
      src: `// kernel ${t + 1}: ${k.nodes.map(i => g.nodes[i].op).join(' → ')}\n${decl.join('\n')}\n@compute @workgroup_size(64)\nfn main(@builtin(global_invocation_id) gid: vec3u) {\n${e.lines.join('\n')}\n}`};
  });
}

/* ---------- text form ---------- */
function toText(g, opt = {}) {
  const U = users(g);
  return g.nodes.filter(n => opt.leaves || n.op !== 'const' || U[n.id].length).map(n => {
    const lhs = `%${n.id}`, sh = `[${n.shape.join(', ')}]`;
    const k = n.group !== undefined && n.group !== null && opt.groups ? `   // kernel ${n.group + 1}` : '';
    if (n.op === 'input' || n.op === 'param') return `${lhs} = ${n.op} ${n.name} : ${sh}`;
    if (n.op === 'const') return `${lhs} = const ${fmtF(n.value)}`;
    return `${lhs} = ${n.op} ${n.args.map(a => '%' + a).join(', ')}${n.axis !== undefined && n.axis !== null ? `, axis=${n.axis}` : ''} : ${sh}${n.name ? `   # ${n.name}` : ''}${k}`;
  }).join('\n');
}

/* ---------- drawing ----------
   Two looks over one layout and one edge router. The print look (the course's default): inputs are
   yellow circles, parameters yellow squares, operations blocks coloured by kernel inside red frames.
   The notebook look (<html data-style="notebook">, the design preview): every value is an outlined
   pill labelled with its SSA name, coloured by its kernel (or by its own number before fusion),
   kernels in dashed frames of their colour, and an input or parameter with one user sits beside
   that user instead of in a top row. */
const NB = () => typeof document !== 'undefined' && document.documentElement.dataset.style === 'notebook';
const isIn = n => n.op === 'input' || n.op === 'param';   // an input or a parameter: a leaf that is drawn
function layout(g) {
  const nb = NB(), U = {};
  g.nodes.forEach(n => { if (n.op !== 'const') n.args.forEach(a => { (U[a] = U[a] || []).push(n.id); }); });
  // operations are ranked by their longest chain of operations; leaves go in a row above them
  const rank = g.nodes.map(() => 0);
  g.nodes.forEach(n => { if (n.op !== 'const' && !isIn(n)) rank[n.id] = 1 + Math.max(0, ...n.args.filter(a => g.nodes[a].op !== 'const').map(a => isIn(g.nodes[a]) ? 0 : rank[a])); });
  const ops = g.nodes.filter(n => n.op !== 'const' && !isIn(n)), perRow = {};
  ops.forEach(n => { perRow[rank[n.id]] = (perRow[rank[n.id]] || 0) + 1; });
  // notebook: a leaf with a single user that is alone in its row is pinned beside that user
  const pin = {};
  if (nb) g.nodes.forEach(n => { const u = [...new Set(U[n.id] || [])]; if (isIn(n) && u.length === 1 && perRow[rank[u[0]]] === 1) pin[n.id] = u[0]; });
  const top = g.nodes.some(n => isIn(n) && !(n.id in pin));
  const shift = top || !ops.length ? 0 : 1;
  const R = Math.max(0, ...ops.map(n => rank[n.id] - shift)), rows = Array.from({length: R + 1}, () => []);
  g.nodes.forEach(n => { if (n.op === 'const' || n.id in pin) return; rows[isIn(n) ? 0 : rank[n.id] - shift].push(n.id); });
  const pos = {};
  rows.forEach((r, y) => {
    if (y) r.sort((a, b) => avg(a) - avg(b));
    r.forEach((id, x) => { pos[id] = {x: (x + 0.5) / r.length, y, row: r.length}; });
  });
  function avg(id) { const p = g.nodes[id].args.filter(a => pos[a]).map(a => pos[a].x); return p.length ? p.reduce((s, v) => s + v, 0) / p.length : 0.5; }
  for (const id in pin) { const c = pin[id], sib = Object.keys(pin).filter(l => pin[l] === c).map(Number); pos[id] = {...pos[c], pin: c, slot: sib.indexOf(+id), of: sib.length}; }
  return {pos, rows: R + 1};
}
const KC = ['var(--b)', 'var(--ink)'];   // red is kept for kernel frames and for "slow" elsewhere
function draw(svg, g, opt = {}) {
  const W = svg.clientWidth || 600, H = svg.clientHeight || 400, L = layout(g), pad = 30, nb = NB();
  const gap = L.rows > 1 ? (H - 2 * pad) / L.rows : H, nh = Math.max(20, Math.min(nb ? 28 : 34, gap * (nb ? 0.55 : 0.6))), fs = nh < 28 && !nb ? 12.5 : 14;
  // notebook: each kernel, or before fusion each value, keeps one hue; leaves are grey
  const HC = ['var(--mint, var(--b))', 'var(--r)', 'var(--v, var(--b))', 'var(--b)', 'var(--y)', 'var(--pink, var(--r))'];
  const labOf = n => isIn(n) ? n.name : (nb ? `%${n.id} ` : '') + (SYM[n.op] || n.op) + constTail(g, n);
  const pinned = id => L.pos[id] && L.pos[id].pin !== undefined;
  const grouped = g.nodes.some(n => n.group !== undefined && n.group !== null) && opt.kernels !== false;
  // a kernel frame sits in the free space between rows, so that two frames, or a frame and the next node, never touch
  const fm = Math.max(2, Math.min(9, (gap - nh) / 2 - 5));
  // each node is as wide as its own row allows: a row of four inputs does not squeeze a chain of single operations
  // notebook: the operations move right a little to make room for the leaves pinned on their left
  const off = nb && Object.keys(L.pos).some(pinned) ? Math.min(W * 0.1, 48) : 0;
  // (notebook: as wide as its label, up to the same limit)
  const NW = id => nb ? (pinned(id) ? String(labOf(g.nodes[id])).length * 8.4 + 24 : Math.max(24, Math.min(String(labOf(g.nodes[id])).length * 8.4 + 26, (W - 2 * pad - off) / L.pos[id].row - 12)))
    : Math.max(24, Math.min(opt.nodeW || 112, (W - 2 * pad) / L.pos[id].row - 12));
  // a label wider than its node is set smaller, down to 12 px, and only then condensed (after drawing) to the node's width
  const fit = (lab, f, nw) => { const em = String(lab).length * 0.68, room = nw - 10, f2 = Math.max(12, Math.min(f, room / em));
    return ` font-size="${+f2.toFixed(1)}" data-fit="${room}"`; };
  const px0 = id => pad + off + L.pos[id].x * (W - 2 * pad - off), py0 = id => pad + nh / 2 + (L.rows > 1 ? L.pos[id].y / (L.rows - 1) : 0.5) * (H - 2 * pad - nh);
  /* a pinned leaf sits left of its user, several stacked about the user's centre; leaves that would
     overlap are pushed apart downwards */
  const PIN = {};
  const pins = Object.keys(L.pos).map(Number).filter(pinned).map(id => { const c = L.pos[id].pin, p = L.pos[id];
    // beside the user, or beside the widest node of the user's kernel, outside its frame
    const kin = grouped && g.nodes[c].group !== null && g.nodes[c].group !== undefined ? Object.keys(L.pos).map(Number).filter(o => !pinned(o) && g.nodes[o].group === g.nodes[c].group && Math.abs(px0(o) - px0(c)) < 1) : [c];
    const left = Math.min(...kin.map(o => px0(o) - NW(o) / 2)) - (kin.length > 1 ? fm + 8 + 26 : 28);
    return {id, x: Math.max(4 + NW(id) / 2, left - NW(id) / 2), y: py0(c) + (p.slot - (p.of - 1) / 2) * (nh + 6)}; }).sort((a, b) => a.y - b.y);
  pins.forEach((q, i) => { for (const o of pins.slice(0, i)) if (Math.abs(o.x - q.x) < (NW(o.id) + NW(q.id)) / 2 + 6 && q.y - o.y < nh + 6) q.y = o.y + nh + 6; PIN[q.id] = q; });
  const px = id => PIN[id] ? PIN[id].x : px0(id), py = id => PIN[id] ? PIN[id].y : py0(id);
  const ghost = new Set(opt.ghost || []), mark = new Set(opt.mark || []);
  const hue = id => HC[(grouped && g.nodes[id].group !== null && g.nodes[id].group !== undefined ? g.nodes[id].group : id) % HC.length];
  let s = '';
  /* A kernel is framed piece by piece: each run of its nodes joined by its own edges gets a frame, and a
     piece whose frame would take in another kernel's node is framed node by node instead. The k-labels
     still say which pieces belong together. */
  const frame = ids => { const x0 = Math.min(...ids.map(id => px(id) - NW(id) / 2)) - fm, x1 = Math.max(...ids.map(id => px(id) + NW(id) / 2)) + fm,
    y0 = Math.min(...ids.map(py)) - nh / 2 - fm, y1 = Math.max(...ids.map(py)) + nh / 2 + fm; return {x0, x1, y0, y1}; };
  if (grouped) for (const k of kernels(g)) {
    const mine = new Set(k.nodes.filter(id => L.pos[id])), seen = new Set();
    if (mine.size < 2) continue;
    for (const start of mine) {
      if (seen.has(start)) continue;
      const comp = [start]; seen.add(start);
      for (let i = 0; i < comp.length; i++) for (const o of mine) if (!seen.has(o) && (g.nodes[o].args.includes(comp[i]) || g.nodes[comp[i]].args.includes(o))) { seen.add(o); comp.push(o); }
      const f = frame(comp), foreign = Object.keys(L.pos).map(Number).some(id => !mine.has(id) && px(id) > f.x0 && px(id) < f.x1 && py(id) > f.y0 && py(id) < f.y1);
      for (const part of foreign ? comp.map(id => [id]) : [comp]) {
        const b = frame(part);
        s += nb ? `<rect x="${b.x0 - 8}" y="${b.y0}" width="${b.x1 - b.x0 + 16}" height="${b.y1 - b.y0}" rx="10" fill="none" stroke="${HC[g.nodes[part[0]].group % HC.length]}" stroke-width="1.5" stroke-dasharray="4 5"/>`
          : `<rect x="${b.x0}" y="${b.y0}" width="${b.x1 - b.x0}" height="${b.y1 - b.y0}" fill="none" stroke="var(--r)" stroke-width="4"/>`; }
    }
  }
  /* An edge is drawn straight unless that line would run under another node (a residual input in a
     single-column chain, say). Then it goes round: down a free lane beside the nodes it would cross,
     leaving a node in that column from its side and entering one from its side, square corners
     rounded a little. Only the route changes: the same two nodes are joined. */
  const placed = Object.keys(L.pos).map(Number), kn = grouped && opt.kernelNumbers !== false, lanes = [], sideR = new Set();
  const hit = ([x, y], a, b) => placed.filter(id => id !== a && id !== b && Math.abs(x - px(id)) < NW(id) / 2 + 4 && Math.abs(y - py(id)) < nh / 2 + 4);
  const seg = (p, q, n) => Array.from({length: n + 1}, (_, i) => [p[0] + (q[0] - p[0]) * i / n, p[1] + (q[1] - p[1]) * i / n]);
  const cubic = (p0, p1, p2, p3) => Array.from({length: 13}, (_, i) => { const t = i / 12, u = 1 - t;
    return [0, 1].map(k => u * u * u * p0[k] + 3 * u * u * t * p1[k] + 3 * u * t * t * p2[k] + t * t * t * p3[k]); });
  /* several edges into one node enter its top side at separate ports, so they never meet in one point:
     a source straight above keeps the middle, the others move to the side they come from */
  const port = (a, b) => {
    const as = [...new Set(g.nodes[b].args.filter(x => L.pos[x]))], dx = id => px(id) - px(b), step = Math.min(NW(b) / 4, 20);
    if (as.length < 2 || Math.abs(dx(a)) < 1) return 0;
    const same = as.filter(id => Math.abs(dx(id)) >= 1 && Math.sign(dx(id)) === Math.sign(dx(a))).sort((u, v) => Math.abs(dx(u)) - Math.abs(dx(v)));
    const centre = as.some(id => Math.abs(dx(id)) < 1) || as.every(id => Math.sign(dx(id)) === Math.sign(dx(a)));
    return Math.sign(dx(a)) * step * (same.indexOf(a) + (centre ? 1 : 0.5)) / (centre && same.length > 1 ? 1.5 : 1);
  };
  function edge(a, b) {
    if (PIN[a]) {   // a pinned leaf: across into its user's left side
      const x1 = px(a) + NW(a) / 2, y1 = py(a), x2 = px(b) - NW(b) / 2, y2 = py(b) + Math.max(-nh / 4, Math.min(nh / 4, y1 - py(b))), xm = (x1 + x2) / 2;
      return `<path fill="none" d="M${x1} ${y1}C${xm} ${y1} ${xm} ${y2} ${x2} ${y2}"`;
    }
    const x1 = px(a), y1 = py(a) + nh / 2, x2 = px(b) + port(a, b), y2 = py(b) - nh / 2, ym = (y1 + y2) / 2;
    // vertical at both ends: an edge leaves downwards and enters from above, never along a frame or a row
    const line = Math.abs(x1 - x2) < 1 ? `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}"` : `<path fill="none" d="M${x1} ${y1}C${x1} ${ym} ${x2} ${ym} ${x2} ${y2}"`;
    const straight = cubic([x1, y1], [x1, ym], [x2, ym], [x2, y2]).flatMap((p, i, A) => i ? seg(A[i - 1], p, 4).slice(1) : [p]), mid = [...new Set(straight.flatMap(p => hit(p, a, b)))];
    const base = straight.filter(p => hit(p, a, b).length).length;
    if (base < 3) return line;  // clear, or only grazing a corner
    const ya = Math.min(...mid.map(py)) - nh / 2 - 4, yb = Math.max(...mid.map(py)) + nh / 2 + 4;
    const cx = mid.reduce((t, id) => t + px(id), 0) / mid.length, r = 6;
    let best = null;
    for (const side of (x1 + x2) / 2 > cx + 1 ? [1, -1] : (x1 + x2) / 2 < cx - 1 ? [-1, 1] : kn ? [-1, 1] : [1, -1]) {
      const m = grouped ? 22 : 14, v0 = Math.min(py(a), ya) - 2, v1 = Math.max(py(b), yb) + 2;
      let xs = side < 0 ? Math.min(...mid.map(id => px(id) - NW(id) / 2)) - m : Math.max(...mid.map(id => px(id) + NW(id) / 2)) + m + (kn ? 30 : 0);
      while (lanes.some(l => Math.abs(l.x - xs) < 7 && l.y0 < v1 && l.y1 > v0)) xs += side * 9;
      if (xs < 4 || xs > W - 4) continue;
      let d, pts;
      // out of the source: from its side when the lane is beside it, else a bend from its bottom
      const sideOut = Math.abs(x1 - cx) < NW(a) / 2 && py(a) < ya, sideIn = Math.abs(px(b) - cx) < NW(b) / 2 && py(b) > yb;
      const ya_ = py(a) + (side > 0 && kn ? -nh / 4 : 0), yb_ = py(b) + (side > 0 && kn ? -nh / 4 : 0);   // a stub on the right stays above the kernel number
      if (sideOut) { const sx = x1 + side * (g.nodes[a].op === 'input' || g.nodes[a].op === 'param' ? nh / 2 + 2 : NW(a) / 2); d = `M${sx} ${ya_}H${xs - side * r}Q${xs} ${ya_} ${xs} ${ya_ + r}`; pts = seg([sx, ya_], [xs, ya_], 8); }
      else { d = `M${x1} ${y1}C${x1} ${(y1 + ya) / 2} ${xs} ${(y1 + ya) / 2} ${xs} ${ya}`; pts = cubic([x1, y1], [x1, (y1 + ya) / 2], [xs, (y1 + ya) / 2], [xs, ya]); }
      pts = pts.concat(seg([xs, sideOut ? ya_ : ya], [xs, sideIn ? yb_ : yb], 30));
      if (sideIn) { const sx = px(b) + side * NW(b) / 2; d += `V${yb_ - r}Q${xs} ${yb_} ${xs - side * r} ${yb_}H${sx}`; pts = pts.concat(seg([xs, yb_], [sx, yb_], 8)); }
      else { d += `V${yb}C${xs} ${(yb + y2) / 2} ${x2} ${(yb + y2) / 2} ${x2} ${y2}`; pts = pts.concat(cubic([xs, yb], [xs, (yb + y2) / 2], [x2, (yb + y2) / 2], [x2, y2])); }
      const h = pts.filter(p => hit(p, a, b).length).length;
      if (!best || h < best.h) best = {h, lane: {x: xs, y0: v0, y1: v1}, d, si: sideIn, so: sideOut, side};
      if (!h) break;
    }
    if (!best || best.h > 2 || best.h >= base) return line;
    lanes.push(best.lane);
    if (best.side > 0) { if (best.si) sideR.add(b); if (best.so) sideR.add(a); }   // a horizontal stub on the right, where the kernel number sits
    return `<path fill="none" d="${best.d}"`;
  }
  for (const n of g.nodes) for (const a of n.args) {
    if (!L.pos[a] || !L.pos[n.id]) continue;
    const inside = grouped && n.group === g.nodes[a].group && n.group !== null, gh = ghost.has(n.id) || ghost.has(a);
    if (nb) s += `${edge(a, n.id)} stroke="${gh || isIn(g.nodes[a]) ? 'var(--mut)' : hue(a)}" stroke-width="${inside ? 3 : 2}" stroke-opacity="${isIn(g.nodes[a]) ? 0.6 : 0.85}"${gh ? ' stroke-dasharray="5 5"' : ''}/>`;
    else s += `${edge(a, n.id)} stroke="${gh ? 'var(--mut)' : 'var(--ln)'}" stroke-width="${inside ? 5 : 2.5}"${gh ? ' stroke-dasharray="5 5"' : ''}/>`;
  }
  for (const n of g.nodes) {
    if (!L.pos[n.id]) continue;
    const x = px(n.id), y = py(n.id), nw = NW(n.id), lab = labOf(n);
    const tip = `%${n.id} = ${n.op}${n.name ? ' (' + n.name + ')' : ''} [${n.shape}]`;
    if (nb) {
      const gh = ghost.has(n.id), mk = mark.has(n.id), c = gh || isIn(n) ? 'var(--mut)' : hue(n.id), pick = opt.onPick && !isIn(n) && !gh;
      // a pickable node gets a transparent target at least 44 by 44 around its pill (rows are 48 apart)
      s += `<g data-id="${n.id}" style="cursor:${pick ? 'pointer' : 'default'}"${pick ? ` tabindex="0" role="button" aria-pressed="${mk}"` : ''}><title>${tip}</title>`
        + (pick ? `<rect x="${x - Math.max(nw, 44) / 2}" y="${y - 22}" width="${Math.max(nw, 44)}" height="44" fill="transparent" pointer-events="all"/>` : '')
        + `<rect x="${x - nw / 2}" y="${y - nh / 2}" width="${nw}" height="${nh}" rx="${nh / 2}" fill="${mk ? 'var(--y)' : 'var(--halo, var(--s2))'}" stroke="${mk ? 'var(--y)' : c}" stroke-width="2"${gh ? ' stroke-dasharray="5 4"' : ''}/>`
        + `<text x="${x}" y="${y + 4.8}" text-anchor="middle" style="font-family:var(--mono)" font-weight="500" fill="${mk ? 'var(--ony)' : c}"${fit(lab, fs, nw)}>${lab}</text>`
        + (kn && !isIn(n) && n.group !== null && n.group !== undefined ? `<text class="ax" x="${x + Math.max(...placed.filter(o => !pinned(o) && g.nodes[o].group === n.group && Math.abs(px(o) - x) < 1).map(o => NW(o) / 2)) + fm + 16}" y="${sideR.has(n.id) ? y + nh / 4 + 4.5 : y + 4.5}" fill="${c}">k${n.group + 1}</text>` : '') + '</g>';
      continue;
    }
    if (ghost.has(n.id)) { s += `<g data-id="${n.id}"><title>${tip}</title><rect x="${x - nw / 2}" y="${y - nh / 2}" width="${nw}" height="${nh}" fill="var(--s2)" stroke="var(--mut)" stroke-width="2" stroke-dasharray="6 5"/><text x="${x}" y="${y + 5}" text-anchor="middle" fill="var(--mut)" font-weight="700"${fit(lab, 14, nw)}>${lab}</text></g>`; continue; }
    if (n.op === 'input' || n.op === 'param') {
      const shape = n.op === 'input' ? `<circle cx="${x}" cy="${y}" r="${nh / 2 + 2}" fill="var(--y)" stroke="var(--ln)" stroke-width="3"/>` : `<rect x="${x - nh / 2 - 2}" y="${y - nh / 2 - 2}" width="${nh + 4}" height="${nh + 4}" fill="var(--y)" stroke="var(--ln)" stroke-width="3"/>`;
      s += `<g data-id="${n.id}"><title>${tip}</title>${shape}<text x="${x}" y="${y + 6}" text-anchor="middle" font-weight="800" font-size="16" fill="var(--ony)">${n.name}</text></g>`; continue;
    }
    const f = mark.has(n.id) ? 'var(--y)' : grouped ? KC[n.group % KC.length] : opt.color || 'var(--b)';
    const t = f === 'var(--y)' ? 'var(--ony)' : f === 'var(--ink)' ? 'var(--bg)' : 'var(--on)';
    const big = SYM[n.op] && lab.length <= 2;   // a bare operator sign is set larger; with a constant it keeps the size of the other labels
    s += `<g data-id="${n.id}" style="cursor:${opt.onPick ? 'pointer' : 'default'}"${opt.onPick ? ` tabindex="0" role="button" aria-pressed="${mark.has(n.id)}"` : ''}><title>${tip}</title>${grouped ? '' : `<rect x="${x - nw / 2 + 4}" y="${y - nh / 2 + 4}" width="${nw}" height="${nh}" fill="var(--sh)"/>`}<rect x="${x - nw / 2}" y="${y - nh / 2}" width="${nw}" height="${nh}" fill="${f}" stroke="var(--ln)" stroke-width="3"/><text x="${x}" y="${y + (big ? 7 : 5)}" text-anchor="middle" font-weight="800" fill="${t}"${fit(lab, big ? fs + 6 : fs, nw)}>${lab}</text>${kn ? `<text class="ax" x="${x + nw / 2 + fm + 6}" y="${sideR.has(n.id) ? y + nh / 4 + 4.5 : y + 4.5}">k${n.group + 1}</text>` : ''}</g>`;
  }
  svg.innerHTML = s;
  // condense only a label that really is wider than its node: the length estimate above is rough
  for (const t of svg.querySelectorAll('text[data-fit]')) { const room = +t.dataset.fit; if (t.getComputedTextLength() > room) { t.setAttribute('textLength', room); t.setAttribute('lengthAdjust', 'spacingAndGlyphs'); } }
  if (opt.onPick) svg.onclick = e => { const gEl = e.target.closest('[data-id]'); if (gEl) opt.onPick(+gEl.dataset.id); };
  if (opt.onPick) svg.onkeydown = e => { const gEl = e.target.closest('[data-id]'); if (gEl && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); const id = +gEl.dataset.id; opt.onPick(id); svg.querySelector(`[data-id="${id}"][tabindex]`)?.focus(); } };
}
function constTail(g, n) { const c = n.args.map(a => g.nodes[a]).filter(a => a.op === 'const'); return c.length ? ' ' + c.map(a => fmtF(a.value).replace(/\.0$/, '')).join(' ') : ''; }

/* the default pipeline, in the order the chapters introduce it */
const PIPE = [['fold', fold], ['simplify', simplify], ['cse', cse], ['dce', dce], ['decompose', decompose], ['fuse', fuse]];
function pipeline(g, on = {}, fuseOpt = {}) {
  const stages = [{name: 'source', g, log: []}];
  for (const [name, f] of PIPE) { if (on[name] === false) continue; const r = name === 'fuse' ? f(stages[stages.length - 1].g, fuseOpt) : f(stages[stages.length - 1].g); stages.push({name, g: r.g, log: r.log}); }
  return stages;
}
// largest absolute difference between two result sets of run() or compileJS()
function maxDiff(a, b) { let m = 0; for (const k in a) { const x = a[k], y = b[k]; for (let i = 0; i < x.length; i++) m = Math.max(m, Math.abs(x[i] - y[i])); } return m; }

window.TC = {lex, parse, lower, compile, ParseError, fold, simplify, cse, dce, decompose, fuse, unfused, grad, kernels, cost, plan, run, sample, size,
  codegenJS, compileJS, codegenC, codegenWGSL, toText, layout, draw, pipeline, maxDiff, label, isElt, isRed};
}
