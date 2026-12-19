/* Chapter 6: loops and schedules. A small loop-nest IR built on the toy compiler: a kernel (matmul, or
   a two-stage blur) is an algorithm, and a schedule written in Halide's notation (split, reorder, tile,
   fuse, unroll, vectorize, parallel, compute_at/compute_root/compute_inline) rewrites its loop nest.
   The nest is lowered to JavaScript (run with new Function, checked against TC.run) and to C text, and
   a traced variant feeds a cache model: an LRU stack-distance simulation of every load and store. */
{
const {$, esc, nf, seg, safe, lang, timeCPU, RM, bars, pl} = window.G, TC = window.TC;
const ru = lang === 'ru';

/* ---------- core: the loop-nest IR, schedules and lowering ---------- */
const SZ = 32;            // model size: the trace, the animation and the cache model
const LIVE = 256;         // live size: the timed run in the browser
const LINE = 64;          // cache line, bytes
/* Russian plural of "line" after a number (4 lines, 16 lines, 32 lines) */
const strok = n => pl(n, 'строку', 'строки', 'строк');
class SchedError extends Error { constructor(msg, line) { super(line ? `${ru ? 'строка' : 'line'} ${line}: ${msg}` : msg); this.line = line; } }

const E = {
  v: n => ({t: 'v', n}),
  add: (a, b) => ({t: '+', a, b}),
  mul: (a, c) => ({t: '*', a, c}),
  div: (a, c) => ({t: '/', a, c}),
  mod: (a, c) => ({t: '%', a, c}),
};
/* symbolic value of an expression: {k, m: {var: coef}} when affine, {s} otherwise */
const aff = (k, m = {}) => ({k, m});
const isK = a => a.m && !Object.keys(a.m).length;
function sAdd(a, b, lng) {
  if (a.m && b.m) { const m = {...a.m}; for (const v in b.m) m[v] = (m[v] || 0) + b.m[v]; return aff(a.k + b.k, m); }
  return {s: `${sStr(a, lng)} + ${sStr(b, lng)}`};
}
function sMul(a, c, lng) {
  if (a.m) { const m = {}; for (const v in a.m) m[v] = a.m[v] * c; return aff(a.k * c, m); }
  return {s: `(${a.s}) * ${c}`};
}
function sStr(a, lng) {
  if (!a.m) return a.s;
  const parts = [];
  for (const v in a.m) { const c = a.m[v]; if (!c) continue; parts.push(c === 1 ? v : `${v} * ${c}`); }
  if (a.k || !parts.length) parts.push(String(a.k));
  return parts.join(' + ');
}
function sv(e, env, defs, lng) {
  if (e.t === 'v') {
    if (e.n in env) return env[e.n];
    if (defs[e.n]) return sv(defs[e.n], env, defs, lng);
    return aff(0, {[e.n]: 1});
  }
  if (e.t === '+') return sAdd(sv(e.a, env, defs, lng), sv(e.b, env, defs, lng), lng);
  if (e.t === '*') return sMul(sv(e.a, env, defs, lng), e.c, lng);
  const a = sv(e.a, env, defs, lng);
  if (isK(a)) return aff(e.t === '/' ? Math.floor(a.k / e.c) : a.k % e.c);
  const s = sStr(a, lng);
  return {s: e.t === '/' ? (lng === 'c' ? `(${s}) / ${e.c}` : `((${s}) / ${e.c} | 0)`) : `(${s}) % ${e.c}`};
}

/* the two algorithms */
const ALG = {
  matmul: {
    funcs: ['C'], vars: {C: ['i', 'j', 'k']}, red: 'k',
    toy: n => `input A[${n}, ${n}]\ninput B[${n}, ${n}]\nC = A @ B\noutput C`,
    bufs: ['A', 'B', 'C'], show: [['A', 'i', 'k'], ['B', 'k', 'j'], ['C', 'i', 'j']],
  },
  blur: {
    funcs: ['out', 'bx'], vars: {out: ['y', 'x'], bx: ['y', 'x']},
    toy: n => `input x[${n}, ${n}]\nparam Tw[${n}, ${n}]\nparam Th[${n}, ${n}]\nbx = x @ Tw\ny = Th @ bx\noutput y`,
    bufs: ['I', 'BX', 'O', 'BT'], show: [['in', 'y', 'x'], ['bx', 'y', 'x'], ['out', 'y', 'x']],
  },
};

/* apply a schedule (text, Halide notation) to an algorithm at size n */
function schedule(alg, text, n) {
  const A = ALG[alg], main = A.funcs[0];
  const st = {alg, n, loops: A.vars[main].map(v => ({v, ext: n, tag: ''})), defs: {}, origin: {}, at: 'inline', warn: []};
  A.vars[main].forEach(v => { st.origin[v] = new Set([v]); });
  if (alg === 'matmul') st.at = null;
  const names = () => new Set([...st.loops.map(l => l.v), ...Object.keys(st.defs)]);
  const find = (v, ln) => { const i = st.loops.findIndex(l => l.v === v); if (i < 0) throw new SchedError(ru ? `нет цикла ${v}` : `no loop named ${v}`, ln); return i; };
  const fresh = (v, ln) => { if (!/^[A-Za-z_]\w*$/.test(v)) throw new SchedError(ru ? `плохое имя ${v}` : `bad name ${v}`, ln); if (names().has(v) || A.vars[main].includes(v)) throw new SchedError(ru ? `имя ${v} уже занято` : `the name ${v} is taken`, ln); };
  const num = (s, ln) => { const x = Number(s); if (!Number.isInteger(x) || x < 1) throw new SchedError(ru ? `нужно целое ≥ 1: ${s}` : `need an integer ≥ 1: ${s}`, ln); return x; };
  function split(v, o, i, f, ln) {
    const p = find(v, ln), L = st.loops[p];
    fresh(o, ln); fresh(i, ln);
    if (o === i) throw new SchedError(ru ? 'имена должны различаться' : 'the names must differ', ln);
    if (f > L.ext || L.ext % f) throw new SchedError(ru ? `множитель ${f} не делит длину ${v} (${L.ext})` : `factor ${f} does not divide the extent of ${v} (${L.ext})`, ln);
    st.loops.splice(p, 1, {v: o, ext: L.ext / f, tag: ''}, {v: i, ext: f, tag: ''});
    st.defs[v] = E.add(E.mul(E.v(o), f), E.v(i));
    st.origin[o] = st.origin[i] = st.origin[v];
  }
  function reorder(vs, ln) {
    if (new Set(vs).size !== vs.length) throw new SchedError(ru ? 'повтор в reorder' : 'a name repeats in reorder', ln);
    const pos = vs.map(v => find(v, ln)).sort((a, b) => a - b), ls = vs.map(v => st.loops[find(v, ln)]);
    // Halide: the first name becomes the innermost
    ls.reverse().forEach((l, k) => { st.loops[pos[k]] = l; });
  }
  const lines = text.split('\n');
  lines.forEach((raw, li) => {
    const ln = li + 1, s = raw.replace(/#.*|\/\/.*/, '').trim().replace(/;$/, '');
    if (!s) return;
    const m = s.match(/^(\w+)\s*\.\s*(\w+)\s*\(([^)]*)\)$/);
    if (!m) throw new SchedError(ru ? 'ожидается func.primitive(…)' : 'expected func.primitive(…)', ln);
    const [, fn, pr, argS] = m, a = argS.split(',').map(x => x.trim()).filter(Boolean);
    if (!A.funcs.includes(fn)) throw new SchedError(ru ? `нет функции ${fn}; есть ${A.funcs.join(', ')}` : `no func ${fn}; there is ${A.funcs.join(', ')}`, ln);
    const need = k => { if (a.length !== k) throw new SchedError(ru ? `${pr} ждёт аргументов: ${k}` : `${pr} takes ${k} arguments`, ln); };
    if (fn === 'bx') {
      if (pr === 'compute_root') { need(0); st.at = 'root'; }
      else if (pr === 'compute_inline') { need(0); st.at = 'inline'; }
      else if (pr === 'compute_at') { need(2); if (a[0] !== 'out') throw new SchedError(ru ? 'bx вычисляется внутри out' : 'bx is computed inside out', ln); find(a[1], ln); st.at = a[1]; }
      else throw new SchedError(ru ? `у bx здесь только compute_at, compute_root, compute_inline` : `bx takes only compute_at, compute_root or compute_inline here`, ln);
      return;
    }
    switch (pr) {
      case 'split': need(4); split(a[0], a[1], a[2], num(a[3], ln), ln); break;
      case 'tile': {
        need(8); const [x, y, xo, yo, xi, yi] = a, fx = num(a[6], ln), fy = num(a[7], ln);
        split(x, xo, xi, fx, ln); split(y, yo, yi, fy, ln); reorder([xi, yi, xo, yo], ln); break;
      }
      case 'reorder': if (a.length < 2) throw new SchedError(ru ? 'reorder ждёт хотя бы два имени' : 'reorder takes at least two names', ln); reorder(a, ln); break;
      case 'fuse': {
        need(3); const [vi, vo, f] = a, pi = find(vi, ln), po = find(vo, ln);
        if (po !== pi - 1) throw new SchedError(ru ? `fuse(внутренний, внешний, имя): ${vo} должен стоять сразу снаружи ${vi}` : `fuse(inner, outer, name): ${vo} must be directly outside ${vi}`, ln);
        fresh(f, ln);
        const ei = st.loops[pi].ext, eo = st.loops[po].ext;
        st.loops.splice(po, 2, {v: f, ext: ei * eo, tag: ''});
        st.defs[vi] = E.mod(E.v(f), ei); st.defs[vo] = E.div(E.v(f), ei);
        st.origin[f] = new Set([...st.origin[vi], ...st.origin[vo]]);
        if (st.at === vi || st.at === vo) st.at = f;
        break;
      }
      case 'vectorize': case 'unroll': case 'parallel': {
        if (a.length === 2 && pr !== 'parallel') { const v = a[0], f = num(a[1], ln); let o = v + 'o', i = v + 'i'; while (names().has(o)) o += '_'; while (names().has(i)) i += '_'; split(v, o, i, f, ln); a[0] = i; }
        else need(1);
        const p = find(a[0], ln), L = st.loops[p];
        if (L.tag && L.tag !== pr) throw new SchedError(ru ? `${a[0]} уже помечен: ${L.tag}` : `${a[0]} is already marked ${L.tag}`, ln);
        L.tag = pr;
        if (pr === 'unroll' && L.ext > 16) throw new SchedError(ru ? `развёртка цикла длины ${L.ext}: не больше 16` : `unrolling a loop of ${L.ext}: at most 16`, ln);
        if (A.red && st.origin[a[0]].has(A.red) && pr !== 'unroll') st.warn.push(pr === 'parallel'
          ? (ru ? `parallel(${a[0]}): итерации пишут в один и тот же C[i][j] — гонка. Halide это отвергает.` : `parallel(${a[0]}): iterations write the same C[i][j], a race. Halide rejects it.`)
          : (ru ? `vectorize(${a[0]}): меняет порядок суммирования по k.` : `vectorize(${a[0]}): reorders the sum over k.`));
        break;
      }
      case 'compute_root': case 'compute_at': case 'compute_inline':
        throw new SchedError(ru ? `${pr} применяется к производителю bx` : `${pr} applies to the producer bx`, ln);
      default: throw new SchedError(ru ? `неизвестный примитив ${pr}` : `unknown primitive ${pr}`, ln);
    }
  });
  if (st.at && !['root', 'inline'].includes(st.at) && !st.loops.some(l => l.v === st.at)) throw new SchedError(ru ? `compute_at: цикла ${st.at} больше нет` : `compute_at: the loop ${st.at} no longer exists`);
  // does the sum over k still run in order for each C[i][j]?
  if (A.red) {
    const ks = st.loops.filter(l => st.origin[l.v].has(A.red)).map(l => l.v);
    const kExpr = sv(E.v(A.red), {}, st.defs, 'js');
    const coef = kExpr.m ? ks.map(v => kExpr.m[v] || 0) : null;
    st.kOrder = !!coef && coef.every((c, q) => q === 0 || c <= coef[q - 1]) && ks.every(v => st.origin[v].size === 1);
  }
  return st;
}

/* lower a scheduled nest: mode 'js' (fast), 'trace' (records every access) or 'c' (text) */
function lower(st, mode) {
  const n = st.n, C = mode === 'c', TR = mode === 'trace', lng = C ? 'c' : 'js';
  const ld = (b, idx, d) => {
    const nm = ALG[st.alg].bufs[b];
    if (C) return `${nm}[${idx}]`;
    return TR ? `${nm}[R(${b}, ${idx}${d ? ', ' + d : ''})]` : `${nm}[${idx}]`;
  };
  const vdecl = C ? 'int' : 'const';
  const out = [];
  const origVars = ALG[st.alg].vars[ALG[st.alg].funcs[0]];
  const defsAt = ind => origVars.filter(v => st.defs[v]).map(v => `${ind}${vdecl} ${v} = ${sStr(sv(E.v(v), {}, st.defs, lng), lng)};`);
  let body, region = null;
  if (st.alg === 'matmul') {
    body = ind => [...defsAt(ind), C ? `${ind}C[i * ${n} + j] += A[i * ${n} + k] * B[k * ${n} + j];`
      : `${ind}${ld(2, `i * ${n} + j`)} = f(${ld(2, `i * ${n} + j`)} + f(${ld(0, `i * ${n} + k`)} * ${ld(1, `k * ${n} + j`)}));`];
  } else {
    const W = n, H = n;
    const bxE = (y_, xx) => { const yy = /^\w+$/.test(y_) ? y_ : `(${y_})`; return C
      ? `T * ((${xx} > 0 ? I[${yy} * ${W} + ${xx} - 1] : 0) + I[${yy} * ${W} + ${xx}] + (${xx} < ${W - 1} ? I[${yy} * ${W} + ${xx} + 1] : 0))`
      : `${TR ? '(S.P++, ' : ''}f(f((${xx} > 0 ? f(${ld(0, `${yy} * ${W} + ${xx} - 1`)} * T) : 0) + f(${ld(0, `${yy} * ${W} + ${xx}`)} * T)) + (${xx} < ${W - 1} ? f(${ld(0, `${yy} * ${W} + ${xx} + 1`)} * T) : 0))${TR ? ')' : ''}`; };
    const bxV = (yy, xx) => st.at === 'inline' ? `(${bxE(yy, xx)})`
      : st.at === 'root' ? ld(1, `(${yy}) * ${W} + ${xx}`)
      : ld(3, `(${yy} - y0) * bw + ${xx} - x0`, `(${yy}) * ${W} + ${xx}`);
    body = ind => [...defsAt(ind),
      C ? `${ind}O[y * ${W} + x] = T * ((y > 0 ? ${bxV('y - 1', 'x')} : 0) + ${bxV('y', 'x')} + (y < ${H - 1} ? ${bxV('y + 1', 'x')} : 0));`
        : `${ind}let a = y > 0 ? f(T * ${bxV('y - 1', 'x')}) : 0;\n${ind}a = f(a + f(T * ${bxV('y', 'x')}));\n${ind}if (y < ${H - 1}) a = f(a + f(T * ${bxV('y + 1', 'x')}));\n${ind}${ld(2, `y * ${W} + x`)} = a;`];
    const prod = (ind, y0, y1, x0, x1, store) => {
      const lp = (v, a, b) => C ? `for (int ${v} = ${a}; ${v} <= ${b}; ${v}++)` : `for (let ${v} = ${a}; ${v} <= ${b}; ${v}++)`;
      return [`${ind}${lp('yy', y0, y1)} {${TR ? ' S.LC++;' : ''}`, `${ind}  ${lp('xx', x0, x1)} {${TR ? ' S.LC++;' : ''}`, `${ind}    ${store} = ${bxE('yy', 'xx')};`, `${ind}  }`, `${ind}}`];
    };
    if (st.at === 'root') out.push(C ? '// bx.compute_root(): the whole producer first, into a full buffer' : '// bx.compute_root(): the whole producer first', ...prod('', 0, H - 1, 0, W - 1, C ? `BX[yy * ${W} + xx]` : ld(1, `yy * ${W} + xx`)));
    else if (st.at !== 'inline') {
      region = (ind, level) => {
        const inner = st.loops.slice(level + 1), lo = {}, hi = {};
        inner.forEach(l => { lo[l.v] = aff(0); hi[l.v] = aff(l.ext - 1); });
        const s = (v, env) => sStr(sv(E.v(v), env, st.defs, lng), lng);
        const ylo = s('y', lo), yhi = s('y', hi), xlo = s('x', lo), xhi = s('x', hi);
        const mx = C ? 'max' : 'Math.max', mn = C ? 'min' : 'Math.min';
        return [`${ind}// bx.compute_at(out, ${st.at}): the part of bx this iteration needs, with a halo of one row`,
          `${ind}${C ? 'int' : 'const'} y0 = ${mx}(0, ${ylo} - 1), y1 = ${mn}(${H - 1}, ${yhi} + 1), x0 = ${xlo}, x1 = ${xhi}, bw = x1 - x0 + 1;`,
          ...prod(ind, 'y0', 'y1', 'x0', 'x1', C ? 'BT[(yy - y0) * bw + xx - x0]' : ld(3, '(yy - y0) * bw + xx - x0', `yy * ${W} + xx`))];
      };
    }
  }
  const nest = (lv, ind) => {
    if (lv === st.loops.length) return body(ind);
    const L = st.loops[lv], res = [];
    const inner = () => [...(region && st.at === L.v ? region(ind + '  ', lv) : []), ...nest(lv + 1, ind + '  ')];
    if (L.tag === 'unroll') {
      for (let u = 0; u < L.ext; u++) res.push(`${ind}{ ${vdecl} ${L.v} = ${u};${u === 0 ? (C ? '  // unrolled' : '  // unroll: the loop is gone, one copy per value') : ''}`, ...inner(), `${ind}}`);
      return res;
    }
    if (L.tag === 'parallel') res.push(C ? `${ind}#pragma omp parallel for` : `${ind}// parallel: iterations may run on different cores (sequential here)`);
    if (L.tag === 'vectorize') res.push(C ? `${ind}#pragma omp simd` : `${ind}// vectorize: one SIMD instruction per ${L.ext} lanes in C (scalar here)`);
    res.push(C ? `${ind}for (int ${L.v} = 0; ${L.v} < ${L.ext}; ${L.v}++) {` : `${ind}for (let ${L.v} = 0; ${L.v} < ${L.ext}; ${L.v}++) {${TR ? ' S.LC++;' : ''}`, ...inner(), `${ind}}`);
    return res;
  };
  const lines = [...out, ...nest(0, '')];
  if (C) {
    const sig = st.alg === 'matmul' ? `void matmul(const float *A, const float *B, float *C) {\n  memset(C, 0, sizeof(float) * ${n * n});`
      : `void blur(const float *I, float *O) {\n  const float T = 1.0f / 3;${st.at === 'root' ? `\n  static float BX[${n * n}];` : st.at !== 'inline' ? `\n  static float BT[${n * n}];` : ''}`;
    return sig + '\n' + lines.map(l => '  ' + l).join('\n') + '\n}';
  }
  const head = st.alg === 'matmul' ? 'const [A, B, C] = bufs, f = Math.fround;\nC.fill(0);'
    : 'const [I, BX, O, BT] = bufs, f = Math.fround, T = f(1 / 3);';
  return head + '\n' + lines.join('\n') + `\nreturn bufs[${st.alg === 'matmul' ? 2 : 2}];`;
}

/* inputs and the reference: TC.run on the toy program (blur: banded matrices make the stencil a matmul) */
const refCache = {};
function reference(alg, n) {
  const key = alg + n;
  if (refCache[key]) return refCache[key];
  const g = TC.compile(ALG[alg].toy(n)), inp = TC.sample(g, 7);
  if (alg === 'blur') {
    const t = Math.fround(1 / 3);
    for (const nm of ['Tw', 'Th']) { const M = inp[nm]; M.fill(0); for (let r = 0; r < n; r++) for (let c = Math.max(0, r - 1); c <= Math.min(n - 1, r + 1); c++) M[r * n + c] = t; }
  }
  const out = TC.run(g, inp);
  return (refCache[key] = {g, inp, out: out[alg === 'matmul' ? 'C' : 'y']});
}
function buffers(alg, n) {
  const r = reference(alg, n);
  return alg === 'matmul' ? [r.inp.A, r.inp.B, new Float32Array(n * n)] : [r.inp.x, new Float32Array(n * n), new Float32Array(n * n), new Float32Array(n * n)];
}
function compileJS(st) { const src = lower(st, 'js'); return {src, fn: new Function('bufs', src)}; }
function maxDiff(a, b) { let m = 0; for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i])); return m; }

/* LRU stack distance of every access: the number of distinct lines touched since the last touch of the same line */
function stackDist(line) {
  const stk = [], d = new Int32Array(line.length);
  for (let e = 0; e < line.length; e++) {
    const l = line[e], p = stk.lastIndexOf(l);
    if (p < 0) d[e] = -1; else { d[e] = stk.length - 1 - p; stk.splice(p, 1); }
    stk.push(l);
  }
  return d;
}
function misses(tr, lines) { let m = 0; const d = tr.dist; for (let e = 0; e < d.length; e++) if (d[e] < 0 || d[e] >= lines) m++; return m; }
/* ---------- presets ---------- */
const PRE = {
  matmul: [
    [ru ? 'i j k (как написано)' : 'i j k (as written)', (ru ? '# собственный порядок алгоритма: i, j, k\n' : '# the algorithm\'s own order: i, j, k\n')],
    ['i k j', (ru ? '# Halide перечисляет reorder начиная с внутреннего:\n# j внутренний, затем k, затем i внешний\n' : '# Halide lists reorder innermost first:\n# j innermost, then k, then i outermost\n') + 'C.reorder(j, k, i)\n'],
    ['j k i', 'C.reorder(i, k, j)\n'],
    [ru ? 'тайлы 8×8' : 'tiles 8×8', 'C.tile(j, i, jo, io, ji, ii, 8, 8)\nC.split(k, ko, ki, 8)\nC.reorder(ji, ki, ii, ko, jo, io)\n'],
    [ru ? 'тайлы + метки' : 'tiles + markers', 'C.tile(j, i, jo, io, ji, ii, 8, 8)\nC.split(k, ko, ki, 8)\nC.reorder(ji, ki, ii, ko, jo, io)\nC.vectorize(ji)\nC.unroll(ki)\nC.parallel(io)\n'],
    [ru ? 'тайлы 2×2' : 'tiles 2×2', 'C.tile(j, i, jo, io, ji, ii, 2, 2)\nC.split(k, ko, ki, 2)\nC.reorder(ji, ki, ii, ko, jo, io)\n'],
  ],
  blur: [
    [ru ? 'inline (по умолчанию)' : 'inline (default)', '# Halide\'s default: bx is inlined into out\n'],
    ['compute_root', 'bx.compute_root()\n'],
    [ru ? 'тайлы 8×8, bx в тайле' : 'tiles 8×8, bx per tile', 'out.tile(x, y, xo, yo, xi, yi, 8, 8)\nbx.compute_at(out, xo)\n'],
    [ru ? 'полосы по 4 строки' : 'strips of 4 rows', 'out.split(y, yo, yi, 4)\nbx.compute_at(out, yo)\n'],
    [ru ? 'по столбцам, root' : 'by columns, root', 'out.reorder(y, x)\nbx.compute_root()\n'],
  ],
};

/* ---------- strings ---------- */
const sci = d => { const [m, e] = d.toExponential(1).split('e'); return `${nf(+m, 1)}e${e}`; };
const L = ru ? {
  algs: ['Умножение матриц', 'Двухэтапное размытие'],
  play: 'Пуск', pause: 'Пауза', step: 'Шаг', reset: 'Сначала', speed: 'Скорость', cache: 'Кэш (модель)',
  acc: 'обращений к памяти', miss: k => `промахов кэша, ${k}`, loops: 'итераций циклов', diff: 'расхождение с интерпретатором', bx: 'значений bx вычислено',
  legend: [['cur', 'сейчас'], ['in', 'в кэше'], ['ev', 'затронуто, вытеснено'], ['no', 'не трогали']],
  prog: (k, n) => `обращение ${nf(k)} из ${nf(n)}`,
  ok: (d, ko) => d === 0 ? 'Результат совпадает с интерпретатором игрушечного компилятора бит в бит.' : `Результат отличается от интерпретатора игрушечного компилятора на ${sci(d)}${ko ? '' : '. Порядок суммирования по k изменён, и это округление float32'}.`,
  bad: d => `Результат НЕ совпадает с интерпретатором игрушечного компилятора: ${sci(d)}.`,
  loopsLbl: 'Циклы (снаружи внутрь). Выберите цикл, затем действие:',
  acts: {split: 'разбить', in: 'на шаг внутрь', out: 'на шаг наружу', fuse: 'слить с внутренним', unroll: 'развернуть', vectorize: 'векторизовать', parallel: 'параллельно', at: 'bx здесь', root: 'bx: root', inline: 'bx: inline'},
  pick: 'Сначала выберите цикл.', noInner: 'Внутри нет цикла.', noOuter: 'Снаружи нет цикла.',
  kb: b => b >= 1024 ? `${b / 1024} КиБ` : `${b} Б`,
  run: 'Измерить в этом браузере', running: 'Измеряю…', mine: 'ваше расписание', modelT: 'модель', liveT: 'вживую',
  liveCap: (n) => `Пунктир — модель: промахи кэша на ${SZ}×${SZ}, относительные. Сплошные — время в вашем браузере на ${n}×${n}, лучшее из трёх. Каждый результат сверен с интерпретатором.`,
  liveRes: (b, w, x) => `Быстрее всего: ${b}; медленнее всего: ${w}; разница ×${x}. Каждый результат сверен с интерпретатором.`,
  mism: 'не совпадает с эталоном!', hits: 'попадания', misses: 'промахи', cold: 'первое обращение',
  hcap: (m, c, l) => `${nf(m)} промахов из ${nf(c)} обращений в кэше на ${l} ${strok(l)} (${L.kb(l * LINE)}). Обращение попадает, если его расстояние повторного использования меньше ёмкости; синие столбцы — попадания, красные — промахи.`,
  tiles: 'размер тайла', none: 'без тайлов (i k j)', tcap: (c, b) => `Кэш ${c}: меньше всего промахов (синий столбец) у тайла ${b}. Итераций циклов тем больше, чем мельче тайл.`,
  pl: ['inline', 'compute_root', 'at(xo), тайл 8×8', 'at(xo), тайл 4×4', 'at(yo), полосы по 4'],
  ccap: 'Модель на 32×32 с кэшем 1 КиБ. Работа: сколько раз вычислено значение bx (минимум — 1024, по разу на точку). Синий — ни одно значение не вычислено дважды, красный — повторные вычисления.',
  work: 'вычислений bx', store: 'буфер bx, чисел', missC: 'промахов (1 КиБ)',
  same: 'Одинаковый результат: расхождение', race: 'гонка',
  sideL: 'Слева', sideR: 'Справа', vsRef: 'с интерпретатором', first: '1-е',
  gateA: 'Число промахов подсказывает ответ на', gateB: 'вопрос «Предскажите» ниже', gateShow: 'Показать всё равно',
  us: 'мкс', ms: 'мс', k: 'тыс.', M: 'млн', vec: w => w === '1' ? 'T=64, ширина вектора 1 (выкл.)' : `T=64, ширина вектора ${w}`,
} : {
  algs: ['Matmul', 'Two-stage blur'],
  play: 'Play', pause: 'Pause', step: 'Step', reset: 'Reset', speed: 'Speed', cache: 'Cache (model)',
  acc: 'memory accesses', miss: k => `cache misses, ${k}`, loops: 'loop iterations', diff: 'difference from the interpreter', bx: 'bx values computed',
  legend: [['cur', 'now'], ['in', 'in cache'], ['ev', 'touched, evicted'], ['no', 'not yet touched']],
  prog: (k, n) => `access ${nf(k)} of ${nf(n)}`,
  ok: (d, ko) => d === 0 ? 'The result equals the toy compiler\'s interpreter bit for bit.' : `The result differs from the toy compiler's interpreter by ${sci(d)}${ko ? '' : '. The order of the sum over k changed, so this is float32 rounding'}.`,
  bad: d => `The result does NOT match the toy compiler's interpreter: ${sci(d)}.`,
  loopsLbl: 'Loops, outer to inner. Pick one, then an action:',
  acts: {split: 'split', in: 'move inward', out: 'move outward', fuse: 'fuse with inner', unroll: 'unroll', vectorize: 'vectorize', parallel: 'parallel', at: 'bx here', root: 'bx: root', inline: 'bx: inline'},
  pick: 'Pick a loop first.', noInner: 'There is no loop inside it.', noOuter: 'There is no loop outside it.',
  kb: b => b >= 1024 ? `${b / 1024} KiB` : `${b} B`,
  run: 'Measure in this browser', running: 'Measuring…', mine: 'your schedule', modelT: 'model', liveT: 'live',
  liveCap: (n) => `Dashed: the model, cache misses at ${SZ}×${SZ}, relative. Solid: time in your browser at ${n}×${n}, best of three. Every result is checked against the interpreter.`,
  liveRes: (b, w, x) => `Fastest: ${b}; slowest: ${w}; a factor of ${x}. Every result is checked against the interpreter.`,
  mism: 'does not match the reference!', hits: 'hits', misses: 'misses', cold: 'first touch',
  hcap: (m, c, l) => `${nf(m)} misses out of ${nf(c)} accesses with a cache of ${l} lines (${L.kb(l * LINE)}). An access whose reuse distance is below the capacity is a hit, so blue bars hit and red bars miss.`,
  tiles: 'tile size', none: 'no tiles (i k j)', tcap: (c, b) => `With ${c} of cache the fewest misses (the blue bar) come from tile ${b}. Loop iterations grow as tiles shrink.`,
  pl: ['inline', 'compute_root', 'at(xo), tiles 8×8', 'at(xo), tiles 4×4', 'at(yo), strips of 4'],
  ccap: 'Model at 32×32 with a 1 KiB cache. Work: how many times a bx value is computed (the minimum is 1024, once per point). Blue: no value computed twice; red: recomputation.',
  work: 'bx computations', store: 'bx buffer, floats', missC: 'misses (1 KiB)',
  same: 'Same result: difference', race: 'race',
  sideL: 'Left', sideR: 'Right', vsRef: 'against the interpreter', first: '1st',
  gateA: 'The miss count hints at the answer to', gateB: 'the Predict below', gateShow: 'Show anyway',
  us: 'µs', ms: 'ms', k: 'k', M: 'M', vec: w => w === '1' ? 'T=64, vector width 1 (off)' : `T=64, vector width ${w}`,
};
const kb = L.kb;
const fmtT = s => s < 1e-3 ? nf(s * 1e6, 0) + ' ' + L.us : nf(s * 1e3, s < 1e-2 ? 2 : 1) + ' ' + L.ms;
const fmtK = x => x >= 1e6 ? nf(x / 1e6, 2) + ' ' + L.M : x >= 1e4 ? nf(x / 1e3, 1) + ' ' + L.k : nf(x);

/* run the traced nest at model size: every access becomes an event (buffer, index, display index) */
function traceFull(st) {
  const n = st.n, src = lower(st, 'trace'), fn = new Function('bufs', 'R', 'S', src);
  const evB = [], evI = [], evD = [];
  const R = (b, i, d) => { evB.push(b); evI.push(i); evD.push(d === undefined ? i : d); return i; };
  const S = {LC: 0, P: 0}, bufs = buffers(st.alg, n), res = fn(bufs, R, S);
  const base = b => b * (n * n * 4 + 4 * LINE), N = evB.length, line = new Int32Array(N);
  for (let e = 0; e < N; e++) line[e] = (base(evB[e]) + evI[e] * 4) / LINE | 0;
  return {evB, evI, evD, line, dist: stackDist(line), N, loops: S.LC, bxN: S.P, res, diff: maxDiff(res, reference(st.alg, n).out), kOrder: st.kOrder};
}

/* ---------- hero: the schedule editor ---------- */
let alg = 'matmul', cur = null, tr = null, sel = null, cacheB = 1024;
const CACHES = [256, 512, 1024, 2048, 4096, 8192];
const src = $('sch');
const texts = {matmul: PRE.matmul[0][1], blur: PRE.blur[0][1]};
let codeLang = 0;

seg($('alg'), L.algs, 0, i => { texts[alg] = src.value; alg = i ? 'blur' : 'matmul'; src.value = texts[alg]; presets(); sel = null; rebuild(); });
function presets() { seg($('pre'), PRE[alg].map(p => p[0]), PRE[alg].findIndex(p => p[1] === src.value), i => { src.value = PRE[alg][i][1]; sel = null; rebuild(); }); }
seg($('cl'), ['JavaScript', 'C'], 0, i => { codeLang = i; showCode(); });
const cs = $('cs');
cs.innerHTML = CACHES.map(c => `<option value="${c}"${c === cacheB ? ' selected' : ''}>${kb(c)} = ${c / LINE} ${ru ? strok(c / LINE) : 'lines'}</option>`).join('');
cs.onchange = () => { cacheB = +cs.value; stats(); resetAnim(); };

let tmr = 0;
src.addEventListener('input', () => { clearTimeout(tmr); tmr = setTimeout(() => safe(rebuild), 200); });
function rebuild() {
  const m = $('msg');
  try { cur = schedule(alg, src.value, SZ); }
  catch (e) { m.className = 'err'; m.textContent = e.message; return; }
  tr = traceFull(cur);
  m.className = cur.warn.length ? 'err' : 'ok';
  m.innerHTML = cur.warn.length ? cur.warn.map(esc).join('<br>') : esc(tr.diff === 0 || tr.diff < 1e-5 ? L.ok(tr.diff, cur.kOrder) : L.bad(tr.diff));
  if (sel && !cur.loops.some(l => l.v === sel)) sel = null;
  chips(); showCode(); stats(); resetAnim(); autoPlay();
  [...$('pre').children].forEach((b, i) => { const on = PRE[alg][i][1] === src.value; b.classList.toggle('on', on); b.setAttribute('aria-pressed', on); });
}
function showCode() { if (!cur) return; const p = $('code'); p.dataset.hl = codeLang ? 'c' : 'js'; p.textContent = codeLang ? lower(cur, 'c') : lower(cur, 'js'); }
/* The model's miss count of a matmul schedule answers the Predict "three orders of one matmul" below the hero: it
   shows '?' until that Predict has an answer (common.js fires 'predicted') or the reader opens it. */
const POID = 'p-order';
let poOpen = !document.getElementById(POID) || window.G.answered(POID);
document.addEventListener('predicted', e => { if (e.detail === POID && !poOpen) { poOpen = true; safe(stats); } });
function stats() {
  if (!tr) return;
  const hideM = alg === 'matmul' && !poOpen;
  let note = $('kvGate');
  if (!hideM && note) note.remove();
  if (hideM && !note) {
    note = document.createElement('p'); note.id = 'kvGate'; note.className = 'gated';
    note.innerHTML = `<span>${esc(L.gateA)} <a href="#${POID}">${esc(L.gateB)}</a>.</span> <button class="btn sm" type="button">${esc(L.gateShow)}</button>`;
    note.querySelector('button').onclick = () => { poOpen = true; safe(stats); };
    $('kv').after(note);
  }
  const items = [[hideM ? '?' : fmtK(misses(tr, cacheB / LINE)), L.miss(kb(cacheB))], [fmtK(tr.N), L.acc], [fmtK(tr.loops), L.loops]];
  if (alg === 'blur') items.push([fmtK(tr.bxN), L.bx]);
  $('kv').innerHTML = items.map(a => `<div><b>${a[0]}</b>${a[1]}</div>`).join('');
}

/* loop chips and the action buttons: each action appends one line of schedule */
function chips() {
  $('loops').innerHTML = cur.loops.map(l => `<button type="button" class="chip${l.v === sel ? ' on' : ''}${l.tag ? ' t-' + l.tag : ''}" data-v="${esc(l.v)}" aria-pressed="${l.v === sel}">${esc(l.v)} <small>${l.ext}${l.tag ? ' · ' + l.tag : ''}</small></button>`).join('')
    + (alg === 'blur' ? `<span class="m" style="font-size:14px">bx: <b>${esc(cur.at)}</b></span>` : '');
  $('acts').querySelectorAll('[data-blur]').forEach(b => { b.hidden = alg !== 'blur'; });
}
$('loops').onclick = e => { const b = e.target.closest('.chip'); if (!b) return; const v = b.dataset.v; sel = sel === v ? null : v; chips(); const nb = [...$('loops').querySelectorAll('.chip')].find(c => c.dataset.v === v); if (nb) nb.focus(); };
function freshName(base) { const used = new Set([...cur.loops.map(l => l.v), ...Object.keys(cur.defs), ...ALG[alg].vars[ALG[alg].funcs[0]]]); let s = base; while (used.has(s)) s += '_'; return s; }
function act(k) {
  if (!cur) return;
  const f = ALG[alg].funcs[0], p = sel === null ? -1 : cur.loops.findIndex(l => l.v === sel), say = t => { $('msg').className = 'err'; $('msg').textContent = t; };
  let line = null;
  if (k === 'root') line = 'bx.compute_root()';
  else if (k === 'inline') line = 'bx.compute_inline()';
  else if (p < 0) return say(L.pick);
  else {
    const v = sel;
    if (k === 'split') { const fct = +$('fac').value, o = freshName(v + 'o'), i = freshName(v + 'i'); line = `${f}.split(${v}, ${o}, ${i}, ${fct})`; sel = i; }
    else if (k === 'in') { if (p === cur.loops.length - 1) return say(L.noInner); line = `${f}.reorder(${v}, ${cur.loops[p + 1].v})`; }
    else if (k === 'out') { if (p === 0) return say(L.noOuter); line = `${f}.reorder(${cur.loops[p - 1].v}, ${v})`; }
    else if (k === 'fuse') { if (p === cur.loops.length - 1) return say(L.noInner); const nm = freshName(v + cur.loops[p + 1].v); line = `${f}.fuse(${cur.loops[p + 1].v}, ${v}, ${nm})`; sel = nm; }
    else if (k === 'at') line = `bx.compute_at(out, ${v})`;
    else line = `${f}.${k}(${v})`;
  }
  src.value = src.value.replace(/\s*$/, '\n') + line + '\n';
  rebuild();
}
$('acts').onclick = e => { const b = e.target.closest('[data-a]'); if (b) safe(() => act(b.dataset.a)); };

/* the animation: three grids, each cell coloured by its state in an LRU cache */
const cv = $('cv'), ctx = cv.getContext('2d');
let ai = 0, playing = false, raf = 0, lru = new Map(), lastT = null, speed = 400;
const col = {};
// the notebook design (the preview's <html data-style="notebook">): no frames, mono labels, evicted cells at 70 % strength
const NB = document.documentElement.dataset.style === 'notebook';
function colours() {
  const pr = document.createElement('span'); document.body.appendChild(pr);
  for (const [k, v] of [['r', '--r'], ['b', '--b'], ['y', '--y'], ['off', '--off'], ['ink', '--ink'], ['s2', '--s2'], ['mut', '--mut']]) { pr.style.color = `var(${v})`; col[k] = getComputedStyle(pr).color; }
  pr.remove();
}
function resetAnim() {
  ai = 0; lru = new Map(); lastT = [0, 1, 2].map(() => new Int32Array(SZ * SZ).fill(-1));
  $('ap').textContent = tr ? L.prog(0, tr.N) : '';
  draw();
}
function stepTo(k) {
  const cap = cacheB / LINE;
  for (; ai < k && ai < tr.N; ai++) {
    const l = tr.line[ai];
    if (lru.has(l)) lru.delete(l); lru.set(l, 1);
    if (lru.size > cap) lru.delete(lru.keys().next().value);
    const b = tr.evB[ai], db = b === 3 ? 1 : b;
    lastT[db][tr.evD[ai]] = ai;
  }
  $('ap').textContent = L.prog(ai, tr.N);
}
let geo = null;
function layout() {
  const w = cv.parentElement.clientWidth, gap = 18, across = w >= 520 ? 3 : 2;
  const cell = Math.max(3, Math.floor((w - gap * (across - 1)) / across / SZ)), gw = cell * SZ;
  const rows = Math.ceil(3 / across), lh = 22, h = rows * (gw + lh) + (rows - 1) * gap;
  const dpr = window.devicePixelRatio || 1;
  cv.width = w * dpr; cv.height = h * dpr; cv.style.height = h + 'px';
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  geo = {cell, gw, across, gap, lh, w, h};
}
function draw() {
  if (!tr || !geo) return;
  const {cell, gw, across, gap, lh} = geo, recent = Math.max(1, Math.round(speed / 2));
  const n = SZ, base = b => b * (n * n * 4 + 4 * LINE);
  ctx.clearRect(0, 0, geo.w, geo.h);
  ctx.font = (NB ? '500 13px ' : '600 14px ') + getComputedStyle(document.body).getPropertyValue('--mono');
  const show = ALG[alg].show;
  show.forEach((s, g) => {
    const ox = (g % across) * (gw + gap), oy = Math.floor(g / across) * (gw + lh + gap);
    ctx.fillStyle = col.ink; ctx.fillText(`${s[0]}[${s[1]}][${s[2]}]`, ox, oy + 15);
    const lt = lastT[g];
    for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) {
      const idx = r * n + c, t = lt[idx];
      let fill;
      if (t < 0) fill = col.off;
      else if (ai - t <= recent) fill = col.y;   // yellow: the accesses of the last frame
      else {
        const bb = g === 1 && alg === 'blur' && cur.at !== 'root' ? null : g;
        const inC = bb === null ? null : lru.has((base(bb) + idx * 4) / LINE | 0);
        fill = inC === false ? col.r : col.b;    // red: evicted, the next access misses
        if (bb === null) fill = col.r;
      }
      ctx.fillStyle = fill;
      // notebook: a mass of evicted cells is red at 70 % strength, so the yellow and blue cells stand out
      if (NB && fill === col.r) ctx.globalAlpha = 0.7;
      ctx.fillRect(ox + c * cell, oy + lh + r * cell, cell - (cell > 4 ? 1 : 0), cell - (cell > 4 ? 1 : 0));
      ctx.globalAlpha = 1;
    }
    // notebook: no frame; the untouched cells already mark out the matrix on the card
    if (!NB) { ctx.strokeStyle = col.ink; ctx.lineWidth = 2; ctx.strokeRect(ox - 1, oy + lh - 1, gw + 1, gw + 1); }
  });
}
function autoPlay() {
  if (!tr || !geo) return;
  if (RM) { stepTo(tr.N); draw(); return; }
  cancelAnimationFrame(raf); playing = true; $('pl').textContent = L.pause; raf = requestAnimationFrame(frame);
}
function frame() {
  if (!playing) return;
  stepTo(ai + speed); draw();
  if (ai >= tr.N) { playing = false; $('pl').textContent = L.play; return; }
  raf = requestAnimationFrame(frame);
}
$('pl').textContent = L.play; $('st').textContent = L.step; $('rs').textContent = L.reset;
$('pl').onclick = () => {
  if (!tr) return;
  if (RM) { stepTo(tr.N); draw(); return; }
  if (ai >= tr.N) resetAnim();
  playing = !playing; $('pl').textContent = playing ? L.pause : L.play;
  if (playing) raf = requestAnimationFrame(frame);
};
$('st').onclick = () => { if (!tr) return; playing = false; $('pl').textContent = L.play; stepTo(ai + Math.max(1, Math.round(speed / 8))); draw(); };
$('rs').onclick = () => { cancelAnimationFrame(raf); playing = false; $('pl').textContent = L.play; resetAnim(); };
const sp = $('sp');
sp.oninput = () => { speed = Math.round(Math.pow(10, +sp.value)); };
speed = Math.round(Math.pow(10, +sp.value));
$('lg').innerHTML = L.legend.map(([k, t]) => `<span><i class="sw ${k}"></i>${t}</span>`).join('');

safe(colours);
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => { colours(); draw(); });
document.addEventListener('themechange', () => { colours(); draw(); });
const ro = new ResizeObserver(() => safe(() => { layout(); draw(); }));
ro.observe(cv.parentElement);
src.value = texts.matmul;
presets();
safe(layout);
safe(rebuild);
const ACT = ['split', 'in', 'out', 'fuse', 'unroll', 'vectorize', 'parallel'];
$('acts').innerHTML = `<label class="lbl" for="fac" style="margin:0">${ru ? 'множитель' : 'factor'}</label><select id="fac">${[2, 4, 8, 16].map(f => `<option${f === 8 ? ' selected' : ''}>${f}</option>`).join('')}</select>`
  + ACT.map(a => `<button type="button" class="btn" data-a="${a}">${L.acts[a]}</button>`).join('')
  + ['at', 'root', 'inline'].map(a => `<button type="button" class="btn" data-a="${a}" data-blur="1"${alg === 'blur' ? '' : ' hidden'}>${L.acts[a]}</button>`).join('');
$('loopsL').textContent = L.loopsLbl;

/* predict: misses of the three orders in the model */
safe(() => {
  const m = ['', 'C.reorder(j, k, i)', 'C.reorder(i, k, j)'].map(t => misses(traceFull(schedule('matmul', t, SZ)), 1024 / LINE));
  // in words, one count per order: "34.9 thousand misses for i j k, 2,176 for i k j and ..."
  const w = x => ru ? fmtK(x) : x >= 1e6 ? nf(x / 1e6, 2) + ' million' : x >= 1e4 ? nf(x / 1e3, 1) + ' thousand' : nf(x);
  const noun = x => ru ? (x >= 1e4 ? 'промахов' : pl(x, 'промах', 'промаха', 'промахов')) : x === 1 ? 'miss' : 'misses';
  $('pM').textContent = ru ? `${w(m[0])} ${noun(m[0])} для i j k, ${w(m[1])} для i k j и ${w(m[2])} для j k i`
    : `${w(m[0])} ${noun(m[0])} for i j k, ${w(m[1])} for i k j and ${w(m[2])} for j k i`;
});

/* two schedules side by side, one algorithm */
{
  let l = 0, r = 3;
  function side() {
    const a = schedule('matmul', PRE.matmul[l][1], 16), b = schedule('matmul', PRE.matmul[r][1], 16);
    $('sL').textContent = lower(a, 'c'); $('sR').textContent = lower(b, 'c');
    const ra = schedule('matmul', PRE.matmul[l][1], SZ), rb = schedule('matmul', PRE.matmul[r][1], SZ);
    const bufA = buffers('matmul', SZ), bufB = buffers('matmul', SZ);
    const ya = compileJS(ra).fn(bufA), yb = compileJS(rb).fn(bufB);
    $('sC').textContent = `${L.same} ${sci(maxDiff(ya, yb))}; ${L.vsRef} ${sci(maxDiff(ya, reference('matmul', SZ).out))} / ${sci(maxDiff(yb, reference('matmul', SZ).out))}.`;
  }
  const names = PRE.matmul.map(p => p[0]);
  seg($('sa'), names, l, i => { l = i; safe(side); });
  seg($('sb'), names, r, i => { r = i; safe(side); });
  safe(side);
}

/* reuse distance histogram */
{
  const opts = [0, 1, 2, 3], cacheL = {v: 16};
  let o = 0; const trs = {};
  const getTr = k => trs[k] || (trs[k] = traceFull(schedule('matmul', PRE.matmul[k][1], SZ)));
  seg($('ho'), opts.map(k => PRE.matmul[k][0]), 0, i => { o = i; safe(hist); });
  const hs = $('hs');
  hs.oninput = () => { cacheL.v = 1 << +hs.value; safe(hist); };
  cacheL.v = 1 << +hs.value;
  function hist() {
    const t = getTr(opts[o]), d = t.dist, B = 10, cnt = new Array(B + 1).fill(0);
    for (let e = 0; e < d.length; e++) { if (d[e] < 0) cnt[B]++; else cnt[Math.min(B - 1, d[e] === 0 ? 0 : Math.floor(Math.log2(d[e])) + 1)]++; }
    const axT = ru ? 'расстояние повторного использования, строк (шкала ×2)' : 'reuse distance, lines (doubling bins)';
    // a narrow chart staggers the labels that are wider than a bar and breaks the axis title after its comma
    // on a narrow chart the value labels are wider than the bars: they stand upright above their bars instead,
    // and the chart grows to make room; the capacity label has a strip of its own above the bars
    const svg = $('hG'), W = svg.parentElement.clientWidth, pl = 10, axT2 = axT.length * 7.9 > W - 8;
    if (!W) return;
    const mx = Math.max(...cnt), bw = (W - pl * 2) / (B + 1), stag = bw < 44, rot = stag, H = rot ? 350 : 300, pt = rot ? 84 : 40, pb = axT2 ? 76 : stag ? 62 : 52;
    svg.parentElement.style.minHeight = H + 'px';
    const lab = k => k === B ? L.first : k === 0 ? '0' : k === 1 ? '1' : `${1 << (k - 1)}+`;
    const capK = Math.log2(cacheL.v) + 1;   // bucket index where d >= cap starts
    let s = '';
    cnt.forEach((c, k) => {
      const h = c ? Math.max(2, (H - pb - pt) * Math.sqrt(c / mx)) : 0, x = pl + k * bw;
      const miss = k === B || k >= capK;
      s += `<rect x="${x + 2}" y="${H - pb - h}" width="${bw - 4}" height="${h}" fill="var(${miss ? '--r' : '--b'})" stroke="var(--ln)" stroke-width="2"/>`;
      const up = stag && k % 2 ? 15 : 0;
      s += `<text class="ax" x="${x + bw / 2}" y="${H - pb + 18 + up}" text-anchor="middle">${lab(k)}</text>`;
      if (c && rot) { const yv = H - pb - h - 6; s += `<text class="ax lb" x="${x + bw / 2}" y="${yv}" dominant-baseline="central" transform="rotate(-90 ${x + bw / 2} ${yv})">${fmtK(c)}</text>`; }
      else if (c) s += `<text class="ax lb" x="${x + bw / 2}" y="${H - pb - h - 6}" text-anchor="middle">${fmtK(c)}</text>`;
    });
    const xc = pl + capK * bw;
    s += `<line x1="${xc}" x2="${xc}" y1="4" y2="${H - pb + 4}" stroke="var(--ink)" stroke-width="3" stroke-dasharray="6 4"/>`;
    // the label stays on the right of its line unless it would run out of the chart
    const capT = `${ru ? 'ёмкость' : 'capacity'} ${cacheL.v}`, capR = xc + 6 + capT.length * 8 > W;
    s += `<text x="${capR ? xc - 6 : xc + 6}" y="17" class="lb"${capR ? ' text-anchor="end"' : ''}>${capT}</text>`;
    const [t1, t2] = axT2 ? [axT.slice(0, axT.indexOf(',') + 1), axT.slice(axT.indexOf(',') + 2)] : [axT, ''];
    s += `<text class="ax" x="${W / 2}" y="${H - (t2 ? 24 : 8)}" text-anchor="middle">${t1}${t2 ? `<tspan x="${W / 2}" dy="16">${t2}</tspan>` : ''}</text>`;
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`); svg.innerHTML = s;
    $('hC').textContent = L.hcap(misses(t, cacheL.v), t.N, cacheL.v);
    $('hsL').textContent = `${ru ? 'Кэш' : 'Cache'}: ${cacheL.v} ${ru ? strok(cacheL.v) : 'lines'} = ${kb(cacheL.v * LINE)}`;
  }
  new ResizeObserver(() => safe(hist)).observe($('hF'));
}

/* tile-size sweep */
{
  const TS = [2, 4, 8, 16], trs = {};
  const tsrc = t => `C.tile(j, i, jo, io, ji, ii, ${t}, ${t})\nC.split(k, ko, ki, ${t})\nC.reorder(ji, ki, ii, ko, jo, io)`;
  const getTr = t => trs[t] || (trs[t] = traceFull(schedule('matmul', t ? tsrc(t) : PRE.matmul[1][1], SZ)));
  const ts = $('ts');
  function sweep() {
    const c = 1 << +ts.value, lines = c / LINE;
    $('tsL').textContent = `${ru ? 'Кэш' : 'Cache'}: ${kb(c)}`;
    const rows = [...TS, 0].map(t => ({t, m: misses(getTr(t), lines), lc: getTr(t).loops}));
    const best = rows.filter(r => r.t).reduce((a, b) => b.m < a.m ? b : a);
    bars($('tB'), rows.map(r => ({label: r.t ? `${r.t}×${r.t}×${r.t}` : L.none, value: r.m, text: fmtK(r.m), cls: r === best ? 'lo' : ''})));
    bars($('tL'), rows.map(r => ({label: r.t ? `${r.t}×${r.t}×${r.t}` : L.none, value: r.lc, text: fmtK(r.lc), cls: 'md'})));
    $('tC').textContent = L.tcap(kb(c), `${best.t}×${best.t}×${best.t}`);
  }
  ts.oninput = () => safe(sweep);
  safe(sweep);
}

/* producer placement for the blur */
safe(() => {
  const P = ['', 'bx.compute_root()', 'out.tile(x, y, xo, yo, xi, yi, 8, 8)\nbx.compute_at(out, xo)', 'out.tile(x, y, xo, yo, xi, yi, 4, 4)\nbx.compute_at(out, xo)', 'out.split(y, yo, yi, 4)\nbx.compute_at(out, yo)'];
  const store = [0, SZ * SZ, 10 * 8, 6 * 4, 6 * SZ];
  const rows = P.map((p, k) => { const t = traceFull(schedule('blur', p, SZ)); return {name: L.pl[k], work: t.bxN, store: store[k], miss: misses(t, 1024 / LINE), diff: t.diff}; });
  $('cT').innerHTML = `<thead><tr><th>${ru ? 'размещение' : 'placement'}</th><th class="n">${L.work}</th><th class="n">${L.store}</th><th class="n">${L.missC}</th></tr></thead><tbody>`
    + rows.map(r => `<tr><td data-l="">${esc(r.name)}${r.diff > 1e-6 ? ' ⚠' : ''}</td><td class="n" data-l="${L.work}">${nf(r.work)}</td><td class="n" data-l="${L.store}">${nf(r.store)}</td><td class="n" data-l="${L.missC}">${nf(r.miss)}</td></tr>`).join('') + '</tbody>';
  bars($('cB'), rows.map(r => ({label: r.name, value: r.work, text: nf(r.work / (SZ * SZ), 2) + '×', cls: r.work > SZ * SZ * 1.01 ? '' : 'lo'})));
  $('cC').textContent = L.ccap;
});

/* live: compile each schedule at the live size, check against TC.run, time it */
{
  let la = 0;
  seg($('la'), L.algs, 0, i => { la = i; safe(liveModel); });
  let liveRows = null;
  function sched() { const a = la ? 'blur' : 'matmul'; const list = PRE[a].map(p => ({name: p[0], text: p[1]})); if (a === alg) list.push({name: L.mine, text: src.value}); return {a, list}; }
  function liveModel() {
    const {a, list} = sched();
    liveRows = list.map(s => { try { const t = traceFull(schedule(a, s.text, SZ)); return {...s, m: misses(t, 1024 / LINE) + t.N / 10 + t.loops / 10}; } catch (e) { return {...s, err: e.message, m: 0}; } });
    bars($('lB'), liveRows.map(r => ({label: esc(r.name), value: r.m, text: r.err ? '—' : L.modelT, cls: 'md'})));
    $('lC').textContent = L.liveCap(LIVE);
  }
  $('lr').textContent = L.run;
  $('lr').onclick = () => {
    const {a} = sched(); if (!liveRows) return;
    G.busy($('lr'), true); $('lr').textContent = L.running;
    const ref = reference(a, LIVE).out, res = liveRows.map(() => null);
    let k = 0;
    const next = () => safe(() => {
      if (k >= liveRows.length) {
        const ok = res.map((r, i) => ({r, i})).filter(x => x.r && !x.r.bad);
        if (ok.length) {
          const b = ok.reduce((p, q) => q.r.t < p.r.t ? q : p), w = ok.reduce((p, q) => q.r.t > p.r.t ? q : p);
          $('lC').textContent = L.liveRes(liveRows[b.i].name, liveRows[w.i].name, nf(w.r.t / b.r.t, 1));
        }
        G.busy($('lr'), false); $('lr').textContent = L.run; return;
      }
      const row = liveRows[k];
      try {
        const st = schedule(a, row.text, LIVE), {fn} = compileJS(st), bufs = buffers(a, LIVE);
        const y = fn(bufs), d = maxDiff(y, ref);
        const t = timeCPU(() => fn(bufs));
        res[k] = {t, d, bad: d > 1e-4};
      } catch (e) { res[k] = {t: 0, err: e.message}; }
      const mx = Math.max(...res.filter(Boolean).map(r => r.t), 1e-9);
      bars($('lB'), liveRows.map((r, i) => res[i] ? {label: esc(r.name), value: res[i].t || 0, text: res[i].err ? '—' : fmtT(res[i].t) + (res[i].bad ? ' ⚠' : ''), cls: res[i].bad ? '' : 'lo'} : {label: esc(r.name), value: mx * 0.02, text: '…', cls: 'md'}), mx);
      k++; setTimeout(next, 20);
    });
    setTimeout(next, 30);
  };
  safe(liveModel);
  src.addEventListener('input', () => { clearTimeout(liveModel.t); liveModel.t = setTimeout(() => safe(liveModel), 600); });
  $('alg').addEventListener('click', () => setTimeout(() => safe(liveModel), 0));
}

/* the cache sizes of the core that recorded the runs: lscpu lines of the matmul record (one machine for all CPU runs) */
safe(() => {
  const m = window.G.recMeta('08-matmul_matmul') || {}, per = s => { const x = String(s || '').match(/([\d.]+)\s*(KiB|MiB)\s*\((\d+) instances?\)/); return x ? +x[1] * (x[2] === 'MiB' ? 1024 : 1) / +x[3] : null; };
  const kib = v => v === null ? '?' : v >= 1024 ? `${nf(v / 1024, v % 1024 ? 1 : 0)} ${ru ? 'МиБ' : 'MiB'}` : `${nf(v, 0)} ${ru ? 'КиБ' : 'KiB'}`;
  $('cL1').textContent = kib(per(m['L1d cache'])); $('cL2').textContent = kib(per(m['L2 cache']));
});

/* recorded: the blur in C (programs/06-schedules/blur.c, runs/<date>/06-schedules_blur.tsv) */
safe(() => {
  const rows = window.G.rec('06-schedules_blur', 'schedules');
  if (!rows) { $('rB').innerHTML = `<p class="m">${ru ? 'Запись не найдена.' : 'The record is missing.'}</p>`; ['rC1', 'rC2', 'rC3', 'rC4', 'rC5', 'rC6', 'rC7', 'rC8'].forEach(id => { $(id).textContent = '?'; }); return; }
  const get = (s, p) => rows.find(r => r.schedule === s && (p === undefined || r.param === p));
  const rr = get('root_rows'), rc = get('root_cols'), inl = get('inline'), t8 = get('tiled', 'T=8'), t16 = get('tiled', 'T=16'), t32 = get('tiled', 'T=32');
  const tiled = rows.filter(r => r.schedule === 'tiled'), best = tiled.reduce((a, b) => b.ms < a.ms ? b : a);
  const x1 = Math.round(rc.ms / rr.ms); $('rC1').textContent = ru ? `${nf(x1)} ${pl(x1, 'раз', 'раза', 'раз')}` : nf(x1); $('rC2').textContent = nf(rr.ms / inl.ms, 1);
  $('rC3').textContent = nf(t8.ms / t32.ms, 1); $('rC5').textContent = nf(t16.ms / t32.ms, 1); $('rC4').textContent = best.param.replace('T=', 'T = ');
  $('rC6').textContent = nf(100 * (Math.max(inl.ms, t32.ms) / Math.min(inl.ms, t32.ms) - 1), 0) + ' %';
  const t64 = get('tiled', 'T=64'), vw = w => get('tiled64_vec', 'W=' + w);
  if (t64 && vw(1) && vw(4) && vw(8)) { $('rC7').textContent = nf(vw(1).ms / t64.ms, 1); $('rC8').textContent = nf(100 * (Math.max(vw(4).ms, vw(8).ms) / t64.ms - 1), 0) + ' %'; }
  // the vectorise-width rows: W is the vector width of blur.c's tiled64_vec, not the image width of the listing
  const lab = r => r.schedule === 'tiled64_vec' ? L.vec(String(r.param).replace('W=', '')) : r.schedule + (r.param !== '-' ? ' ' + r.param : '');
  const fast = Math.min(...rows.map(r => r.ms));
  // logarithmic bars: root_cols is some 60 times the fastest and would flatten every other bar to a sliver
  bars($('rB'), rows.map(r => ({label: esc(lab(r)), value: Math.log2(r.ms / fast) + 1, text: nf(r.ms, 2), cls: r.ms === fast ? 'lo' : ''})));
});

}
