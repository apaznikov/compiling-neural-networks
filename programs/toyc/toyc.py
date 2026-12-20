"""toyc: the Python twin of site-src/js/toyc.js, the course's toy tensor compiler.

    source --parse--> AST --lower--> graph IR --passes--> graph --codegen--> C

The language, the graph IR, the node numbering, the pass logs, the cost model, the
buffer plan, the reference interpreter, the test data and the emitted C are the same as
in the JavaScript version; programs/toyc/parity.py checks that on every example.

A graph is {'nodes': [...], 'outputs': [id]}; a node is a dict with 'id', 'op', 'args',
'shape' and, when set, 'name', 'value' (const), 'axis' and 'group'. A key that is absent
plays the part of JavaScript's undefined; 'group': None is JavaScript's null (a leaf after
fusion). Every pass returns (graph, log) and never mutates its input.

The reference interpreter computes in float64 and rounds every stored value to float32,
as the JavaScript one does with Float32Array; matmul accumulates in float32 in k order.
"""
import math
import re
from decimal import Decimal, ROUND_HALF_UP

import numpy as np

ELT1 = ['neg', 'relu', 'exp', 'log', 'tanh', 'sigmoid', 'sqrt', 'gelu']
ELT2 = ['add', 'sub', 'mul', 'div']
RED = ['sum', 'max', 'mean']
ELTG = ['step', 'dgelu', 'expand']  # made only by grad: step(x) is 1 where x > 0, dgelu is gelu's derivative,
                                    # expand broadcasts a value to the node's shape


def is_elt(op):
    return op in ELT1 or op in ELT2 or op in ELTG


def is_red(op):
    return op in RED


def is_leaf(op):
    return op in ('input', 'param', 'const')


# ---------- JavaScript number formatting ----------
def js_str(x):
    """String(x) for a JavaScript number (ECMAScript Number::toString)."""
    if x is None:
        return 'undefined'
    if isinstance(x, str):
        return x
    x = float(x)
    if math.isnan(x):
        return 'NaN'
    if math.isinf(x):
        return 'Infinity' if x > 0 else '-Infinity'
    if x == 0:
        return '0'
    sign = '-' if x < 0 else ''
    d = Decimal(repr(abs(x))).normalize()
    t = d.as_tuple()
    digits = ''.join(map(str, t.digits))
    k = len(digits)
    n = t.exponent + k  # value = 0.digits * 10^n
    if k <= n <= 21:
        s = digits + '0' * (n - k)
    elif 0 < n <= 21:
        s = digits[:n] + '.' + digits[n:]
    elif -6 < n <= 0:
        s = '0.' + '0' * (-n) + digits
    else:
        e = n - 1
        es = ('+' if e >= 0 else '-') + str(abs(e))
        s = (digits if k == 1 else digits[0] + '.' + digits[1:]) + 'e' + es
    return sign + s


def to_precision(x, p):
    """+x.toPrecision(p): round to p significant digits, ties away from zero."""
    x = float(x)
    if math.isnan(x) or math.isinf(x) or x == 0:
        return x
    d = Decimal(x)
    e = d.adjusted()
    q = Decimal(1).scaleb(e - p + 1)
    r = d.quantize(q, rounding=ROUND_HALF_UP)
    if r.adjusted() > e:  # 9.99... rounded up to 10.0...
        r = d.quantize(q.scaleb(1), rounding=ROUND_HALF_UP)
    return float(r)


def fround(x):
    with np.errstate(over='ignore'):
        return float(np.float32(x))


def short_f(v):
    """The shortest decimal (6 to 9 significant digits) that reads back as the same float32."""
    f = fround(v)
    if not math.isfinite(f) or f == 0:
        return f
    for p in range(6, 9):
        d = to_precision(f, p)
        if fround(d) == f:
            return d
    return to_precision(f, 9)


def fmt_f(v):
    s = js_str(short_f(v))
    return s if re.search(r'[.eE]', s) or not math.isfinite(v) else s + '.0'


def jarr(a):
    return ','.join(js_str(v) if not isinstance(v, int) else str(v) for v in a)


# scalar math with JavaScript semantics (no exceptions: inf and nan instead)
def _exp(x):
    try:
        return math.exp(x)
    except OverflowError:
        return math.inf


def _log(x):
    if x < 0 or math.isnan(x):
        return math.nan
    return -math.inf if x == 0 else math.log(x)


def _sqrt(x):
    return math.nan if x < 0 or math.isnan(x) else math.sqrt(x)


def _div(a, b):
    if b == 0:
        if a == 0 or math.isnan(a):
            return math.nan
        return math.copysign(math.inf, a) * math.copysign(1, b)
    return a / b


def _sigmoid(x):
    return 1 / (1 + _exp(-x))


def _gelu_fold(x):
    return 0.5 * x * (1 + math.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))


# ---------- parsing ----------
class ParseError(Exception):
    def __init__(self, msg, line):
        super().__init__(f'line {line}: {msg}')
        self.line = line


LEX = re.compile(r'[ \t\r]*(?:(#[^\n]*)|(\d+\.?\d*(?:[eE][-+]?\d+)?)|([A-Za-z_]\w*)|(\.T\b)|(\n)|(\S))', re.ASCII)


def lex(src):
    toks, line, pos = [], 1, 0
    while pos < len(src):
        m = LEX.match(src, pos)
        if not m:
            break
        pos = m.end()
        if m.group(1):
            continue
        if m.group(2):
            toks.append({'t': 'num', 'v': float(m.group(2)), 'line': line})
        elif m.group(3):
            toks.append({'t': 'id', 'v': m.group(3), 'line': line})
        elif m.group(4):
            toks.append({'t': 'op', 'v': '.T', 'line': line})
        elif m.group(5):
            toks.append({'t': 'nl', 'line': line})
            line += 1
        elif m.group(6):
            toks.append({'t': 'op', 'v': m.group(6), 'line': line})
    toks += [{'t': 'nl', 'line': line}, {'t': 'eof', 'line': line}]
    return toks


def _v(tok):
    return js_str(tok.get('v'))


def parse(src):
    T = lex(src)
    i = 0

    def peek():
        return T[i]

    def nxt():
        nonlocal i
        i += 1
        return T[i - 1]

    def is_op(v):
        return peek()['t'] == 'op' and peek()['v'] == v

    def expect(v, what=None):
        k = nxt()
        if k['t'] != 'op' or k['v'] != v:
            raise ParseError(f"expected {what or repr_q(v)}", k['line'])

    def dims():
        expect('[')
        d = []
        while True:
            k = nxt()
            if k['t'] != 'num' or not float(k['v']).is_integer() or k['v'] < 1:
                raise ParseError('a dimension must be a positive integer', k['line'])
            d.append(int(k['v']))
            if not (is_op(',') and nxt()):
                break
        expect(']')
        return d

    def primary():
        k = nxt()
        if k['t'] == 'num':
            return {'k': 'num', 'v': k['v'], 'line': k['line']}
        if k['t'] == 'op' and k['v'] == '(':
            e = expr()
            expect(')')
            return e
        if k['t'] == 'id':
            if is_op('('):
                nxt()
                args, kw = [], {}
                if not is_op(')'):
                    while True:
                        if peek()['t'] == 'id' and T[i + 1]['t'] == 'op' and T[i + 1]['v'] == '=':
                            n = nxt()['v']
                            nxt()
                            v = nxt()
                            if v['t'] == 'op' and v['v'] == '-':
                                w = nxt()
                                kw[n] = -w['v'] if isinstance(w.get('v'), float) else math.nan
                            else:
                                kw[n] = v.get('v')
                        else:
                            args.append(expr())
                        if not (is_op(',') and nxt()):
                            break
                expect(')')
                return {'k': 'call', 'f': k['v'], 'args': args, 'kw': kw, 'line': k['line']}
            return {'k': 'name', 'v': k['v'], 'line': k['line']}
        msg = 'the expression ends too early' if k['t'] in ('nl', 'eof') else f"unexpected '{_v(k)}'"
        raise ParseError(msg, k['line'])

    def postfix():
        e = primary()
        while is_op('.T'):
            nxt()
            e = {'k': 'call', 'f': 'transpose', 'args': [e], 'kw': {}, 'line': e['line']}
        return e

    def unary():
        if is_op('-'):
            ln = nxt()['line']
            return {'k': 'un', 'op': 'neg', 'a': unary(), 'line': ln}
        return postfix()

    def term():
        e = unary()
        while is_op('*') or is_op('/') or is_op('@'):
            o = nxt()
            e = {'k': 'bin', 'op': {'*': 'mul', '/': 'div', '@': 'matmul'}[o['v']], 'a': e, 'b': unary(), 'line': o['line']}
        return e

    def expr():
        e = term()
        while is_op('+') or is_op('-'):
            o = nxt()
            e = {'k': 'bin', 'op': 'add' if o['v'] == '+' else 'sub', 'a': e, 'b': term(), 'line': o['line']}
        return e

    stmts = []
    while peek()['t'] != 'eof':
        if peek()['t'] == 'nl':
            nxt()
            continue
        k = nxt()
        if k['t'] != 'id':
            raise ParseError(f"a line starts with a name, not '{_v(k)}'", k['line'])
        if k['v'] in ('input', 'param'):
            n = nxt()
            if n['t'] != 'id':
                raise ParseError(f"{k['v']} needs a name", n['line'])
            stmts.append({'k': k['v'], 'name': n['v'], 'dims': dims(), 'line': k['line']})
        elif k['v'] == 'output':
            names = []
            while True:
                n = nxt()
                if n['t'] != 'id':
                    raise ParseError('output needs a name', n['line'])
                names.append(n['v'])
                if not (is_op(',') and nxt()):
                    break
            stmts.append({'k': 'output', 'names': names, 'line': k['line']})
        else:
            expect('=', f"'=' after {k['v']}")
            stmts.append({'k': 'let', 'name': k['v'], 'e': expr(), 'line': k['line']})
        e = nxt()
        if e['t'] != 'nl':
            raise ParseError(f"unexpected '{_v(e)}' at the end of the line", e['line'])
    return stmts


def repr_q(v):
    return f"'{v}'"


# ---------- shapes ----------
def bcast(a, b, line):
    n = max(len(a), len(b))
    out = []
    for d in range(n):
        ia, ib = len(a) - n + d, len(b) - n + d
        x = a[ia] if ia >= 0 else 1
        y = b[ib] if ib >= 0 else 1
        if x != y and x != 1 and y != 1:
            raise ParseError(f'shapes [{jarr(a)}] and [{jarr(b)}] do not broadcast', line)
        out.append(max(x, y))
    return out


def norm_axis(ax, r):
    a = r - 1 if ax is None else ax
    return a + r if a < 0 else a


def shape_of(op, s, n, line):
    if op in ELT1:
        return list(s[0])
    if op in ELT2:
        return bcast(s[0], s[1], line)
    if op == 'matmul':
        a, b = s
        if len(a) != 2 or len(b) != 2:
            raise ParseError('@ multiplies two matrices', line)
        if a[1] != b[0]:
            raise ParseError(f'@: [{jarr(a)}] times [{jarr(b)}]: inner sizes {a[1]} and {b[0]} differ', line)
        return [a[0], b[1]]
    if op == 'transpose':
        if len(s[0]) != 2:
            raise ParseError('.T needs a matrix', line)
        return [s[0][1], s[0][0]]
    if is_red(op) or op == 'softmax':
        ax = norm_axis(n.get('axis'), len(s[0]))
        if ax < 0 or ax >= len(s[0]):
            raise ParseError(f"axis {js_str(n.get('axis'))} is out of range", line)
        ax = int(ax)
        n['axis'] = ax
        return list(s[0]) if op == 'softmax' else [1 if i == ax else d for i, d in enumerate(s[0])]
    raise ParseError(f'unknown operation {op}', line)


def size(s):
    p = 1
    for d in s:
        p *= d
    return p


# ---------- lowering: AST to graph ----------
CALL1 = set(ELT1) | {'transpose'}
CALLR = set(RED) | {'softmax'}


def lower(stmts):
    nodes, env, outputs = [], {}, []

    def add(n, line):
        n['id'] = len(nodes)
        n['line'] = line
        if not is_leaf(n['op']):
            n['shape'] = shape_of(n['op'], [nodes[a]['shape'] for a in n['args']], n, line)
        nodes.append(n)
        return n['id']

    def ex(e):
        if e['k'] == 'num':
            return add({'op': 'const', 'args': [], 'value': e['v'], 'shape': []}, e['line'])
        if e['k'] == 'name':
            if e['v'] not in env:
                raise ParseError(f"{e['v']} is not defined", e['line'])
            return env[e['v']]
        if e['k'] == 'un':
            return add({'op': e['op'], 'args': [ex(e['a'])]}, e['line'])
        if e['k'] == 'bin':
            a = ex(e['a'])
            b = ex(e['b'])
            return add({'op': e['op'], 'args': [a, b]}, e['line'])
        if e['k'] == 'call':
            f = e['f']
            if f in CALL1:
                if len(e['args']) != 1:
                    raise ParseError(f'{f} takes one tensor', e['line'])
                return add({'op': f, 'args': [ex(e['args'][0])]}, e['line'])
            if f in CALLR:
                if len(e['args']) != 1:
                    raise ParseError(f'{f} takes one tensor and axis=', e['line'])
                n = {'op': f, 'args': [ex(e['args'][0])]}
                if e['kw'].get('axis') is not None:
                    n['axis'] = e['kw']['axis']
                return add(n, e['line'])
            if f == 'matmul':
                if len(e['args']) != 2:
                    raise ParseError('matmul takes two tensors', e['line'])
                return add({'op': 'matmul', 'args': [ex(x) for x in e['args']]}, e['line'])
            raise ParseError(f'unknown function {f}', e['line'])

    for s in stmts:
        if s['k'] in ('input', 'param'):
            if s['name'] in env:
                raise ParseError(f"{s['name']} is defined twice", s['line'])
            env[s['name']] = add({'op': s['k'], 'args': [], 'shape': s['dims'], 'name': s['name']}, s['line'])
        elif s['k'] == 'let':
            nid = ex(s['e'])
            n = nodes[nid]
            if not (is_leaf(n['op']) and n['op'] != 'const') and not n.get('name'):
                n['name'] = s['name']
            env[s['name']] = nid
        else:
            for nm in s['names']:
                if nm not in env:
                    raise ParseError(f'{nm} is not defined', s['line'])
                outputs.append(env[nm])
    if not outputs and nodes:
        outputs.append(len(nodes) - 1)
    return {'nodes': nodes, 'outputs': outputs}


def compile(src):
    return lower(parse(src))


# ---------- graph helpers ----------
def clone(g):
    return {'nodes': [dict(n, args=list(n['args']), shape=list(n['shape'])) for n in g['nodes']],
            'outputs': list(g['outputs'])}


def users(g):
    u = [[] for _ in g['nodes']]
    for n in g['nodes']:
        for a in n['args']:
            u[a].append(n['id'])
    return u


def compact(g, keep):
    """Renumber nodes 0..n-1 in topological order, dropping the ones not kept."""
    mp, nodes = {}, []
    for n in g['nodes']:
        if keep(n):
            mp[n['id']] = len(nodes)
            m = dict(n, id=len(nodes), was=n.get('was', n['id']), args=list(n['args']), shape=list(n['shape']))
            nodes.append(m)
    for n in nodes:
        n['args'] = [mp.get(a) for a in n['args']]
    return {'nodes': nodes, 'outputs': [mp.get(o) for o in g['outputs']]}


def redirect(g, frm, to):
    for n in g['nodes']:
        n['args'] = [to if a == frm else a for a in n['args']]
    g['outputs'] = [to if o == frm else o for o in g['outputs']]


def label(g, i):
    n = g['nodes'][i]
    return n.get('name') or (js_str(n['value']) if n['op'] == 'const' else f'%{i}')


def has_group(n):
    return n.get('group') is not None


# ---------- passes ----------
FOLD = {'neg': lambda x: -x, 'relu': lambda x: max(0.0, x) if not math.isnan(x) else math.nan, 'exp': _exp, 'log': _log,
        'tanh': math.tanh, 'sigmoid': _sigmoid, 'sqrt': _sqrt, 'gelu': _gelu_fold,
        'add': lambda a, b: a + b, 'sub': lambda a, b: a - b, 'mul': lambda a, b: a * b, 'div': _div}


def fold(g0):
    """Operations on constants become constants."""
    g, log = clone(g0), []
    N = g['nodes']
    for n in N:
        if n['op'] in FOLD and all(N[a]['op'] == 'const' for a in n['args']):
            vals = [N[a]['value'] for a in n['args']]
            v = FOLD[n['op']](*vals)
            log.append(f"%{n['id']} = {n['op']}({', '.join(js_str(x) for x in vals)}) folds to {js_str(to_precision(v, 6))}")
            n.update(op='const', value=fround(v), args=[])
    return g, log


def same_shape(g, n, a):
    return g['nodes'][a]['shape'] == n['shape']


def simplify(g0):
    """Algebraic identities that hold exactly in floating point."""
    g, log = clone(g0), []
    N = g['nodes']

    def is_c(i, v):
        return i is not None and N[i]['op'] == 'const' and N[i]['value'] == v

    for n in N:
        to, why = None, ''
        a = n['args'][0] if len(n['args']) > 0 else None
        b = n['args'][1] if len(n['args']) > 1 else None
        op = n['op']
        if op == 'mul' and is_c(b, 1) and same_shape(g, n, a):
            to, why = a, 'x × 1 = x'
        elif op == 'mul' and is_c(a, 1) and same_shape(g, n, b):
            to, why = b, '1 × x = x'
        elif op in ('add', 'sub') and is_c(b, 0) and same_shape(g, n, a):
            to, why = a, f"x {'+' if op == 'add' else '−'} 0 = x"
        elif op == 'add' and is_c(a, 0) and same_shape(g, n, b):
            to, why = b, '0 + x = x'
        elif op == 'div' and is_c(b, 1) and same_shape(g, n, a):
            to, why = a, 'x ÷ 1 = x'
        elif op == 'relu' and N[a]['op'] == 'relu':
            to, why = a, 'relu(relu(x)) = relu(x)'
        elif op == 'neg' and N[a]['op'] == 'neg':
            to, why = N[a]['args'][0], '−(−x) = x'
        elif op == 'transpose' and N[a]['op'] == 'transpose':
            to, why = N[a]['args'][0], '(xᵀ)ᵀ = x'
        if to is not None:
            log.append(f"%{n['id']}: {why}")
            if n.get('name') and not N[to].get('name'):
                N[to]['name'] = n['name']
            redirect(g, n['id'], to)
    return g, log


def cse(g0):
    """Two nodes with the same operation on the same arguments compute the same value."""
    g, log, seen = clone(g0), [], {}
    N = g['nodes']
    for n in N:
        if n['op'] in ('input', 'param'):
            continue
        args = sorted(n['args']) if n['op'] in ('add', 'mul') else n['args']
        mid = (js_str(n['value']) + '|' + jarr(n['shape'])) if n['op'] == 'const' else ','.join(map(str, args))
        ax = n.get('axis')
        # the shape is part of the key: grad makes sums and expands of one value to different shapes
        key = n['op'] + '|' + mid + '|' + ('' if ax is None else js_str(ax)) + '|' + jarr(n['shape'])
        if key in seen:
            k = seen[key]
            log.append(f"%{n['id']} repeats %{k} ({n['op']}): its users now read %{k}")
            if n.get('name') and not N[k].get('name'):
                N[k]['name'] = n['name']
            redirect(g, n['id'], k)
        else:
            seen[key] = n['id']
    return g, log


def dce(g0):
    """Keep what an output needs; inputs and params always stay."""
    live, st = set(), list(g0['outputs'])
    while st:
        i = st.pop()
        if i in live:
            continue
        live.add(i)
        st.extend(g0['nodes'][i]['args'])
    log = [f"%{n['id']} ({n['op']}{' ' + n['name'] if n.get('name') else ''}) is never used"
           for n in g0['nodes'] if n['id'] not in live and n['op'] not in ('input', 'param', 'const')]
    return compact(g0, lambda n: n['id'] in live or n['op'] in ('input', 'param')), log


def decompose(g0):
    """Composite operations become primitive ones the code generator knows."""
    log, nodes, mp = [], [], {}

    def put(n):
        n['id'] = len(nodes)
        nodes.append(n)
        return n['id']

    for n in g0['nodes']:
        a = [mp[x] for x in n['args']]
        sh, line = n['shape'], n.get('line')
        if n['op'] == 'softmax':
            s = [1 if i == n['axis'] else d for i, d in enumerate(sh)]
            m = put({'op': 'max', 'args': [a[0]], 'axis': n['axis'], 'shape': s, 'line': line})
            d = put({'op': 'sub', 'args': [a[0], m], 'shape': list(sh), 'line': line})
            e = put({'op': 'exp', 'args': [d], 'shape': list(sh), 'line': line})
            z = put({'op': 'sum', 'args': [e], 'axis': n['axis'], 'shape': s, 'line': line})
            dv = {'op': 'div', 'args': [e, z], 'shape': list(sh), 'line': line}
            if n.get('name') is not None:
                dv['name'] = n['name']
            mp[n['id']] = put(dv)
            log.append(f"softmax %{n['id']} → max, sub, exp, sum, div (subtracting the maximum keeps exp from overflowing)")
        elif n['op'] == 'mean':
            z = put({'op': 'sum', 'args': [a[0]], 'axis': n['axis'], 'shape': list(sh), 'line': line})
            c = put({'op': 'const', 'args': [], 'value': float(g0['nodes'][n['args'][0]]['shape'][n['axis']]), 'shape': [], 'line': line})
            dv = {'op': 'div', 'args': [z, c], 'shape': list(sh), 'line': line}
            if n.get('name') is not None:
                dv['name'] = n['name']
            mp[n['id']] = put(dv)
            log.append(f"mean %{n['id']} → sum, div")
        else:
            mp[n['id']] = put(dict(n, args=a, shape=list(sh)))
    return {'nodes': nodes, 'outputs': [mp[o] for o in g0['outputs']]}, log


def group_has(g, k, pred):
    return any(n.get('group') == k and has_group(n) and pred(n['op']) for n in g['nodes'])


def fuse(g0, opt=None):
    """Assign every computed node a kernel (group); the rules are those of toyc.js:
    - a matmul starts a kernel; elementwise users of the same shape join it as its epilogue;
    - a reduction joins the kernel of its elementwise producer when that producer has no
      other user (a prologue), otherwise starts one;
    - an elementwise node joins its producer's kernel when it has the producer's shape, the
      producer is not a reduction and has no other user; otherwise it starts a kernel."""
    opt = opt or {}
    g, log = clone(g0), []
    U = users(g)
    N = g['nodes']
    nxt = 0
    for n in N:
        if is_leaf(n['op']):
            n['group'] = None
            continue
        host = None
        if opt.get('off') is not True:
            prods = [N[a] for a in n['args'] if has_group(N[a])]
            for p in prods:
                # Kernels run in order: join p's kernel only if no other producer comes later.
                if any(q['group'] > p['group'] for q in prods):
                    continue
                single = len(U[p['id']]) == 1 and p['id'] not in g['outputs']
                if (is_elt(n['op']) and p['shape'] == n['shape'] and not is_red(p['op']) and single
                        and (opt.get('epilogue') is not False or p['op'] != 'matmul')
                        and (opt.get('elementwise') is not False or p['op'] == 'matmul')):
                    host = p['group']
                    break
                if (is_red(n['op']) and is_elt(p['op']) and single and opt.get('prologue') is not False
                        and not group_has(g, p['group'], is_red) and not group_has(g, p['group'], lambda o: o == 'matmul')):
                    host = p['group']
                    break
        if host is None:
            n['group'] = nxt
            nxt += 1
        else:
            n['group'] = host
            log.append(f"%{n['id']} ({n['op']}) joins kernel {host + 1}")
    return g, log


def unfused(g0):
    g = clone(g0)
    k = 0
    for n in g['nodes']:
        if is_leaf(n['op']):
            n['group'] = None
        else:
            n['group'] = k
            k += 1
    return g


RULE = {'add': 'dx += dy; dz += dy', 'sub': 'dx += dy; dz += −dy', 'mul': 'dx += dy × z; dz += dy × x',
        'div': 'dx += dy ÷ z; dz += −(dy × y) ÷ z', 'neg': 'dx += −dy', 'relu': 'dx += dy × step(y)',
        'exp': 'dx += dy × y', 'log': 'dx += dy ÷ x', 'tanh': 'dx += dy × (1 − y × y)',
        'sigmoid': 'dx += dy × y × (1 − y)', 'sqrt': 'dx += dy × 0.5 ÷ y', 'gelu': "dx += dy × gelu'(x)",
        'matmul': 'dx += dy @ zᵀ; dz += xᵀ @ dy', 'transpose': 'dx += dyᵀ',
        'sum': 'dx += dy, broadcast over the summed axis', 'max': 'dx += dy where x equals the maximum, 0 elsewhere'}


def grad(g0):
    """Reverse-mode differentiation as a graph transform (toyc.js grad). Returns (joint graph, log): the
    forward outputs, then the gradient of the sum of the first output's elements with respect to every
    param (every input when there is no param), named d<name>. softmax and mean are decomposed first.
    Going over the forward nodes from the last to the first, a node's adjoint dy (the sum of what its
    users contributed) feeds one rule per operation, which adds contributions to its arguments. An adjoint
    smaller than its value stands for its broadcast to the value's shape; one larger than its value (the
    value was broadcast) is summed over the broadcast axes.
    Nodes made here carry 'bwd': True."""
    g, log = g0, []
    if any(n['op'] in ('softmax', 'mean') for n in g['nodes']):
        g, dlog = decompose(g)
        log += dlog
    nodes = []
    for n in g['nodes']:
        m = dict(n, args=list(n['args']), shape=list(n['shape']))
        m.pop('group', None)
        nodes.append(m)
    nf = len(nodes)

    def sh(i):
        return nodes[i]['shape']

    def lab(i):
        return label({'nodes': nodes}, i)

    def put(op, args, shape, frm, **extra):
        i = len(nodes)
        nodes.append(dict(extra, op=op, args=list(args), shape=list(shape), id=i, line=nodes[frm].get('line'), bwd=True))
        return i

    def cst(v, frm):
        return put('const', [], [], frm, value=float(v))

    def bin_(op, a, b, frm):
        return put(op, [a, b], bcast(sh(a), sh(b), nodes[frm].get('line')), frm)

    def un(op, a, frm):
        return put(op, [a], sh(a), frm)

    def tr(a, frm):
        return put('transpose', [a], [sh(a)[1], sh(a)[0]], frm)

    def mm(a, b, frm):
        return put('matmul', [a, b], [sh(a)[0], sh(b)[1]], frm)

    names = {n['name'] for n in nodes if n.get('name')}

    def dname(nm):
        d = 'd' + nm
        while d in names:
            d = 'd' + d
        names.add(d)
        return d

    params = [n['id'] for n in nodes if n['op'] == 'param']
    wrt = params or [n['id'] for n in nodes if n['op'] == 'input']
    rg = [False] * nf
    for n in nodes:
        rg[n['id']] = n['id'] in wrt or (not is_leaf(n['op']) and any(rg[a] for a in n['args']))
    adj = {}

    def give(a, v):
        if rg[a] and nodes[a]['op'] != 'const':
            adj.setdefault(a, []).append(v)

    def total(i, exact):
        cs = adj[i]
        t = cs[0]
        for c in cs[1:]:
            t = bin_('add', t, c, i)
        if len(cs) > 1:
            log.append(f'{lab(i)} has {len(cs)} uses: their contributions are added')
        T, X = sh(t), nodes[i]['shape']
        r = len(T)
        if len(X) <= r:
            Xp = [1] * (r - len(X)) + list(X)
            axes = [k for k in range(r) if T[k] != 1 and Xp[k] == 1]
            if not axes and r > len(X) and exact:
                axes = [0]
            for j, ax in enumerate(axes):
                s = [1 if k == ax else d for k, d in enumerate(sh(t))]
                t = put('sum', [t], X if j == len(axes) - 1 and size(s) == size(X) else s, i, axis=ax)
            if axes:
                log.append(f"{lab(i)} was broadcast: its adjoint is summed over axis {', '.join(map(str, axes))}")
        if exact and sh(t) != list(X):
            t = put('expand', [t], X, i)
        return t

    out = g['outputs'][0]
    if rg[out]:
        adj[out] = [cst(1, out)]
        log.append(f'seed: d{lab(out)} = 1, so the result is the gradient of the sum of {lab(out)}')
    for i in range(nf - 1, -1, -1):
        n = nodes[i]
        if i not in adj or is_leaf(n['op']):
            continue
        op = n['op']
        if op not in RULE:
            raise ValueError(f'grad: no rule for {op}')
        # exact: a matmul or a transpose needs dy in full; so does an elementwise op that broadcast an argument,
        # whose contribution to that argument is summed over the output's shape
        dy = total(i, op in ('matmul', 'transpose') or (op in ELT2 and any(sh(a) != n['shape'] for a in n['args'])))
        if nodes[dy].get('bwd') and nodes[dy]['op'] != 'const' and not nodes[dy].get('name') and n.get('name'):
            nodes[dy]['name'] = dname(n['name'])
        x = n['args'][0] if n['args'] else None
        z = n['args'][1] if len(n['args']) > 1 else None
        log.append(f"%{i} {op}{' ' + n['name'] if n.get('name') else ''}: {RULE[op]}")
        if op == 'add':
            give(x, dy)
            give(z, dy)
        elif op == 'sub':
            give(x, dy)
            if rg[z]:
                give(z, un('neg', dy, i))
        elif op == 'mul':
            if rg[x]:
                give(x, bin_('mul', dy, z, i))
            if rg[z]:
                give(z, bin_('mul', dy, x, i))
        elif op == 'div':
            if rg[x]:
                give(x, bin_('div', dy, z, i))
            if rg[z]:
                give(z, un('neg', bin_('div', bin_('mul', dy, i, i), z, i), i))
        elif op == 'neg':
            give(x, un('neg', dy, i))
        elif op == 'relu':
            give(x, bin_('mul', dy, un('step', i, i), i))
        elif op == 'exp':
            give(x, bin_('mul', dy, i, i))
        elif op == 'log':
            give(x, bin_('div', dy, x, i))
        elif op == 'tanh':
            give(x, bin_('mul', dy, bin_('sub', cst(1, i), bin_('mul', i, i, i), i), i))
        elif op == 'sigmoid':
            give(x, bin_('mul', dy, bin_('mul', i, bin_('sub', cst(1, i), i, i), i), i))
        elif op == 'sqrt':
            give(x, bin_('div', bin_('mul', dy, cst(0.5, i), i), i, i))
        elif op == 'gelu':
            give(x, bin_('mul', dy, un('dgelu', x, i), i))
        elif op == 'matmul':
            if rg[x]:
                give(x, mm(dy, tr(z, i), i))
            if rg[z]:
                give(z, mm(tr(x, i), dy, i))
        elif op == 'transpose':
            give(x, tr(dy, i))
        elif op == 'sum':
            give(x, dy)
        elif op == 'max':
            give(x, bin_('mul', dy, bin_('sub', cst(1, i), un('step', bin_('sub', i, x, i), i), i), i))
    grads = []
    for w in wrt:
        t = total(w, True) if w in adj else put('expand', [cst(0, w)], nodes[w]['shape'], w)
        if w not in adj:
            log.append(f'{lab(w)}: the output does not depend on it, its gradient is 0')
        if not nodes[t].get('name'):
            nodes[t]['name'] = dname(nodes[w]['name'])
        grads.append(t)
    saved = sorted({a for n in nodes if n.get('bwd') for a in n['args'] if a < nf and nodes[a]['op'] != 'const'})
    log.append(f"the backward nodes read {len(saved)} forward value{'' if len(saved) == 1 else 's'}: "
               f"{', '.join(lab(a) for a in saved) or 'none'}")
    return {'nodes': nodes, 'outputs': list(g['outputs']) + grads}, log


def _grouped(g0):
    return g0 if any('group' in n for n in g0['nodes']) else unfused(g0)


def kernels(g0):
    """For each group: its nodes, its root (the last node), the values it reads and writes."""
    g = _grouped(g0)
    U = users(g)
    N = g['nodes']
    groups = {}
    for n in N:
        if has_group(n):
            groups.setdefault(n['group'], []).append(n['id'])
    out = []
    for gid in sorted(groups):
        nodes = groups[gid]
        ink = set(nodes)
        reads = []
        for i in nodes:
            for a in N[i]['args']:
                if a not in ink and N[a]['op'] != 'const' and a not in reads:
                    reads.append(a)
        # The root is always stored: a value nobody reads (when DCE did not run) still needs a buffer.
        writes = [i for i in nodes if i in g['outputs'] or any(u not in ink for u in U[i]) or i == nodes[-1]]
        red = next((i for i in nodes if is_red(N[i]['op'])), None)
        mm = next((i for i in nodes if N[i]['op'] == 'matmul'), None)
        kind = 'matmul' if mm is not None else 'reduce' if red is not None else 'elementwise'
        out.append({'id': gid, 'nodes': nodes, 'reads': reads, 'writes': writes, 'root': nodes[-1],
                    'kind': kind, 'red': red, 'mm': mm})
    return out


FLOP_W = {'exp': 4, 'log': 4, 'tanh': 6, 'sigmoid': 6, 'gelu': 10, 'dgelu': 16, 'sqrt': 2, 'div': 1}


def cost(g0):
    """Arithmetic and memory traffic per kernel, 4 bytes per element, each read and write once."""
    g = _grouped(g0)
    ks = kernels(g)
    N = g['nodes']

    def flops_of(n):
        if n['op'] == 'matmul':
            return 2 * n['shape'][0] * n['shape'][1] * N[n['args'][0]]['shape'][1]
        if is_red(n['op']):
            return size(N[n['args'][0]]['shape'])
        if n['op'] in ('transpose', 'expand'):
            return 0
        return size(n['shape']) * FLOP_W.get(n['op'], 1)

    per = []
    for k in ks:
        flops = sum(flops_of(N[i]) for i in k['nodes'])
        byts = 4 * (sum(size(N[i]['shape']) for i in k['reads']) + sum(size(N[i]['shape']) for i in k['writes']))
        per.append({'id': k['id'], 'kind': k['kind'], 'nodes': k['nodes'], 'flops': flops, 'bytes': byts})
    inter = sum(4 * size(N[i]['shape']) for k in ks for i in k['writes'] if i not in g['outputs'])
    return {'kernels': len(per), 'flops': sum(k['flops'] for k in per), 'bytes': sum(k['bytes'] for k in per),
            'intermediate': inter, 'per': per}


def plan(g0):
    """Give every written value a buffer, reusing a buffer once its last reader has run
    (best fit among the free buffers of equal or larger size)."""
    g = _grouped(g0)
    ks = kernels(g)
    last_use = {}
    for t, k in enumerate(ks):
        for r in k['reads']:
            last_use[r] = t
    for o in g['outputs']:
        last_use[o] = math.inf
    bufs, assign, log, naive = [], {}, [], 0
    for t, k in enumerate(ks):
        for w in k['writes']:
            nb = 4 * size(g['nodes'][w]['shape'])
            naive += nb
            free = sorted([b for b in bufs if b['freeAt'] < t and b['bytes'] >= nb], key=lambda b: b['bytes'])
            if free:
                f = free[0]
                f['freeAt'] = last_use.get(w, t)
                assign[w] = f['id']
                log.append(f"{label(g, w)} reuses buffer {f['id']}")
            else:
                b = {'id': len(bufs), 'bytes': nb, 'freeAt': last_use.get(w, t)}
                bufs.append(b)
                assign[w] = b['id']
    return {'assign': assign, 'buffers': [{'id': b['id'], 'bytes': b['bytes']} for b in bufs], 'naive': naive,
            'planned': sum(b['bytes'] for b in bufs), 'log': log}


# ---------- the reference interpreter ----------
def strides(s):
    st = [1] * len(s)
    for d in range(len(s) - 2, -1, -1):
        st[d] = st[d + 1] * s[d + 1]
    return st


def bidx(s, S):
    """Strides into a tensor of shape s for a multi-index over the (larger) shape S, broadcasting."""
    st, off = strides(s), len(S) - len(s)
    return [0 if (i < off or s[i - off] == 1) else st[i - off] for i in range(len(S))]


def _gelu64(x):
    return 0.5 * x * (1 + np.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))


def _dgelu64(x):
    t = np.tanh(0.7978845608 * (x + 0.044715 * x * x * x))
    return 0.5 * (1 + t) + 0.5 * x * (1 - t * t) * 0.7978845608 * (1 + 0.134145 * x * x)


UN = {'neg': lambda x: -x, 'relu': lambda x: np.where(x > 0, x, 0.0), 'exp': np.exp, 'log': np.log, 'tanh': np.tanh,
      'sigmoid': lambda x: 1 / (1 + np.exp(-x)), 'sqrt': np.sqrt, 'gelu': _gelu64,
      'step': lambda x: np.where(x > 0, 1.0, 0.0), 'dgelu': _dgelu64}
BIN = {'add': np.add, 'sub': np.subtract, 'mul': np.multiply, 'div': np.divide}


def run(g, inputs):
    """Run the graph on float32 inputs; returns {label: flat float32 array} for the outputs."""
    val = []
    N = g['nodes']
    with np.errstate(all='ignore'):
        for n in N:
            S = n['shape']
            if n['op'] in ('input', 'param'):
                t = inputs.get(n['name'])
                if t is None or len(t) != size(S):
                    raise ValueError(f"input {n['name']} needs {size(S)} numbers")
                val.append(np.asarray(t, dtype=np.float32).reshape(S))
                continue
            if n['op'] == 'const':
                val.append(np.array(n['value'], dtype=np.float32))
                continue
            A = [val[a] for a in n['args']]
            if n['op'] in UN:
                out = UN[n['op']](A[0].astype(np.float64))
            elif n['op'] in BIN:
                out = BIN[n['op']](A[0].astype(np.float64), A[1].astype(np.float64))
                out = np.broadcast_to(out, S)
            elif n['op'] == 'matmul':
                a, b = A
                acc = np.zeros(S, dtype=np.float32)
                for k in range(a.shape[1]):
                    acc = acc + a[:, k:k + 1] * b[k:k + 1, :]
                out = acc
            elif n['op'] == 'transpose':
                out = A[0].T
            elif n['op'] == 'expand':
                out = np.broadcast_to(A[0], S)
            elif is_red(n['op']) or n['op'] == 'softmax':
                s, ax = N[n['args'][0]]['shape'], n['axis']
                pre, L, post = size(s[:ax]), s[ax], size(s[ax + 1:])
                a = A[0].astype(np.float64).reshape(pre, L, post)
                m = np.full((pre, post), -np.inf)
                z = np.zeros((pre, post))
                for l in range(L):
                    x = a[:, l, :]
                    m = np.where(x > m, x, m)
                    z = z + x
                if n['op'] == 'softmax':
                    e = np.zeros((pre, post))
                    for l in range(L):
                        e = e + np.exp(a[:, l, :] - m)
                    out = np.exp(a - m[:, None, :]) / e[:, None, :]
                else:
                    out = m if n['op'] == 'max' else z if n['op'] == 'sum' else z / L
            else:
                raise ValueError(f"run: unknown op {n['op']}")
            val.append(np.ascontiguousarray(np.asarray(out).astype(np.float32).reshape(S)))
    return {label(g, o): val[o].reshape(-1) for o in g['outputs']}


def sample(g, seed=1):
    """Deterministic test data: the linear congruential generator of toyc.js, values in [-1, 1)."""
    s = seed & 0xFFFFFFFF
    out = {}
    for n in g['nodes']:
        if n['op'] in ('input', 'param'):
            m = size(n['shape'])
            v = np.empty(m, dtype=np.float64)
            for i in range(m):
                s = (s * 1664525 + 1013904223) & 0xFFFFFFFF
                v[i] = s / 2 ** 31 - 1
            out[n['name']] = v.astype(np.float32)
    return out


def max_diff(a, b):
    m = 0.0
    for k in a:
        d = np.abs(a[k].astype(np.float64) - b[k].astype(np.float64))
        if d.size:
            m = max(m, float(np.nanmax(d)) if not np.isnan(d).all() else math.nan)
    return m


# ---------- code generation (C) ----------
CFN = {'exp': 'expf', 'log': 'logf', 'tanh': 'tanhf', 'sqrt': 'sqrtf'}


def scalar(g, k, i, at):
    n = g['nodes'][i]
    if n['op'] == 'const':
        return fmt_f(n['value']) + 'f'
    if i not in k['nodes'] or (is_red(n['op']) and i != k['red']):
        return at(i)
    if n['op'] == 'matmul' or is_red(n['op']):
        return 'acc'
    A = [scalar(g, k, a, at) for a in n['args']]
    op = n['op']
    if op in ('add', 'sub', 'mul', 'div'):
        return f"({A[0]} {dict(add='+', sub='-', mul='*', div='/')[op]} {A[1]})"
    if op == 'neg':
        return f'(-{A[0]})'
    if op == 'relu':
        return f'fmaxf({A[0]}, 0.0f)'
    if op == 'sigmoid':
        return f'(1.0f / (1.0f + expf(-{A[0]})))'
    if op == 'gelu':
        return f'(0.5f * {A[0]} * (1.0f + tanhf(0.7978846f * ({A[0]} + 0.044715f * {A[0]} * {A[0]} * {A[0]}))))'
    if op == 'transpose':
        return at(i)
    if op == 'expand':
        return A[0]
    if op == 'step':
        return f'({A[0]} > 0.0f ? 1.0f : 0.0f)'
    if op == 'dgelu':
        x = A[0]
        t = f'tanhf(0.7978846f * ({x} + 0.044715f * {x} * {x} * {x}))'
        return f'(0.5f * (1.0f + {t}) + 0.5f * {x} * (1.0f - {t} * {t}) * 0.7978846f * (1.0f + 0.134145f * {x} * {x}))'
    return f'{CFN.get(op, "undefined")}({A[0]})'


def emit_kernel(g, k):
    """One kernel as a C loop nest, written as toyc.js writes it."""
    def nd(i):
        return g['nodes'][i]

    def buf(i):
        return f'_{i}'

    def load_at(i, S, idx, flat=None):
        s = nd(i)['shape']
        if not s or size(s) == 1:
            return f'{buf(i)}[0]'
        if flat and len(s) == len(S) and s == S:
            return f'{buf(i)}[{flat}]'
        bs = bidx(s, S)
        terms = [(v if bs[d] == 1 else f'{v} * {bs[d]}') for d, v in enumerate(idx) if bs[d]]
        return f"{buf(i)}[{' + '.join(terms) or 0}]"

    def split(S, flat):
        st = strides(S)
        out = []
        for i, d in enumerate(S):
            if i == len(S) - 1:
                out.append(flat if len(S) == 1 else f'{flat} % {d}')
            elif i == 0:
                out.append(flat if st[0] == 1 else f'({flat} / {st[0]})')
            else:
                out.append(f'(({flat} / {st[i]}) % {d})')
        return out

    root = nd(k['root'])
    if k['kind'] == 'elementwise':
        S = root['shape']
        Nn = size(S)

        def at(i):
            if nd(i)['op'] == 'transpose':
                r, c = nd(nd(i)['args'][0])['shape']
                return f"{buf(nd(i)['args'][0])}[(i % {r}) * {c} + (i / {r})]"
            return load_at(i, S, split(S, 'i'), 'i')

        lines = [f'for (int i = 0; i < {Nn}; i++) {{']
        for i in k['nodes']:
            if i in k['writes'] or i == k['root']:
                lines.append(f'  {buf(i)}[i] = {scalar(g, k, i, at)};')
        lines.append('}')
        return lines
    if k['kind'] == 'matmul':
        m = nd(k['mm'])
        M, Nn = m['shape']
        K = nd(m['args'][0])['shape'][1]
        A, B = m['args']

        def at(i):
            return load_at(i, [M, Nn], ['i', 'j'])

        ep = [i for i in k['nodes'] if i != k['mm']]
        outs = [i for i in k['nodes'] if i in k['writes'] or i == k['root']]
        body = [f'for (int i = 0; i < {M}; i++)', f'  for (int j = 0; j < {Nn}; j++) {{', '    float acc = 0;',
                f'    for (int k = 0; k < {K}; k++) acc += {buf(A)}[i * {K} + k] * {buf(B)}[k * {Nn} + j];']
        for i in outs:
            body.append(f"    {buf(i)}[i * {Nn} + j] = {'acc' if i == k['mm'] else scalar(g, k, i, at)};")
        if ep:
            body.insert(4, f"    // epilogue: {', '.join(nd(i)['op'] for i in ep)} on acc, still in a register")
        body.append('  }')
        return body
    r = nd(k['red'])
    src = r['args'][0]
    s = nd(src)['shape']
    ax = r['axis']
    st = strides(s)
    L = s[ax]
    outer = size(s) // L
    init = '-INFINITY' if r['op'] == 'max' else '0'
    elem = f'o * {L} + l' if st[ax] == 1 else f'(o / {st[ax]}) * {st[ax] * L} + o % {st[ax]} + l * {st[ax]}'

    def at(i):
        if size(nd(i)['shape']) == size(s):
            return f'{buf(i)}[e]'
        return load_at(i, s, split(s, 'e'), 'e')

    pro = scalar(g, k, src, at)
    comb = f'acc = fmaxf(acc, {pro});' if r['op'] == 'max' else f'acc += {pro};'
    lines = [f'for (int o = 0; o < {outer}; o++) {{', f'  float acc = {init};', f'  for (int l = 0; l < {L}; l++) {{',
             f'    int e = {elem};', f'    {comb}', '  }']
    for i in k['nodes']:
        if i in k['writes'] and i != k['red']:
            lines.insert(len(lines) - 2, f'    {buf(i)}[e] = {scalar(g, k, i, at)};')
    lines.append(f"  {buf(k['red'])}[o] = acc{f' / {L}' if r['op'] == 'mean' else ''};")
    lines.append('}')
    return lines


def prepare(g0):
    g = g0
    if any(n['op'] in ('softmax', 'mean') for n in g['nodes']):
        g = decompose(g)[0]
    if not any(has_group(n) for n in g['nodes']):
        g = unfused(g)
    return g


def c_signature(g0):
    """The arguments of the emitted model(): inputs and params, outputs, intermediate buffers."""
    g = prepare(g0)
    ks = kernels(g)
    ins = [n for n in g['nodes'] if n['op'] in ('input', 'param')]
    tmp = [w for k in ks for w in k['writes'] if w not in g['outputs']]
    return g, ins, tmp


def codegen_c(g0):
    g, ins, tmp = c_signature(g0)
    ks = kernels(g)
    out = ['#include <math.h>', '', f"// generated by toyc: {len(ks)} kernel{'' if len(ks) == 1 else 's'}"]
    params = ([f"const float *restrict _{n['id']} /* {n['name']} */" for n in ins]
              + [f'float *restrict _{o} /* {label(g, o)} */' for o in g['outputs']]
              + [f'float *restrict _{t}' for t in tmp])
    out.append(f"void model({(',' + chr(10) + '           ').join(params)}) {{")
    for t, k in enumerate(ks):
        out.append(f"  // kernel {t + 1}: {' → '.join(g['nodes'][i]['op'] for i in k['nodes'])}")
        out += ['  ' + ln for ln in emit_kernel(g, k)]
    out.append('}')
    return '\n'.join(out)


# ---------- text form ----------
def to_text(g, groups=False, leaves=False):
    U = users(g)
    lines = []
    for n in g['nodes']:
        if not (leaves or n['op'] != 'const' or U[n['id']]):
            continue
        lhs, sh = f"%{n['id']}", f"[{', '.join(map(str, n['shape']))}]"
        kk = f"   // kernel {n['group'] + 1}" if has_group(n) and groups else ''
        if n['op'] in ('input', 'param'):
            lines.append(f"{lhs} = {n['op']} {n['name']} : {sh}")
        elif n['op'] == 'const':
            lines.append(f"{lhs} = const {fmt_f(n['value'])}")
        else:
            ax = f", axis={js_str(n['axis'])}" if n.get('axis') is not None else ''
            nm = f"   # {n['name']}" if n.get('name') else ''
            lines.append(f"{lhs} = {n['op']} {', '.join('%' + str(a) for a in n['args'])}{ax} : {sh}{nm}{kk}")
    return '\n'.join(lines)


# the default pipeline, in the order the chapters introduce it
PIPE = [('fold', fold), ('simplify', simplify), ('cse', cse), ('dce', dce), ('decompose', decompose), ('fuse', fuse)]


def pipeline(g, on=None, fuse_opt=None):
    on = on or {}
    stages = [{'name': 'source', 'g': g, 'log': []}]
    for name, f in PIPE:
        if on.get(name) is False:
            continue
        g2, log = f(stages[-1]['g'], fuse_opt or {}) if name == 'fuse' else f(stages[-1]['g'])
        stages.append({'name': name, 'g': g2, 'log': log})
    return stages


if __name__ == '__main__':
    import sys
    src = open(sys.argv[1]).read() if len(sys.argv) > 1 else sys.stdin.read()
    for st in pipeline(compile(src)):
        print(f"== {st['name']}")
        for line in st['log']:
            print('  ' + line)
        print(to_text(st['g'], groups=True))
    print(codegen_c(pipeline(compile(src))[-1]['g']))
