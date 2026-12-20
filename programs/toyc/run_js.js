// Run site-src/js/toyc.js under node and print what parity.py compares, as JSON.
//   node run_js.js program.toy      pipeline stages, logs, kernels, cost, plan, C, outputs
//   node run_js.js --error program  the parse error message (or null)
//   node run_js.js --grad program   the same as the first form for TC.grad of the program (the joint graph);
//                                   its first stage is named grad and carries grad's log
const fs = require('fs');
const path = require('path');
global.window = {};
require(path.join(__dirname, '..', '..', 'site-src', 'js', 'toyc.js'));
const TC = global.window.TC;

const arg = process.argv[2];
if (arg === '--error') {
  const src = fs.readFileSync(process.argv[3], 'utf8');
  let err = null;
  try { TC.compile(src); } catch (e) { err = {message: e.message, line: e.line ?? null, parse: e instanceof TC.ParseError}; }
  process.stdout.write(JSON.stringify({error: err}));
  process.exit(0);
}

const isGrad = arg === '--grad';
const src = fs.readFileSync(isGrad ? process.argv[3] : arg, 'utf8');
let gr = null;
if (isGrad) {
  // an operation without a grad rule (one added before its rule is written) is reported, not a crash;
  // parity.py skips that program only when its Python twin reports the same
  try { gr = TC.grad(TC.compile(src)); }
  catch (e) { if (/^grad: no rule for \w+$/.test(e.message)) { process.stdout.write(JSON.stringify({grad_error: e.message})); process.exit(0); } throw e; }
}
const g0 = isGrad ? gr.g : TC.compile(src);
const stages = TC.pipeline(g0);
if (isGrad) Object.assign(stages[0], {name: 'grad', log: gr.log});
const inputs = TC.sample(g0, 1);
const arr = a => Array.from(a);
const runAll = g => Object.fromEntries(Object.entries(TC.run(g, inputs)).map(([k, v]) => [k, arr(v)]));
const last = stages[stages.length - 1].g;
const dec = stages.find(s => s.name === 'decompose').g;
const out = {
  stages: stages.map(s => ({name: s.name, text: TC.toText(s.g, {groups: true}), log: s.log, nodes: s.g.nodes.length})),
  kernels_unfused: TC.kernels(dec).length,
  kernels_fused: TC.kernels(last).length,
  cost_unfused: TC.cost(dec),
  cost_fused: TC.cost(last),
  plan_fused: (({assign, buffers, naive, planned, log}) => ({assign, buffers, naive, planned, log}))(TC.plan(last)),
  c: TC.codegenC(last),
  inputs: Object.fromEntries(Object.entries(inputs).map(([k, v]) => [k, arr(v)])),
  run_source: runAll(g0),
  run_fused: runAll(last),
  // the JS code the page runs: compileJS of the fused graph on the same inputs
  run_compiled: (() => {
    try { return Object.fromEntries(Object.entries(TC.compileJS(last).fn(...g0.nodes.filter(n => n.op === 'input' || n.op === 'param').map(n => inputs[n.name]))).map(([k, v]) => [k, arr(v)])); }
    catch (e) { return {__error: `${e.name}: ${e.message}`}; }
  })(),
};
process.stdout.write(JSON.stringify(out));
