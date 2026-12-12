// Run site-src/js/toyc.js under node and print what parity.py compares, as JSON.
//   node run_js.js program.toy      pipeline stages, logs, kernels, cost, plan, C, outputs
//   node run_js.js --error program  the parse error message (or null)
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

const src = fs.readFileSync(arg, 'utf8');
const g0 = TC.compile(src);
const stages = TC.pipeline(g0);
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
