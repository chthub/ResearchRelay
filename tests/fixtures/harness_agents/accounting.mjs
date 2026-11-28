// Actual accounting.ts + harness wrapper, with fake ExtensionAPI/provider streams.
import assert from 'node:assert/strict';
import {createRequire} from 'node:module';
const [root, modules] = process.argv.slice(2);
const require = createRequire(modules + '/jiti/package.json');
const {createJiti} = require('jiti');
const jiti = createJiti(import.meta.url, {moduleCache:false, alias:{
  '@earendil-works/pi-ai': modules + '/@earendil-works/pi-ai/dist/index.js',
}});
const {installControl, RESEARCH_AGENT_PREAMBLE} = await jiti.import(root + '/pi-extensions/harness-accounting/index.ts');
const ai = await jiti.import(modules + '/@earendil-works/pi-ai/dist/index.js');
const entries = [], commands = new Map(), hooks = new Map();
let provider, attempts = 0;
const pi = {
  on(name, fn) { hooks.set(name, fn); },
  registerProvider(name, definition) { provider = definition; },
  registerCommand(name, definition) { commands.set(name, definition); },
  appendEntry(customType, data) { entries.push({customType, data}); },
};
let budget = {max_calls:2, deadline_ms:Date.now()+60000};
const model = {provider:'openai-codex',id:'gpt-6.1-sol',api:'openai-codex-responses',
  name:'fake',reasoning:true,input:['text'],contextWindow:10000,maxTokens:1000,
  cost:{input:1,output:5,cacheRead:0.05,cacheWrite:1.25,
    tiers:[{inputTokensAbove:272000,input:2,output:7.5,cacheRead:0.1,cacheWrite:2.5}]}};
const delegate = () => {
  attempts++;
  const stream = ai.createAssistantMessageEventStream();
  const message = {role:'assistant', content:[], provider:model.provider,model:model.id,
    api:model.api,timestamp:Date.now(), stopReason:attempts===1?'error':'stop',
    errorMessage:attempts===1?'fake failure':undefined,
    usage:{input:0,output:0,cacheRead:0,cacheWrite:0,totalTokens:0,
      cost:{input:0,output:0,cacheRead:0,cacheWrite:0,total:0}}};
  Object.assign(message.usage, {input:attempts===3 ? 272001 : 10,output:5,cacheRead:20,
    cacheWrite:30,reasoning:2,totalTokens:attempts===3 ? 272056 : 65});
  ai.calculateCost(model,message.usage);
  if (attempts===1) stream.push({type:'error',reason:'error',error:message});
  else stream.push({type:'done',reason:'stop',message});
  stream.end();
  return stream;
};
installControl(pi, delegate);
const config = {instance_id:'planner_one',provider:model.provider,model:model.id};
const update = () => commands.get('__harness_ready').handler(JSON.stringify({config, budget}));
await update();
assert.equal(attempts,0);
const messages = [
  {role:'system',content:'',sections:{preamble:'old',tools:'tool summary',rules:'tool rules\n- You can inspect PI_* environment variables for current model and session details.\n- Keep every other rule.',
    docs:'Pi documentation',addendum:'role instructions',project_context:'task context',skills:'skills',cwd:'/work'},
    toolsAdded:[{name:'probe'}],timestamp:1},
  {role:'user',content:'assignment',timestamp:2},
  {role:'system',content:'',sections:{docs:'patched docs',rules:'new rules',extra:'extra'},
    toolsRemoved:['probe'],timestamp:3},
];
const projected = await hooks.get('context_with_system')({messages});
assert.equal(projected.messages[0].sections.preamble, RESEARCH_AGENT_PREAMBLE);
for (let i=0; i<messages.length; ++i) {
  const expected = structuredClone(messages[i]);
  if (expected.sections) {
    delete expected.sections.docs;
    if (expected.sections.preamble) expected.sections.preamble = RESEARCH_AGENT_PREAMBLE;
    if (expected.sections.rules) expected.sections.rules = expected.sections.rules
      .replace('- You can inspect PI_* environment variables for current model and session details.\n', '');
  }
  assert.deepEqual(projected.messages[i], expected);
}
assert.equal(messages[0].sections.preamble,'old');
assert.equal(messages[0].sections.docs,'Pi documentation');
assert(messages[0].sections.rules.includes('You can inspect PI_*'));
assert.deepEqual((await hooks.get('context_with_system')({messages})), projected);
assert.deepEqual((await hooks.get('context_with_system')(projected)), projected);
async function call() {
  const stream = provider.streamSimple(model,{messages:[]},{});
  for await (const event of stream) {}
  await stream.result();
}
await call(); // failed provider attempt still spends one
await call();
assert.throws(()=>provider.streamSimple(model,{messages:[]},{}), /budget/);
assert.equal(attempts,2); // denied before accounting/delegate
assert.equal(entries.filter(e=>e.customType==='research_model_call'&&e.data.phase==='start').length,2);
budget = {...budget,max_calls:3}; // same planner gets only ONE additional attempt
await update();
hooks.get('session_before_compact')({});
await call();
const completions = entries.filter(e => e.customType === 'research_model_call' && e.data.phase === 'end');
assert.equal(completions.length, 3);
assert.equal(completions[0].data.usage.input, 10);
assert.equal(completions[2].data.kind, 'compaction');
assert.equal(completions[2].data.cost.input, 272001 * 2 / 1e6);
assert(Math.abs(completions[2].data.cost.output - 5 * 7.5 / 1e6) < 1e-15);
assert(completions.every(e => e.data.provider === model.provider && e.data.model === model.id));
assert(completions.every(e => e.data.price_source === 'runtime_snapshot'));
assert.deepEqual(completions[2].data.prices, model.cost);
assert.throws(()=>provider.streamSimple(model,{messages:[]},{}), /budget/);
assert.equal(attempts,3);
budget = {max_calls:10,deadline_ms:Date.now()-1};
await update();
assert.throws(()=>provider.streamSimple(model,{messages:[]},{}), /deadline/);
assert.equal(attempts,3);
assert.throws(()=>provider.streamSimple({...model,id:'unapproved'}, {messages:[]},{}), /Unapproved/);
const failed = entries.filter(e=>e.customType==='research_model_call'&&e.data.outcome==='failed').length;
console.log(JSON.stringify({provider_attempts:attempts,failed_attempts:failed,real_models:0}));
