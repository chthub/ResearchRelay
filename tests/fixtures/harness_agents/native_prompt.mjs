// Pi 1.7.0 native SDK prompt preparation/projection only: never agent.prompt/model IO.
import assert from 'node:assert/strict';
import {createRequire} from 'node:module';
import {mkdirSync, readFileSync, writeFileSync} from 'node:fs';
import {join} from 'node:path';
import {pathToFileURL} from 'node:url';
import {Type} from 'typebox';
const [root, modules, output] = process.argv.slice(2);
let modelCalls = 0, networkCalls = 0;
globalThis.fetch = () => { ++networkCalls; throw Error('Network forbidden in native prompt probe'); };
const piVersion = JSON.parse(readFileSync(join(modules, '@earendil-works/pi-coding-agent/package.json'),'utf8')).version;
const api = await import(pathToFileURL(join(modules, '@earendil-works/pi-coding-agent/dist/index.js')));
const ai = await import(pathToFileURL(join(modules, '@earendil-works/pi-ai/dist/index.js')));
const {createJiti} = createRequire(join(modules, 'jiti/package.json'))('jiti');
const jiti = createJiti(import.meta.url, {moduleCache:false, alias:{
  '@earendil-works/pi-ai': join(modules, '@earendil-works/pi-ai/dist/index.js'),
}});
const {installControl, RESEARCH_AGENT_PREAMBLE} = await jiti.import(join(root, 'pi-extensions/harness-bridge/index.ts'));
mkdirSync(output, {recursive:true});
const cwd = join(output, 'workspace'), agentDir = join(output, 'pi-home');
mkdirSync(cwd, {recursive:true}); mkdirSync(agentDir, {recursive:true});
writeFileSync(join(cwd,'SKILL.md'),'---\nname: offline-skill\ndescription: Offline skill preservation check.\n---\nOffline inspection only.\n');
writeFileSync(join(agentDir, 'auth.json'), '{}');
writeFileSync(join(agentDir, 'models.json'), '{}');
const settingsManager = api.SettingsManager.inMemory({cacheWarming:'off',compaction:{enabled:false}});
const model = {provider:'openai-codex', id:'native-no-model', api:'openai-codex-responses',
  name:'offline probe', reasoning:false, input:['text'], contextWindow:10000,maxTokens:1000,
  cost:{input:0,output:0,cacheRead:0,cacheWrite:0}};
let extensionAPI;
const loader = new api.DefaultResourceLoader({cwd, agentDir, settingsManager,
  noExtensions:true, noSkills:true, noContextFiles:true, noPromptTemplates:true, noThemes:true,
  extensionFactories:[pi => {
    extensionAPI = pi;
    installControl(pi, () => { ++modelCalls; throw Error('Model forbidden in native prompt probe'); });
    pi.registerTool({name:'prompt_probe', label:'Prompt probe',description:'Never executed.',
      promptSnippet:'Native extension summary survives the harness projection.',
      promptGuidelines:['Use prompt_probe only in this offline prompt inspection.'],
      parameters:Type.Object({}), async execute() { throw Error('Not executed'); }});
  }],
  appendSystemPrompt:[readFileSync(join(root,'config/harness-roles/common.md'),'utf8')+'\n\n'+
    readFileSync(join(root,'config/harness-roles/worker.md'),'utf8')],
  skillsOverride:() => ({skills:[{name:'offline-skill',description:'Offline skill preservation check.',
    filePath:join(cwd,'SKILL.md'),baseDir:cwd,source:'explicit',disableModelInvocation:false}],diagnostics:[]}),
});
await loader.reload();
assert.deepEqual(loader.getExtensions().errors, []);
const {session} = await api.createAgentSession({cwd,agentDir,settingsManager,resourceLoader:loader,
  model,tools:['read','write','edit','bash','prompt_probe','ask_planner','respond','late_probe'],
  sessionManager:api.SessionManager.inMemory(cwd)});
await session.bindExtensions({});
// Slash commands are consumed before model dispatch. This is the actual host-control handler.
await session.prompt('/__harness_ready '+JSON.stringify({
  config:{instance_id:'offline_worker',role:'worker',provider:model.provider,model:model.id,tools:['ask_planner','respond']},
  budget:{max_calls:0,deadline_ms:0},
}));
assert(session.getActiveToolNames().includes('ask_planner'));
assert(session.getActiveToolNames().includes('respond'));
// _prepareRun is deliberately used instead of prompt(): it renders the real prompt and
// applies before_agent_start/loadout, but does not enter the agent loop or provider.
const messages = [...session.agent.state.messages,
  ...await session._prepareRun({messageType:'user',prompt:'Inspect offline only.'})];
// The agent loop normally appends these declarations. Use its native helpers without
// entering the loop, so the probe also checks the exact current tool schemas.
const declareTools = messages => messages.push({role:'system',content:'',timestamp:Date.now(),
  ...ai.getToolStateChanges(ai.getCurrentTools(messages),session.agent.state.tools.map(ai.toToolDeclaration))});
declareTools(messages);
const before = ai.getCurrentSystemMessage(messages);
assert(before?.sections?.docs && before.sections.preamble);
const projected = await session.agent.transformContext(messages, new AbortController().signal);
const after = ai.getCurrentSystemMessage(projected);
assert.equal(after.sections.preamble, RESEARCH_AGENT_PREAMBLE);
assert.equal(after.sections.docs, undefined);
const expected = {...before.sections, preamble:RESEARCH_AGENT_PREAMBLE};
delete expected.docs;
const privateRule = '- You can inspect PI_* environment variables for current model and session details.';
assert(before.sections.rules.includes(privateRule));
expected.rules = before.sections.rules.split('\n').filter(line => line !== privateRule).join('\n');
assert.deepEqual(after.sections, expected);
assert(!after.sections.rules.includes('You can inspect PI_*'));
// Same native request and already projected requests must produce identical bytes.
for (let i = 0; i < 3; ++i) {
  const repeat = await session.agent.transformContext(messages, new AbortController().signal);
  assert.equal(ai.getCurrentSystemMessage(repeat).sections.rules, after.sections.rules);
}
const twice = await session.agent.transformContext(projected, new AbortController().signal);
assert.equal(ai.getCurrentSystemMessage(twice).sections.rules, after.sections.rules);
writeFileSync(join(output, 'rules.txt'), after.sections.rules + '\n');
assert.deepEqual(after.toolsAdded, before.toolsAdded);
assert(after.sections.tools.includes('prompt_probe: Native extension summary'));
assert(after.sections.rules.includes('Use prompt_probe only'));
assert(after.sections.skills.includes('offline-skill'));
assert(!after.sections.addendum.includes('/materials/host/request.jsonl'));
assert(!after.sections.addendum.includes('request.response_path'));
writeFileSync(join(output,'before.txt'), ai.getSystemMessageText(before)+'\n');
writeFileSync(join(output,'after.txt'), ai.getSystemMessageText(after)+'\n');
// A runtime tool change must retain newly generated summaries/rules and declarations too.
extensionAPI.registerTool({name:'late_probe',label:'Late probe',description:'Never executed.',
  promptSnippet:'Late native tool summary.',promptGuidelines:['Keep late_probe guidance.'],
  parameters:Type.Object({}),async execute(){throw Error('Not executed');}});
session.agent.state.messages = messages;
const updates = await session._prepareRun({messageType:'user',prompt:'Inspect updated tools only.'});
const updatedMessages = [...messages,...updates];
declareTools(updatedMessages);
const changed = await session.agent.transformContext(updatedMessages,new AbortController().signal);
const current = ai.getCurrentSystemMessage(changed);
assert(current.sections.tools.includes('late_probe: Late native tool summary.'));
assert(current.sections.rules.includes('Keep late_probe guidance.'));
const unprojectedCurrent = ai.getCurrentSystemMessage(updatedMessages);
assert.equal(current.sections.rules, unprojectedCurrent.sections.rules.split('\n')
  .filter(line => line !== privateRule).join('\n'));
assert(!current.sections.rules.includes('You can inspect PI_*'));
assert.equal(current.sections.docs, undefined);
assert.equal(current.sections.preamble, RESEARCH_AGENT_PREAMBLE);
assert(current.toolsAdded.some(tool=>tool.name==='late_probe'));
// Commands and private payload are not conversation messages.
assert(!JSON.stringify(session.messages).includes('max_calls'));
assert.equal(modelCalls,0); assert.equal(networkCalls,0);
session.dispose();
console.log(JSON.stringify({pi_version:piVersion,model_calls:modelCalls,network_calls:networkCalls,
  tools_preserved:true,rules_preserved:true,other_sections_preserved:true,dynamic_tools_preserved:true,
  private_payload_in_context:false,private_environment_rule_removed:true,rules_byte_stable:true}));
