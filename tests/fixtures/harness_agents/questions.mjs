// Small direct checks + real Pi RPC, no fake CLI, credentials, provider or model calls.
import assert from 'node:assert/strict';
import {mkdtemp, rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {dirname, resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {createJiti} from 'jiti';
import {RpcClient} from '@earendil-works/pi-coding-agent';

const here = dirname(fileURLToPath(import.meta.url));
const root = resolve(here, '../../..');
const modules = resolve(root, 'node_modules');
const jiti = createJiti(import.meta.url, {moduleCache:false, alias:{
  '@earendil-works/pi-ai': modules + '/@earendil-works/pi-ai/dist/index.js',
}});
const {installQuestions} = await jiti.import(root + '/pi-extensions/harness-accounting/questions.ts');

function worker(role = 'worker') {
  const tools = new Map(), commands = new Map(), hooks = new Map(), entries = [];
  installQuestions({
    registerTool(tool) { tools.set(tool.name, tool); },
    registerCommand(name, command) { commands.set(name, command); },
    on(name, handler) { hooks.set(name, handler); },
    appendEntry(customType, data) { entries.push({customType, data}); },
  }, {instance_id:'worker_7',role});
  return {tools, commands, hooks, entries};
}
const planner = worker('planner');
assert.equal(planner.tools.size + planner.commands.size + planner.hooks.size, 0);
const {tools, commands, hooks, entries} = worker();
const tool = tools.get('ask_planner');
assert.equal(tool.exposure, 'direct');
assert.deepEqual(Object.keys(tool.parameters.properties), ['question']);
const answer = value => commands.get('__harness_answer').handler(JSON.stringify(value));
const first = tool.execute('call-a', {question:'Which public input?'});
assert.deepEqual(entries[0], {customType:'harness_question',data:{
  instance_id:'worker_7',call_id:'call-a',question:'Which public input?',
}});
await assert.rejects(tool.execute('call-b', {question:'Duplicate?'}), /pending question/);
await assert.rejects(answer({call_id:'wrong-call',answer:'Do not deliver this.'}), /matches call_id/);
const text = 'For experiment A / worker_7:\nUse the public input.\u2028Keep the assigned design.';
await answer({call_id:'call-a',answer:text});
assert.deepEqual((await first).content, [{type:'text',text}]);

const controller = new AbortController();
const cancelled = tool.execute('cancel-call', {question:'Cancel me'}, controller.signal);
const cancellation = assert.rejects(cancelled, /cancelled/);
controller.abort();
await cancellation;
const shutdown = tool.execute('shutdown-call', {question:'Shutdown'});
const stopped = assert.rejects(shutdown, /session shutdown/);
hooks.get('session_shutdown')();
await stopped;
hooks.get('session_shutdown')(); // Cleanup is idempotent.

const directory = await mkdtemp(resolve(tmpdir(), 'harness-question-native-'));
const client = new RpcClient({
  cliPath: modules + '/@earendil-works/pi-coding-agent/dist/bundle/cli.js',
  cwd: directory,
  env: {
    ...Object.fromEntries(Object.keys(process.env).map(key => [key, ''])),
    PATH:process.env.PATH, HOME:directory, PI_CODING_AGENT_DIR:directory,
    PI_OFFLINE:'1', PI_TELEMETRY:'0',
  },
  args:['--no-session','--offline','--no-extensions','--no-mcp','--no-skills',
    '--no-prompt-templates','--no-themes','--no-context-files','--no-builtin-tools',
    '-e',resolve(here, 'questions_native.ts')],
});
const events = [], order = [];
let gotQuestion;
const question = new Promise(resolve => { gotQuestion = resolve; });
client.onEvent(event => {
  events.push(event);
  if (event.type === 'entry_appended' && event.entry.customType === 'harness_question') {
    order.push({event:'harness_question',call_id:event.entry.data.call_id});
    gotQuestion(event.entry.data);
  }
  if (event.type === 'entry_appended' && event.entry.customType === 'harness_probe_result')
    order.push({event:'tool_execute_returned',call_id:event.entry.data.call_id});
});
let timer;
try {
  await Promise.race([
    (async () => {
      await client.start();
      const available = await client.getCommands();
      assert(available.some(command => command.name === '__harness_answer'));
      const call_id = 'native-tool-call-42';
      let returned = false;
      const pending = client.prompt('/__probe_ask ' + JSON.stringify({
        call_id,question:'Which input belongs to experiment A?',
      })).then(result => { returned = true; return result; });
      pending.catch(() => {}); // Preserve the original assertion error if cleanup stops the child.
      assert.deepEqual(await question, {
        instance_id:'native_worker_1',call_id,question:'Which input belongs to experiment A?',
      });
      assert.equal(returned, false);
      assert(!events.some(event => event.entry?.customType === 'harness_probe_result'));
      order.push({event:'answer_sent',call_id});
      assert.equal((await client.prompt('/__harness_answer ' + JSON.stringify({
        call_id,answer:text,
      }))), 'handled');
      assert.equal(await pending, 'handled');
      const {entries: nativeEntries} = await client.getEntries();
      const ready = nativeEntries.find(entry => entry.customType === 'harness_probe_ready').data;
      assert.equal(ready.max_calls, 0);
      assert(ready.active_tools.includes('ask_planner'));
      const returnedTool = events.find(event => event.entry?.customType === 'harness_probe_result');
      assert.deepEqual(returnedTool.entry.data, {
        call_id,result:{content:[{type:'text',text}]},
      });
      assert(!events.some(event => event.type === 'agent_start' ||
        ['research_model_call','harness_budget_exhausted'].includes(event.entry?.customType)));
      assert.deepEqual(order, [
        {event:'harness_question',call_id},
        {event:'answer_sent',call_id},
        {event:'tool_execute_returned',call_id},
      ]);
      console.log(JSON.stringify({
        native_rpc:true,call_id,order,answer_returned_to_original_tool:true,
        provider_budget:0,real_models:0,direct_checks:['worker-only','duplicate','call-id','abort','shutdown'],
      }));
    })(),
    new Promise((_, reject) => {
      timer = setTimeout(() => reject(Error('Native question probe timed out')), 10000);
    }),
  ]);
} finally {
  clearTimeout(timer);
  await client.stop();
  await rm(directory, {recursive:true,force:true});
}
