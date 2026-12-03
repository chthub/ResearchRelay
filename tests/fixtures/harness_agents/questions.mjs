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
const {hostChannel} = await jiti.import(root + '/pi-extensions/harness-bridge/host.ts');
const commands = new Map(), hooks = new Map(), entries = [];
const call = hostChannel({
  registerCommand(name, command) { commands.set(name, command); },
  on(name, handler) { hooks.set(name, handler); },
  appendEntry(customType, data) { entries.push({customType, data}); },
}, 'worker_7');
const reply = value => commands.get('__harness_tool_reply').handler(JSON.stringify(value));
const first = call('ask_planner', 'call-a', {question:'Which public input?'});
const second = call('run_gpu', 'call-b', {script:'check.py'});
assert.deepEqual(entries[0], {customType:'harness_tool_request',data:{
  instance_id:'worker_7',call_id:'call-a',name:'ask_planner',args:{question:'Which public input?'},
}});
await reply({call_id:'call-b',result:{job_id:'job-b'}});
assert.deepEqual(await second, {job_id:'job-b'});
const text = 'For experiment A / worker_7:\nUse the public input.\u2028Keep the assigned design.';
await reply({call_id:'call-a',result:{answer:text}});
assert.deepEqual(await first, {answer:text});

const controller = new AbortController();
const cancelled = call('respond', 'cancel-call', {}, controller.signal);
const cancellation = assert.rejects(cancelled, /cancelled/);
controller.abort();
await cancellation;
const shutdown = call('respond', 'shutdown-call', {});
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
    PI_OFFLINE:'1',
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
  if (event.type === 'entry_appended' && event.entry.customType === 'harness_tool_request') {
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
      assert(available.some(command => command.name === '__harness_tool_reply'));
      const call_id = 'native-tool-call-42';
      let returned = false;
      const pending = client.prompt('/__probe_ask ' + JSON.stringify({
        call_id,question:'Which input belongs to experiment A?',
      })).then(result => { returned = true; return result; });
      pending.catch(() => {}); // Preserve the original assertion error if cleanup stops the child.
      assert.deepEqual(await question, {
        instance_id:'native_worker_1',call_id,name:'ask_planner',args:{question:'Which input belongs to experiment A?' },
      });
      assert.equal(returned, false);
      assert(!events.some(event => event.entry?.customType === 'harness_probe_result'));
      order.push({event:'answer_sent',call_id});
      assert.equal((await client.prompt('/__harness_tool_reply ' + JSON.stringify({
        call_id,result:{answer:text},
      }))), 'handled');
      assert.equal(await pending, 'handled');
      const {entries: nativeEntries} = await client.getEntries();
      const ready = nativeEntries.find(entry => entry.customType === 'harness_probe_ready').data;
      assert.equal(ready.max_calls, 0);
      for (const name of ['ask_planner', 'respond', 'run_gpu', 'gpu_status', 'gpu_cancel'])
        assert(ready.active_tools.includes(name), name);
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
        provider_budget:0,real_models:0,direct_checks:['call-id','abort','shutdown'],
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
