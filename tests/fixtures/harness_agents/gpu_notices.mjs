import assert from 'node:assert/strict';
import { createJiti } from 'jiti';

const { installGpu } = await createJiti(import.meta.url).import(
  '../../../pi-extensions/harness-bridge/gpu.ts'
);
const tools = new Map(), hooks = new Map(), waits = new Map(), notices = [];
const pi = {
  registerTool(tool) { tools.set(tool.name, tool); },
  on(event, handler) { hooks.set(event, handler); },
  sendMessage(message, options) { notices.push({ message, options }); },
};
const previousNotice = { type: 'custom_message', customType: 'harness_gpu_completion',
  details: { job_id: 'notified' } };
let listCount = 0;
const call = (name, callId, args, signal, background) => {
  if (name === 'run_gpu') return Promise.resolve({ job_id: 'new', state: 'queued' });
  assert.equal(background, true);
  if (name === 'gpu_status') {
    ++listCount;
    return Promise.resolve({ jobs: ['notified', 'recovered', 'finishing', 'new']
      .map(job_id => ({ job_id })) });
  }
  assert.equal(name, '__gpu_wait');
  assert(!waits.has(args.job_id));
  return new Promise(resolve => waits.set(args.job_id, { resolve, signal }));
};
installGpu(pi, call);
assert.deepEqual(Object.keys(tools.get('gpu_status').parameters.properties), ['job_id']);
assert(!tools.has('__gpu_wait'));
const start = () => hooks.get('agent_start')({}, {
  sessionManager: { getBranch: () => [previousNotice] },
});
start();
await tools.get('run_gpu').execute('submit', {}, undefined);
start();
assert.equal(listCount, 1);
assert.deepEqual([...waits.keys()].sort(), ['finishing', 'new', 'recovered']);

const complete = (id, state, exit_code) => waits.get(id).resolve({
  state, exit_code, queued_seconds: 1, elapsed_seconds: 2.5,
  stdout: `/work/gpu-jobs/${id}/stdout.log`, stderr: `/work/gpu-jobs/${id}/stderr.log`,
});
complete('recovered', 'succeeded', 0);
complete('new', 'failed', 2);
await Promise.resolve();
assert.equal(notices.length, 2);
for (const { message, options } of notices) {
  const id = message.details.job_id;
  assert.deepEqual(options, { deliverAs: 'steer', triggerTurn: true });
  assert.equal(message.customType, 'harness_gpu_completion');
  const outcome = id === 'new' ? 'failed. Exit code: 2' : 'succeeded. Exit code: 0';
  assert.equal(message.content, `GPU job ${id} finished: ${outcome}.\n` +
    `Queued: 1.0 s. Elapsed: 2.5 s.\nStdout: /work/gpu-jobs/${id}/stdout.log\n` +
    `Stderr: /work/gpu-jobs/${id}/stderr.log`);
}
hooks.get('session_shutdown')();
assert(waits.get('finishing').signal.aborted);
complete('finishing', 'cancelled', null);
await Promise.resolve();
assert.equal(notices.length, 2);
