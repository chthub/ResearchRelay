// Flow-only fake Pi in the real namespace. No provider, credentials or real model.
const fs = require('node:fs');
const path = require('node:path');
const readline = require('node:readline');
let config = {provider:process.argv[process.argv.indexOf('--provider')+1],
  model:process.argv[process.argv.indexOf('--model')+1]};
let budget;
let role;
const emit = record => process.stdout.write(JSON.stringify(record) + '\n');
const entry = (customType, data) => emit({type: 'entry_appended', entry: {customType,
  data: {instance_id: config.instance_id, ...data}}});
const pause = ms => new Promise(resolve => setTimeout(resolve, ms));
const trace = (stage, data = {}) => fs.appendFileSync('question_trace.jsonl',
  JSON.stringify({stage, at: Date.now(), instance_id: config.instance_id, ...data}) + '\n');
const plannerAnswer = (experiment, instruction, question) =>
  `Reply to experiment ${experiment} worker:\n${instruction}\nQuestion: ${question}\nUse the public numbers only.`;
const flag = name => process.argv[process.argv.indexOf(name) + 1];
const explicitSession = process.argv.includes('--session') ? flag('--session') : null;
const session = explicitSession
  ? {directory: flag('--session-dir'), file: explicitSession}
  : process.argv.includes('--session-id')
    ? {directory: flag('--session-dir'), id: flag('--session-id')} : null;
const sessionFile = explicitSession || (session && `${session.directory}/${session.id}.fake-memory.json`);
let memory = [], used = 0, pendingQuestion, pendingResponse, singleNotice;
const hostTool = (name, args, call_id) => new Promise(resolve => {
  pendingResponse = {call_id, name, resolve};
  entry('harness_tool_request', {call_id, name, args});
});
if (session) {
  fs.mkdirSync(session.directory, {recursive: true});
  if (fs.existsSync(sessionFile)) memory = explicitSession
    ? fs.readFileSync(sessionFile, 'utf8').split('\n').filter(Boolean).map(line => JSON.parse(line))
        .filter(entry => entry.type === 'message').map(entry => entry.message.content)
    : JSON.parse(fs.readFileSync(sessionFile, 'utf8'));
}
const candidateProgram = offset => `import json,sys\nfrom pathlib import Path\nrequest=json.loads(Path(sys.argv[1]).read_text())\nname='final_numbers' if request['phase']=='delivery' else 'numbers'\nvalues=Path(request['inputs'][name]).read_text().split()\noutput=Path(sys.argv[2])\n(output/'prediction.txt').write_text(str(sum(map(int,values))+${offset})+'\\n')\n`;
readline.createInterface({input: process.stdin}).on('line', async line => {
  const { fixture_requests: requests, ...command } = JSON.parse(line);
  const reply = data => emit({type: 'response', id: command.id, command: command.type, success: true, data});
  if (command.type === 'get_state') {
    reply({model: {provider: config.provider, id: config.model}, thinkingLevel: 'high'}); return;
  }
  if (command.type === 'get_commands') {
    reply({commands: [{name: '__harness_ready', source: 'extension', sourceInfo: {
      path: '/opt/harness/harness-bridge/index.ts'}}]}); return;
  }
  if (command.message?.startsWith('/__harness_ready ')) {
    const control = JSON.parse(command.message.slice('/__harness_ready '.length));
    config = control.config || config; role = config.role; budget = control.budget;
    entry('harness_ready', {}); reply({disposition: 'handled'}); return;
  }
  if (command.message?.startsWith('/__harness_tool_reply ')) {
    const answer = JSON.parse(command.message.slice('/__harness_tool_reply '.length));
    reply({disposition: 'handled'});
    if (answer.call_id === pendingQuestion?.call_id) {
      const detail = {call_id:answer.call_id, answer:answer.result.answer};
      trace('answer_handled', detail); await pause(350);
      trace('tool_execution_end', detail);
      emit({type: 'tool_execution_end', toolName: 'ask_planner', toolCallId: answer.call_id,
        result: {content: [{type: 'text', text: answer.result.answer}]}, isError: false});
      pendingQuestion.resolve(answer.result.answer); pendingQuestion = undefined;
    } else {
      if (answer.call_id !== pendingResponse.call_id) throw Error('Wrong response call ID');
      emit({type: 'tool_execution_end', toolName: pendingResponse.name, toolCallId: answer.call_id,
        isError: Boolean(answer.error)});
      pendingResponse.resolve(answer); pendingResponse = undefined;
    }
    return;
  }
  if (command.type !== 'prompt') {reply({}); return;}
  if (command.streamingBehavior === 'steer' && requests?.[0]?.mode === 'single') {
    reply({disposition: 'queued'}); singleNotice?.(); return;
  }
  if (used >= budget.max_calls || Date.now() >= budget.deadline_ms) {
    entry('harness_budget_exhausted', {}); reply({disposition: 'started'});
    emit({type: 'agent_settled'}); return;
  }
  reply({disposition: 'started'}); emit({type: 'agent_start'});
  let call_id = 'flow_call_' + (++used);
  entry('research_model_call', {phase: 'start', call_id});
  const request = Object.assign({}, ...requests);
  const scratch = role === 'experiment_reviewer' ? '/pi' : request.workspace;
  const save = (name, value) => fs.writeFileSync(path.join(scratch, name), JSON.stringify(value));
  const affinity = fs.readFileSync('/proc/self/status', 'utf8').match(/^Cpus_allowed_list:\s+(.+)$/m)[1];
  const observation = {request, role, session, affinity, remembered_findings: memory};
  fs.appendFileSync(path.join(scratch, 'observed_requests.jsonl'), JSON.stringify(observation) + '\n');
  fs.appendFileSync(path.join(scratch, 'observed_messages.jsonl'), JSON.stringify(command) + '\n');
  fs.writeFileSync(path.join(scratch, `observed_${role}_prompt.md`), fs.readFileSync('/task.md'));
  const start = Date.now();
  const asks = request.task.instructions.includes('Ask the planner');
  const parallel = request.task.instructions.includes('parallel batch');
  const extension = request.task.instructions.includes('Extend previous worker');
  const repairParent = request.task.instructions.includes('Repair the parent');
  const studyFirst = request.task.instructions.includes('Study first');
  const lockedStudy = request.task.instructions.includes('Score the study');
  const toy = request.task.name === 'toy_curve_fit';  // examples/toy end-to-end test
  let response;
  if (role === 'planner' && request.fake_planner_unanswered && request.completed_experiments?.length) {
    entry('research_model_call', {phase: 'end', call_id, outcome: 'failed'});
    // Simulate a process interruption after flushing the failed call, not a provider error.
    process.stdout.write('', () => process.exit(1));
    return;
  }
  if (role === 'worker' && request.task.instructions.includes('Use the fake GPU backend')) {
    fs.writeFileSync(path.join(scratch, 'gpu-check.py'), 'print(42)\n');
    const gpu = await hostTool('run_gpu', {script: 'gpu-check.py', interpreter: 'python', minutes: 1},
      call_id + '_gpu');
    if (!gpu.result?.job_id) throw Error(`GPU job was not admitted: ${JSON.stringify(gpu)}`);
  }
  if (request.mode === 'single') {
    if (request.task.instructions.includes('Wait for the deadline notice')) {
      await new Promise(resolve => { singleNotice = resolve; });
      await pause(100);  // Give the host more polls after delivering the notice.
    }
    for (const offset of [0, 1]) {
      if (request.task.outputs.includes('solve.py')) {
        fs.writeFileSync(path.join(request.output_directory, 'solve.py'), candidateProgram(offset));
      } else {
        fs.writeFileSync(path.join(request.output_directory, 'answer.txt'), `${42 + offset}\n`);
      }
      const reply = await hostTool('respond', {response: {summary: `Offset ${offset}.`}},
        call_id + '_score_' + offset);
      if (reply.result?.accepted !== false || !reply.result.message.includes(`candidate ${offset + 1}:`))
        throw Error(`Expected a numbered score: ${JSON.stringify(reply)}`);
      if (request.task.instructions.includes('Wait out the budget')) return; // Stay live, no choice.
    }
    // Explicitly pick the lower score, and leave unrelated edits in the live workspace.
    fs.writeFileSync(path.join(request.output_directory, request.task.outputs[0]), 'unscored edits');
    fs.writeFileSync(path.join(scratch, 'final.txt'), '2\n');
    response = {summary: 'Use the second candidate.'};
  } else if (role === 'planner' && request.mode === 'answer_question') {
    if (!command.message.includes(request.question)) throw Error('Question missing from message');
    trace('planner_answer_start', {experiment: request.experiment, question: request.question, affinity});
    response = {answer: plannerAnswer(request.experiment, request.instruction, request.question)};
  } else if (role === 'planner' && request.fake_planner_response) {
    response = request.fake_planner_response;
  } else if (role === 'planner') {
    const done = [...new Map(requests.flatMap(r => r.completed_experiments || []).map(r => [r.number, r])).values()];
    const rejected = new Set(requests.flatMap(r => r.review_updates || [])
      .filter(r => r.status === 'not_accepted').map(r => r.number));
    if (studyFirst && !done.length) {
      response = {stop: false, experiments: [{kind: 'study', parent: 0,
        instruction: 'Check the sign of the public sum.',
        question: 'Is the sum negative? Save the sum as evidence.'}]};
    } else if (studyFirst && done.length === 1) {
      response = {stop: false, experiments: [{kind: 'candidate', parent: 1,
        instruction: 'Use the study evidence to compute the answer.'}]};
    } else if (done.length && (!extension || done.length >= 2)) {
      response = {stop: true, experiments: [], selection: done.find(x => x.kind === 'candidate' && x.status !== 'not_accepted' && !rejected.has(x.number))?.number ?? 0};
    } else if (extension && done.length) {
      response = {stop: false, experiments: [{kind: 'candidate', parent: 1, instruction:
        'Read /work/worker_reviewer1/output/answer.txt and extend that implementation.'}]};
    } else response = {stop: false, experiments: parallel ? [
      {kind: 'candidate', parent: 0, instruction: 'Compute the sum independently as experiment A.'},
      {kind: 'candidate', parent: 0, instruction: 'Compute the sum independently as experiment B.'}
    ] : [{kind: 'candidate', parent: 0, instruction: toy ? 'Fit a sinusoidal curve with a linear trend.'
      : 'Implement the public sum task.'}]};
  } else if (role === 'worker' && request.kind === 'study') {
    const values = fs.readFileSync(request.task.inputs.numbers, 'utf8').trim().split(/\s+/).map(Number);
    const sum = values.reduce((a,b) => a + b, 0);
    fs.writeFileSync(path.join(request.output_directory, 'sum.txt'), sum + '\n');
    if (lockedStudy) {
      fs.writeFileSync(path.join(request.output_directory, 'answer.txt'), sum + '\n');
      fs.writeFileSync(path.join(request.output_directory, 'control.txt'), (sum + 1) + '\n');
    }
    response = {conclusion: 'refuted', statement: 'The sum is positive.',
      summary: 'Summed the public numbers. Evidence: output/sum.txt.'};
  } else if (role === 'worker') {
    if (asks) {
      entry('research_model_call', {phase: 'end', call_id, outcome: 'success'});
      const toolCallId = config.instance_id + '_question';
      const question = 'Which input should I use for ' + request.instruction;
      const answer = await new Promise(resolve => {
        pendingQuestion = {call_id: toolCallId, resolve};
        trace('question', {call_id: toolCallId, question, instruction: request.instruction, affinity});
        entry('harness_tool_request', {call_id: toolCallId, name:'ask_planner', args:{question}});
      });
      if (answer !== plannerAnswer(request.number, request.instruction, question)) throw Error('Incomplete answer');
      trace('worker_continued', {call_id: toolCallId, answer}); await pause(700);
      const refreshed = budget;
      if (used >= refreshed.max_calls) throw Error('Continuation exceeded allowance');
      call_id = 'flow_call_' + (++used); entry('research_model_call', {phase: 'start', call_id});
    } else if (parallel && !request.repair) {
      fs.writeFileSync('started', '');
      const peer = request.number === 1
        ? '/work/worker_reviewer2/started'
        : '/work/worker_reviewer1/started';
      const deadline = Date.now() + 30000;
      while (!fs.existsSync(peer)) {
        if (Date.now() >= deadline) throw Error('Waiting for ' + peer);
        await pause(20);
      }
    }
    if (!fs.existsSync('worker_intervals.jsonl')) fs.writeFileSync('worker_intervals.jsonl', '');
    fs.appendFileSync('worker_intervals.jsonl', JSON.stringify({start, end: Date.now(), affinity,
      instance_id: config.instance_id, attempt: fs.readFileSync('worker_intervals.jsonl', 'utf8').trim().split('\n').filter(Boolean).length, number: request.number}) + '\n');
    if (request.repair && !fs.existsSync('review.json'))
      throw Error('Reviewer feedback not in shared pair directory');
    if (extension && request.number === 2) {
      const source = request.parent_output_directory + '/answer.txt';
      const parent = fs.readFileSync(source, 'utf8');
      let readonly = false;
      try {fs.appendFileSync(source, 'bad');} catch {readonly = true;}
      if (!readonly) throw Error('Peer candidate was writable');
      save('parent_access.json', {source, parent, readonly});
    }
    if (toy) {
      const source = fs.readFileSync(request.parent_output_directory + '/predict.py', 'utf8');
      const line = 'slope * x + intercept';
      if (!source.includes(line)) throw Error('Unexpected toy baseline');
      fs.writeFileSync(path.join(request.output_directory, 'predict.py'),
        'import math\n' + source.replace(line, 'math.sin(2 * x) + x / 2'));
      fs.writeFileSync(path.join(request.output_directory, 'METHOD.md'), 'Sine plus linear trend.\n');
    } else if (request.task.outputs.includes('solve.py')) {
      fs.writeFileSync(path.join(request.output_directory, 'solve.py'), candidateProgram(request.repair ? 0 : 1));
    } else {
      const values = fs.readFileSync(request.task.inputs.numbers, 'utf8').trim().split(/\s+/).map(Number);
      const offset = !asks && (parallel || repairParent) && !request.repair && request.number === 1 ? 1 : 0;
      fs.writeFileSync(path.join(request.output_directory, 'answer.txt'), String(values.reduce((a,b) => a+b, 0) + offset) + '\n');
    }
    response = {summary: request.repair ? 'Fixed off-by-one implementation.' : 'Implemented the sum task.'};
  } else if (role === 'experiment_reviewer' && request.kind === 'study') {
    const sum = Number(fs.readFileSync(request.current_candidate + '/sum.txt', 'utf8'));
    if (!(sum > 0) || request.conclusion !== 'refuted' ||
        (lockedStudy ? request.evaluation?.reported_metrics.control_gain !== 1 : request.evaluation))
      throw Error('Study lacks expected evidence');
    response = lockedStudy && !request.incremental
      ? {verdict: 'revise', feedback: 'Clarify the evidence without changing the submitted files.', implementation: 'as_planned'}
      : {verdict: 'approve', feedback: 'The saved sum is positive.', implementation: 'as_planned'};
  } else if (role === 'experiment_reviewer') {
    if (request.task.instructions.includes('Request one delivery repair')) {
      const stage = {source_readable: fs.existsSync(request.current_candidate + '/solve.py'),
        delivery_output_present: fs.existsSync(request.current_candidate + '/prediction.txt'),
        generation_records_present: fs.existsSync('/materials/generation_request'),
        delivery_input_present: fs.existsSync('/inputs/data/final_numbers')};
      if (!stage.source_readable || stage.delivery_output_present || stage.generation_records_present ||
        stage.delivery_input_present || request.delivery_execution) throw Error('Result review has final-only materials');
      save('observed_result_stage.json', stage);
    }
    if (parallel) await pause(150);
    response = !request.evaluation.passed || request.task.instructions.includes('Always request revision')
      ? {verdict: 'revise', feedback: 'Fix the off-by-one implementation; preserve the design.', implementation: 'incomplete'}
      : {verdict: 'approve', feedback: 'Evaluated output accepted.', implementation: 'as_planned'};
  } else {
    if (request.delivery_execution.kind === 'generated') {
      const file = request.delivery_execution.request;
      const generation_request = JSON.parse(fs.readFileSync(file, 'utf8'));
      const paths = [file, path.join(request.selection.candidate, request.task.outputs[0]),
        path.join('/materials/delivery', request.delivery_execution.outputs[0])];
      const access = paths.map(target => {
        fs.readFileSync(target);
        try {fs.closeSync(fs.openSync(target, 'r+')); return 'rw';}
        catch (error) {return error.code;}
      });
      save('observed_delivery.json', {generation_request, access,
        private_truth_visible: fs.existsSync('/inputs/private/expected')});
    }
    response = request.task.instructions.includes('Request one delivery repair') && !request.prior_findings
      ? {verdict: 'revise', feedback: 'Clarify source evidence while preserving the evaluated method.', goal_met: false}
      : {verdict: 'approve', feedback: 'Delivery accepted.', goal_met: request.selection.evaluation.passed};
  }
  if (session) {
    memory.push(response.feedback ?? response.answer ?? 'planned batch');
    if (explicitSession) {
      if (!fs.existsSync(sessionFile)) fs.writeFileSync(sessionFile,
        JSON.stringify({type:'session',version:3,id:'flow-worker',cwd:process.cwd()}) + '\n');
      fs.appendFileSync(sessionFile, JSON.stringify({type:'message',id:'fake-'+memory.length,
        parentId:null,message:{role:'user',content:command.message}}) + '\n');
    } else fs.writeFileSync(sessionFile, JSON.stringify(memory));
  }
  fs.appendFileSync(path.join(scratch, 'process_intervals.jsonl'),
    JSON.stringify({role, start, end: Date.now(), affinity}) + '\n');
  entry('research_model_call', {phase: 'end', call_id, outcome: 'success'});
  await hostTool('respond', {response}, call_id + '_respond');
  emit({type: 'agent_end'}); emit({type: 'agent_settled'});
});
