// Fake native Pi JSONL process with an optional loopback relay probe. No real credentials or LLM.
const fs = require('node:fs');
const path = require('node:path');
const readline = require('node:readline');
let config = {provider:process.argv[process.argv.indexOf('--provider')+1],
  model:process.argv[process.argv.indexOf('--model')+1]};
let budget;
const out = value => process.stdout.write(JSON.stringify(value) + '\n');
const entry = (customType, data) => out({type:'entry_appended', entry:{customType,
  data:{instance_id:config.instance_id, ...data}}});
const arg = name => {
  const index = process.argv.indexOf(name);
  return index < 0 ? undefined : process.argv[index + 1];
};
const sessionDirectory = arg('--session-dir');
const sessionId = arg('--session-id');
const explicitSession = arg('--session');
const nativeSession = explicitSession || sessionId === 'reviewer';
const sessionFile = explicitSession || (sessionId && path.join(sessionDirectory,
  sessionId === 'reviewer' ? 'fake_reviewer.jsonl' : sessionId + '.fake.json'));
let sessionPrompts = sessionFile && fs.existsSync(sessionFile)
  ? nativeSession
    ? fs.readFileSync(sessionFile, 'utf8').split('\n').filter(line => {
        try { return JSON.parse(line).message?.role === 'user'; } catch { return false; }
      }).length
    : JSON.parse(fs.readFileSync(sessionFile, 'utf8')).prompts : 0;
let used = 0, prompts = 0;
let onSteer, onFollowUp;
let streaming = false;
let endQuestionOnBudget;
const pendingTools = new Map();
const tool = (name, args, call_id = `${name}_${++callSequence}`, background = false) => new Promise(resolve => {
  pendingTools.set(call_id, {name, resolve, background});
  entry('harness_tool_request', {call_id, name, args, ...(background ? {background} : {})});
});
const pendingCalls = new Map();
let callSequence = 0;
fs.writeFileSync(path.join(sessionId === 'reviewer' ? '/pi' : process.cwd(), 'fake.pid'), String(process.pid));
readline.createInterface({input:process.stdin}).on('line', async line => {
  const { fixture_requests, ...command } = JSON.parse(line);
  const reply = data => out({type:'response', id:command.id, command:command.type, success:true, data});
  if (command.type === 'get_state') {
    reply({model:{provider:config.provider,id:config.model}, thinkingLevel:'high'});
    return;
  }
  if (command.type === 'get_commands') {
    reply({commands:[{name:'__harness_ready',source:'extension',
      sourceInfo:{path:'/opt/harness/harness-bridge/index.ts'}}]});
    return;
  }
  if (command.message?.startsWith('/__harness_ready ')) {
    const control = JSON.parse(command.message.slice('/__harness_ready '.length));
    config = control.config || config; budget = control.budget;
    if (endQuestionOnBudget) {
      const {resolve} = pendingTools.get(endQuestionOnBudget);
      pendingTools.delete(endQuestionOnBudget);
      out({type:'tool_execution_end', toolName:'ask_planner',
        toolCallId:endQuestionOnBudget, isError:true});
      endQuestionOnBudget = undefined;
      resolve({error:'question cancelled while waiting'});
    }
    entry('harness_ready', {}); reply({disposition:'handled'}); return;
  }
  if (command.message?.startsWith('/__harness_call_reply ')) {
    const {id, granted} = JSON.parse(command.message.slice('/__harness_call_reply '.length));
    reply({disposition:'handled'});
    pendingCalls.get(id)(granted);
    pendingCalls.delete(id);
    return;
  }
  if (command.message?.startsWith('/__harness_tool_reply ')) {
    const answer = JSON.parse(command.message.slice('/__harness_tool_reply '.length));
    const pending = pendingTools.get(answer.call_id);
    reply({disposition:'handled'});
    if (!pending) return; // The real bridge accepts late replies to cancelled tools.
    const {name, resolve, background} = pending;
    if (name === 'ask_planner') await new Promise(resolve => setTimeout(resolve,100));
    if (!background) out({type:'tool_execution_end',toolName:name,toolCallId:answer.call_id,
      result:{content:[{type:'text',text:JSON.stringify(answer.result || answer.error)}]},
      isError:Boolean(answer.error)});
    pendingTools.delete(answer.call_id);
    resolve(answer);
    return;
  }
  if (command.type !== 'prompt') { reply({}); return; }
  const req0 = Object.assign({}, ...fixture_requests);
  if (req0.fake === 'reject_prompt') {
    out({type:'response', id:command.id, command:command.type, success:false,
      error:req0.reject_error});
    return;
  }
  if (streaming) {
    if (!command.streamingBehavior) {
      out({type:'response', id:command.id, command:command.type, success:false,
        error:"Agent is already processing. Specify streamingBehavior ('steer' or 'followUp') to queue the message."});
      return;
    }
    if (command.streamingBehavior === 'followUp' && onFollowUp) {
      reply({disposition:'queued'});
      const resume = onFollowUp;
      onFollowUp = undefined;
      resume(command);
      return;
    }
  }
  if (command.streamingBehavior === 'steer' && onSteer) {
    reply({disposition:'queued'});
    onSteer();
    onSteer = undefined;
    return;
  }
  ++prompts;
  const request = Object.assign({}, ...fixture_requests);
  const workspace = request.workspace || process.cwd();
  const outputDirectory = request.output_directory || path.join(workspace, 'output');
  const reviewer = config.role === 'experiment_reviewer';
  const scratch = reviewer ? '/pi' : workspace;
  const responsePath = path.join(workspace, reviewer ? 'review.json'
    : config.role === 'worker' ? 'worker-response.json' : 'response.json');
  const responseBefore = fs.existsSync(responsePath) ? fs.readFileSync(responsePath,'utf8') : null;
  fs.appendFileSync(path.join(scratch, 'fake.prompts.jsonl'),
    JSON.stringify({...command,response_before:responseBefore})+'\n');
  if (sessionFile) {
    fs.mkdirSync(sessionDirectory, {recursive:true});
    ++sessionPrompts;
    if (nativeSession) {
      if (!fs.existsSync(sessionFile)) fs.writeFileSync(sessionFile,
        JSON.stringify({type:'session',version:3,id:sessionId || 'fake-worker',cwd:process.cwd()}) + '\n');
      fs.appendFileSync(sessionFile, '\n' + JSON.stringify({type:'message',id:'fake-'+sessionPrompts,
        parentId:null,message:{role:'user',content:command.message}}) + '\n');
    } else fs.writeFileSync(sessionFile, JSON.stringify({prompts:sessionPrompts}));
  }
  reply({disposition:'started'});
  out({type:'agent_start'});
  const started = Number(process.hrtime.bigint())/1e6;
  const cpus = fs.readFileSync('/proc/self/status','utf8').match(/^Cpus_allowed_list:\s*(.*)$/m)[1];
  if (request.fake === 'hang') return;
  async function modelCall(i = 0) {
    let granted = true;
    if (budget.shared) {
      const id = String(++callSequence);
      const permission = new Promise(resolve => pendingCalls.set(id, resolve));
      entry('harness_call_request', {id});
      granted = await permission;
    }
    if (!granted || used >= budget.max_calls || Date.now() >= budget.deadline_ms) {
      entry('harness_budget_exhausted', {}); out({type:'agent_settled'}); return false;
    }
    const call_id = 'call_' + (++used);
    entry('research_model_call', {phase:'start',call_id});
    if (request.model_relay_probe) {
      const provider = JSON.parse(fs.readFileSync('/pi/models.json', 'utf8')).providers[config.provider];
      const headers = config.provider === 'anthropic'
        ? {'x-api-key':provider.apiKey, 'anthropic-version':'2023-06-01'}
        : {'authorization':'Bearer ' + provider.apiKey};
      const upstream = await fetch(provider.baseUrl + request.model_relay_probe, {
        method:'POST', headers:{...headers, 'content-type':'application/json'},
        body:JSON.stringify({model:config.model}),
      });
      if (!upstream.ok) throw Error('Fake relay probe failed: ' + upstream.status);
      await upstream.arrayBuffer();
    }
    entry('research_model_call', {phase:'end',call_id,outcome:i===0 && request.attempts>1?'failed':'success',
      ...(request.usage_on_entry ? {provider:config.provider,model:config.model,usage:request.synthetic_usage,
        cost:request.synthetic_usage.cost,price_source:'runtime_snapshot',prices:{input:1,output:5,cacheRead:0.05,cacheWrite:1.25}} : {})});
    if (request.synthetic_usage) out({type:'message_end',message:{role:'assistant',provider:config.provider,
      model:config.model,usage:request.synthetic_usage,stopReason:'toolUse',timestamp:Date.now()}});
    return true;
  }
  for (let i=0; i<(request.attempts || 1); ++i) if (!await modelCall(i)) return;
  const authFailure = request.auth_failure &&
    (request.auth_failure === 'always' || sessionPrompts === (request.auth_failure_at || 1));
  if (authFailure) fs.writeFileSync(path.join(scratch, 'fake.auth_failed'), 'failed');
  const quotaStart = request.quota_failure_at || 1;
  const quotaFailure = sessionPrompts >= quotaStart &&
    sessionPrompts < quotaStart + (request.quota_failures || 0);
  const providerFailure = request.provider_error &&
    (!request.provider_error_at || sessionPrompts === request.provider_error_at);
  if (providerFailure || authFailure || quotaFailure) {
    out({type:'message_end',message:{role:'assistant',stopReason:'error',
      errorMessage:providerFailure ? request.provider_error : (quotaFailure
        ? 'Codex error: The usage limit has been reached'
        : 'Your authentication token has expired. Please try refreshing it.')}});
    out({type:'agent_end'});
    out({type:'agent_settled'});
    if (providerFailure && request.fake === 'provider_error_async_wake') {
      // Simulate pi-async-bash waking Pi while host is in provider_retry backoff (Case A: still running).
      const waitBackoff = async () => {
        while (!fs.existsSync(path.join(scratch, 'in_backoff'))) {
          await new Promise(resolve => setTimeout(resolve, 5));
        }
        streaming = true;
        out({type:'agent_start'});
        out({type:'turn_start'});
        out({type:'message_end', message:{role:'custom', customType:'async_bash_result'}});
        fs.writeFileSync(path.join(scratch, 'wake.started'), '1');
        if (!await modelCall()) { streaming = false; return; }
        await tool('respond', {response:{...request.response, prompts, session_prompts:sessionPrompts}});
        out({type:'agent_end'});
        out({type:'agent_settled'});
        streaming = false;
      };
      void waitBackoff();
    } else if (providerFailure && request.fake === 'provider_error_async_settled') {
      // Simulate pi-async-bash waking Pi AND settling before host's backoff ends (Case B).
      const waitBackoff = async () => {
        while (!fs.existsSync(path.join(scratch, 'in_backoff'))) {
          await new Promise(resolve => setTimeout(resolve, 5));
        }
        out({type:'agent_start'});
        out({type:'turn_start'});
        out({type:'message_end', message:{role:'custom', customType:'async_bash_result'}});
        if (!await modelCall()) return;
        if (request.wake_error) {
          out({type:'message_end', message:{role:'assistant', stopReason:'error',
            errorMessage:request.wake_error}});
        } else {
          out({type:'message_end', message:{role:'assistant', stopReason:'stop',
            content:[{type:'text', text:'Saw background output.'}]}});
        }
        out({type:'agent_end'});
        out({type:'agent_settled'});
        fs.writeFileSync(path.join(scratch, 'wake.settled'), '1');
        if (request.exit_after_settle) process.exit(0);
      };
      void waitBackoff();
    } else if (providerFailure && request.fake === 'provider_error_toctou_streaming') {
      // Simulate Pi already entering _startRun (isStreaming=true) before emitting agent_start.
      streaming = true;
      onFollowUp = async cmd => {
        fs.appendFileSync(path.join(scratch, 'fake.prompts.jsonl'),
          JSON.stringify({...cmd, queued:true}) + '\n');
        out({type:'agent_start'});
        out({type:'turn_start'});
        out({type:'message_end', message:{role:'custom', customType:'async_bash_result'}});
        if (!await modelCall()) { streaming = false; return; }
        await tool('respond', {response:{...request.response, prompts, session_prompts:sessionPrompts}});
        out({type:'agent_end'});
        out({type:'agent_settled'});
        streaming = false;
      };
    }
    return;
  }
  let questionAnswer;
  if (request.fake === 'question') {
    const id = `question_${++callSequence}`;
    if (request.end_question_on_budget) endQuestionOnBudget = id;
    questionAnswer = (await tool('ask_planner', {question:request.question}, id)).result?.answer;
  }
  if (request.fake === 'timed_message' && prompts === 1) {
    if (request.idle) {
      out({type:'agent_settled'});
      return;
    }
    await new Promise(resolve => { onSteer = resolve; });
  }
  if (request.fake === 'background_bash' && prompts === 1) {
    const status = statusText => out({type:'extension_ui_request', method:'setStatus',
      statusKey:'async-bash', statusText});
    status('1 running');
    out({type:'agent_settled'});
    await new Promise(resolve => setTimeout(resolve, 60));
    status('1 result awaiting delivery');
    out({type:'agent_start'});
    out({type:'message_end',message:{role:'custom',customType:'async_bash_result'}});
    status(undefined);
    if (request.end_after_notice) {
      out({type:'agent_settled'});
      return;
    }
  }
  if (request.fake === 'queued_tool_end') {
    const first = tool('bridge_probe', {step:'first'}, 'queued-first');
    const second = tool('bridge_probe', {step:'second'}, 'queued-second');
    if (request.early_end) {
      // End the queued child while the host is still waiting for the first reply.
      pendingTools.delete('queued-second');
      out({type:'tool_execution_end', toolName:'bridge_probe', toolCallId:'queued-second',
        isError:true});
    }
    await first;
    if (!request.early_end) await second;
    const final = await tool('bridge_probe', {step:'final'}, 'queued-final');
    if (final.result?.step !== 'final') throw Error('Final bridge request got no result');
  }
  let gpuOutput;
  if (request.fake === 'gpu') {
    if (!config.tools.includes('run_gpu')) throw Error('GPU tools are disabled');
    const gpu = tool;
    fs.writeFileSync(path.join(workspace, 'gpu-check.py'), 'print(42)\n');
    const args = {interpreter:'python', script:'gpu-check.py', args:['x y', ';'], minutes:1};
    const refused = await gpu('run_gpu', {...args, gpus:99});
    if (!refused.error?.includes('max_gpus_per_job')) throw Error('Expected GPU limit error');
    const submitted = await gpu('run_gpu', args);
    const {job_id} = submitted.result;
    out({type:'agent_settled'});
    await new Promise(resolve => setTimeout(resolve, 40));
    const {result:status} = await gpu('__gpu_wait', {job_id}, 'watch-' + job_id, true);
    out({type:'agent_start'});
    out({type:'message_end',message:{role:'custom',customType:'harness_gpu_completion',
      details:{job_id}}});
    if (status.state !== 'succeeded') throw Error(`GPU job failed: ${JSON.stringify(status)}`);
    gpuOutput = fs.readFileSync(status.stdout, 'utf8');
    const unfinished = await gpu('run_gpu', args);
    if (unfinished.error) throw Error(unfinished.error);
  }
  if (request.marker) fs.writeFileSync(path.join(outputDirectory, 'candidate.txt'), request.marker);
  if (request.parallel_delay) await new Promise(resolve => setTimeout(resolve, request.parallel_delay));
  function payload(attempt) {
    const first = attempt === 0;
    if (request.fake === 'planner_parent_once' && first) {
      const value = JSON.parse(JSON.stringify(request.response));
      if (request.initial_parent === 'missing') delete value.experiments[0].parent;
      else value.experiments[0].parent = request.initial_parent;
      return value;
    }
    if (request.fake === 'invalid_field_once' && first)
      return {...request.response, ...request.invalid_fields};
    if (request.fake === 'implementation_once' && first) {
      const value = {...request.response};
      if (request.initial_implementation === 'missing') delete value.implementation;
      else value.implementation = request.initial_implementation;
      return value;
    }
    if (request.fake === 'finish_goal_once')
      return first ? {verdict:'approve',feedback:'done'}
        : {verdict:'approve',feedback:'done',goal_met:request.response.goal_met,prompts};
    if (request.fake === 'planner_stop_only_once' && first) return {stop:false};
    if (request.fake === 'planner_empty_once' && first) return {stop:false,experiments:[]};
    if (request.fake === 'planner_selection_once' && first)
      return {stop:true,experiments:[],selection:request.invalid_selection};
    if (request.fake === 'bad' || (request.fake === 'bad_once' && first) ||
        (first && request.bad_at && sessionPrompts === request.bad_at)) return [];
    if (request.fake === 'worker_output_once' && !first)
      fs.writeFileSync(path.join(outputDirectory, 'predict.py'),'print(42)\n');
    const response = {...request.response, pid:process.pid, prompts, cpus,
      cwd:process.cwd(), workspace, output_directory:outputDirectory,
      started, finished:Number(process.hrtime.bigint())/1e6, marker:request.marker,
      session_directory:sessionDirectory, session_id:sessionId, session_file:explicitSession,
      session_prompts:sessionPrompts,
      ...(questionAnswer===undefined ? {} : {answer:questionAnswer}),
      ...(gpuOutput===undefined ? {} : {gpu_output:gpuOutput})};
    if (request.auth_failure || request.quota_failures || request.sandbox_credential_probe) {
      const auth = JSON.parse(fs.readFileSync('/pi/auth.json', 'utf8'));
      if (auth['openai-codex']) {
        const oauth = auth['openai-codex'];
        const claims = JSON.parse(atob(oauth.access.split('.')[1]));
        response.account_id = claims['https://api.openai.com/auth'].chatgpt_account_id;
        response.refresh_hidden = oauth.refresh === '';
      }
      if (request.sandbox_credential_probe) {
        response.sandbox_credentials = {
          auth, models: JSON.parse(fs.readFileSync('/pi/models.json', 'utf8')),
          env: Object.keys(process.env),
          env_has_test_secret: Object.values(process.env).some(v => v.includes('synthetic-role-only-')),
          host_file_visible: fs.existsSync(request.sandbox_credential_probe),
        };
      }
    }
    if (request.inspect) {
      response.system_prompt = fs.readFileSync('/task.md','utf8');
      response.data = fs.readFileSync('/inputs/data/train','utf8');
      response.candidate = fs.readFileSync('/materials/reference/value','utf8');
      for (const target of ['/inputs/data/train','/materials/reference/value']) {
        try { fs.appendFileSync(target,'bad'); response.readonly = false; }
        catch { if (response.readonly !== false) response.readonly = true; }
      }
      response.host_hidden = !fs.existsSync(request.host_only);
      response.controls_hidden = !fs.existsSync('/materials/host');
      response.output_exists = fs.existsSync(outputDirectory);
    }
    if (request.shared_probe) {
      const probe = request.shared_probe;
      response.shared_reads = Object.fromEntries(probe.read.map(target =>
        [target, fs.readFileSync(target, 'utf8')]));
      response.shared_writes = {};
      for (const target of probe.write) {
        try {
          // For session files, try to open an existing file for writing without creating it.
          if (target.startsWith('/pi/shared-sessions/')) fs.closeSync(fs.openSync(target, 'r+'));
          else fs.appendFileSync(target.replace('$HOME', process.env.HOME), config.instance_id + '\n');
          response.shared_writes[target] = true;
        } catch (error) { response.shared_writes[target] = error.code; }
      }
      response.hidden_paths = Object.fromEntries(probe.hidden.map(target => [target, !fs.existsSync(target)]));
      response.private_auth_verified =
        JSON.parse(fs.readFileSync('/pi/auth.json', 'utf8')).test_only_token === config.instance_id;
      response.instance_id = config.instance_id;
    }
    return response;
  }
  if (request.fake === 'missing' || (request.fake === 'missing_once' && prompts === 1)) {
    out({type:'message_end',message:{role:'assistant',stopReason:'stop',
      content:[{type:'text',text:'Here is my answer in plain text.'}]}});
  } else {
    for (let attempt = 0; attempt < 2; ++attempt) {
      if (attempt && !await modelCall()) return;
      const response = payload(attempt);
      const result = await tool('respond', {response});
      fs.appendFileSync(path.join(scratch, 'fake.responses.jsonl'), JSON.stringify({
        response, ...result, saved:fs.existsSync(responsePath),
      }) + '\n');
      if (result.result?.accepted) break;
    }
  }
  out({type:'agent_end'});
  if (request.settle_delay) {
    await new Promise(resolve => setTimeout(resolve, request.settle_delay));
    fs.writeFileSync(path.join(scratch, 'fake.settled'), 'settled');
  }
  out({type:'agent_settled'});
});
