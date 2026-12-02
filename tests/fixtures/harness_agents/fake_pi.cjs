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
let used = 0, prompts = 0, pendingQuestion;
const pendingGpu = new Map();
const pendingCalls = new Map();
let callSequence = 0;
fs.writeFileSync(path.join(sessionId === 'reviewer' ? '/pi' : process.cwd(), 'fake.pid'), String(process.pid));
readline.createInterface({input:process.stdin}).on('line', async line => {
  const command = JSON.parse(line);
  const reply = data => out({type:'response', id:command.id, command:command.type, success:true, data});
  if (command.type === 'get_state') {
    reply({model:{provider:config.provider,id:config.model}, thinkingLevel:'high'});
    return;
  }
  if (command.type === 'get_commands') {
    if (config.gpu_tools) {
      reply({commands:['__harness_ready', '__harness_gpu_reply'].map(name => ({name,source:'extension',
        sourceInfo:{path:'/opt/harness/harness-accounting/index.ts'}}))});
      return;
    }
    reply({commands:[{name:'__harness_ready',source:'extension',
      sourceInfo:{path:'/opt/harness/harness-accounting/index.ts'}}]});
    return;
  }
  if (command.message?.startsWith('/__harness_ready ')) {
    const control = JSON.parse(command.message.slice('/__harness_ready '.length));
    config = control.config || config; budget = control.budget;
    entry('harness_ready', {}); reply({disposition:'handled'}); return;
  }
  if (command.message?.startsWith('/__harness_call_reply ')) {
    const {id, granted} = JSON.parse(command.message.slice('/__harness_call_reply '.length));
    reply({disposition:'handled'});
    pendingCalls.get(id)(granted);
    pendingCalls.delete(id);
    return;
  }
  if (command.message?.startsWith('/__harness_gpu_reply ')) {
    const answer = JSON.parse(command.message.slice('/__harness_gpu_reply '.length));
    reply({disposition:'handled'});
    pendingGpu.get(answer.call_id)(answer);
    pendingGpu.delete(answer.call_id);
    return;
  }
  if (command.message?.startsWith('/__harness_answer ')) {
    const answer = JSON.parse(command.message.slice('/__harness_answer '.length));
    if (answer.call_id !== pendingQuestion.call_id) throw Error('Wrong question call_id');
    reply({disposition:'handled'});
    await new Promise(resolve => setTimeout(resolve,100));
    out({type:'tool_execution_end',toolName:'ask_planner',toolCallId:answer.call_id,
      result:{content:[{type:'text',text:answer.answer}]},isError:false});
    pendingQuestion.resolve(answer.answer); pendingQuestion = undefined;
    return;
  }
  if (command.type !== 'prompt') { reply({}); return; }
  ++prompts;
  const requests = fs.readFileSync('/materials/host/request.jsonl', 'utf8').trim().split('\n').map(line => JSON.parse(line));
  const request = Object.assign({}, ...requests);
  const workspace = request.workspace || process.cwd();
  const outputDirectory = request.output_directory || path.join(workspace, 'output');
  const responsePath = request.response_path;
  if (!path.isAbsolute(responsePath)) throw Error('Expected an absolute request.response_path');
  const scratch = path.dirname(responsePath);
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
  for (let i=0; i<(request.attempts || 1); ++i) {
    let granted = true;
    if (budget.shared) {
      const id = String(++callSequence);
      const permission = new Promise(resolve => pendingCalls.set(id, resolve));
      entry('harness_call_request', {id});
      granted = await permission;
    }
    if (!granted || used >= budget.max_calls || Date.now() >= budget.deadline_ms) {
      entry('harness_budget_exhausted', {}); out({type:'agent_settled'}); return;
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
  }
  const authFailure = request.auth_failure &&
    (request.auth_failure === 'always' || sessionPrompts === (request.auth_failure_at || 1));
  if (authFailure) fs.writeFileSync(path.join(scratch, 'fake.auth_failed'), 'failed');
  const quotaStart = request.quota_failure_at || 1;
  const quotaFailure = sessionPrompts >= quotaStart &&
    sessionPrompts < quotaStart + (request.quota_failures || 0);
  if (request.provider_error || authFailure || quotaFailure) {
    out({type:'message_end',message:{role:'assistant',stopReason:'error',
      errorMessage:request.provider_error || (quotaFailure
        ? 'Codex error: The usage limit has been reached'
        : 'Your authentication token has expired. Please try refreshing it.')}});
    out({type:'agent_end'});
    out({type:'agent_settled'});
    return;
  }
  let questionAnswer;
  if (request.fake === 'question') {
    questionAnswer = await new Promise(resolve => {
      const call_id = config.instance_id+'_question';
      pendingQuestion = {call_id,resolve};
      entry('harness_question',{call_id,question:request.question});
    });
  }
  let gpuOutput;
  if (request.fake === 'gpu') {
    if (!config.gpu_tools) throw Error('GPU tools are disabled');
    let sequence = 0;
    const gpu = (name, args) => new Promise(resolve => {
      const call_id = `gpu_${++sequence}`;
      pendingGpu.set(call_id, resolve);
      entry('harness_gpu_request', {call_id, name, args});
    });
    fs.writeFileSync(path.join(workspace, 'gpu-check.py'), 'print(42)\n');
    const args = {interpreter:'python', script:'gpu-check.py', args:['x y', ';'], minutes:1};
    const refused = await gpu('run_gpu', {...args, gpus:99});
    if (!refused.error?.includes('max_gpus_per_job')) throw Error('Expected GPU limit error');
    const submitted = await gpu('run_gpu', args);
    const {job_id} = submitted.result;
    let status;
    do {
      status = (await gpu('gpu_status', {job_id, wait_seconds:3})).result;
    } while (['queued', 'running', 'unknown'].includes(status.state));
    if (status.state !== 'succeeded') throw Error(`GPU job failed: ${JSON.stringify(status)}`);
    gpuOutput = fs.readFileSync(status.stdout, 'utf8');
    const unfinished = await gpu('run_gpu', args);
    if (unfinished.error) throw Error(unfinished.error);
  }
  if (request.marker) fs.writeFileSync(path.join(outputDirectory, 'candidate.txt'), request.marker);
  if (request.fake === 'worker_output_once' && prompts > 1)
    fs.writeFileSync(path.join(outputDirectory, 'predict.py'),'print(42)\n');
  if (request.parallel_delay) {
    setTimeout(() => {
      fs.writeFileSync(responsePath,JSON.stringify({...request.response, prompts,
        started, finished:Number(process.hrtime.bigint())/1e6, cpus, marker:request.marker}));
      out({type:'agent_settled'});
    }, request.parallel_delay);
    return;
  }
  if (request.fake === 'planner_parent_once' && prompts === 1) {
    const value = JSON.parse(JSON.stringify(request.response));
    if (request.initial_parent === 'missing') delete value.experiments[0].parent;
    else value.experiments[0].parent = request.initial_parent;
    fs.writeFileSync(responsePath, JSON.stringify(value));
  } else if (request.fake === 'invalid_field_once' && prompts === 1) {
    fs.writeFileSync(responsePath, JSON.stringify({...request.response, ...request.invalid_fields}));
  } else if (request.fake === 'implementation_once' && prompts === 1) {
    const value = {...request.response};
    if (request.initial_implementation === 'missing') delete value.implementation;
    else value.implementation = request.initial_implementation;
    fs.writeFileSync(responsePath, JSON.stringify(value));
  } else if (request.fake === 'finish_goal_once') {
    const value=prompts===1 ? {verdict:'approve',feedback:'done'}
      : {...JSON.parse(responseBefore),goal_met:request.response.goal_met,prompts};
    fs.writeFileSync(responsePath,JSON.stringify(value));
  } else if (request.fake === 'planner_stop_only_once' && prompts === 1) {
    fs.writeFileSync(responsePath,JSON.stringify({stop:false}));
  } else if (request.fake === 'planner_empty_once' && prompts === 1) {
    fs.writeFileSync(responsePath,JSON.stringify({stop:false,experiments:[]}));
  } else if (request.fake === 'planner_selection_once' && prompts === 1) {
    fs.writeFileSync(responsePath,JSON.stringify({stop:true,experiments:[],selection:request.invalid_selection}));
  } else if (request.fake === 'bad' || (request.fake === 'bad_once' && prompts === 1) ||
      (request.bad_at && sessionPrompts === request.bad_at)) {
    fs.writeFileSync(responsePath, '[]');
  } else if (request.fake !== 'missing' && !(request.fake === 'missing_once' && prompts === 1)) {
    const response = {...request.response, pid:process.pid, prompts, cpus,
      cwd:process.cwd(), workspace, output_directory:outputDirectory, response_path:responsePath,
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
      for (const target of ['/inputs/data/train','/materials/reference/value','/materials/host/request.jsonl']) {
        try { fs.appendFileSync(target,'bad'); response.readonly = false; }
        catch { if (response.readonly !== false) response.readonly = true; }
      }
      response.host_hidden = !fs.existsSync(request.host_only);
      response.host_files = fs.readdirSync('/materials/host');
      response.controls_hidden = !fs.existsSync('/materials/host/role.json') &&
        !fs.existsSync('/materials/host/budget.json');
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
    fs.writeFileSync(responsePath, JSON.stringify(response));
  }
  // agent_end does NOT authorize response acceptance; settle can be delayed.
  out({type:'agent_end'});
  if (request.settle_delay) {
    fs.writeFileSync(responsePath, JSON.stringify({...request.response, premature:true}));
    setTimeout(() => {
      fs.writeFileSync(responsePath,JSON.stringify({...request.response, settled:true}));
      out({type:'agent_settled'});
    }, request.settle_delay);
  } else out({type:'agent_settled'});
});
