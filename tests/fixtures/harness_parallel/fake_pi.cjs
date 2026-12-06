// Native fake Pi for parallel scheduling only. No model package, network or credentials.
const fs = require('node:fs');
const readline = require('node:readline');
let config = {provider:process.argv[process.argv.indexOf('--provider')+1],
  model:process.argv[process.argv.indexOf('--model')+1]};
let budget;
const out = value => process.stdout.write(JSON.stringify(value) + '\n');
const entry = (customType, data) => out({type:'entry_appended',entry:{customType,
  data:{instance_id:config.instance_id,...data}}});
let used = 0;
readline.createInterface({input:process.stdin}).on('line', line => {
  const { fixture_requests, ...command } = JSON.parse(line);
  const reply = data => out({type:'response',id:command.id,command:command.type,success:true,data});
  if (command.type === 'get_state') {
    reply({model:{provider:config.provider,id:config.model},thinkingLevel:'high'}); return;
  }
  if (command.type === 'get_commands') {
    reply({commands:[{name:'__harness_ready',source:'extension',
      sourceInfo:{path:'/opt/harness/harness-bridge/index.ts'}}]}); return;
  }
  if (command.message?.startsWith('/__harness_ready ')) {
    const control = JSON.parse(command.message.slice('/__harness_ready '.length));
    config = control.config || config; budget = control.budget;
    entry('harness_ready',{}); reply({disposition:'handled'}); return;
  }
  if (command.message?.startsWith('/__harness_tool_reply ')) {
    const answer = JSON.parse(command.message.slice('/__harness_tool_reply '.length));
    reply({disposition:'handled'});
    const toolName = answer.call_id === 'gpu-hang' ? 'run_gpu' : 'respond';
    out({type:'tool_execution_end', toolName, toolCallId:answer.call_id,
      isError:Boolean(answer.error)});
    if (toolName === 'respond') out({type:'agent_settled'});
    return;
  }
  if (command.type !== 'prompt') { reply({}); return; }
  reply({disposition:'started'});
  out({type:'agent_start'});
  const request = fixture_requests.at(-1);
  fs.writeFileSync(request.workspace + '/parallel-started',request.instruction);
  if (request.parallel_mode === 'hang') return;
  if (request.parallel_mode === 'gpu-hang') {
    fs.writeFileSync(request.output_directory + '/fake.py', 'pass\n');
    entry('harness_tool_request', {name:'run_gpu', call_id:'gpu-hang',
      args:{interpreter:'python', script:'output/fake.py', minutes:1}});
    return;
  }
  const finish = () => {
    if (!fs.existsSync('/inputs/data/signals/go')) { setTimeout(finish,10); return; }
    if (used >= budget.max_calls || Date.now() >= budget.deadline_ms) {
      entry('harness_budget_exhausted',{}); out({type:'agent_settled'}); return;
    }
    const call_id = 'parallel_call_' + (++used);
    entry('research_model_call',{phase:'start',call_id});
    entry('research_model_call',{phase:'end',call_id,outcome:'success'});
    const bad = request.parallel_mode === 'bad';
    if (!bad) fs.writeFileSync(request.output_directory + '/answer.txt',request.instruction);
    entry('harness_tool_request', {name:'respond',call_id:call_id+'_submit',
      args:{response:bad ? [] : {summary:request.instruction}}});
  };
  finish();
});
