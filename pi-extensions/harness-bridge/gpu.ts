import { Type } from "typebox";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

import type { HostCall } from "./host.ts";

export function installGpu(pi: ExtensionAPI, call: HostCall) {
  async function request(name: string, id: string, args: unknown, signal?: AbortSignal) {
    const result = await call(name, id, args, signal);
    return { content: [{ type: "text" as const, text: JSON.stringify(result) }], details: undefined };
  }

  pi.registerTool({
    name: "run_gpu", label: "Run GPU job", exposure: "direct", executionMode: "sequential",
    description: "Run a script in your experiment directory with NVIDIA GPUs. Returns a job ID immediately; the job runs in the background. The job reads the experiment directory's files as they are when it starts. GPU count, time, CPU, memory, job count and run GPU-time limits apply. Finish jobs you need before submitting your result; unfinished jobs are cancelled on submission.",
    parameters: Type.Object({
      interpreter: Type.String({ description: "Executable name (such as python), or an absolute path in /opt/venv/bin, /usr/bin or /bin." }),
      script: Type.String({ description: "Regular script file in your experiment directory, relative to that directory or an absolute /work path under it." }),
      args: Type.Optional(Type.Array(Type.String(), { description: "Arguments to the script as an argv list; no shell expansion. Defaults to []." })),
      gpus: Type.Optional(Type.Integer({ minimum: 1, default: 1, description: "Number of GPUs. Defaults to 1." })),
      minutes: Type.Integer({ minimum: 1, description: "Job time limit in whole minutes, excluding queue time." }),
      cpus: Type.Optional(Type.Integer({ minimum: 1, description: "CPU count; defaults to the configured allowance for the requested GPUs." })),
      memory: Type.Optional(Type.Union([Type.Integer({ minimum: 1 }), Type.String()], {
        description: "Host RAM in MiB or a size such as 40G; defaults to the configured allowance for the requested GPUs.",
      })),
    }),
    execute: (id, args, signal) => request("run_gpu", id, args, signal),
  });

  pi.registerTool({
    name: "gpu_status", label: "GPU job status", exposure: "direct", executionMode: "sequential",
    description: "Get the state, elapsed and queued seconds, exit code, and stdout and stderr paths of one GPU job or all jobs in your experiment. "
      + "States: queued, running, unknown, succeeded, failed, cancelled, timed_out, lost. "
      + "While a job is queued or running, pass a long wait_seconds (for example, 300) instead of polling. "
      + "The call returns as soon as the state changes or the wait ends. "
      + "An unknown Slurm submission is still being checked; wait for a state change before retrying. "
      + "After a resume, previous_workspace identifies where a recovered job still writes its files.",
    parameters: Type.Object({
      job_id: Type.Optional(Type.String({ description: "Job ID returned by run_gpu; omit to list your experiment's jobs." })),
      wait_seconds: Type.Optional(Type.Number({ minimum: 0, description: "Wait up to this many seconds for a state change, bounded by the remaining role time. Defaults to 0." })),
    }),
    execute: (id, args, signal) => request("gpu_status", id, args, signal),
  });

  pi.registerTool({
    name: "gpu_cancel", label: "Cancel GPU job", exposure: "direct", executionMode: "sequential",
    description: "Cancel an unfinished GPU job in your experiment. Finished jobs keep their state.",
    parameters: Type.Object({ job_id: Type.String({ description: "Job ID returned by run_gpu." }) }),
    execute: (id, args, signal) => request("gpu_cancel", id, args, signal),
  });

}
