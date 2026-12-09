import { Type } from "typebox";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

import type { HostCall } from "./host.ts";

const COMPLETION = "harness_gpu_completion";

function seconds(value: unknown) {
  return typeof value === "number" ? value.toFixed(1) + " s" : "unavailable";
}

export function installGpu(pi: ExtensionAPI, call: HostCall) {
  const watched = new Set<string>();
  const lifetime = new AbortController();
  const failed = (error: unknown) => {
    if (!lifetime.signal.aborted) console.error("GPU completion watch:", error);
  };
  function watch(id: string) {
    if (watched.has(id)) return;
    watched.add(id);
    void call("__gpu_wait", `gpu-wait-${id}`, { job_id: id }, lifetime.signal, true).then(job => {
      if (lifetime.signal.aborted) return;
      pi.sendMessage({
        customType: COMPLETION,
        display: true,
        details: { job_id: id },
        content: [
          `GPU job ${id} finished: ${job.state}. Exit code: ${job.exit_code ?? "unavailable"}.`,
          `Queued: ${seconds(job.queued_seconds)}. Elapsed: ${seconds(job.elapsed_seconds)}.`,
          `Stdout: ${job.stdout}`,
          `Stderr: ${job.stderr}`,
        ].join("\n"),
      }, { deliverAs: "steer", triggerTurn: true });
    }).catch(failed);
  }
  let armed = false;
  pi.on("agent_start", (_event, ctx) => {
    if (armed) return;
    armed = true;
    for (const entry of ctx.sessionManager.getBranch()) {
      if (entry.type === "custom_message" && entry.customType === COMPLETION) {
        const jobId = (entry.details as { job_id?: unknown } | undefined)?.job_id;
        if (typeof jobId === "string") watched.add(jobId);
      }
    }
    // Include jobs that reached a terminal state while Pi was down.
    void call("gpu_status", "gpu-watch-list", {}, lifetime.signal, true).then(({ jobs }) => {
      if (!lifetime.signal.aborted && Array.isArray(jobs)) {
        for (const job of jobs) watch(job.job_id);
      }
    }).catch(failed);
  });
  pi.on("session_shutdown", () => lifetime.abort());

  async function request(name: string, id: string, args: unknown, signal?: AbortSignal) {
    const result = await call(name, id, args, signal);
    return { content: [{ type: "text" as const, text: JSON.stringify(result) }], details: undefined };
  }

  pi.registerTool({
    name: "run_gpu", label: "Run GPU job", exposure: "direct", executionMode: "sequential",
    description: "Run a script in your experiment directory with NVIDIA GPUs. Returns a job ID immediately; the job runs in the background. The job reads the live experiment workspace throughout execution. GPU count, time, CPU, memory, job count and run GPU-time limits apply. Finish jobs you need before submitting your result; unfinished jobs are cancelled on submission.",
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
    async execute(id, args, signal) {
      const job = await call("run_gpu", id, args, signal);
      watch(String(job.job_id));
      return { content: [{ type: "text", text: JSON.stringify(job) }], details: undefined };
    },
  });

  pi.registerTool({
    name: "gpu_status", label: "GPU job status", exposure: "direct", executionMode: "sequential",
    description: "Inspect queued, running or finished jobs immediately. "
      + "A notice arrives when a GPU job finishes; do not poll. "
      + "An unknown Slurm submission is still being checked. "
      + "After a resume, previous_workspace identifies where a recovered job still writes its files.",
    parameters: Type.Object({
      job_id: Type.Optional(Type.String({ description: "Job ID returned by run_gpu; omit to list your experiment's jobs." })),
    }),
    execute: (id, args, signal) => request("gpu_status", id, args, signal),
  });

  pi.registerTool({
    name: "gpu_cancel", label: "Cancel GPU job", exposure: "direct", executionMode: "sequential",
    description: "Cancel an unfinished GPU job in your experiment and wait for confirmation that it has stopped. Finished jobs keep their state.",
    parameters: Type.Object({ job_id: Type.String({ description: "Job ID returned by run_gpu." }) }),
    execute: (id, args, signal) => request("gpu_cancel", id, args, signal),
  });

}
