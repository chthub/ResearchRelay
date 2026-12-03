import { lazyStream } from "@earendil-works/pi-ai";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { installAccounting } from "./accounting.ts";
import { hostChannel } from "./host.ts";

export const RESEARCH_AGENT_PREAMBLE = "You are a research agent working in an isolated workspace. You carry out your assigned role by reading files, running commands, editing code and writing files.";

type Budget = { max_calls: number; deadline_ms: number; shared?: boolean };
type RoleConfig = {
  instance_id: string; provider: string; model: string; tools?: string[];
  api: string | null;
};
type Delegate = Parameters<typeof installAccounting>[4];

/** Native provider accounting with a pre-entry limit.
 * Batch workers use private quotas; rolling roles ask the host before each
 * attempt. The host never resets `used` in a live planner.
 * Idle planners have no allowance.
 */
export async function install(
  pi: ExtensionAPI,
  config: RoleConfig & { api: string },
  readBudget: () => Budget,
  delegate?: Delegate,
) {
  let used = 0, sequence = 0;
  const pending = new Map<string, (granted: boolean) => void>();
  pi.registerCommand("__harness_call_reply", {
    description: "Host-only reply to a provider attempt allowance request.",
    handler: async (args) => {
      const {id, granted} = JSON.parse(args);
      const resolve = pending.get(id);
      if (!resolve) throw Error("No matching harness call request");
      pending.delete(id);
      resolve(granted === true);
    },
  });
  function exhausted(): never {
    pi.appendEntry("harness_budget_exhausted", { instance_id: config.instance_id });
    throw Error("Harness provider budget or deadline exhausted");
  }
  installAccounting(pi, config.instance_id, config.provider, config.api, delegate, (stream) =>
    (model, context, options) => {
      const budget = readBudget();
      if (Date.now() >= budget.deadline_ms || used >= budget.max_calls) exhausted();
      if (budget.shared) {
        return lazyStream(model, async () => {
          const id = String(++sequence);
          const granted = new Promise<boolean>(resolve => pending.set(id, resolve));
          pi.appendEntry("harness_call_request", { instance_id: config.instance_id, id });
          if (!(await granted) || Date.now() >= budget.deadline_ms) exhausted();
          if (options?.signal?.aborted) throw Error("Provider attempt aborted");
          ++used;
          return stream(model, context, options);
        });
      }
      ++used;
      return stream(model, context, options);
    },
  );
  const call = hostChannel(pi, config.instance_id);
  if (config.tools?.includes("respond")) pi.registerTool({
    name: "respond", label: "Submit response", exposure: "direct", executionMode: "sequential",
    description: "Submit the response object requested in the host message. Call this tool on its own when your work is ready. Acceptance ends the turn; if rejected, fix the reported issue and retry.",
    parameters: Type.Object({ response: Type.Record(Type.String(), Type.Unknown()) }),
    async execute(id, args, signal) {
      const result = await call("respond", id, args, signal);
      return { content: [{ type: "text", text: "Accepted." }], details: undefined, terminate: result.accepted === true };
    },
  });
  if (config.tools?.includes("ask_planner")) pi.registerTool({
    name: "ask_planner", label: "Ask planner", exposure: "direct", executionMode: "sequential",
    description: "Ask the planner a question about your assigned experiment and wait for its answer.",
    parameters: Type.Object({ question: Type.String({ description: "The question for the planner." }) }),
    async execute(id, args, signal) {
      const { answer } = await call("ask_planner", id, args, signal);
      return { content: [{ type: "text", text: String(answer) }], details: undefined };
    },
  });
  if (config.tools?.includes("run_gpu")) (await import("./gpu.ts")).installGpu(pi, call);
  // Work on the native request sections, including later tool/prompt patches.
  // Preserve native text byte-for-byte except the one host-only environment guideline.
  pi.on("context_with_system", (event) => ({
    messages: event.messages.map((message) => {
      if (message.role !== "system" || !message.sections) return message;
      const { docs, ...sections } = message.sections;
      if (typeof sections.preamble === "string") sections.preamble = RESEARCH_AGENT_PREAMBLE;
      if (typeof sections.rules === "string") sections.rules = sections.rules.replace(
        /^(?:- )?You can inspect PI_\* environment variables for current model and session details\.(?:\r?\n|$)/gm,
        "",
      );
      return { ...message, sections };
    }),
  }));
}

export function installControl(pi: ExtensionAPI, delegate?: Delegate) {
  let config: RoleConfig | undefined;
  let budget: Budget = { max_calls: 0, deadline_ms: 0 };
  pi.registerCommand("__harness_ready", {
    description: "Host-only harness initialization/budget update; no model request.",
    handler: async (args, ctx) => {
      const control = JSON.parse(args) as { config?: RoleConfig; budget: Budget };
      budget = control.budget;
      if (!config) {
        if (!control.config) throw Error("Harness initialization requires role config");
        // Sparse descriptors can inherit the API from Pi's model catalog.
        const api = control.config.api ?? ctx.model?.api;
        if (!api) throw Error("Harness initialization requires a model API");
        await install(pi, { ...control.config, api }, () => budget, delegate);
        config = control.config;
      }
      // Do not persist the private control payload or add a model-facing message.
      pi.appendEntry("harness_ready", { instance_id: config.instance_id });
    },
  });
}

export default function (pi: ExtensionAPI) {
  installControl(pi);
}
