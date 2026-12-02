import { lazyStream } from "@earendil-works/pi-ai";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { installAccounting } from "../research-tools/accounting.ts";
import { installGpu } from "./gpu.ts";
import { installQuestions } from "./questions.ts";

export const RESEARCH_AGENT_PREAMBLE = "You are a research agent working in an isolated workspace. You carry out your assigned role by reading files, running commands, editing code and writing files.";

type Budget = { max_calls: number; deadline_ms: number; shared?: boolean };

/** Native provider accounting with a pre-entry limit.
 * Batch workers use private quotas; rolling roles ask the host before each
 * attempt. The host never resets `used` in a live planner.
 * Idle planners have no allowance. Worker questions use native entries and commands.
 */
export function install(
  pi: ExtensionAPI,
  config: {
    instance_id: string; provider: NonNullable<Parameters<typeof installAccounting>[3]>; model: string; role?: string; gpu_tools?: boolean;
  },
  readBudget: () => Budget,
  delegate?: Parameters<typeof installAccounting>[2],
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
  const api = new Proxy(pi, {
    get(target, key) {
      if (key !== "registerProvider") return Reflect.get(target, key);
      return (provider: string, definition: any) => target.registerProvider(provider, {
        ...definition,
        streamSimple(model: any, context: any, options: any) {
          const budget = readBudget();
          if (model.provider !== config.provider || model.id !== config.model)
            throw Error("Unapproved harness model");
          if (!Number.isSafeInteger(budget.max_calls) || budget.max_calls < 0 ||
              !Number.isFinite(budget.deadline_ms) || Date.now() >= budget.deadline_ms ||
              used >= budget.max_calls) exhausted();
          if (budget.shared) {
            return lazyStream(model, async () => {
              const id = String(++sequence);
              const granted = new Promise<boolean>(resolve => pending.set(id, resolve));
              pi.appendEntry("harness_call_request", { instance_id: config.instance_id, id });
              if (!(await granted) || Date.now() >= budget.deadline_ms) exhausted();
              if (options?.signal?.aborted) throw Error("Provider attempt aborted");
              ++used;
              return definition.streamSimple(model, context, options);
            });
          }
          ++used;
          return definition.streamSimple(model, context, options);
        },
      });
    },
  });
  installAccounting(api, config.instance_id, delegate, config.provider);
  installQuestions(pi, config);
  installGpu(pi, config);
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

export function installControl(pi: ExtensionAPI, delegate?: Parameters<typeof installAccounting>[2]) {
  let config: Parameters<typeof install>[1] | undefined;
  let budget: Budget = { max_calls: 0, deadline_ms: 0 };
  pi.registerCommand("__harness_ready", {
    description: "Host-only harness initialization/budget update; no model request.",
    handler: async (args) => {
      const control = JSON.parse(args) as { config?: Parameters<typeof install>[1]; budget: Budget };
      budget = control.budget;
      if (!config) {
        if (!control.config) throw Error("Harness initialization requires role config");
        config = control.config;
        install(pi, config, () => budget, delegate);
      }
      // Do not persist the private control payload or add a model-facing message.
      pi.appendEntry("harness_ready", { instance_id: config.instance_id });
    },
  });
}

export default function (pi: ExtensionAPI) {
  installControl(pi);
}
