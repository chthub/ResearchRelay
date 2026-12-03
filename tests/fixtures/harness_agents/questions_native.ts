// Probe-only command invokes the actual registered tool without a model turn.
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { install } from "../../../pi-extensions/harness-bridge/index.ts";

export default async function (pi: ExtensionAPI) {
  let ask: Parameters<ExtensionAPI["registerTool"]>[0] | undefined;
  const api = new Proxy(pi, {
    get(target, key) {
      if (key !== "registerTool") return Reflect.get(target, key);
      return (tool: Parameters<ExtensionAPI["registerTool"]>[0]) => {
        if (tool.name === "ask_planner") ask = tool;
        target.registerTool(tool);
      };
    },
  });
  await install(api, {
    instance_id: "native_worker_1", role: "worker", tools: ["ask_planner", "respond", "run_gpu", "gpu_status", "gpu_cancel"],
    provider: "openai-codex", model: "gpt-6.1-sol", api: "openai-codex-responses",
  }, () => ({ max_calls: 0, deadline_ms: Date.now() + 60_000 }), () => {
    throw Error("Probe must never enter a provider");
  });

  pi.on("session_start", () => {
    pi.appendEntry("harness_probe_ready", { active_tools: pi.getActiveTools(), max_calls: 0 });
  });
  pi.registerCommand("__probe_ask", {
    description: "Probe only: await the real ask_planner execute function, without a model.",
    handler: async (args, ctx) => {
      const { call_id, question } = JSON.parse(args) as { call_id: string; question: string };
      if (!ask) throw Error("Worker tool was not registered");
      const result = await ask.execute(
        call_id, { question }, undefined, undefined, {
          ...ctx, tools: [],
          executeTool: async () => { throw Error("Probe does not execute nested tools"); },
        },
      );
      pi.appendEntry("harness_probe_result", { call_id, result });
    },
  });
}
