import { Type } from "@earendil-works/pi-ai";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

/** One worker question, answered by the host through a native extension command. */
export function installQuestions(
  pi: ExtensionAPI,
  config: { instance_id: string; role?: string },
) {
  if (config.role !== "worker") return;

  let pending: {
    callId: string;
    resolve: (answer: string) => void;
    reject: (error: unknown) => void;
    cleanup: () => void;
  } | undefined;

  function takePending() {
    const current = pending;
    pending = undefined;
    current?.cleanup();
    return current;
  }

  pi.registerTool({
    name: "ask_planner",
    label: "Ask planner",
    description: "Ask the planner a question about your assigned experiment and wait for its answer.",
    exposure: "direct",
    parameters: Type.Object({
      question: Type.String({ description: "The question for the planner." }),
    }),
    async execute(toolCallId, { question }, signal) {
      if (pending) throw Error("ask_planner already has a pending question; wait for its answer.");
      if (signal?.aborted) throw Error("ask_planner cancelled");

      const answer = await new Promise<string>((resolve, reject) => {
        const abort = () => takePending()?.reject(Error("ask_planner cancelled"));
        pending = {
          callId: toolCallId,
          resolve,
          reject,
          cleanup: () => signal?.removeEventListener("abort", abort),
        };
        signal?.addEventListener("abort", abort, { once: true });
        try {
          pi.appendEntry("harness_question", {
            instance_id: config.instance_id,
            call_id: toolCallId,
            question,
          });
        } catch (error) {
          takePending()?.reject(error);
        }
      });
      return { content: [{ type: "text", text: answer }], details: undefined };
    },
  });

  pi.registerCommand("__harness_answer", {
    description: "Host-only reply to the worker's pending ask_planner call.",
    handler: async (args) => {
      const response = JSON.parse(args) as { call_id?: unknown; answer?: unknown } | null;
      if (!response || typeof response.call_id !== "string" || typeof response.answer !== "string")
        throw Error("Expected {call_id: string, answer: string}");
      if (!pending || pending.callId !== response.call_id)
        throw Error("No pending ask_planner matches call_id");
      takePending()!.resolve(response.answer);
    },
  });

  pi.on("session_shutdown", () => {
    takePending()?.reject(Error("ask_planner cancelled: session shutdown"));
  });
}
