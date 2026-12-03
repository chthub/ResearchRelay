import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

type Reply = { result?: Record<string, unknown>; error?: string };

export function hostChannel(pi: ExtensionAPI, instanceId: string) {
  const pending = new Map<string, (reply: Reply) => void>();
  pi.registerCommand("__harness_tool_reply", {
    description: "Host-only reply to a pending tool call.",
    handler: async (args) => {
      const reply = JSON.parse(args) as Reply & { call_id: string };
      pending.get(reply.call_id)?.(reply);
    },
  });
  pi.on("session_shutdown", () => {
    for (const finish of pending.values()) finish({ error: "Host tool cancelled: session shutdown" });
  });

  return async (
    name: string, callId: string, args: unknown, signal?: AbortSignal, background = false,
  ) => {
    const reply = await new Promise<Reply>((resolve, reject) => {
      if (signal?.aborted) return reject(Error(`${name} cancelled`));
      const finish = (reply: Reply) => {
        pending.delete(callId);
        signal?.removeEventListener("abort", abort);
        resolve(reply);
      };
      const abort = () => finish({ error: `${name} cancelled` });
      pending.set(callId, finish);
      signal?.addEventListener("abort", abort, { once: true });
      try {
        pi.appendEntry("harness_tool_request", {
          instance_id: instanceId, call_id: callId, name, args,
          ...(background ? { background: true } : {}),
        });
      } catch (error) {
        finish({ error: String(error) });
      }
    });
    if (reply.error !== undefined) throw Error(reply.error);
    return reply.result!;
  };
}

export type HostCall = ReturnType<typeof hostChannel>;
