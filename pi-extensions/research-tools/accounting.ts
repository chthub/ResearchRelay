import { createHash, randomUUID } from "node:crypto";
import { lazyStream, type AssistantMessage } from "@earendil-works/pi-ai";
import { createRequire } from "node:module";
import type { streamSimple as OpenAIStream } from "@earendil-works/pi-ai/api/openai-completions";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

type AccountedStream = NonNullable<Parameters<ExtensionAPI["registerProvider"]>[1]["streamSimple"]>;

/** One observable provider stream entry, not an assertion about vendor billing.
 * ModelRuntime dispatches compaction/summaries through this provider too. A split
 * summary and every Pi-level retry each enter separately. Internal SDK retries
 * are hidden inside a delegate and are not invented as additional entries.
 */
export function installAccounting(
  pi: ExtensionAPI, instance_id: string, supplied?: typeof OpenAIStream,
  provider: "glm-local" | "openai-codex" | "deepseek" | "anthropic" = "glm-local",
  wrapStream?: (stream: AccountedStream) => AccountedStream,
): void {
  // Pi bundles map root extension imports, not every pi-ai subpath. Resolve the
  // version-locked, readonly runtime file explicitly with native Node 22 ESM
  // require support; never search the candidate workspace or a host fallback.
  const api = provider === "openai-codex" ? "openai-codex-responses"
    : provider === "anthropic" ? "anthropic-messages" : "openai-completions";
  const delegate: typeof OpenAIStream = supplied ?? createRequire(
    "/opt/pi/node_modules/@earendil-works/pi-ai/package.json"
  )(`/opt/pi/node_modules/@earendil-works/pi-ai/dist/api/${api}.js`).streamSimple;
  let sequence = 0;
  let purpose = "agent";
  const nonce = randomUUID();
  pi.on("session_before_compact", () => { purpose = "compaction"; });
  pi.on("session_compact", () => { purpose = "agent"; });
  pi.on("session_compact_failed", () => { purpose = "agent"; });
  pi.on("agent_start", () => { purpose = "agent"; });
  const stream: AccountedStream = (model, context, options) => {
    if (model.provider !== provider || (provider === "glm-local" && model.id !== "glm-5.3-flash-local"))
      throw Error("Unapproved model at provider entry");
    const call_id = "model_call_" + createHash("sha256")
      .update(JSON.stringify([instance_id, nonce, ++sequence])).digest("hex").slice(0, 40);
    const kind = purpose;
    pi.appendEntry("research_model_call", { phase: "start", instance_id, call_id, kind });
    let completed = false;
    const finish = (outcome: "success" | "failed" | "aborted", result?: AssistantMessage) => {
      if (completed) return;
      completed = true;
      const fallback = model.compat && "allowedFallbackModels" in model.compat
        ? (model.compat.allowedFallbackModels as
          { provider: string; model: string; cost: typeof model.cost }[] | undefined)
          ?.find(entry => entry.provider === model.provider && entry.model === result?.responseModel)
        : undefined;
      pi.appendEntry("research_model_call", {
        phase: "end", instance_id, call_id, kind, outcome,
        provider: model.provider, model: model.id,
        usage: result?.usage ?? null, cost: result?.usage?.cost ?? null,
        ...(fallback && { response_model: fallback.model }),
        prices: fallback?.cost ?? model.cost, price_source: "runtime_snapshot", usage_source: "provider_result",
      });
    };
    return lazyStream(model, async () => delegate(model as any, context, options), {
      onEvent(event) {
        if (event.type === "done") finish("success", event.message);
        else if (event.type === "error") finish(event.reason === "aborted" ? "aborted" : "failed", event.error);
      },
      onResult(result) {
        if (!completed) finish(options?.signal?.aborted || result?.stopReason === "aborted"
          ? "aborted" : result && result.stopReason !== "error" ? "success" : "failed", result);
      },
    });
  };
  // A stream-only override preserves the built-in Codex OAuth and model snapshot.
  pi.registerProvider(provider, { api, streamSimple: wrapStream ? wrapStream(stream) : stream });
}
