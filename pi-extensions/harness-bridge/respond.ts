import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import type { HostCall } from "./host.ts";

const experiment = Type.Object({
  instruction: Type.String({ description: "The worker's assignment." }),
  parent: Type.Integer({ minimum: 0, description: "0 for baseline, otherwise a completed experiment number." }),
});
const verdict = Type.Union([Type.Literal("approve"), Type.Literal("revise")]);
const feedback = Type.String({ description: "Reasons for approval or specific findings the worker can fix." });
const formats = {
  planner: {
    description: "Plan with stop=false and a list of experiments; use an empty list only to wait for pending work. Stop with stop=true, an empty list, and selection (0 for baseline or an accepted experiment). When answering a worker question, supply only answer, the full reply sent to that worker.",
    schema: Type.Union([
      Type.Object({ stop: Type.Literal(false), experiments: Type.Array(experiment) }),
      Type.Object({ stop: Type.Literal(true), experiments: Type.Array(experiment, { maxItems: 0 }), selection: Type.Integer({ minimum: 0 }) }),
      Type.Object({ answer: Type.String({ minLength: 1 }) }),
    ]),
  },
  worker: {
    description: "Submit the implementation summary after saving the required outputs.",
    schema: Type.Object({ summary: Type.String({ description: "Changed files, checks actually performed, and unresolved assumptions." }) }),
  },
  experiment_reviewer: {
    description: "Submit the experiment review.",
    schema: Type.Object({ verdict, feedback, implementation: Type.Union([
      Type.Literal("as_planned"), Type.Literal("deviated"), Type.Literal("incomplete"), Type.Literal("error"),
    ]) }),
  },
  finish_reviewer: {
    description: "Submit the delivery review, distinguishing approval from meeting the task goal.",
    schema: Type.Object({ verdict, feedback, goal_met: Type.Boolean() }),
  },
};

export function installRespond(pi: ExtensionAPI, call: HostCall, role: keyof typeof formats) {
  const { description, schema } = formats[role];
  pi.registerTool({
    name: "respond", label: "Submit response", exposure: "direct", executionMode: "sequential",
    description: `${description} Call this tool on its own. Acceptance ends the turn; if rejected, fix the reported issue and retry.`,
    parameters: Type.Object({ response: schema }),
    async execute(id, args, signal) {
      const result = await call("respond", id, args, signal);
      return { content: [{ type: "text", text: "Accepted." }], details: undefined, terminate: result.accepted === true };
    },
  });
}
