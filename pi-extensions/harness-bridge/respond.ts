import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import type { HostCall } from "./host.ts";

const assignment = {
  instruction: Type.String({ description: "The worker's assignment." }),
  parent: Type.Integer({ minimum: 0, description: "0 for baseline, otherwise the number of an earlier candidate or study." }),
};
const experiment = Type.Union([
  Type.Object({ ...assignment, kind: Type.Literal("candidate", { description: "Produce task outputs for scoring." }) }),
  Type.Object({
    ...assignment,
    kind: Type.Literal("study", { description: "Answer a research question with evidence." }),
    question: Type.String({ description: "What to find out and what evidence would settle it." }),
    instruction: Type.String({ description: "How to carry out the study and any constraints; may be short." }),
  }),
]);
const verdict = Type.Union([Type.Literal("approve"), Type.Literal("revise")]);
const feedback = Type.String({ description: "Reasons for approval or specific findings the worker can fix." });
const formats = {
  planner: {
    description: "Plan with stop=false and a list of experiments; use an empty list only to wait for pending work. Stop with stop=true, an empty list, and selection (0 for baseline or a scored or accepted candidate). When answering a worker question, supply only answer, the full reply sent to that worker.",
    schema: Type.Union([
      Type.Object({ stop: Type.Literal(false), experiments: Type.Array(experiment) }),
      Type.Object({ stop: Type.Literal(true), experiments: Type.Array(experiment, { maxItems: 0 }), selection: Type.Integer({ minimum: 0 }) }),
      Type.Object({ answer: Type.String({ minLength: 1 }) }),
    ]),
  },
  worker: {
    description: "Submit the candidate or study assigned to you after saving your work.",
    schema: Type.Union([
      Type.Object({ summary: Type.String({ description: "Changed files, checks performed, and unresolved assumptions." }) }),
      Type.Object({
        conclusion: Type.Union([Type.Literal("supported"), Type.Literal("refuted"), Type.Literal("inconclusive")]),
        statement: Type.String({ description: "What you found, in one or two sentences." }),
        summary: Type.String({ description: "What you did, evidence paths, and limits." }),
      }),
    ]),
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
