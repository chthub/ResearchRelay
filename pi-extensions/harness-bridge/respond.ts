import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type, type TSchema } from "typebox";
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
const stop = {
  stop: Type.Literal(true), experiments: Type.Array(experiment, { maxItems: 0 }),
  selection: Type.Integer({ minimum: 0 }),
};
const plan = Type.Object({ stop: Type.Literal(false), experiments: Type.Array(experiment) });
const answer = Type.Object({ answer: Type.String({ minLength: 1 }) });
const finish = { verdict, feedback, goal_met: Type.Boolean() };
const contributionClaims = Type.Array(Type.Object({
  experiment: Type.Integer({ minimum: 1 }),
  kind: Type.String({ description: "One of the contribution kinds declared by the task." }),
  statement: Type.String({ description: "What the experiment demonstrated, in one or two sentences." }),
  versus: Type.Optional(Type.Integer({ minimum: 0, description: "Comparison experiment, or 0 for baseline." })),
}));
const contributionVerdicts = Type.Array(Type.Object({
  index: Type.Integer({ minimum: 0, description: "Claim index shown in the message." }),
  verdict: Type.Union([Type.Literal("accepted"), Type.Literal("rejected")]),
  feedback: Type.String({ description: "Why the evidence supports or does not support this claim." }),
}));
const formats = {
  planner: {
    description: "Plan with stop=false and a list of experiments. To wait for running or queued work, you can end your turn with a plain text message or submit an empty list. Stop with stop=true, an empty list, and selection (0 for baseline or a scored or accepted candidate). While work remains, a candidate already under review can also be selected. When answering a worker question, use response: {answer: \"...\"}, with the full reply to send to that worker.",
    schema: Type.Union([plan, Type.Object(stop), answer]),
  },
  worker: {
    description: "Submit the candidate or study assigned to you after saving your work. For a study, supported, refuted and inconclusive describe what the evidence shows about the proposition in the assignment. Receipt comes before any locked evaluation and review.",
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
    description: "Submit the experiment review. Implementation describes how the assignment was executed; verdict describes whether the evidence and stated conclusion are acceptable.",
    schema: Type.Object({ verdict, feedback, implementation: Type.Union([
      Type.Literal("as_planned"), Type.Literal("deviated"), Type.Literal("incomplete"), Type.Literal("error"),
    ]) }),
  },
  finish_reviewer: {
    description: "Submit the delivery review, distinguishing approval from meeting the task goal.",
    schema: Type.Object(finish),
  },
};

export function installRespond(pi: ExtensionAPI, call: HostCall, role: keyof typeof formats, contributions = false) {
  let { description } = formats[role];
  let schema: TSchema = formats[role].schema;
  if (contributions && role === "planner") {
    description += " On stop, include the list of contributions (possibly empty). When asked to correct rejected claims, supply only the list of those claims you want to keep or revise.";
    schema = Type.Union([
      plan, Type.Object({ ...stop, contributions: contributionClaims }), answer,
      Type.Object({ contributions: contributionClaims }),
    ]);
  } else if (contributions && role === "finish_reviewer") {
    description += " Supply contribution_verdicts only for claims marked checked or needs_review, one verdict for each such claim.";
    schema = Type.Object({ ...finish, contribution_verdicts: Type.Optional(contributionVerdicts) });
  }
  pi.registerTool({
    name: "respond", label: "Submit response", exposure: "direct", executionMode: "sequential",
    description: `${description} Call this tool on its own. Acceptance ends the turn; if rejected, fix the reported issue and retry.`,
    parameters: Type.Object({ response: schema }),
    async execute(id, args, signal) {
      const result = await call("respond", id, args, signal);
      const text = typeof result.message === "string" ? result.message : "Received.";
      return { content: [{ type: "text", text }], details: undefined, terminate: result.accepted === true };
    },
  });
}
