// All UI text lives here: renaming the product or adding a language touches only this file.
const T = {
  product: "ResearchRelay dashboard",
  all_runs: "All runs",
  tabs: {overview: "Overview", experiments: "Experiments", graph: "Graph", timeline: "Timeline", sessions: "Sessions", usage: "Usage", events: "Events", config: "Config"},
  health: {
    queued: ["Queued", "idle", "done"], running: ["Running", "run", "live"], stalled: ["Possibly stalled", "warn", "alert"],
    abandoned: ["Ended abnormally", "idle", "stop"], completed: ["Finished", "ok", "done"], goal_missed: ["Finished · goal not met", "warn", "done"],
    interrupted: ["Interrupted", "bad", "stop"], failed: ["Failed", "bad", "stop"],
  },
  kind: {candidate: "Candidate", study: "Study"},
  conclusion: {supported: "supported", refuted: "refuted", inconclusive: "inconclusive"},
  control: {better: "better", indistinguishable: "no clear difference", worse: "worse"},
  // Graph view relation chips: [chip text before the numbers, plain explanation].
  relation: {finding: ["after", "its result shaped this one or when it was sent"], study_to_candidate: ["full run of study", "study redone as a scored candidate"], transfer: ["method from", "method taken from another line"], starts_from: ["code from", "reuses its code or settings"], member: ["blends", "other members of this blend"], recipe: ["same recipe as", "made with the same recipe"]},
  review_status: {scored: "Scored", under_review: "Under review", accepted: "Accepted", not_accepted: "Not accepted", cancelled: "Cancelled"},
  stage: {worker: "Implementing", eval: "Evaluating", review: "Reviewing", design: "Design review"},
  stage_code: {waiting: "Waiting", waiting_repair: "Waiting for repair", repairing: "Repairing", modifying: "Revising", accepted: "Done", rejected: "Rejected", design_rejected: "Design returned", stopped: "Unfinished"},
  roles: {planner: "Planner", worker: "Worker", experiment_reviewer: "Experiment reviewer", finish_reviewer: "Finish reviewer", other: "Other"},
  phase: {starting: "Starting", planner: "Planning experiments", parallel_workers: "Experiments in progress", worker: "Implementing", evaluating: "Evaluating", scored: "Candidate scored", under_review: "Under review", experiment_reviewer: "Reviewing", reviewed: "Experiment reviewed", planner_waiting: "Waiting for experiment results", selected: "Candidate selected", generating_delivery: "Generating delivery files", finish_reviewer: "Finish review", delivered: "Delivered", closed: "Closed", failed: "Failed"},
  events: {model_request: "Model request", phase_snapshot: "Phase snapshot", host_message: "Host message", role_request: "Role request", role_launch: "Role launch", format_correction: "Response rejected", planning_start: "Planning started", planning_end: "Planning finished", experiment_dispatch: "Experiment dispatched", experiment_cancelled: "Experiment cancelled by host", worker_start: "Worker started", worker_end: "Worker finished", worker_submit: "Worker submitted", generation_start: "Generation started", generation_end: "Generation finished", scoring_start: "Scoring started", scoring_end: "Scoring finished", review_start: "Review started", review_end: "Review finished", assumption_start: "Experiment started", assumption_end: "Experiment ended", run_interrupt: "Run interrupted", final_review_start: "Finish review started", final_review_end: "Finish review finished", delivery_start: "Delivery started", delivery_end: "Delivery finished", gpu_job_queued: "GPU job queued", gpu_job_submitted: "GPU job submitted", gpu_job_running: "GPU job started", gpu_job_succeeded: "GPU job succeeded", gpu_job_failed: "GPU job failed", gpu_job_cancelled: "GPU job cancelled", gpu_job_timed_out: "GPU job timed out", gpu_job_lost: "GPU job lost", gpu_job_reattached: "GPU job reattached", gpu_job_cancel_failed: "GPU job cancel failed"},
  time_stage: {planning: "Planning", worker: "Implementation", generation: "Generation", scoring: "Scoring", review: "Result review", assumption: "Whole experiment", delivery: "Delivery", final_review: "Finish review"},
  gpu_state: {queued: ["Queued", "idle"], running: ["Running", "run"], succeeded: ["Succeeded", "ok"], failed: ["Failed", "bad"], timed_out: ["Timed out", "bad"], lost: ["Lost", "bad"], cancelled: ["Cancelled", "warn"]},
  verdict: {approve: "Approved", revise: "Needs repair", reject: "Rejected"},
  // Host messages in a session: [log header, outline label].
  host: {request: ["Host request", "Request"], question: ["Question from a worker", "Question"], reminder: ["Host reminder", "Reminder"]},
  planner_wait: "Waiting for running experiments",
  // Contribution status: [badge, tone, explanation]. Runs from before checked facts were split from wording use `legacy`.
  contribution: {
    accepted: ["Wording reviewed", "ok", "The finish reviewer confirmed the wording stays within the checked fact"],
    checked: ["Wording not reviewed", "idle", "The task's command checked the numbers; the wording has not been reviewed"],
    needs_review: ["Needs review", "run", "Waiting for the finish reviewer to judge it from the evidence"],
    rejected: ["Rejected", "warn", "The claim does not stand"],
    not_assessed: ["Not assessed", "idle", "Nobody decided this claim"],
  },
  scoring_run: "scoring run",
  checked_from: "The scoring run each figure in the checked fact was computed from; a repaired experiment is scored again under a new run number",
  contribution_legacy: {accepted: ["Accepted", "ok"], rejected: ["Rejected", "warn"], needs_review: ["Needs review", "run"], not_assessed: ["Not assessed", "idle"]},
};
