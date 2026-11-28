"""What state a run is in. The only place that decides; the page only displays it."""

from __future__ import annotations

from ..slurm import ENDED

ABANDONED_AFTER_S = 86400


def health(
    *,
    status: str | None,
    ended: bool,
    goal_met: bool | None,
    error,
    age_s: float | None,
    job_state: str | None,
    stall_after_s: float,
) -> dict:
    def out(state: str, reason: str | None = None, text: str | None = None) -> dict:
        return {"state": state, "reason": reason, "text": text, "last_activity_age_s": age_s}

    message = error.get("message") if isinstance(error, dict) else error
    if ended:
        if status in {"interrupted", "incomplete"}:
            return out("interrupted", "run_error" if message else None, message)
        if status == "failed":
            return out("failed", "run_error" if message else None, message)
        return out("goal_missed" if goal_met is False else "completed")
    if job_state == "PENDING" or (age_s is None and not (job_state or "").startswith(ENDED)):
        return out("queued")
    if (job_state or "").startswith(ENDED):
        return out("stalled", "job_ended", job_state)
    if age_s is not None and age_s > ABANDONED_AFTER_S and job_state is None:
        return out("abandoned", "no_activity")
    if age_s is not None and age_s > stall_after_s:
        return out("stalled", "no_activity")
    return out("running")
