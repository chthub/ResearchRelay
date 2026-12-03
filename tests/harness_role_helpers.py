"""Adapter for engine tests that script replies without starting Pi."""

from contextlib import ExitStack
from pathlib import Path

from researchrelay.harness.agents import ToolContext
from researchrelay.harness.requests import request_records
from researchrelay.harness.role_runtime import ManagedHandle


def feed_scripted_requests(monkeypatch, modules: Path) -> None:
    """Feed structured fixture inputs to the fake CLI without sandboxing the journal."""
    send = ManagedHandle.send

    def send_scripted(handle: ManagedHandle, command: dict):
        if (
            handle.context.node_modules == modules
            and command.get("type") == "prompt"
            and not command.get("message", "").startswith("/__harness_")
        ):
            journal = handle.context.logs.parent / "host/request.jsonl"
            command = {**command, "fixture_requests": request_records(journal)}
        return send(handle, command)

    monkeypatch.setattr(ManagedHandle, "send", send_scripted)


class ScriptedRole:
    def act(self, role, request, *, tools, workspace, deadline, experiment, follow_up, **kwargs):
        with ExitStack() as after_reply:
            context = ToolContext(
                role, workspace, workspace.parent.parent, workspace.name, (), experiment,
                deadline, after_reply,
            )
            response = self.reply(
                role, request, workspace=workspace, deadline=deadline, experiment=experiment,
                call_tool=lambda name, args: tools[name](context, args), **kwargs,
            )
            tools["respond"](context, {"response": response})

    def reply(self, role, request, **kwargs):
        raise NotImplementedError
