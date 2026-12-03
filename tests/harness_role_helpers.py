"""Adapter for engine tests that script replies without starting Pi."""

from contextlib import ExitStack

from researchrelay.harness.agents import ToolContext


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
