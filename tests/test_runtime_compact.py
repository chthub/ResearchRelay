"""Compact archival does not alter RPC delivery, accounting or completion."""

import json

from test_runtime import replay as replay


def test_compact_log_omits_duplicates_and_keeps_complete_tools_and_control(replay):
    records = [
        {"type": "message_update", "assistantMessageEvent": {"delta": "x" * 5000}},
        {"type": "message_start", "message": {"content": "duplicate"}},
        {"type": "tool_execution_update", "partialResult": {"text": "partial"}},
        {"type": "tool_execution_end", "toolName": "read", "result": {"text": "complete"}},
        {"type": "message_end", "message": {"role": "assistant", "content": "finished"}},
        {"type": "turn_end", "message": {"content": "duplicate"}, "toolResults": [1]},
        {"type": "entry_appended", "entry": {"customType": "research_model_call"}},
        {"type": "agent_end", "messages": [{"content": "x" * 20000}], "willRetry": False},
        {"type": "agent_settled", "aborted": False},
    ]
    transport, _, raw, events, _ = replay
    wire = b"".join((json.dumps(record) + "\n").encode() for record in records)
    for index in range(0, len(wire), 7):
        transport.feed(wire[index : index + 7])
    transport.finish_stdout()
    assert events == records
    archived = [json.loads(line) for line in raw.getvalue().splitlines()]
    assert archived[0] == {"type": "trajectory_policy", "mode": "completed_content"}
    assert archived[1:3] == records[3:5]
    assert archived[3] == {"type": "turn_end"}
    assert archived[-2] == {"type": "agent_end", "willRetry": False}
    assert archived[-1] == records[-1]
    assert len(raw.getvalue()) < len(wire) // 20
    assert transport.protocol_errors == 0


def test_compact_log_preserves_malformed_frame_and_eof_tail(replay):
    transport, _, raw, _, errors = replay
    transport.feed(b'bad-json\n{"type":')
    transport.finish_stdout()
    assert raw.getvalue().endswith(b'bad-json\n{"type":')
    assert len(errors) == 2
