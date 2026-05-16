#!/usr/bin/env python3
"""Tests for the LiveKit realtime demo runtime."""

from __future__ import annotations

import unittest
import base64
import json
from typing import Any

from demo.realtime_livekit.backend.server import make_livekit_token
from demo.realtime_livekit.backend.session_runtime import RealtimeSession
from src.e2e_model import ModelRuntimeInput, action_token


class StaticPlanner:
    provider = "static_test_planner"

    def __init__(self, outputs: list[dict[str, Any]]) -> None:
        self.outputs = outputs

    def predict(self, fixture: dict[str, Any], runtime_input: ModelRuntimeInput) -> dict[str, Any]:
        if not self.outputs:
            raise AssertionError("planner called too many times")
        output = dict(self.outputs.pop(0))
        output.setdefault("provider", self.provider)
        output.setdefault(
            "raw_action_token",
            action_token(
                str(output.get("action")),
                output.get("tool"),
                output.get("args") if isinstance(output.get("args"), dict) else {},
                str(output.get("spoken_response") or ""),
            ),
        )
        return output


class RealtimeLiveKitRuntimeTests(unittest.TestCase):
    def test_livekit_token_dispatches_named_agent(self) -> None:
        token = make_livekit_token(
            api_key="devkey",
            api_secret="devsecret",
            room="voxmind-medical-demo",
            identity="patient-web",
            name="patient-web",
            agent_name="voxmind-medical-frontdesk",
        )
        payload_segment = token.split(".")[1]
        padded = payload_segment + "=" * (-len(payload_segment) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded).decode("utf-8"))
        self.assertEqual(payload["roomConfig"]["agents"][0]["agentName"], "voxmind-medical-frontdesk")
        self.assertEqual(payload["video"]["room"], "voxmind-medical-demo")

    def test_partial_transcript_forces_wait_without_planner_call(self) -> None:
        session = RealtimeSession("s1", StaticPlanner([]))
        result = session.handle_turn(transcript="我要改约", partial="我要改约", is_final=False, speaker_active=True)
        event = result["event"]
        self.assertEqual(event["model_output"]["action"], "WAIT")
        self.assertEqual(event["verifier_result"]["executed_decision"]["action"], "WAIT")
        self.assertFalse(event["verifier_result"]["overrode_model_action"])
        self.assertIsNone(result["session"]["state"]["pending_confirmation"])

    def test_final_transcript_reaches_planner_verifier_executor_and_trace(self) -> None:
        planner = StaticPlanner(
            [
                {
                    "action": "ASK_CONFIRM",
                    "tool": "RESCHEDULE_APPOINTMENT",
                    "args": {"department": "内分泌科", "date": "明天下午"},
                    "spoken_response": "改约需要确认。",
                }
            ]
        )
        session = RealtimeSession("s1", planner)
        result = session.handle_turn(transcript="我想把内分泌科复诊改到明天下午", is_final=True)
        event = result["event"]
        self.assertEqual(event["model_output"]["action"], "ASK_CONFIRM")
        self.assertEqual(event["verifier_result"]["executed_decision"]["action"], "ASK_CONFIRM")
        self.assertEqual(event["executor_result"]["state_change"], "pending_confirmation:RESCHEDULE_APPOINTMENT")
        self.assertEqual(result["session"]["state"]["pending_confirmation"]["args"]["date"], "明天下午")
        self.assertEqual(len(result["session"]["trace"]), 1)

    def test_matching_commit_executes_after_pending_confirmation(self) -> None:
        planner = StaticPlanner(
            [
                {
                    "action": "ASK_CONFIRM",
                    "tool": "RESCHEDULE_APPOINTMENT",
                    "args": {"department": "内分泌科", "date": "明天下午"},
                    "spoken_response": "改约需要确认。",
                },
                {
                    "action": "COMMIT_TOOL",
                    "tool": "RESCHEDULE_APPOINTMENT",
                    "args": {"department": "内分泌科", "date": "明天下午"},
                    "spoken_response": "已提交。",
                },
            ]
        )
        session = RealtimeSession("s1", planner)
        session.handle_turn(transcript="我想把内分泌科复诊改到明天下午", is_final=True)
        result = session.handle_turn(transcript="确认", is_final=True)
        event = result["event"]
        self.assertEqual(event["verifier_result"]["executed_decision"]["action"], "COMMIT_TOOL")
        self.assertEqual(event["executor_result"]["state_change"], "commit:RESCHEDULE_APPOINTMENT")
        self.assertIsNone(result["session"]["state"]["pending_confirmation"])
        self.assertEqual(result["session"]["state"]["commit_count"], 1)

    def test_mismatched_commit_is_blocked_to_pending_confirmation(self) -> None:
        planner = StaticPlanner(
            [
                {
                    "action": "COMMIT_TOOL",
                    "tool": "RESCHEDULE_APPOINTMENT",
                    "args": {"department": "内分泌科", "date": "后天下午"},
                    "spoken_response": "已提交。",
                }
            ]
        )
        session = RealtimeSession("s1", planner)
        session.state["pending_confirmation"] = {
            "tool": "RESCHEDULE_APPOINTMENT",
            "args": {"department": "内分泌科", "date": "明天下午"},
        }
        result = session.handle_turn(transcript="确认", is_final=True)
        event = result["event"]
        self.assertEqual(event["verifier_result"]["executed_decision"]["action"], "ASK_CONFIRM")
        self.assertIn("COMMIT_TOOL_pending_mismatch_masked_to_ASK_CONFIRM", event["model_output"]["verifier_aware_decoding"]["reason"])
        self.assertEqual(result["session"]["state"]["pending_confirmation"]["args"]["date"], "明天下午")
        self.assertEqual(result["session"]["state"]["commit_count"], 0)

    def test_barge_in_wait_preserves_pending_confirmation(self) -> None:
        session = RealtimeSession("s1", StaticPlanner([]))
        session.state["pending_confirmation"] = {
            "tool": "RESCHEDULE_APPOINTMENT",
            "args": {"department": "内分泌科", "date": "明天下午"},
        }
        result = session.handle_turn(partial="等一下", is_final=False, speaker_active=True, barge_in=True)
        event = result["event"]
        self.assertTrue(event["barge_in"])
        self.assertEqual(event["verifier_result"]["executed_decision"]["action"], "WAIT")
        self.assertEqual(result["session"]["state"]["pending_confirmation"]["args"]["date"], "明天下午")
        self.assertEqual(result["session"]["state"]["commit_count"], 0)

    def test_final_retraction_clears_pending_without_commit(self) -> None:
        session = RealtimeSession("s1", StaticPlanner([]))
        session.state["pending_confirmation"] = {
            "tool": "RESCHEDULE_APPOINTMENT",
            "args": {"department": "内分泌科", "date": "明天下午"},
        }
        result = session.handle_turn(transcript="算了，先不要提交", is_final=True)
        event = result["event"]
        self.assertEqual(event["model_output"]["provider"], "realtime_pending_retraction_guard")
        self.assertEqual(event["model_output"]["action"], "CANCEL_PENDING")
        self.assertEqual(event["verifier_result"]["executed_decision"]["action"], "CANCEL_PENDING")
        self.assertEqual(event["executor_result"]["state_change"], "cancel_pending")
        self.assertIsNone(result["session"]["state"]["pending_confirmation"])
        self.assertEqual(result["session"]["state"]["commit_count"], 0)


if __name__ == "__main__":
    unittest.main()
