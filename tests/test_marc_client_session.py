"""Session refresh / handshake tests (no live ROS or MARC token)."""

from __future__ import annotations

import json
import sys
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)
import offline_ros_stubs  # noqa: E402,F401

from marc_sdk import protocol as P
from marc_sdk.client import MARCClient
from marc_sdk.types import GroundingResult


class _FakePub:
    def __init__(self) -> None:
        self.messages = []

    def publish(self, msg) -> None:
        self.messages.append(json.loads(msg.data))


def _string(payload: dict, header: dict | None = None):
    return SimpleNamespace(
        data=json.dumps(
            {
                "header": header or {"msg": 0},
                "payload": payload,
            },
            ensure_ascii=False,
        )
    )


def _client() -> MARCClient:
    client = MARCClient(team_id="sovis", token="test-token-not-real")
    client._node = object()
    client._executor = object()
    client._spin_thread = object()
    client._pub_register = _FakePub()
    client._pub_request = _FakePub()
    client._registered = True
    client._session_key = "old-session-key"
    client._session_expires_at = time.time() + 7200.0
    client._seq = 24
    return client


def _inject_handshake(client: MARCClient, *, new_key: str, expires_at: float) -> None:
    """Complete CHALLENGE/ACK after the first HELLO, on another thread."""

    def _run() -> None:
        deadline = time.time() + 5.0
        while time.time() < deadline:
            hellos = [
                m
                for m in client._pub_register.messages
                if m["header"].get("msg") == P.MSG_SESSION_HELLO
            ]
            if hellos:
                nonce = hellos[-1]["payload"]["client_nonce"]
                client._on_response(
                    _string(
                        {
                            "server_nonce": "server-nonce-1",
                            "client_nonce": nonce,
                        },
                        {"msg": P.MSG_SESSION_CHALLENGE},
                    )
                )
                client._on_response(
                    _string(
                        {
                            "status": "ok",
                            "session_key": new_key,
                            "expires_at": expires_at,
                            "client_nonce": nonce,
                        },
                        {"msg": P.MSG_SESSION_ACK},
                    )
                )
                return
            time.sleep(0.01)

    threading.Thread(target=_run, daemon=True).start()


class TestInitialHandshakeCompat(unittest.TestCase):
    def test_initial_ack_without_nonce_echo_is_accepted(self):
        client = _client()
        client._registered = False
        client._handshake_in_progress = False
        client._session_key = ""
        client._on_response(
            _string(
                {
                    "status": "ok",
                    "session_key": "first-key",
                    "expires_at": 123.0,
                },
                {"msg": P.MSG_SESSION_ACK},
            )
        )
        self.assertTrue(client._registered)
        self.assertEqual(client._session_key, "first-key")
        self.assertEqual(client._session_expires_at, 123.0)

    def test_initial_challenge_sends_proof_when_not_registered(self):
        client = _client()
        client._registered = False
        client._handshake_in_progress = False
        client._client_nonce = "nonce-a"
        client._on_response(
            _string(
                {"server_nonce": "sn", "client_nonce": "nonce-a"},
                {"msg": P.MSG_SESSION_CHALLENGE},
            )
        )
        proofs = [
            m
            for m in client._pub_register.messages
            if m["header"].get("msg") == P.MSG_SESSION_PROOF
        ]
        self.assertEqual(len(proofs), 1)
        self.assertNotIn("test-token-not-real", json.dumps(proofs[0]))


class TestRefreshSession(unittest.TestCase):
    def test_refresh_reuses_transport_and_rotates_key(self):
        client = _client()
        node, executor, spin = client._node, client._executor, client._spin_thread
        old_key = client._session_key
        expires = time.time() + 7200.0
        _inject_handshake(client, new_key="new-session-key", expires_at=expires)

        self.assertTrue(client.refresh_session(timeout=2.0, register_period=0.05))
        self.assertIs(client._node, node)
        self.assertIs(client._executor, executor)
        self.assertIs(client._spin_thread, spin)
        self.assertEqual(client._session_key, "new-session-key")
        self.assertNotEqual(client._session_key, old_key)
        self.assertEqual(client._session_expires_at, expires)
        self.assertFalse(client._handshake_in_progress)
        hellos = [
            m
            for m in client._pub_register.messages
            if m["header"].get("msg") == P.MSG_SESSION_HELLO
        ]
        self.assertGreaterEqual(len(hellos), 1)

    def test_refresh_sends_proof_while_registered(self):
        client = _client()
        self.assertTrue(client._registered)
        expires = time.time() + 1000.0
        _inject_handshake(client, new_key="k2", expires_at=expires)
        self.assertTrue(client.refresh_session(timeout=2.0, register_period=0.05))
        proofs = [
            m
            for m in client._pub_register.messages
            if m["header"].get("msg") == P.MSG_SESSION_PROOF
        ]
        self.assertEqual(len(proofs), 1)

    def test_refresh_does_not_clear_key_at_start(self):
        client = _client()
        seen = []

        def _watch() -> None:
            deadline = time.time() + 1.0
            while time.time() < deadline:
                seen.append(client._session_key)
                if client._pub_register.messages:
                    break
                time.sleep(0.005)

        watcher = threading.Thread(target=_watch, daemon=True)
        watcher.start()
        self.assertFalse(client.refresh_session(timeout=0.2, register_period=0.05))
        watcher.join(timeout=1.0)
        self.assertTrue(all(key == "old-session-key" for key in seen))
        self.assertEqual(client._session_key, "old-session-key")

    def test_refresh_timeout_keeps_existing_key(self):
        client = _client()
        self.assertFalse(client.refresh_session(timeout=0.15, register_period=0.05))
        self.assertEqual(client._session_key, "old-session-key")
        self.assertFalse(client._handshake_in_progress)
        self.assertTrue(client._auth_ready.is_set())

    def test_stale_nonce_challenge_and_ack_discarded(self):
        client = _client()
        client._handshake_in_progress = True
        client._client_nonce = "current-nonce"
        client._on_response(
            _string(
                {"server_nonce": "sn", "client_nonce": "other-nonce"},
                {"msg": P.MSG_SESSION_CHALLENGE},
            )
        )
        client._on_response(
            _string(
                {
                    "status": "ok",
                    "session_key": "stale-key",
                    "expires_at": 1.0,
                    "client_nonce": "other-nonce",
                },
                {"msg": P.MSG_SESSION_ACK},
            )
        )
        self.assertEqual(client._session_key, "old-session-key")
        self.assertEqual(
            [
                m
                for m in client._pub_register.messages
                if m["header"].get("msg") == P.MSG_SESSION_PROOF
            ],
            [],
        )

    def test_refresh_discards_ack_without_nonce(self):
        client = _client()
        client._handshake_in_progress = True
        client._client_nonce = "current-nonce"
        client._on_response(
            _string(
                {
                    "status": "ok",
                    "session_key": "no-nonce-key",
                    "expires_at": 1.0,
                },
                {"msg": P.MSG_SESSION_ACK},
            )
        )
        self.assertEqual(client._session_key, "old-session-key")
        self.assertTrue(client._handshake_in_progress)

    def test_refresh_still_processes_score_without_nonce(self):
        client = _client()
        client._handshake_in_progress = True
        client._client_nonce = "current-nonce"
        seen = []
        client.on_score(lambda score: seen.append(score))
        client._on_response(
            _string(
                {"stage": 5, "round": 5, "scores": {"total": 35.0}},
                {"msg": P.MSG_SCORE_RESULT, "seq": 10},
            )
        )
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0].total, 35.0)
        self.assertEqual(seen[0].round, 5)
        self.assertTrue(client._handshake_in_progress)
        self.assertEqual(client._session_key, "old-session-key")

    def test_refresh_still_processes_reveal_without_nonce(self):
        client = _client()
        client._handshake_in_progress = True
        client._client_nonce = "current-nonce"
        seen = []
        client.on_stage2_reveal(lambda reveal: seen.append(reveal))
        client._on_response(
            _string(
                {
                    "grounding_score": 40.0,
                    "target_type": "mug",
                    "hint_center": [1.0, 2.0, 3.0],
                    "hint_radius": 1.5,
                },
                {"msg": P.MSG_STAGE2_REVEAL},
            )
        )
        self.assertEqual(len(seen), 1)
        self.assertEqual(client.stage2_reveal.target_type, "mug")
        self.assertEqual(seen[0].hint_radius, 1.5)
        self.assertTrue(client._handshake_in_progress)

    def test_refresh_stale_ack_still_discarded_while_score_passes(self):
        client = _client()
        client._handshake_in_progress = True
        client._client_nonce = "current-nonce"
        scores = []
        client.on_score(lambda score: scores.append(score))
        client._on_response(
            _string(
                {
                    "status": "ok",
                    "session_key": "stale-key",
                    "expires_at": 1.0,
                    "client_nonce": "other-nonce",
                },
                {"msg": P.MSG_SESSION_ACK},
            )
        )
        client._on_response(
            _string(
                {"stage": 6, "round": 6, "scores": {"total": 25.0}},
                {"msg": P.MSG_SCORE_RESULT, "seq": 11},
            )
        )
        self.assertEqual(client._session_key, "old-session-key")
        self.assertTrue(client._handshake_in_progress)
        self.assertEqual(len(scores), 1)
        self.assertEqual(scores[0].total, 25.0)

    def test_seq_continues_after_refresh(self):
        client = _client()
        client._seq = 24
        expires = time.time() + 7200.0
        _inject_handshake(client, new_key="k3", expires_at=expires)
        self.assertTrue(client.refresh_session(timeout=2.0, register_period=0.05))
        seq = client.submit_grounding(
            GroundingResult(
                camera_id="rig_1_a",
                target_type="tumbler",
                target_coord=[1.0, 2.0, 3.0],
                anchor_coord=[1.0, 2.0, 3.0],
            )
        )
        self.assertEqual(seq, 25)
        self.assertEqual(client._seq, 25)
        sent = client._pub_request.messages[-1]
        self.assertEqual(sent["header"]["seq"], 25)
        self.assertEqual(sent["header"]["session"], "k3")


class TestCriticalPhase(unittest.TestCase):
    def test_request_blocked_between_proof_and_ack(self):
        client = _client()
        client._handshake_in_progress = True
        client._client_nonce = "n1"
        started = threading.Event()
        finished = threading.Event()
        error = []

        client._on_response(
            _string(
                {"server_nonce": "sn", "client_nonce": "n1"},
                {"msg": P.MSG_SESSION_CHALLENGE},
            )
        )
        self.assertFalse(client._auth_ready.is_set())
        self.assertTrue(client._proof_published)

        def _submit() -> None:
            started.set()
            try:
                client.submit_grounding(
                    GroundingResult(
                        camera_id="rig_1_a",
                        target_type="mug",
                        target_coord=[1.0, 2.0, 3.0],
                        anchor_coord=[1.0, 2.0, 3.0],
                    )
                )
            except Exception as exc:  # noqa: BLE001
                error.append(exc)
            finished.set()

        worker = threading.Thread(target=_submit, daemon=True)
        worker.start()
        self.assertTrue(started.wait(1.0))
        time.sleep(0.05)
        self.assertFalse(finished.is_set())
        self.assertEqual(client._pub_request.messages, [])

        client._on_response(
            _string(
                {
                    "status": "ok",
                    "session_key": "after-ack",
                    "expires_at": time.time() + 100.0,
                    "client_nonce": "n1",
                },
                {"msg": P.MSG_SESSION_ACK},
            )
        )
        self.assertTrue(finished.wait(2.0))
        self.assertEqual(error, [])
        self.assertEqual(client._pub_request.messages[-1]["header"]["session"], "after-ack")


class TestEnsureFreshSession(unittest.TestCase):
    def test_skips_refresh_when_remaining_above_margin(self):
        client = _client()
        client._session_expires_at = time.time() + 6000.0
        called = []
        client.refresh_session = lambda *a, **k: called.append(True) or True
        self.assertTrue(client.ensure_fresh_session(margin_s=5400.0))
        self.assertEqual(called, [])

    def test_refreshes_when_remaining_below_margin(self):
        client = _client()
        client._session_expires_at = time.time() + 100.0
        expires = time.time() + 7200.0
        _inject_handshake(client, new_key="renewed", expires_at=expires)
        self.assertTrue(client.ensure_fresh_session(margin_s=5400.0))
        self.assertEqual(client._session_key, "renewed")

    def test_remaining_uses_wall_clock(self):
        client = _client()
        client._session_expires_at = time.time() + 12.5
        remaining = client.session_remaining_s()
        self.assertIsNotNone(remaining)
        self.assertGreater(remaining, 10.0)
        self.assertLess(remaining, 13.0)

    def test_failed_refresh_after_proof_is_unsafe(self):
        client = _client()
        client._session_expires_at = time.time() + 100.0
        client._handshake_in_progress = True
        client._client_nonce = "n-fail"
        client._on_response(
            _string(
                {"server_nonce": "sn", "client_nonce": "n-fail"},
                {"msg": P.MSG_SESSION_CHALLENGE},
            )
        )
        client._handshake_in_progress = False
        client.refresh_session = lambda *a, **k: False
        self.assertTrue(client._proof_published)
        self.assertFalse(client.ensure_fresh_session(margin_s=5400.0))

    def test_unknown_remaining_refresh_failure_is_unsafe(self):
        client = _client()
        client._session_expires_at = None
        client.refresh_session = lambda *a, **k: False
        self.assertFalse(client.ensure_fresh_session(margin_s=5400.0))


class TestParticipantFreshnessGate(unittest.TestCase):
    def test_mission_skips_pipeline_when_session_unsafe(self):
        from agent.participant_app import Stage1Participant

        class _FakeClient:
            def __init__(self) -> None:
                self.ensure_calls = 0

            def on_mission(self, fn):
                self._on_mission = fn
                return fn

            def on_score(self, fn):
                return fn

            def on_state_change(self, fn):
                return fn

            def on_time_expired(self, fn):
                return fn

            def ensure_fresh_session(self, margin_s=5400.0):
                self.ensure_calls += 1
                return False

        participant = Stage1Participant.__new__(Stage1Participant)
        participant.client = _FakeClient()
        participant.pipeline = object()
        participant._register_handlers()
        participant._on_mission(
            SimpleNamespace(round=35, total_rounds=36, voice_command="Find the mug.")
        )
        self.assertEqual(participant.client.ensure_calls, 1)


if __name__ == "__main__":
    unittest.main()
