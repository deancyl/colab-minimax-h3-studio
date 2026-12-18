import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from bridge_adapter import BridgeAdapterError
from job_manager import H3JobManager


class _PendingProbeAdapter:
    def __init__(self, *, create_behavior=None, probe_behavior=None):
        self.create_behavior = create_behavior
        self.probe_behavior = probe_behavior
        self.created_calls = []
        self.exec_calls = []
        self.stopped_calls = []

    def list_accounts(self, refresh_usage=False):
        return {"accounts": [{"account": "pro_a", "tier": "pro"}]}

    def create_runtime(self, *, account: str, session_name: str, gpu=None, high_mem: bool = False):
        self.created_calls.append((account, session_name, gpu, high_mem))
        if callable(self.create_behavior):
            return self.create_behavior(account, session_name, gpu, high_mem)
        return {"ok": True, "account": account, "session_name": session_name, "gpu": gpu}

    def exec_code(
        self,
        *,
        account: str,
        session_name: str,
        code: str,
        gpu=None,
        high_mem: bool = False,
        auto_create: bool = True,
        timeout_sec: float = 60.0,
    ):
        self.exec_calls.append((account, session_name, auto_create))
        if callable(self.probe_behavior):
            return self.probe_behavior(account, session_name, code, auto_create)
        return {"stdout": '{"ready": true, "has_gpu": true, "gpus": ["GPU 0: NVIDIA L4"]}\n'}

    def stop_runtime(self, *, account: str, session_name=None, stop_all_for_account: bool = False):
        self.stopped_calls.append((account, session_name, stop_all_for_account))
        return {"ok": True}


def _make_pro_job(mgr: H3JobManager, jid: str = "job_123456", goal_mode: bool = False) -> dict:
    job_dir = mgr.jobs_dir / jid
    job_dir.mkdir(parents=True, exist_ok=True)
    job = {
        "job_id": jid,
        "mode": "pro",
        "gpu": "L4",
        "high_mem": False,
        "accounts": ["pro_a"],
        "state": "running",
        "goal_mode": goal_mode,
        "active_runtime": None,
        "touched_pro_sessions": [],
        "logs": [],
    }
    with mgr._lock:
        mgr._jobs[jid] = job
        mgr._save_job_locked(job)
    return job


class ProPendingRegistrationTests(unittest.TestCase):
    def test_pre_registers_pending_before_create_runtime_and_promotes_after_gpu_probe(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            observed_during_create = {}
            observed_during_probe = {}

            def _on_create(acct, sess, gpu, hm):
                disk = json.loads((tmp / "job_123456" / "job.json").read_text(encoding="utf-8"))
                observed_during_create["disk"] = list(disk.get("touched_pro_sessions") or [])
                return {"ok": True, "account": acct, "session_name": sess, "gpu": gpu}

            def _on_probe(acct, sess, code, auto_create):
                disk = json.loads((tmp / "job_123456" / "job.json").read_text(encoding="utf-8"))
                observed_during_probe["disk"] = list(disk.get("touched_pro_sessions") or [])
                observed_during_probe["auto_create"] = auto_create
                return {"stdout": '{"ready": true, "has_gpu": true, "gpus": ["GPU 0: NVIDIA L4"]}\n'}

            adapter = _PendingProbeAdapter(create_behavior=_on_create, probe_behavior=_on_probe)
            mgr = H3JobManager(adapter=adapter, jobs_dir=tmp, pro_assign_retry_delays_sec=())
            _make_pro_job(mgr)

            called_exec = {}

            def _fake_execute_on_session(**kwargs):
                called_exec["acct"] = kwargs["acct"]
                called_exec["sess"] = kwargs["sess"]
                return kwargs["acct"], kwargs["sess"]

            mgr._execute_on_session = _fake_execute_on_session  # type: ignore[method-assign]

            acct, sess = mgr._run_remote_single_clip(
                job_id="job_123456",
                step_tag="act1",
                spec={},
                local_out_mp4=tmp / "out.mp4",
                uploads=[],
                cancel_ev=threading.Event(),
            )
            self.assertEqual((acct, sess), ("pro_a", "h3-pro-123456"))
            self.assertEqual(
                observed_during_create["disk"],
                [{"account": "pro_a", "session_name": "h3-pro-123456", "pending": True}],
                "Must atomically persist pending:True BEFORE calling create_runtime()",
            )
            self.assertFalse(observed_during_probe["auto_create"], "GPU probe after create_runtime must use auto_create=False")
            self.assertEqual(
                observed_during_probe["disk"],
                [{"account": "pro_a", "session_name": "h3-pro-123456", "pending": True}],
                "Session must remain pending until GPU readiness probe succeeds",
            )

            disk_final = json.loads((tmp / "job_123456" / "job.json").read_text(encoding="utf-8"))
            self.assertEqual(
                disk_final["touched_pro_sessions"],
                [{"account": "pro_a", "session_name": "h3-pro-123456"}],
                "After GPU probe succeeds, session must be promoted in-place with pending cleared",
            )

    def test_definite_rejection_before_allocation_clears_pending_only(self):
        reject_cases = [
            ("HTTP 401 unauthorized", "NEED_AUTH"),
            ("HTTP 412 too many assignments", "TOO_MANY_ASSIGNMENTS"),
            ("invalid_hardware requested", "INVALID_HARDWARE"),
            ("quota exceeded for account", "QUOTA_EXCEEDED_USAGE_TIME"),
            ("account is ineligible for L4", "INELIGIBLE"),
        ]
        for err_msg, err_code in reject_cases:
            with self.subTest(err_code=err_code):
                with tempfile.TemporaryDirectory() as td:
                    tmp = Path(td)

                    def _reject(acct, sess, gpu, hm, _m=err_msg, _c=err_code):
                        raise BridgeAdapterError(_m, code=_c)

                    adapter = _PendingProbeAdapter(create_behavior=_reject)
                    mgr = H3JobManager(adapter=adapter, jobs_dir=tmp, pro_assign_retry_delays_sec=())
                    mgr._execute_on_session = lambda **kw: (_ for _ in ()).throw(AssertionError("should not execute on reject"))  # type: ignore[method-assign]
                    _make_pro_job(mgr)

                    with self.assertRaises(Exception):
                        mgr._run_remote_single_clip(
                            job_id="job_123456",
                            step_tag="act1",
                            spec={},
                            local_out_mp4=tmp / "out.mp4",
                            uploads=[],
                            cancel_ev=threading.Event(),
                        )

                    disk = json.loads((tmp / "job_123456" / "job.json").read_text(encoding="utf-8"))
                    self.assertEqual(
                        disk["touched_pro_sessions"],
                        [],
                        f"Definite pre-allocation rejection ({err_code}) must clear pending entry",
                    )

    def test_timeout_cancel_or_probe_crash_retains_pending_for_shutdown_stop(self):
        # Case A: create_runtime times out -> pending retained -> release_job_runtime stops it
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)

            def _timeout(acct, sess, gpu, hm):
                raise BridgeAdapterError("RPC timed out while waiting for assignment", code="RPC_TIMEOUT")

            adapter = _PendingProbeAdapter(create_behavior=_timeout)
            mgr = H3JobManager(adapter=adapter, jobs_dir=tmp, pro_assign_retry_delays_sec=())
            mgr._execute_on_session = lambda **kw: (_ for _ in ()).throw(AssertionError("should not execute on timeout"))  # type: ignore[method-assign]
            _make_pro_job(mgr)

            with self.assertRaises(RuntimeError):
                mgr._run_remote_single_clip(
                    job_id="job_123456",
                    step_tag="act1",
                    spec={},
                    local_out_mp4=tmp / "out.mp4",
                    uploads=[],
                    cancel_ev=threading.Event(),
                )

            disk = json.loads((tmp / "job_123456" / "job.json").read_text(encoding="utf-8"))
            self.assertEqual(
                disk["touched_pro_sessions"],
                [{"account": "pro_a", "session_name": "h3-pro-123456", "pending": True}],
                "Ambiguous timeout must retain pending session so release/shutdown can stop orphan Pro VM",
            )
            res = mgr.release_job_runtime("job_123456")
            self.assertTrue(res["ok"])
            self.assertIn(("pro_a", "h3-pro-123456", False), adapter.stopped_calls)

        # Case B: create_runtime succeeds, then GPU probe is cancelled / crashes -> pending retained -> shutdown stops it
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)

            def _probe_cancel(acct, sess, code, auto_create):
                raise InterruptedError("用户取消")

            adapter = _PendingProbeAdapter(probe_behavior=_probe_cancel)
            mgr = H3JobManager(adapter=adapter, jobs_dir=tmp, pro_assign_retry_delays_sec=())
            _make_pro_job(mgr)

            with self.assertRaises(InterruptedError):
                mgr._run_remote_single_clip(
                    job_id="job_123456",
                    step_tag="act1",
                    spec={},
                    local_out_mp4=tmp / "out.mp4",
                    uploads=[],
                    cancel_ev=threading.Event(),
                )

            disk = json.loads((tmp / "job_123456" / "job.json").read_text(encoding="utf-8"))
            self.assertEqual(
                disk["touched_pro_sessions"],
                [{"account": "pro_a", "session_name": "h3-pro-123456", "pending": True}],
            )
            mgr.shutdown()
            self.assertIn(("pro_a", "h3-pro-123456", False), adapter.stopped_calls)

    def test_goal_watchdog_pre_registers_pending_and_clears_on_definite_reject(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            seen_pending = []

            def _reject_401(acct, sess, gpu, hm):
                disk = json.loads((tmp / "job_654321" / "job.json").read_text(encoding="utf-8"))
                seen_pending.extend(disk.get("touched_pro_sessions") or [])
                raise BridgeAdapterError("401 unauthorized", code="NEED_AUTH")

            adapter = _PendingProbeAdapter(create_behavior=_reject_401)
            mgr = H3JobManager(adapter=adapter, jobs_dir=tmp, pro_assign_retry_delays_sec=())
            mgr.pro_goal_wait_schedule_sec = (0.01,)
            mgr._execute_on_session = lambda **kw: (_ for _ in ()).throw(AssertionError("should not execute after 401"))  # type: ignore[method-assign]
            _make_pro_job(mgr, jid="job_654321", goal_mode=True)

            with self.assertRaises(RuntimeError):
                mgr._run_pro_with_goal_watchdog(
                    job_id="job_654321",
                    step_tag="act1",
                    spec={},
                    local_out_mp4=tmp / "out.mp4",
                    uploads=[],
                    cancel_ev=threading.Event(),
                )

            self.assertEqual(
                seen_pending,
                [{"account": "pro_a", "session_name": "h3-pro-654321", "pending": True}],
            )
            disk_after = json.loads((tmp / "job_654321" / "job.json").read_text(encoding="utf-8"))
            self.assertEqual(disk_after["touched_pro_sessions"], [])

    def test_pro_failover_releases_pending_or_created_session_before_switching_account(self):
        # Multi-Pro account pool: pro_a times out on create_runtime (or fails GPU probe after create) -> must stop pro_a BEFORE switching to pro_b
        for scenario in ("create_timeout", "probe_timeout_after_create"):
            with self.subTest(scenario=scenario):
                with tempfile.TemporaryDirectory() as td:
                    tmp = Path(td)
                    events = []

                    def _on_create(acct, sess, gpu, hm):
                        events.append(("create", acct, sess))
                        if acct == "pro_a" and scenario == "create_timeout":
                            raise BridgeAdapterError("RPC timed out while waiting for assignment", code="RPC_TIMEOUT")
                        return {"ok": True, "account": acct, "session_name": sess, "gpu": gpu}

                    def _on_probe(acct, sess, code, auto_create):
                        events.append(("probe", acct, sess))
                        if acct == "pro_a" and scenario == "probe_timeout_after_create":
                            raise BridgeAdapterError("503 service unavailable during probe", code="RPC_TIMEOUT")
                        return {"stdout": '{"ready": true, "has_gpu": true, "gpus": ["GPU 0: NVIDIA L4"]}\n'}

                    class _MultiProAdapter(_PendingProbeAdapter):
                        def list_accounts(self, refresh_usage=False):
                            return {"accounts": [{"account": "pro_a", "tier": "pro"}, {"account": "pro_b", "tier": "pro"}]}

                        def stop_runtime(self, *, account: str, session_name=None, stop_all_for_account: bool = False):
                            events.append(("stop", account, session_name))
                            return super().stop_runtime(account=account, session_name=session_name, stop_all_for_account=stop_all_for_account)

                    adapter = _MultiProAdapter(create_behavior=_on_create, probe_behavior=_on_probe)
                    mgr = H3JobManager(adapter=adapter, jobs_dir=tmp, pro_assign_retry_delays_sec=())
                    mgr._execute_on_session = lambda **kw: (kw["acct"], kw["sess"])  # type: ignore[method-assign]
                    job = _make_pro_job(mgr, jid="job_multi1")
                    with mgr._lock:
                        job["accounts"] = ["pro_a", "pro_b"]
                        mgr._save_job_locked(job)

                    acct, sess = mgr._run_remote_single_clip(
                        job_id="job_multi1",
                        step_tag="act1",
                        spec={},
                        local_out_mp4=tmp / "out.mp4",
                        uploads=[],
                        cancel_ev=threading.Event(),
                    )
                    self.assertEqual(acct, "pro_b")
                    stop_idx = next((i for i, e in enumerate(events) if e[0] == "stop" and e[1] == "pro_a"), None)
                    create_b_idx = next((i for i, e in enumerate(events) if e[0] == "create" and e[1] == "pro_b"), None)
                    self.assertIsNotNone(stop_idx, f"pro_a must be stopped on failover ({scenario}), events={events}")
                    self.assertIsNotNone(create_b_idx)
                    self.assertLess(stop_idx, create_b_idx, f"pro_a must be stopped BEFORE creating pro_b ({scenario}), events={events}")

    def test_pro_goal_watchdog_403_rotates_epoch_instead_of_aborting(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            seen_sessions = []

            def _on_create(acct, sess, gpu, hm):
                seen_sessions.append(sess)
                if len(seen_sessions) == 1:
                    raise BridgeAdapterError("403 Forbidden: proxy token expired", code="FORBIDDEN")
                return {"ok": True, "account": acct, "session_name": sess, "gpu": gpu}

            adapter = _PendingProbeAdapter(create_behavior=_on_create)
            mgr = H3JobManager(adapter=adapter, jobs_dir=tmp, pro_assign_retry_delays_sec=())
            mgr.pro_goal_wait_schedule_sec = (0.01,)
            mgr._execute_on_session = lambda **kw: (kw["acct"], kw["sess"])  # type: ignore[method-assign]
            _make_pro_job(mgr, jid="job_403rot", goal_mode=True)

            acct, sess = mgr._run_pro_with_goal_watchdog(
                job_id="job_403rot",
                step_tag="act1",
                spec={},
                local_out_mp4=tmp / "out.mp4",
                uploads=[],
                cancel_ev=threading.Event(),
            )
            self.assertEqual(acct, "pro_a")
            self.assertEqual(len(seen_sessions), 2)
            self.assertIn("-e1", seen_sessions[1], "403 in goal watchdog must rotate session epoch and self-heal")

    def test_tray_release_helper_covers_pending_pro_and_none_warm_lease(self):
        import main as app_main

        self.assertTrue(callable(getattr(app_main, "_job_needs_gpu_release", None)))
        self.assertTrue(
            app_main._job_needs_gpu_release(
                {
                    "job_id": "j1",
                    "active_runtime": None,
                    "warm_lease": None,
                    "touched_pro_sessions": [{"account": "pro_a", "session_name": "s1", "pending": True}],
                }
            )
        )
        self.assertFalse(
            app_main._job_needs_gpu_release(
                {
                    "job_id": "j2",
                    "active_runtime": None,
                    "warm_lease": None,
                    "touched_pro_sessions": [],
                }
            )
        )


if __name__ == "__main__":
    unittest.main()
