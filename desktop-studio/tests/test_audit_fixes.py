from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from bridge_adapter import BridgeAdapterError
from job_manager import AUX_JOB_TYPES, H3JobManager
import video_media


class _StubAdapter:
    def __init__(self) -> None:
        self.stop_calls = []
        self.exec_calls = []
        self.adopt_calls = []

    def list_accounts(self, refresh_usage: bool = False):
        return {
            "accounts": [
                {"account": "pro_a", "tier": "pro"},
                {"account": "pro_b", "tier": "pro"},
                {"account": "free_a", "tier": "free"},
            ]
        }

    def stop_runtime(self, *, account: str, session_name: str, stop_all_for_account: bool = False):
        self.stop_calls.append((account, session_name, stop_all_for_account))
        return {"ok": True}

    def exec_code(self, **kwargs):
        self.exec_calls.append(kwargs)
        return {"stdout": "ready\n"}

    def adopt_runtime(self, *, account: str, session_name: str, gpu: str):
        self.adopt_calls.append((account, session_name, gpu))
        return {"adopted": False}


def _make_manager(tmp_dir: Path, adapter: _StubAdapter) -> H3JobManager:
    mgr = H3JobManager(
        adapter=adapter,
        jobs_dir=tmp_dir / "jobs",
    )
    mgr.pro_assign_retry_delays_sec = ()
    return mgr


class AuditFixesTests(unittest.TestCase):
    # ---------------------------------------------------------
    # 1. Pro failover CCU leak (_release_failed_pro_session + sess_may_be_live)
    # ---------------------------------------------------------
    def test_pro_failover_skips_stop_when_assign_never_started_and_stops_when_live(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            adapter = _StubAdapter()
            mgr = _make_manager(tmp, adapter)
            jid = "job_pro_failover_1"
            mgr._jobs[jid] = {
                "job_id": jid,
                "mode": "pro",
                "gpu": "L4",
                "high_mem": False,
                "accounts": ["pro_a", "pro_b"],
                "account_tiers": {"pro_a": "pro", "pro_b": "pro"},
                "active_runtime": None,
                "touched_pro_sessions": [],
                "logs": [],
            }

            # Case A: pro_a fails during assign (never started -> sess_may_be_live=False)
            def exec_assign_fail(**kwargs):
                adapter.exec_calls.append(kwargs)
                if kwargs["account"] == "pro_a":
                    raise BridgeAdapterError("503 Service Unavailable", code="colab_api_error")
                return {"stdout": "ready\n"}

            adapter.exec_code = exec_assign_fail
            with mock.patch.object(mgr, "_execute_on_session", return_value=("pro_b", "h3-pro-over_1")):
                acct, _ = mgr._run_remote_single_clip(
                    job_id=jid,
                    step_tag="audition",
                    spec={},
                    local_out_mp4=tmp / "out.mp4",
                    uploads=[],
                    cancel_ev=threading.Event(),
                )
            self.assertEqual(acct, "pro_b")
            self.assertEqual(adapter.stop_calls, [], "Never-started Pro session must NOT trigger stop_runtime")

            # Case B: pro_a starts (sess_may_be_live=True) then _execute_on_session fails with failover error
            adapter.stop_calls.clear()
            mgr._jobs[jid]["active_runtime"] = None
            mgr._jobs[jid]["touched_pro_sessions"] = []
            adapter.exec_code = lambda **kwargs: {"stdout": "ready\n"}
            call_count = {"n": 0}

            def exec_on_session_fail_a(**kwargs):
                call_count["n"] += 1
                if kwargs["acct"] == "pro_a":
                    raise BridgeAdapterError("Connection reset by peer", code="rpc_timeout")
                return kwargs["acct"], kwargs["sess"]

            # Make pro_a fail both _pro_try=0 (plus warm probe) so it fails over to pro_b
            def exec_code_probe_fail(**kwargs):
                if kwargs["account"] == "pro_a" and "pro_warm_alive" in kwargs.get("code", ""):
                    raise BridgeAdapterError("runtime disconnected", code="rpc_timeout")
                return {"stdout": "ready\n"}

            adapter.exec_code = exec_code_probe_fail
            with mock.patch.object(mgr, "_execute_on_session", side_effect=exec_on_session_fail_a):
                acct, _ = mgr._run_remote_single_clip(
                    job_id=jid,
                    step_tag="audition",
                    spec={},
                    local_out_mp4=tmp / "out.mp4",
                    uploads=[],
                    cancel_ev=threading.Event(),
                )
            self.assertEqual(acct, "pro_b")
            self.assertEqual(len(adapter.stop_calls), 1)
            self.assertEqual(adapter.stop_calls[0][0], "pro_a")
            touched = mgr._jobs[jid]["touched_pro_sessions"]
            self.assertFalse(any(p.get("account") == "pro_a" for p in touched))

    def test_pro_failover_stops_adopted_and_warm_reused_sessions(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            adapter = _StubAdapter()
            mgr = _make_manager(tmp, adapter)
            jid = "job_pro_adopt_1"
            mgr._jobs[jid] = {
                "job_id": jid,
                "mode": "pro",
                "gpu": "L4",
                "high_mem": False,
                "accounts": ["pro_a", "pro_b"],
                "account_tiers": {"pro_a": "pro", "pro_b": "pro"},
                "active_runtime": None,
                "touched_pro_sessions": [],
                "logs": [],
            }

            # Ambiguous assign -> adopt succeeds -> subsequent exec_code fails with failover error
            def exec_adopt_then_fail(**kwargs):
                if kwargs["account"] == "pro_a":
                    if kwargs.get("auto_create"):
                        raise BridgeAdapterError("503 gateway timeout", code="rpc_timeout")
                    raise BridgeAdapterError("connection lost after adopt", code="rpc_timeout")
                return {"stdout": "ready\n"}

            adapter.exec_code = exec_adopt_then_fail
            adapter.adopt_runtime = lambda **kwargs: (
                {"adopted": True, "session_name": "adopted-sess-a"}
                if kwargs["account"] == "pro_a"
                else {"adopted": False}
            )
            with mock.patch.object(mgr, "_execute_on_session", return_value=("pro_b", "h3-pro-dopt_1")):
                acct, _ = mgr._run_remote_single_clip(
                    job_id=jid,
                    step_tag="audition",
                    spec={},
                    local_out_mp4=tmp / "out.mp4",
                    uploads=[],
                    cancel_ev=threading.Event(),
                )
            self.assertEqual(acct, "pro_b")
            self.assertIn(("pro_a", "adopted-sess-a", False), adapter.stop_calls)

            # Warm-reuse probe succeeds -> _execute_on_session fails -> stop_runtime called
            adapter.stop_calls.clear()
            mgr._jobs[jid]["active_runtime"] = {
                "account": "pro_a",
                "session_name": "warm-sess-a",
                "mode": "pro",
            }
            mgr._jobs[jid]["touched_pro_sessions"] = [{"account": "pro_a", "session_name": "warm-sess-a"}]

            def exec_warm_ok_probe_fail(**kwargs):
                if kwargs["account"] == "pro_a" and "pro_warm_alive" in kwargs.get("code", ""):
                    raise BridgeAdapterError("dead", code="rpc_timeout")
                return {"stdout": "warm_ready\n"}

            adapter.exec_code = exec_warm_ok_probe_fail

            def fail_warm_a(**kwargs):
                if kwargs["acct"] == "pro_a":
                    raise BridgeAdapterError("timeout during run", code="rpc_timeout")
                return kwargs["acct"], kwargs["sess"]

            with mock.patch.object(mgr, "_execute_on_session", side_effect=fail_warm_a):
                acct, _ = mgr._run_remote_single_clip(
                    job_id=jid,
                    step_tag="audition",
                    spec={},
                    local_out_mp4=tmp / "out.mp4",
                    uploads=[],
                    cancel_ev=threading.Event(),
                )
            self.assertEqual(acct, "pro_b")
            self.assertIn(("pro_a", "warm-sess-a", False), adapter.stop_calls)
            self.assertFalse(any(p.get("session_name") == "warm-sess-a" for p in mgr._jobs[jid]["touched_pro_sessions"]))

    # ---------------------------------------------------------
    # 2. Aux jobs (drive_prewarm / director_suggest) restart & resume guard
    # ---------------------------------------------------------
    def test_aux_jobs_marked_failed_on_reload_and_blocked_in_resume_and_ui(self):
        self.assertEqual(AUX_JOB_TYPES, frozenset({"drive_prewarm", "director_suggest"}))
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            jobs_dir = tmp / "jobs"
            for jtype in ("drive_prewarm", "director_suggest"):
                jdir = jobs_dir / f"job_{jtype}"
                jdir.mkdir(parents=True, exist_ok=True)
                (jdir / "job.json").write_text(
                    json.dumps(
                        {
                            "job_id": f"job_{jtype}",
                            "job_type": jtype,
                            "mode": "free",
                            "gpu": "CPU",
                            "state": "running",
                            "goal_mode": True,
                            "auto_resume_pending": True,
                            "accounts": ["free_a"],
                            "acts": [],
                        }
                    ),
                    encoding="utf-8",
                )
            adapter = _StubAdapter()
            mgr = _make_manager(tmp, adapter)
            for jtype in ("drive_prewarm", "director_suggest"):
                j = mgr.get_job(f"job_{jtype}")
                self.assertIsNotNone(j)
                self.assertEqual(j["state"], "failed")
                self.assertFalse(j["auto_resume_pending"])
                with self.assertRaises(ValueError):
                    mgr.resume_job(f"job_{jtype}")

            app_js = (SRC_DIR / "static" / "app.js").read_text(encoding="utf-8")
            self.assertIn("isAuxJob", app_js)
            self.assertIn("!isAuxJob(j)", app_js)

    # ---------------------------------------------------------
    # 3. Real FPS parsing & probe_media + extract_best_tail_frame
    # ---------------------------------------------------------
    def test_parse_frame_rate_and_probe_media_fps_all_paths(self):
        self.assertEqual(video_media._parse_frame_rate("30/1"), 30.0)
        self.assertAlmostEqual(video_media._parse_frame_rate("30000/1001"), 29.97, places=2)
        self.assertEqual(video_media._parse_frame_rate("24/1"), 24.0)
        self.assertEqual(video_media._parse_frame_rate("25.0"), 25.0)
        self.assertEqual(video_media._parse_frame_rate("0/0"), 0.0)
        self.assertEqual(video_media._parse_frame_rate("30/0"), 0.0)
        self.assertEqual(video_media._parse_frame_rate("N/A"), 0.0)
        self.assertEqual(video_media._parse_frame_rate(""), 0.0)
        self.assertEqual(video_media._parse_frame_rate(None), 0.0)
        self.assertEqual(video_media._parse_frame_rate("-24/1"), 0.0)

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # Too small / missing file path
            res_missing = video_media.probe_media(tmp / "nope.mp4")
            self.assertIn("fps", res_missing)
            self.assertEqual(res_missing["fps"], 0.0)

            dummy = tmp / "clip.mp4"
            dummy.write_bytes(b"0" * 1024)

            # Exception path
            with mock.patch.object(video_media, "_require_bins", side_effect=RuntimeError("no ffprobe")):
                res_err = video_media.probe_media(dummy)
            self.assertIn("fps", res_err)
            self.assertEqual(res_err["fps"], 0.0)

            # Success path: r_frame_rate preferred
            ffprobe_json = json.dumps(
                {
                    "format": {"duration": "5.0"},
                    "streams": [
                        {
                            "codec_type": "video",
                            "width": 1280,
                            "height": 720,
                            "r_frame_rate": "30/1",
                            "avg_frame_rate": "24/1",
                            "nb_read_frames": "150",
                        }
                    ],
                }
            )
            with mock.patch.object(video_media, "_require_bins", return_value=("ffmpeg", "ffprobe")), mock.patch.object(
                video_media, "_run_media_cmd", return_value=ffprobe_json
            ) as mock_cmd:
                res_ok = video_media.probe_media(dummy)
            self.assertTrue(res_ok["ok"])
            self.assertEqual(res_ok["fps"], 30.0)
            cmd_args = mock_cmd.call_args[0][0]
            self.assertTrue(any("r_frame_rate,avg_frame_rate" in str(a) for a in cmd_args))

            # Fallback to avg_frame_rate when r_frame_rate is 0/0
            ffprobe_fallback = json.dumps(
                {
                    "format": {"duration": "5.0"},
                    "streams": [
                        {
                            "codec_type": "video",
                            "width": 1280,
                            "height": 720,
                            "r_frame_rate": "0/0",
                            "avg_frame_rate": "30000/1001",
                            "nb_read_frames": "150",
                        }
                    ],
                }
            )
            with mock.patch.object(video_media, "_require_bins", return_value=("ffmpeg", "ffprobe")), mock.patch.object(
                video_media, "_run_media_cmd", return_value=ffprobe_fallback
            ):
                res_fb = video_media.probe_media(dummy)
            self.assertAlmostEqual(res_fb["fps"], 29.97, places=2)

    def test_extract_best_tail_frame_uses_probed_30fps_for_cut_end_sec(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            src = tmp / "clip30.mp4"
            src.write_bytes(b"0" * 1024)
            dst = tmp / "tail.png"

            def fake_run_media_cmd(cmd, timeout_sec=30.0):
                # 1st call: nb_read_frames = 150
                if "nb_read_frames" in " ".join(str(x) for x in cmd):
                    return "150\n"
                # 2nd call: ffmpeg extract frames to tmp_dir/f_%03d.png
                out_pat = Path(cmd[-1])
                for i in range(1, 5):
                    (out_pat.parent / f"f_{i:03d}.png").write_bytes(b"PNG" + bytes([i]))
                return ""

            # Score frame index 0 (abs frame 146) highest so cut_end_sec = (146 + 1) / 30.0 = 4.9
            scores = [{"score": 100.0}, {"score": 10.0}, {"score": 10.0}, {"score": 10.0}]
            score_iter = iter(scores)

            with mock.patch.object(video_media, "_require_bins", return_value=("ffmpeg", "ffprobe")), mock.patch.object(
                video_media,
                "probe_media",
                return_value={"ok": True, "duration": 5.0, "width": 1280, "height": 720, "has_audio": False, "frames": 150, "fps": 30.0},
            ), mock.patch.object(video_media, "_run_media_cmd", side_effect=fake_run_media_cmd), mock.patch.object(
                video_media, "score_frame_quality", side_effect=lambda _: next(score_iter)
            ):
                out_p, cut_end_sec = video_media.extract_best_tail_frame(src, dst, window_frames=4)
            self.assertEqual(out_p, dst.resolve())
            self.assertEqual(cut_end_sec, round(147 / 30.0, 3))  # 4.9, NOT 147/24 = 6.125

    # ---------------------------------------------------------
    # 4. Worker thread race condition (_await_previous_worker_exit)
    # ---------------------------------------------------------
    def test_await_previous_worker_exit_cancels_joins_and_raises_on_hang(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            adapter = _StubAdapter()
            mgr = _make_manager(tmp, adapter)
            jid = "job_race_1"

            # Clean exit when cancel event is set
            ev = threading.Event()
            exited = threading.Event()

            def polite_worker():
                ev.wait(5.0)
                exited.set()

            th = threading.Thread(target=polite_worker, daemon=True)
            th.start()
            mgr._worker_threads[jid] = th
            mgr._cancel_events[jid] = ev

            mgr._await_previous_worker_exit(jid, timeout_sec=2.0)
            self.assertTrue(ev.is_set())
            self.assertTrue(exited.is_set())
            self.assertFalse(th.is_alive())

            # Stubborn worker that ignores cancel -> raises ValueError
            release_hang = threading.Event()

            def stubborn_worker():
                release_hang.wait(5.0)

            th2 = threading.Thread(target=stubborn_worker, daemon=True)
            th2.start()
            mgr._worker_threads[jid] = th2
            mgr._cancel_events[jid] = threading.Event()
            try:
                with self.assertRaises(ValueError):
                    mgr._await_previous_worker_exit(jid, timeout_sec=0.15)
            finally:
                release_hang.set()
                th2.join(timeout=2.0)

    # ---------------------------------------------------------
    # 5. Remote process crash during 'starting' stage
    # ---------------------------------------------------------
    def test_remote_poll_detects_dead_pid_during_starting_stage(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            adapter = _StubAdapter()
            mgr = _make_manager(tmp, adapter)
            jid = "job_poll_starting"
            mgr._jobs[jid] = {
                "job_id": jid,
                "mode": "free",
                "gpu": "T4",
                "high_mem": False,
                "accounts": ["free_a"],
                "drive_cache": False,
                "auto_preview": False,
                "logs": [],
            }

            poll_codes_seen = []

            def fake_exec_code(**kwargs):
                code = str(kwargs.get("code") or "")
                if "pid_alive" in code:
                    poll_codes_seen.append(code)
                    return {"stdout": json.dumps({"stage": "starting", "pid": 4321, "pid_alive": False}) + "\n"}
                if "LAUNCHED_PID" in code:
                    return {"stdout": "LAUNCHED_PID:4321\n"}
                return {"stdout": "OK\n"}

            adapter.exec_code = fake_exec_code
            adapter.upload_file = lambda **kwargs: {"ok": True}

            cancel_ev = threading.Event()
            with mock.patch.object(cancel_ev, "wait", return_value=False):
                with self.assertRaises(RuntimeError) as ctx:
                    mgr._execute_on_session(
                        job_id=jid,
                        acct="free_a",
                        sess="s1",
                        mode="free",
                        gpu="T4",
                        high_mem=False,
                        step_tag="audition",
                        spec={},
                        local_out_mp4=tmp / "out.mp4",
                        uploads=[],
                        cancel_ev=cancel_ev,
                    )
            self.assertIn("意外中止", str(ctx.exception))
            self.assertTrue(poll_codes_seen)
            self.assertIn("data.get('stage') not in ('done', 'failed')", poll_codes_seen[0])


    # ---------------------------------------------------------
    # 6. Remote worker robustness (_ensure_wan2gp pid + crash status wrapper)
    # ---------------------------------------------------------
    def test_ensure_wan2gp_writes_pid_in_both_installing_states(self):
        import os
        import remote_worker

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            status_path = tmp / "status.json"
            fake_wan2gp = tmp / "Wan2GP"
            recorded = []

            orig_write = remote_worker._atomic_write_json

            def spy_write(path, payload):
                if Path(path) == status_path:
                    recorded.append(dict(payload))
                return orig_write(path, payload)

            def fake_check_call(cmd, *args, **kwargs):
                if cmd and cmd[0] == "git":
                    fake_wan2gp.mkdir(parents=True, exist_ok=True)
                return 0

            with mock.patch.object(remote_worker, "WAN2GP_DIR", fake_wan2gp), mock.patch.object(
                remote_worker, "_atomic_write_json", side_effect=spy_write
            ), mock.patch.object(
                remote_worker.subprocess, "check_call", side_effect=fake_check_call
            ), mock.patch(
                "builtins.__import__", side_effect=ImportError("missing dep")
            ):
                remote_worker._ensure_wan2gp({"profile": 5, "attention": "sdpa"}, status_path, time.time())

            installing = [p for p in recorded if p.get("stage") == "installing"]
            self.assertEqual(len(installing), 2)
            for item in installing:
                self.assertEqual(item.get("pid"), os.getpid())

    def test_run_remote_spec_writes_crash_status_and_reraises_system_exit(self):
        import os
        import remote_worker

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            spec_p = tmp / "spec.json"
            status_p = tmp / "status.json"
            out_p = tmp / "out.mp4"

            # Non-SystemExit crash writes terminal failed status.json before re-raising
            with mock.patch.object(remote_worker, "_run_remote_spec_impl", side_effect=RuntimeError("boom before start")):
                with self.assertRaises(RuntimeError):
                    remote_worker.run_remote_spec(spec_p, status_p, out_p)

            self.assertTrue(status_p.is_file())
            st = json.loads(status_p.read_text(encoding="utf-8"))
            self.assertEqual(st["stage"], "failed")
            self.assertEqual(st["code"], "WORKER_CRASH")
            self.assertEqual(st["pid"], os.getpid())
            self.assertIn("boom before start", st["error"])

            # SystemExit passes through untouched without overwriting status.json
            status_p.unlink()
            with mock.patch.object(remote_worker, "_run_remote_spec_impl", side_effect=SystemExit(2)):
                with self.assertRaises(SystemExit) as ctx:
                    remote_worker.run_remote_spec(spec_p, status_p, out_p)
            self.assertEqual(ctx.exception.code, 2)
            self.assertFalse(status_p.exists())

    # ---------------------------------------------------------
    # 7. Phase 4: No-GPU stop-loss, warm-lease heartbeat & remote temp cleanup
    # ---------------------------------------------------------
    def test_probe_result_has_gpu_and_pro_no_gpu_failover(self):
        from job_manager import _GPU_READY_PROBE_CODE, _probe_result_has_gpu

        self.assertIn("nvidia-smi", _GPU_READY_PROBE_CODE)
        self.assertTrue(_probe_result_has_gpu({"stdout": json.dumps({"ready": True, "has_gpu": True, "gpus": ["GPU 0: L4"]})}))
        self.assertFalse(_probe_result_has_gpu({"stdout": json.dumps({"ready": True, "has_gpu": False, "gpus": []})}))
        # Unparseable / missing output must return True so paid sessions are never falsely killed
        self.assertTrue(_probe_result_has_gpu({"stdout": "ready\n"}))
        self.assertTrue(_probe_result_has_gpu({"stdout": ""}))
        self.assertTrue(_probe_result_has_gpu(None))

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            adapter = _StubAdapter()
            mgr = _make_manager(tmp, adapter)
            jid = "job_pro_nogpu_1"
            mgr._jobs[jid] = {
                "job_id": jid,
                "mode": "pro",
                "gpu": "A100",
                "high_mem": True,
                "accounts": ["pro_a", "pro_b"],
                "account_tiers": {"pro_a": "pro", "pro_b": "pro"},
                "active_runtime": None,
                "touched_pro_sessions": [],
                "logs": [],
            }

            def exec_gpu_probe(**kwargs):
                if kwargs["account"] == "pro_a":
                    return {"stdout": json.dumps({"ready": True, "has_gpu": False, "gpus": []}) + "\n"}
                return {"stdout": json.dumps({"ready": True, "has_gpu": True, "gpus": ["GPU 0: NVIDIA A100"]}) + "\n"}

            adapter.exec_code = exec_gpu_probe
            with mock.patch.object(mgr, "_execute_on_session", return_value=("pro_b", "h3-pro-gpu_1")):
                acct, _ = mgr._run_remote_single_clip(
                    job_id=jid,
                    step_tag="audition",
                    spec={},
                    local_out_mp4=tmp / "out.mp4",
                    uploads=[],
                    cancel_ev=threading.Event(),
                )
            self.assertEqual(acct, "pro_b")
            self.assertEqual(len(adapter.stop_calls), 1)
            self.assertEqual(adapter.stop_calls[0][0], "pro_a")
            self.assertTrue(adapter.stop_calls[0][2], "No-GPU stop-loss must pass stop_all_for_account=True")

    def test_warm_lease_heartbeat_skips_short_grace_and_clears_dead_session(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # Case A: grace_sec <= hb_gap * 1.25 -> no heartbeat sent
            adapter_a = _StubAdapter()
            mgr_a = H3JobManager(
                adapter=adapter_a,
                jobs_dir=tmp / "jobs_a",
                pro_post_idle_stop_sec=0.25,
                pro_warm_heartbeat_sec=240.0,
            )
            jid_a = "job_wl_short"
            mgr_a._jobs[jid_a] = {
                "job_id": jid_a,
                "mode": "pro",
                "active_runtime": {"account": "pro_a", "session_name": "s-short", "mode": "pro"},
                "touched_pro_sessions": [{"account": "pro_a", "session_name": "s-short"}],
                "warm_lease": {"active": True, "account": "pro_a", "session_name": "s-short", "remaining_sec": 1},
                "logs": [],
            }
            mgr_a._start_pro_warm_lease_watcher(jid_a)
            time.sleep(0.45)
            self.assertEqual(adapter_a.exec_calls, [], "Short grace period must not send warm heartbeats")

            # Case B: grace_sec > hb_gap * 1.25 and heartbeat fails -> immediately mark dead & clear active_runtime
            adapter_b = _StubAdapter()
            hb_called = threading.Event()

            def fail_hb(**kwargs):
                hb_called.set()
                raise BridgeAdapterError("runtime recycled", code="session_not_found")

            adapter_b.exec_code = fail_hb
            mgr_b = H3JobManager(
                adapter=adapter_b,
                jobs_dir=tmp / "jobs_b",
                pro_post_idle_stop_sec=3.0,
                pro_warm_heartbeat_sec=0.1,
            )
            jid_b = "job_wl_hb"
            mgr_b._jobs[jid_b] = {
                "job_id": jid_b,
                "mode": "pro",
                "active_runtime": {"account": "pro_a", "session_name": "s-hb", "mode": "pro"},
                "touched_pro_sessions": [{"account": "pro_a", "session_name": "s-hb"}],
                "warm_lease": {"active": True, "account": "pro_a", "session_name": "s-hb", "remaining_sec": 3},
                "logs": [],
            }
            mgr_b._start_pro_warm_lease_watcher(jid_b)
            self.assertTrue(hb_called.wait(2.0), "Expected warm-lease heartbeat to fire")
            time.sleep(0.15)
            jb = mgr_b.get_job(jid_b)
            self.assertFalse(jb["warm_lease"]["active"])
            self.assertEqual(jb["warm_lease"]["remaining_sec"], 0)
            self.assertIsNone(jb["active_runtime"])
            self.assertEqual(jb["touched_pro_sessions"], [])
            self.assertEqual(adapter_b.stop_calls, [], "Dead heartbeat should exit without waiting for expiry stop")

    def test_cleanup_remote_step_invoked_after_download_and_guards_path(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            adapter = _StubAdapter()
            mgr = _make_manager(tmp, adapter)
            jid = "job_cleanup_1"
            mgr._jobs[jid] = {
                "job_id": jid,
                "mode": "free",
                "gpu": "T4",
                "high_mem": False,
                "accounts": ["free_a"],
                "drive_cache": False,
                "auto_preview": False,
                "logs": [],
            }

            # Direct path safety guard: non-h3_jobs path must be ignored
            mgr._cleanup_remote_step(jid, "free_a", "s1", "/etc/passwd")
            self.assertEqual(adapter.exec_calls, [])

            # Full _execute_on_session done path invokes shutil.rmtree on /content/h3_jobs/<job>/<step>
            out_mp4 = tmp / "out.mp4"

            def fake_exec(**kwargs):
                adapter.exec_calls.append(kwargs)
                code = str(kwargs.get("code") or "")
                if "pid_alive" in code:
                    return {"stdout": json.dumps({"stage": "done", "step_pct": 100}) + "\n"}
                if "LAUNCHED_PID" in code:
                    return {"stdout": "LAUNCHED_PID:999\n"}
                return {"stdout": "OK\n"}

            def fake_download(**kwargs):
                Path(kwargs["local_path"]).write_bytes(b"0" * 2048)
                return {"ok": True}

            adapter.exec_code = fake_exec
            adapter.upload_file = lambda **kwargs: {"ok": True}
            adapter.download_file = fake_download

            cancel_ev = threading.Event()
            with mock.patch.object(cancel_ev, "wait", return_value=False):
                acct, sess = mgr._execute_on_session(
                    job_id=jid,
                    acct="free_a",
                    sess="s1",
                    mode="free",
                    gpu="T4",
                    high_mem=False,
                    step_tag="act_1",
                    spec={},
                    local_out_mp4=out_mp4,
                    uploads=[],
                    cancel_ev=cancel_ev,
                )
            self.assertEqual((acct, sess), ("free_a", "s1"))
            cleanup_cmds = [c.get("code", "") for c in adapter.exec_calls if "shutil.rmtree" in str(c.get("code", ""))]
            self.assertEqual(len(cleanup_cmds), 1)
            self.assertIn(f"/content/h3_jobs/{jid}/act_1", cleanup_cmds[0])

    def test_jm_drive_validate_clip_integrity_safe_when_job_manager_not_in_sys_modules(self):
        import jm_drive

        with tempfile.TemporaryDirectory() as td:
            clip = Path(td) / "dummy.mp4"
            frame = Path(td) / "frame.png"
            clip.write_bytes(b"0" * 32768)
            saved_jm = sys.modules.pop("job_manager", None)

            def fake_extract(_src, dst):
                Path(dst).write_bytes(b"P" * 256)
                return Path(dst)

            try:
                with mock.patch.object(
                    jm_drive, "probe_media", return_value={"ok": True, "duration": 5.0, "width": 1280, "height": 720}
                ), mock.patch.object(jm_drive, "extract_last_frame", side_effect=fake_extract):
                    ok, info = jm_drive.DriveCacheMixin._validate_clip_integrity(clip, frame)
            finally:
                if saved_jm is not None:
                    sys.modules["job_manager"] = saved_jm
            self.assertTrue(ok, info)

    # ---------------------------------------------------------
    # 8. Multi-round audit: zombie ('Z') check, prewarm crash guard & bounded upload reads
    # ---------------------------------------------------------
    def test_remote_exec_launch_and_poll_handle_zombie_and_installing(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            adapter = _StubAdapter()
            mgr = _make_manager(tmp, adapter)
            jid = "job_zombie_check"
            mgr._jobs[jid] = {
                "job_id": jid,
                "mode": "free",
                "gpu": "T4",
                "high_mem": False,
                "accounts": ["free_a"],
                "drive_cache": False,
                "auto_preview": False,
                "logs": [],
            }
            seen_codes = []

            def fake_exec(**kwargs):
                code = str(kwargs.get("code") or "")
                seen_codes.append(code)
                if "pid_alive" in code:
                    return {"stdout": json.dumps({"stage": "installing", "pid": 777, "pid_alive": False}) + "\n"}
                return {"stdout": json.dumps({"pid": 777, "reattached": False}) + "\n"}

            adapter.exec_code = fake_exec
            adapter.upload_file = lambda **kwargs: {"ok": True}
            cancel_ev = threading.Event()
            with mock.patch.object(cancel_ev, "wait", return_value=False):
                with self.assertRaises(RuntimeError):
                    mgr._execute_on_session(
                        job_id=jid,
                        acct="free_a",
                        sess="s1",
                        mode="free",
                        gpu="T4",
                        high_mem=False,
                        step_tag="audition",
                        spec={},
                        local_out_mp4=tmp / "out.mp4",
                        uploads=[],
                        cancel_ev=cancel_ev,
                    )
            launch_codes = [c for c in seen_codes if "reattached" in c]
            poll_codes = [c for c in seen_codes if "pid_alive" in c]
            self.assertTrue(launch_codes)
            self.assertTrue(poll_codes)
            self.assertIn("'installing'", launch_codes[0])
            self.assertIn("parts[0] == 'Z'", launch_codes[0])
            self.assertIn("parts[0] == 'Z'", poll_codes[0])

    def test_prewarm_worker_crash_marks_failed_instead_of_fake_completed(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            adapter = _StubAdapter()
            adapter.upload_file = lambda **kwargs: {"ok": True}
            adapter.prepare_drive_cache = lambda **kwargs: {
                "enabled": True,
                "account": "free_a",
                "access_token": "tok",
                "root_folder_id": "r1",
                "ckpts_folder_id": "c1",
                "jobs_folder_id": "j1",
                "allow_ckpt_cache": True,
            }

            def fake_exec(**kwargs):
                code = str(kwargs.get("code") or "")
                if "LAUNCHED:" in code:
                    return {"stdout": "LAUNCHED:555\n"}
                if "prewarm_status.json" in code:
                    return {"stdout": json.dumps({"alive": False, "status": {"stage": "running"}}) + "\n"}
                return {"stdout": "cpu_ready\n"}

            adapter.exec_code = fake_exec
            mgr = _make_manager(tmp, adapter)
            mgr.drive_upload_poll_sec = 0.02
            jid = "job_prewarm_crash"
            mgr._jobs[jid] = {
                "job_id": jid,
                "job_type": "drive_prewarm",
                "mode": "free",
                "gpu": "CPU",
                "accounts": ["free_a"],
                "preset_key": "quality_480p",
                "target_gpu": "A100",
                "state": "running",
                "logs": [],
            }
            mgr._cancel_events[jid] = threading.Event()
            mgr._run_drive_prewarm_worker(jid)
            j = mgr.get_job(jid)
            self.assertEqual(j["state"], "failed")
            self.assertIn("意外中止", j["error"])

    def test_main_upload_reads_are_bounded(self):
        main_src = (SRC_DIR / "main.py").read_text(encoding="utf-8")
        self.assertNotIn("await source_video.read()", main_src)
        self.assertNotIn("await ref_image.read()", main_src)
        self.assertNotIn("await bgm_audio.read()", main_src)
        self.assertNotIn("await rf.read()", main_src)
        self.assertIn("await source_video.read(max_bytes + 1)", main_src)

    def test_normalize_effective_high_mem_omits_high_mem_for_g4_h100_l4(self):
        import types
        import bridge_adapter

        for gpu in ("G4", "H100", "L4", "g4", "h100"):
            self.assertFalse(
                bridge_adapter.normalize_effective_high_mem(gpu, True),
                f"{gpu} should omit redundant high_mem",
            )
        for gpu in ("A100", "T4", "CPU", None, ""):
            self.assertTrue(bridge_adapter.normalize_effective_high_mem(gpu, True))
            self.assertFalse(bridge_adapter.normalize_effective_high_mem(gpu, False))

        # Verify create_runtime & exec_code normalize high_mem before calling colab-bridge
        captured = []
        adapter = bridge_adapter.ColabBridgeAdapter.__new__(bridge_adapter.ColabBridgeAdapter)
        adapter._should_use_official_mcp = lambda _acct: False
        adapter._call = lambda action, params, timeout_sec=60.0: (captured.append((action, dict(params))) or {"ok": True})

        adapter.create_runtime(account="pro_acct", session_name="s1", gpu="G4", high_mem=True)
        adapter.create_runtime(account="pro_acct", session_name="s2", gpu="H100", high_mem=True)
        adapter.create_runtime(account="pro_acct", session_name="s3", gpu="A100", high_mem=True)
        adapter.exec_code(account="pro_acct", session_name="s1", code="print(1)", gpu="H100", high_mem=True)

        self.assertEqual(captured[0][1]["high_mem"], False)
        self.assertEqual(captured[1][1]["high_mem"], False)
        self.assertEqual(captured[2][1]["high_mem"], True)
        self.assertEqual(captured[3][1]["high_mem"], False)

        # Verify MCP fallback spec name omits -highmem for G4/H100/L4
        adapter._mcp_lock = threading.Lock()
        adapter._mcp_specs_cache = {}
        fake_client = types.SimpleNamespace(list_runtime_specs=lambda: [])
        self.assertEqual(adapter._resolve_mcp_runtime_spec(fake_client, "pro_acct", "G4", True), "runtimeSpecs/g4")
        self.assertEqual(adapter._resolve_mcp_runtime_spec(fake_client, "pro_acct", "H100", True), "runtimeSpecs/h100")
        self.assertEqual(adapter._resolve_mcp_runtime_spec(fake_client, "pro_acct", "A100", True), "runtimeSpecs/a100-highmem")

    def test_app_js_splits_a100_40g_80g_ccu_rates_and_guards_high_mem_only_gpus(self):
        app_js = (SRC_DIR / "static" / "app.js").read_text(encoding="utf-8")
        self.assertIn("HIGH_MEM_ONLY_PRO_GPUS", app_js)
        self.assertIn("A100_40G", app_js)
        self.assertIn("A100_80G", app_js)
        self.assertIn("resolveProCcuRate", app_js)
        self.assertIn("速率未知", app_js)

    def test_mcp_and_acquire_error_reason_classification(self):
        import bridge_adapter
        import colab_mcp_client
        import jm_common

        # 1) Official MCP error code classifier separates ErrorInfo reasons under FAILED_PRECONDITION
        self.assertEqual(
            colab_mcp_client._classify_mcp_error_code("FAILED_PRECONDITION [NO_RUNTIMES] no capacity"),
            "NO_RUNTIMES",
        )
        self.assertEqual(
            colab_mcp_client._classify_mcp_error_code("FAILED_PRECONDITION [TOO_MANY_ACTIVE_RUNTIMES] limit reached"),
            "TOO_MANY_ACTIVE_RUNTIMES",
        )
        self.assertEqual(
            colab_mcp_client._classify_mcp_error_code("FAILED_PRECONDITION [QUOTA_EXCEEDED_USAGE_TIME] usage limit"),
            "QUOTA_EXCEEDED_USAGE_TIME",
        )
        self.assertEqual(
            colab_mcp_client._classify_mcp_error_code("PERMISSION_DENIED [DENYLISTED] account restricted"),
            "DENYLISTED",
        )

        # Business reasons must NOT trigger MCP -> legacy fallback
        for code in ("NO_RUNTIMES", "TOO_MANY_ACTIVE_RUNTIMES", "QUOTA_EXCEEDED_USAGE_TIME", "DENYLISTED"):
            err = colab_mcp_client.ColabMCPError(f"FAILED_PRECONDITION [{code}]", code=code)
            self.assertFalse(bridge_adapter.ColabBridgeAdapter._is_mcp_fallback_error(err), code)

        # 2) Acquire error classifier & failover / non-retryable helpers
        self.assertEqual(
            jm_common._classify_acquire_error("FAILED_PRECONDITION [NO_RUNTIMES] out of stock", "NO_RUNTIMES"),
            "transient",
        )
        self.assertEqual(
            jm_common._classify_acquire_error("FAILED_PRECONDITION [TOO_MANY_ACTIVE_RUNTIMES]", "TOO_MANY_ACTIVE_RUNTIMES"),
            "too_many",
        )
        self.assertEqual(
            jm_common._classify_acquire_error("FAILED_PRECONDITION [QUOTA_EXCEEDED_USAGE_TIME]", "QUOTA_EXCEEDED_USAGE_TIME"),
            "quota",
        )
        self.assertEqual(
            jm_common._classify_acquire_error("PERMISSION_DENIED [DENYLISTED]", "DENYLISTED"),
            "fatal",
        )
        self.assertTrue(jm_common._is_failover_error("FAILED_PRECONDITION [NO_RUNTIMES]", "NO_RUNTIMES"))
        self.assertFalse(jm_common._is_failover_error("PERMISSION_DENIED [DENYLISTED]", "DENYLISTED"))
        self.assertTrue(jm_common._is_non_retryable_remote_error("PERMISSION_DENIED [DENYLISTED]", "DENYLISTED"))

    def test_pro_watchdog_no_runtimes_not_misclassified_as_412(self):
        from colab_mcp_client import ColabMCPError

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            adapter = _StubAdapter()
            adopt_calls = []

            def spy_adopt(**kwargs):
                adopt_calls.append(dict(kwargs))
                return {"adopted": False}

            adapter.adopt_runtime = spy_adopt
            attempts = {"n": 0}

            def fake_exec(**kwargs):
                attempts["n"] += 1
                if attempts["n"] == 1:
                    raise ColabMCPError("FAILED_PRECONDITION [NO_RUNTIMES] no L4 available", code="NO_RUNTIMES")
                return {"stdout": json.dumps({"ready": True, "has_gpu": True, "gpus": ["GPU 0: L4"]}) + "\n"}

            adapter.exec_code = fake_exec
            mgr = _make_manager(tmp, adapter)
            mgr.pro_goal_wait_schedule_sec = (0.01,)
            jid = "job_pro_no_runtimes"
            mgr._jobs[jid] = {
                "job_id": jid,
                "mode": "pro",
                "gpu": "L4",
                "high_mem": False,
                "accounts": ["pro_a"],
                "account_tiers": {"pro_a": "pro"},
                "active_runtime": None,
                "touched_pro_sessions": [],
                "gpu_wait": {},
                "goal_stats": {},
                "logs": [],
            }
            with mock.patch.object(mgr, "_execute_on_session", return_value=("pro_a", "h3-pro-1")):
                acct, _ = mgr._run_pro_with_goal_watchdog(
                    job_id=jid,
                    step_tag="audition",
                    spec={},
                    local_out_mp4=tmp / "out.mp4",
                    uploads=[],
                    cancel_ev=threading.Event(),
                )
            self.assertEqual(acct, "pro_a")
            self.assertEqual(attempts["n"], 2)
            self.assertEqual(adopt_calls, [], "NO_RUNTIMES must not trigger 412 adopt_runtime")
            self.assertEqual(mgr._jobs[jid].get("gpu_wait", {}).get("blocked_412_accounts", []), [])

            # DENYLISTED must fail fast without retrying
            def exec_denylisted(**kwargs):
                raise ColabMCPError("PERMISSION_DENIED [DENYLISTED] restricted", code="DENYLISTED")

            adapter.exec_code = exec_denylisted
            with self.assertRaises(RuntimeError) as ctx:
                mgr._run_pro_with_goal_watchdog(
                    job_id=jid,
                    step_tag="audition",
                    spec={},
                    local_out_mp4=tmp / "out2.mp4",
                    uploads=[],
                    cancel_ev=threading.Event(),
                )
            self.assertIn("确定性错误", str(ctx.exception))

    def test_resolve_mcp_runtime_spec_skips_ineligible_specs(self):
        import types
        import bridge_adapter

        adapter = bridge_adapter.ColabBridgeAdapter.__new__(bridge_adapter.ColabBridgeAdapter)
        adapter._mcp_lock = threading.Lock()
        adapter._mcp_specs_cache = {}
        fake_specs = [
            {"name": "runtimeSpecs/a100-highmem", "key": {"accelerator": "A100", "shape": "SHAPE_HIGHMEM"}, "eligible": False},
            {"name": "runtimeSpecs/a100", "key": {"accelerator": "A100", "shape": "SHAPE_STANDARD"}, "eligible": True},
            {"name": "runtimeSpecs/t4", "key": {"accelerator": "T4", "shape": "SHAPE_STANDARD"}},
        ]
        fake_client = types.SimpleNamespace(list_runtime_specs=lambda: fake_specs)

        # Ineligible A100 HIGHMEM is skipped in favor of eligible A100 standard
        self.assertEqual(
            adapter._resolve_mcp_runtime_spec(fake_client, "pro_a", "A100", True),
            "runtimeSpecs/a100",
        )
        # Specs without an `eligible` key remain accepted for backward compatibility
        self.assertEqual(
            adapter._resolve_mcp_runtime_spec(fake_client, "pro_a", "T4", False),
            "runtimeSpecs/t4",
        )


if __name__ == "__main__":
    unittest.main()
