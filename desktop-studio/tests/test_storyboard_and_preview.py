from __future__ import annotations

import base64
import contextlib
import io
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import remote_worker
from job_manager import H3JobManager


def _make_png_bytes(color=(220, 80, 40), size=(64, 36)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


class _FakeAdapter:
    def __init__(self) -> None:
        self.exec_calls = []
        self.upload_calls = []
        self.download_calls = []
        self.stop_calls = []

    def list_accounts(self, refresh_usage: bool = False):
        return {"accounts": [{"account": "free_a", "tier": "free"}]}

    def stop_runtime(self, *, account: str, session_name: str = "", stop_all_for_account: bool = False):
        self.stop_calls.append((account, session_name, stop_all_for_account))
        return {"ok": True}

    def exec_code(self, **kwargs):
        self.exec_calls.append(kwargs)
        return {"stdout": "ready\n"}

    def upload_file(self, **kwargs):
        self.upload_calls.append(kwargs)
        return {"ok": True}

    def download_file(self, **kwargs):
        self.download_calls.append(kwargs)
        lp = Path(kwargs["local_path"])
        lp.parent.mkdir(parents=True, exist_ok=True)
        if lp.suffix.lower() == ".png":
            lp.write_bytes(_make_png_bytes())
        else:
            lp.write_bytes(b"\x00" * 4096)
        return {"ok": True}


class StoryboardAndPreviewTests(unittest.TestCase):
    # ---------------------------------------------------------
    # 1. 4-Frame Live Preview Splitting (remote_worker.py)
    # ---------------------------------------------------------
    def test_split_and_save_preview_frames_from_wan2gp_horizontal_strip(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # Simulate Wan2GP wgp.py generate_preview: 1x4 horizontal strip (1422x200)
            strip = Image.new("RGB", (1420, 200))
            colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]
            for i, col in enumerate(colors):
                strip.paste(Image.new("RGB", (355, 200), col), (i * 355, 0))

            prev_path = tmp / "live_preview.jpg"
            cnt = remote_worker._save_preview_frames(strip, prev_path, expected_count=4)
            self.assertEqual(cnt, 4)
            self.assertTrue(prev_path.is_file())
            self.assertTrue((tmp / "live_preview_meta.json").is_file())
            for i in range(4):
                fp = tmp / f"live_preview_{i}.jpg"
                self.assertTrue(fp.is_file())
                with Image.open(fp) as im:
                    w, h = im.size
                    self.assertEqual((w, h), (355, 200))
            # Also verify auto-detection when expected_count=0 (aspect ratio fallback)
            frames_auto = remote_worker._split_preview_frames(strip, expected_count=0)
            self.assertEqual(len(frames_auto), 4)

    def test_live_preview_polling_and_fetch_now_store_four_frames(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            adapter = _FakeAdapter()
            mgr = H3JobManager(adapter=adapter, jobs_dir=tmp / "jobs")
            jid = "job_lp4"
            mgr._jobs[jid] = {
                "job_id": jid,
                "state": "running",
                "active_runtime": {"account": "free_a", "session_name": "s1", "mode": "free"},
                "remote_preview_path": "/content/h3_jobs/job_lp4/act_01/live_preview.jpg",
                "last_preview_fetch_ts": 0.0,
                "logs": [],
            }
            fake_jpgs = [base64.b64encode(_make_png_bytes((i * 50, 100, 200))).decode("ascii") for i in range(4)]
            adapter.exec_code = lambda **kwargs: {
                "stdout": json.dumps({"frames_b64": fake_jpgs, "mtime": 1700000123.0}) + "\n"
            }
            res = mgr.fetch_live_preview_now(jid)
            self.assertTrue(res["ok"])
            self.assertEqual(len(res["frames"]), 4)
            j = mgr.get_job(jid)
            self.assertEqual(len(j["live_preview_frames"]), 4)
            for idx in range(4):
                self.assertTrue((tmp / "jobs" / jid / "live" / f"live_preview_{idx}.jpg").is_file())

    # ---------------------------------------------------------
    # 2. MiniMax-H3 Native Still-Image Mode (image_mode=1) & Ref2VA Fix
    # ---------------------------------------------------------
    def test_build_wan2gp_task_still_image_mode_and_ref2va_no_setting_lock(self):
        hw_t4 = {"gpu_name": "T4", "vram_gb": 15.0, "precision": "fp16", "profile": 5, "attention": "sdpa"}
        # T2I batch_size=4
        t_t2i = remote_worker.build_wan2gp_task(
            scene_lock="Anime girl with orange twin-tails",
            action_text="Clear character turnaround portrait",
            preset_key="balanced",
            num_frames=1,
            seed=42,
            compute_mode="free",
            hw=hw_t4,
            image_mode=1,
            batch_size=4,
        )
        self.assertEqual(t_t2i["image_mode"], 1)
        self.assertEqual(t_t2i["batch_size"], 4)
        self.assertEqual(t_t2i["video_length"], 1)
        self.assertEqual(t_t2i["multi_prompts_gen_type"], "FG")
        self.assertNotIn("sliding_window_size", t_t2i)
        self.assertNotIn("overall_soundscape", t_t2i["prompt"])

        # Ref2Img single storyboard keyframe (multi-model unlocked / Pro Ref2VA path)
        t_ref2img = remote_worker.build_wan2gp_task(
            scene_lock="Anime girl with orange twin-tails",
            action_text="Act 1 opening wide shot on stage",
            preset_key="balanced",
            num_frames=1,
            seed=100,
            image_refs=["/content/h3_jobs/j1/storyboard_anchor.png"],
            compute_mode="free",
            hw=hw_t4,
            image_mode=1,
            batch_size=1,
            lock_single_model=False,
        )
        self.assertEqual(t_ref2img["image_mode"], 1)
        self.assertEqual(t_ref2img["image_refs"], ["/content/h3_jobs/j1/storyboard_anchor.png"])
        self.assertIn("<Picture 1>", t_ref2img["prompt"])
        self.assertNotIn("and setting in <Picture", t_ref2img["prompt"])

        # Standard Ref2VA video prompt no longer locks audition setting
        t_vid = remote_worker.build_wan2gp_task(
            scene_lock="Anime girl",
            action_text="Walks into a new rooftop garden",
            preset_key="balanced",
            num_frames=124,
            seed=99,
            image_start="/content/a.png",
            image_refs=["/content/anchor.png"],
            compute_mode="free",
            hw=hw_t4,
        )
        self.assertNotIn("and setting in <Picture", t_vid["prompt"])

    # ---------------------------------------------------------
    # 3. Full 3-Stage Storyboard-First Pipeline (T2I -> Keyframes -> FL2VA)
    # ---------------------------------------------------------
    def test_full_three_stage_storyboard_pipeline_uses_fl2va_without_forced_audition_ref(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            adapter = _FakeAdapter()
            mgr = H3JobManager(adapter=adapter, jobs_dir=tmp / "jobs")
            recorded_specs = []

            def fake_run_clip(*, job_id, step_tag, spec, local_out_mp4, uploads, cancel_ev, progress_span=(0.0, 100.0)):
                recorded_specs.append((step_tag, dict(spec)))
                local_out_mp4.parent.mkdir(parents=True, exist_ok=True)
                if int(spec.get("image_mode") or 0) > 0:
                    bs = max(1, int(spec.get("batch_size") or 1))
                    for i in range(bs):
                        (local_out_mp4.parent / f"still_{i:02d}.png").write_bytes(_make_png_bytes((40 + i * 40, 120, 200)))
                    if not local_out_mp4.is_file():
                        local_out_mp4.write_bytes(_make_png_bytes())
                else:
                    local_out_mp4.write_bytes(b"\x00" * 4096)
                return "free_a", "s1"

            def wait_state(jid: str, target_state: str, timeout: float = 5.0):
                deadline = time.monotonic() + timeout
                while time.monotonic() < deadline:
                    j = mgr.get_job(jid)
                    if j and j["state"] == target_state:
                        return j
                    time.sleep(0.03)
                raise AssertionError(f"Timed out waiting for {target_state}; got {mgr.get_job(jid)}")

            with mock.patch.object(mgr, "_run_remote_single_clip", side_effect=fake_run_clip), mock.patch.object(
                mgr, "_validate_clip_integrity", return_value=(False, "")
            ), mock.patch.object(mgr, "_start_anchor_watcher"), mock.patch(
                "job_manager.probe_media", return_value={"ok": True, "duration": 15.0, "width": 832, "height": 480}
            ), mock.patch(
                "job_manager.extract_preview_frames", return_value=[]
            ), mock.patch(
                "job_manager.merge_acts_seamless",
                side_effect=lambda acts, out_mp4, **kw: (Path(out_mp4).parent.mkdir(parents=True, exist_ok=True), Path(out_mp4).write_bytes(b"\x00" * 8192))[1],
            ):
                # Stage 1: T2I character audition (30s = 2 acts -> 3 chained keyframes)
                job = mgr.create_and_start_job(
                    mode="free",
                    accounts=["free_a"],
                    account_tiers={"free_a": "free"},
                    gpu="T4",
                    high_mem=False,
                    duration_sec=30,
                    preset_key="balanced",
                    scene_lock="Anime girl with orange twin-tails in red outfit",
                    acts=["Stage entrance spin", "Final jump pose on stage"],
                    audition_mode="t2i",
                    use_storyboard=True,
                    drive_cache=False,
                )
                jid = job["job_id"]
                j1 = wait_state(jid, "awaiting_anchor")
                self.assertEqual(j1["audition"]["mode"], "t2i")
                self.assertEqual(len(j1["audition"]["frames"]), 4)
                self.assertEqual(recorded_specs[0][0], "audition_t2i")
                self.assertEqual(recorded_specs[0][1]["image_mode"], 1)
                self.assertEqual(recorded_specs[0][1]["batch_size"], 4)

                # Stage 2: Generate chained Start/End storyboard keyframes
                mgr.continue_production(jid, anchor_choice="cand_1", generate_storyboard=True)
                j2 = wait_state(jid, "awaiting_storyboard")
                kfs = j2["storyboard"]["keyframes"]
                self.assertEqual(len(kfs), j2["num_acts"] + 1)

                # Single-keyframe regenerate & upload
                mgr.regenerate_storyboard_keyframe(jid, 1, prompt="Custom mid transition pose", seed=999)
                j2r = wait_state(jid, "awaiting_storyboard")
                self.assertEqual(j2r["storyboard"]["keyframes"][1]["prompt"], "Custom mid transition pose")
                self.assertEqual(j2r["storyboard"]["keyframes"][1]["seed"], 999)

                j2u = mgr.upload_storyboard_keyframe(jid, 0, "custom_start.png", _make_png_bytes((10, 200, 10)))
                self.assertEqual(j2u["storyboard"]["keyframes"][0]["status"], "done")

                # Stage 3: Confirm storyboard -> FL2VA First-Last Frame production
                mgr.confirm_storyboard_and_produce(jid)
                j3 = wait_state(jid, "completed")
                self.assertTrue(j3["storyboard"]["confirmed"])

                act_specs = [(tag, sp) for tag, sp in recorded_specs if tag.startswith("act_")]
                self.assertEqual(len(act_specs), j3["num_acts"])
                for tag, sp in act_specs:
                    self.assertTrue(sp["image_start"], f"{tag} missing image_start")
                    if int(sp.get("num_frames") or 0) <= 124:
                        self.assertTrue(sp["image_end"], f"{tag} single-window missing image_end")
                    else:
                        self.assertEqual(sp["image_end"], "", f"{tag} PW multi-window must disable image_end to prevent freeze")
                    self.assertEqual(sp["image_refs"], [], f"{tag} must NOT force audition anchor into image_refs")

    # ---------------------------------------------------------
    # 4. Non-Storyboard Fallback Act 1 Does Not Duplicate Anchor Ref
    # ---------------------------------------------------------
    def test_non_storyboard_act1_uses_image_start_without_duplicate_image_refs(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            adapter = _FakeAdapter()
            mgr = H3JobManager(adapter=adapter, jobs_dir=tmp / "jobs")
            act_specs = []

            def fake_run_clip(*, job_id, step_tag, spec, local_out_mp4, uploads, cancel_ev, progress_span=(0.0, 100.0)):
                if step_tag.startswith("act_"):
                    act_specs.append((step_tag, dict(spec)))
                local_out_mp4.parent.mkdir(parents=True, exist_ok=True)
                local_out_mp4.write_bytes(b"\x00" * 4096)
                return "free_a", "s1"

            with mock.patch.object(mgr, "_run_remote_single_clip", side_effect=fake_run_clip), mock.patch.object(
                mgr, "_validate_clip_integrity", return_value=(False, "")
            ), mock.patch(
                "job_manager.probe_media", return_value={"ok": True, "duration": 15.0, "width": 832, "height": 480}
            ), mock.patch(
                "job_manager.extract_preview_frames", return_value=[]
            ), mock.patch(
                "job_manager.merge_acts_seamless",
                side_effect=lambda acts, out_mp4, **kw: (Path(out_mp4).parent.mkdir(parents=True, exist_ok=True), Path(out_mp4).write_bytes(b"\x00" * 8192))[1],
            ):
                job = mgr.create_and_start_job(
                    mode="free",
                    accounts=["free_a"],
                    account_tiers={"free_a": "free"},
                    gpu="T4",
                    high_mem=False,
                    duration_sec=15,
                    preset_key="balanced",
                    scene_lock="Anime girl",
                    acts=["Dance cleanly"],
                    skip_audition=True,
                    user_ref=("ref.png", _make_png_bytes()),
                    drive_cache=False,
                )
                jid = job["job_id"]
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    if mgr.get_job(jid)["state"] == "completed":
                        break
                    time.sleep(0.03)
                self.assertEqual(mgr.get_job(jid)["state"], "completed")
                self.assertEqual(len(act_specs), 1)
                self.assertTrue(act_specs[0][1]["image_start"].endswith("anchor_ref.png"))
                self.assertEqual(act_specs[0][1]["image_refs"], [])

    # ---------------------------------------------------------
    # 5. Frontend Assets Check
    # ---------------------------------------------------------
    def test_frontend_includes_four_frame_preview_and_storyboard_controls(self):
        html = (SRC_DIR / "static" / "index.html").read_text(encoding="utf-8")
        js = (SRC_DIR / "static" / "app.js").read_text(encoding="utf-8")
        for marker in ("livePreviewControls", "btnPreviewAutoplay", "auditionModeSelect", "useStoryboardCheck", "btnContinueStoryboard", "storyboardPanel", "btnConfirmStoryboard"):
            self.assertIn(marker, html)
            self.assertIn(marker, js)

    # ---------------------------------------------------------
    # 6. P0/P1 Storyboard Hardening: Single-Process Batch, Checkpoint Resume,
    #    Adjacent Ref, Pro Watchdog on Regen Failure, Cancel & Reload Recovery
    # ---------------------------------------------------------
    def test_storyboard_single_process_batch_checkpoint_resume_and_adjacent_ref(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            adapter = _FakeAdapter()
            mgr = H3JobManager(adapter=adapter, jobs_dir=tmp / "jobs")
            calls = []

            def fake_run_clip(*, job_id, step_tag, spec, local_out_mp4, uploads, cancel_ev, progress_span=(0.0, 100.0)):
                calls.append((step_tag, dict(spec), list(uploads)))
                local_out_mp4.parent.mkdir(parents=True, exist_ok=True)
                n_out = len(spec.get("batch_tasks") or []) or max(1, int(spec.get("batch_size") or 1))
                for i in range(n_out):
                    (local_out_mp4.parent / f"still_{i:02d}.png").write_bytes(_make_png_bytes((30 + i * 35, 110, 190)))
                return "free_a", "s1"

            jid = "job_sb_batch"
            job_dir = tmp / "jobs" / jid
            (job_dir / "input").mkdir(parents=True, exist_ok=True)
            (job_dir / "storyboard").mkdir(parents=True, exist_ok=True)
            anchor_p = job_dir / "input" / "anchor_ref.png"
            anchor_p.write_bytes(_make_png_bytes((200, 100, 50)))
            # Pre-seed kf_00.png as an existing local checkpoint
            kf0_p = job_dir / "storyboard" / "kf_00.png"
            kf0_p.write_bytes(_make_png_bytes((10, 220, 10)))

            mgr._jobs[jid] = {
                "job_id": jid,
                "mode": "free",
                "gpu": "T4",
                "accounts": ["free_a"],
                "num_acts": 2,
                "seed": 42,
                "scene_lock": "Anime girl on rooftop",
                "acts_prompt": ["Turns toward sunset", "Raises hand to sky"],
                "preset_key": "balanced",
                "audition_preset": "balanced",
                "anchor_ref_path": str(anchor_p),
                "use_storyboard": True,
                "storyboard": {"keyframes": [], "confirmed": False},
                "drive_cache": False,
                "state": "running",
                "phase": "storyboard",
                "logs": [],
            }
            mgr._cancel_events[jid] = threading.Event()

            with mock.patch.object(mgr, "_run_remote_single_clip", side_effect=fake_run_clip), mock.patch.object(
                mgr, "_start_anchor_watcher"
            ):
                mgr._run_storyboard_worker(jid)

            # Single batched call for the 2 remaining keyframes (kf_00 skipped via checkpoint)
            self.assertEqual(len(calls), 1)
            step_tag, spec, uploads = calls[0]
            self.assertEqual(step_tag, "sb_batch_2")
            self.assertEqual(len(spec["batch_tasks"]), 2)
            # kf_01 must attach kf_00.png as Picture 2 alongside anchor_ref.png
            self.assertEqual(len(spec["batch_tasks"][0]["image_refs"]), 2)
            self.assertTrue(spec["batch_tasks"][0]["image_refs"][1].endswith("storyboard_prev_00.png"))
            self.assertTrue(any(str(u[0]) == str(kf0_p) for u in uploads))

            j_done = mgr.get_job(jid)
            self.assertEqual(j_done["state"], "awaiting_storyboard")
            self.assertEqual(len(j_done["storyboard"]["keyframes"]), 3)

            # Verify remote_worker.run_remote_spec writes a JSON list for >4 batch_tasks and saves all 5 PNGs
            rw_dir = tmp / "rw_batch"
            rw_dir.mkdir(parents=True, exist_ok=True)
            spec_p = rw_dir / "spec.json"
            status_p = rw_dir / "status.json"
            out_p = rw_dir / "still_00.png"
            spec_p.write_text(
                json.dumps(
                    {
                        "scene_lock": "Hero",
                        "action_text": "Default",
                        "preset_key": "balanced",
                        "compute_mode": "free",
                        "image_mode": 1,
                        "batch_size": 5,
                        "batch_tasks": [
                            {"action_text": f"Pose {i}", "seed": 100 + i, "image_mode": 1, "batch_size": 1, "num_frames": 1}
                            for i in range(5)
                        ],
                    }
                ),
                encoding="utf-8",
            )

            class _FakeProc:
                def __init__(self, wdir: Path) -> None:
                    r_fd, w_fd = os.pipe()
                    os.write(w_fd, b"100%|##########| 1/1\n")
                    os.close(w_fd)
                    self.stdout = os.fdopen(r_fd, "rb")
                    self._wdir = wdir
                def wait(self, timeout=None) -> int:
                    for i in range(5):
                        (self._wdir / f"gen_{i:02d}.png").write_bytes(_make_png_bytes((20 + i * 40, 80, 160)))
                    with contextlib.suppress(Exception):
                        self.stdout.close()
                    return 0

            hw_mock = {"supported": True, "gpu_name": "T4", "vram_gb": 15.0, "precision": "fp16", "profile": 5, "attention": "sdpa"}
            with mock.patch.object(remote_worker, "detect_runtime_hardware", return_value=hw_mock), mock.patch.object(
                remote_worker, "_ensure_wan2gp"
            ), mock.patch.object(
                remote_worker.subprocess, "Popen", side_effect=lambda *a, **kw: _FakeProc(rw_dir / "wgp_out")
            ):
                remote_worker.run_remote_spec(spec_p, status_p, out_p)

            written_tasks = json.loads((rw_dir / "wgp_task.json").read_text(encoding="utf-8"))
            self.assertIsInstance(written_tasks, list)
            self.assertEqual(len(written_tasks), 5)
            st_done = json.loads(status_p.read_text(encoding="utf-8"))
            self.assertEqual(st_done["stage"], "done")
            self.assertEqual(len(st_done["output_images"]), 5)
            mgr.shutdown()

    def test_storyboard_regen_failure_restarts_watchdog_cancel_stops_pro_and_missing_anchor_fails_cleanly(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            adapter = _FakeAdapter()
            mgr = H3JobManager(adapter=adapter, jobs_dir=tmp / "jobs")

            # Case 1: Regen failure restarts anchor watcher (Pro 180s stop protection)
            jid = "job_pro_regen_fail"
            job_dir = tmp / "jobs" / jid
            (job_dir / "input").mkdir(parents=True, exist_ok=True)
            (job_dir / "storyboard").mkdir(parents=True, exist_ok=True)
            anchor_p = job_dir / "input" / "anchor_ref.png"
            anchor_p.write_bytes(_make_png_bytes())
            mgr._jobs[jid] = {
                "job_id": jid,
                "mode": "pro",
                "gpu": "A100",
                "accounts": ["pro_a"],
                "num_acts": 2,
                "seed": 42,
                "scene_lock": "Hero",
                "preset_key": "balanced",
                "audition_preset": "balanced",
                "anchor_ref_path": str(anchor_p),
                "storyboard": {"keyframes": [{"index": 0, "prompt": "p0", "seed": 1, "status": "done"}], "confirmed": False},
                "_pending_kf_regen": {"index": 0, "prompt": "p0 new", "seed": 2},
                "active_runtime": {"account": "pro_a", "session_name": "s_pro", "mode": "pro"},
                "touched_pro_sessions": [{"account": "pro_a", "session_name": "s_pro"}],
                "state": "running",
                "phase": "storyboard_regen",
                "logs": [],
            }
            mgr._cancel_events[jid] = threading.Event()

            with mock.patch.object(mgr, "_run_remote_single_clip", side_effect=RuntimeError("transient 503")), mock.patch.object(
                mgr, "_start_anchor_watcher"
            ) as mock_watch:
                mgr._run_storyboard_regen_worker(jid)
                self.assertEqual(mgr.get_job(jid)["state"], "awaiting_storyboard")
                mock_watch.assert_called_once_with(jid)

            # Case 2: Regen cancel (InterruptedError) stops Pro runtime cleanly
            mgr._jobs[jid]["state"] = "running"
            mgr._jobs[jid]["_pending_kf_regen"] = {"index": 0, "prompt": "p0", "seed": 3}
            with mock.patch.object(mgr, "_run_remote_single_clip", side_effect=InterruptedError("cancelled")), mock.patch.object(
                mgr, "_stop_all_pro_sessions_for_job"
            ) as mock_stop:
                mgr._run_storyboard_regen_worker(jid)
                self.assertEqual(mgr.get_job(jid)["state"], "cancelled")
                mock_stop.assert_called_once_with(jid)

            # Case 3: Missing anchor in _run_storyboard_worker fails cleanly and stops Pro
            jid2 = "job_pro_no_anchor"
            (tmp / "jobs" / jid2).mkdir(parents=True, exist_ok=True)
            mgr._jobs[jid2] = {
                "job_id": jid2,
                "mode": "pro",
                "gpu": "A100",
                "accounts": ["pro_a"],
                "num_acts": 2,
                "seed": 42,
                "scene_lock": "Hero",
                "acts_prompt": ["Act 1", "Act 2"],
                "preset_key": "balanced",
                "audition_preset": "balanced",
                "anchor_ref_path": str(tmp / "jobs" / jid2 / "input" / "missing.png"),
                "storyboard": {"keyframes": [], "confirmed": False},
                "drive_cache": False,
                "state": "running",
                "phase": "storyboard",
                "logs": [],
            }
            mgr._cancel_events[jid2] = threading.Event()
            with mock.patch.object(mgr, "_stop_all_pro_sessions_for_job") as mock_stop2:
                mgr._run_storyboard_worker(jid2)
                self.assertEqual(mgr.get_job(jid2)["state"], "failed")
                mock_stop2.assert_called_once_with(jid2)
            mgr.shutdown()

    def test_resume_job_and_reload_preserve_storyboard_phase_and_root_head_200(self):
        from fastapi.testclient import TestClient
        from main import create_app

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            jobs_root = tmp / "jobs"
            jid = "job_goal_sb_reload"
            jdir = jobs_root / jid
            (jdir / "input").mkdir(parents=True, exist_ok=True)
            anchor_p = jdir / "input" / "anchor_ref.png"
            anchor_p.write_bytes(_make_png_bytes())
            (jdir / "job.json").write_text(
                json.dumps(
                    {
                        "job_id": jid,
                        "mode": "free",
                        "gpu": "T4",
                        "accounts": ["free_a"],
                        "account_tiers": {"free_a": "free"},
                        "goal_mode": True,
                        "goal_auto_anchor": True,
                        "use_storyboard": True,
                        "storyboard": {"keyframes": [], "confirmed": False},
                        "anchor_ref_path": str(anchor_p),
                        "num_acts": 2,
                        "duration_sec": 30,
                        "preset_key": "balanced",
                        "phase": "audition",
                        "state": "awaiting_storyboard",
                        "acts": [{"act_index": 1, "status": "pending"}, {"act_index": 2, "status": "pending"}],
                        "logs": [],
                    }
                ),
                encoding="utf-8",
            )
            adapter = _FakeAdapter()
            mgr = H3JobManager(adapter=adapter, jobs_dir=jobs_root)
            reloaded = mgr.get_job(jid)
            self.assertEqual(reloaded["state"], "paused")
            self.assertTrue(reloaded["auto_resume_pending"])

            launched = []
            with mock.patch.object(mgr, "_launch_phase_thread", side_effect=lambda _jid, ph: launched.append(ph)):
                resumed = mgr.resume_job(jid)
            self.assertEqual(resumed["phase"], "storyboard")
            self.assertEqual(launched, ["storyboard"])
            mgr.shutdown()

            app = create_app(config_override={"jobs_dir": str(tmp / "jobs_api")}, adapter_override=adapter)
            with TestClient(app) as client:
                self.assertEqual(client.head("/").status_code, 200)
            app.state.job_mgr.shutdown()

    def test_runtime_audit_fixes_expired_cache_t2i_status_rotated_adopt_and_net_diag(self):
        from fastapi.testclient import TestClient
        from main import create_app

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)

            class _NetAuditAdapter(_FakeAdapter):
                def __init__(self) -> None:
                    super().__init__()
                    self.adopt_hints = []

                def list_runtimes(self, account=None, sync_remote=True):
                    return {
                        "runtimes": [
                            {
                                "account": "free_a",
                                "session_name": "h3-free-old",
                                "token_expires_at": "2020-01-01T00:00:00+00:00",
                            },
                            {
                                "account": "free_a",
                                "session_name": "h3-free-live",
                                "token_expires_at": "2099-01-01T00:00:00+00:00",
                            },
                        ]
                    }

                def adopt_runtime(self, *, account: str, session_name: str, gpu: str = "T4"):
                    self.adopt_hints.append((account, session_name))
                    return {"adopted": True, "session_name": session_name}

            adapter = _NetAuditAdapter()
            app = create_app(config_override={"jobs_dir": str(tmp / "jobs")}, adapter_override=adapter)
            with TestClient(app) as client:
                # 1. Expired zombie runtime filtered when refresh=False
                acc = client.get("/api/accounts").json()
                self.assertTrue(acc["ok"])
                self.assertEqual(acc["stale_runtimes_filtered"], 1)
                self.assertEqual([r["session_name"] for r in acc["runtimes"]], ["h3-free-live"])
            mgr = app.state.job_mgr

            # 2. _try_adopt_pending_t4 respects rotated session_name (-e1)
            mgr._jobs["job_rot"] = {"job_id": "job_rot", "logs": []}
            adopted = mgr._try_adopt_pending_t4("job_rot", "free_a", set(), session_name="h3-free-abcdef-e1")
            self.assertEqual(adopted, ("free_a", "h3-free-abcdef-e1"))
            self.assertEqual(adapter.adopt_hints[-1], ("free_a", "h3-free-abcdef-e1"))

            # 3. awaiting_storyboard included in find_account_conflicts
            mgr._jobs["job_sb_wait"] = {
                "job_id": "job_sb_wait",
                "title": "SB Job",
                "state": "awaiting_storyboard",
                "accounts": ["free_a"],
                "gpu": "T4",
                "active_runtime": {"account": "free_a", "session_name": "s1"},
            }
            confs = mgr.find_account_conflicts(["free_a"], check_remote=False)
            self.assertTrue(any(c["job_id"] == "job_sb_wait" for c in confs))

            # 4. All-timeout Free round surfaces clear network/proxy diagnostic instead of "GPU暂满"
            from bridge_adapter import BridgeAdapterError

            mgr._jobs["job_net"] = {
                "job_id": "job_net",
                "mode": "free",
                "gpu": "T4",
                "accounts": ["free_a"],
                "wait_policy": "fast_5m",
                "goal_mode": False,
                "logs": [],
            }
            ev = threading.Event()
            seen_states = []

            orig_exec = adapter.exec_code
            def _always_timeout(**kw):
                raise BridgeAdapterError("Colab 请求 'exec_code' 超时（>75s）", code="RPC_TIMEOUT")
            adapter.exec_code = _always_timeout
            adapter.adopt_runtime = lambda **kw: {"adopted": False}
            adapter.probe_account_eligibility = lambda acct, gpu="T4": (_ for _ in ()).throw(
                BridgeAdapterError("timeout", code="RPC_TIMEOUT")
            )
            mgr.t4_retry_schedule_sec = (0.2, 0.2)

            def _cancel_soon():
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline:
                    j = mgr.get_job("job_net") or {}
                    if (j.get("gpu_wait") or {}).get("network_unreachable"):
                        seen_states.append(j.get("status_text", ""))
                        ev.set()
                        return
                    time.sleep(0.02)
                ev.set()

            th_c = threading.Thread(target=_cancel_soon, daemon=True)
            th_c.start()
            with self.assertRaises(InterruptedError):
                mgr._run_free_with_t4_preemption(
                    job_id="job_net",
                    step_tag="audition",
                    spec={"scene_lock": "x"},
                    local_out_mp4=tmp / "out.mp4",
                    uploads=[],
                    cancel_ev=ev,
                )
            th_c.join(timeout=2.0)
            self.assertTrue(seen_states and "网络或代理" in seen_states[0], f"Expected network diagnostic, got {seen_states}")
            adapter.exec_code = orig_exec
            mgr.shutdown()

            # 5. ColabBridgeAdapter injects http_proxy + NO_PROXY into subprocess env
            from bridge_adapter import ColabBridgeAdapter

            adp_p = ColabBridgeAdapter(tmp, http_proxy="http://172.23.0.1:7897")
            captured_env = {}

            class _FakeRunRes:
                returncode = 0
                stdout = b'{"ok": true, "result": {"accounts": []}}\n'
                stderr = b""

            def _fake_subproc_run(cmd, **kw):
                captured_env.update(kw.get("env") or {})
                return _FakeRunRes()

            with mock.patch.object(
                adp_p,
                "resolve_runtime_paths",
                return_value={"ok": True, "python": Path(sys.executable), "src_dir": tmp, "home_dir": tmp},
            ), mock.patch("bridge_adapter.subprocess.run", side_effect=_fake_subproc_run):
                adp_p._call("list_accounts", {})
            self.assertEqual(captured_env.get("HTTPS_PROXY"), "http://172.23.0.1:7897")
            self.assertIn("sandbox_minimax_webui", captured_env.get("NO_PROXY", ""))

            # 6. bridge_worker_cli patches websocket-client to honor HTTPS_PROXY/NO_PROXY
            import bridge_worker_cli

            seen_ws_calls = []

            class _FakeWSApp:
                def run_forever(self, *args, **kwargs):
                    seen_ws_calls.append(("run_forever", dict(kwargs)))

            class _FakeWS:
                def connect(self, url, **options):
                    seen_ws_calls.append(("connect", dict(options)))

            class _FakeWSMod:
                WebSocketApp = _FakeWSApp
                WebSocket = _FakeWS

                @staticmethod
                def create_connection(url, *args, **options):
                    seen_ws_calls.append(("create_connection", dict(options)))

            with mock.patch.dict(
                os.environ,
                {"HTTPS_PROXY": "http://172.23.0.1:7897", "NO_PROXY": "127.0.0.1,localhost"},
                clear=False,
            ):
                self.assertTrue(bridge_worker_cli._patch_websocket_env_proxy(_FakeWSMod))
                _FakeWSMod.WebSocketApp().run_forever()
                _FakeWSMod.WebSocket().connect("wss://example.colab.dev/api/kernels/1/channels")
                _FakeWSMod.create_connection("wss://example.colab.dev/api/kernels/1/channels")
                # Explicit caller proxy must not be overwritten
                _FakeWSMod.WebSocketApp().run_forever(http_proxy_host="10.0.0.1", http_proxy_port=8080)

            for idx_c in range(3):
                self.assertEqual(seen_ws_calls[idx_c][1]["http_proxy_host"], "172.23.0.1")
                self.assertEqual(seen_ws_calls[idx_c][1]["http_proxy_port"], 7897)
                self.assertEqual(seen_ws_calls[idx_c][1]["proxy_type"], "http")
                self.assertIn("localhost", seen_ws_calls[idx_c][1]["http_no_proxy"])
            self.assertEqual(seen_ws_calls[3][1]["http_proxy_host"], "10.0.0.1")
            self.assertEqual(seen_ws_calls[3][1]["http_proxy_port"], 8080)

    def test_phase123_multi_window_progress_drama_templates_and_novice_ui_contracts(self):
        import warnings
        import remote_worker
        from main import create_app

        # 1. _parse_stage_pct advances smoothly across Sliding Window 1/4 -> 4/4 (no early freeze at 98.5%)
        p_w1_vae = remote_worker._parse_stage_pct("[48/72] Sliding Window 1/4 - VAE Decoding", 40.0)
        p_w2_den = remote_worker._parse_stage_pct("[3/6] Sliding Window 2/4 - Denoising", p_w1_vae)
        p_w4_aud = remote_worker._parse_stage_pct("[0/1] Sliding Window 4/4 - Decoding H3 Stereo Audio", p_w2_den)
        self.assertLess(p_w1_vae, 60.0)
        self.assertGreater(p_w2_den, p_w1_vae)
        self.assertGreater(p_w4_aud, 95.0)

        # 2. Short-drama templates exist and have 4 ||-separated beats per act
        for key in ("drama_rain", "drama_chase"):
            self.assertIn(key, remote_worker.TEMPLATES)
            tpl = remote_worker.TEMPLATES[key]
            self.assertGreaterEqual(len(tpl["acts"]), 2)
            for act_txt in tpl["acts"]:
                self.assertEqual(len([p for p in act_txt.split("||") if p.strip()]), 4)

        # 3. Novice UI DOM contracts & Colab TOS copy compliance
        html = (Path(__file__).resolve().parent.parent / "src" / "static" / "index.html").read_text(encoding="utf-8")
        for dom_id in (
            "btnUiModeToggle",
            "readinessBar",
            "scenarioCards",
            "quickIdeaBar",
            "promptGuideBox",
            "singleBeatWarn",
            "simpleAutoFinishCheck",
            "auditionCandidatesSelect",
            "btnFinalToRemix",
            "btnFinalUpgradeHq",
        ):
            self.assertIn(f'id="{dom_id}"', html, f"missing novice UI element {dom_id}")
        self.assertNotIn("免费多号保活", html)
        self.assertNotIn("自动多号接力", html)

        # 4. OpenAPI schema emits zero Duplicate Operation ID warnings
        with tempfile.TemporaryDirectory() as td:
            app = create_app(config_override={"jobs_dir": str(Path(td) / "jobs")})
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                _ = app.openapi()
            dup_warns = [str(w.message) for w in caught if "Duplicate Operation ID" in str(w.message)]
            self.assertEqual(dup_warns, [])
            app.state.job_mgr.shutdown()

    def test_free_mode_auto_releases_runtime_on_completion_and_respects_audition_candidates(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            stopped_calls = []

            class _TrackStopAdapter(_FakeAdapter):
                def stop_runtime(self, *, account, session_name=None, stop_all_for_account=False):
                    stopped_calls.append((account, session_name, stop_all_for_account))
                    return {"ok": True}

            adapter = _TrackStopAdapter()
            mgr = H3JobManager(adapter=adapter, jobs_dir=tmp / "jobs")
            seen_aud_batch = []

            def fake_run_clip(*, job_id, step_tag, spec, local_out_mp4, uploads, cancel_ev, progress_span=(0.0, 100.0)):
                local_out_mp4.parent.mkdir(parents=True, exist_ok=True)
                with mgr._lock:
                    mgr._jobs[job_id]["active_runtime"] = {
                        "account": "free1",
                        "session_name": "h3-free-test",
                        "mode": "free",
                    }
                if step_tag == "audition_t2i":
                    seen_aud_batch.append(int(spec.get("batch_size") or 0))
                    for i in range(int(spec.get("batch_size") or 2)):
                        (local_out_mp4.parent / f"still_{i:02d}.png").write_bytes(_make_png_bytes((20 + i * 30, 80, 120)))
                else:
                    local_out_mp4.write_bytes(b"FAKE_MP4")
                return ("free1", "h3-free-test")

            mgr._run_remote_single_clip = fake_run_clip  # type: ignore[method-assign]
            with mock.patch("job_manager.probe_media", return_value={"duration": 15.0}), \
                 mock.patch("job_manager.extract_preview_frames", return_value=[]), \
                 mock.patch("job_manager.merge_acts_seamless", side_effect=lambda acts, out, **kw: Path(out).write_bytes(b"FINAL") or Path(out)):
                job = mgr.create_and_start_job(
                    title="FreeAutoRelease",
                    mode="free",
                    accounts=["free1"],
                    account_tiers={"free1": "free"},
                    gpu="T4",
                    high_mem=False,
                    duration_sec=15,
                    preset_key="speed",
                    scene_lock="Test scene lock",
                    acts=["Beat 1 || Beat 2 || Beat 3 || Beat 4"],
                    audition_mode="t2i",
                    audition_candidates=2,
                    use_storyboard=False,
                    goal_mode=True,
                    goal_auto_anchor=True,
                    drive_cache=False,
                )
                jid = job["job_id"]
                deadline = time.time() + 10.0
                while time.time() < deadline:
                    j = mgr.get_job(jid)
                    if j and j["state"] in {"completed", "failed"}:
                        break
                    time.sleep(0.05)
                final_j = mgr.get_job(jid)
                self.assertEqual(final_j["state"], "completed")
                self.assertEqual(seen_aud_batch, [2])
                self.assertTrue(any(c[0] == "free1" and c[1] == "h3-free-test" for c in stopped_calls))
                self.assertIsNone(final_j.get("active_runtime"))
            mgr.shutdown()

    def test_free_race_winner_takes_all_and_immediately_releases_redundant_runtime(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            stopped_calls = []

            class _RaceAdapter(_FakeAdapter):
                def probe_account_eligibility(self, account, gpu="T4"):
                    return {"ok": True, "gpu_eligible": True, "assignments_count": 0}

                def exec_code(self, *, account, session_name, code, **kw):
                    if "h3_bin" in code:
                        # free1 wins fast, free2 finishes slightly later -> must be released immediately
                        time.sleep(0.02 if account == "free1" else 0.09)
                        return {"ok": True, "stdout": "ready\n"}
                    return {"ok": True, "stdout": ""}

                def stop_runtime(self, *, account, session_name=None, stop_all_for_account=False):
                    stopped_calls.append((account, session_name))
                    return {"ok": True}

            adapter = _RaceAdapter()
            mgr = H3JobManager(
                adapter=adapter,
                jobs_dir=tmp / "jobs",
                t4_retry_schedule_sec=(0.02, 0.02),
                t4_stagger_sec=0.0,
                free_cooldown_strike_limit=0,
            )
            exec_winners = []

            def fake_exec_on_session(*, job_id, acct, sess, **kw):
                exec_winners.append((acct, sess))
                out = Path(kw["local_out_mp4"])
                out.parent.mkdir(parents=True, exist_ok=True)
                (out.parent / "still_00.png").write_bytes(_make_png_bytes((10, 20, 30)))
                return (acct, sess)

            mgr._execute_on_session = fake_exec_on_session  # type: ignore[method-assign]
            job = mgr.create_and_start_job(
                title="RaceWinnerTest",
                mode="free",
                accounts=["free1", "free2"],
                account_tiers={"free1": "free", "free2": "free"},
                gpu="T4",
                high_mem=False,
                duration_sec=15,
                preset_key="speed",
                scene_lock="Race test scene",
                acts=["Beat 1 || Beat 2 || Beat 3 || Beat 4"],
                audition_mode="t2i",
                audition_candidates=1,
                use_storyboard=False,
                goal_mode=False,
                drive_cache=False,
            )
            jid = job["job_id"]
            deadline = time.time() + 10.0
            while time.time() < deadline:
                j = mgr.get_job(jid)
                if j and j["state"] in {"awaiting_anchor", "failed", "completed"}:
                    break
                time.sleep(0.05)
            j_end = mgr.get_job(jid)
            self.assertEqual(j_end["state"], "awaiting_anchor")
            self.assertEqual(len(exec_winners), 1)
            self.assertEqual(exec_winners[0][0], "free1")
            # Redundant winner (free2) must have been immediately released
            self.assertTrue(any(c[0] == "free2" for c in stopped_calls), f"expected free2 stop_runtime, got {stopped_calls}")
            mgr.shutdown()

    def test_free_pool_cooldown_circuit_breaker_pauses_job_gracefully(self):
        from bridge_adapter import BridgeAdapterError

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)

            class _All503Adapter(_FakeAdapter):
                def probe_account_eligibility(self, account, gpu="T4"):
                    return {"ok": True, "gpu_eligible": True, "assignments_count": 0}

                def exec_code(self, *, account, session_name, code, **kw):
                    raise BridgeAdapterError("503 Service Unavailable", code="BACKEND_UNAVAILABLE")

            mgr = H3JobManager(
                adapter=_All503Adapter(),
                jobs_dir=tmp / "jobs",
                t4_retry_schedule_sec=(0.02, 0.02),
                t4_stagger_sec=0.0,
                free_cooldown_strike_limit=2,
            )
            job = mgr.create_and_start_job(
                title="PoolCooldownPause",
                mode="free",
                accounts=["free1"],
                account_tiers={"free1": "free"},
                gpu="T4",
                high_mem=False,
                duration_sec=15,
                preset_key="speed",
                scene_lock="Cooldown test scene",
                acts=["Beat 1 || Beat 2 || Beat 3 || Beat 4"],
                audition_mode="t2i",
                audition_candidates=1,
                use_storyboard=False,
                goal_mode=True,
                drive_cache=False,
            )
            jid = job["job_id"]
            deadline = time.time() + 10.0
            while time.time() < deadline:
                j = mgr.get_job(jid)
                if j and j["state"] in {"paused", "failed", "completed"}:
                    break
                time.sleep(0.05)
            j_end = mgr.get_job(jid)
            self.assertEqual(j_end["state"], "paused")
            self.assertIn("已自动暂停", j_end.get("status_text") or "")
            mgr.shutdown()


if __name__ == "__main__":
    unittest.main()
