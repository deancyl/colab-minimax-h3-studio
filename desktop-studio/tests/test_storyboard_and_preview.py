from __future__ import annotations

import base64
import io
import json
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

        # Ref2Img single storyboard keyframe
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
                    self.assertTrue(sp["image_end"], f"{tag} missing image_end")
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


if __name__ == "__main__":
    unittest.main()
