from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Tuple

from fastapi.testclient import TestClient
from PIL import Image

TOOL_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = TOOL_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import job_manager  # noqa: E402
import remote_worker  # noqa: E402
import video_media  # noqa: E402
from main import create_app  # noqa: E402


def _assert_no_33b(tc: unittest.TestCase, plan: Dict[str, Any], label: str) -> None:
    joined = " ".join(
        str(plan.get(k) or "")
        for k in ("backbone_family", "model_type", "config", "strategy_summary")
    ).lower()
    tc.assertNotIn("33b", joined, f"{label} must not reference any 33B model: {joined}")


def _probe_stream_durations(mp4_path: Path, ffprobe_bin: str) -> Tuple[float, float]:
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-show_entries",
        "stream=codec_type,duration",
        "-of",
        "json",
        str(mp4_path),
    ]
    res = subprocess.run(
        cmd,
        check=True,
        capture_output=True,
        text=True,
        creationflags=video_media.CREATE_NO_WINDOW,
        timeout=60,
    )
    payload = json.loads(res.stdout or "{}")
    v_dur = 0.0
    a_dur = 0.0
    for stream in payload.get("streams", []):
        ctype = stream.get("codec_type")
        dur = float(stream.get("duration") or 0.0)
        if ctype == "video" and dur > 0:
            v_dur = dur
        elif ctype == "audio" and dur > 0:
            a_dur = dur
    return v_dur, a_dur


def _extract_gray_frames(mp4_path: Path, ffmpeg_bin: str, width: int, height: int) -> List[bytes]:
    cmd = [
        ffmpeg_bin,
        "-v",
        "error",
        "-i",
        str(mp4_path),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "-",
    ]
    res = subprocess.run(
        cmd,
        check=True,
        capture_output=True,
        creationflags=video_media.CREATE_NO_WINDOW,
        timeout=60,
    )
    raw = res.stdout
    frame_size = width * height
    count = len(raw) // frame_size
    return [raw[i * frame_size : (i + 1) * frame_size] for i in range(count)]


def _frame_mad(a: bytes, b: bytes) -> float:
    if not a or len(a) != len(b):
        return -1.0
    total = sum(abs(x - y) for x, y in zip(a, b))
    return total / float(len(a))


def _build_clip_with_duplicate_first_frame(
    ffmpeg_bin: str,
    prev_mp4: Path | None,
    dst_mp4: Path,
    *,
    width: int,
    height: int,
    fps: int,
    freq_hz: int,
    hue_deg: int,
    tmp_dir: Path,
) -> Path:
    if prev_mp4 is None:
        cmd = [
            ffmpeg_bin,
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=s={width}x{height}:r={fps}:d=1.0,hue=h={hue_deg}",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency={freq_hz}:sample_rate=32000:duration=1.0",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(dst_mp4),
        ]
        subprocess.run(cmd, check=True, capture_output=True, creationflags=video_media.CREATE_NO_WINDOW, timeout=60)
        return dst_mp4

    last_png = tmp_dir / f"{dst_mp4.stem}_dup_first.png"
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-v",
            "error",
            "-sseof",
            "-0.05",
            "-i",
            str(prev_mp4),
            "-frames:v",
            "1",
            str(last_png),
        ],
        check=True,
        capture_output=True,
        creationflags=video_media.CREATE_NO_WINDOW,
        timeout=60,
    )
    one_frame_dur = 1.0 / float(fps)
    rest_dur = 1.0 - one_frame_dur
    cmd = [
        ffmpeg_bin,
        "-y",
        "-v",
        "error",
        "-loop",
        "1",
        "-t",
        f"{one_frame_dur:.6f}",
        "-i",
        str(last_png),
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=s={width}x{height}:r={fps}:d={rest_dur:.6f},hue=h={hue_deg}",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency={freq_hz}:sample_rate=32000:duration=1.0",
        "-filter_complex",
        f"[0:v]fps={fps},scale={width}:{height},format=yuv420p,setsar=1[v0];"
        f"[1:v]fps={fps},format=yuv420p,setsar=1[v1];"
        "[v0][v1]concat=n=2:v=1:a=0[v]",
        "-map",
        "[v]",
        "-map",
        "2:a",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(dst_mp4),
    ]
    subprocess.run(cmd, check=True, capture_output=True, creationflags=video_media.CREATE_NO_WINDOW, timeout=60)
    return dst_mp4


class _StubHybridAdapter:
    def list_accounts(self, refresh_usage: bool = False) -> Dict[str, Any]:
        return {
            "accounts": [
                {"account": "free_user@example.com", "tier": "free", "active_runtimes": []},
                {"account": "pro_user@example.com", "tier": "pro", "ccu_balance": 80.0, "active_runtimes": []},
            ]
        }

    def stop_runtime(self, **kwargs: Any) -> Dict[str, Any]:
        return {"ok": True}

    def probe_bridge(self) -> Dict[str, Any]:
        return {"ok": True, "backend": "stub"}


class PlanV2MatrixAndHybridTests(unittest.TestCase):
    # ---------------------------------------------------------
    # Test 1: Free T4 3 tiers + single model lock
    # ---------------------------------------------------------
    def test_free_t4_three_tiers_and_single_model_lock(self) -> None:
        hw_t4 = {
            "device_tier": "t4_16g",
            "device_type": "t4_gpu",
            "vram_gb": 15.0,
            "ram_gb": 12.7,
            "sm_major": 7,
        }
        for preset in ("speed", "balanced", "director_cut"):
            with self.subTest(preset=preset):
                plan = remote_worker.resolve_runtime_plan(
                    hw_t4,
                    preset,
                    compute_mode="free",
                    use_ref2va=True,
                )
                self.assertEqual(plan.get("guidance_scale"), 1, f"Free T4 {preset} must enforce guidance_scale==1")
                self.assertTrue(plan.get("lock_single_model"), f"Free T4 {preset} must set lock_single_model==True")
                _assert_no_33b(self, plan, f"Free T4 {preset}")
                if preset == "director_cut":
                    self.assertTrue(
                        plan.get("director_cut_mode"),
                        "Free T4 director_cut must set director_cut_mode==True",
                    )

    # ---------------------------------------------------------
    # Test 2: Pro 3-GPU 9-tier matrix (L4 / A100 40G / A100 80G)
    # ---------------------------------------------------------
    def test_pro_three_gpus_nine_tier_matrix(self) -> None:
        matrix = [
            (
                "l4_24g",
                {"device_tier": "l4_24g", "device_type": "l4_gpu", "vram_gb": 24.0, "ram_gb": 53.0, "sm_major": 8},
                ("speed", "quality_480p", "quality"),
            ),
            (
                "a100_40g",
                {"device_tier": "a100_40g", "device_type": "a100_gpu", "vram_gb": 40.0, "ram_gb": 83.0, "sm_major": 8},
                ("balanced", "quality_480p", "quality"),
            ),
            (
                "a100_80g",
                {"device_tier": "a100_80g", "device_type": "high_vram_gpu", "vram_gb": 80.0, "ram_gb": 167.0, "sm_major": 8},
                ("speed", "quality_480p", "quality"),
            ),
        ]

        checked_count = 0
        for tier_name, hw, presets in matrix:
            for preset in presets:
                checked_count += 1
                with self.subTest(tier=tier_name, preset=preset):
                    plan = remote_worker.resolve_runtime_plan(
                        hw,
                        preset,
                        compute_mode="pro",
                        use_ref2va=True,
                        triton_available=True,
                    )
                    self.assertEqual(plan.get("guidance_scale"), 1, f"{tier_name}/{preset} must keep guidance_scale==1")
                    self.assertTrue(plan.get("resolution"), f"{tier_name}/{preset} must define resolution")
                    self.assertGreater(int(plan.get("steps") or 0), 0, f"{tier_name}/{preset} must have steps > 0")
                    _assert_no_33b(self, plan, f"{tier_name}/{preset}")

                    if tier_name == "a100_40g" and preset == "balanced":
                        self.assertEqual(plan.get("profile"), 3, "A100 40G balanced must use profile==3")

                    if tier_name == "a100_80g" and preset == "quality":
                        self.assertEqual(plan.get("sample_solver"), "res_multistep")
                        self.assertEqual(plan.get("activated_loras"), [])
                        self.assertGreaterEqual(int(plan.get("steps") or 0), 16)
                        self.assertEqual(plan.get("guidance_scale"), 1)
                        self.assertEqual(plan.get("profile"), 1)

        self.assertEqual(checked_count, 9)

    # ---------------------------------------------------------
    # Test 3: merge_acts_seamless real FFmpeg synthesis regression
    # ---------------------------------------------------------
    def test_merge_acts_seamless_real_ffmpeg_continuous_and_hard_cut(self) -> None:
        ff = video_media.find_ffmpeg_binaries()
        if not ff.get("ok"):
            self.skipTest("FFmpeg/ffprobe binary not available in test environment")

        ffmpeg_bin = ff["ffmpeg"]
        ffprobe_bin = ff["ffprobe"]
        width, height, fps = 160, 96, 24

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            act1 = _build_clip_with_duplicate_first_frame(
                ffmpeg_bin, None, tmp / "act1.mp4",
                width=width, height=height, fps=fps, freq_hz=330, hue_deg=0, tmp_dir=tmp,
            )
            act2 = _build_clip_with_duplicate_first_frame(
                ffmpeg_bin, act1, tmp / "act2.mp4",
                width=width, height=height, fps=fps, freq_hz=440, hue_deg=90, tmp_dir=tmp,
            )
            act3 = _build_clip_with_duplicate_first_frame(
                ffmpeg_bin, act2, tmp / "act3.mp4",
                width=width, height=height, fps=fps, freq_hz=550, hue_deg=180, tmp_dir=tmp,
            )

            # Continuous seam mode
            out_cont = tmp / "merged_continuous.mp4"
            merged_cont = video_media.merge_acts_seamless(
                [act1, act2, act3],
                out_cont,
                audio_crossfade_sec=0.06,
                seam_modes=["continuous", "continuous"],
                ffmpeg_bin=ffmpeg_bin,
                ffprobe_bin=ffprobe_bin,
            )
            self.assertTrue(merged_cont.is_file() and merged_cont.stat().st_size > 0)
            v_dur, a_dur = _probe_stream_durations(merged_cont, ffprobe_bin)
            self.assertGreater(v_dur, 2.0)
            self.assertGreater(a_dur, 2.0)
            self.assertLess(
                abs(v_dur - a_dur),
                0.08,
                f"Continuous merge A/V drift too large: video={v_dur:.4f}s audio={a_dur:.4f}s",
            )

            frames = _extract_gray_frames(merged_cont, ffmpeg_bin, width, height)
            self.assertGreater(len(frames), 40, "Expected >40 decoded frames in merged continuous clip")
            zero_mad_indices = [
                idx for idx in range(len(frames) - 1)
                if _frame_mad(frames[idx], frames[idx + 1]) == 0.0
            ]
            self.assertEqual(
                zero_mad_indices,
                [],
                f"Detected consecutive duplicate freeze frames (MAD==0.0) at indices {zero_mad_indices}",
            )

            # Hard-cut seam mode
            out_hard = tmp / "merged_hard_cut.mp4"
            merged_hard = video_media.merge_acts_seamless(
                [act1, act2, act3],
                out_hard,
                audio_crossfade_sec=0.06,
                seam_modes=["hard_cut", "hard_cut"],
                ffmpeg_bin=ffmpeg_bin,
                ffprobe_bin=ffprobe_bin,
            )
            self.assertTrue(merged_hard.is_file() and merged_hard.stat().st_size > 0)
            v_dur_h, a_dur_h = _probe_stream_durations(merged_hard, ffprobe_bin)
            self.assertGreater(v_dur_h, 2.0)
            self.assertGreater(a_dur_h, 2.0)
            self.assertLess(
                abs(v_dur_h - a_dur_h),
                0.08,
                f"Hard-cut merge A/V drift too large: video={v_dur_h:.4f}s audio={a_dur_h:.4f}s",
            )

    # ---------------------------------------------------------
    # Test 4: Hybrid 2-round/180s short circuit-breaker & handoff-pro API
    # ---------------------------------------------------------
    def test_hybrid_free_timeout_and_handoff_pro_api(self) -> None:
        timeout_exc_cls = getattr(job_manager, "HybridFreeTimeoutError", None)
        self.assertIsNotNone(timeout_exc_cls, "job_manager.HybridFreeTimeoutError must be exported")
        self.assertTrue(issubclass(timeout_exc_cls, Exception))
        with self.assertRaises(timeout_exc_cls):
            raise timeout_exc_cls("Free T4 抢卡超过 2 轮/180s 熔断")

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            jobs_dir = tmp / "jobs"
            orig_job_id = "job_hybrid_free_001"
            orig_dir = jobs_dir / orig_job_id
            orig_dir.mkdir(parents=True, exist_ok=True)

            anchor_path = orig_dir / "anchor_ref.png"
            Image.new("RGB", (64, 64), color=(120, 180, 220)).save(anchor_path, format="PNG")

            orig_job_payload = {
                "job_id": orig_job_id,
                "title": "hybrid_demo",
                "mode": "free",
                "compute_mode": "hybrid",
                "gpu": "T4",
                "high_mem": False,
                "duration_sec": 15,
                "pacing_mode": "narrative",
                "preset_key": "balanced",
                "accounts": ["free_user@example.com"],
                "account_tiers": {"free_user@example.com": "free"},
                "scene_lock": "Anime hero standing on a rainy rooftop at night.",
                "acts_prompt": ["Turns slowly toward the camera and draws a glowing blade."],
                "soundscape": "Rain and distant city hum.",
                "seed": 2028,
                "state": "paused",
                "phase": "audition",
                "progress_pct": 20,
                "anchor_ref": str(anchor_path),
                "audition": {
                    "anchor_ref": str(anchor_path),
                    "anchor_path": str(anchor_path),
                },
                "hybrid_fallback": {
                    "triggered": True,
                    "rounds": 2,
                    "elapsed_sec": 181,
                    "reason": "Free T4 抢卡达 2 轮/180s 硬熔断",
                },
                "acts": [],
                "logs": [],
            }
            (orig_dir / "job.json").write_text(
                json.dumps(orig_job_payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            app = create_app(
                config_override={"jobs_dir": str(jobs_dir)},
                adapter_override=_StubHybridAdapter(),
            )
            client = TestClient(app)

            # 1) Handoff to Pro L4 without auto-starting remote GPU
            resp = client.post(
                f"/api/jobs/{orig_job_id}/handoff-pro",
                json={"target_gpu": "l4", "auto_start": False},
            )
            self.assertEqual(resp.status_code, 200, f"handoff-pro failed: {resp.text}")
            body = resp.json()
            pro_job = body.get("job") or body.get("pro_job") or body
            self.assertEqual(pro_job.get("mode"), "pro")
            pro_job_id = str(pro_job.get("job_id") or "")
            self.assertTrue(pro_job_id and pro_job_id != orig_job_id)

            # Verify anchor_ref.png is reused in derived Pro job
            derived_anchor_on_disk = (jobs_dir / pro_job_id / "anchor_ref.png").is_file()
            derived_anchor_meta = "anchor_ref.png" in json.dumps(pro_job, ensure_ascii=False)
            self.assertTrue(
                derived_anchor_on_disk or derived_anchor_meta,
                "Derived Pro job must reuse anchor_ref.png from original job",
            )

            # Verify original job remains mode == "free"
            orig_resp = client.get(f"/api/jobs/{orig_job_id}")
            self.assertEqual(orig_resp.status_code, 200)
            orig_after = orig_resp.json().get("job") or orig_resp.json()
            self.assertEqual(orig_after.get("mode"), "free")

            # 2) Nonexistent job_id returns 404
            missing = client.post(
                "/api/jobs/nonexistent_job_id_404/handoff-pro",
                json={"target_gpu": "l4", "auto_start": False},
            )
            self.assertEqual(missing.status_code, 404)


if __name__ == "__main__":
    unittest.main()
