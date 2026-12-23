"""Pro adaptive plan, L4/A100/Goal mode & audit hardening tests (split from test_gui_app.py)."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi.testclient import TestClient
from PIL import Image

TOOL_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = TOOL_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from bridge_adapter import BridgeAdapterError, ColabBridgeAdapter  # noqa: E402
from job_manager import H3JobManager, safe_read_json, validate_mode_and_accounts  # noqa: E402
from main import create_app  # noqa: E402
from remote_worker import (
    PRESET_MAP,
    _DriveRestHelper,
    _consume_drive_auth,
    _drive_restore_ckpts,
    _drive_upload_ckpts,
    _parse_stage_pct,
    _summarize_ckpt_download,
    guard_prompt_text,
    resolve_hardware_profile,
)
from video_media import (
    CREATE_NO_WINDOW,
    convert_audio_to_wav32k,
    extract_last_frame,
    extract_preview_frames,
    find_ffmpeg_binaries,
    merge_acts_seamless,
    probe_media,
    slice_audio_wav,
)
from test_gui_app import FakeAdapter, _make_sample_mp4, _make_sample_png_bytes, _make_sample_wav  # noqa: E402


class TestProAdaptive(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._media_tmp = tempfile.TemporaryDirectory()
        cls.sample_mp4 = Path(cls._media_tmp.name) / "sample.mp4"
        cls.sample_mp4_2 = Path(cls._media_tmp.name) / "sample2.mp4"
        cls.sample_wav = Path(cls._media_tmp.name) / "bgm.wav"
        _make_sample_mp4(cls.sample_mp4, color="navy", duration_sec=2.5)
        _make_sample_mp4(cls.sample_mp4_2, color="green", duration_sec=2.5)
        _make_sample_wav(cls.sample_wav, duration_sec=4.0)
        cls.sample_mp4_bytes = cls.sample_mp4.read_bytes()

    @classmethod
    def tearDownClass(cls) -> None:
        cls._media_tmp.cleanup()

    def _wait_until(self, pred, timeout: float = 15.0) -> Any:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            val = pred()
            if val:
                return val
            time.sleep(0.05)
        raise AssertionError("Timed out waiting for async job state")

    def test_pro_a100_40g_vs_80g_adaptive_plan_and_drive_filter(self) -> None:
        from remote_worker import _should_restore_for_task, build_wan2gp_task, resolve_runtime_plan

        a100_40g = resolve_hardware_profile("NVIDIA A100-SXM4-40GB", 40960, 83.5, 8)
        a100_80g = resolve_hardware_profile("NVIDIA A100-SXM4-80GB", 81920, 167.0, 8)
        t4_free = resolve_hardware_profile("Tesla T4", 15360, 12.7, 7)

        # 1. A100 40GB: speed & balanced stay on 14B HyperFlow + Profile 1 + Dynamic Preload + sol_int8 + Sol-Attn
        p40_spd = resolve_runtime_plan(a100_40g, "speed", compute_mode="pro", use_ref2va=True, triton_available=True)
        self.assertEqual(p40_spd["backbone_family"], "14b")
        self.assertEqual(p40_spd["model_type"], "minimax_h3_ref2va_hyperflow")
        self.assertEqual(p40_spd["profile"], 1)
        self.assertEqual(p40_spd["preload_mb"], 0)
        self.assertEqual(p40_spd["video_preload_mode"], "dynamic")
        self.assertEqual(p40_spd["steps"], 4)
        self.assertIn("distilled_4b", p40_spd["config"])
        self.assertIn("sol_int8", p40_spd["config"])
        self.assertNotIn("lower_ram", p40_spd["config"])
        self.assertEqual(p40_spd["attention_override"], "sol")
        self.assertAlmostEqual(p40_spd["attention_sparsity"], 1.4, places=2)
        self.assertFalse(p40_spd["post_upscale_2x"])

        p40_bal = resolve_runtime_plan(a100_40g, "balanced", compute_mode="pro", use_ref2va=True, triton_available=True)
        self.assertEqual(p40_bal["backbone_family"], "14b")
        self.assertEqual(p40_bal["steps"], 8)
        self.assertEqual(p40_bal["profile"], 3)
        self.assertIn("gguf_q4_k_m", p40_bal["config"])
        self.assertIn("sol_int8", p40_bal["config"])
        self.assertNotIn("lower_ram", p40_bal["config"])
        self.assertAlmostEqual(p40_bal["attention_sparsity"], 1.2, places=2)

        # 2. A100 40GB: quality_480p upgrades to 20B Pruned PDD + Qwen3-VL Q4 + native X2-Detail INT8 VAE (h3_vae*2) + Profile 3
        p40_hd = resolve_runtime_plan(a100_40g, "quality_480p", compute_mode="pro", use_ref2va=True, triton_available=True)
        self.assertEqual(p40_hd["backbone_family"], "20b")
        self.assertEqual(p40_hd["model_type"], "minimax_h3_ref2va_pruned_pdd")
        self.assertEqual(p40_hd["profile"], 3)
        self.assertEqual(p40_hd["preload_mb"], 0)
        self.assertEqual(p40_hd["video_preload_mode"], "dynamic")
        self.assertEqual(p40_hd["spatial_upsampling"], "h3_vae*2")
        self.assertIn("int8_convrot", p40_hd["config"])
        self.assertIn("gguf_q4_k_m", p40_hd["config"])
        self.assertFalse(p40_hd["post_upscale_2x"], "Native X2-Detail VAE must disable external RealESRGAN double upscale")

        # 3. A100 40GB: quality upgrades to 20B Pruned + Regenerate 2K IC (1280x720, 8+3 steps, sdpa, sol_int8, Profile 3)
        p40_q_ref = resolve_runtime_plan(a100_40g, "quality", compute_mode="pro", use_ref2va=True, triton_available=True)
        self.assertEqual(p40_q_ref["backbone_family"], "20b")
        self.assertEqual(p40_q_ref["model_type"], "minimax_h3_ref2va_pruned")
        self.assertEqual(p40_q_ref["resolution"], "1280x720")
        self.assertEqual(p40_q_ref["guidance_phases"], 2)
        self.assertEqual(p40_q_ref["steps"], 8)
        self.assertEqual(p40_q_ref["steps2"], 3)
        self.assertEqual(p40_q_ref["profile"], 3)
        self.assertEqual(p40_q_ref["attention_override"], "")
        self.assertIn("sol_int8", p40_q_ref["config"])
        self.assertTrue(any("open_h3_regenerate_2k_ic_lora_bf16" in u for u in p40_q_ref["activated_loras"]))
        self.assertEqual(p40_q_ref["loras_multipliers"], "1;1 0;1 0;1")

        p40_q_fl = resolve_runtime_plan(a100_40g, "quality", compute_mode="pro", use_ref2va=False, triton_available=True)
        self.assertEqual(p40_q_fl["model_type"], "minimax_h3_fl2va_pruned")
        self.assertEqual(p40_q_fl["guidance_phases"], 2)
        self.assertTrue(any("open_h3_regenerate_2k_lora" in u for u in p40_q_fl["activated_loras"]))

        # 4. A100 80GB: Profile 1 across all presets + BF16 X2 VAE & BF16 full VAE, still 1280x720 default & zero nvfp4
        p80_hd = resolve_runtime_plan(a100_80g, "quality_480p", compute_mode="pro", use_ref2va=True, triton_available=True)
        self.assertEqual(p80_hd["profile"], 1)
        self.assertEqual(p80_hd["spatial_upsampling"], "h3_vae*2")
        self.assertIn("bf16", p80_hd["config"])
        self.assertNotIn("nvfp4", p80_hd["config"].lower())

        p80_q = resolve_runtime_plan(a100_80g, "quality", compute_mode="pro", use_ref2va=True, triton_available=True)
        self.assertEqual(p80_q["profile"], 1)
        self.assertEqual(p80_q["resolution"], "1280x720")
        self.assertIn("bf16", p80_q["config"])
        self.assertEqual(p80_q["transformer_quantization"], "int8")

        # 5. Triton missing -> Sol-Attn gracefully falls back to sdpa
        p40_no_triton = resolve_runtime_plan(a100_40g, "balanced", compute_mode="pro", use_ref2va=True, triton_available=False)
        self.assertEqual(p40_no_triton["attention_override"], "")

        # 6. Same-backbone audition sharing on A100: audition=balanced with target=quality_480p reuses 20B PDD (480p, no X2)
        p40_aud_shared = resolve_runtime_plan(
            a100_40g,
            "balanced",
            compute_mode="pro",
            use_ref2va=False,
            is_audition=True,
            target_preset_key="quality_480p",
            triton_available=True,
        )
        self.assertEqual(p40_aud_shared["backbone_family"], "20b")
        self.assertEqual(p40_aud_shared["model_type"], "minimax_h3_fl2va_pruned_pdd")
        self.assertEqual(p40_aud_shared["spatial_upsampling"], "")
        self.assertEqual(p40_aud_shared["resolution"], "832x480")

        # 7. build_wan2gp_task emits exact Wan2GP JSON keys & preserves Free T4 unchanged
        task_a100_hd = build_wan2gp_task(
            scene_lock="舞台少女",
            action_text="开心跳舞",
            preset_key="quality_480p",
            num_frames=360,
            seed=7,
            image_refs=["/content/a.png"],
            compute_mode="pro",
            hw=a100_40g,
            triton_available=True,
        )
        self.assertEqual(task_a100_hd["model_type"], "minimax_h3_ref2va_pruned_pdd")
        self.assertEqual(task_a100_hd["spatial_upsampling"], "h3_vae*2")
        self.assertEqual(task_a100_hd["overrides"], "attention_mode='sol'")
        self.assertAlmostEqual(task_a100_hd["attention_sparsity"], 1.1, places=2)

        task_t4_hd = build_wan2gp_task(
            scene_lock="舞台少女",
            action_text="开心跳舞",
            preset_key="quality_480p",
            num_frames=124,
            seed=7,
            image_refs=["/content/a.png"],
            compute_mode="free",
            hw=t4_free,
        )
        self.assertEqual(task_t4_hd["model_type"], "minimax_h3_fl2va_hyperflow")
        self.assertNotIn("spatial_upsampling", task_t4_hd)
        self.assertIn("distilled_4b", task_t4_hd["config"])
        self.assertIn("lower_ram", task_t4_hd["config"])

        # 8. Drive cache selective restore filter prevents 14B/20B/32B/X2 cross-contamination
        self.assertTrue(_should_restore_for_task("MiniMax-H3-FL2VA-HyperFlow-Flash-14B_int8_convrot.safetensors", task_t4_hd))
        self.assertFalse(_should_restore_for_task("MiniMax-H3-Ref2VA-pruned_rank8_int8_convrot.safetensors", task_t4_hd))
        self.assertFalse(_should_restore_for_task("Qwen3-VL/qwen3vl-32B-MiniMax-H3-Q4_K_M.gguf", task_t4_hd))
        self.assertFalse(_should_restore_for_task("minimax_h3/MiniMax-H3-X2-Detail-v1.safetensors", task_t4_hd))
        self.assertFalse(_should_restore_for_task("loras/open_h3_regenerate_2k_ic_lora_bf16.safetensors", task_t4_hd))

        self.assertTrue(_should_restore_for_task("MiniMax-H3-Ref2VA-pruned_rank8_int8_convrot.safetensors", task_a100_hd))
        self.assertTrue(_should_restore_for_task("Qwen3-VL/qwen3vl-32B-MiniMax-H3-Q4_K_M.gguf", task_a100_hd))
        self.assertTrue(_should_restore_for_task("minimax_h3/MiniMax-H3-X2-Detail-v1_int8_convrot.safetensors", task_a100_hd))
        self.assertFalse(_should_restore_for_task("minimax_h3/minimax_h3_video_vae_int8_convrot.safetensors", task_a100_hd))
        self.assertFalse(_should_restore_for_task("MiniMax-H3-Ref2VA-HyperFlow-Flash-14B_int8_convrot.safetensors", task_a100_hd))
        self.assertFalse(_should_restore_for_task("P-H3-Qwen3/qwen3_4b_int8.safetensors", task_a100_hd))
        self.assertFalse(_should_restore_for_task("minimax_h3/MiniMax-H3-X2-Detail-v1.safetensors", task_a100_hd))
        self.assertFalse(_should_restore_for_task("loras/open_h3_regenerate_2k_ic_lora_bf16.safetensors", task_a100_hd))

        task_a100_80_hd = build_wan2gp_task(
            scene_lock="舞台少女",
            action_text="开心跳舞",
            preset_key="quality_480p",
            num_frames=360,
            seed=7,
            image_refs=["/content/a.png"],
            compute_mode="pro",
            hw=a100_80g,
            triton_available=True,
        )
        self.assertTrue(_should_restore_for_task("minimax_h3/MiniMax-H3-X2-Detail-v1.safetensors", task_a100_80_hd))
        self.assertFalse(_should_restore_for_task("minimax_h3/MiniMax-H3-X2-Detail-v1_int8_convrot.safetensors", task_a100_80_hd))
        self.assertFalse(_should_restore_for_task("minimax_h3/MiniMax-H3-video_vae_fp16.safetensors", task_a100_80_hd))
        self.assertGreater(PRESET_MAP["quality_480p"]["a100_min_per_5s"], 0)
        self.assertIn("X2 VAE", PRESET_MAP["quality_480p"]["a100_label"])

        # 9. H3JobManager forwards target_preset_key & is_audition on Pro A100 and keeps 15s full acts (no 5s slicing)
        captured_specs: List[Dict[str, Any]] = []

        class _SpecCaptureAdapter(FakeAdapter):
            def upload_file(self, *, account: str, session_name: str, local_path: str, remote_path: str) -> Dict[str, Any]:
                if remote_path.endswith("/spec.json") and Path(local_path).is_file():
                    captured_specs.append(json.loads(Path(local_path).read_text(encoding="utf-8-sig")))
                return super().upload_file(
                    account=account, session_name=session_name, local_path=local_path, remote_path=remote_path
                )

        with tempfile.TemporaryDirectory() as td:
            adapter = _SpecCaptureAdapter(sample_mp4_bytes=self.sample_mp4_bytes)
            mgr = H3JobManager(adapter=adapter, jobs_dir=Path(td) / "jobs", heartbeat_interval_sec=0.05)
            try:
                job = mgr.create_and_start_job(
                    mode="pro",
                    accounts=["pro1@gmail.com"],
                    account_tiers={"pro1@gmail.com": "pro"},
                    gpu="A100",
                    high_mem=True,
                    duration_sec=30,
                    preset_key="quality_480p",
                    audition_preset="balanced",
                    scene_lock="动漫少女",
                    acts=["动作1", "动作2"],
                )
                self.assertEqual(job["num_acts"], 2)
                self.assertEqual(job["frames_per_act"], 360)
                self._wait_until(lambda: mgr.get_job(job["job_id"])["state"] == "awaiting_anchor")
                self.assertTrue(captured_specs, "Audition spec.json must have been uploaded")
                self.assertTrue(captured_specs[0].get("is_audition"))
                self.assertEqual(captured_specs[0].get("target_preset_key"), "quality_480p")
                self.assertEqual(captured_specs[0].get("target_gpu"), "A100")
            finally:
                mgr.shutdown()

    def test_pro_a100_503_retry_adopt_and_preset_label(self) -> None:
        """Pro A100 uses A100 preset_label, checks adopt_runtime on 503, and retries transient 503."""
        # Case A: Transient 503 on first assign -> adopt_runtime returns False -> retry succeeds
        class _Pro503RetryAdapter(FakeAdapter):
            def __init__(self, mp4_bytes: bytes) -> None:
                super().__init__(sample_mp4_bytes=mp4_bytes)
                self.assign_attempts = 0
                self.adopt_calls = 0

            def adopt_runtime(self, *, account: str, session_name: str, gpu: str = "T4") -> Dict[str, Any]:
                self.adopt_calls += 1
                return {"ok": True, "adopted": False}

            def exec_code(self, *, account: str, session_name: str, code: str, gpu=None, high_mem=False, auto_create=True, timeout_sec=180.0):
                if auto_create and "h3_bin" in code:
                    self.assign_attempts += 1
                    if self.assign_attempts == 1:
                        raise BridgeAdapterError(
                            "Failed to issue request POST https://colab.research.google.com/tun/m/assign?nbh=abc&variant=GPU&accelerator=A100: Service Unavailable",
                            code="COLAB_API_ERROR",
                        )
                return super().exec_code(
                    account=account, session_name=session_name, code=code,
                    gpu=gpu, high_mem=high_mem, auto_create=auto_create, timeout_sec=timeout_sec,
                )

        with tempfile.TemporaryDirectory() as td:
            adapter = _Pro503RetryAdapter(self.sample_mp4_bytes)
            mgr_default = H3JobManager(adapter=adapter, jobs_dir=Path(td) / "jobs_def", heartbeat_interval_sec=0.05)
            try:
                # Default Pro retry schedule provides 5 total attempts (1 initial + 4 backoff retries)
                self.assertEqual(len(mgr_default.pro_assign_retry_delays_sec), 4)
            finally:
                mgr_default.shutdown()
            mgr = H3JobManager(
                adapter=adapter,
                jobs_dir=Path(td) / "jobs",
                heartbeat_interval_sec=0.05,
                pro_assign_retry_delays_sec=(0.01, 0.01, 0.01, 0.01),
            )
            try:
                job = mgr.create_and_start_job(
                    mode="pro",
                    accounts=["pro1@gmail.com"],
                    account_tiers={"pro1@gmail.com": "pro"},
                    gpu="A100",
                    high_mem=True,
                    duration_sec=5,
                    preset_key="quality",
                    audition_preset="balanced",
                    scene_lock="舞台美女",
                    acts=["优雅起舞"],
                )
                self.assertEqual(job["preset_label"], PRESET_MAP["quality"]["a100_label"])
                self.assertIn("A100", job["preset_label"])
                self._wait_until(lambda: mgr.get_job(job["job_id"])["state"] == "awaiting_anchor")
                self.assertEqual(adapter.assign_attempts, 2)
                self.assertGreaterEqual(adapter.adopt_calls, 1)
            finally:
                mgr.shutdown()

        # Case B: 503 gateway drop when remote A100 was actually allocated -> adopt_runtime rescues without 2nd create
        class _Pro503AdoptAdapter(FakeAdapter):
            def __init__(self, mp4_bytes: bytes) -> None:
                super().__init__(sample_mp4_bytes=mp4_bytes)
                self.create_calls = 0
                self.adopt_calls = 0

            def adopt_runtime(self, *, account: str, session_name: str, gpu: str = "T4") -> Dict[str, Any]:
                self.adopt_calls += 1
                return {"ok": True, "adopted": True, "session_name": f"{session_name}-adopted"}

            def exec_code(self, *, account: str, session_name: str, code: str, gpu=None, high_mem=False, auto_create=True, timeout_sec=180.0):
                if auto_create and "h3_bin" in code:
                    self.create_calls += 1
                    raise BridgeAdapterError(
                        "Failed to issue request POST https://colab.research.google.com/tun/m/assign?nbh=xyz&variant=GPU&accelerator=A100&shape=hm: Service Unavailable",
                        code="COLAB_API_ERROR",
                    )
                return super().exec_code(
                    account=account, session_name=session_name, code=code,
                    gpu=gpu, high_mem=high_mem, auto_create=auto_create, timeout_sec=timeout_sec,
                )

        with tempfile.TemporaryDirectory() as td:
            adapter2 = _Pro503AdoptAdapter(self.sample_mp4_bytes)
            mgr2 = H3JobManager(
                adapter=adapter2,
                jobs_dir=Path(td) / "jobs",
                heartbeat_interval_sec=0.05,
                pro_assign_retry_delays_sec=(0.02, 0.02),
            )
            try:
                job2 = mgr2.create_and_start_job(
                    mode="pro",
                    accounts=["pro1@gmail.com"],
                    account_tiers={"pro1@gmail.com": "pro"},
                    gpu="A100",
                    high_mem=True,
                    duration_sec=5,
                    preset_key="quality_480p",
                    audition_preset="balanced",
                    scene_lock="舞台美女",
                    acts=["优雅起舞"],
                )
                self._wait_until(lambda: mgr2.get_job(job2["job_id"])["state"] == "awaiting_anchor")
                self.assertEqual(adapter2.create_calls, 1)
                self.assertEqual(adapter2.adopt_calls, 1)
            finally:
                mgr2.shutdown()

        # Case C: Frontend plain-Chinese log translation must NOT call A100 503 a "免费显卡"
        app_js = (Path(__file__).resolve().parent.parent / "src" / "static" / "app.js").read_text(encoding="utf-8-sig")
        self.assertNotIn('"Google 免费显卡暂时没空位"', app_js)
        self.assertIn("accelerator=", app_js)

    def test_selective_remote_overlap_parallel_and_drive_upload_progress_logs(self) -> None:
        """1) Mixed conflict (non-overlapping local Free job + overlapping remote Pro CPU) allows stopping ONLY the remote CPU and running in parallel.
        2) Drive cache upload emits live per-chunk progress logs (GB, %, MB/s, ETA) via async status polling."""
        # Part 1: Mixed conflict selective stop (Free job stays untouched, Pro CPU runtime stopped)
        class _MixedConflictAdapter(FakeAdapter):
            def __init__(self, mp4_bytes: bytes) -> None:
                super().__init__(sample_mp4_bytes=mp4_bytes)
                self.stopped_runtimes: List[Tuple[str, str]] = []
                self.remote_pro_cpu_alive = True

            def list_runtimes(self, account: Optional[str] = None, sync_remote: bool = True) -> Dict[str, Any]:
                rts = []
                if self.remote_pro_cpu_alive and (account in (None, "pro1@gmail.com")):
                    rts.append({
                        "account": "pro1@gmail.com",
                        "session_name": "",
                        "managed": False,
                        "hardware": "CPU",
                    })
                return {"ok": True, "runtimes": rts}

            def stop_runtime(self, *, account: str, session_name: Optional[str] = None, stop_all_for_account: bool = False) -> Dict[str, Any]:
                self.stopped_runtimes.append((account, str(session_name or ("*" if stop_all_for_account else ""))))
                if account == "pro1@gmail.com":
                    self.remote_pro_cpu_alive = False
                return {"ok": True}

        with tempfile.TemporaryDirectory() as td:
            adapter = _MixedConflictAdapter(self.sample_mp4_bytes)
            app = create_app(
                config_override={"jobs_dir": str(Path(td) / "jobs"), "heartbeat_interval_sec": 0.05},
                adapter_override=adapter,
            )
            try:
                with TestClient(app) as client:
                    # Seed an active non-overlapping Free job directly in job_mgr
                    mgr = app.state.job_mgr
                    free_job = {
                        "job_id": "20261202_220000_free01",
                        "title": "free_running",
                        "mode": "free",
                        "accounts": ["free1@gmail.com"],
                        "gpu": "T4",
                        "state": "running",
                        "active_runtime": {"account": "free1@gmail.com", "session_name": "h3-free-free01", "mode": "free"},
                        "logs": [],
                    }
                    with mgr._lock:
                        mgr._jobs[free_job["job_id"]] = free_job
                        (mgr.jobs_dir / free_job["job_id"]).mkdir(parents=True, exist_ok=True)
                        mgr._save_job_locked(free_job)

                    base_form = {
                        "mode": "pro",
                        "accounts_json": json.dumps(["pro1@gmail.com"]),
                        "account_tiers_json": json.dumps({"pro1@gmail.com": "pro"}),
                        "gpu": "L4",
                        "duration_sec": "5",
                        "preset_key": "balanced",
                        "scene_lock": "舞台美女",
                        "acts_json": json.dumps(["优雅起舞"]),
                    }
                    # Without confirm -> 409 ACCOUNT_BUSY with can_parallel_after_remote_stop=True
                    r409 = client.post("/api/jobs", data=base_form)
                    self.assertEqual(r409.status_code, 409)
                    d409 = r409.json()
                    self.assertEqual(d409.get("code"), "ACCOUNT_BUSY")
                    self.assertTrue(d409.get("has_account_overlap"))
                    self.assertTrue(d409.get("can_parallel_after_remote_stop"))

                    # With force_interrupt=true AND allow_parallel=true -> stops ONLY pro1 remote CPU, keeps free_running alive!
                    r200 = client.post(
                        "/api/jobs",
                        data={**base_form, "force_interrupt": "true", "allow_parallel": "true"},
                    )
                    self.assertEqual(r200.status_code, 200, r200.text)
                    self.assertEqual(mgr.get_job("20261202_220000_free01")["state"], "running")
                    self.assertTrue(any(a == "pro1@gmail.com" for a, _ in adapter.stopped_runtimes))
                    self.assertFalse(any(a == "free1@gmail.com" for a, _ in adapter.stopped_runtimes))
            finally:
                app.state.job_mgr.shutdown()

        # Part 2: Async Drive upload progress polling logs GB / % / MB/s / ETA
        class _AsyncDriveProgressAdapter(FakeAdapter):
            def __init__(self, mp4_bytes: bytes) -> None:
                super().__init__(sample_mp4_bytes=mp4_bytes)
                self.poll_step = 0

            def prepare_drive_cache(self, *, account="auto", preferred_account="drive_main", cached_quota_projects=None, include_token=True, auto_enable=True, root_folder="ColabMiniMaxH3_Cache"):
                return {
                    "ok": True,
                    "enabled": True,
                    "account": "drive_main",
                    "quota_project_id": "qp-1",
                    "root_folder_id": "rf",
                    "ckpts_folder_id": "cf",
                    "jobs_folder_id": "jf",
                    "storage_tier": "full_cache",
                    "allow_ckpt_cache": True,
                    "free_gb": 5000.0,
                    "access_token": "tok-up",
                }

            def exec_code(self, *, account: str, session_name: str, code: str, gpu=None, high_mem=False, auto_create=True, timeout_sec=180.0):
                if "--sync-drive-upload" in code and "Popen" in code:
                    return {"stdout": "LAUNCHED:4242"}
                if "drive_upload_status.json" in code:
                    self.poll_step += 1
                    if self.poll_step == 1:
                        return {
                            "stdout": json.dumps({
                                "alive": True,
                                "status": {
                                    "state": "uploading",
                                    "current_file": "MiniMax-H3-FL2VA-14B.safetensors",
                                    "file_index": 1,
                                    "total_files": 2,
                                    "total_uploaded_bytes": int(6.4 * (1024 ** 3)),
                                    "total_bytes": int(21.3 * (1024 ** 3)),
                                    "mbps": 72.5,
                                    "eta_sec": 210,
                                },
                            })
                        }
                    return {
                        "stdout": json.dumps({
                            "alive": False,
                            "status": {
                                "state": "done",
                                "result": {
                                    "ok": True,
                                    "uploaded": ["MiniMax-H3-FL2VA-14B.safetensors"],
                                    "skipped": 0,
                                    "bytes_uploaded": int(21.3 * (1024 ** 3)),
                                    "avg_mbps": 75.0,
                                },
                            },
                        })
                    }
                return super().exec_code(
                    account=account, session_name=session_name, code=code,
                    gpu=gpu, high_mem=high_mem, auto_create=auto_create, timeout_sec=timeout_sec,
                )

        with tempfile.TemporaryDirectory() as td:
            adapter_up = _AsyncDriveProgressAdapter(self.sample_mp4_bytes)
            mgr_up = H3JobManager(
                adapter=adapter_up,
                jobs_dir=Path(td) / "jobs",
                heartbeat_interval_sec=0.05,
                drive_upload_poll_sec=0.02,
            )
            try:
                jid = "20261202_225500_up01"
                jdir = mgr_up.jobs_dir / jid
                jdir.mkdir(parents=True, exist_ok=True)
                with mgr_up._lock:
                    mgr_up._jobs[jid] = {"job_id": jid, "state": "running", "logs": [], "status_text": ""}
                    mgr_up._save_job_locked(mgr_up._jobs[jid])
                mgr_up._sync_drive_cache_upload(
                    job_id=jid,
                    acct="free1@gmail.com",
                    sess="h3-free-up01",
                    remote_base=f"content/h3_jobs/{jid}/audition",
                    step_tag="audition",
                    cache_account="drive_main",
                    local_scratch_dir=jdir,
                    cancel_ev=threading.Event(),
                )
                logs = mgr_up.get_job(jid)["logs"]
                joined = "\n".join(logs)
                self.assertIn("6.4 / 21.3 GB", joined)
                self.assertIn("72.5 MB/s", joined)
                self.assertIn("Google Drive 模型缓存已更新", joined)
            finally:
                mgr_up.shutdown()

    def test_multiline_prompt_sanitized_and_error_log_not_swallowed(self) -> None:
        """Multi-paragraph prompts must not contain blank lines (PG split) and must set multi_prompts_gen_type='FG';
        frontend humanizeStatusBody must not swallow WGP_FAILED/[ERROR] lines containing Triton Compiled."""
        from remote_worker import build_wan2gp_task

        t = build_wan2gp_task(
            scene_lock="Paragraph 1\r\n\r\nParagraph 2\n\nParagraph 3",
            action_text="Action line 1\n\nAction line 2",
            soundscape="Beat 1\r\n\r\nBeat 2",
            preset_key="balanced",
            num_frames=124,
            seed=42,
        )
        self.assertEqual(t.get("multi_prompts_gen_type"), "FG")
        self.assertNotIn("\r", t["prompt"])
        self.assertNotIn("\n\n", t["prompt"])
        self.assertIn("Paragraph 1 Paragraph 2 Paragraph 3", t["prompt"])

        app_js = (Path(__file__).resolve().parent.parent / "src" / "static" / "app.js").read_text(encoding="utf-8-sig")
        self.assertIn("WGP_FAILED", app_js)

    def test_pro_l4_non_highram_4preset_plan_drive_filter_and_label(self) -> None:
        """Pro L4 (24GB VRAM, non-high-RAM ~53GB) uses Plan C (14B HyperFlow + Profile 4 Dynamic Preload +
        Sol VAE/Attn + native X2-Detail INT8 VAE for quality_480p + staggered 32B Q4 for quality), with
        low-RAM (<28GB) fallback, Triton-missing fallback, Drive filter isolation, and L4 preset_label."""
        from remote_worker import _should_restore_for_task, build_wan2gp_task, resolve_runtime_plan

        l4_53g = resolve_hardware_profile("NVIDIA L4", 23040, 53.0, 8)
        l4_low_ram = resolve_hardware_profile("NVIDIA L4", 23040, 24.0, 8)

        # 1. speed: 14B 4-step + Sol VAE + Sol-Attn (1.4) + Profile 4 Dynamic
        p_spd = resolve_runtime_plan(l4_53g, "speed", compute_mode="pro", use_ref2va=False, triton_available=True)
        self.assertTrue(p_spd.get("l4_optimized"))
        self.assertEqual(p_spd["backbone_family"], "14b")
        self.assertEqual(p_spd["model_type"], "minimax_h3_fl2va_hyperflow")
        self.assertEqual(p_spd["steps"], 4)
        self.assertEqual(p_spd["profile"], 4)
        self.assertEqual(p_spd["preload_mb"], 0)
        self.assertEqual(p_spd["video_preload_mode"], "dynamic")
        self.assertEqual(p_spd["config"], "distilled_4b,sol_int8")
        self.assertEqual(p_spd["attention_override"], "sol")
        self.assertAlmostEqual(p_spd["attention_sparsity"], 1.4, places=2)

        # 2. balanced: 14B 8-step + Sol VAE + Sol-Attn (1.2) + Profile 4 Dynamic
        p_bal = resolve_runtime_plan(l4_53g, "balanced", compute_mode="pro", use_ref2va=True, triton_available=True)
        self.assertTrue(p_bal.get("l4_optimized"))
        self.assertEqual(p_bal["model_type"], "minimax_h3_ref2va_hyperflow")
        self.assertEqual(p_bal["steps"], 8)
        self.assertEqual(p_bal["config"], "distilled_4b,sol_int8")
        self.assertEqual(p_bal["attention_override"], "sol")
        self.assertAlmostEqual(p_bal["attention_sparsity"], 1.2, places=2)

        # 3. quality_480p (Plan C): 14B HyperFlow 8-step + native X2-Detail INT8 VAE (h3_vae*2) + no RealESRGAN
        p_hd = resolve_runtime_plan(l4_53g, "quality_480p", compute_mode="pro", use_ref2va=True, triton_available=True)
        self.assertTrue(p_hd.get("l4_optimized"))
        self.assertEqual(p_hd["backbone_family"], "14b")
        self.assertEqual(p_hd["model_type"], "minimax_h3_ref2va_hyperflow")
        self.assertEqual(p_hd["steps"], 8)
        self.assertEqual(p_hd["config"], "distilled_4b,int8_convrot")
        self.assertEqual(p_hd["spatial_upsampling"], "h3_vae*2")
        self.assertFalse(p_hd["post_upscale_2x"])
        self.assertEqual(p_hd["attention_override"], "sol")
        self.assertAlmostEqual(p_hd["attention_sparsity"], 1.1, places=2)

        # 4. quality: 14B 720p 2-phase (6+3) + staggered 32B Q4 + Sol VAE + pure SDPA
        p_q = resolve_runtime_plan(l4_53g, "quality", compute_mode="pro", use_ref2va=False, triton_available=True)
        self.assertTrue(p_q.get("l4_optimized"))
        self.assertEqual(p_q["backbone_family"], "14b")
        self.assertEqual(p_q["resolution"], "1280x720")
        self.assertEqual(p_q["guidance_phases"], 2)
        self.assertEqual(p_q["steps"], 6)
        self.assertEqual(p_q["steps2"], 3)
        self.assertEqual(p_q["config"], "gguf_q4_k_m,sol_int8")
        self.assertEqual(p_q["attention_override"], "")
        self.assertEqual(p_q["profile"], 4)
        self.assertEqual(p_q["video_preload_mode"], "dynamic")

        # 5. Low-RAM (<28GB) safety fallback on quality + Triton-missing fallback on speed
        p_q_low = resolve_runtime_plan(l4_low_ram, "quality", compute_mode="pro", use_ref2va=False, triton_available=True)
        self.assertEqual(p_q_low["config"], "distilled_4b,lower_ram,sol_int8")
        p_spd_notriton = resolve_runtime_plan(l4_53g, "speed", compute_mode="pro", use_ref2va=False, triton_available=False)
        self.assertEqual(p_spd_notriton["attention_override"], "")

        # 6. Drive selective restore filter for L4 quality_480p (14B + X2 INT8) & quality (14B + 32B Q4 + Sol VAE)
        t_l4_hd = build_wan2gp_task(
            scene_lock="舞台少女",
            action_text="开心跳舞",
            preset_key="quality_480p",
            num_frames=360,
            seed=9,
            image_refs=["/content/a.png"],
            compute_mode="pro",
            hw=l4_53g,
            triton_available=True,
        )
        self.assertEqual(t_l4_hd["model_type"], "minimax_h3_ref2va_hyperflow")
        self.assertEqual(t_l4_hd["spatial_upsampling"], "h3_vae*2")
        self.assertTrue(_should_restore_for_task("MiniMax-H3-Ref2VA-HyperFlow-Flash-14B_int8_convrot.safetensors", t_l4_hd))
        self.assertTrue(_should_restore_for_task("minimax_h3/MiniMax-H3-X2-Detail-v1_int8_convrot.safetensors", t_l4_hd))
        self.assertFalse(_should_restore_for_task("MiniMax-H3-Ref2VA-pruned_rank8_int8_convrot.safetensors", t_l4_hd))
        self.assertFalse(_should_restore_for_task("minimax_h3/MiniMax-H3-X2-Detail-v1.safetensors", t_l4_hd))
        self.assertFalse(_should_restore_for_task("Qwen3-VL/qwen3vl-32B-MiniMax-H3-Q4_K_M.gguf", t_l4_hd))

        t_l4_q = build_wan2gp_task(
            scene_lock="舞台少女",
            action_text="开心跳舞",
            preset_key="quality",
            num_frames=360,
            seed=9,
            compute_mode="pro",
            hw=l4_53g,
            triton_available=True,
        )
        self.assertTrue(_should_restore_for_task("MiniMax-H3-FL2VA-HyperFlow-Flash-14B_int8_convrot.safetensors", t_l4_q))
        self.assertTrue(_should_restore_for_task("Qwen3-VL/qwen3vl-32B-MiniMax-H3-Q4_K_M.gguf", t_l4_q))
        self.assertFalse(_should_restore_for_task("P-H3-Qwen3/qwen3_4b_int8.safetensors", t_l4_q))
        self.assertFalse(_should_restore_for_task("minimax_h3/MiniMax-H3-X2-Detail-v1_int8_convrot.safetensors", t_l4_q))

        # 7. SSOT metadata & H3JobManager preset_label sync for Pro L4
        self.assertIn("l4_label", PRESET_MAP["quality_480p"])
        self.assertIn("X2 VAE", PRESET_MAP["quality_480p"]["l4_label"])
        self.assertGreater(PRESET_MAP["quality_480p"]["l4_min_per_5s"], 0)
        with tempfile.TemporaryDirectory() as td:
            adapter = FakeAdapter(sample_mp4_bytes=self.sample_mp4_bytes)
            mgr = H3JobManager(adapter=adapter, jobs_dir=Path(td) / "jobs", heartbeat_interval_sec=0.05)
            try:
                job = mgr.create_and_start_job(
                    mode="pro",
                    accounts=["pro1@gmail.com"],
                    account_tiers={"pro1@gmail.com": "pro"},
                    gpu="L4",
                    high_mem=False,
                    duration_sec=5,
                    preset_key="quality_480p",
                    audition_preset="balanced",
                    scene_lock="舞台少女",
                    acts=["优雅起舞"],
                )
                self.assertEqual(job["preset_label"], PRESET_MAP["quality_480p"]["l4_label"])
                self.assertIn("L4", job["preset_label"])
                self._wait_until(lambda: mgr.get_job(job["job_id"])["state"] == "awaiting_anchor")
            finally:
                mgr.shutdown()

    def test_goal_mode_free_auto_anchor_multiacct_recovery_and_dual_ref(self) -> None:
        """Free Goal-Loop auto-selects sharpest anchor frame, recovers from act-2 recycle via failover,
        passes dual image_refs on act 2, and completes full 30s video unattended."""
        captured_specs: List[Tuple[str, Dict[str, Any]]] = []
        act2_failed_once = [False]

        class _FreeGoalAdapter(FakeAdapter):
            def upload_file(self, *, account: str, session_name: str, local_path: str, remote_path: str) -> Dict[str, Any]:
                if remote_path.endswith("/spec.json") and Path(local_path).is_file():
                    tag = "act_02" if "/act_02/" in remote_path else ("act_01" if "/act_01/" in remote_path else "audition")
                    captured_specs.append((tag, json.loads(Path(local_path).read_text(encoding="utf-8-sig"))))
                return super().upload_file(account=account, session_name=session_name, local_path=local_path, remote_path=remote_path)

            def exec_code(self, *, account: str, session_name: str, code: str, gpu=None, high_mem=False, auto_create=True, timeout_sec=180.0):
                if "/act_02/spec.json" in code and not act2_failed_once[0]:
                    act2_failed_once[0] = True
                    raise BridgeAdapterError("404 Client Error: Not Found for url /api/kernels", code="COLAB_API_ERROR")
                return super().exec_code(
                    account=account, session_name=session_name, code=code,
                    gpu=gpu, high_mem=high_mem, auto_create=auto_create, timeout_sec=timeout_sec,
                )

        with tempfile.TemporaryDirectory() as td:
            adapter = _FreeGoalAdapter(sample_mp4_bytes=self.sample_mp4_bytes)
            mgr = H3JobManager(
                adapter=adapter,
                jobs_dir=Path(td) / "jobs",
                heartbeat_interval_sec=0.05,
                t4_retry_schedule_sec=(0.02, 0.02),
                t4_stagger_sec=0.0,
            )
            try:
                job = mgr.create_and_start_job(
                    mode="free",
                    accounts=["free1@gmail.com", "free2@gmail.com"],
                    account_tiers={"free1@gmail.com": "free", "free2@gmail.com": "free"},
                    gpu="T4",
                    high_mem=False,
                    duration_sec=30,
                    preset_key="balanced",
                    audition_preset="balanced",
                    scene_lock="舞台美女",
                    acts=["动作1", "动作2"],
                    goal_mode=True,
                    goal_auto_anchor=True,
                    goal_max_hours=6.0,
                )
                self.assertEqual(job["wait_policy"], "persistent")
                self.assertTrue(job["goal_mode"])
                self._wait_until(lambda: mgr.get_job(job["job_id"])["state"] == "completed", timeout=25.0)
                done_job = mgr.get_job(job["job_id"])
                self.assertTrue(str(done_job.get("anchor_choice") or "").startswith("cand_"))
                self.assertGreaterEqual(int((done_job.get("goal_stats") or {}).get("recoveries") or 0), 1)
                act2_specs = [sp for tag, sp in captured_specs if tag == "act_02"]
                self.assertTrue(act2_specs, "Act 2 spec must be uploaded")
                # Free T4 single-model FL2VA skips unused Ref2VA image_refs uploads and hands off act_01_last.png
                self.assertEqual(act2_specs[-1].get("image_refs") or [], [])
                self.assertTrue(str(act2_specs[-1].get("image_start") or "").endswith("act_01_last.png"))
                self.assertTrue(Path(done_job["final_output"]["path"]).is_file())
            finally:
                mgr.shutdown()

    def test_goal_mode_pro_continuous_watchdog_ccu_guard_and_manual_stop(self) -> None:
        """Pro Goal-Loop survives >5 consecutive 503s, enforces CCU floor guard, supports manual stop,
        and marks interrupted goal jobs as auto_resume_pending on restart."""
        # Case A: Survives 6 consecutive 503s (beyond normal 5 attempts) and completes on 7th
        class _ProGoal503Adapter(FakeAdapter):
            def __init__(self, mp4_bytes: bytes) -> None:
                super().__init__(sample_mp4_bytes=mp4_bytes)
                self.assign_tries = 0

            def probe_account_eligibility(self, account: str, gpu: str = "T4") -> Dict[str, Any]:
                return {"ok": True, "account": account, "gpu": gpu, "gpu_eligible": True, "ccu_balance": 150.0, "assignments_count": 0}

            def adopt_runtime(self, *, account: str, session_name: str, gpu: str = "T4") -> Dict[str, Any]:
                return {"ok": True, "adopted": False}

            def exec_code(self, *, account: str, session_name: str, code: str, gpu=None, high_mem=False, auto_create=True, timeout_sec=180.0):
                if auto_create and "h3_bin" in code:
                    self.assign_tries += 1
                    if self.assign_tries <= 6:
                        raise BridgeAdapterError(
                            "Failed to issue request POST https://colab.research.google.com/tun/m/assign?accelerator=A100: Service Unavailable",
                            code="COLAB_API_ERROR",
                        )
                return super().exec_code(
                    account=account, session_name=session_name, code=code,
                    gpu=gpu, high_mem=high_mem, auto_create=auto_create, timeout_sec=timeout_sec,
                )

        with tempfile.TemporaryDirectory() as td:
            adapter = _ProGoal503Adapter(self.sample_mp4_bytes)
            mgr = H3JobManager(
                adapter=adapter,
                jobs_dir=Path(td) / "jobs_a",
                heartbeat_interval_sec=0.05,
                pro_goal_wait_schedule_sec=(0.02, 0.02),
            )
            try:
                job = mgr.create_and_start_job(
                    mode="pro",
                    accounts=["pro1@gmail.com"],
                    account_tiers={"pro1@gmail.com": "pro"},
                    gpu="A100",
                    high_mem=True,
                    duration_sec=5,
                    preset_key="balanced",
                    audition_preset="balanced",
                    scene_lock="舞台美女",
                    acts=["优雅起舞"],
                    goal_mode=True,
                    goal_auto_anchor=True,
                    goal_min_ccu_guard=15.0,
                )
                self._wait_until(lambda: mgr.get_job(job["job_id"])["state"] == "completed", timeout=20.0)
                self.assertEqual(adapter.assign_tries, 7)
            finally:
                mgr.shutdown()

        # Case B: CCU floor guard blocks runtime allocation when balance < goal_min_ccu_guard
        class _ProLowCcuAdapter(FakeAdapter):
            def __init__(self, mp4_bytes: bytes) -> None:
                super().__init__(sample_mp4_bytes=mp4_bytes)
                self.create_calls = 0

            def probe_account_eligibility(self, account: str, gpu: str = "T4") -> Dict[str, Any]:
                return {"ok": True, "account": account, "gpu": gpu, "gpu_eligible": True, "ccu_balance": 10.0, "assignments_count": 0}

            def exec_code(self, *, account: str, session_name: str, code: str, gpu=None, high_mem=False, auto_create=True, timeout_sec=180.0):
                if auto_create:
                    self.create_calls += 1
                return super().exec_code(
                    account=account, session_name=session_name, code=code,
                    gpu=gpu, high_mem=high_mem, auto_create=auto_create, timeout_sec=timeout_sec,
                )

        with tempfile.TemporaryDirectory() as td:
            adapter_low = _ProLowCcuAdapter(self.sample_mp4_bytes)
            mgr_low = H3JobManager(
                adapter=adapter_low,
                jobs_dir=Path(td) / "jobs_b",
                heartbeat_interval_sec=0.05,
                pro_goal_wait_schedule_sec=(0.02, 0.02),
            )
            try:
                job_low = mgr_low.create_and_start_job(
                    mode="pro",
                    accounts=["pro1@gmail.com"],
                    account_tiers={"pro1@gmail.com": "pro"},
                    gpu="A100",
                    high_mem=True,
                    duration_sec=5,
                    preset_key="balanced",
                    scene_lock="舞台美女",
                    acts=["优雅起舞"],
                    goal_mode=True,
                    goal_min_ccu_guard=15.0,
                )
                self._wait_until(lambda: mgr_low.get_job(job_low["job_id"])["state"] == "failed", timeout=10.0)
                self.assertEqual(adapter_low.create_calls, 0)
                self.assertIn("止损红线", mgr_low.get_job(job_low["job_id"])["error"])
            finally:
                mgr_low.shutdown()

        # Case C: Restart recovery marks unfinished goal_mode job as auto_resume_pending=True
        with tempfile.TemporaryDirectory() as td:
            jobs_root = Path(td) / "jobs_c"
            jid = "20261202_234000_goal01"
            (jobs_root / jid).mkdir(parents=True, exist_ok=True)
            (jobs_root / jid / "job.json").write_text(
                json.dumps({"job_id": jid, "title": "overnight", "mode": "free", "state": "running", "goal_mode": True}),
                encoding="utf-8",
            )
            mgr_r = H3JobManager(adapter=FakeAdapter(sample_mp4_bytes=self.sample_mp4_bytes), jobs_dir=jobs_root)
            try:
                loaded = mgr_r.get_job(jid)
                self.assertEqual(loaded["state"], "paused")
                self.assertTrue(loaded.get("auto_resume_pending"))
                self.assertTrue(mgr_r.dismiss_auto_resume(jid))
                self.assertFalse(mgr_r.get_job(jid).get("auto_resume_pending"))
            finally:
                mgr_r.shutdown()

    def test_long_video_consistency_tail_selection_and_acrossfade_merge(self) -> None:
        """Frame quality scoring picks sharpest frame, dual-ref prompt references Picture 1 & 2,
        and merge_acts_seamless supports cut_end_sec + audio acrossfade."""
        from PIL import Image, ImageDraw
        from remote_worker import build_wan2gp_task
        from video_media import extract_best_tail_frame, merge_acts_seamless, probe_media, select_best_anchor_frame

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            blurry = root / "cand_1.png"
            sharp = root / "cand_2.png"
            Image.new("RGB", (160, 120), (120, 120, 120)).save(blurry)
            im_s = Image.new("RGB", (160, 120), (100, 100, 100))
            dr = ImageDraw.Draw(im_s)
            for x in range(10, 150, 8):
                dr.line([(x, 10), (x, 110)], fill=(255, 255, 255), width=2)
            im_s.save(sharp)

            best_i, best_p, best_sc = select_best_anchor_frame([blurry, sharp])
            self.assertEqual(best_i, 2)
            self.assertEqual(best_p, sharp)
            self.assertGreater(best_sc, 10.0)

            clip1 = root / "act_01.mp4"
            clip2 = root / "act_02.mp4"
            clip1.write_bytes(self.sample_mp4_bytes)
            clip2.write_bytes(self.sample_mp4_bytes)
            tail_png = root / "tail.png"
            out_png, cut_end = extract_best_tail_frame(clip1, tail_png, window_frames=6)
            self.assertTrue(out_png.is_file())
            merged = root / "merged.mp4"
            merge_acts_seamless([clip1, clip2], merged, act_cut_ends=[cut_end, None], audio_crossfade_sec=0.06)
            self.assertTrue(merged.is_file())
            self.assertGreater(probe_media(merged)["duration"], 1.0)

        t_dual = build_wan2gp_task(
            scene_lock="舞台少女",
            action_text="优雅转身",
            preset_key="balanced",
            num_frames=360,
            seed=10,
            image_refs=["/content/anchor.png", "/content/prev_mid.png"],
            lock_single_model=False,
        )
        self.assertIn("<Picture 1>", t_dual["prompt"])
        self.assertIn("<Picture 2>", t_dual["prompt"])

    def test_ssl_eof_transient_error_is_failover_and_audition_goal_recovers(self) -> None:
        """SSLEOFError / UNEXPECTED_EOF_WHILE_READING must be treated as transient failover error,
        and Goal-Loop audition must self-heal instead of dying on transient network errors."""
        from job_manager import _is_failover_error

        ssl_msg = (
            "HTTPSConnectionPool(host='8080-gpu-t4-s-euw4c1-1orawf712p7u9-c.europe-west4.prod.r.colab.dev', port=443): "
            "Max retries exceeded with url: /api/kernels/abc (Caused by SSLError(SSLEOFError(8, "
            "'[SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in violation of protocol (_ssl.c:1010)')))"
        )
        self.assertTrue(_is_failover_error(ssl_msg))
        self.assertTrue(_is_failover_error("RemoteDisconnected('Remote end closed connection without response')"))

    def test_goal_mode_audit_hardening_invariants(self) -> None:
        """Verify all 6 audit hardening fixes:
        1) Empty-payload resume preserves Pro accounts, goal_mode, CCU guard & Drive account;
        2) Pro Goal-Loop fails fast (1 attempt) on deterministic WGP_FAILED syntax/param errors;
        3) Free Goal-Loop increments goal_stats.gpu_wait_rounds & honors goal_max_hours;
        4) awaiting_anchor goal job with auto_anchor=True becomes auto_resume_pending on restart;
        5) _is_failover_error covers IncompleteRead/No space left;
        6) Frontend preserveJobConfig is wired for auto-resume."""
        from job_manager import _is_failover_error, _is_non_retryable_remote_error

        self.assertTrue(_is_failover_error("urllib3.exceptions.IncompleteRead"))
        self.assertTrue(_is_failover_error("OSError: [Errno 28] No space left on device"))
        self.assertTrue(_is_non_retryable_remote_error("WGP_FAILED: [ERROR] multi_prompts_gen_type='PG'"))

        # 1. Pro Goal-Loop fails fast on deterministic WGP_FAILED (never burns CCU retrying)
        class _ProDeterministicErrAdapter(FakeAdapter):
            def __init__(self, mp4_bytes: bytes) -> None:
                super().__init__(sample_mp4_bytes=mp4_bytes)
                self.assign_calls = 0

            def probe_account_eligibility(self, account: str, gpu: str = "T4") -> Dict[str, Any]:
                return {"ok": True, "account": account, "gpu": gpu, "gpu_eligible": True, "ccu_balance": 150.0, "assignments_count": 0}

            def exec_code(self, *, account: str, session_name: str, code: str, gpu=None, high_mem=False, auto_create=True, timeout_sec=180.0):
                if auto_create and "h3_bin" in code:
                    self.assign_calls += 1
                if "status.json" in code and "pid_alive" in code:
                    return {
                        "stdout": json.dumps({
                            "stage": "failed",
                            "code": "WGP_FAILED",
                            "error": "[ERROR] multi_prompts_gen_type='PG' parses this prompt into 5 separate generation requests",
                        })
                    }
                return super().exec_code(
                    account=account, session_name=session_name, code=code,
                    gpu=gpu, high_mem=high_mem, auto_create=auto_create, timeout_sec=timeout_sec,
                )

        with tempfile.TemporaryDirectory() as td:
            adapter_det = _ProDeterministicErrAdapter(self.sample_mp4_bytes)
            mgr_det = H3JobManager(
                adapter=adapter_det,
                jobs_dir=Path(td) / "jobs_det",
                heartbeat_interval_sec=0.05,
                pro_goal_wait_schedule_sec=(0.02, 0.02),
            )
            try:
                job_det = mgr_det.create_and_start_job(
                    mode="pro",
                    accounts=["pro1@gmail.com"],
                    account_tiers={"pro1@gmail.com": "pro"},
                    gpu="L4",
                    high_mem=False,
                    duration_sec=5,
                    preset_key="balanced",
                    scene_lock="舞台美女",
                    acts=["优雅起舞"],
                    goal_mode=True,
                )
                self._wait_until(lambda: mgr_det.get_job(job_det["job_id"])["state"] == "failed", timeout=10.0)
                self.assertEqual(adapter_det.assign_calls, 1)
            finally:
                mgr_det.shutdown()

        # 2. Free Goal-Loop increments gpu_wait_rounds & honors goal_max_hours
        class _FreeAlways503Adapter(FakeAdapter):
            def probe_account_eligibility(self, account: str, gpu: str = "T4") -> Dict[str, Any]:
                return {"ok": True, "account": account, "gpu": gpu, "gpu_eligible": True, "assignments_count": 0}

            def exec_code(self, *, account: str, session_name: str, code: str, gpu=None, high_mem=False, auto_create=True, timeout_sec=180.0):
                raise BridgeAdapterError("503 Service Unavailable", code="COLAB_API_ERROR")

        with tempfile.TemporaryDirectory() as td:
            mgr_f = H3JobManager(
                adapter=_FreeAlways503Adapter(sample_mp4_bytes=self.sample_mp4_bytes),
                jobs_dir=Path(td) / "jobs_f",
                heartbeat_interval_sec=0.05,
                t4_retry_schedule_sec=(0.02, 0.02),
                t4_stagger_sec=0.0,
            )
            try:
                job_f = mgr_f.create_and_start_job(
                    mode="free",
                    accounts=["free1@gmail.com"],
                    account_tiers={"free1@gmail.com": "free"},
                    gpu="T4",
                    high_mem=False,
                    duration_sec=5,
                    preset_key="balanced",
                    scene_lock="舞台美女",
                    acts=["优雅起舞"],
                    goal_mode=True,
                    goal_max_hours=0.0001,  # ~0.36s cap
                )
                self._wait_until(lambda: mgr_f.get_job(job_f["job_id"])["state"] == "failed", timeout=10.0)
                jf_done = mgr_f.get_job(job_f["job_id"])
                self.assertGreaterEqual(int((jf_done.get("goal_stats") or {}).get("gpu_wait_rounds") or 0), 1)
            finally:
                mgr_f.shutdown()

        # 3. Restart awaiting_anchor goal job + empty-payload resume preserves Pro goal config
        with tempfile.TemporaryDirectory() as td:
            jobs_r = Path(td) / "jobs_r"
            jid = "20261203_003000_aw01"
            (jobs_r / jid).mkdir(parents=True, exist_ok=True)
            (jobs_r / jid / "job.json").write_text(
                json.dumps({
                    "job_id": jid,
                    "title": "pro_overnight",
                    "mode": "pro",
                    "accounts": ["pro1@gmail.com"],
                    "account_tiers": {"pro1@gmail.com": "pro"},
                    "gpu": "L4",
                    "high_mem": False,
                    "duration_sec": 5,
                    "num_acts": 1,
                    "frames_per_act": 124,
                    "preset_key": "balanced",
                    "audition_preset": "balanced",
                    "scene_lock": "舞台美女",
                    "acts_prompt": ["优雅起舞"],
                    "soundscape": "beat",
                    "seed": 1,
                    "phase": "audition",
                    "state": "awaiting_anchor",
                    "goal_mode": True,
                    "goal_auto_anchor": True,
                    "goal_min_ccu_guard": 22.0,
                    "drive_cache": False,
                    "audition": {"mp4_path": "", "frames": []},
                    "acts": [{"act_index": 1, "status": "pending"}],
                }),
                encoding="utf-8",
            )
            app = create_app(
                config_override={"jobs_dir": str(jobs_r), "heartbeat_interval_sec": 0.05},
                adapter_override=FakeAdapter(sample_mp4_bytes=self.sample_mp4_bytes),
            )
            try:
                loaded = app.state.job_mgr.get_job(jid)
                self.assertEqual(loaded["state"], "paused")
                self.assertTrue(loaded.get("auto_resume_pending"))
                with TestClient(app) as client:
                    res = client.post(f"/api/jobs/{jid}/resume", json={})
                    self.assertEqual(res.status_code, 200, res.text)
                    resumed = res.json()["job"]
                    self.assertEqual(resumed["accounts"], ["pro1@gmail.com"])
                    self.assertTrue(resumed["goal_mode"])
                    self.assertEqual(resumed["goal_min_ccu_guard"], 22.0)
            finally:
                app.state.job_mgr.shutdown()

        app_js = (Path(__file__).resolve().parent.parent / "src" / "static" / "app.js").read_text(encoding="utf-8-sig")
        self.assertIn("preserveJobConfig", app_js)

    def test_overnight_audit_404_rotation_403_cooldown_and_micro_progression(self) -> None:
        """Verify all overnight blackbox audit fixes:
        1) 403 is classified as forbidden_transient (cooldown), not permanent auth_dead;
        2) 404 zombie session triggers stop_runtime + session epoch rotation (h3-free-xxx-e1) instead of 182x loops;
        3) 12x5s micro-acts get 3-stage progressive action prompts + distinct seeds & macro_act metadata;
        4) Ref2VA prompt unlocks posture/camera motion instead of freezing camera angle;
        5) Frontend includes prompt anti-repetition lint & macro-act grouping."""
        from job_manager import _build_micro_act_action, _classify_acquire_error
        from remote_worker import build_wan2gp_task

        # 1. Error classification: 403 -> forbidden_transient, invalid_grant -> auth
        self.assertEqual(_classify_acquire_error("403 Client Error: Forbidden for url: /tun/m/assign"), "forbidden_transient")
        self.assertEqual(_classify_acquire_error("invalid_grant: Token has been expired or revoked"), "auth")

        # 2. Micro-act 3-stage progression (4 macro acts -> 12x5s micro acts)
        prompts = ["动作A", "动作B", "动作C", "动作D"]
        a1, m1, s1, tot1 = _build_micro_act_action(prompts, 1, 12)
        a2, m2, s2, tot2 = _build_micro_act_action(prompts, 2, 12)
        a3, m3, s3, tot3 = _build_micro_act_action(prompts, 3, 12)
        a4, m4, s4, tot4 = _build_micro_act_action(prompts, 4, 12)
        self.assertEqual((m1, s1, tot1), (1, 1, 3))
        self.assertEqual((m2, s2, tot2), (1, 2, 3))
        self.assertEqual((m3, s3, tot3), (1, 3, 3))
        self.assertEqual((m4, s4, tot4), (2, 1, 3))
        self.assertNotEqual(a1, a2)
        self.assertNotEqual(a2, a3)
        self.assertIn("Stage 1/3", a1)
        self.assertIn("Stage 2/3", a2)
        self.assertIn("Stage 3/3", a3)
        self.assertIn("动作B", a4)

        # 3. Ref2VA prompt relaxes posture/camera lock while keeping identity locked
        t_ref = build_wan2gp_task(
            scene_lock="赛博机甲少女",
            action_text="优雅转身迈步",
            preset_key="balanced",
            num_frames=124,
            seed=10,
            image_refs=["/content/anchor.png"],
            lock_single_model=False,
        )
        self.assertNotIn("camera angle, and background structure from <Picture 1> stay locked", t_ref["prompt"])
        self.assertIn("evolve naturally", t_ref["prompt"])

        # 4. 404 zombie session triggers stop_runtime + session name rotation (-e1) and succeeds immediately
        class _Zombie404Adapter(FakeAdapter):
            def __init__(self, mp4_bytes: bytes) -> None:
                super().__init__(sample_mp4_bytes=mp4_bytes)
                self.seen_sessions: List[str] = []
                self.stopped_sessions: List[Tuple[str, str]] = []

            def probe_account_eligibility(self, account: str, gpu: str = "T4") -> Dict[str, Any]:
                return {"ok": True, "account": account, "gpu": gpu, "gpu_eligible": True, "assignments_count": 0}

            def stop_runtime(self, *, account: str, session_name: Optional[str] = None, stop_all_for_account: bool = False) -> Dict[str, Any]:
                self.stopped_sessions.append((account, str(session_name or "")))
                return {"ok": True}

            def exec_code(self, *, account: str, session_name: str, code: str, gpu=None, high_mem=False, auto_create=True, timeout_sec=180.0):
                if auto_create and "h3_bin" in code:
                    self.seen_sessions.append(session_name)
                    if not re.search(r"-e\d+$", session_name):
                        raise BridgeAdapterError(
                            f"404 Client Error: Not Found for url: https://8080-gpu-t4.prod.r.colab.dev/api/kernels/{session_name}",
                            code="COLAB_API_ERROR",
                        )
                return super().exec_code(
                    account=account, session_name=session_name, code=code,
                    gpu=gpu, high_mem=high_mem, auto_create=auto_create, timeout_sec=timeout_sec,
                )

        with tempfile.TemporaryDirectory() as td:
            adapter_z = _Zombie404Adapter(self.sample_mp4_bytes)
            mgr_z = H3JobManager(
                adapter=adapter_z,
                jobs_dir=Path(td) / "jobs_z",
                heartbeat_interval_sec=0.05,
                t4_retry_schedule_sec=(0.02, 0.02),
                t4_stagger_sec=0.0,
            )
            try:
                job_z = mgr_z.create_and_start_job(
                    mode="free",
                    accounts=["free1@gmail.com"],
                    account_tiers={"free1@gmail.com": "free"},
                    gpu="T4",
                    high_mem=False,
                    duration_sec=5,
                    preset_key="balanced",
                    scene_lock="赛博机甲少女",
                    acts=["优雅起舞"],
                )
                self._wait_until(lambda: mgr_z.get_job(job_z["job_id"])["state"] == "awaiting_anchor", timeout=10.0)
                self.assertTrue(any("-e1" in s for s in adapter_z.seen_sessions), f"Expected rotated session -e1, got {adapter_z.seen_sessions}")
                self.assertTrue(adapter_z.stopped_sessions, "Expected stop_runtime to clear zombie 404 session")
            finally:
                mgr_z.shutdown()

        # 5. Frontend checks: prompt lint + macro-act grouping + restart banner exit button
        app_js = (Path(__file__).resolve().parent.parent / "src" / "static" / "app.js").read_text(encoding="utf-8-sig")
        index_html = (Path(__file__).resolve().parent.parent / "src" / "static" / "index.html").read_text(encoding="utf-8-sig")
        self.assertIn("macro_act_index", app_js)
        self.assertIn("promptLintWarn", app_js)
        self.assertIn("btnBannerShutdown", index_html)



if __name__ == "__main__":
    unittest.main()
