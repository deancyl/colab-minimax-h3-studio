"""Config contract SSOT tests: /api/presets matrix, defaults alignment, and optional inference params passthrough."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import main as app_main
from job_manager import H3JobManager
from remote_worker import PRESET_MAP, resolve_hardware_profile, resolve_runtime_plan


class _DummyAdapter:
    def health_check(self):
        return {"ok": True}

    def list_accounts(self, refresh_usage=False):
        return {
            "accounts": [
                {"account": "free_a", "tier": "free"},
                {"account": "pro_a", "tier": "pro"},
            ]
        }

    def list_runtimes(self, account=None, sync_remote=False):
        return {"runtimes": []}

    def stop_runtime(self, **kwargs):
        return {"ok": True}


class TestConfigContractSSOT(unittest.TestCase):
    def _make_client(self, td: str) -> TestClient:
        tmp = Path(td)
        cfg = app_main.load_config(tmp / "cfg.json")
        cfg["jobs_dir"] = str(tmp / "jobs")
        app = app_main.create_app(
            config_override=cfg,
            adapter_override=_DummyAdapter(),
            config_file=tmp / "cfg.json",
        )
        return TestClient(app)

    def test_presets_gpu_matrix_matches_remote_worker_plans(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            client = self._make_client(td)
            res = client.get("/api/presets")
            self.assertEqual(res.status_code, 200)
            data = res.json()
            matrix = data["gpu_preset_matrix"]
            routing = data.get("gpu_tier_routing", {})

            # Explicit routing SSOT
            self.assertEqual(routing.get("free"), "free_t4")
            self.assertEqual(routing.get("hybrid"), "free_t4")
            self.assertEqual(routing.get("T4"), "free_t4")
            self.assertEqual(routing.get("L4"), "pro_l4")
            self.assertEqual(routing.get("A100"), "pro_a100_40g")
            self.assertEqual(routing.get("A100:high_mem"), "pro_a100_80g")
            self.assertEqual(routing.get("H100"), "pro_a100_80g")
            self.assertEqual(routing.get("G4"), "pro_a100_80g")

            # Verify G4 hardware profile maps to a100_80g in remote_worker
            g4_hw = resolve_hardware_profile("NVIDIA RTX PRO 6000 G4", 98304, 160.0)
            self.assertEqual(g4_hw["device_tier"], "a100_80g")

            # Free T4 tiers include speed, balanced, director_cut, quality_480p and use free_t4_label/desc
            free_tiers = matrix["free_t4"]["tiers"]
            free_keys = [t["preset_key"] for t in free_tiers]
            self.assertEqual(free_keys[0], "speed")
            for k in ("speed", "balanced", "director_cut", "quality_480p"):
                self.assertIn(k, free_keys)
            for t in free_tiers:
                pk = t["preset_key"]
                self.assertTrue(t["description"], f"free_t4.{pk} description must not be empty")
                self.assertEqual(t["label"], PRESET_MAP[pk]["free_t4_label"])
                self.assertEqual(t["description"], PRESET_MAP[pk]["free_t4_desc"])
            free_q480 = next(t for t in free_tiers if t["preset_key"] == "quality_480p")
            self.assertTrue(free_q480["post_upscale_2x"])
            self.assertEqual(free_q480["upscale_mode"], "post_2x")

            # Pro L4 quality_480p uses native X2 VAE (not post_upscale_2x)
            l4_tiers = {t["preset_key"]: t for t in matrix["pro_l4"]["tiers"]}
            self.assertTrue(l4_tiers["quality_480p"]["recommended"])
            self.assertEqual(l4_tiers["quality_480p"]["label"], PRESET_MAP["quality_480p"]["l4_label"])
            self.assertEqual(l4_tiers["quality_480p"]["description"], PRESET_MAP["quality_480p"]["l4_desc"])
            self.assertFalse(l4_tiers["quality_480p"]["post_upscale_2x"])
            self.assertEqual(l4_tiers["quality_480p"]["spatial_upsampling"], "h3_vae*2")
            self.assertEqual(l4_tiers["quality_480p"]["upscale_mode"], "native_x2_vae")
            self.assertEqual(l4_tiers["balanced"]["steps"], 8)

            # Pro A100 40G quality = 8+3 two-phase, quality_480p = native X2 VAE
            a40_tiers = {t["preset_key"]: t for t in matrix["pro_a100_40g"]["tiers"]}
            self.assertTrue(a40_tiers["quality"]["recommended"])
            self.assertEqual(a40_tiers["quality"]["label"], PRESET_MAP["quality"]["a100_40g_label"])
            self.assertEqual(a40_tiers["quality"]["description"], PRESET_MAP["quality"]["a100_40g_desc"])
            self.assertEqual(a40_tiers["quality"]["steps"], 8)
            self.assertEqual(a40_tiers["quality"]["guidance_phases"], 2)
            self.assertEqual(a40_tiers["quality"]["steps2"], 3)
            self.assertFalse(a40_tiers["quality_480p"]["post_upscale_2x"])
            self.assertEqual(a40_tiers["quality_480p"]["upscale_mode"], "native_x2_vae")

            # Pro A100 80G speed = 4 steps, quality = 18 steps single-phase non-distilled
            a80_tiers = {t["preset_key"]: t for t in matrix["pro_a100_80g"]["tiers"]}
            self.assertTrue(a80_tiers["quality"]["recommended"])
            self.assertEqual(a80_tiers["speed"]["steps"], 4)
            self.assertEqual(a80_tiers["quality"]["steps"], 18)
            self.assertEqual(a80_tiers["quality"]["guidance_phases"], 1)
            self.assertEqual(a80_tiers["quality"]["steps2"], 0)
            self.assertEqual(a80_tiers["quality"]["label"], PRESET_MAP["quality"]["a100_80g_label"])
            self.assertEqual(a80_tiers["quality"]["description"], PRESET_MAP["quality"]["a100_80g_desc"])
            self.assertFalse(a80_tiers["quality_480p"]["post_upscale_2x"])
            self.assertEqual(a80_tiers["quality_480p"]["upscale_mode"], "native_x2_vae")

            # Verify every tier matches resolve_runtime_plan exactly on steps/phases/steps2/upscale
            hw_map = {
                "free_t4": ("free", {"device_tier": "t4_16g", "device_type": "t4_gpu", "vram_gb": 15.0, "ram_gb": 12.7, "sm_major": 7, "profile": 5}),
                "pro_l4": ("pro", {"device_tier": "l4_24g", "device_type": "l4_gpu", "vram_gb": 22.5, "ram_gb": 53.0, "sm_major": 8, "profile": 4}),
                "pro_a100_40g": ("pro", {"device_tier": "a100_40g", "device_type": "a100_gpu", "vram_gb": 40.0, "ram_gb": 83.5, "sm_major": 8, "profile": 3}),
                "pro_a100_80g": ("pro", {"device_tier": "a100_80g", "device_type": "high_vram_gpu", "vram_gb": 80.0, "ram_gb": 167.0, "sm_major": 8, "profile": 1}),
            }
            for bucket, (cmode, hw) in hw_map.items():
                for t in matrix[bucket]["tiers"]:
                    plan = resolve_runtime_plan(hw, t["preset_key"], compute_mode=cmode, triton_available=True)
                    self.assertEqual(t["steps"], plan["steps"], f"{bucket}.{t['preset_key']} steps mismatch")
                    self.assertEqual(t["guidance_phases"], plan["guidance_phases"], f"{bucket}.{t['preset_key']} phases mismatch")
                    self.assertEqual(t["steps2"], plan["steps2"], f"{bucket}.{t['preset_key']} steps2 mismatch")
                    self.assertEqual(t["post_upscale_2x"], plan["post_upscale_2x"], f"{bucket}.{t['preset_key']} post_upscale_2x mismatch")
                    self.assertEqual(t["spatial_upsampling"], plan["spatial_upsampling"], f"{bucket}.{t['preset_key']} spatial_upsampling mismatch")

    def test_pacing_mode_defaults_unified_to_narrative(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            client = self._make_client(td)

            # /api/prompt/byo-pack default duration 30s + narrative = 2 acts, 4 beats/act
            r_byo = client.post("/api/prompt/byo-pack", json={"idea": "测试剧本", "duration_sec": 30})
            self.assertEqual(r_byo.status_code, 200)
            self.assertEqual(r_byo.json()["num_acts"], 2)
            self.assertEqual(r_byo.json()["beats_per_act"], 4)

            # /api/prompt/lint default pacing_mode should be narrative (not fast_cut)
            with patch("main.lint_prompts", return_value={"issues": []}) as mock_lint:
                r_lint = client.post("/api/prompt/lint", json={"scene_lock": "s", "acts": ["a"]})
                self.assertEqual(r_lint.status_code, 200)
                self.assertEqual(mock_lint.call_args.kwargs.get("pacing_mode"), "narrative")

            # /api/prompt/autofix default pacing_mode should be narrative
            with patch("main.auto_fix_prompts", return_value={"scene_lock": "s", "acts": ["a"]}) as mock_fix:
                r_fix = client.post("/api/prompt/autofix", json={"scene_lock": "s", "acts": ["a"]})
                self.assertEqual(r_fix.status_code, 200)
                self.assertEqual(mock_fix.call_args.kwargs.get("pacing_mode"), "narrative")

            # /api/director/vision-suggest default pacing_mode should be narrative
            with patch.object(client.app.state.job_mgr, "start_vision_director_job", return_value={"job_id": "v1"}) as mock_vis:
                r_vis = client.post(
                    "/api/director/vision-suggest",
                    files={"ref_image": ("a.png", b"\x89PNG\r\n\x1a\nfake", "image/png")},
                )
                self.assertEqual(r_vis.status_code, 200)
                self.assertEqual(mock_vis.call_args.kwargs.get("pacing_mode"), "narrative")

    def test_jm_pipeline_use_storyboard_fallback_is_false(self) -> None:
        jm_src = (SRC / "jm_pipeline.py").read_text(encoding="utf-8")
        self.assertNotIn('j.get("use_storyboard", True)', jm_src)
        self.assertNotIn('job.get("use_storyboard", True)', jm_src)

    def test_optional_advanced_inference_params_passthrough(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            client = self._make_client(td)
            # Prevent real background thread spawn during API contract assertions
            with patch.object(client.app.state.job_mgr, "_launch_phase_thread"):
                # 1) Omitting optional params preserves None (backward compatible)
                r_def = client.post(
                    "/api/jobs",
                    data={
                        "mode": "pro",
                        "accounts_json": json.dumps(["pro_a"]),
                        "account_tiers_json": json.dumps({"pro_a": "pro"}),
                        "gpu": "A100",
                        "high_mem": "true",
                        "duration_sec": "5",
                        "preset_key": "quality",
                        "scene_lock": "Hero in rain",
                        "acts_json": json.dumps(["Walks forward"]),
                    },
                )
                self.assertEqual(r_def.status_code, 200, r_def.text)
                j_def = r_def.json()["job"]
                self.assertIsNone(j_def.get("first_block_cache_threshold"))
                self.assertIsNone(j_def.get("h3_reference_compression"))
                self.assertIsNone(j_def.get("use_32b_te"))
                self.assertIsNone(j_def.get("lock_single_model"))

                # 2) Passing explicit optional params persists on job and reaches remote spec
                r_opt = client.post(
                    "/api/jobs",
                    data={
                        "mode": "pro",
                        "accounts_json": json.dumps(["pro_a"]),
                        "account_tiers_json": json.dumps({"pro_a": "pro"}),
                        "gpu": "A100",
                        "high_mem": "true",
                        "duration_sec": "5",
                        "preset_key": "quality",
                        "scene_lock": "Hero in rain",
                        "acts_json": json.dumps(["Walks forward"]),
                        "first_block_cache_threshold": "0.08",
                        "h3_reference_compression": "on",
                        "use_32b_te": "true",
                        "lock_single_model": "false",
                        "force_interrupt": "true",
                    },
                )
                self.assertEqual(r_opt.status_code, 200, r_opt.text)
                j_opt = r_opt.json()["job"]
                self.assertAlmostEqual(j_opt["first_block_cache_threshold"], 0.08)
                self.assertEqual(j_opt["h3_reference_compression"], "on")
                self.assertIs(j_opt["use_32b_te"], True)
                self.assertIs(j_opt["lock_single_model"], False)

            # Verify _attach_optional_inference_opts / pipeline spec payload
            captured_specs = []
            jm = H3JobManager(adapter=_DummyAdapter(), jobs_dir=Path(td) / "jobs2")

            def _fake_remote(**kwargs):
                captured_specs.append(dict(kwargs.get("spec") or {}))
                raise InterruptedError("stop after capture")

            jm._run_remote_single_clip = _fake_remote
            j_direct = jm.create_and_start_job(
                mode="pro",
                accounts=["pro_a"],
                account_tiers={"pro_a": "pro"},
                gpu="A100",
                high_mem=True,
                duration_sec=5,
                preset_key="quality",
                scene_lock="Hero in rain",
                acts=["Walks forward"],
                first_block_cache_threshold=0.08,
                h3_reference_compression="strong",
                use_32b_te=True,
                lock_single_model=False,
                auto_start=False,
            )
            jm._run_audition_worker(j_direct["job_id"])
            self.assertEqual(len(captured_specs), 1)
            sp = captured_specs[0]
            self.assertAlmostEqual(sp["first_block_cache_threshold"], 0.08)
            self.assertEqual(sp["ref_compression"], "strong")
            self.assertIs(sp["use_32b_te"], True)
            self.assertIs(sp["lock_single_model"], False)


if __name__ == "__main__":
    unittest.main()
