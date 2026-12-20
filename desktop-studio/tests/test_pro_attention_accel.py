#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""TDD unit tests for Pro-only SparseGP v1.2.2 + SageGP v1.0.6 attention acceleration."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import remote_worker as rw  # noqa: E402


class TestProAttentionAccel(unittest.TestCase):
    def test_platform_compatibility_guard(self) -> None:
        self.assertTrue(rw._is_sagegp_platform_compatible("linux", "2.14.1+cu130", "13.0", 8))
        self.assertTrue(rw._is_sagegp_platform_compatible("linux", "2.10.0", "13.1", 9))
        self.assertFalse(rw._is_sagegp_platform_compatible("win32", "2.14.1+cu130", "13.0", 8))
        self.assertFalse(rw._is_sagegp_platform_compatible("linux", "2.9.9+cu130", "13.0", 8))
        self.assertFalse(rw._is_sagegp_platform_compatible("linux", "2.14.1+cu124", "12.4", 8))
        self.assertFalse(rw._is_sagegp_platform_compatible("linux", "2.14.1+cu130", "13.0", 7))
        self.assertFalse(rw._is_sagegp_platform_compatible("linux", "2.14.1+cu130", "", 8))

    def test_free_t4_strictly_isolated(self) -> None:
        t4_hw = {
            "device_tier": "t4_16g",
            "device_type": "t4_free",
            "sm_major": 7,
            "ram_gb": 12.7,
            "precision": "fp16",
            "attention": "sdpa",
            "profile": 5,
        }
        status_path = ROOT / "data" / "_tmp_test_t4_status.json"
        try:
            with mock.patch("subprocess.run") as m_run:
                res = rw._ensure_pro_attn_wheels(t4_hw, "free", status_path, 0.0)
                m_run.assert_not_called()
            self.assertFalse(res["sparsegp_ready"])
            self.assertFalse(res["sagegp_ready"])
            self.assertFalse(res["sage2_probe_ok"])

            # Even if caller mistakenly passes sage2_available=True on Free T4, stay on sdpa
            plan = rw.resolve_runtime_plan(t4_hw, "quality", compute_mode="free", sage2_available=True)
            self.assertEqual(plan["attention_mode"], "sdpa")
            self.assertEqual(plan["attention_override"], "")
        finally:
            if status_path.exists():
                status_path.unlink()

    def test_pro_l4_and_a100_40g_quality_route_sage2_without_override(self) -> None:
        l4_hw = {"device_tier": "l4_24g", "sm_major": 8, "ram_gb": 53.0, "precision": "bf16"}
        a100_40_hw = {"device_tier": "a100_40g", "sm_major": 8, "ram_gb": 83.0, "precision": "bf16"}
        a100_80_hw = {"device_tier": "a100_80g", "sm_major": 8, "ram_gb": 167.0, "precision": "bf16"}

        # L4 quality: sage2 enabled when probe passes, sdpa when unavailable; override stays ""
        p_l4_on = rw.resolve_runtime_plan(l4_hw, "quality", compute_mode="pro", triton_available=True, sage2_available=True)
        self.assertEqual(p_l4_on["attention_mode"], "sage2")
        self.assertEqual(p_l4_on["attention_override"], "")
        self.assertIn("Sage2", p_l4_on["strategy_summary"])

        p_l4_off = rw.resolve_runtime_plan(l4_hw, "quality", compute_mode="pro", triton_available=True, sage2_available=False)
        self.assertEqual(p_l4_off["attention_mode"], "sdpa")
        self.assertEqual(p_l4_off["attention_override"], "")
        self.assertIn("SDPA", p_l4_off["strategy_summary"])

        # A100 40G quality (2-phase): sage2 enabled when probe passes; override stays ""
        p_a40_on = rw.resolve_runtime_plan(a100_40_hw, "quality", compute_mode="pro", triton_available=True, sage2_available=True)
        self.assertEqual(p_a40_on["attention_mode"], "sage2")
        self.assertEqual(p_a40_on["attention_override"], "")
        self.assertIn("Sage2", p_a40_on["strategy_summary"])

        p_a40_off = rw.resolve_runtime_plan(a100_40_hw, "quality", compute_mode="pro", triton_available=True, sage2_available=False)
        self.assertEqual(p_a40_off["attention_mode"], "sdpa")
        self.assertEqual(p_a40_off["attention_override"], "")

        # A100 80G non-distilled 18-step cinema final stays strictly on pure SDPA
        p_a80_on = rw.resolve_runtime_plan(a100_80_hw, "quality", compute_mode="pro", triton_available=True, sage2_available=True)
        self.assertEqual(p_a80_on["attention_mode"], "sdpa")
        self.assertEqual(p_a80_on["attention_override"], "")

    def test_pro_sol_tiers_keep_sol_override_unchanged(self) -> None:
        l4_hw = {"device_tier": "l4_24g", "sm_major": 8, "ram_gb": 53.0, "precision": "bf16"}
        for preset in ("speed", "balanced", "director_cut", "quality_480p"):
            plan = rw.resolve_runtime_plan(l4_hw, preset, compute_mode="pro", triton_available=True, sage2_available=True)
            self.assertEqual(plan["attention_override"], "sol")
            self.assertEqual(plan["attention_mode"], "sdpa")

    def test_pro_wheel_install_failure_soft_degrades(self) -> None:
        l4_hw = {"device_tier": "l4_24g", "sm_major": 8, "ram_gb": 53.0, "precision": "bf16"}
        status_path = ROOT / "data" / "_tmp_test_l4_fail_status.json"
        try:
            with (
                mock.patch.object(rw, "_is_sagegp_platform_compatible", return_value=True),
                mock.patch("importlib.util.find_spec", side_effect=lambda name: object() if name == "triton" else None),
                mock.patch("subprocess.run", side_effect=subprocess.TimeoutExpired(cmd=["pip"], timeout=90)),
            ):
                res = rw._ensure_pro_attn_wheels(l4_hw, "pro", status_path, 0.0)
            self.assertFalse(res["sparsegp_ready"])
            self.assertFalse(res["sagegp_ready"])
            self.assertFalse(res["sage2_probe_ok"])
            self.assertTrue(res.get("notes"))
        finally:
            if status_path.exists():
                status_path.unlink()

    def test_build_wan2gp_task_sage2_no_conflicting_override(self) -> None:
        l4_hw = {"device_tier": "l4_24g", "sm_major": 8, "ram_gb": 53.0, "precision": "bf16"}
        task = rw.build_wan2gp_task(
            scene_lock="舞台",
            action_text="微笑",
            preset_key="quality",
            num_frames=124,
            seed=7,
            compute_mode="pro",
            hw=l4_hw,
            sage2_available=True,
        )
        self.assertNotIn("overrides", task)


if __name__ == "__main__":
    unittest.main()
