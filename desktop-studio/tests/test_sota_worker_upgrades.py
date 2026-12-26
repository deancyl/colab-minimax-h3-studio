#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unit tests for SOTA worker upgrades: T4 SparseGP sm_75, Wan2GP capability detection,
non-distilled cache guardrails, use_32b_te, ref_compression and lock_single_model hardening.
"""

from __future__ import annotations

import io
import math
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import remote_worker as rw  # noqa: E402


class TestSotaWorkerUpgrades(unittest.TestCase):
    def test_coerce_bool_safe(self) -> None:
        self.assertTrue(rw._coerce_bool(True))
        self.assertTrue(rw._coerce_bool("true"))
        self.assertTrue(rw._coerce_bool("1"))
        self.assertTrue(rw._coerce_bool("ON"))
        self.assertFalse(rw._coerce_bool(False))
        self.assertFalse(rw._coerce_bool("false"))
        self.assertFalse(rw._coerce_bool("0"))
        self.assertFalse(rw._coerce_bool("off"))
        self.assertFalse(rw._coerce_bool(""))
        self.assertIsNone(rw._coerce_bool(None, default=None))
        self.assertFalse(rw._coerce_bool(None, default=False))

    def test_use_32b_te_l4_balanced_and_ram_guard(self) -> None:
        l4_high_ram = {"device_tier": "l4_24g", "sm_major": 8, "ram_gb": 53.0, "precision": "bf16"}
        l4_low_ram = {"device_tier": "l4_24g", "sm_major": 8, "ram_gb": 16.0, "precision": "bf16"}

        p_on = rw.resolve_runtime_plan(
            l4_high_ram, "balanced", compute_mode="pro", triton_available=True, use_32b_te=True
        )
        self.assertIn("gguf_q4_k_m", p_on["config"])
        self.assertIn("32B Q4", p_on["strategy_summary"])

        p_off = rw.resolve_runtime_plan(
            l4_high_ram, "balanced", compute_mode="pro", triton_available=True, use_32b_te=False
        )
        self.assertIn("distilled_4b", p_off["config"])

        p_low = rw.resolve_runtime_plan(
            l4_low_ram, "balanced", compute_mode="pro", triton_available=True, use_32b_te=True
        )
        self.assertIn("distilled_4b", p_low["config"])

        # Coercing string "false" must stay False
        p_str = rw.resolve_runtime_plan(
            l4_high_ram,
            "balanced",
            compute_mode="pro",
            triton_available=True,
            use_32b_te=bool(rw._coerce_bool("false", default=False)),
        )
        self.assertIn("distilled_4b", p_str["config"])

    def test_t4_sparsegp_plan_enable_and_default_safe(self) -> None:
        t4_hw = {
            "device_tier": "t4_16g",
            "device_type": "t4_free",
            "sm_major": 7,
            "ram_gb": 12.7,
            "precision": "fp16",
            "attention": "sdpa",
            "profile": 5,
        }
        p_default = rw.resolve_runtime_plan(t4_hw, "balanced", compute_mode="free", triton_available=True)
        self.assertEqual(p_default["attention_mode"], "sdpa")
        self.assertEqual(p_default["attention_override"], "")
        self.assertIsNone(p_default["attention_sparsity"])

        p_on = rw.resolve_runtime_plan(
            t4_hw, "balanced", compute_mode="free", triton_available=True, sparsegp_t4_available=True
        )
        self.assertEqual(p_on["attention_override"], "sol")
        self.assertEqual(p_on["attention_sparsity"], 1.2)
        self.assertIn("SparseGP T4 sm_75", p_on["strategy_summary"])

        t_on = rw.build_wan2gp_task(
            scene_lock="street",
            action_text="walks",
            preset_key="speed",
            num_frames=124,
            seed=1,
            compute_mode="free",
            hw=t4_hw,
            sparsegp_t4_available=True,
        )
        # On local Windows without triton, guard keeps override off unless triton mocked.
        with mock.patch("importlib.util.find_spec", return_value=object()):
            t_on_triton = rw.build_wan2gp_task(
                scene_lock="street",
                action_text="walks",
                preset_key="speed",
                num_frames=124,
                seed=1,
                compute_mode="free",
                hw=t4_hw,
                sparsegp_t4_available=True,
            )
        self.assertIsInstance(t_on, dict)
        self.assertEqual(t_on_triton.get("overrides"), "attention_mode='sol'")
        self.assertEqual(t_on_triton.get("attention_sparsity"), 1.4)

    def test_ensure_t4_sparsegp_wheel_enable_and_fallback_reasons(self) -> None:
        t4_hw = {"device_tier": "t4_16g", "sm_major": 7, "ram_gb": 12.7}
        l4_hw = {"device_tier": "l4_24g", "sm_major": 8, "ram_gb": 53.0}
        with tempfile.TemporaryDirectory() as td:
            status_path = Path(td) / "status.json"

            # Pro L4 is skipped by the T4 helper
            r_skip = rw._ensure_t4_sparsegp_wheel(l4_hw, "pro", status_path, 0.0)
            self.assertFalse(r_skip["probe_ok"])
            self.assertTrue(r_skip["reason"].startswith("skipped("))

            # Free T4 defaults OFF (benchmarked slower than SDPA across N=1024..16384 on sm_75)
            with (
                mock.patch.dict(rw.os.environ, {}, clear=False),
                mock.patch.object(rw.sys, "platform", "linux"),
                mock.patch("subprocess.run") as m_run,
            ):
                rw.os.environ.pop("H3_ENABLE_T4_SPARSEGP", None)
                r_default_off = rw._ensure_t4_sparsegp_wheel(t4_hw, "free", status_path, 0.0)
            self.assertFalse(r_default_off["sparsegp_ready"])
            self.assertFalse(r_default_off["probe_ok"])
            self.assertEqual(r_default_off["attention_override"], "")
            self.assertIn("disabled_by_default", r_default_off["reason"])
            m_run.assert_not_called()

            # Missing triton (with explicit opt-in) -> fallback sdpa with explicit log
            buf = io.StringIO()
            with (
                mock.patch.dict(rw.os.environ, {"H3_ENABLE_T4_SPARSEGP": "1"}, clear=False),
                mock.patch.object(rw.sys, "platform", "linux"),
                mock.patch("importlib.util.find_spec", return_value=None),
                redirect_stdout(buf),
            ):
                r_no_triton = rw._ensure_t4_sparsegp_wheel(t4_hw, "free", status_path, 0.0)
            self.assertFalse(r_no_triton["probe_ok"])
            self.assertEqual(r_no_triton["attention_override"], "")
            self.assertIn("no_triton", r_no_triton["reason"])
            self.assertIn("SparseGP T4 sm_75", buf.getvalue())

            # Pip failure (with explicit opt-in) -> fallback sdpa without raising
            buf = io.StringIO()
            with (
                mock.patch.dict(rw.os.environ, {"H3_ENABLE_T4_SPARSEGP": "1"}, clear=False),
                mock.patch.object(rw.sys, "platform", "linux"),
                mock.patch("importlib.util.find_spec", side_effect=lambda n: object() if n == "triton" else None),
                mock.patch("subprocess.run", side_effect=subprocess.TimeoutExpired(cmd=["pip"], timeout=90)),
                redirect_stdout(buf),
            ):
                r_pip_fail = rw._ensure_t4_sparsegp_wheel(t4_hw, "free", status_path, 0.0)
            self.assertFalse(r_pip_fail["probe_ok"])
            self.assertIn("pip_err=TimeoutExpired", r_pip_fail["reason"])
            self.assertIn("SparseGP T4 sm_75", buf.getvalue())

            # Numerical probe failure (with explicit opt-in) -> fallback sdpa
            buf = io.StringIO()
            with (
                mock.patch.dict(rw.os.environ, {"H3_ENABLE_T4_SPARSEGP": "1"}, clear=False),
                mock.patch.object(rw.sys, "platform", "linux"),
                mock.patch("importlib.util.find_spec", return_value=object()),
                mock.patch.object(rw, "_probe_sparsegp_t4_numeric", return_value=(False, "low_cosine(0.9100)")),
                redirect_stdout(buf),
            ):
                r_probe_fail = rw._ensure_t4_sparsegp_wheel(t4_hw, "free", status_path, 0.0)
            self.assertTrue(r_probe_fail["sparsegp_ready"])
            self.assertFalse(r_probe_fail["probe_ok"])
            self.assertEqual(r_probe_fail["attention_override"], "")
            self.assertIn("low_cosine", r_probe_fail["reason"])
            self.assertIn("SparseGP T4 sm_75", buf.getvalue())

            # Install + probe success (with explicit opt-in) -> enabled(sol)
            buf = io.StringIO()
            fake_ok = mock.Mock(returncode=0)
            with (
                mock.patch.dict(rw.os.environ, {"H3_ENABLE_T4_SPARSEGP": "1"}, clear=False),
                mock.patch.object(rw.sys, "platform", "linux"),
                mock.patch("importlib.util.find_spec", side_effect=lambda n: object() if n == "triton" else None),
                mock.patch("subprocess.run", return_value=fake_ok),
                mock.patch.object(rw, "_probe_sparsegp_t4_numeric", return_value=(True, "probe_ok(cos=0.9951)")),
                redirect_stdout(buf),
            ):
                r_ok = rw._ensure_t4_sparsegp_wheel(t4_hw, "free", status_path, 0.0)
            self.assertTrue(r_ok["sparsegp_ready"])
            self.assertTrue(r_ok["probe_ok"])
            self.assertEqual(r_ok["attention_override"], "sol")
            self.assertIn("SparseGP T4 sm_75", buf.getvalue())
            self.assertIn("已启用", buf.getvalue())

    def test_detect_wan2gp_capabilities(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            caps_empty = rw._detect_wan2gp_capabilities(root)
            self.assertFalse(any(caps_empty.values()))

            (root / "wgp.py").write_text(
                '\ufeffif model_def.get("first_block_cache"): pass\n'
                'supported.add("mag")\nsupported.add("tea")\n',
                encoding="utf-8",
            )
            d_dir = root / "defaults"
            d_dir.mkdir()
            (d_dir / "minimax_h3_dwd.json").write_text("{}", encoding="utf-8")
            (d_dir / "dbm_lightvae.json").write_text("{}", encoding="utf-8")
            (d_dir / "soulmancer_pdd_2step.json").write_text("{}", encoding="utf-8")

            caps = rw._detect_wan2gp_capabilities(root)
            self.assertTrue(caps["first_block_cache"])
            self.assertTrue(caps["mag_cache"])
            self.assertTrue(caps["tea_cache"])
            self.assertFalse(caps["spectrum_cache"])
            self.assertTrue(caps["dwd"])
            self.assertTrue(caps["lightvae"])
            self.assertTrue(caps["pdd_2step"])

    def test_a100_nondistilled_cache_capabilities_and_hyperflow_block(self) -> None:
        a80_hw = {"device_tier": "a100_80g", "sm_major": 8, "vram_gb": 80.0}
        l4_hw = {"device_tier": "l4_24g", "sm_major": 8, "vram_gb": 22.5}

        # Supported mag cache on A100 80G 18-step non-distilled
        t_mag = rw.build_wan2gp_task(
            scene_lock="studio",
            action_text="camera pans",
            preset_key="quality",
            num_frames=124,
            seed=1,
            compute_mode="pro",
            hw=a80_hw,
            first_block_cache_threshold=0.12,
            skip_steps_cache_type="mag",
            wan2gp_caps={"mag_cache": True, "first_block_cache": False},
        )
        self.assertEqual(t_mag.get("skip_steps_cache_type"), "mag")
        self.assertEqual(t_mag.get("skip_steps_multiplier"), 0.12)

        # Disabled when Wan2GP capability check reports unsupported
        t_no_cap = rw.build_wan2gp_task(
            scene_lock="studio",
            action_text="camera pans",
            preset_key="quality",
            num_frames=124,
            seed=1,
            compute_mode="pro",
            hw=a80_hw,
            first_block_cache_threshold=0.08,
            skip_steps_cache_type="first_block",
            wan2gp_caps={"first_block_cache": False},
        )
        self.assertNotIn("skip_steps_cache_type", t_no_cap)

        # Reject NaN / invalid cache type
        for bad_thr, bad_type in ((float("nan"), "mag"), (math.inf, "tea"), (0.08, "unknown")):
            t_bad = rw.build_wan2gp_task(
                scene_lock="studio",
                action_text="camera pans",
                preset_key="quality",
                num_frames=124,
                seed=1,
                compute_mode="pro",
                hw=a80_hw,
                first_block_cache_threshold=bad_thr,
                skip_steps_cache_type=bad_type,
                wan2gp_caps={"mag_cache": True, "tea_cache": True, "first_block_cache": True},
            )
            self.assertNotIn("skip_steps_cache_type", t_bad)

        # Strictly forbidden on 4-8 step HyperFlow (L4 speed / balanced)
        for preset in ("speed", "balanced"):
            t_hf = rw.build_wan2gp_task(
                scene_lock="studio",
                action_text="camera pans",
                preset_key=preset,
                num_frames=124,
                seed=1,
                compute_mode="pro",
                hw=l4_hw,
                first_block_cache_threshold=0.08,
                skip_steps_cache_type="mag",
                wan2gp_caps={"mag_cache": True, "first_block_cache": True},
            )
            self.assertNotIn("skip_steps_cache_type", t_hf)

        # lock_single_model=True blocks non-distilled cache as well
        t_locked = rw.build_wan2gp_task(
            scene_lock="studio",
            action_text="camera pans",
            preset_key="quality",
            num_frames=124,
            seed=1,
            compute_mode="pro",
            hw=a80_hw,
            lock_single_model=True,
            first_block_cache_threshold=0.08,
            skip_steps_cache_type="first_block",
            wan2gp_caps={"first_block_cache": True},
        )
        self.assertNotIn("skip_steps_cache_type", t_locked)

    def test_ref_compression_hardening_bad_hw_values(self) -> None:
        bad_hw = {"device_tier": "l4_24g", "vram_gb": "N/A", "sm_major": "bad"}
        t_bad = rw.build_wan2gp_task(
            scene_lock="girl",
            action_text="waves",
            preset_key="balanced",
            num_frames=124,
            seed=1,
            compute_mode="pro",
            hw=bad_hw,
            image_refs=["/content/ref.png"],
            ref_compression="on",
        )
        self.assertNotIn("custom_settings", t_bad)


if __name__ == "__main__":
    unittest.main()
