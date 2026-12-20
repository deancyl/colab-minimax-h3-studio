#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unit tests for standalone multi-GPU Wan2GP Attention & RefComp A/B benchmark."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import bench_attention_ab as bench  # noqa: E402


class TestBenchAttentionAB(unittest.TestCase):
    def test_t4_matrix_priority_and_binary_vram(self) -> None:
        gpu = bench.detect_gpu("Tesla T4", 15360, "7.5")
        self.assertEqual(gpu["vram_gib"], 15.0)
        self.assertEqual(gpu["tier"], "t4_16g")
        self.assertEqual(gpu["sm_str"], "sm_75")

        mat = bench.select_benchmark_matrix(gpu)
        modes = [r["mode"] for r in mat["runs"]]
        self.assertEqual(modes, ["sdpa", "sage", "sol3"])
        self.assertEqual(mat["precision"], "fp16")
        self.assertEqual(mat["profile"], 5)
        self.assertEqual(mat["resolution"], "832x480")
        self.assertEqual(mat["guidance_phases"], 1)

    def test_l4_matrix_sm89(self) -> None:
        gpu = bench.detect_gpu("NVIDIA L4", 23034, "8.9")
        self.assertEqual(gpu["tier"], "l4_24g")
        self.assertEqual(gpu["sm_str"], "sm_89")
        mat = bench.select_benchmark_matrix(gpu)
        self.assertEqual([r["mode"] for r in mat["runs"]], ["sdpa", "sol", "sol3", "sage2"])
        self.assertEqual(mat["precision"], "bf16")
        self.assertEqual(mat["profile"], 4)

    def test_a100_h100_blackwell_tiers(self) -> None:
        a100 = bench.detect_gpu("NVIDIA A100-SXM4-40GB", 40960, "8.0")
        h100 = bench.detect_gpu("NVIDIA H100 80GB HBM3", 81559, "9.0")
        b200 = bench.detect_gpu("NVIDIA B200", 196608, "12.0")

        self.assertEqual(bench.select_benchmark_matrix(a100)["profile"], 3)
        self.assertEqual(bench.select_benchmark_matrix(h100)["profile"], 1)
        b_modes = [r["mode"] for r in bench.select_benchmark_matrix(b200)["runs"]]
        self.assertIn("sage3", b_modes)
        self.assertIn("sage2", b_modes)

    def test_t4_hardware_guard_filters_manual_override(self) -> None:
        gpu = bench.detect_gpu("Tesla T4", 15360, "7.5")
        mat = bench.select_benchmark_matrix(gpu, modes_override=["sdpa", "sage2", "sage3", "sol", "sol3"])
        self.assertEqual([r["mode"] for r in mat["runs"]], ["sdpa", "sol3"])
        skipped_modes = {s["mode"] for s in mat["skipped_at_plan"]}
        self.assertEqual(skipped_modes, {"sage2", "sage3", "sol"})

    def test_quality_720p_and_ref_compression_schema(self) -> None:
        l4 = bench.detect_gpu("NVIDIA L4", 23034, "8.9")
        mat = bench.select_benchmark_matrix(l4, quality_720p=True, ref_image="/content/ref.png")
        self.assertEqual(mat["resolution"], "1280x720")
        self.assertEqual(mat["guidance_phases"], 2)
        self.assertEqual(mat["steps2"], 3)

        t4 = bench.detect_gpu("Tesla T4", 15360, "7.5")
        t4_mat = bench.select_benchmark_matrix(t4, quality_720p=True)
        self.assertEqual(t4_mat["steps2"], 2)

        ref_run = [r for r in mat["runs"] if r["kind"] == "ref_compression"][-1]
        task, cli = bench.build_wgp_task_and_cli(
            ref_run,
            mat,
            task_file=Path("/content/task.json"),
            output_dir=Path("/content/out"),
            ref_image="/content/ref.png",
        )
        self.assertEqual(task["model_type"], "minimax_h3_ref2va_hyperflow")
        self.assertEqual(task["video_prompt_type"], "I")
        self.assertEqual(task["image_refs"], ["/content/ref.png"])
        self.assertEqual(task["custom_settings"]["h3_reference_compression"], "on")
        self.assertEqual(task["overrides"], "attention_mode='sol3'")
        self.assertIn("--bf16", cli)

    def test_parse_timings_and_summary_table(self) -> None:
        sample_log = "\n".join(
            [
                "Denoising steps: 100%|██████████| 6/6 [01:30<00:00, 15.00s/it]",
                "Decoding video VAE: 100%|██████████| 8/8 [00:40<00:00, 5.00s/it]",
            ]
        )
        t = bench.parse_wgp_phase_timings(sample_log)
        self.assertEqual(t["denoise_sec"], 90.0)
        self.assertEqual(t["decode_sec"], 40.0)

        table = bench.format_summary_table(
            [
                {"label": "attn_sdpa", "kind": "attention", "mode": "sdpa", "status": "ok", "wall_sec": 200.0, "denoise_sec": 90.0, "decode_sec": 40.0, "peak_vram_gib": 13.2},
                {"label": "attn_sage", "kind": "attention", "mode": "sage", "status": "ok", "wall_sec": 125.0, "denoise_sec": 55.0, "decode_sec": 40.0, "peak_vram_gib": 13.0},
            ]
        )
        self.assertIn("1.00x", table)
        self.assertIn("1.60x", table)

    def test_cli_dry_run_zero_gpu(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPTS_DIR / "bench_attention_ab.py"),
                "--dry-run",
                "--gpu-override",
                "Tesla T4",
                "--vram-mb",
                "15360",
                "--sm",
                "7.5",
            ],
            capture_output=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr.decode("utf-8", errors="replace"))
        data = json.loads(proc.stdout.decode("utf-8"))
        self.assertEqual(data["gpu"]["tier"], "t4_16g")
        self.assertEqual([r["mode"] for r in data["matrix"]["runs"]], ["sdpa", "sage", "sol3"])


if __name__ == "__main__":
    unittest.main()
