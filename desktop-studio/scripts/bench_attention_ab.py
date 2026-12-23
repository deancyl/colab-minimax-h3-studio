#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Independent multi-GPU Attention & Ref-Compression A/B benchmark for Wan2GP (MiniMax-H3).

Designed for Google Colab (prioritizing Free T4 sm_75, then Pro L4 sm_89, A100 sm_80,
H100 sm_90, and Blackwell sm_100+/sm_120). Strictly standalone: does NOT modify any
production files in `src/`.

Typical Colab usage:
  1) Fast probe only (no model download):
     python3 bench_attention_ab.py --probe-only
  2) Free T4 A/B (sdpa vs sage vs sol3, auto-detected):
     python3 bench_attention_ab.py --install-sage
  3) Pro L4 / A100 / H100 A/B (sdpa vs sol vs sol3 vs sage2, auto-detected):
     python3 bench_attention_ab.py --install-sage2
  4) Also compare 720p 2-phase quality preset:
     python3 bench_attention_ab.py --install-sage2 --quality-720p
  5) Also compare Ref2VA `h3_reference_compression` (off vs on):
     python3 bench_attention_ab.py --ref-image /content/ref.png
  6) Local zero-GPU plan check:
     py -3 scripts/bench_attention_ab.py --dry-run --gpu-override "Tesla T4" --vram-mb 15360 --sm 7.5
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

WAN2GP_DEFAULT_DIR = Path("/content/Wan2GP")
WAN2GP_REPO_URL = "https://github.com/deepbeepmeep/Wan2GP.git"
DEFAULT_OUT_DIR = Path("/content/h3_ab_bench")
PRO_SPARSEGP_WHEEL_URL = (
    "https://github.com/deepbeepmeep/SparseGP/releases/download/v1.2.2/"
    "sparsegp-1.2.2-py3-none-any.whl"
)
PRO_SAGEGP_WHEEL_URL = (
    "https://github.com/deepbeepmeep/SageGP/releases/download/v1.0.6/"
    "sagegp-1.0.6%2Bcu130torch2.10.0andhigher-cp310-abi3-linux_x86_64.whl"
)

DEFAULT_PROMPT = (
    "integrated_multimodal_description: [Shot 1] A sunlit courtyard at golden hour. "
    "A young violinist in a dark navy coat slowly lifts the bow and plays a calm, expressive phrase "
    "while warm breeze drifts through ginkgo leaves behind her. Smooth slow dolly-in medium shot, "
    "natural cinematic lighting, steady framing.\n"
    "overall_soundscape: Clear solo violin melody with gentle wind rustling leaves.\n"
    "non_diegetic_music: N/A"
)

REF_PROMPT = (
    "subject_definitions: <Subject 1> is the person shown in <Picture 1>.\n"
    "summary: [reference generation] <Subject 1> walks slowly along a sunlit stone terrace at dusk.\n"
    "retention_analysis: <Subject 1> (appears in [Shot 1], consistent face, hair, and outfit).\n"
    "integrated_multimodal_description: [Shot 1] Medium tracking shot following <Subject 1> "
    "from <Picture 1> walking calmly toward the camera, pausing to smile softly under warm lantern light.\n"
    "overall_soundscape: Gentle footsteps on stone and quiet evening breeze.\n"
    "non_diegetic_music: N/A"
)

CORE_PACKAGES = [
    "optimum-quanto==0.2.7",
    "comfy-kitchen==0.2.35",
    "gguf==0.17.1",
    "flash-linear-attention==0.4.1",
    "diffusers==0.36.0",
    "transformers==4.54.0",
    "accelerate>=1.1.1",
    "av",
    "ffmpeg-python",
    "soundfile",
    "mutagen",
    "pyloudnorm",
    "librosa==0.11.0",
    "orjson==3.11.6",
    "loguru",
    "ftfy",
    "piexif",
    "nvidia-ml-py",
    "xxhash",
    "munch",
    "omegaconf",
    "hydra-core",
    "easydict",
    "conformer==0.3.2",
    "s3tokenizer",
    "vector_quantize_pytorch==1.27.19",
    "numpy==2.1.2",
    "num2words==0.5.14",
    "torchdiffeq>=0.2.5",
    "peft==0.17.0",
    "gradio==5.29.0",
    "dashscope",
    "huggingface_hub[hf_xet]",
    "hf_xet>=1.5.2",
    "imageio",
    "imageio-ffmpeg",
    "gitpython==3.1.45",
    "misaki",
    "markdown",
]

VALID_MODES = ("sdpa", "sage", "sage2", "sage3", "sol", "sol3")


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    text = json.dumps(data, ensure_ascii=False, indent=2)
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _decode_bytes(raw: bytes) -> str:
    for enc in ("utf-8", "gbk", "cp936", "latin1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _parse_sm(raw: str, gpu_name: str, vram_gib: float) -> Tuple[int, int]:
    m = re.search(r"(\d+)\.(\d+)", str(raw or ""))
    if m:
        return int(m.group(1)), int(m.group(2))
    up = str(gpu_name or "").upper()
    if "T4" in up:
        return 7, 5
    if "L4" in up:
        return 8, 9
    if "A100" in up:
        return 8, 0
    if "H100" in up or "H200" in up:
        return 9, 0
    if any(k in up for k in ("B200", "RTX 50", "RTX PRO 6000", "BLACKWELL")):
        return 12, 0
    if "G4" in up:
        return 8, 9
    return (8, 0) if vram_gib >= 20.0 else (7, 5)


def detect_gpu(
    gpu_override: str = "",
    vram_mb_override: int = 0,
    sm_override: str = "",
) -> Dict[str, Any]:
    """Detect NVIDIA GPU metadata using binary MiB -> GiB conversion (/1024)."""
    name = str(gpu_override or "").strip()
    vram_mb = int(vram_mb_override or 0)
    sm_raw = str(sm_override or "").strip()

    if not name or vram_mb <= 0 or not sm_raw:
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total,compute_cap",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                timeout=10,
            )
            if proc.returncode == 0:
                line = _decode_bytes(proc.stdout).strip().splitlines()[0]
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 2:
                    if not name:
                        name = parts[0]
                    if vram_mb <= 0:
                        try:
                            vram_mb = int(float(parts[1]))
                        except ValueError:
                            vram_mb = 0
                if len(parts) >= 3 and not sm_raw:
                    sm_raw = parts[2]
        except Exception:
            pass

    if not name:
        name = "UNKNOWN"
    vram_gib = round(vram_mb / 1024.0, 2) if vram_mb > 0 else 0.0
    sm_major, sm_minor = _parse_sm(sm_raw, name, vram_gib)
    tier = classify_gpu_tier(name, vram_gib, sm_major, sm_minor)

    return {
        "gpu_name": name,
        "vram_mb": vram_mb,
        "vram_gib": vram_gib,
        "sm_major": sm_major,
        "sm_minor": sm_minor,
        "sm_str": f"sm_{sm_major}{sm_minor}",
        "tier": tier,
    }


def classify_gpu_tier(name: str, vram_gib: float, sm_major: int, sm_minor: int) -> str:
    up = str(name or "").upper()
    if sm_major >= 10 or any(k in up for k in ("B200", "BLACKWELL", "RTX PRO 6000", "RTX 50")):
        return "blackwell"
    if vram_gib >= 75.0 or "H100" in up or "H200" in up:
        return "h100_or_80g"
    if vram_gib >= 36.0 or "A100" in up:
        return "a100_40g"
    if vram_gib >= 20.0 or "L4" in up or "G4" in up:
        return "l4_24g"
    if sm_major == 7 or "T4" in up:
        return "t4_16g"
    return "generic_gpu"


def select_benchmark_matrix(
    gpu: Dict[str, Any],
    *,
    quality_720p: bool = False,
    modes_override: Optional[Sequence[str]] = None,
    ref_image: str = "",
) -> Dict[str, Any]:
    """Select the exact single-variable A/B test matrix for the detected GPU tier."""
    tier = str(gpu.get("tier") or "generic_gpu")
    sm_major = int(gpu.get("sm_major") or 7)
    sm_minor = int(gpu.get("sm_minor") or 0)

    if tier == "t4_16g":
        default_modes = ["sdpa", "sage", "sol3"]
        precision = "fp16"
        profile = 5
        config = "distilled_4b,int8_convrot,lower_ram"
        steps, guidance_phases, steps2 = (6, 2, 2) if quality_720p else (6, 1, 0)
        resolution = "1280x720" if quality_720p else "832x480"
        notes = "Priority #1 Free T4 (sm_75): measured empirically on Colab cu130/Triton 3.8 that sage 1.0.6 fails compile and sol3 is 6-10x slower; production stays locked on sdpa."
    elif tier == "l4_24g":
        default_modes = ["sdpa", "sol", "sol3", "sage2"]
        precision = "bf16"
        profile = 4
        config = "distilled_4b,sol_int8"
        steps, guidance_phases, steps2 = (6, 2, 3) if quality_720p else (6, 1, 0)
        resolution = "1280x720" if quality_720p else "832x480"
        notes = "Priority #2 Pro L4 (sm_89 Ada): tests sdpa vs sol (current baseline) vs sol3 vs sage2 (QK int8 + PV fp8)."
    elif tier == "a100_40g":
        default_modes = ["sdpa", "sol", "sol3", "sage2"]
        precision = "bf16"
        profile = 3
        config = "distilled_4b,sol_int8"
        steps, guidance_phases, steps2 = (6, 2, 3) if quality_720p else (6, 1, 0)
        resolution = "1280x720" if quality_720p else "832x480"
        notes = "A100 40GB (sm_80): tests sdpa vs sol vs sol3 vs sage2."
    elif tier == "h100_or_80g":
        default_modes = ["sdpa", "sol", "sol3", "sage2"]
        precision = "bf16"
        profile = 1
        config = "distilled_4b,sol_int8"
        steps, guidance_phases, steps2 = (6, 2, 3) if quality_720p else (6, 1, 0)
        resolution = "1280x720" if quality_720p else "832x480"
        notes = "H100 / 80GB+ class: tests sdpa vs sol vs sol3 vs sage2 with Profile 1 resident."
    elif tier == "blackwell":
        default_modes = ["sdpa", "sol", "sol3", "sage2", "sage3"]
        precision = "bf16"
        profile = 1
        config = "distilled_4b,sol_int8"
        steps, guidance_phases, steps2 = (6, 2, 3) if quality_720p else (6, 1, 0)
        resolution = "1280x720" if quality_720p else "832x480"
        notes = f"Blackwell ({gpu.get('sm_str')}): includes sage3 (FP4/Blackwell) in addition to sage2/sol3."
    else:
        default_modes = ["sdpa", "sage", "sol3"] if sm_major < 8 else ["sdpa", "sol", "sol3", "sage2"]
        precision = "bf16" if sm_major >= 8 else "fp16"
        profile = 4 if sm_major >= 8 else 5
        config = "distilled_4b,int8_convrot,lower_ram"
        steps, guidance_phases, steps2 = (6, 2, 2) if quality_720p else (6, 1, 0)
        resolution = "1280x720" if quality_720p else "832x480"
        notes = f"Generic GPU fallback ({gpu.get('sm_str')}, sm_{sm_major}{sm_minor})."

    if modes_override:
        modes = [m.strip().lower() for m in modes_override if m.strip()]
        invalid = [m for m in modes if m not in VALID_MODES]
        if invalid:
            raise ValueError(f"Unsupported mode(s): {', '.join(invalid)}. Valid: {', '.join(VALID_MODES)}")
    else:
        modes = list(default_modes)

    # Guard hardware floor even if user passed --modes manually
    runs: List[Dict[str, Any]] = []
    skipped: List[Dict[str, str]] = []
    for mode in modes:
        if mode == "sage2" and sm_major < 8:
            skipped.append({"mode": mode, "reason": f"sage2 requires sm_80+ (detected {gpu.get('sm_str')})"})
            continue
        if mode == "sage3" and sm_major < 10:
            skipped.append({"mode": mode, "reason": f"sage3 requires sm_100+ Blackwell (detected {gpu.get('sm_str')})"})
            continue
        if mode == "sol" and precision != "bf16":
            skipped.append({"mode": mode, "reason": f"classic sol requires bf16 (detected {precision} on {gpu.get('sm_str')})"})
            continue
        runs.append(
            {
                "label": f"attn_{mode}",
                "kind": "attention",
                "mode": mode,
                "model_type": "minimax_h3_fl2va_hyperflow",
                "ref_compression": "off",
            }
        )

    if ref_image:
        ref_attn = "sdpa"
        if any(r["mode"] == "sol3" for r in runs):
            ref_attn = "sol3"
        elif any(r["mode"] == "sol" for r in runs):
            ref_attn = "sol"
        for rc in ("off", "on"):
            runs.append(
                {
                    "label": f"ref_comp_{rc}",
                    "kind": "ref_compression",
                    "mode": ref_attn,
                    "model_type": "minimax_h3_ref2va_hyperflow",
                    "ref_compression": rc,
                }
            )

    return {
        "tier": tier,
        "precision": precision,
        "profile": profile,
        "config": config,
        "resolution": resolution,
        "video_length": 124,
        "steps": steps,
        "guidance_phases": guidance_phases,
        "steps2": steps2,
        "seed": 42,
        "runs": runs,
        "skipped_at_plan": skipped,
        "notes": notes,
    }


def build_wgp_task_and_cli(
    run_spec: Dict[str, Any],
    matrix: Dict[str, Any],
    *,
    task_file: Path,
    output_dir: Path,
    ref_image: str = "",
    seed: int = 42,
) -> Tuple[Dict[str, Any], List[str]]:
    """Build exact Wan2GP `wgp_task.json` payload and `wgp.py` CLI args."""
    mode = str(run_spec["mode"])
    kind = str(run_spec.get("kind") or "attention")
    is_ref = kind == "ref_compression" and bool(ref_image)

    task: Dict[str, Any] = {
        "model_type": str(run_spec["model_type"]),
        "prompt": REF_PROMPT if is_ref else DEFAULT_PROMPT,
        "multi_prompts_gen_type": "FG",
        "resolution": str(matrix["resolution"]),
        "video_length": int(matrix["video_length"]),
        "num_inference_steps": int(matrix["steps"]),
        "seed": int(seed),
        "config": str(matrix["config"]),
        "guidance_scale": 1,
        "sample_solver": "euler",
        "flow_shift": 12,
    }
    if int(matrix.get("guidance_phases", 1)) >= 2:
        task["guidance_phases"] = 2
        task["num_inference_steps2"] = int(matrix.get("steps2", 2))

    # Wan2GP routes `sol` / `sol3` reliably through per-task override or `--attention`.
    cli_attention = mode
    if mode in ("sol", "sol3"):
        cli_attention = "sdpa"
        task["overrides"] = f"attention_mode='{mode}'"

    if is_ref:
        task["video_prompt_type"] = "I"
        task["image_refs"] = [str(ref_image)]
        # Verified constant in Wan2GP `models/minimax_h3/reference_compression.py`
        task["custom_settings"] = {
            "h3_reference_compression": str(run_spec.get("ref_compression") or "off")
        }

    cli_args = [
        "--process",
        str(task_file),
        "--output-dir",
        str(output_dir),
        "--profile",
        str(int(matrix["profile"])),
        "--attention",
        cli_attention,
        "--bf16" if matrix["precision"] == "bf16" else "--fp16",
        "--verbose",
        "1",
    ]
    return task, cli_args


def _parse_tqdm_seconds(token: str) -> Optional[float]:
    raw = str(token or "").strip()
    if not raw:
        return None
    parts = raw.split(":")
    try:
        if len(parts) == 2:
            return float(parts[0]) * 60.0 + float(parts[1])
        if len(parts) == 3:
            return float(parts[0]) * 3600.0 + float(parts[1]) * 60.0 + float(parts[2])
    except ValueError:
        return None
    return None


def parse_wgp_phase_timings(log_text: str) -> Dict[str, Optional[float]]:
    """Extract denoise and decode durations from Wan2GP stdout/tqdm log lines."""
    denoise_times: List[float] = []
    decode_times: List[float] = []
    tqdm_re = re.compile(r"100%\|.*?\|\s*\d+/\d+\s*\[(\d+:\d+(?::\d+)?)\s*<")

    for line in str(log_text or "").splitlines():
        low = line.lower()
        m = tqdm_re.search(line)
        if not m:
            continue
        sec = _parse_tqdm_seconds(m.group(1))
        if sec is None:
            continue
        if any(k in low for k in ("decod", "vae")):
            decode_times.append(sec)
        elif any(k in low for k in ("denois", "step", "sampl", "it/s", "s/it")):
            denoise_times.append(sec)

    return {
        "denoise_sec": round(sum(denoise_times), 2) if denoise_times else None,
        "decode_sec": round(sum(decode_times), 2) if decode_times else None,
    }


def _sample_peak_vram_mib(stop_evt: threading.Event, holder: Dict[str, float]) -> None:
    peak = 0.0
    while not stop_evt.is_set():
        try:
            proc = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True,
                timeout=3,
            )
            if proc.returncode == 0:
                val = float(_decode_bytes(proc.stdout).strip().splitlines()[0].strip())
                if val > peak:
                    peak = val
        except Exception:
            pass
        stop_evt.wait(0.5)
    holder["peak_mib"] = peak


def _ensure_wan2gp(wan2gp_dir: Path, matrix: Dict[str, Any], skip_install: bool) -> None:
    if not wan2gp_dir.exists():
        print(f"[setup] Cloning Wan2GP -> {wan2gp_dir}")
        subprocess.check_call(["git", "clone", "--depth", "1", WAN2GP_REPO_URL, str(wan2gp_dir)], timeout=180)
    if not skip_install:
        need = False
        for mod in ("optimum", "gguf", "comfy_kitchen", "git", "av"):
            if importlib.util.find_spec(mod) is None:
                need = True
                break
        if need:
            print("[setup] Installing Wan2GP core dependencies...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *CORE_PACKAGES], timeout=600)

    cfg = {
        "attention_mode": "sdpa",
        "transformer_quantization": "int8",
        "text_encoder_quantization": "int8",
        "profile": int(matrix["profile"]),
        "video_profile": int(matrix["profile"]),
        "video_preload_mode": "dynamic" if int(matrix["profile"]) in (1, 3, 4) else "default",
        "int8_kernels": "auto",
        "boost": 1,
        "compile": "",
        "save_path": str(DEFAULT_OUT_DIR / "raw_outputs"),
    }
    _atomic_write_json(wan2gp_dir / "wgp_config.json", cfg)


def _maybe_install_sage(install_sage: bool, install_sage2: bool) -> Dict[str, Any]:
    info: Dict[str, Any] = {"attempted": False, "ok": False, "detail": "skipped"}
    if not (install_sage or install_sage2):
        return info
    info["attempted"] = True
    pkg = "sageattention>=2.2.0" if install_sage2 else "sageattention>=1.0.6,<2.0.0"
    print(f"[setup] Installing {pkg} ...")
    try:
        cmd = [sys.executable, "-m", "pip", "install", "-q", "--no-build-isolation", pkg]
        proc = subprocess.run(cmd, capture_output=True, timeout=600)
        if proc.returncode != 0:
            # Fallback to standard build (Colab may lack cached wheel)
            cmd2 = [sys.executable, "-m", "pip", "install", "-q", pkg]
            proc = subprocess.run(cmd2, capture_output=True, timeout=600)
        if proc.returncode == 0:
            info["ok"] = True
            info["detail"] = f"installed {pkg}"
        else:
            err = _decode_bytes(proc.stderr or proc.stdout).strip()[-500:]
            info["detail"] = f"install failed (rc={proc.returncode}): {err}"
    except Exception as exc:
        info["detail"] = f"exception: {exc}"
    print(f"[setup] sage install result: {info['detail']}")
    return info


def _maybe_install_pro_wheels(gpu: Dict[str, Any], install_pro_wheels: bool) -> Dict[str, Any]:
    """Install prebuilt SparseGP v1.2.2 + SageGP v1.0.6 on compatible sm_80+ Linux cu130 GPUs."""
    info: Dict[str, Any] = {"attempted": False, "sparsegp": "skipped", "sagegp": "skipped"}
    if not install_pro_wheels:
        return info
    info["attempted"] = True
    sm_major = int(gpu.get("sm_major") or 0)
    if sm_major < 8:
        info["sparsegp"] = "skipped (sm<8)"
        info["sagegp"] = "skipped (sm<8)"
        return info
    for label, url in (("sparsegp", PRO_SPARSEGP_WHEEL_URL), ("sagegp", PRO_SAGEGP_WHEEL_URL)):
        if label == "sagegp":
            try:
                import torch  # type: ignore

                cuda_ver = str(getattr(getattr(torch, "version", None), "cuda", "") or "")
                torch_ver = str(getattr(torch, "__version__", "") or "")
                m = re.match(r"^\s*(\d+)\.(\d+)", torch_ver)
                if (not sys.platform.startswith("linux")) or (not cuda_ver.startswith("13.")) or (not m) or (int(m.group(1)), int(m.group(2))) < (2, 10):
                    info["sagegp"] = f"skipped ({sys.platform}, torch={torch_ver}, cuda={cuda_ver})"
                    continue
            except Exception as exc:
                info["sagegp"] = f"skipped ({exc})"
                continue
        try:
            proc = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", url], capture_output=True, timeout=120)
            info[label] = "ok" if proc.returncode == 0 else f"rc={proc.returncode}"
        except Exception as exc:
            info[label] = f"err={exc}"
    print(f"[setup] pro wheels result: {info}")
    return info


def run_probe_only(wan2gp_dir: Path, gpu: Dict[str, Any]) -> Dict[str, Any]:
    """Run a fast (~5s) environment & SageAttention numerical sanity probe without downloading checkpoints."""
    report: Dict[str, Any] = {
        "gpu": gpu,
        "packages": {},
        "wan2gp_supported_modes": [],
        "sage_numerical_probe": {},
    }
    try:
        import torch  # type: ignore

        report["packages"]["torch"] = getattr(torch, "__version__", "unknown")
        report["packages"]["cuda"] = getattr(torch.version, "cuda", "unknown")
        report["packages"]["cuda_available"] = bool(torch.cuda.is_available())
    except Exception as exc:
        report["packages"]["torch_error"] = str(exc)
        return report

    for pkg in ("triton", "sageattention", "sagegp", "sparsegp", "comfy_kitchen"):
        spec = importlib.util.find_spec(pkg)
        if spec is None:
            report["packages"][pkg] = None
        else:
            try:
                mod = __import__(pkg)
                report["packages"][pkg] = getattr(mod, "__version__", "installed")
            except Exception as exc:
                report["packages"][pkg] = f"import_error: {exc}"

    if wan2gp_dir.exists():
        old_path = list(sys.path)
        try:
            sys.path.insert(0, str(wan2gp_dir))
            from shared import attention as wgp_attn, sol_core  # type: ignore

            report["wan2gp_supported_modes"] = list(wgp_attn.get_supported_attention_modes())
            if importlib.util.find_spec("torch") is not None:
                import torch  # type: ignore

                if torch.cuda.is_available():
                    dt = torch.bfloat16 if int(gpu.get("sm_major", 7)) >= 8 else torch.float16
                    with torch.inference_mode():
                        st = sol_core.staged_settings(torch.device("cuda", 0), 128, dt, 16384, classic=True, tau=0.8)
                    report["sol_classic_packed"] = bool(st and st.get("packed") is not None)
        except Exception as exc:
            report["wan2gp_probe_error"] = str(exc)
        finally:
            sys.path[:] = old_path

    # Numerical sanity check inspired by h3-creator-studio's sage_probe (~1s)
    try:
        import torch  # type: ignore
        import torch.nn.functional as F  # type: ignore

        if torch.cuda.is_available():
            dtype = torch.bfloat16 if int(gpu.get("sm_major", 7)) >= 8 else torch.float16
            t0 = time.time()
            torch.manual_seed(0)
            q = torch.randn(1, 8, 2048, 128, device="cuda", dtype=dtype)
            k = torch.randn(1, 8, 2048, 128, device="cuda", dtype=dtype)
            v = torch.randn(1, 8, 2048, 128, device="cuda", dtype=dtype)
            ref = F.scaled_dot_product_attention(q, k, v)
            torch.cuda.synchronize()
            sdpa_ms = round((time.time() - t0) * 1000.0, 2)
            probe: Dict[str, Any] = {"dtype": str(dtype), "sdpa_ms": sdpa_ms}

            if importlib.util.find_spec("sageattention") is not None:
                try:
                    from sageattention import sageattn  # type: ignore

                    t1 = time.time()
                    out = sageattn(q, k, v, tensor_layout="HND", is_causal=False)
                    torch.cuda.synchronize()
                    sage_ms = round((time.time() - t1) * 1000.0, 2)
                    diff = (out.float() - ref.float()).abs()
                    cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
                    probe["sage_ms"] = sage_ms
                    probe["max_abs_err"] = round(float(diff.max().item()), 5)
                    probe["mean_abs_err"] = round(float(diff.mean().item()), 5)
                    probe["cosine_sim"] = round(float(cos), 6)
                    probe["ok"] = bool(torch.isfinite(out).all().item() and cos > 0.99)
                except Exception as exc:
                    probe["sage_error"] = str(exc)
            report["sage_numerical_probe"] = probe
    except Exception as exc:
        report["sage_numerical_probe"] = {"error": str(exc)}

    return report


def format_summary_table(results: Sequence[Dict[str, Any]]) -> str:
    base_wall: Optional[float] = None
    for row in results:
        if row.get("kind") == "attention" and row.get("mode") == "sdpa" and row.get("status") == "ok":
            base_wall = float(row["wall_sec"])
            break

    lines = [
        "| Case | Mode | RefComp | Status | Wall(s) | Denoise(s) | Decode(s) | Peak VRAM(GiB) | Speedup vs SDPA |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        wall = r.get("wall_sec")
        den = r.get("denoise_sec")
        dec = r.get("decode_sec")
        vram = r.get("peak_vram_gib")
        spd = "-"
        if base_wall and isinstance(wall, (int, float)) and wall > 0 and r.get("status") == "ok":
            spd = f"{base_wall / wall:.2f}x"
        lines.append(
            f"| {r.get('label')} | {r.get('mode')} | {r.get('ref_compression', 'off')} | {r.get('status')} | "
            f"{wall if wall is not None else '-'} | {den if den is not None else '-'} | "
            f"{dec if dec is not None else '-'} | {vram if vram is not None else '-'} | {spd} |"
        )
    return "\n".join(lines)


def _run_single_case(
    run_spec: Dict[str, Any],
    matrix: Dict[str, Any],
    *,
    wan2gp_dir: Path,
    out_dir: Path,
    ref_image: str,
    timeout_sec: int,
) -> Dict[str, Any]:
    label = str(run_spec["label"])
    case_dir = out_dir / label
    case_dir.mkdir(parents=True, exist_ok=True)
    task_file = case_dir / "wgp_task.json"
    vid_dir = case_dir / "outputs"
    vid_dir.mkdir(parents=True, exist_ok=True)
    log_file = case_dir / "wgp.log"

    task, cli_args = build_wgp_task_and_cli(
        run_spec,
        matrix,
        task_file=task_file,
        output_dir=vid_dir,
        ref_image=ref_image,
        seed=int(matrix["seed"]),
    )
    _atomic_write_json(task_file, task)

    cmd = [sys.executable, "-u", str(wan2gp_dir / "wgp.py"), *cli_args]
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["TQDM_MININTERVAL"] = "1"

    print(f"\n[run] {label} (mode={run_spec['mode']}, ref_comp={run_spec['ref_compression']}) ...")
    stop_evt = threading.Event()
    vram_holder: Dict[str, float] = {"peak_mib": 0.0}
    sampler = threading.Thread(target=_sample_peak_vram_mib, args=(stop_evt, vram_holder), daemon=True)
    sampler.start()

    t0 = time.time()
    rc = -1
    timed_out = False
    try:
        with open(log_file, "wb") as lf:
            proc = subprocess.Popen(
                cmd,
                cwd=str(wan2gp_dir),
                env=env,
                stdout=lf,
                stderr=subprocess.STDOUT,
            )
            try:
                rc = proc.wait(timeout=timeout_sec)
            except subprocess.TimeoutExpired:
                timed_out = True
                proc.kill()
                rc = proc.wait(timeout=15)
    finally:
        stop_evt.set()
        sampler.join(timeout=5)

    wall_sec = round(time.time() - t0, 2)
    log_text = _decode_bytes(log_file.read_bytes()) if log_file.exists() else ""
    timings = parse_wgp_phase_timings(log_text)
    mp4s = sorted(str(p) for p in vid_dir.rglob("*.mp4"))
    peak_gib = round(vram_holder["peak_mib"] / 1024.0, 2) if vram_holder["peak_mib"] > 0 else None

    status = "ok" if (rc == 0 and mp4s) else ("timeout" if timed_out else "failed")
    err_tail = ""
    if status != "ok":
        tail_lines = [ln for ln in log_text.splitlines() if ln.strip()][-10:]
        err_tail = "\n".join(tail_lines)

    row = {
        "label": label,
        "kind": run_spec.get("kind", "attention"),
        "mode": run_spec["mode"],
        "ref_compression": run_spec.get("ref_compression", "off"),
        "model_type": run_spec["model_type"],
        "status": status,
        "returncode": rc,
        "wall_sec": wall_sec,
        "denoise_sec": timings["denoise_sec"],
        "decode_sec": timings["decode_sec"],
        "peak_vram_gib": peak_gib,
        "outputs": mp4s,
        "log_path": str(log_file),
        "error_tail": err_tail,
    }
    print(
        f"[done] {label}: status={status}, wall={wall_sec}s, "
        f"denoise={timings['denoise_sec']}s, decode={timings['decode_sec']}s, peak_vram={peak_gib}GiB"
    )
    return row


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Multi-GPU Wan2GP (MiniMax-H3) Attention & RefComp A/B Benchmark")
    parser.add_argument("--wan2gp-dir", default=str(WAN2GP_DEFAULT_DIR))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--modes", default="", help="Comma-separated override (e.g. sdpa,sage,sol3)")
    parser.add_argument("--quality-720p", action="store_true", help="Benchmark 1280x720 2-phase quality preset")
    parser.add_argument("--ref-image", default="", help="Optional image path to also test Ref2VA h3_reference_compression")
    parser.add_argument("--probe-only", action="store_true", help="Only probe GPU, Wan2GP modes and Sage numerical error")
    parser.add_argument("--skip-install", action="store_true", help="Skip Wan2GP core pip install")
    parser.add_argument("--install-sage", action="store_true", help="Install sageattention 1.x (recommended for T4)")
    parser.add_argument("--install-sage2", action="store_true", help="Install sageattention 2.2+ (recommended for L4/A100/H100)")
    parser.add_argument("--install-pro-wheels", action="store_true", help="Install prebuilt SparseGP v1.2.2 + SageGP v1.0.6 (sm_80+ cu130 Linux)")
    parser.add_argument("--timeout-sec", type=int, default=1800, help="Per-case timeout seconds (default 1800)")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved matrix and sample task JSON without executing")
    parser.add_argument("--gpu-override", default="", help="Simulate GPU name for dry-run")
    parser.add_argument("--vram-mb", type=int, default=0, help="Simulate VRAM in MiB for dry-run")
    parser.add_argument("--sm", default="", help="Simulate compute capability (e.g. 7.5 or 8.9) for dry-run")
    args = parser.parse_args(argv)

    gpu = detect_gpu(args.gpu_override, args.vram_mb, args.sm)
    modes_override = [m for m in args.modes.split(",") if m.strip()] if args.modes else None
    matrix = select_benchmark_matrix(
        gpu,
        quality_720p=bool(args.quality_720p),
        modes_override=modes_override,
        ref_image=str(args.ref_image or "").strip(),
    )

    if args.dry_run:
        sample_out = Path(args.out_dir) / "sample"
        sample_task, sample_cli = build_wgp_task_and_cli(
            matrix["runs"][0],
            matrix,
            task_file=sample_out / "wgp_task.json",
            output_dir=sample_out / "outputs",
            ref_image=str(args.ref_image or "").strip(),
            seed=int(matrix["seed"]),
        ) if matrix["runs"] else ({}, [])
        print(json.dumps({"gpu": gpu, "matrix": matrix, "sample_task": sample_task, "sample_cli": sample_cli}, ensure_ascii=False, indent=2))
        return 0

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wan2gp_dir = Path(args.wan2gp_dir)

    _ensure_wan2gp(wan2gp_dir, matrix, skip_install=bool(args.skip_install))
    pro_wheels_install = _maybe_install_pro_wheels(gpu, bool(args.install_pro_wheels))
    sage_install = _maybe_install_sage(bool(args.install_sage), bool(args.install_sage2))
    probe = run_probe_only(wan2gp_dir, gpu)

    if args.probe_only:
        payload = {"timestamp": datetime.now().isoformat(timespec="seconds"), "gpu": gpu, "matrix": matrix, "pro_wheels_install": pro_wheels_install, "sage_install": sage_install, "probe": probe}
        _atomic_write_json(out_dir / "probe_report.json", payload)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    ref_img = str(args.ref_image or "").strip()
    if ref_img and not Path(ref_img).resolve().exists():
        print(f"[warn] --ref-image not found ({ref_img}); skipping Ref2VA compression cases.")
        matrix["runs"] = [r for r in matrix["runs"] if r.get("kind") != "ref_compression"]
        ref_img = ""

    supported = set(probe.get("wan2gp_supported_modes") or [])
    results: List[Dict[str, Any]] = []
    for run_spec in matrix["runs"]:
        mode = str(run_spec["mode"])
        if supported and mode not in supported and mode != "sol":
            results.append(
                {
                    "label": run_spec["label"],
                    "kind": run_spec.get("kind", "attention"),
                    "mode": mode,
                    "ref_compression": run_spec.get("ref_compression", "off"),
                    "status": "skipped",
                    "wall_sec": None,
                    "denoise_sec": None,
                    "decode_sec": None,
                    "peak_vram_gib": None,
                    "reason": f"mode '{mode}' not in Wan2GP supported list: {sorted(supported)}",
                }
            )
            continue
        results.append(
            _run_single_case(
                run_spec,
                matrix,
                wan2gp_dir=wan2gp_dir,
                out_dir=out_dir,
                ref_image=ref_img,
                timeout_sec=max(120, int(args.timeout_sec)),
            )
        )

    table = format_summary_table(results)
    print("\n=== A/B BENCHMARK SUMMARY ===")
    print(f"GPU: {gpu['gpu_name']} ({gpu['vram_gib']} GiB, {gpu['sm_str']}, tier={gpu['tier']})")
    print(table)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    full_report = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "gpu": gpu,
        "matrix": matrix,
        "sage_install": sage_install,
        "probe": probe,
        "results": results,
        "summary_markdown": table,
    }
    _atomic_write_json(out_dir / "report.json", full_report)
    _atomic_write_json(out_dir / f"report_{gpu['tier']}_{ts}.json", full_report)
    print(f"\nSaved report -> {out_dir / 'report.json'} (archived: report_{gpu['tier']}_{ts}.json)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
