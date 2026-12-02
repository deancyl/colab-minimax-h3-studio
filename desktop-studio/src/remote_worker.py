#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Headless Colab runner & shared H3 preset/prompt/hardware contracts for Colab MiniMax-H3 Studio.

This file is BOTH:
1. Imported locally by `job_manager.py` / `main.py` for presets, templates, hardware strategy & task building.
2. Uploaded verbatim to `/content/h3_bin/remote_worker.py` on Colab and executed detached via `subprocess.Popen`.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import runpy
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

WAN2GP_DIR = Path("/content/Wan2GP")
TOTAL_CKPT_BYTES = 22 * (1024 ** 3)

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

PRESET_MAP: Dict[str, Dict[str, Any]] = {
    "speed": {
        "key": "speed",
        "label": "快速（480p 最快 · 4步）",
        "resolution": "832x480",
        "steps": 4,
        "guidance_phases": 1,
        "steps2": 0,
        "config": "distilled_4b,lightvae_int8,lower_ram",
        "t4_min_per_5s": 5.5,
    },
    "balanced": {
        "key": "balanced",
        "label": "均衡（推荐 · 480p 清晰 · 6步）",
        "resolution": "832x480",
        "steps": 6,
        "guidance_phases": 1,
        "steps2": 0,
        "config": "distilled_4b,int8_convrot,lower_ram",
        "t4_min_per_5s": 9.0,
    },
    "quality_480p": {
        "key": "quality_480p",
        "label": "高质（480p 精细 · 8步）",
        "resolution": "832x480",
        "steps": 8,
        "guidance_phases": 1,
        "steps2": 0,
        "config": "distilled_4b,int8_convrot,lower_ram",
        "t4_min_per_5s": 11.5,
    },
    "quality": {
        "key": "quality",
        "label": "质量（720p 原生两阶段超分）",
        "resolution": "1280x720",
        "steps": 6,
        "guidance_phases": 2,
        "steps2": 3,
        "config": "distilled_4b,int8_convrot,lower_ram",
        "t4_min_per_5s": 21.5,
    },
}

DURATION_MAP: Dict[str, Dict[str, int]] = {
    "5": {"seconds": 5, "acts": 1, "frames_per_act": 124},
    "15": {"seconds": 15, "acts": 1, "frames_per_act": 360},
    "30": {"seconds": 30, "acts": 2, "frames_per_act": 360},
    "60": {"seconds": 60, "acts": 4, "frames_per_act": 360},
}

TEMPLATES: Dict[str, Dict[str, Any]] = {
    "dance": {
        "name": "舞台热舞（动漫风）",
        "scene_lock": (
            "现代动漫赛璐璐风格，固定平视中景全身镜头。橙色双马尾、黑色发卡、红色战斗服少女"
            "站在金属桁架与暖色聚光灯舞台中央，单人独舞，干净空舞台，画面锐利清晰。"
        ),
        "acts": [
            "她跟着轻快电子节拍在舞台中央左右摇摆热身，双膝微蹲，双手交叉在胸前随鼓点有节奏地上下摆动，笑容自信",
            "她高举右手在头顶画圈挥舞，双脚随节拍左右轻快跨步律动，橙色双马尾在聚光灯下飞扬",
            "她双手叉腰随节拍摆动肩膀和脚步，随后热情地向镜头挥手互动，保持干净稳定的舞台中景",
            "她完成一个充满活力的原地旋转，稳稳停在舞台中央张开双臂自信定格谢幕微笑",
        ],
        "soundscape": "Energetic upbeat electronic dance beat, crisp rhythmic footsteps on stage floor.",
    },
    "cafe": {
        "name": "治愈日常短剧",
        "scene_lock": (
            "温暖电影感动漫风格，固定三脚架中景镜头。身穿米白色针织毛衣的年轻女孩"
            "坐在阳光洒入的木质咖啡馆窗边，桌上放着陶瓷咖啡杯与小绿植。"
        ),
        "acts": [
            "她轻轻端起桌上的温热咖啡轻抿一口，望向窗外洒进来的金色阳光露出温柔微笑",
            "她放下咖啡杯，翻开面前的笔记本，拿起钢笔认真写下几行字，微风吹动窗边纱帘",
            "她抬头看着窗外飘落的金色银杏叶，手指轻点桌面感受悠闲宁静的午后时光",
            "她合上笔记本，双手捧着温热的杯子对着镜头轻轻点头致意，光线温暖柔和",
        ],
        "soundscape": "Soft cozy cafe ambience, gentle acoustic guitar, faint clink of ceramic cup and soft breeze.",
    },
    "scifi": {
        "name": "科幻电影空镜",
        "scene_lock": (
            "写实 35mm 科幻电影风格，平稳柔和前推镜头。一座被细雨打湿的未来玻璃天桥，"
            "远方是暮色薄雾与霓虹倒影交织的赛博朋克巨型都市天际线。"
        ),
        "acts": [
            "镜头平稳掠过被细雨打湿的玻璃天桥地面，远处霓虹全息招牌在薄雾中缓缓亮起",
            "几架流线型低空悬浮穿梭机从玻璃廊桥外侧有序滑过，尾灯在雨幕中拉出柔和光轨",
            "天空云层透出冷蓝与暖橙交织的暮色光束，整座未来都市的立体交通灯火渐次点亮",
            "镜头缓缓停驻在天桥尽头的观景平台，宽阔的未来天际线与雨夜倒影平静定格",
        ],
        "soundscape": "Atmospheric sci-fi city hum, soft rainfall on glass, distant smooth hovercraft whoosh.",
    },
    "custom": {
        "name": "空白自定义",
        "scene_lock": "",
        "acts": ["", "", "", ""],
        "soundscape": "Clean natural ambient sound matching the scene.",
    },
}

HALLUCINATION_TRIGGERS = ("骑马", "horse", "riding", "reins", "gallop", "马匹")


def resolve_hardware_profile(
    gpu_name: str,
    vram_mb: int,
    ram_gb: float,
    sm_major: int = 0,
    has_tpu: bool = False,
) -> Dict[str, Any]:
    """Resolve optimal Wan2GP flags across all Colab devices (T4/L4/A100/G4/H100 + HighRAM/CPU/TPU)."""
    name_clean = (gpu_name or "").strip()
    name_up = name_clean.upper()
    vram_gb = round(max(0, int(vram_mb)) / 1024.0, 1)
    ram_val = round(max(0.0, float(ram_gb)), 1)
    high_ram = ram_val >= 22.0

    if not name_clean or vram_mb <= 0:
        if has_tpu:
            return {
                "supported": False,
                "device_type": "tpu",
                "label": "Google TPU（v5e-1 / v6e-1）",
                "reason": "Wan2GP (MiniMax-H3) 依赖 NVIDIA CUDA + Triton 算子，不支持 TPU，请改选 NVIDIA GPU。",
            }
        return {
            "supported": False,
            "device_type": "cpu",
            "label": "CPU",
            "reason": "纯 CPU 无法实用运行 14B 视频生成模型，请分配 NVIDIA GPU（Free T4 或 Pro L4/A100/G4/H100）。",
        }

    if sm_major <= 0:
        if "T4" in name_up:
            sm_major = 7
        elif any(k in name_up for k in ("A100", "L4", "H100", "H200", "B200", "RTX PRO", "G4", "BLACKWELL")):
            sm_major = 8
        else:
            sm_major = 8 if vram_gb >= 20.0 else 7

    if vram_gb >= 75.0 or "H100" in name_up or "RTX PRO 6000" in name_up or "G4" in name_up:
        return {
            "supported": True,
            "device_type": "high_vram_gpu",
            "gpu_name": name_clean,
            "vram_gb": vram_gb,
            "ram_gb": ram_val,
            "high_ram": high_ram,
            "profile": 1,
            "preload_mb": 0,
            "precision": "bf16",
            "attention": "sdpa",
            "strategy_desc": "顶级大显存全常驻模式（BF16 + Profile 1 零卸载）",
        }

    if vram_gb >= 36.0 or "A100" in name_up:
        return {
            "supported": True,
            "device_type": "a100_gpu",
            "gpu_name": name_clean,
            "vram_gb": vram_gb,
            "ram_gb": ram_val,
            "high_ram": high_ram,
            "profile": 3,
            "preload_mb": 24000,
            "precision": "bf16",
            "attention": "sdpa",
            "strategy_desc": "A100 高速模式（BF16 + 24GB 常驻）",
        }

    if vram_gb >= 20.0 or "L4" in name_up:
        return {
            "supported": True,
            "device_type": "l4_gpu",
            "gpu_name": name_clean,
            "vram_gb": vram_gb,
            "ram_gb": ram_val,
            "high_ram": high_ram,
            "profile": 4,
            "preload_mb": 12000,
            "precision": "bf16" if sm_major >= 8 else "fp16",
            "attention": "sdpa",
            "strategy_desc": "L4 高效模式（BF16 + 12GB 常驻）",
        }

    if high_ram:
        return {
            "supported": True,
            "device_type": "t4_high_ram",
            "gpu_name": name_clean,
            "vram_gb": vram_gb,
            "ram_gb": ram_val,
            "high_ram": True,
            "profile": 4,
            "preload_mb": 6000,
            "precision": "fp16",
            "attention": "sdpa",
            "strategy_desc": "T4 高 RAM 模式（FP16 + 6GB 显存预载）",
        }

    return {
        "supported": True,
        "device_type": "t4_free",
        "gpu_name": name_clean,
        "vram_gb": vram_gb,
        "ram_gb": ram_val,
        "high_ram": False,
        "profile": 5,
        "preload_mb": 0,
        "precision": "fp16",
        "attention": "sdpa",
        "strategy_desc": "T4 标准防爆内存模式（FP16 + Profile 5 实测最稳）",
    }


def detect_runtime_hardware() -> Dict[str, Any]:
    has_tpu = bool(os.environ.get("COLAB_TPU_ADDR") or os.environ.get("TPU_NAME") or Path("/dev/accel0").exists())
    ram_gb = 12.0
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as mf:
            for line in mf:
                if line.startswith("MemTotal:"):
                    ram_gb = int(line.split()[1]) / (1024.0 * 1024.0)
                    break
    except Exception:
        pass

    gpu_name = ""
    vram_mb = 0
    sm_major = 0
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if res.returncode == 0 and res.stdout.strip():
            parts = [p.strip() for p in res.stdout.strip().splitlines()[0].split(",")]
            gpu_name = parts[0]
            if len(parts) >= 2:
                vram_mb = int(float(parts[1]))
            if len(parts) >= 3 and "." in parts[2]:
                sm_major = int(parts[2].split(".")[0])
    except Exception:
        pass
    return resolve_hardware_profile(gpu_name, vram_mb, ram_gb, sm_major=sm_major, has_tpu=has_tpu)


def guard_prompt_text(text: str) -> Tuple[str, bool]:
    low = (text or "").lower()
    hit = any(tok in low for tok in HALLUCINATION_TRIGGERS)
    cleaned = (text or "").strip()
    if hit and "no animals" not in low:
        cleaned = f"{cleaned} (solo human subject only, empty floor, no animals)"
    return cleaned, hit


def build_wan2gp_task(
    *,
    scene_lock: str,
    action_text: str,
    preset_key: str,
    num_frames: int,
    seed: int,
    soundscape: str = "Clean natural ambient sound matching the action.",
    image_start: str = "",
    image_refs: Optional[List[str]] = None,
    audio_guide: str = "",
) -> Dict[str, Any]:
    preset_cfg = PRESET_MAP.get(preset_key, PRESET_MAP["balanced"])
    cleaned_lock, _ = guard_prompt_text(scene_lock)
    cleaned_action, _ = guard_prompt_text(action_text)
    refs = [r for r in (image_refs or []) if r]
    use_ref2va = bool(refs)

    if use_ref2va:
        prompt = (
            "subject_definitions:\n"
            "<Subject 1> is the main character and fixed background setting in <Picture 1>, preserving exact identity, "
            "face, hair, outfit details, proportions, lighting, and stage architecture.\n"
            "summary:\n"
            "[reference generation] <Subject 1> performs continuously inside the exact scene from <Picture 1>.\n"
            "retention_analysis:\n"
            "<Subject 1> (appears in [Shot 1]): fully_preserved - exact appearance, clothing, camera angle, "
            "and background structure from <Picture 1> stay locked.\n"
            "detailed_description:\n"
            f"[Shot 1] <Subject 1> {cleaned_lock}. {cleaned_action}\n"
            f"overall_soundscape: {soundscape}\n"
            "non_diegetic_music: N/A"
        )
    else:
        prompt = (
            f"integrated_multimodal_description: [Shot 1] {cleaned_lock}. {cleaned_action}\n"
            f"overall_soundscape: {soundscape}\n"
            "non_diegetic_music: N/A"
        )

    task: Dict[str, Any] = {
        "model_type": "minimax_h3_ref2va_hyperflow" if use_ref2va else "minimax_h3_fl2va_hyperflow",
        "prompt": prompt,
        "resolution": str(preset_cfg["resolution"]),
        "video_length": int(num_frames),
        "num_inference_steps": int(preset_cfg["steps"]),
        "seed": int(seed),
        "config": str(preset_cfg["config"]),
    }
    if int(preset_cfg.get("guidance_phases", 1)) >= 2:
        task["guidance_phases"] = 2
        task["num_inference_steps2"] = int(preset_cfg.get("steps2", 3))

    if int(num_frames) > 124:
        task["sliding_window_size"] = 124
        task["sliding_window_overlap"] = 18
        task["sliding_window_discard_last_frames"] = 5
        task["multi_prompts_gen_type"] = "FG"

    if image_start:
        task["image_start"] = image_start
    if refs:
        task["video_prompt_type"] = "I"
        task["image_refs"] = refs
        if image_start:
            task["image_prompt_type"] = "S"
    if audio_guide:
        task["audio_guide"] = audio_guide
        task["audio_prompt_type"] = "AS"
    return task


def _atomic_write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _ensure_wan2gp(hw: Dict[str, Any], status_path: Path, t0: float) -> None:
    if not WAN2GP_DIR.exists():
        _atomic_write_json(status_path, {"stage": "installing", "step_pct": 3.0, "message": "正在克隆 Wan2GP 引擎...", "elapsed_sec": round(time.time() - t0, 1)})
        subprocess.check_call(["git", "clone", "--depth", "1", "https://github.com/deepbeepmeep/Wan2GP.git", str(WAN2GP_DIR)])

    need_pip = False
    for mod in ("optimum", "gguf", "comfy_kitchen", "git", "av"):
        try:
            __import__(mod)
        except ImportError:
            need_pip = True
            break
    if need_pip:
        _atomic_write_json(status_path, {"stage": "installing", "step_pct": 6.0, "message": "正在安装云端推理依赖...", "elapsed_sec": round(time.time() - t0, 1)})
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *CORE_PACKAGES])

    prof = int(hw.get("profile", 5))
    cfg = {
        "attention_mode": str(hw.get("attention", "sdpa")),
        "transformer_quantization": "int8",
        "text_encoder_quantization": "int8",
        "profile": prof,
        "video_profile": prof,
        "compile": "",
        "save_path": "/content/wan2gp_outputs",
    }
    _atomic_write_json(WAN2GP_DIR / "wgp_config.json", cfg)


def _scan_ckpt_progress(ckpts_dir: Path) -> Tuple[int, int, str]:
    """Return (total_bytes, active_incomplete_bytes, active_name) under Wan2GP ckpts/."""
    if not ckpts_dir.is_dir():
        return 0, 0, ""
    total_bytes = 0
    active_name = ""
    active_bytes = 0
    for root, _, files in os.walk(ckpts_dir):
        for fn in files:
            p = Path(root) / fn
            try:
                sz = p.stat().st_size
            except OSError:
                continue
            if fn.endswith((".safetensors", ".bin", ".pt", ".pth", ".incomplete")):
                total_bytes += sz
            if fn.endswith(".incomplete") and sz >= active_bytes:
                active_bytes = sz
                active_name = Path(root).parent.name if "download" in root else fn
    return total_bytes, active_bytes, active_name


def _summarize_ckpt_download(ckpts_dir: Path, prev_bytes: int, dt: float) -> Tuple[Optional[str], int]:
    """Summarize active HuggingFace/Wan2GP weight download bytes and speed in <5ms."""
    total_bytes, active_bytes, active_name = _scan_ckpt_progress(ckpts_dir)
    if not active_name:
        return None, total_bytes
    total_gb = total_bytes / (1024.0 ** 3)
    cur_mb = active_bytes / (1024.0 ** 2)
    speed = (total_bytes - prev_bytes) / (1024.0 ** 2) / max(0.5, dt) if prev_bytes > 0 and total_bytes >= prev_bytes else 0.0
    rate_txt = f", {speed:.1f} MB/s" if speed >= 0.2 else ""
    return f"首次冷启动下载云端模型中：已下载 {total_gb:.1f} GB（当前 {active_name} 已传 {cur_mb:.0f} MB{rate_txt}）", total_bytes


_TQDM_PCT_RE = re.compile(r"(\d{1,3})%\|")
_STEP_RATIO_RE = re.compile(r"\[(\d+)/(\d+)\]\s*(denoising|vae decoding)", re.I)


def _parse_stage_pct(
    msg: str,
    cur_pct: float,
    ckpt_bytes: int = 0,
    has_incomplete: bool = False,
    in_phase2: bool = False,
    two_phase: bool = False,
) -> float:
    """Estimate smooth monotonic per-step percentage [0.0..99.0] from logs and ckpt bytes."""
    pct = max(cur_pct, 9.0)
    low = msg.lower()
    if has_incomplete and ckpt_bytes > 0 and cur_pct < 38.0 and "denoising" not in low and "decoding" not in low:
        pct = max(pct, 10.0 + min(26.0, 26.0 * (ckpt_bytes / float(TOTAL_CKPT_BYTES))))
    if "google drive 恢复" in low:
        m_drv = _TQDM_PCT_RE.search(msg)
        if m_drv:
            pct = max(pct, 10.0 + 0.26 * min(100, int(m_drv.group(1))))
    if "loading model" in low or "preparing _modulate" in low:
        pct = max(pct, 38.0)
    if "encoding text prompt" in low:
        m_enc = _TQDM_PCT_RE.search(msg)
        p_enc = min(100, int(m_enc.group(1))) if m_enc else 50
        pct = max(pct, 39.0 + 0.025 * p_enc)
        return round(min(99.0, pct), 1)
    if "phase 1/2" in low:
        pct = max(pct, 40.0)
    if "phase 2/2" in low:
        pct = max(pct, 72.0)

    sm = _STEP_RATIO_RE.search(msg)
    m = _TQDM_PCT_RE.search(msg)
    if "decoding h3 stereo audio" in low or "decoding h3 audio" in low:
        pct = max(pct, 98.5)
    elif sm and "vae decoding" in sm.group(3).lower():
        cur_s, tot_s = int(sm.group(1)), max(1, int(sm.group(2)))
        pct = max(pct, 93.0 + 5.0 * min(1.0, cur_s / float(tot_s)))
    elif "vae decoding" in low or "decoding h3" in low:
        p = int(m.group(1)) if m else 20
        pct = max(pct, 93.0 + 0.05 * min(100, p))
    elif sm and "denoising" in sm.group(3).lower():
        cur_s, tot_s = int(sm.group(1)), max(1, int(sm.group(2)))
        ratio = min(1.0, cur_s / float(tot_s))
        if two_phase:
            pct = max(pct, (72.0 + 20.0 * ratio) if in_phase2 else (42.0 + 28.0 * ratio))
        else:
            pct = max(pct, 42.0 + 50.0 * ratio)
    elif m and ("denoising" in low or "h3 " in low):
        p = min(100, int(m.group(1)))
        if two_phase:
            pct = max(pct, (72.0 + 0.20 * p) if in_phase2 else (42.0 + 0.28 * p))
        else:
            pct = max(pct, 42.0 + 0.50 * p)
    if "queue completed" in low:
        pct = max(pct, 99.0)
    return round(min(99.0, pct), 1)


# ---------------------------------------------------------------------------
# Google Drive v3 Model Cache (Zero external deps, HTTP 206 Range + Resumable)
# ---------------------------------------------------------------------------
DRIVE_MANIFEST_NAME = "manifest.json"
DRIVE_SMALL_ARCHIVE_NAME = "small_assets.tar.gz"
DEFAULT_MIN_LARGE_BYTES = 20 * 1024 * 1024  # 20 MB


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _consume_drive_auth(auth_path: Optional[Path]) -> Optional[Dict[str, Any]]:
    """Load ephemeral Drive auth JSON into memory and immediately delete the file from disk."""
    if auth_path is None or not auth_path.is_file():
        return None
    try:
        data = json.loads(auth_path.read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) and data.get("access_token") else None
    except Exception:
        return None
    finally:
        try:
            auth_path.unlink()
        except OSError:
            pass


def _infer_hf_url_for_ckpt(rel_path: str) -> str:
    norm = rel_path.replace("\\", "/").lstrip("/")
    if not norm:
        return ""
    if norm.startswith("P-H3-Qwen3/"):
        return f"https://huggingface.co/DeepBeepMeep/P-H3-Image/resolve/main/{norm}"
    if "minimax" in norm.lower() or "qwen3-vl" in norm.lower() or "h3" in norm.lower():
        return f"https://huggingface.co/DeepBeepMeep/MiniMax-H3/resolve/main/{norm}"
    return ""


def _read_local_hf_etag(ckpts_dir: Path, rel_path: str) -> str:
    """Extract HuggingFace ETag recorded in ckpts/.cache/huggingface/download/*.metadata if present."""
    norm = rel_path.replace("\\", "/").lstrip("/")
    dl_root = ckpts_dir / ".cache" / "huggingface" / "download"
    if not dl_root.is_dir():
        return ""
    candidates = [
        dl_root / f"{norm}.metadata",
        dl_root / f"{Path(norm).name}.metadata",
    ]
    for cand in candidates:
        if cand.is_file():
            try:
                lines = [ln.strip() for ln in cand.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
                if len(lines) >= 2:
                    return lines[1].strip('"').strip("'")
            except OSError:
                pass
    return ""


def _probe_hf_head(hf_url: str, timeout: float = 6.0) -> Tuple[str, int]:
    """Fast HEAD against HuggingFace returning (etag, size) without downloading any body."""
    if not hf_url:
        return "", 0
    opener = urllib.request.build_opener(_NoRedirectHandler)
    req = urllib.request.Request(hf_url, method="HEAD", headers={"User-Agent": "ColabMiniMaxH3Studio/2.0"})
    try:
        with opener.open(req, timeout=timeout) as resp:
            hdrs = resp.headers
            etag = (hdrs.get("X-Linked-Etag") or hdrs.get("ETag") or "").strip().strip('"').strip("'")
            size_s = hdrs.get("X-Linked-Size") or hdrs.get("Content-Length") or "0"
            return etag, int(size_s) if size_s.isdigit() else 0
    except urllib.error.HTTPError as he:
        hdrs = he.headers
        etag = (hdrs.get("X-Linked-Etag") or hdrs.get("ETag") or "").strip().strip('"').strip("'")
        size_s = hdrs.get("X-Linked-Size") or hdrs.get("Content-Length") or "0"
        if etag or (size_s and size_s.isdigit()):
            return etag, int(size_s) if size_s.isdigit() else 0
        return "", 0
    except Exception:
        return "", 0


def _should_restore_for_task(rel_path: str, task: Optional[Dict[str, Any]]) -> bool:
    """Avoid pulling unused 14GB FL2VA/Ref2VA or mismatched VAE weights during cold boot."""
    if not isinstance(task, dict):
        return True
    low = rel_path.replace("\\", "/").lower()
    mtype = str(task.get("model_type") or "").lower()
    vae_t = str(task.get("minimax_h3_video_vae_type") or "").lower()
    phases = int(task.get("guidance_phases") or 1)
    if "fl2va" in mtype and "ref2va" in low:
        return False
    if "ref2va" in mtype and "fl2va" in low:
        return False
    if vae_t == "lightvae_int8" and "video_vae_int8_convrot" in low:
        return False
    if vae_t and vae_t != "lightvae_int8" and "lightvae" in low:
        return False
    if phases < 2 and ("latent_upscaler" in low or "regenerate_2k" in low):
        return False
    return True


class _DriveRestHelper:
    """Minimal stdlib Drive v3 REST client using short-lived access_token + X-Goog-User-Project."""

    def __init__(self, auth_ctx: Dict[str, Any]) -> None:
        self.token = str(auth_ctx["access_token"])
        self.quota_project = str(auth_ctx.get("quota_project_id") or "").strip()
        self.root_folder_id = str(auth_ctx["root_folder_id"])
        self.ckpts_folder_id = str(auth_ctx["ckpts_folder_id"])
        self.api_base = str(auth_ctx.get("drive_api_base") or "https://www.googleapis.com/drive/v3").rstrip("/")
        self.upload_base = str(auth_ctx.get("drive_upload_base") or "https://www.googleapis.com/upload/drive/v3").rstrip("/")

    def _headers(self, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        h = {"Authorization": f"Bearer {self.token}"}
        if self.quota_project:
            h["X-Goog-User-Project"] = self.quota_project
        if extra:
            h.update(extra)
        return h

    def _req(
        self,
        method: str,
        url: str,
        *,
        data: Optional[bytes] = None,
        extra_headers: Optional[Dict[str, str]] = None,
        timeout: float = 60.0,
        expected: Tuple[int, ...] = (200, 201, 206, 308),
        max_attempts: int = 4,
    ) -> Tuple[int, Dict[str, str], bytes]:
        last_err = ""
        for attempt in range(max_attempts):
            req = urllib.request.Request(url, data=data, headers=self._headers(extra_headers), method=method)
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    hdrs = {k.lower(): v for k, v in resp.headers.items()}
                    return resp.status, hdrs, resp.read()
            except urllib.error.HTTPError as he:
                hdrs = {k.lower(): v for k, v in he.headers.items()}
                body = he.read()
                if he.code in expected:
                    return he.code, hdrs, body
                last_err = f"HTTP {he.code}: {body.decode('utf-8', errors='replace')[:200]}"
                if he.code in (429, 500, 502, 503, 504) and attempt < max_attempts - 1:
                    time.sleep(min(12.0, 1.5 * (2 ** attempt)))
                    continue
                raise RuntimeError(f"Drive API {method} failed ({last_err})") from he
            except Exception as exc:
                last_err = str(exc)
                if attempt < max_attempts - 1:
                    time.sleep(min(10.0, 1.5 * (2 ** attempt)))
                    continue
                raise RuntimeError(f"Drive network error: {last_err}") from exc
        raise RuntimeError(f"Drive request failed: {last_err}")

    def find_child(self, name: str, parent_id: str, *, folder_only: bool = False) -> Optional[Dict[str, Any]]:
        esc = name.replace("\\", "\\\\").replace("'", "\\'")
        clauses = [f"name = '{esc}'", f"'{parent_id}' in parents", "trashed = false"]
        if folder_only:
            clauses.append("mimeType = 'application/vnd.google-apps.folder'")
        q = urllib.parse.quote(" and ".join(clauses))
        _, _, raw = self._req("GET", f"{self.api_base}/files?q={q}&fields=files(id,name,size,md5Checksum)&pageSize=5")
        files = (json.loads(raw.decode("utf-8", errors="replace")) if raw else {}).get("files") or []
        return files[0] if files else None

    def ensure_folder(self, name: str, parent_id: str) -> str:
        hit = self.find_child(name, parent_id, folder_only=True)
        if hit and hit.get("id"):
            return str(hit["id"])
        meta = json.dumps({"name": name, "mimeType": "application/vnd.google-apps.folder", "parents": [parent_id]}).encode("utf-8")
        _, _, raw = self._req(
            "POST",
            f"{self.api_base}/files?fields=id,name",
            data=meta,
            extra_headers={"Content-Type": "application/json; charset=UTF-8"},
            expected=(200, 201),
        )
        return str(json.loads(raw.decode("utf-8", errors="replace"))["id"])

    def load_manifest(self) -> Tuple[Dict[str, Any], Optional[str]]:
        hit = self.find_child(DRIVE_MANIFEST_NAME, self.root_folder_id)
        if not hit or not hit.get("id"):
            return {"schema": 1, "files": {}, "small_assets": {}}, None
        fid = str(hit["id"])
        _, _, raw = self._req("GET", f"{self.api_base}/files/{urllib.parse.quote(fid)}?alt=media")
        try:
            data = json.loads(raw.decode("utf-8-sig"))
            if isinstance(data, dict):
                data.setdefault("files", {})
                data.setdefault("small_assets", {})
                return data, fid
        except Exception:
            pass
        return {"schema": 1, "files": {}, "small_assets": {}}, fid

    def save_manifest(self, manifest: Dict[str, Any], manifest_fid: Optional[str]) -> str:
        manifest["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        raw = json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8")
        info = self.upload_bytes(DRIVE_MANIFEST_NAME, raw, parent_id=self.root_folder_id, existing_file_id=manifest_fid, mime="application/json")
        return str(info["id"])

    def upload_bytes(
        self,
        name: str,
        payload: bytes,
        *,
        parent_id: str,
        existing_file_id: Optional[str] = None,
        mime: str = "application/octet-stream",
    ) -> Dict[str, Any]:
        if existing_file_id:
            url = f"{self.upload_base}/files/{urllib.parse.quote(existing_file_id)}?uploadType=media&fields=id,name,size,md5Checksum"
            _, _, raw = self._req("PATCH", url, data=payload, extra_headers={"Content-Type": mime})
            return json.loads(raw.decode("utf-8", errors="replace"))
        meta = json.dumps({"name": name, "parents": [parent_id]}).encode("utf-8")
        init_url = f"{self.upload_base}/files?uploadType=resumable&fields=id,name,size,md5Checksum"
        _, hdrs, _ = self._req(
            "POST",
            init_url,
            data=meta,
            extra_headers={
                "Content-Type": "application/json; charset=UTF-8",
                "X-Upload-Content-Type": mime,
                "X-Upload-Content-Length": str(len(payload)),
            },
        )
        up_url = hdrs.get("location")
        if not up_url:
            raise RuntimeError("Drive resumable upload missing Location header")
        total = len(payload)
        cr = f"bytes 0-{total - 1}/{total}" if total > 0 else "bytes */0"
        _, _, raw = self._req("PUT", up_url, data=payload, extra_headers={"Content-Type": mime, "Content-Range": cr})
        return json.loads(raw.decode("utf-8", errors="replace"))

    def _query_resumable_offset(self, up_url: str, total: int) -> Tuple[int, Optional[Dict[str, Any]]]:
        """Query Google Drive resumable session via PUT Content-Range: bytes */total.

        Returns (next_offset, completed_json_or_None). Returns (-1, None) if session expired (404/410).
        """
        st, hdrs, body = self._req(
            "PUT",
            up_url,
            data=b"",
            extra_headers={"Content-Range": f"bytes */{total}", "Content-Length": "0"},
            timeout=30.0,
            expected=(200, 201, 308, 404, 410),
            max_attempts=2,
        )
        if st in (200, 201):
            return total, json.loads(body.decode("utf-8", errors="replace"))
        if st in (404, 410):
            return -1, None
        rng = hdrs.get("range") or ""
        m = re.search(r"bytes=0-(\d+)", rng)
        return (int(m.group(1)) + 1) if m else 0, None

    def upload_file_resumable(
        self,
        local_path: Path,
        remote_name: str,
        *,
        parent_id: str,
        existing_file_id: Optional[str] = None,
        chunk_size: int = 32 * 1024 * 1024,
        on_progress: Optional[Callable[[int, int], None]] = None,
        resume_state_path: Optional[Path] = None,
    ) -> Dict[str, Any]:
        st_local = local_path.stat()
        total = st_local.st_size
        mtime_ns = st_local.st_mtime_ns
        state_key = f"{parent_id}/{remote_name}"

        def _load_rstate() -> Dict[str, Any]:
            if resume_state_path and resume_state_path.is_file():
                try:
                    d = json.loads(resume_state_path.read_text(encoding="utf-8-sig"))
                    return d if isinstance(d, dict) else {}
                except Exception:
                    return {}
            return {}

        def _save_rstate(data: Dict[str, Any]) -> None:
            if resume_state_path:
                try:
                    _atomic_write_json(resume_state_path, data)
                except OSError:
                    pass

        up_url = ""
        offset = 0
        rstate = _load_rstate()
        saved = rstate.get(state_key)
        if (
            isinstance(saved, dict)
            and saved.get("upload_url")
            and int(saved.get("size") or -1) == total
            and int(saved.get("mtime_ns") or -1) == mtime_ns
        ):
            try:
                q_off, done_info = self._query_resumable_offset(str(saved["upload_url"]), total)
                if done_info is not None:
                    rstate.pop(state_key, None)
                    _save_rstate(rstate)
                    return done_info
                if q_off >= 0:
                    up_url = str(saved["upload_url"])
                    offset = q_off
            except Exception:
                up_url = ""
                offset = 0

        if not up_url:
            if existing_file_id:
                init_url = f"{self.upload_base}/files/{urllib.parse.quote(existing_file_id)}?uploadType=resumable&fields=id,name,size,md5Checksum"
                method = "PATCH"
                meta = json.dumps({"name": remote_name}).encode("utf-8")
            else:
                init_url = f"{self.upload_base}/files?uploadType=resumable&fields=id,name,size,md5Checksum"
                method = "POST"
                meta = json.dumps({"name": remote_name, "parents": [parent_id]}).encode("utf-8")
            _, hdrs, _ = self._req(
                method,
                init_url,
                data=meta,
                extra_headers={
                    "Content-Type": "application/json; charset=UTF-8",
                    "X-Upload-Content-Type": "application/octet-stream",
                    "X-Upload-Content-Length": str(total),
                },
            )
            up_url = hdrs.get("location") or ""
            if not up_url:
                raise RuntimeError("Drive resumable upload missing Location header")
            rstate[state_key] = {"upload_url": up_url, "size": total, "mtime_ns": mtime_ns}
            _save_rstate(rstate)
            offset = 0

        with open(local_path, "rb") as fh:
            while offset < total:
                fh.seek(offset)
                chunk = fh.read(chunk_size)
                if not chunk:
                    break
                end = offset + len(chunk) - 1
                try:
                    st, hdrs_c, body = self._req(
                        "PUT",
                        up_url,
                        data=chunk,
                        extra_headers={
                            "Content-Type": "application/octet-stream",
                            "Content-Range": f"bytes {offset}-{end}/{total}",
                        },
                        timeout=180.0,
                        expected=(200, 201, 308),
                        max_attempts=1,
                    )
                except Exception:
                    # Query exact server-committed byte offset before retrying
                    q_off, done_info = self._query_resumable_offset(up_url, total)
                    if done_info is not None:
                        rstate.pop(state_key, None)
                        _save_rstate(rstate)
                        return done_info
                    if q_off >= 0:
                        offset = q_off
                        time.sleep(1.0)
                        continue
                    raise

                if st in (200, 201):
                    rstate.pop(state_key, None)
                    _save_rstate(rstate)
                    if on_progress:
                        on_progress(total, total)
                    return json.loads(body.decode("utf-8", errors="replace"))
                rng_c = hdrs_c.get("range") or ""
                m_c = re.search(r"bytes=0-(\d+)", rng_c)
                offset = (int(m_c.group(1)) + 1) if m_c else (end + 1)
                if on_progress:
                    on_progress(offset, total)
        raise RuntimeError(f"Drive resumable upload ended without completion for {remote_name}")

    def download_file_parallel(
        self,
        file_id: str,
        dest_path: Path,
        total_size: int,
        *,
        chunk_size: int = 16 * 1024 * 1024,
        max_workers: int = 6,
        on_chunk_bytes: Optional[Callable[[int], None]] = None,
    ) -> None:
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        part_path = dest_path.with_name(f".{dest_path.name}.drv.part")
        meta_path = dest_path.with_name(f".{dest_path.name}.drv.part.json")
        url = f"{self.api_base}/files/{urllib.parse.quote(file_id)}?alt=media"

        if total_size <= chunk_size or total_size <= 0:
            _, _, raw = self._req("GET", url, timeout=180.0, expected=(200, 206))
            part_path.write_bytes(raw)
            if on_chunk_bytes:
                on_chunk_bytes(len(raw))
        else:
            ranges: List[Tuple[int, int, int]] = []
            pos = 0
            idx = 0
            while pos < total_size:
                end = min(total_size - 1, pos + chunk_size - 1)
                ranges.append((idx, pos, end))
                pos = end + 1
                idx += 1

            done_set: set = set()
            if part_path.is_file() and part_path.stat().st_size == total_size and meta_path.is_file():
                try:
                    m_data = json.loads(meta_path.read_text(encoding="utf-8-sig"))
                    if (
                        isinstance(m_data, dict)
                        and m_data.get("file_id") == file_id
                        and int(m_data.get("size") or 0) == total_size
                        and int(m_data.get("chunk_size") or 0) == chunk_size
                    ):
                        done_set = {int(x) for x in (m_data.get("done_chunks") or [])}
                except Exception:
                    done_set = set()

            if not done_set or not part_path.is_file() or part_path.stat().st_size != total_size:
                with open(part_path, "wb") as init_fh:
                    init_fh.truncate(total_size)
                done_set = set()
                _atomic_write_json(
                    meta_path,
                    {"file_id": file_id, "size": total_size, "chunk_size": chunk_size, "done_chunks": []},
                )

            already_bytes = sum((e - s + 1) for i, s, e in ranges if i in done_set)
            if already_bytes > 0 and on_chunk_bytes:
                on_chunk_bytes(already_bytes)

            pending = [(i, s, e) for i, s, e in ranges if i not in done_set]
            write_lock = threading.Lock()
            meta_lock = threading.Lock()
            with open(part_path, "r+b") as out_fh:
                def _fetch(item: Tuple[int, int, int]) -> None:
                    c_idx, s_b, e_b = item
                    _, _, part = self._req(
                        "GET",
                        url,
                        extra_headers={"Range": f"bytes={s_b}-{e_b}"},
                        timeout=180.0,
                        expected=(200, 206),
                    )
                    exp_len = e_b - s_b + 1
                    if len(part) != exp_len:
                        raise RuntimeError(f"Drive range size mismatch: got {len(part)} expected {exp_len}")
                    if hasattr(os, "pwrite"):
                        os.pwrite(out_fh.fileno(), part, s_b)
                    else:
                        with write_lock:
                            out_fh.seek(s_b)
                            out_fh.write(part)
                    with meta_lock:
                        done_set.add(c_idx)
                        _atomic_write_json(
                            meta_path,
                            {
                                "file_id": file_id,
                                "size": total_size,
                                "chunk_size": chunk_size,
                                "done_chunks": sorted(done_set),
                            },
                        )
                    if on_chunk_bytes:
                        on_chunk_bytes(len(part))

                if pending:
                    with ThreadPoolExecutor(max_workers=min(max_workers, len(pending))) as pool:
                        futs = [pool.submit(_fetch, r) for r in pending]
                        for f in futs:
                            f.result()

        if total_size > 0 and part_path.stat().st_size != total_size:
            raise RuntimeError(f"Drive downloaded size mismatch: {part_path.stat().st_size} != {total_size}")
        os.replace(part_path, dest_path)
        if meta_path.exists():
            try:
                meta_path.unlink()
            except OSError:
                pass


def _drive_restore_ckpts(
    auth_ctx: Dict[str, Any],
    ckpts_dir: Path,
    *,
    task: Optional[Dict[str, Any]] = None,
    check_updates: bool = True,
    on_status: Optional[Callable[[str, float], None]] = None,
) -> Dict[str, Any]:
    """Restore cached Wan2GP checkpoints from Google Drive unless upstream HuggingFace updated."""
    helper = _DriveRestHelper(auth_ctx)
    manifest, _ = helper.load_manifest()
    ckpts_dir.mkdir(parents=True, exist_ok=True)
    restored: List[str] = []
    skipped_updated: List[str] = []
    skipped_present: List[str] = []

    # 1. Restore small assets tar.gz if present in manifest
    small_meta = manifest.get("small_assets") if isinstance(manifest.get("small_assets"), dict) else {}
    small_fid = str(small_meta.get("file_id") or "")
    if small_fid:
        try:
            tar_tmp = ckpts_dir / ".small_assets.drv.tar.gz"
            helper.download_file_parallel(small_fid, tar_tmp, int(small_meta.get("size") or 0), max_workers=1)
            ckpts_root = ckpts_dir.resolve()
            with tarfile.open(tar_tmp, "r:gz") as tf:
                for member in tf.getmembers():
                    if not member.isfile():
                        continue
                    target = (ckpts_root / member.name).resolve()
                    if not target.is_relative_to(ckpts_root) or target.exists():
                        continue
                    target.parent.mkdir(parents=True, exist_ok=True)
                    src_f = tf.extractfile(member)
                    if src_f is not None:
                        target.write_bytes(src_f.read())
            try:
                tar_tmp.unlink()
            except OSError:
                pass
        except Exception:
            pass

    # 2. Plan large model files to restore
    files_map = manifest.get("files") if isinstance(manifest.get("files"), dict) else {}
    to_download: List[Tuple[str, Dict[str, Any]]] = []
    ckpts_root = ckpts_dir.resolve()
    for rel_path, entry in files_map.items():
        if not isinstance(entry, dict) or not entry.get("file_id"):
            continue
        if not _should_restore_for_task(rel_path, task):
            continue
        target = (ckpts_root / rel_path).resolve()
        if not target.is_relative_to(ckpts_root):
            continue
        expected_sz = int(entry.get("size") or 0)
        if target.is_file() and expected_sz > 0 and target.stat().st_size == expected_sz:
            skipped_present.append(rel_path)
            continue
        if check_updates and entry.get("hf_url"):
            rem_etag, rem_sz = _probe_hf_head(str(entry["hf_url"]))
            cached_etag = str(entry.get("hf_etag") or "")
            if (rem_etag and cached_etag and rem_etag != cached_etag) or (rem_sz > 0 and expected_sz > 0 and rem_sz != expected_sz):
                skipped_updated.append(rel_path)
                continue
        to_download.append((rel_path, entry))

    total_need = sum(int(e.get("size") or 0) for _, e in to_download)
    done_bytes = [0]
    done_lock = threading.Lock()
    t_start = time.monotonic()
    last_beat = [0.0]

    for rel_path, entry in to_download:
        target = (ckpts_root / rel_path).resolve()
        sz = int(entry.get("size") or 0)

        def _tick(n: int) -> None:
            with done_lock:
                done_bytes[0] += n
                cur = done_bytes[0]
            now = time.monotonic()
            if on_status and (now - last_beat[0] >= 3.0 or cur >= total_need):
                last_beat[0] = now
                dt = max(0.2, now - t_start)
                spd = (cur / (1024.0 ** 2)) / dt
                pct = int(min(100, round(100.0 * cur / max(1, total_need))))
                msg = (
                    f"☁️ 从 Google Drive 恢复模型中 {pct}%| "
                    f"{cur / (1024.0 ** 3):.1f}/{total_need / (1024.0 ** 3):.1f} GB ({spd:.1f} MB/s)"
                )
                on_status(msg, 10.0 + 0.26 * pct)

        helper.download_file_parallel(str(entry["file_id"]), target, sz, on_chunk_bytes=_tick)
        restored.append(rel_path)

    elapsed = max(0.1, time.monotonic() - t_start)
    avg_mbps = (done_bytes[0] / (1024.0 ** 2)) / elapsed if done_bytes[0] > 0 else 0.0
    return {
        "ok": True,
        "restored": restored,
        "skipped_updated": skipped_updated,
        "skipped_present": skipped_present,
        "bytes_restored": done_bytes[0],
        "avg_mbps": round(avg_mbps, 1),
    }


def _drive_upload_ckpts(
    auth_ctx: Dict[str, Any],
    ckpts_dir: Path,
    *,
    min_large_bytes: int = DEFAULT_MIN_LARGE_BYTES,
    chunk_size: int = 32 * 1024 * 1024,
) -> Dict[str, Any]:
    """Upload newly downloaded or updated Wan2GP checkpoints to Google Drive cache."""
    if not ckpts_dir.is_dir():
        return {"ok": True, "uploaded": [], "skipped": 0}
    helper = _DriveRestHelper(auth_ctx)
    manifest, manifest_fid = helper.load_manifest()
    files_map = manifest.setdefault("files", {})

    ckpts_root = ckpts_dir.resolve()
    large_files: List[Tuple[str, Path, int]] = []
    small_files: List[Tuple[str, Path]] = []

    for root, dirs, files in os.walk(ckpts_root):
        dirs[:] = [d for d in dirs if not d.startswith((".cache", "_temp"))]
        for fn in sorted(files):
            if fn.endswith((".incomplete", ".tmp", ".drv.tmp")) or fn.startswith("."):
                continue
            fp = Path(root) / fn
            try:
                sz = fp.stat().st_size
            except OSError:
                continue
            if sz <= 0:
                continue
            rel = fp.relative_to(ckpts_root).as_posix()
            if sz >= min_large_bytes:
                large_files.append((rel, fp, sz))
            else:
                small_files.append((rel, fp))

    uploaded: List[str] = []
    skipped = 0
    total_up_bytes = 0
    t_start = time.monotonic()

    # 1. Pack & upload small assets if changed
    if small_files:
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=5) as tf:
            for rel, fp in small_files:
                ti = tf.gettarinfo(str(fp), arcname=rel)
                ti.mtime = 0
                ti.uid = 0
                ti.gid = 0
                ti.uname = ""
                ti.gname = ""
                with open(fp, "rb") as src_fh:
                    tf.addfile(ti, src_fh)
        tar_bytes = buf.getvalue()
        tar_sha = hashlib.sha256(tar_bytes).hexdigest()
        small_meta = manifest.get("small_assets") if isinstance(manifest.get("small_assets"), dict) else {}
        if small_meta.get("sha256") != tar_sha:
            ex_fid = str(small_meta.get("file_id") or "") or None
            info = helper.upload_bytes(
                DRIVE_SMALL_ARCHIVE_NAME,
                tar_bytes,
                parent_id=helper.root_folder_id,
                existing_file_id=ex_fid,
                mime="application/gzip",
            )
            manifest["small_assets"] = {
                "file_id": str(info["id"]),
                "size": len(tar_bytes),
                "sha256": tar_sha,
                "count": len(small_files),
            }
            manifest_fid = helper.save_manifest(manifest, manifest_fid)
            total_up_bytes += len(tar_bytes)

    # 2. Upload new or changed large checkpoints (PATCH existing file_id on update -> zero duplicates)
    for rel, fp, sz in large_files:
        hf_url = _infer_hf_url_for_ckpt(rel)
        hf_etag = _read_local_hf_etag(ckpts_root, rel)
        if not hf_etag and hf_url:
            hf_etag, _ = _probe_hf_head(hf_url, timeout=4.0)
        cur_entry = files_map.get(rel) if isinstance(files_map.get(rel), dict) else None
        if cur_entry and cur_entry.get("file_id") and int(cur_entry.get("size") or 0) == sz:
            if not hf_etag or not cur_entry.get("hf_etag") or cur_entry.get("hf_etag") == hf_etag:
                skipped += 1
                continue

        safe_remote_name = rel.replace("/", "__")
        ex_fid = str(cur_entry["file_id"]) if (cur_entry and cur_entry.get("file_id")) else None
        info = helper.upload_file_resumable(
            fp,
            safe_remote_name,
            parent_id=helper.ckpts_folder_id,
            existing_file_id=ex_fid,
            chunk_size=chunk_size,
            resume_state_path=ckpts_root / ".drive_upload_resume.json",
        )
        files_map[rel] = {
            "file_id": str(info["id"]),
            "remote_name": safe_remote_name,
            "size": sz,
            "md5": str(info.get("md5Checksum") or ""),
            "hf_url": hf_url,
            "hf_etag": hf_etag,
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        manifest_fid = helper.save_manifest(manifest, manifest_fid)
        uploaded.append(rel)
        total_up_bytes += sz

    elapsed = max(0.1, time.monotonic() - t_start)
    return {
        "ok": True,
        "uploaded": uploaded,
        "skipped": skipped,
        "bytes_uploaded": total_up_bytes,
        "avg_mbps": round((total_up_bytes / (1024.0 ** 2)) / elapsed, 1) if total_up_bytes > 0 else 0.0,
    }


def _drive_backup_job_output(auth_ctx: Dict[str, Any], output_path: Path) -> str:
    """Upload a finished act/audition MP4 to Drive jobs/<job_id>/<step_tag>.mp4 for L2 cloud resume."""
    jobs_fid = str(auth_ctx.get("jobs_folder_id") or "").strip()
    job_id_s = str(auth_ctx.get("job_id") or "").strip()
    step_tag_s = str(auth_ctx.get("step_tag") or "").strip()
    if not jobs_fid or not job_id_s or not step_tag_s or not output_path.is_file():
        return ""
    helper = _DriveRestHelper(auth_ctx)
    job_folder = helper.ensure_folder(job_id_s, jobs_fid)
    fname = f"{step_tag_s}.mp4"
    existing = helper.find_child(fname, job_folder)
    ex_fid = str(existing["id"]) if (existing and existing.get("id")) else None
    if existing and int(existing.get("size") or 0) == output_path.stat().st_size and ex_fid:
        return ex_fid
    info = helper.upload_file_resumable(
        output_path,
        fname,
        parent_id=job_folder,
        existing_file_id=ex_fid,
        chunk_size=8 * 1024 * 1024,
        resume_state_path=output_path.parent / ".drive_job_upload_resume.json",
    )
    return str(info.get("id") or "")


def _save_preview_jpeg(img: Any, preview_path: Path) -> None:
    """Downscale PIL Image to max width 480px and atomically write <16KB JPEG."""
    if img is None or not hasattr(img, "save"):
        return
    try:
        from PIL import Image
        resampling = getattr(getattr(Image, "Resampling", Image), "LANCZOS", Image.BICUBIC)
    except Exception:
        resampling = None
    rgb = img.convert("RGB")
    w, h = rgb.size
    if w > 480 and w > 0:
        nh = max(1, int(round(h * (480.0 / w))))
        rgb = rgb.resize((480, nh), resampling) if resampling is not None else rgb.resize((480, nh))
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = preview_path.with_suffix(".tmp.jpg")
    rgb.save(tmp, format="JPEG", quality=68, optimize=True)
    os.replace(tmp, preview_path)


def _run_wgp_with_live_preview(wgp_args: List[str], wan2gp_dir: Optional[Path] = None) -> None:
    """Launch Wan2GP CLI in-process while tapping AsyncStream ('preview', payload) into JPEG."""
    target_dir = (wan2gp_dir or WAN2GP_DIR).resolve()
    if str(target_dir) not in sys.path:
        sys.path.insert(0, str(target_dir))
    os.chdir(str(target_dir))

    preview_env = os.environ.get("H3_PREVIEW_PATH", "").strip()
    preview_path = Path(preview_env).resolve() if preview_env else None
    model_type = os.environ.get("H3_MODEL_TYPE", "").strip() or "minimax_h3"
    last_saved = [0.0]

    def _on_preview(payload: Any) -> None:
        if preview_path is None:
            return
        now = time.time()
        if now - last_saved[0] < 4.0:
            return
        main_mod = sys.modules.get("__main__")
        gen_fn = getattr(main_mod, "generate_preview", None) if main_mod is not None else None
        if not callable(gen_fn):
            return
        img = gen_fn(model_type, payload)
        if img is None and model_type != "minimax_h3":
            img = gen_fn("minimax_h3", payload)
        if img is not None:
            _save_preview_jpeg(img, preview_path)
            last_saved[0] = time.time()

    try:
        import shared.utils.thread_utils as tu

        orig_async_stream = tu.AsyncStream

        class _HookAsyncStream(orig_async_stream):  # type: ignore[misc,valid-type]
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, **kwargs)
                oq = getattr(self, "output_queue", None)
                orig_push = getattr(oq, "push", None) if oq is not None else None
                if callable(orig_push):
                    def _wrapped_push(*p_args: Any, **p_kwargs: Any) -> Any:
                        try:
                            if len(p_args) >= 2 and p_args[0] == "preview":
                                _on_preview(p_args[1])
                            elif len(p_args) == 1 and isinstance(p_args[0], (tuple, list)) and len(p_args[0]) >= 2 and p_args[0][0] == "preview":
                                _on_preview(p_args[0][1])
                        except Exception:
                            pass
                        return orig_push(*p_args, **p_kwargs)

                    oq.push = _wrapped_push  # type: ignore[method-assign]

        tu.AsyncStream = _HookAsyncStream  # type: ignore[misc]
    except Exception:
        pass

    sys.argv = ["wgp.py", *wgp_args]
    runpy.run_path(str(target_dir / "wgp.py"), run_name="__main__")


def run_remote_spec(
    spec_path: Path,
    status_path: Path,
    output_path: Path,
    drive_auth_path: Optional[Path] = None,
) -> None:
    t0 = time.time()
    drive_auth = _consume_drive_auth(drive_auth_path)
    spec = json.loads(spec_path.read_text(encoding="utf-8-sig"))
    hw = detect_runtime_hardware()
    if not hw.get("supported"):
        _atomic_write_json(
            status_path,
            {
                "stage": "failed",
                "code": "NO_GPU",
                "error": str(hw.get("reason") or "未检测到可用 NVIDIA GPU"),
                "hardware": hw,
                "elapsed_sec": round(time.time() - t0, 1),
            },
        )
        raise SystemExit(2)

    _ensure_wan2gp(hw, status_path, t0)
    work_dir = spec_path.parent / "wgp_out"
    work_dir.mkdir(parents=True, exist_ok=True)
    preview_path = spec_path.parent / "live_preview.jpg"
    try:
        if preview_path.exists():
            preview_path.unlink()
    except OSError:
        pass
    task = build_wan2gp_task(
        scene_lock=str(spec.get("scene_lock", "")),
        action_text=str(spec.get("action_text", "")),
        preset_key=str(spec.get("preset_key", "balanced")),
        num_frames=int(spec.get("num_frames", 124)),
        seed=int(spec.get("seed", 42)),
        soundscape=str(spec.get("soundscape", "")),
        image_start=str(spec.get("image_start", "")),
        image_refs=list(spec.get("image_refs") or []),
        audio_guide=str(spec.get("audio_guide", "")),
    )
    task_file = spec_path.parent / "wgp_task.json"
    _atomic_write_json(task_file, task)
    two_phase = int(task.get("guidance_phases", 1)) >= 2

    # Optional Google Drive checkpoint restore (non-fatal fallback to HuggingFace)
    init_pct = 9.0
    init_msg = f"已就绪 {hw.get('gpu_name')} · 准备加载模型..."
    if drive_auth:
        try:
            _atomic_write_json(
                status_path,
                {
                    "stage": "running",
                    "pid": os.getpid(),
                    "step_pct": 9.5,
                    "hardware": hw,
                    "message": "☁️ 正在检查 Google Drive 模型缓存与远端版本...",
                    "elapsed_sec": round(time.time() - t0, 1),
                },
            )

            def _on_drv_status(dmsg: str, dpct: float) -> None:
                _atomic_write_json(
                    status_path,
                    {
                        "stage": "running",
                        "pid": os.getpid(),
                        "step_pct": round(dpct, 1),
                        "hardware": hw,
                        "message": dmsg,
                        "elapsed_sec": round(time.time() - t0, 1),
                    },
                )

            drv_res = _drive_restore_ckpts(
                drive_auth,
                WAN2GP_DIR / "ckpts",
                task=task,
                check_updates=bool(spec.get("drive_check_updates", True)),
                on_status=_on_drv_status,
            )
            if drv_res.get("restored"):
                init_pct = 36.0
                init_msg = (
                    f"☁️ 已从 Google Drive 恢复 {len(drv_res['restored'])} 个模型文件"
                    f"（{drv_res['bytes_restored'] / (1024.0 ** 3):.1f} GB, 均速 {drv_res['avg_mbps']} MB/s）"
                )
            elif drv_res.get("skipped_updated"):
                init_msg = f"🔄 检测到 {len(drv_res['skipped_updated'])} 个模型已更新，改由 HuggingFace 拉取新版..."
        except Exception as exc:
            init_msg = f"⚠️ Drive 缓存恢复跳过（回退 HuggingFace）：{str(exc)[:100]}"

    before_mp4s = {p.resolve() for p in work_dir.rglob("*.mp4")}
    _atomic_write_json(
        status_path,
        {
            "stage": "running",
            "pid": os.getpid(),
            "step_pct": init_pct,
            "hardware": hw,
            "message": init_msg,
            "elapsed_sec": round(time.time() - t0, 1),
        },
    )

    cmd = [
        sys.executable,
        "-u",
        str(Path(__file__).resolve()),
        "--run-wgp-hook",
        "--",
        "--process",
        str(task_file),
        "--output-dir",
        str(work_dir),
        "--profile",
        str(int(hw.get("profile", 5))),
        "--attention",
        str(hw.get("attention", "sdpa")),
        "--bf16" if hw.get("precision") == "bf16" else "--fp16",
        "--verbose",
        "1",
    ]
    preload_mb = int(hw.get("preload_mb", 0))
    if preload_mb > 0:
        cmd.extend(["--preload", str(preload_mb)])

    log_file = spec_path.parent / "wgp.log"
    progress_msg = init_msg
    state = {"pct": init_pct, "in_phase2": False}
    tail_lines: List[str] = []
    lock = threading.Lock()
    stop_heartbeat = threading.Event()
    ckpts_dir = WAN2GP_DIR / "ckpts"

    run_env = os.environ.copy()
    run_env["PYTHONUNBUFFERED"] = "1"
    run_env["TQDM_MININTERVAL"] = "2"
    run_env["H3_PREVIEW_PATH"] = str(preview_path)
    run_env["H3_MODEL_TYPE"] = str(task.get("model_type", "minimax_h3"))

    with open(log_file, "w", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            cmd,
            cwd=str(WAN2GP_DIR),
            env=run_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )

        def _beat() -> None:
            last_bytes = 0
            last_beat_t = time.time()
            while not stop_heartbeat.wait(8.0):
                now_t = time.time()
                dl_msg, cur_b = _summarize_ckpt_download(ckpts_dir, last_bytes, now_t - last_beat_t)
                last_bytes = cur_b
                last_beat_t = now_t
                with lock:
                    msg = progress_msg
                    if dl_msg and "denoising" not in msg.lower() and "decoding" not in msg.lower():
                        msg = dl_msg
                    state["pct"] = _parse_stage_pct(
                        msg,
                        state["pct"],
                        ckpt_bytes=cur_b,
                        has_incomplete=bool(dl_msg),
                        in_phase2=bool(state["in_phase2"]),
                        two_phase=two_phase,
                    )
                    cur_pct = state["pct"]
                _atomic_write_json(
                    status_path,
                    {
                        "stage": "running",
                        "pid": os.getpid(),
                        "step_pct": cur_pct,
                        "hardware": hw,
                        "message": msg,
                        "elapsed_sec": round(now_t - t0, 1),
                    },
                )

        th = threading.Thread(target=_beat, daemon=True)
        th.start()
        try:
            assert proc.stdout is not None
            fd = proc.stdout.fileno()
            buf = ""
            while True:
                chunk = os.read(fd, 4096)
                if not chunk:
                    break
                buf += chunk.decode("utf-8", errors="replace").replace("\r", "\n")
                while "\n" in buf:
                    line, buf = buf.split("\n", 1)
                    clean = line.strip()
                    if not clean:
                        continue
                    lf.write(clean + "\n")
                    lf.flush()
                    tail_lines.append(clean)
                    if len(tail_lines) > 25:
                        tail_lines.pop(0)
                    if any(
                        k in clean
                        for k in (
                            "Loading Model",
                            "Preparing _modulate",
                            "Compiled ",
                            "Downloading",
                            "Phase 1/2",
                            "Phase 2/2",
                            "Sliding Window",
                            "Denoising |",
                            "H3 denoising:",
                            "VAE Decoding |",
                            "Decoding H3",
                            "Queue completed",
                            "%|",
                        )
                    ):
                        with lock:
                            progress_msg = clean[:180]
                            if "Phase 2/2" in clean:
                                state["in_phase2"] = True
                            state["pct"] = _parse_stage_pct(
                                progress_msg,
                                state["pct"],
                                in_phase2=bool(state["in_phase2"]),
                                two_phase=two_phase,
                            )
            if buf.strip():
                clean = buf.strip()
                lf.write(clean + "\n")
                tail_lines.append(clean)
            rc = proc.wait()
        finally:
            stop_heartbeat.set()
            th.join(timeout=2)

    if rc != 0:
        _atomic_write_json(
            status_path,
            {
                "stage": "failed",
                "code": "WGP_FAILED",
                "returncode": rc,
                "error": f"Wan2GP 退出码 {rc}: " + "\n".join(tail_lines[-8:]),
                "hardware": hw,
                "elapsed_sec": round(time.time() - t0, 1),
            },
        )
        raise SystemExit(rc)

    after_mp4s = sorted(
        [p for p in work_dir.rglob("*.mp4") if p.resolve() not in before_mp4s and not p.name.startswith("tmp")],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not after_mp4s:
        after_mp4s = sorted(
            [p for p in work_dir.rglob("*.mp4") if not p.name.startswith("tmp")],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
    if not after_mp4s:
        _atomic_write_json(
            status_path,
            {
                "stage": "failed",
                "code": "NO_OUTPUT",
                "error": "推理结束但未输出 MP4 文件。",
                "hardware": hw,
                "elapsed_sec": round(time.time() - t0, 1),
            },
        )
        raise SystemExit(3)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = output_path.with_suffix(".tmp.mp4")
    shutil.copy2(after_mp4s[0], tmp_out)
    os.replace(tmp_out, output_path)
    drive_out_fid = ""
    if drive_auth:
        try:
            drive_out_fid = _drive_backup_job_output(drive_auth, output_path)
        except Exception:
            drive_out_fid = ""
    _atomic_write_json(
        status_path,
        {
            "stage": "done",
            "hardware": hw,
            "output_path": str(output_path),
            "size_bytes": output_path.stat().st_size,
            "drive_output_file_id": drive_out_fid,
            "elapsed_sec": round(time.time() - t0, 1),
        },
    )


if __name__ == "__main__":
    if "--run-wgp-hook" in sys.argv:
        sep = sys.argv.index("--") if "--" in sys.argv else sys.argv.index("--run-wgp-hook")
        _run_wgp_with_live_preview(sys.argv[sep + 1 :])
        raise SystemExit(0)
    if "--sync-drive-upload" in sys.argv:
        p_up = argparse.ArgumentParser()
        p_up.add_argument("--sync-drive-upload", action="store_true")
        p_up.add_argument("--drive-auth", required=True)
        p_up.add_argument("--ckpts-dir", default=str(WAN2GP_DIR / "ckpts"))
        p_up.add_argument("--job-output", default="")
        u_args = p_up.parse_args()
        auth_obj = _consume_drive_auth(Path(u_args.drive_auth))
        if not auth_obj:
            print(json.dumps({"ok": False, "error": "missing drive auth"}))
            raise SystemExit(1)
        job_out_fid = ""
        if u_args.job_output and Path(u_args.job_output).is_file():
            try:
                job_out_fid = _drive_backup_job_output(auth_obj, Path(u_args.job_output))
            except Exception:
                job_out_fid = ""
        res_up = _drive_upload_ckpts(auth_obj, Path(u_args.ckpts_dir))
        if job_out_fid:
            res_up["job_output_file_id"] = job_out_fid
        print(json.dumps(res_up, ensure_ascii=False))
        raise SystemExit(0)
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", required=True)
    parser.add_argument("--status", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--drive-auth", default="")
    args = parser.parse_args()
    run_remote_spec(
        Path(args.spec),
        Path(args.status),
        Path(args.output),
        drive_auth_path=Path(args.drive_auth) if args.drive_auth else None,
    )
