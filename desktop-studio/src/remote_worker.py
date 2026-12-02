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
import importlib.util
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
        "label": "极速草稿（480p · 4步 · 最快验证）",
        "l4_label": "极速草稿（L4 · 14B 4步 + Sol VAE/Attn · 极速省CU）",
        "a100_label": "极速草稿（A100 · 14B 4步 + Sol VAE/Attn · 全常驻秒出）",
        "resolution": "832x480",
        "steps": 4,
        "guidance_phases": 1,
        "steps2": 0,
        "post_upscale_2x": False,
        "config": "distilled_4b,lightvae_int8,lower_ram",
        "t4_min_per_5s": 5.5,
        "l4_min_per_5s": 2.6,
        "a100_min_per_5s": 1.3,
        "l4_desc": "14B HyperFlow 4步 + Sol VAE (4x解码) + Sol-Attn（Profile 4 Dynamic 错峰防爆RAM）",
        "a100_desc": "14B HyperFlow 4步 + Sol VAE + Sol-Attn（Profile 1 全常驻零换页）",
    },
    "balanced": {
        "key": "balanced",
        "label": "标准清晰（480p · 6步 · 均衡稳拍）",
        "l4_label": "均衡主力（L4 · 14B 8步 + Sol VAE/Attn · 零新增下载）",
        "a100_label": "均衡主力（A100 · 14B 8步 + 32B Q4编码器 + Sol VAE）",
        "resolution": "832x480",
        "steps": 6,
        "guidance_phases": 1,
        "steps2": 0,
        "post_upscale_2x": False,
        "config": "distilled_4b,int8_convrot,lower_ram",
        "t4_min_per_5s": 9.0,
        "l4_min_per_5s": 4.2,
        "a100_min_per_5s": 2.3,
        "l4_desc": "14B HyperFlow 8步 + Sol VAE (4x解码) + Sol-Attn（100%复用14B缓存 · Profile 4 Dynamic）",
        "a100_desc": "14B HyperFlow 8步 + Qwen3-VL 32B Q4 编码器 + Sol VAE（Profile 1 全常驻）",
    },
    "quality_480p": {
        "key": "quality_480p",
        "label": "高清快出（推荐 · 480p 8步 + AI 2x超分至960p）",
        "l4_label": "高清甜点（L4 推荐 · 14B 8步 + 原生 X2 VAE 直出 960p）",
        "a100_label": "高清甜点（A100 推荐 · 20B PDD 8步 + 32B Q4 + 原生 X2 VAE 直出 960p）",
        "resolution": "832x480",
        "steps": 8,
        "guidance_phases": 1,
        "steps2": 0,
        "post_upscale_2x": True,
        "config": "distilled_4b,int8_convrot,lower_ram",
        "t4_min_per_5s": 12.5,
        "l4_min_per_5s": 5.5,
        "a100_min_per_5s": 3.5,
        "l4_desc": "14B HyperFlow 8步 + 原生 X2-Detail INT8 VAE 直出 1664×960（仅+2.6GB缓存，淘汰外挂超分 · Profile 4 Dynamic）",
        "a100_desc": "20B Pruned PDD 8步 + 32B Q4 编码器 + 原生 X2-Detail VAE 直出 1664×960（40G Profile 3 / 80G Profile 1 + BF16 X2）",
    },
    "quality": {
        "key": "quality",
        "label": "原生 720p 电影级（Free T4 6+2步防超时 / Pro 6+3步）",
        "l4_label": "电影极致（L4 · 14B 720p 两阶段 6+3步 + 32B Q4 + Sol VAE）",
        "a100_label": "电影极致（A100 · 20B 720p 两阶段 Regenerate 2K 8+3步 + 32B Q4）",
        "resolution": "1280x720",
        "steps": 6,
        "guidance_phases": 2,
        "steps2": 3,
        "free_t4_steps2": 2,
        "post_upscale_2x": False,
        "config": "distilled_4b,int8_convrot,lower_ram",
        "t4_min_per_5s": 25.0,
        "l4_min_per_5s": 11.5,
        "a100_min_per_5s": 7.0,
        "l4_desc": "14B HyperFlow 1280×720 两阶段 6+3步 + 32B Q4 错峰卸载 + Sol VAE (4x解码) + 纯 SDPA 保真",
        "a100_desc": "20B Pruned 1280×720 两阶段 Regenerate 2K IC (8+3步) + 32B Q4（40G Sol VAE / 80G 完整 BF16 VAE，SDPA 全密集保真）",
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

A100_20B_PRESETS = {"quality_480p", "quality"}
LORA_HYPERFLOW_8STEP = "https://huggingface.co/DeepBeepMeep/MiniMax-H3/resolve/main/loras/minimax_h3_hyperflow_8step_lora_bf16.safetensors"
LORA_REGEN_2K_IC = "https://huggingface.co/DeepBeepMeep/MiniMax-H3/resolve/main/loras/open_h3_regenerate_2k_ic_lora_bf16.safetensors"
LORA_LMS_R64 = "https://huggingface.co/DeepBeepMeep/MiniMax-H3/resolve/main/loras/minimax_h3_lms_v1.0_r64.safetensors"
LORA_FL2VA_LIGHTX2V_8STEP = "https://huggingface.co/DeepBeepMeep/MiniMax-H3/resolve/main/loras/minimax_h3_lightx2v_fl2v_turbo_8step_alpha8_v1.1_768p_bf16.safetensors"
LORA_REGEN_2K_FL2VA = "https://huggingface.co/DeepBeepMeep/MiniMax-H3/resolve/main/loras/open_h3_regenerate_2k_lora.safetensors"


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
            "device_tier": "a100_80g",
            "gpu_name": name_clean,
            "vram_gb": vram_gb,
            "ram_gb": ram_val,
            "sm_major": sm_major,
            "high_ram": high_ram,
            "profile": 1,
            "preload_mb": 0,
            "preload_mode": "dynamic",
            "precision": "bf16",
            "attention": "sdpa",
            "strategy_desc": "80GB+ 大显存全常驻模式（BF16 + Profile 1 Dynamic Preload 零换页）",
        }

    if vram_gb >= 36.0 or "A100" in name_up:
        return {
            "supported": True,
            "device_type": "a100_gpu",
            "device_tier": "a100_40g",
            "gpu_name": name_clean,
            "vram_gb": vram_gb,
            "ram_gb": ram_val,
            "sm_major": sm_major,
            "high_ram": high_ram,
            "profile": 3,
            "preload_mb": 0,
            "preload_mode": "dynamic",
            "precision": "bf16",
            "attention": "sdpa",
            "strategy_desc": "A100 40GB 动态自适应模式（BF16 + Dynamic Preload 零硬锁防 OOM）",
        }

    if vram_gb >= 20.0 or "L4" in name_up:
        return {
            "supported": True,
            "device_type": "l4_gpu",
            "device_tier": "l4_24g",
            "gpu_name": name_clean,
            "vram_gb": vram_gb,
            "ram_gb": ram_val,
            "sm_major": sm_major,
            "high_ram": high_ram,
            "profile": 4,
            "preload_mb": 0,
            "preload_mode": "dynamic",
            "precision": "bf16" if sm_major >= 8 else "fp16",
            "attention": "sdpa",
            "strategy_desc": "L4 24GB 错峰动态模式（BF16 + Profile 4 Dynamic Preload 防非大内存 OOM）",
        }

    if high_ram:
        return {
            "supported": True,
            "device_type": "t4_high_ram",
            "device_tier": "t4_16g",
            "gpu_name": name_clean,
            "vram_gb": vram_gb,
            "ram_gb": ram_val,
            "sm_major": sm_major,
            "high_ram": True,
            "profile": 4,
            "preload_mb": 6000,
            "preload_mode": "default",
            "precision": "fp16",
            "attention": "sdpa",
            "strategy_desc": "T4 高 RAM 模式（FP16 + 6GB 显存预载）",
        }

    return {
        "supported": True,
        "device_type": "t4_free",
        "device_tier": "t4_16g",
        "gpu_name": name_clean,
        "vram_gb": vram_gb,
        "ram_gb": ram_val,
        "sm_major": sm_major,
        "high_ram": False,
        "profile": 5,
        "preload_mb": 0,
        "preload_mode": "default",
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


def resolve_runtime_plan(
    hw: Optional[Dict[str, Any]],
    preset_key: str,
    *,
    compute_mode: str = "free",
    use_ref2va: bool = False,
    is_audition: bool = False,
    target_preset_key: str = "",
    triton_available: Optional[bool] = None,
) -> Dict[str, Any]:
    """Jointly resolve optimal Wan2GP model, VAE, attention & mmgp profile for the actual GPU tier.

    Preserves Free T4 / Pro L4 legacy behavior 100%, while unlocking A100 40GB vs 80GB precision
    adaptation (Dynamic Preload, 14B/20B tiered backbones, Qwen3-VL-32B Q4 TE, Sol-Attn, native
    X2-Detail VAE, Regenerate 2K IC, and same-backbone audition reuse to avoid double downloads).
    """
    hw_d = hw if isinstance(hw, dict) else {}
    p_key = preset_key if preset_key in PRESET_MAP else "balanced"
    preset_cfg = PRESET_MAP[p_key]
    mode_clean = str(compute_mode or "free").strip().lower()
    tier = str(hw_d.get("device_tier") or "")
    if not tier:
        dt = str(hw_d.get("device_type") or "")
        if dt == "high_vram_gpu":
            tier = "a100_80g"
        elif dt == "a100_gpu":
            tier = "a100_40g"
        elif dt == "l4_gpu":
            tier = "l4_24g"
        else:
            tier = "t4_16g"

    is_a100_class = (mode_clean == "pro") and (tier in {"a100_40g", "a100_80g"})
    is_l4_pro = (mode_clean == "pro") and (tier == "l4_24g")
    if is_l4_pro:
        if triton_available is None:
            triton_ok = importlib.util.find_spec("triton") is not None
        else:
            triton_ok = bool(triton_available)
        sm_major = int(hw_d.get("sm_major") or 8)
        can_sol = triton_ok and sm_major >= 8
        ram_gb = float(hw_d.get("ram_gb") or 53.0)
        mtype_14b = "minimax_h3_ref2va_hyperflow" if use_ref2va else "minimax_h3_fl2va_hyperflow"

        if p_key == "speed":
            return {
                "a100_optimized": False,
                "l4_optimized": True,
                "device_tier": tier,
                "backbone_family": "14b",
                "model_type": mtype_14b,
                "resolution": "832x480",
                "steps": 4,
                "guidance_phases": 1,
                "steps2": 0,
                "config": "distilled_4b,sol_int8",
                "profile": 4,
                "preload_mb": 0,
                "video_preload_mode": "dynamic",
                "transformer_quantization": "int8",
                "text_encoder_quantization": "int8",
                "attention_mode": "sdpa",
                "attention_override": "sol" if can_sol else "",
                "attention_sparsity": 1.4 if can_sol else None,
                "spatial_upsampling": "",
                "post_upscale_2x": False,
                "activated_loras": [],
                "loras_multipliers": "",
                "merge_loras": "",
                "switch_threshold": None,
                "custom_sigmas": "",
                "flow_shift": 12,
                "guidance_scale": 1,
                "sample_solver": "euler",
                "strategy_summary": f"L4 24GB 极速档（14B HyperFlow 4步 + Sol VAE + {'Sol-Attn' if can_sol else 'SDPA'} · Profile 4 Dynamic）",
            }

        if p_key == "balanced":
            return {
                "a100_optimized": False,
                "l4_optimized": True,
                "device_tier": tier,
                "backbone_family": "14b",
                "model_type": mtype_14b,
                "resolution": "832x480",
                "steps": 8,
                "guidance_phases": 1,
                "steps2": 0,
                "config": "distilled_4b,sol_int8",
                "profile": 4,
                "preload_mb": 0,
                "video_preload_mode": "dynamic",
                "transformer_quantization": "int8",
                "text_encoder_quantization": "int8",
                "attention_mode": "sdpa",
                "attention_override": "sol" if can_sol else "",
                "attention_sparsity": 1.2 if can_sol else None,
                "spatial_upsampling": "",
                "post_upscale_2x": False,
                "activated_loras": [],
                "loras_multipliers": "",
                "merge_loras": "",
                "switch_threshold": None,
                "custom_sigmas": "",
                "flow_shift": 12,
                "guidance_scale": 1,
                "sample_solver": "euler",
                "strategy_summary": f"L4 24GB 均衡档（14B HyperFlow 8步 + Sol VAE + {'Sol-Attn' if can_sol else 'SDPA'} · Profile 4 Dynamic 零新增下载）",
            }

        if p_key == "quality_480p":
            return {
                "a100_optimized": False,
                "l4_optimized": True,
                "device_tier": tier,
                "backbone_family": "14b",
                "model_type": mtype_14b,
                "resolution": "832x480",
                "steps": 8,
                "guidance_phases": 1,
                "steps2": 0,
                "config": "distilled_4b,int8_convrot",
                "profile": 4,
                "preload_mb": 0,
                "video_preload_mode": "dynamic",
                "transformer_quantization": "int8",
                "text_encoder_quantization": "int8",
                "attention_mode": "sdpa",
                "attention_override": "sol" if can_sol else "",
                "attention_sparsity": 1.1 if can_sol else None,
                "spatial_upsampling": "h3_vae*2",
                "post_upscale_2x": False,
                "activated_loras": [],
                "loras_multipliers": "",
                "merge_loras": "",
                "switch_threshold": None,
                "custom_sigmas": "",
                "flow_shift": 12,
                "guidance_scale": 1,
                "sample_solver": "euler",
                "strategy_summary": f"L4 24GB 高清甜点（14B HyperFlow 8步 + 原生 X2-Detail INT8 VAE 直出 1664×960 + {'Sol-Attn' if can_sol else 'SDPA'} · Profile 4 Dynamic）",
            }

        # quality: 14B 720p 2-phase (6+3) + staggered 32B Q4 (falls back to 4B TE if RAM < 28GB) + Sol VAE + pure SDPA
        use_32b_te = ram_gb >= 28.0
        q_cfg = "gguf_q4_k_m,sol_int8" if use_32b_te else "distilled_4b,lower_ram,sol_int8"
        te_tag = "32B Q4 错峰卸载" if use_32b_te else "4B 省内存回退"
        return {
            "a100_optimized": False,
            "l4_optimized": True,
            "device_tier": tier,
            "backbone_family": "14b",
            "model_type": mtype_14b,
            "resolution": "1280x720",
            "steps": 6,
            "guidance_phases": 2,
            "steps2": 3,
            "config": q_cfg,
            "profile": 4,
            "preload_mb": 0,
            "video_preload_mode": "dynamic",
            "transformer_quantization": "int8",
            "text_encoder_quantization": "int8",
            "attention_mode": "sdpa",
            "attention_override": "",
            "attention_sparsity": None,
            "spatial_upsampling": "",
            "post_upscale_2x": False,
            "activated_loras": [],
            "loras_multipliers": "",
            "merge_loras": "",
            "switch_threshold": None,
            "custom_sigmas": "",
            "flow_shift": 12,
            "guidance_scale": 1,
            "sample_solver": "euler",
            "strategy_summary": f"L4 24GB 电影极致（14B 720p 两阶段 6+3步 + {te_tag} + Sol VAE + 纯 SDPA · Profile 4 Dynamic）",
        }

    if not is_a100_class:
        steps2 = 0
        if int(preset_cfg.get("guidance_phases", 1)) >= 2:
            if mode_clean == "free" and preset_cfg.get("free_t4_steps2"):
                steps2 = int(preset_cfg["free_t4_steps2"])
            else:
                steps2 = int(preset_cfg.get("steps2", 3))
        return {
            "a100_optimized": False,
            "device_tier": tier,
            "backbone_family": "14b",
            "model_type": "minimax_h3_ref2va_hyperflow" if use_ref2va else "minimax_h3_fl2va_hyperflow",
            "resolution": str(preset_cfg["resolution"]),
            "steps": int(preset_cfg["steps"]),
            "guidance_phases": int(preset_cfg.get("guidance_phases", 1)),
            "steps2": steps2,
            "config": str(preset_cfg["config"]),
            "profile": int(hw_d.get("profile", 5)),
            "preload_mb": int(hw_d.get("preload_mb", 0)),
            "video_preload_mode": str(hw_d.get("preload_mode") or "default"),
            "transformer_quantization": "int8",
            "text_encoder_quantization": "int8",
            "attention_mode": str(hw_d.get("attention", "sdpa")),
            "attention_override": "",
            "attention_sparsity": None,
            "spatial_upsampling": "",
            "post_upscale_2x": bool(preset_cfg.get("post_upscale_2x", False)),
            "activated_loras": [],
            "loras_multipliers": "",
            "merge_loras": "",
            "switch_threshold": None,
            "custom_sigmas": "",
            "flow_shift": None,
            "guidance_scale": None,
            "sample_solver": "",
            "strategy_summary": str(hw_d.get("strategy_desc") or preset_cfg["label"]),
        }

    is_80g = tier == "a100_80g"
    if triton_available is None:
        triton_ok = importlib.util.find_spec("triton") is not None
    else:
        triton_ok = bool(triton_available)
    sm_major = int(hw_d.get("sm_major") or 8)
    can_sol = triton_ok and sm_major >= 8
    tgt_key = str(target_preset_key or p_key).strip()
    card_tag = "A100 80GB+" if is_80g else "A100 40GB"

    # Same-backbone audition reuse: if production uses 20B (quality_480p / quality), audition also uses
    # 20B Pruned PDD at 480p (no X2 upscale) so the A100 never downloads both 14B and 20B weights.
    if is_audition and tgt_key in A100_20B_PRESETS and p_key not in A100_20B_PRESETS:
        prof = 1 if is_80g else 3
        return {
            "a100_optimized": True,
            "device_tier": tier,
            "backbone_family": "20b",
            "model_type": "minimax_h3_ref2va_pruned_pdd" if use_ref2va else "minimax_h3_fl2va_pruned_pdd",
            "resolution": "832x480",
            "steps": 8,
            "guidance_phases": 1,
            "steps2": 0,
            "config": "gguf_q4_k_m,sol_int8",
            "profile": prof,
            "preload_mb": 0,
            "video_preload_mode": "dynamic",
            "transformer_quantization": "int8",
            "text_encoder_quantization": "int8",
            "attention_mode": "sdpa",
            "attention_override": "sol" if can_sol else "",
            "attention_sparsity": 1.2 if can_sol else None,
            "spatial_upsampling": "",
            "post_upscale_2x": False,
            "activated_loras": [],
            "loras_multipliers": "",
            "merge_loras": "",
            "switch_threshold": None,
            "custom_sigmas": "",
            "flow_shift": 12,
            "guidance_scale": 1,
            "sample_solver": "euler",
            "strategy_summary": f"{card_tag} 试镜同骨干复用（20B Pruned PDD 480p + 32B Q4 编码器 · Profile {prof} Dynamic，省双倍下载）",
        }

    if p_key == "speed":
        return {
            "a100_optimized": True,
            "device_tier": tier,
            "backbone_family": "14b",
            "model_type": "minimax_h3_ref2va_hyperflow" if use_ref2va else "minimax_h3_fl2va_hyperflow",
            "resolution": "832x480",
            "steps": 4,
            "guidance_phases": 1,
            "steps2": 0,
            "config": "distilled_4b,sol_int8",
            "profile": 1,
            "preload_mb": 0,
            "video_preload_mode": "dynamic",
            "transformer_quantization": "int8",
            "text_encoder_quantization": "int8",
            "attention_mode": "sdpa",
            "attention_override": "sol" if can_sol else "",
            "attention_sparsity": 1.4 if can_sol else None,
            "spatial_upsampling": "",
            "post_upscale_2x": False,
            "activated_loras": [],
            "loras_multipliers": "",
            "merge_loras": "",
            "switch_threshold": None,
            "custom_sigmas": "",
            "flow_shift": 12,
            "guidance_scale": 1,
            "sample_solver": "euler",
            "strategy_summary": f"{card_tag} 极速档（14B HyperFlow 4步 + Sol VAE + {'Sol-Attn' if can_sol else 'SDPA'} · Profile 1 全常驻）",
        }

    if p_key == "balanced":
        return {
            "a100_optimized": True,
            "device_tier": tier,
            "backbone_family": "14b",
            "model_type": "minimax_h3_ref2va_hyperflow" if use_ref2va else "minimax_h3_fl2va_hyperflow",
            "resolution": "832x480",
            "steps": 8,
            "guidance_phases": 1,
            "steps2": 0,
            "config": "gguf_q4_k_m,sol_int8",
            "profile": 1,
            "preload_mb": 0,
            "video_preload_mode": "dynamic",
            "transformer_quantization": "int8",
            "text_encoder_quantization": "int8",
            "attention_mode": "sdpa",
            "attention_override": "sol" if can_sol else "",
            "attention_sparsity": 1.2 if can_sol else None,
            "spatial_upsampling": "",
            "post_upscale_2x": False,
            "activated_loras": [],
            "loras_multipliers": "",
            "merge_loras": "",
            "switch_threshold": None,
            "custom_sigmas": "",
            "flow_shift": 12,
            "guidance_scale": 1,
            "sample_solver": "euler",
            "strategy_summary": f"{card_tag} 均衡档（14B HyperFlow 8步 + 32B Q4 编码器 + Sol VAE · Profile 1 全常驻）",
        }

    if p_key == "quality_480p":
        prof = 1 if is_80g else 3
        vae_tag = "bf16" if is_80g else "int8_convrot"
        vae_label = "X2-Detail BF16 VAE" if is_80g else "X2-Detail INT8 VAE"
        return {
            "a100_optimized": True,
            "device_tier": tier,
            "backbone_family": "20b",
            "model_type": "minimax_h3_ref2va_pruned_pdd" if use_ref2va else "minimax_h3_fl2va_pruned_pdd",
            "resolution": "832x480",
            "steps": 8,
            "guidance_phases": 1,
            "steps2": 0,
            "config": f"gguf_q4_k_m,{vae_tag}",
            "profile": prof,
            "preload_mb": 0,
            "video_preload_mode": "dynamic",
            "transformer_quantization": "int8",
            "text_encoder_quantization": "int8",
            "attention_mode": "sdpa",
            "attention_override": "sol" if can_sol else "",
            "attention_sparsity": 1.1 if can_sol else None,
            "spatial_upsampling": "h3_vae*2",
            "post_upscale_2x": False,
            "activated_loras": [],
            "loras_multipliers": "",
            "merge_loras": "",
            "switch_threshold": None,
            "custom_sigmas": "",
            "flow_shift": 12,
            "guidance_scale": 1,
            "sample_solver": "euler",
            "strategy_summary": f"{card_tag} 高清快出（20B Pruned PDD 8步 + 32B Q4 + 原生 {vae_label} 直出 960p · Profile {prof} Dynamic）",
        }

    # p_key == "quality": Native 1280x720 Two-Phase Regenerate 2K IC (20B Pruned)
    prof = 1 if is_80g else 3
    vae_tag = "bf16" if is_80g else "sol_int8"
    vae_label = "完整 BF16 VAE" if is_80g else "Sol VAE INT8"
    if use_ref2va:
        loras = [LORA_HYPERFLOW_8STEP, LORA_REGEN_2K_IC, LORA_LMS_R64]
        mults = "1;1 0;1 0;1"
        sw_th = 0.834942
        sigmas = "; 0.834942, 0.696852, 0.468753"
    else:
        loras = [LORA_FL2VA_LIGHTX2V_8STEP, LORA_REGEN_2K_FL2VA]
        mults = "1;0 0;1"
        sw_th = 0.909375
        sigmas = "; 0.909375, 0.8571428571428571, 0.6666666666666666"
    return {
        "a100_optimized": True,
        "device_tier": tier,
        "backbone_family": "20b",
        "model_type": "minimax_h3_ref2va_pruned" if use_ref2va else "minimax_h3_fl2va_pruned",
        "resolution": "1280x720",
        "steps": 8,
        "guidance_phases": 2,
        "steps2": 3,
        "config": f"gguf_q4_k_m,{vae_tag}",
        "profile": prof,
        "preload_mb": 0,
        "video_preload_mode": "dynamic",
        "transformer_quantization": "int8",
        "text_encoder_quantization": "int8",
        "attention_mode": "sdpa",
        "attention_override": "",
        "attention_sparsity": None,
        "spatial_upsampling": "",
        "post_upscale_2x": False,
        "activated_loras": loras,
        "loras_multipliers": mults,
        "merge_loras": "merge before",
        "switch_threshold": sw_th,
        "custom_sigmas": sigmas,
        "flow_shift": 12,
        "guidance_scale": 1,
        "sample_solver": "euler",
        "strategy_summary": f"{card_tag} 电影极致（20B Pruned 720p 两阶段 Regenerate 2K 8+3步 + 32B Q4 + {vae_label} · Profile {prof} Dynamic）",
    }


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
    compute_mode: str = "free",
    hw: Optional[Dict[str, Any]] = None,
    is_audition: bool = False,
    target_preset_key: str = "",
    triton_available: Optional[bool] = None,
) -> Dict[str, Any]:
    cleaned_lock, _ = guard_prompt_text(scene_lock)
    cleaned_action, _ = guard_prompt_text(action_text)
    cleaned_lock = re.sub(r"[\r\n]+", " ", cleaned_lock).strip()
    cleaned_action = re.sub(r"[\r\n]+", " ", cleaned_action).strip()
    cleaned_soundscape = re.sub(r"[\r\n]+", " ", str(soundscape or "")).strip() or "Clean natural ambient sound matching the action."
    refs = [r for r in (image_refs or []) if r]
    use_ref2va = bool(refs)
    plan = resolve_runtime_plan(
        hw,
        preset_key,
        compute_mode=compute_mode,
        use_ref2va=use_ref2va,
        is_audition=is_audition,
        target_preset_key=target_preset_key,
        triton_available=triton_available,
    )

    if use_ref2va:
        if len(refs) >= 2:
            prompt = (
                "subject_definitions:\n"
                "<Subject 1> is the main character and fixed background setting in <Picture 1>, preserving exact identity, "
                "face, hair, outfit details, proportions, lighting, and stage architecture. "
                "<Picture 2> is the immediate previous-act continuity frame showing the exact ongoing pose, lighting tone, and costume fold continuity.\n"
                "summary:\n"
                "[reference generation] <Subject 1> performs continuously inside the exact scene from <Picture 1> while maintaining seamless motion and visual continuity from <Picture 2>.\n"
                "retention_analysis:\n"
                "<Subject 1> (appears in [Shot 1]): fully_preserved - exact appearance, clothing, camera angle, "
                "and background structure from <Picture 1> stay locked, seamlessly continuing the exact atmosphere of <Picture 2>.\n"
                "detailed_description:\n"
                f"[Shot 1] <Subject 1> {cleaned_lock}. {cleaned_action}\n"
                f"overall_soundscape: {cleaned_soundscape}\n"
                "non_diegetic_music: N/A"
            )
        else:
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
                f"overall_soundscape: {cleaned_soundscape}\n"
                "non_diegetic_music: N/A"
            )
    else:
        prompt = (
            f"integrated_multimodal_description: [Shot 1] {cleaned_lock}. {cleaned_action}\n"
            f"overall_soundscape: {cleaned_soundscape}\n"
            "non_diegetic_music: N/A"
        )

    task: Dict[str, Any] = {
        "model_type": str(plan["model_type"]),
        "prompt": prompt,
        "multi_prompts_gen_type": "FG",
        "resolution": str(plan["resolution"]),
        "video_length": int(num_frames),
        "num_inference_steps": int(plan["steps"]),
        "seed": int(seed),
        "config": str(plan["config"]),
    }
    if int(plan.get("guidance_phases", 1)) >= 2:
        task["guidance_phases"] = 2
        task["num_inference_steps2"] = int(plan.get("steps2", 3))
    if plan.get("sample_solver"):
        task["sample_solver"] = str(plan["sample_solver"])
    if plan.get("flow_shift") is not None:
        task["flow_shift"] = plan["flow_shift"]
    if plan.get("guidance_scale") is not None:
        task["guidance_scale"] = plan["guidance_scale"]
    if plan.get("activated_loras"):
        task["activated_loras"] = list(plan["activated_loras"])
        if plan.get("loras_multipliers"):
            task["loras_multipliers"] = str(plan["loras_multipliers"])
        if plan.get("merge_loras"):
            task["merge_loras"] = str(plan["merge_loras"])
    if plan.get("switch_threshold") is not None:
        task["switch_threshold"] = float(plan["switch_threshold"])
    if plan.get("custom_sigmas"):
        task["custom_sigmas"] = str(plan["custom_sigmas"])
    if plan.get("spatial_upsampling"):
        task["spatial_upsampling"] = str(plan["spatial_upsampling"])
    if plan.get("attention_override"):
        task["overrides"] = f"attention_mode='{plan['attention_override']}'"
        if plan.get("attention_sparsity") is not None:
            task["attention_sparsity"] = float(plan["attention_sparsity"])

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


def _ensure_wan2gp(hw: Dict[str, Any], status_path: Path, t0: float, plan: Optional[Dict[str, Any]] = None) -> None:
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

    plan_d = plan if isinstance(plan, dict) else {}
    prof = int(plan_d.get("profile", hw.get("profile", 5)))
    v_preload_mode = str(plan_d.get("video_preload_mode") or hw.get("preload_mode") or "default")
    cfg = {
        "attention_mode": str(plan_d.get("attention_mode") or hw.get("attention", "sdpa")),
        "transformer_quantization": str(plan_d.get("transformer_quantization") or "int8"),
        "text_encoder_quantization": str(plan_d.get("text_encoder_quantization") or "int8"),
        "profile": prof,
        "video_profile": prof,
        "video_preload_mode": v_preload_mode,
        "int8_kernels": "auto",
        "boost": 1,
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
    """Avoid pulling unused 14B/20B/32B/X2/LoRA weights from shared 5TB Drive during cold boot."""
    if not isinstance(task, dict):
        return True
    low = rel_path.replace("\\", "/").lower()
    if "nvfp4" in low:
        return False

    mtype = str(task.get("model_type") or "").lower()
    cfg_tokens = {tok.strip().lower() for tok in str(task.get("config") or "").split(",") if tok.strip()}
    vae_t = str(task.get("minimax_h3_video_vae_type") or "").lower()
    if not vae_t:
        for cand in ("lightvae_int8", "lightvae", "sol_int8", "int8_convrot", "bf16", "fp8mix"):
            if cand in cfg_tokens:
                vae_t = cand
                break
    phases = int(task.get("guidance_phases") or 1)
    spatial_up = str(task.get("spatial_upsampling") or "").lower()
    wants_x2 = spatial_up.startswith("h3_vae")
    is_hyperflow = "hyperflow" in mtype
    is_pruned_20b = ("pruned" in mtype) and (not is_hyperflow)
    is_pdd = "pdd" in mtype
    wants_distilled_4b = "distilled_4b" in cfg_tokens
    wants_q4_te = "gguf_q4_k_m" in cfg_tokens
    act_loras = [str(u).lower() for u in (task.get("activated_loras") or [])]

    # 1. FL2VA vs Ref2VA direction isolation
    if "fl2va" in mtype and "ref2va" in low:
        return False
    if "ref2va" in mtype and "fl2va" in low:
        return False

    # 2. 14B HyperFlow vs 20B Pruned vs PDD heads isolation
    if is_hyperflow and ("-pruned" in low or "fasth3" in low or "pdd_8step" in low):
        return False
    if is_pruned_20b and "hyperflow-flash-14b" in low:
        return False
    if (not is_pdd) and "pdd_8step" in low:
        return False

    # 3. Text encoder isolation (distilled 4B vs Qwen3-VL 32B Q4/INT8/BF16)
    if wants_distilled_4b and ("qwen3-vl" in low or "qwen3vl-32b" in low):
        return False
    if wants_q4_te:
        if "p-h3-qwen3/" in low:
            return False
        if ("qwen3-vl" in low or "qwen3vl-32b" in low) and "q4_k_m" not in low:
            return False

    # 4. Native X2-Detail VAE vs standard Video VAE isolation
    if "x2-detail" in low:
        if not wants_x2:
            return False
        is_x2_int8 = "int8_convrot" in low
        if vae_t == "bf16" and is_x2_int8:
            return False
        if vae_t != "bf16" and not is_x2_int8:
            return False
    if wants_x2 and any(k in low for k in ("video_vae_int8_convrot", "video_vae_fp16", "video_vae_fp8mix", "sol_vae", "lightvae")):
        return False

    if vae_t == "lightvae_int8" and any(k in low for k in ("video_vae_int8_convrot", "sol_vae", "video_vae_fp16")):
        return False
    if vae_t == "sol_int8" and any(k in low for k in ("video_vae_int8_convrot", "lightvae", "video_vae_fp16")):
        return False
    if vae_t == "int8_convrot" and any(k in low for k in ("lightvae", "sol_vae", "video_vae_fp16")):
        return False
    if vae_t == "bf16" and any(k in low for k in ("lightvae", "sol_vae", "video_vae_int8_convrot")):
        return False

    # 5. Two-phase latent upscaler & LoRAs selective restore
    if phases < 2 and ("latent_upscaler" in low or "regenerate_2k" in low):
        return False
    if low.startswith("loras/") or "/loras/" in low:
        fname = low.rsplit("/", 1)[-1]
        if is_pdd and "pdd_8step" in fname:
            return True
        if not any(fname in u for u in act_loras):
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


def _classify_drive_storage_tier(free_gb: float, total_gb: float = 0.0) -> Dict[str, Any]:
    """Classify Google Drive storage capacity into 3 safety tiers to prevent filling 15GB/5GB Free Gmail."""
    fg = max(0.0, float(free_gb or 0.0))
    tg = max(0.0, float(total_gb or 0.0))
    if tg == 0.0 or fg >= 60.0:
        return {
            "enabled": True,
            "storage_tier": "full_cache",
            "allow_ckpt_cache": True,
            "allow_job_checkpoints": True,
            "tier_label": "完整缓存仓（模型权重 + 分幕断点）",
        }
    if fg >= 5.0:
        return {
            "enabled": True,
            "storage_tier": "checkpoint_only",
            "allow_ckpt_cache": False,
            "allow_job_checkpoints": True,
            "tier_label": "轻量断点仓（<60GB 禁传 14GB 模型防爆 Gmail · 仅备份分幕断点）",
        }
    return {
        "enabled": False,
        "storage_tier": "insufficient_space",
        "allow_ckpt_cache": False,
        "allow_job_checkpoints": False,
        "tier_label": f"空间不足（剩余 {fg:.1f} GB < 5 GB，已禁用防撑爆 Gmail 邮箱）",
    }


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
    progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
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

    # 2. Pre-scan which large checkpoints actually need uploading so progress totals are accurate
    pending_large: List[Tuple[str, Path, int, str, str, Optional[Dict[str, Any]]]] = []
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
        pending_large.append((rel, fp, sz, hf_url, hf_etag, cur_entry))

    grand_total_bytes = sum(x[2] for x in pending_large)
    uploaded_so_far_large = 0
    t_large_start = time.monotonic()
    last_emit = 0.0

    for f_idx, (rel, fp, sz, hf_url, hf_etag, cur_entry) in enumerate(pending_large, start=1):
        safe_remote_name = rel.replace("/", "__")
        ex_fid = str(cur_entry["file_id"]) if (cur_entry and cur_entry.get("file_id")) else None

        def _emit_file_prog(done_b: int, tot_b: int, *, force: bool = False) -> None:
            nonlocal last_emit
            if not progress_cb:
                return
            now_m = time.monotonic()
            if not force and (now_m - last_emit) < 2.0:
                return
            last_emit = now_m
            cur_grand = uploaded_so_far_large + min(done_b, tot_b)
            dt = max(0.1, now_m - t_large_start)
            bps = cur_grand / dt
            mbps = bps / (1024.0 ** 2)
            rem_b = max(0, grand_total_bytes - cur_grand)
            eta_s = int(rem_b / bps) if bps > 1024.0 else 0
            with contextlib.suppress(Exception):
                progress_cb({
                    "state": "uploading",
                    "current_file": rel,
                    "file_index": f_idx,
                    "total_files": len(pending_large),
                    "file_uploaded_bytes": min(done_b, tot_b),
                    "file_total_bytes": tot_b,
                    "total_uploaded_bytes": cur_grand,
                    "total_bytes": grand_total_bytes,
                    "mbps": round(mbps, 1),
                    "eta_sec": eta_s,
                    "updated_at": time.time(),
                })

        _emit_file_prog(0, sz, force=True)
        info = helper.upload_file_resumable(
            fp,
            safe_remote_name,
            parent_id=helper.ckpts_folder_id,
            existing_file_id=ex_fid,
            chunk_size=chunk_size,
            on_progress=lambda d_b, t_b: _emit_file_prog(d_b, t_b),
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
        uploaded_so_far_large += sz
        total_up_bytes += sz
        _emit_file_prog(sz, sz, force=True)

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


REALESRGAN_X2_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth"


def _build_spandrel_2x_upscaler(status_path: Path, t0: float):
    """Build a zero-basicsr FP16 tiled RealESRGAN_x2plus frame upscaler (RGB24 bytes -> 2x RGB24 bytes)."""
    try:
        import spandrel  # noqa: F401
    except ImportError:
        _atomic_write_json(
            status_path,
            {
                "stage": "running",
                "pid": os.getpid(),
                "step_pct": 95.5,
                "message": "✨ 正在安装轻量 AI 2x 超分组件 (spandrel)...",
                "elapsed_sec": round(time.time() - t0, 1),
            },
        )
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", "spandrel"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    import numpy as np
    import torch
    from spandrel import ModelLoader

    ckpts_dir = WAN2GP_DIR / "ckpts"
    ckpts_dir.mkdir(parents=True, exist_ok=True)
    weight_p = ckpts_dir / "RealESRGAN_x2plus.pth"
    if not weight_p.is_file() or weight_p.stat().st_size < 1024 * 1024:
        _atomic_write_json(
            status_path,
            {
                "stage": "running",
                "pid": os.getpid(),
                "step_pct": 96.0,
                "message": "✨ 正在下载 RealESRGAN 2x 超分权重（约 64 MB）...",
                "elapsed_sec": round(time.time() - t0, 1),
            },
        )
        part_p = weight_p.with_suffix(".pth.part")
        req = urllib.request.Request(REALESRGAN_X2_URL, headers={"User-Agent": "Colab-H3-Studio/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp, open(part_p, "wb") as fh:
            shutil.copyfileobj(resp, fh, length=1024 * 1024)
        os.replace(part_p, weight_p)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    desc = ModelLoader().load_from_file(str(weight_p))
    model = desc.model.eval().to(device)
    use_half = device == "cuda" and getattr(desc, "supports_half", True)
    if use_half:
        try:
            model.half()
        except Exception:
            use_half = False

    def _upscale_tile_frame(rgb_bytes: bytes, w: int, h: int) -> bytes:
        arr = np.frombuffer(rgb_bytes, dtype=np.uint8).reshape(h, w, 3)
        ten = torch.from_numpy(arr.copy()).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
        if use_half:
            ten = ten.half()
        tile = 512
        pad = 16
        out_h, out_w = h * 2, w * 2
        out = torch.empty((1, 3, out_h, out_w), dtype=ten.dtype, device=device)
        with torch.no_grad():
            for y in range(0, h, tile):
                for x in range(0, w, tile):
                    y0 = max(0, y - pad)
                    x0 = max(0, x - pad)
                    y1 = min(h, y + tile + pad)
                    x1 = min(w, x + tile + pad)
                    crop = ten[:, :, y0:y1, x0:x1]
                    pred = model(crop)
                    oy0 = (y - y0) * 2
                    ox0 = (x - x0) * 2
                    oy1 = oy0 + (min(h, y + tile) - y) * 2
                    ox1 = ox0 + (min(w, x + tile) - x) * 2
                    out[:, :, y * 2 : min(h, y + tile) * 2, x * 2 : min(w, x + tile) * 2] = pred[:, :, oy0:oy1, ox0:ox1]
        out_u8 = out.squeeze(0).float().clamp_(0.0, 1.0).mul_(255.0).round_().byte().permute(1, 2, 0).cpu().numpy()
        return out_u8.tobytes()

    return _upscale_tile_frame


def _find_worker_ffmpeg() -> Tuple[str, str]:
    ff = shutil.which("ffmpeg")
    fp = shutil.which("ffprobe")
    if ff and fp:
        return ff, fp
    if os.name == "nt":
        local_app = os.environ.get("LOCALAPPDATA", "")
        if local_app:
            wg = Path(local_app) / "Microsoft" / "WinGet" / "Packages"
            if wg.is_dir():
                for pkg_dir in sorted(wg.glob("Gyan.FFmpeg*"), reverse=True):
                    for exe in sorted(pkg_dir.rglob("ffmpeg.exe"), reverse=True):
                        cand_fp = exe.parent / "ffprobe.exe"
                        if cand_fp.is_file():
                            return str(exe), str(cand_fp)
    return ff or "ffmpeg", fp or "ffprobe"


def _run_realesrgan_2x_postpass(
    mp4_path: Path,
    status_path: Path,
    t0: float,
    *,
    frame_upscaler: Any = None,
) -> bool:
    """Upscale rendered 480p MP4 2x (-> 1664x960) via streaming FFmpeg pipes with lossless audio copy."""
    ffmpeg_bin, ffprobe_bin = _find_worker_ffmpeg()
    tmp_sr = mp4_path.with_suffix(".sr2x.mp4")
    dec = None
    enc = None
    try:
        probe_cmd = [
            ffprobe_bin, "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height,r_frame_rate,nb_frames",
            "-of", "json", str(mp4_path),
        ]
        pr = subprocess.run(probe_cmd, capture_output=True, check=True, timeout=30)
        pinfo = json.loads(pr.stdout.decode("utf-8", errors="replace"))
        streams = pinfo.get("streams") or []
        if not streams:
            return False
        s0 = streams[0]
        w = int(s0.get("width") or 0)
        h = int(s0.get("height") or 0)
        if w <= 0 or h <= 0:
            return False
        fps_str = str(s0.get("r_frame_rate") or "24/1")
        try:
            est_frames = int(s0.get("nb_frames") or 0)
        except ValueError:
            est_frames = 0

        upscale_fn = frame_upscaler if callable(frame_upscaler) else _build_spandrel_2x_upscaler(status_path, t0)
        out_w, out_h = w * 2, h * 2
        frame_bytes = w * h * 3

        dec = subprocess.Popen(
            [ffmpeg_bin, "-v", "error", "-i", str(mp4_path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        enc = subprocess.Popen(
            [
                ffmpeg_bin, "-y", "-v", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{out_w}x{out_h}", "-r", fps_str, "-i", "-",
                "-i", str(mp4_path),
                "-map", "0:v:0", "-map", "1:a?",
                "-c:v", "libx264", "-crf", "17", "-preset", "medium", "-pix_fmt", "yuv420p",
                "-c:a", "copy", "-movflags", "+faststart",
                str(tmp_sr),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        assert dec.stdout is not None and enc.stdin is not None
        idx = 0
        while True:
            raw = dec.stdout.read(frame_bytes)
            if not raw or len(raw) < frame_bytes:
                break
            up_raw = upscale_fn(raw, w, h)
            enc.stdin.write(up_raw)
            idx += 1
            if idx == 1 or idx % 15 == 0:
                pct = 96.5 + (2.8 * min(1.0, idx / max(1, est_frames or 124)))
                tot_txt = f"/{est_frames}" if est_frames > 0 else ""
                _atomic_write_json(
                    status_path,
                    {
                        "stage": "running",
                        "pid": os.getpid(),
                        "step_pct": round(min(99.3, pct), 1),
                        "message": f"✨ AI 2x 超分至 {out_w}x{out_h}：已处理第 {idx}{tot_txt} 帧...",
                        "elapsed_sec": round(time.time() - t0, 1),
                    },
                )
        enc.stdin.close()
        enc.stdin = None
        dec.stdout.close()
        dec.stdout = None
        dec_rc = dec.wait(timeout=60)
        enc_err = enc.stderr.read() if enc.stderr else b""
        if enc.stderr:
            enc.stderr.close()
            enc.stderr = None
        enc_rc = enc.wait(timeout=120)
        if dec_rc != 0 or enc_rc != 0 or idx == 0 or not tmp_sr.is_file() or tmp_sr.stat().st_size < 1024:
            _ = enc_err
            return False
        os.replace(tmp_sr, mp4_path)
        return True
    except Exception:
        return False
    finally:
        for p in (dec, enc):
            if p is not None:
                for stream_name in ("stdin", "stdout", "stderr"):
                    st = getattr(p, stream_name, None)
                    if st is not None:
                        try:
                            st.close()
                        except Exception:
                            pass
                try:
                    if p.poll() is None:
                        p.kill()
                        p.wait(timeout=5)
                except Exception:
                    pass
        try:
            if tmp_sr.exists():
                tmp_sr.unlink()
        except OSError:
            pass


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

    preset_key = str(spec.get("preset_key", "balanced"))
    compute_mode = str(spec.get("compute_mode") or "free")
    image_refs_list = list(spec.get("image_refs") or [])
    is_audition = bool(spec.get("is_audition", False))
    target_preset_key = str(spec.get("target_preset_key") or "")
    plan = resolve_runtime_plan(
        hw,
        preset_key,
        compute_mode=compute_mode,
        use_ref2va=bool(image_refs_list),
        is_audition=is_audition,
        target_preset_key=target_preset_key,
    )
    _ensure_wan2gp(hw, status_path, t0, plan=plan)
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
        preset_key=preset_key,
        num_frames=int(spec.get("num_frames", 124)),
        seed=int(spec.get("seed", 42)),
        soundscape=str(spec.get("soundscape", "")),
        image_start=str(spec.get("image_start", "")),
        image_refs=image_refs_list,
        audio_guide=str(spec.get("audio_guide", "")),
        compute_mode=compute_mode,
        hw=hw,
        is_audition=is_audition,
        target_preset_key=target_preset_key,
    )
    task_file = spec_path.parent / "wgp_task.json"
    _atomic_write_json(task_file, task)
    two_phase = int(task.get("guidance_phases", 1)) >= 2

    # Optional Google Drive checkpoint restore (non-fatal fallback to HuggingFace; skipped in checkpoint_only tier)
    init_pct = 9.0
    init_msg = f"已就绪 {hw.get('gpu_name')} · {plan.get('strategy_summary') or '准备加载模型'}..."
    if drive_auth and bool(drive_auth.get("allow_ckpt_cache", True)):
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
        str(int(plan.get("profile", hw.get("profile", 5)))),
        "--attention",
        str(plan.get("attention_mode") or hw.get("attention", "sdpa")),
        "--bf16" if hw.get("precision") == "bf16" else "--fp16",
        "--verbose",
        "1",
    ]
    preload_mb = int(plan.get("preload_mb", hw.get("preload_mb", 0)))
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
    if bool(plan.get("post_upscale_2x")) or (bool(spec.get("post_upscale_2x")) and not plan.get("spatial_upsampling")):
        _run_realesrgan_2x_postpass(output_path, status_path, t0)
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
        p_up.add_argument("--status", default="")
        u_args = p_up.parse_args()
        st_path = Path(u_args.status) if str(u_args.status or "").strip() else None

        def _write_up_status(payload: Dict[str, Any]) -> None:
            if st_path is not None:
                with contextlib.suppress(OSError):
                    _atomic_write_json(st_path, payload)

        try:
            auth_obj = _consume_drive_auth(Path(u_args.drive_auth))
            if not auth_obj:
                _write_up_status({"state": "error", "error": "missing drive auth"})
                print(json.dumps({"ok": False, "error": "missing drive auth"}))
                raise SystemExit(1)
            job_out_fid = ""
            if u_args.job_output and Path(u_args.job_output).is_file():
                _write_up_status({"state": "backing_up_mp4", "updated_at": time.time()})
                try:
                    job_out_fid = _drive_backup_job_output(auth_obj, Path(u_args.job_output))
                except Exception:
                    job_out_fid = ""
            if bool(auth_obj.get("allow_ckpt_cache", True)):
                res_up = _drive_upload_ckpts(auth_obj, Path(u_args.ckpts_dir), progress_cb=_write_up_status)
            else:
                res_up = {
                    "ok": True,
                    "uploaded": [],
                    "skipped": 0,
                    "bytes_uploaded": 0,
                    "avg_mbps": 0.0,
                    "storage_tier": "checkpoint_only",
                    "note": "轻量断点模式：跳过 14GB 模型权重上传以保护 15GB 免费邮箱配额",
                }
            if job_out_fid:
                res_up["job_output_file_id"] = job_out_fid
            _write_up_status({"state": "done", "result": res_up, "updated_at": time.time()})
            print(json.dumps(res_up, ensure_ascii=False))
            raise SystemExit(0)
        except SystemExit:
            raise
        except Exception as exc:
            _write_up_status({"state": "error", "error": str(exc), "updated_at": time.time()})
            print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
            raise SystemExit(1)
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
