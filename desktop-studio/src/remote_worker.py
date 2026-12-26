#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Headless Colab runner & shared H3 preset/prompt/hardware contracts for Colab MiniMax-H3 Studio.

This file is BOTH:
1. Imported locally by `job_manager.py` / `main.py` for presets, templates, hardware strategy & task building.
2. Uploaded verbatim to `/content/h3_bin/remote_worker.py` on Colab and executed detached via `subprocess.Popen`.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import importlib.util
import io
import json
import math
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
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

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

PRO_SPARSEGP_WHEEL_URL = (
    "https://github.com/deepbeepmeep/SparseGP/releases/download/v1.2.2/"
    "sparsegp-1.2.2-py3-none-any.whl"
)
PRO_SAGEGP_WHEEL_URL = (
    "https://github.com/deepbeepmeep/SageGP/releases/download/v1.0.6/"
    "sagegp-1.0.6%2Bcu130torch2.10.0andhigher-cp310-abi3-linux_x86_64.whl"
)

PRESET_MAP: Dict[str, Dict[str, Any]] = {
    "speed": {
        "key": "speed",
        "label": "极速草稿（480p · 4步 · 最快验证）",
        "free_t4_label": "极速验证（Free T4 · FL2VA-14B 4步 · 单模型锁定）",
        "l4_label": "极速草稿（L4 · 14B 4步 + Sol VAE/Attn · 极速省CU）",
        "a100_label": "极速草稿（A100 · 14B 4步 + Sol VAE/Attn · 全常驻秒出）",
        "a100_40g_label": "极速草稿（A100 40G · 14B 4步 + Sol VAE/Attn · 全常驻秒出）",
        "a100_80g_label": "极速草稿（A100/H100 80G · 14B 4步 + Sol VAE/Attn · 全常驻秒出）",
        "resolution": "832x480",
        "steps": 4,
        "guidance_phases": 1,
        "steps2": 0,
        "post_upscale_2x": False,
        "config": "distilled_4b,lightvae_int8,lower_ram",
        "t4_min_per_5s": 5.5,
        "l4_min_per_5s": 2.6,
        "a100_min_per_5s": 1.3,
        "free_t4_desc": "FL2VA-14B HyperFlow 4步 + 轻量 INT8 VAE + lower_ram（单模型锁死零换页 · CFG=1）",
        "l4_desc": "14B HyperFlow 4步 + Sol VAE (4x解码) + Sol-Attn（Profile 4 Dynamic 错峰防爆RAM · CFG=1）",
        "a100_desc": "14B HyperFlow 4步 + Sol VAE + Sol-Attn（Profile 1 全常驻零换页 · CFG=1）",
        "a100_40g_desc": "14B HyperFlow 4步 + Sol VAE + Sol-Attn（Profile 1 全常驻零换页 · CFG=1）",
        "a100_80g_desc": "14B HyperFlow 4步 + Sol VAE + Sol-Attn（Profile 1 全常驻零换页 · CFG=1）",
    },
    "balanced": {
        "key": "balanced",
        "label": "标准清晰（480p · 6步 · 均衡稳拍）",
        "free_t4_label": "均衡稳拍（Free T4 · FL2VA-14B 6步 · 单模型锁定）",
        "l4_label": "均衡主力（L4 · 14B 8步 + Sol VAE/Attn · 零新增下载）",
        "a100_label": "均衡主力（A100 · 14B 8步 + 32B Q4编码器 + Sol VAE）",
        "a100_40g_label": "均衡主力（A100 40G · 14B 8步 + 32B Q4 + Sol VAE · Profile 3）",
        "a100_80g_label": "均衡主力（A100/H100 80G · 14B 8步 + 32B Q4 + Sol VAE · 全常驻）",
        "resolution": "832x480",
        "steps": 6,
        "guidance_phases": 1,
        "steps2": 0,
        "post_upscale_2x": False,
        "config": "distilled_4b,int8_convrot,lower_ram",
        "t4_min_per_5s": 9.0,
        "l4_min_per_5s": 4.2,
        "a100_min_per_5s": 2.3,
        "free_t4_desc": "FL2VA-14B HyperFlow 6步 + INT8 ConvRot VAE + lower_ram（单模型锁死稳拍 · CFG=1）",
        "l4_desc": "14B HyperFlow 8步 + Sol VAE (4x解码) + Sol-Attn（Profile 4 Dynamic，RAM≥28G 可选切 32B Q4 编码器 · CFG=1）",
        "a100_desc": "14B HyperFlow 8步 + Qwen3-VL 32B Q4 编码器 + Sol VAE（40G Profile 3 / 80G Profile 1 全常驻 · CFG=1）",
        "a100_40g_desc": "14B HyperFlow 8步 + Qwen3-VL 32B Q4 编码器 + Sol VAE（Profile 3 Dynamic 防长窗爆显存 · CFG=1）",
        "a100_80g_desc": "14B HyperFlow 8步 + Qwen3-VL 32B Q4 编码器 + Sol VAE（Profile 1 全常驻 · CFG=1）",
    },
    "director_cut": {
        "key": "director_cut",
        "label": "导演正反打（480p · FL2VA-14B 6步 · 切机位轻量首帧锚定防双人舞）",
        "free_t4_label": "导演正反打（Free T4 · FL2VA-14B 6步 · 切机位防双人舞）",
        "l4_label": "导演正反打（L4 · FL2VA-14B 6步 + Sol VAE · 切机位硬切）",
        "a100_label": "导演正反打（A100 · FL2VA-14B 6步 + 32B Q4 · 切机位硬切）",
        "a100_40g_label": "导演正反打（A100 40G · FL2VA-14B 6步 + 32B Q4 · Profile 3）",
        "a100_80g_label": "导演正反打（A100/H100 80G · FL2VA-14B 6步 + 32B Q4 · 全常驻）",
        "resolution": "832x480",
        "steps": 6,
        "guidance_phases": 1,
        "steps2": 0,
        "post_upscale_2x": False,
        "director_cut_mode": True,
        "config": "distilled_4b,int8_convrot,lower_ram",
        "t4_min_per_5s": 9.0,
        "l4_min_per_5s": 3.6,
        "a100_min_per_5s": 2.0,
        "free_t4_desc": "FL2VA-14B HyperFlow 6步 + 单模型锁死不切 Ref2VA + 仅切机位点轻量首帧锚定防双人舞（CFG=1）",
        "l4_desc": "FL2VA-14B HyperFlow 6步 + Sol VAE + 切机位硬切不切 Ref2VA（Profile 4 Dynamic · CFG=1）",
        "a100_desc": "FL2VA-14B HyperFlow 6步 + Qwen3-VL 32B Q4 + Sol VAE + 切机位硬切（40G Profile 3 / 80G Profile 1 · CFG=1）",
        "a100_40g_desc": "FL2VA-14B HyperFlow 6步 + Qwen3-VL 32B Q4 + Sol VAE + 切机位硬切（Profile 3 · CFG=1）",
        "a100_80g_desc": "FL2VA-14B HyperFlow 6步 + Qwen3-VL 32B Q4 + Sol VAE + 切机位硬切（Profile 1 全常驻 · CFG=1）",
    },
    "quality_480p": {
        "key": "quality_480p",
        "label": "高清快出（推荐 · 480p 8步 + AI 2x超分至960p）",
        "free_t4_label": "高清快出（Free T4 · FL2VA-14B 8步 + AI 2x超分至960p）",
        "l4_label": "高清甜点（L4 推荐 · 14B 8步 + 原生 X2 VAE 直出 960p）",
        "a100_label": "高清甜点（A100 推荐 · 20B PDD 8步 + 32B Q4 + 原生 X2 VAE 直出 960p）",
        "a100_40g_label": "高清甜点（A100 40G 推荐 · 20B PDD 8步 + 32B Q4 + 原生 X2 INT8 VAE 直出 960p）",
        "a100_80g_label": "高清甜点（A100/H100 80G 推荐 · 20B PDD 8步 + 32B Q4 + 原生 X2 BF16 VAE 直出 960p）",
        "resolution": "832x480",
        "steps": 8,
        "guidance_phases": 1,
        "steps2": 0,
        "post_upscale_2x": True,
        "config": "distilled_4b,int8_convrot,lower_ram",
        "t4_min_per_5s": 12.5,
        "l4_min_per_5s": 5.5,
        "a100_min_per_5s": 3.5,
        "free_t4_desc": "FL2VA-14B HyperFlow 8步 + INT8 ConvRot VAE + 后置 AI 2x 超分至 960p（单模型锁定 · CFG=1）",
        "l4_desc": "14B HyperFlow 8步 + 原生 X2-Detail INT8 VAE 直出 1664×960（仅+2.6GB缓存，淘汰外挂超分 · Profile 4 Dynamic · CFG=1）",
        "a100_desc": "20B Pruned PDD 8步 + 32B Q4 编码器 + 原生 X2-Detail VAE 直出 1664×960（40G Profile 3 / 80G Profile 1 + BF16 X2 · CFG=1）",
        "a100_40g_desc": "20B Pruned PDD 8步 + 32B Q4 编码器 + 原生 X2-Detail INT8 VAE 直出 1664×960（Profile 3 Dynamic · CFG=1）",
        "a100_80g_desc": "20B Pruned PDD 8步 + 32B Q4 编码器 + 原生 X2-Detail BF16 VAE 直出 1664×960（Profile 1 全常驻 · CFG=1）",
    },
    "quality": {
        "key": "quality",
        "label": "原生 720p 电影级（Free T4 6+2步防超时 / Pro 6+3步）",
        "free_t4_label": "原生 720p 电影级（Free T4 · FL2VA-14B 6+2步防超时）",
        "l4_label": "电影极致（L4 · 14B 720p 两阶段 6+3步 + 32B Q4 + Sol VAE）",
        "a100_label": "电影极致（A100 · 20B 720p 两阶段 Regenerate 2K 8+3步 + 32B Q4）",
        "a100_40g_label": "电影极致（A100 40G · 20B 720p 两阶段 Regenerate 2K 8+3步 + 32B Q4 · Profile 3）",
        "a100_80g_label": "电影终稿（A100/H100 80G · 20B 原生非蒸馏 18步 res_multistep + BF16 VAE）",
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
        "free_t4_desc": "FL2VA-14B 1280×720 两阶段 6+2步 + INT8 ConvRot VAE + lower_ram（单模型锁定防超时 · CFG=1）",
        "l4_desc": "14B HyperFlow 1280×720 两阶段 6+3步 + 32B Q4 错峰卸载 + Sol VAE (4x解码) + 纯 SDPA 保真（Profile 4 Dynamic · CFG=1）",
        "a100_desc": "20B Pruned 1280×720（40G 两阶段 Regenerate 2K IC 8+3步 Sol VAE / 80G 非蒸馏无 LoRA 18步 res_multistep + 完整 BF16 VAE · 纯 SDPA · CFG=1）",
        "a100_40g_desc": "20B Pruned 1280×720 两阶段 Regenerate 2K IC (8+3步) + 32B Q4 + Sol VAE + 纯 SDPA（Profile 3 Dynamic · CFG=1）",
        "a100_80g_desc": "20B Pruned 1280×720 原生非蒸馏无 LoRA 18步 res_multistep + 32B Q4 + 完整 BF16 VAE + 纯 SDPA（Profile 1 全常驻 · CFG=1）",
    },
}

DURATION_MAP: Dict[str, Dict[str, int]] = {
    "5": {"seconds": 5, "acts": 1, "frames_per_act": 124},
    "15": {"seconds": 15, "acts": 1, "frames_per_act": 360},
    "30": {"seconds": 30, "acts": 2, "frames_per_act": 360},
    "60": {"seconds": 60, "acts": 4, "frames_per_act": 360},
}

PACING_MODES: Dict[str, Dict[str, Any]] = {
    "narrative": {
        "key": "narrative",
        "label": "电影叙事（15s/幕 · PW 4拍递进）",
        "desc": "60s=4幕×15s(16拍) / 30s=2幕×15s(8拍)，长镜头连贯叙事",
        "plans": {
            "5": {"acts": 1, "frames_per_act": 124, "beats_per_act": 1},
            "15": {"acts": 1, "frames_per_act": 360, "beats_per_act": 4},
            "30": {"acts": 2, "frames_per_act": 360, "beats_per_act": 4},
            "60": {"acts": 4, "frames_per_act": 360, "beats_per_act": 4},
        },
    },
    "film_6": {
        "key": "film_6",
        "label": "高密电影分镜（10s/镜 · PW 2拍）",
        "desc": "60s=6镜×10s(12拍) / 30s=3镜×10s(6拍)，信息密度更高",
        "plans": {
            "5": {"acts": 1, "frames_per_act": 124, "beats_per_act": 1},
            "15": {"acts": 1, "frames_per_act": 360, "beats_per_act": 4},
            "30": {"acts": 3, "frames_per_act": 240, "beats_per_act": 2},
            "60": {"acts": 6, "frames_per_act": 240, "beats_per_act": 2},
        },
    },
    "fast_cut": {
        "key": "fast_cut",
        "label": "MV 快切（5s/镜 · FG 独立动作）",
        "desc": "60s=12镜×5s / 30s=6镜×5s，每5秒独立单窗零动作重复",
        "plans": {
            "5": {"acts": 1, "frames_per_act": 124, "beats_per_act": 1},
            "15": {"acts": 3, "frames_per_act": 124, "beats_per_act": 1},
            "30": {"acts": 6, "frames_per_act": 124, "beats_per_act": 1},
            "60": {"acts": 12, "frames_per_act": 124, "beats_per_act": 1},
        },
    },
}

DIRECTOR_MODELS: Dict[str, Dict[str, Any]] = {
    "qwen3_4b_abliterated": {
        "key": "qwen3_4b_abliterated",
        "label": "Qwen3-4B-Instruct-2507 无审查版（默认 · 4B CPU）",
        "repo": "mradermacher/Qwen3-4B-Instruct-2507-abliterated-GGUF",
        "filename": "Qwen3-4B-Instruct-2507-abliterated.Q4_K_M.gguf",
        "hf_url": "https://huggingface.co/mradermacher/Qwen3-4B-Instruct-2507-abliterated-GGUF/resolve/main/Qwen3-4B-Instruct-2507-abliterated.Q4_K_M.gguf",
        "default": True,
    },
    "qwen25_3b_abliterated": {
        "key": "qwen25_3b_abliterated",
        "label": "Josiefied-Qwen2.5-3B 无审查极速版",
        "repo": "mradermacher/Josiefied-Qwen2.5-3B-Instruct-abliterated-v1-i1-GGUF",
        "filename": "Josiefied-Qwen2.5-3B-Instruct-abliterated-v1.i1-Q4_K_M.gguf",
        "hf_url": "https://huggingface.co/mradermacher/Josiefied-Qwen2.5-3B-Instruct-abliterated-v1-i1-GGUF/resolve/main/Josiefied-Qwen2.5-3B-Instruct-abliterated-v1.i1-Q4_K_M.gguf",
        "default": False,
    },
}

VISION_DIRECTOR_MODELS: Dict[str, Dict[str, Any]] = {
    "cpu_3b": {
        "key": "qwen25_vl_3b",
        "backend": "cpu_3b",
        "label": "Qwen2.5-VL-3B-Instruct 视觉导演（0-CCU CPU）",
        "short_label": "CPU 3B",
        "handler_type": "qwen25_vl",
        "repo": "ggml-org/Qwen2.5-VL-3B-Instruct-GGUF",
        "filename": "Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf",
        "hf_url": "https://huggingface.co/ggml-org/Qwen2.5-VL-3B-Instruct-GGUF/resolve/main/Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf",
        "mmproj_filename": "mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf",
        "mmproj_hf_url": "https://huggingface.co/ggml-org/Qwen2.5-VL-3B-Instruct-GGUF/resolve/main/mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf",
        "use_gpu": False,
    },
    "gpu_t4_7b": {
        "key": "qwen25_vl_7b",
        "backend": "gpu_t4_7b",
        "engine": "gguf",
        "label": "Qwen2.5-VL-7B-Instruct 视觉导演（Free T4 精准 · 0 Pro CCU）",
        "short_label": "Free T4 7B",
        "handler_type": "qwen25_vl",
        "repo": "ggml-org/Qwen2.5-VL-7B-Instruct-GGUF",
        "filename": "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf",
        "hf_url": "https://huggingface.co/ggml-org/Qwen2.5-VL-7B-Instruct-GGUF/resolve/main/Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf",
        "mmproj_filename": "mmproj-Qwen2.5-VL-7B-Instruct-Q8_0.gguf",
        "mmproj_hf_url": "https://huggingface.co/ggml-org/Qwen2.5-VL-7B-Instruct-GGUF/resolve/main/mmproj-Qwen2.5-VL-7B-Instruct-Q8_0.gguf",
        "use_gpu": True,
    },
    "gpu_t4_qwen3_8b": {
        "key": "qwen3_vl_8b",
        "backend": "gpu_t4_qwen3_8b",
        "engine": "transformers_4bit",
        "label": "Qwen3-VL-8B-Instruct 视觉导演（Free T4 4-bit · 新代强理解）",
        "short_label": "Free T4 Qwen3-VL 8B",
        "hf_repo_id": "Qwen/Qwen3-VL-8B-Instruct",
        "repo": "Qwen/Qwen3-VL-8B-Instruct",
        "arch_family": "qwen3_vl",
        "max_pixels": 602112,
        "thinking_mode": False,
        "use_gpu": True,
    },
    "gpu_t4_qwen3_8b_thinking": {
        "key": "qwen3_vl_8b_thinking",
        "backend": "gpu_t4_qwen3_8b_thinking",
        "engine": "transformers_4bit",
        "label": "Qwen3-VL-8B-Thinking 视觉导演（Free T4 4-bit · 深度推理）",
        "short_label": "Free T4 Qwen3-VL Thinking",
        "hf_repo_id": "Qwen/Qwen3-VL-8B-Thinking",
        "repo": "Qwen/Qwen3-VL-8B-Thinking",
        "arch_family": "qwen3_vl",
        "max_pixels": 602112,
        "thinking_mode": True,
        "use_gpu": True,
    },
    "gpu_t4_minicpm_v45": {
        "key": "minicpm_v_4_5",
        "backend": "gpu_t4_minicpm_v45",
        "engine": "transformers_4bit",
        "label": "MiniCPM-V 4.5 视觉导演（Free T4 4-bit · 高分多图）",
        "short_label": "Free T4 MiniCPM-V 4.5",
        "hf_repo_id": "openbmb/MiniCPM-V-4_5",
        "repo": "openbmb/MiniCPM-V-4_5",
        "arch_family": "minicpm_v",
        "max_pixels": 602112,
        "thinking_mode": False,
        "use_gpu": True,
    },
}

VISION_DIRECTOR_MODEL: Dict[str, Any] = VISION_DIRECTOR_MODELS["cpu_3b"]

VISION_HANDLER_MAP: Dict[str, str] = {
    "qwen25_vl": "Qwen25VLChatHandler",
    "qwen3_vl": "Qwen3VLChatHandler",
    "llava15": "Llava15ChatHandler",
    "llava16": "Llava16ChatHandler",
    "minicpm_v": "MiniCPMv26ChatHandler",
}

TEMPLATES: Dict[str, Dict[str, Any]] = {
    "dance": {
        "name": "舞台热舞（动漫风 · 多拍分镜）",
        "scene_lock": (
            "现代动漫赛璐璐风格，平视中景全身镜头。橙色双马尾、黑色发卡、红色战斗服少女"
            "站在金属桁架与暖色聚光灯舞台中央，单人独舞，干净空舞台，画面锐利清晰。"
        ),
        "acts": [
            "[0-4s] 她在舞台中央由静止起手，右脚轻点地面起拍，双手从身侧抬至胸前交叉 || "
            "[4-8s] 双膝微蹲随鼓点向左侧滑步，肩部俐落律动，橙色双马尾随节奏甩起 || "
            "[8-12s] 镜头略微推近至中近景，她右手高举划过头顶，左手叉腰展现自信眨眼笑容 || "
            "[12-15s] 镜头微拉回全身，她顺势向右跨步稳住重心，双臂展开带动发丝与衣摆自然律动",
            "[0-4s] 承接展开姿态，她左脚前踏切入快节奏跨步，双臂交替前后挥摆带动衣角 || "
            "[4-8s] 她以脚尖为轴完成半圈转身回眸，发梢在暖色追光下划出清晰弧线 || "
            "[8-12s] 镜头跟移至微仰拍，她连续两次高抬膝跳跃击掌，舞台地面倒影同步跃动 || "
            "[12-15s] 稳稳落地微屈膝缓冲，右手指向镜头前方向观众抛出一记利落手势",
            "[0-4s] 她收手回到胸前随重低音做慢动作波浪律动，身体重心从左脚缓缓移向右脚 || "
            "[4-8s] 节奏突然加快，她双手交替在身前画八字切拍，脚步敏捷交叉横移 || "
            "[8-12s] 切入中近景特写，她侧头微笑向镜头热情挥手互动，聚光灯在她发卡上闪亮 || "
            "[12-15s] 镜头缓拉，她收回手臂微弯腰蓄力，为最终大旋转高潮做好起势准备",
            "[0-4s] 她猛然蹬地发力，在舞台中央展开一记干净利落的高速 360 度旋转 || "
            "[4-8s] 旋转收尾时双臂斜向上大幅度张开，橙色双马尾与裙摆在空中飘散 || "
            "[8-12s] 镜头推进捕捉她灿烂自信的谢幕特写表情，右手轻抚胸口微微喘息微笑 || "
            "[12-15s] 镜头持续缓拉至完整舞台中景，她高举双臂随聚光灯扫光轻轻摆动致意",
        ],
        "soundscape": "Energetic upbeat electronic dance beat, crisp rhythmic footsteps on stage floor.",
    },
    "cafe": {
        "name": "治愈日常短剧（多拍分镜）",
        "scene_lock": (
            "温暖电影感动漫风格，自然窗光中景镜头。身穿米白色针织毛衣的年轻女孩"
            "坐在阳光洒入的木质咖啡馆窗边，桌上放着陶瓷咖啡杯、笔记本与小绿植。"
        ),
        "acts": [
            "[0-4s] 午后金色阳光斜照木桌，她双手轻触陶瓷杯壁感受温度，缓缓将咖啡端至唇边 || "
            "[4-8s] 她轻抿一口温热咖啡，睫毛微垂露出满足神情，杯口升起细腻白色热气 || "
            "[8-12s] 镜头轻推至侧脸近景，她转头望向窗外街道，眼眸映出暖色日光的温柔笑意 || "
            "[12-15s] 她稳稳将咖啡杯放回杯垫，指尖轻敲杯耳，镜头缓拉恢复舒缓窗边构图",
            "[0-4s] 她伸手翻开桌面的米黄色纸质笔记本，纸页在微风中轻响并摊平在阳光下 || "
            "[4-8s] 右手拧开复古钢笔帽，笔尖落纸流畅写下几行字迹，左手轻压书页边缘 || "
            "[8-12s] 镜头微移特写手部与侧颜，微风吹动窗边半透明纱帘轻轻拂过她的肩头 || "
            "[12-15s] 她停笔思索片刻，将钢笔轻轻夹在书页间，抬头望向远处露出灵光一闪的浅笑",
            "[0-4s] 窗外一片金色银杏叶旋转飘落贴近玻璃，吸引她的视线顺势向右上方追随 || "
            "[4-8s] 她双手托腮手肘轻撑木桌，专注欣赏窗外随风起舞的落叶与斑驳树影 || "
            "[8-12s] 阳光角度微微移动，暖色光斑滑过她的毛衣袖口，她指尖随节拍轻点桌面 || "
            "[12-15s] 她舒展双肩轻吐一口气，收回视线重新落回面前的笔记本与绿植盆栽",
            "[0-4s] 她轻柔合上笔记本并理齐边角，将钢笔整齐摆放在封皮一侧 || "
            "[4-8s] 双手重新捧起尚有余温的陶瓷咖啡杯，身体微微前倾转向镜头方向 || "
            "[8-12s] 镜头缓推至温暖近景，她对着镜头轻轻点头致意，眼角弯起治愈微笑 || "
            "[12-15s] 镜头缓拉伴随窗边纱帘轻扬，咖啡热气与午后暖光在她微笑的侧颜上持续流动",
        ],
        "soundscape": "Soft cozy cafe ambience, gentle acoustic guitar, faint clink of ceramic cup and soft breeze.",
    },
    "scifi": {
        "name": "科幻电影空镜（多拍分镜）",
        "scene_lock": (
            "写实 35mm 科幻电影风格，宽银幕电影质感。一座被细雨打湿的未来玻璃天桥，"
            "远方是暮色薄雾与霓虹倒影交织的赛博朋克巨型都市天际线。"
        ),
        "acts": [
            "[0-4s] 摄影机低角度掠过被细雨打湿的玻璃天桥表面，雨滴溅起细密水纹与冷蓝反光 || "
            "[4-8s] 镜头平稳前推，两侧金属扶手上的导引灯带由近及远依次亮起暖橙色光芒 || "
            "[8-12s] 远方摩天楼群的巨型全息广告在暮色薄雾中逐层显现，霓虹色彩铺满雨幕 || "
            "[12-15s] 镜头略微抬升，展示整条悬浮玻璃天桥延伸向雾气深处的宏伟纵深构图",
            "[0-4s] 画面左侧云雾中亮起两道锐利白光，一架流线型低空悬浮穿梭机破雾驶入 || "
            "[4-8s] 镜头顺势微微右摇跟随，穿梭机从玻璃廊桥外侧近距离滑过，带起细雨气流 || "
            "[8-12s] 后续两架编队穿梭机一高一低错落掠过，赤红尾灯在雨夜空气中拉出柔和光轨 || "
            "[12-15s] 穿梭机群远去汇入高层立交光流，镜头稳住回望空旷静谧的雨中廊桥",
            "[0-4s] 远方厚重云层裂开一道缝隙，冷蓝与暖橙交织的暮色光束斜斜穿透城市上空 || "
            "[4-8s] 镜头缓缓向上仰移，巨型能源塔顶端的脉冲信标发出规律的青白色光环 || "
            "[8-12s] 城市中层立体空中航道灯火渐次点亮，无数微光车流如星河在楼宇间穿梭 || "
            "[12-15s] 细雨渐缓，玻璃天桥地面完整倒映出上下对称的赛博朋克璀璨夜景",
            "[0-4s] 镜头沿天桥中轴继续平稳推进，前方开阔的环形玻璃观景平台逐渐清晰 || "
            "[4-8s] 抵达观景台边缘，摄影机略微放缓速度并向左做大弧度缓摇环视天际线 || "
            "[8-12s] 霓虹倒影与薄雾光柱在雨夜玻璃栏杆上交错折射，展现宏大静谧的未来尺度 || "
            "[12-15s] 镜头持续缓移掠过宽阔天际线全景，雨幕微光与远方航道灯火流动闪烁",
        ],
        "soundscape": "Atmospheric sci-fi city hum, soft rainfall on glass, distant smooth hovercraft whoosh.",
    },
    "drama_rain": {
        "name": "🎬 雨夜重逢反转（短剧示范 · 强烈推荐）",
        "scene_lock": (
            "电影级写实 35mm 都市短剧质感，16:9 宽银幕。雨夜微暗的旧火车站月台，湿润地砖倒映暖黄复古站灯与冷蓝霓虹。"
            "女主角为黑色齐肩短发、身穿驼色长风衣与米白围巾的年轻女性，手提一只复古棕色皮箱，神情克制而警惕。"
        ),
        "acts": [
            "[0-4s] 中远景跟拍，她撑着透明雨伞快步走过空旷月台，突然脚步顿住，眼神惊愕望向画面右侧 || "
            "[4-8s] 镜头缓推至胸上近景，站台列车进站强光扫过她微颤的睫毛，她握紧伞柄指节发白 || "
            "[8-12s] 越肩特写切向她微微松开的左手，一枚刻字银色怀表从风衣口袋滑落掌心 || "
            "[12-15s] 她深吸一口气合拢手掌收起怀表，抬起下巴迎着雨幕向前迈出坚定步伐继续推进",
            "[0-4s] 承接迈步姿态，中景侧拍她收起雨伞甩落水珠，走进站台廊檐暖黄灯光下环顾四周 || "
            "[4-8s] 镜头略微右移，远端柱影后出现一只递来牛皮纸信封的手，她压低重心侧步迎向前方 || "
            "[8-12s] 推至面部情绪特写，她接过信封迅速拆开扫视信纸，眉峰骤然舒展并露出意味深长的浅笑 || "
            "[12-15s] 镜头持续拉远至雨夜月台全景，她转身把信封收入风衣内袋，迎着发车铃声大步走向亮灯车厢",
            "[0-4s] 车厢连接处暖色顶灯摇晃，她扶住金属扶手稳住身形，目光敏锐扫过空荡过道 || "
            "[4-8s] 镜头低角度推进，她轻推玻璃门走进安静车厢，窗外雨痕在玻璃上划出流动光斑 || "
            "[8-12s] 特写她落座靠窗位置，将怀表平放小桌板并轻轻按开表盖露出微光 || "
            "[12-15s] 她抬眸望向车窗倒影露出一丝释然微笑，列车缓缓提速窗外灯火飞速掠过",
            "[0-4s] 窗外都市天际线霓虹渐亮，她手指轻叩桌面随铁轨节奏思考下一步计划 || "
            "[4-8s] 镜头缓推至半身侧影，她取出钢笔在信纸背面写下一行短句后折成方角 || "
            "[8-12s] 近景特写她收好钢笔与怀表，眼神沉着笃定直视车窗前方远景 || "
            "[12-15s] 镜头持续拉出车窗外俯拍，暖色车窗与列车灯带沿雨夜铁轨加速驶向高楼霓虹",
        ],
        "soundscape": "Cinematic rainy night train station ambience, crisp footsteps on wet stone, distant approaching train rumble, subtle suspenseful cello swell.",
    },
    "drama_chase": {
        "name": "⚡ 赛博天台追逐（短剧示范 · 高燃动作）",
        "scene_lock": (
            "现代赛璐璐高燃动漫电影质感，16:9 宽银幕。暴雨霓虹的赛博都市高楼天台，青蓝与洋红全息广告映照湿滑混凝土。"
            "主角为银白短发、身穿黑红机能短夹克与战术护腕的少女，腰侧佩带发蓝光的数据密钥。"
        ),
        "acts": [
            "[0-4s] 低角度广角仰拍，少女在暴雨天台边缘疾跑急刹，鞋底溅起大片霓虹水花 || "
            "[4-8s] 镜头高速环绕至正面中景，她回眸紧盯身后亮起红光的追击探照灯，右手摸向腰侧密钥 || "
            "[8-12s] 特写她利落拔出泛起电弧蓝光的密钥芯片插入护腕终端，全息倒计时瞬间点亮 || "
            "[12-15s] 她双膝微曲压低重心向前蹬地冲刺，衣摆与雨水在霓虹光中剧烈飞扬",
            "[0-4s] 承接冲刺姿态，侧面跟拍她贴地高速翻越低矮金属管道，沿着雨夜检修栈道全速疾奔 || "
            "[4-8s] 镜头高速平移紧跟，霓虹广告牌光流在身后拉出速度线，夹克下摆在狂风中猎猎飞扬 || "
            "[8-12s] 她贴地侧滑闪过探照灯扫射，单手撑地借力起身顺势冲向铁门入口 || "
            "[12-15s] 镜头推至自信特写，她边走边扬起终端显示传输完成绿光，对着远方追光露出一记挑衅微笑",
            "[0-4s] 远端天台探照灯扫空，她收起终端快步走向金属楼梯井入口 || "
            "[4-8s] 镜头俯拍她推开铁门闪身步入暖橙色应急灯走廊，门在身后干脆合拢 || "
            "[8-12s] 侧颜近景她靠墙轻喘平复呼吸，指尖轻弹掉刘海上的雨珠 || "
            "[12-15s] 她拉高夹克立领转身大步迈向走廊深处，背影在暖橙灯光下持续向前推进",
            "[0-4s] 镜头切至高空俯瞰雨夜都市，霓虹全息屏逐一闪烁切换成青蓝色信号波 || "
            "[4-8s] 她重新出现在另一座高塔观景台，迎风沿栏杆迈步俯瞰灯火通明的城市 || "
            "[8-12s] 镜头缓推至逆光侧脸特写，雨水渐散，黎明第一缕淡金微光刺破云层 || "
            "[12-15s] 镜头持续拉远并缓缓环绕，展现少女飞扬发丝与苏醒都市的流动光影",
        ],
        "soundscape": "Intense cyberpunk rainstorm on rooftop, punchy electronic synth bass, crisp tactical footsteps splashing water, energetic swoosh and chime.",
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


def _decode_bytes(raw: Any) -> str:
    if isinstance(raw, str):
        return raw
    if not raw:
        return ""
    for enc in ("utf-8", "gbk", "cp936", "latin1"):
        try:
            return bytes(raw).decode(enc)
        except UnicodeDecodeError:
            continue
    return bytes(raw).decode("utf-8", errors="replace")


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
            timeout=10,
        )
        stdout_s = _decode_bytes(res.stdout)
        if res.returncode == 0 and stdout_s.strip():
            parts = [p.strip() for p in stdout_s.strip().splitlines()[0].split(",")]
            gpu_name = parts[0]
            if len(parts) >= 2:
                vram_mb = int(float(parts[1]))
            if len(parts) >= 3 and "." in parts[2]:
                sm_major = int(parts[2].split(".")[0])
    except Exception:
        pass
    return resolve_hardware_profile(gpu_name, vram_mb, ram_gb, sm_major=sm_major, has_tpu=has_tpu)


FIRST_BLOCK_CACHE_VALID_THRESHOLDS: Tuple[float, ...] = (0.06, 0.08, 0.10, 0.12, 0.14)
SKIP_STEPS_CACHE_TYPES: Tuple[str, ...] = ("first_block", "mag", "tea", "spectrum")
H3_REF_COMPRESSION_MODES: Tuple[str, ...] = ("off", "on", "strong")


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        return int(val) if val not in (None, "") else default
    except (TypeError, ValueError):
        return default


def _coerce_bool(val: Any, default: Optional[bool] = False) -> Optional[bool]:
    """Safely coerce JSON/form/env boolean values without treating 'false' as True."""
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    s = str(val).strip().lower()
    if s in {"1", "true", "yes", "on"}:
        return True
    if s in {"0", "false", "no", "off", ""}:
        return False
    return default


def _detect_wan2gp_capabilities(wan2gp_dir: Optional[Path] = None) -> Dict[str, bool]:
    """Inspect cloned Wan2GP source/presets to verify optional SOTA feature support."""
    root = Path(wan2gp_dir) if wan2gp_dir is not None else WAN2GP_DIR
    caps: Dict[str, bool] = {
        "first_block_cache": False,
        "mag_cache": False,
        "tea_cache": False,
        "spectrum_cache": False,
        "dwd": False,
        "lightvae": False,
        "pdd_2step": False,
    }
    try:
        wgp_py = root / "wgp.py"
        if wgp_py.is_file():
            with open(wgp_py, "r", encoding="utf-8-sig", errors="replace") as fh:
                src = fh.read(512 * 1024).lower()
            caps["first_block_cache"] = "first_block_cache" in src or '"first_block"' in src
            caps["mag_cache"] = "mag_cache" in src or '"mag"' in src
            caps["tea_cache"] = "tea_cache" in src or '"tea"' in src
            caps["spectrum_cache"] = "spectrum_cache" in src or '"spectrum"' in src
        defaults_dir = root / "defaults"
        if defaults_dir.is_dir():
            names = " ".join(p.name.lower() for p in defaults_dir.iterdir() if p.is_file())
            caps["dwd"] = "dwd" in names
            caps["lightvae"] = "lightvae" in names
            caps["pdd_2step"] = ("2step" in names and "pdd" in names) or "pdd_2" in names
    except Exception:
        pass
    return caps

_CN_PIC_TAG_RE = re.compile(r"[<＜]\s*(?:图片|图像|图)\s*0*(\d+)\s*[>＞]")
_CN_VID_TAG_RE = re.compile(r"[<＜]\s*视频\s*0*(\d+)\s*[>＞]")
_CN_AUD_TAG_RE = re.compile(r"[<＜]\s*音频\s*0*(\d+)\s*[>＞]")


def normalize_h3_ref_tags(text: str) -> Tuple[str, int]:
    """Convert Chinese reference tags (<图片1>/<图1>/<视频1>/<音频1>, full/half brackets) to H3 English tags."""
    out = str(text or "")
    out, n1 = _CN_PIC_TAG_RE.subn(r"<Picture \1>", out)
    out, n2 = _CN_VID_TAG_RE.subn(r"<Video \1>", out)
    out, n3 = _CN_AUD_TAG_RE.subn(r"<Audio \1>", out)
    return out, n1 + n2 + n3


def align_h3_frames(frame_count: int, *, rounding: str = "ceil", min_frames: int = 5) -> int:
    """Align pixel frame count to MiniMax-H3 VAE grid 17k+5 (matching Wan2GP frame_scheduler.py)."""
    n = max(int(min_frames), int(frame_count))
    mode = str(rounding or "ceil").strip().lower()
    if mode == "floor":
        lower = ((n - 5) // 17) * 17 + 5
        return lower if lower >= min_frames else int(math.ceil(max(0, min_frames - 5) / 17.0) * 17 + 5)
    if mode == "nearest":
        lower = ((n - 5) // 17) * 17 + 5
        upper = int(math.ceil(max(0, n - 5) / 17.0) * 17 + 5)
        if lower < min_frames:
            return upper
        return lower if (n - lower) <= (upper - n) else upper
    return int(math.ceil(max(0, n - 5) / 17.0) * 17 + 5)


def align_h3_overlap(overlap: int) -> int:
    """Align sliding-window overlap to MiniMax-H3 17k+1 pattern (0, 1, 18, 35, ...)."""
    n = int(overlap)
    if n <= 0:
        return 0
    return max(1, ((n - 1 + 8) // 17) * 17 + 1)


def guard_prompt_text(text: str) -> Tuple[str, bool]:
    normalized, _ = normalize_h3_ref_tags(text or "")
    low = normalized.lower()
    hit = any(tok in low for tok in HALLUCINATION_TRIGGERS)
    cleaned = normalized.strip()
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
    use_32b_te: bool = False,
    lock_single_model: Optional[bool] = None,
    sage2_available: bool = False,
    sparsegp_t4_available: bool = False,
) -> Dict[str, Any]:
    """Jointly resolve optimal Wan2GP model, VAE, attention & mmgp profile for the actual GPU tier.

    Enforces guidance_scale=1 across all tiers (no 33B models), locks Free T4 to single-model
    FL2VA-14B by default (`lock_single_model=True`), supports `director_cut`, L4 optional 32B Q4 TE,
    A100 40GB Profile 3 safety on `balanced`, and A100/H100 80GB non-distilled 18-step cinema `quality`.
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
    is_director_cut = p_key == "director_cut"
    if is_l4_pro:
        if triton_available is None:
            triton_ok = importlib.util.find_spec("triton") is not None
        else:
            triton_ok = bool(triton_available)
        sm_major = _safe_int(hw_d.get("sm_major"), 8) or 8
        can_sol = triton_ok and sm_major >= 8
        ram_gb = float(hw_d.get("ram_gb") or 53.0)
        locked_l4 = True if is_director_cut else (bool(lock_single_model) if lock_single_model is not None else False)
        eff_ref2va_l4 = bool(use_ref2va) and (not locked_l4)
        mtype_14b = "minimax_h3_ref2va_hyperflow" if eff_ref2va_l4 else "minimax_h3_fl2va_hyperflow"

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
                "lock_single_model": locked_l4,
                "director_cut_mode": False,
                "strategy_summary": f"L4 24GB 极速档（14B HyperFlow 4步 + Sol VAE + {'Sol-Attn' if can_sol else 'SDPA'} · Profile 4 Dynamic）",
            }

        if p_key == "balanced":
            bal_32b = bool(use_32b_te) and ram_gb >= 28.0
            bal_cfg = "gguf_q4_k_m,sol_int8" if bal_32b else "distilled_4b,sol_int8"
            bal_te_tag = " + 32B Q4 编码器" if bal_32b else ""
            bal_tail = "Profile 4 Dynamic" if bal_32b else "Profile 4 Dynamic 零新增下载"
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
                "config": bal_cfg,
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
                "lock_single_model": locked_l4,
                "director_cut_mode": False,
                "strategy_summary": f"L4 24GB 均衡档（14B HyperFlow 8步{bal_te_tag} + Sol VAE + {'Sol-Attn' if can_sol else 'SDPA'} · {bal_tail}）",
            }

        if p_key == "director_cut":
            return {
                "a100_optimized": False,
                "l4_optimized": True,
                "device_tier": tier,
                "backbone_family": "14b",
                "model_type": "minimax_h3_fl2va_hyperflow",
                "resolution": "832x480",
                "steps": 6,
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
                "lock_single_model": True,
                "director_cut_mode": True,
                "strategy_summary": f"L4 24GB 导演正反打档（FL2VA-14B 6步 + Sol VAE + {'Sol-Attn' if can_sol else 'SDPA'} · 单模型锁死不切 Ref2VA · Profile 4 Dynamic）",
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
                "lock_single_model": locked_l4,
                "director_cut_mode": False,
                "strategy_summary": f"L4 24GB 高清甜点（14B HyperFlow 8步 + 原生 X2-Detail INT8 VAE 直出 1664×960 + {'Sol-Attn' if can_sol else 'SDPA'} · Profile 4 Dynamic）",
            }

        # quality: 14B 720p 2-phase (6+3) + staggered 32B Q4 (falls back to 4B TE if RAM < 28GB) + Sol VAE + Sage2 (if probed) or SDPA
        q_use_32b_te = ram_gb >= 28.0
        q_cfg = "gguf_q4_k_m,sol_int8" if q_use_32b_te else "distilled_4b,lower_ram,sol_int8"
        te_tag = "32B Q4 错峰卸载" if q_use_32b_te else "4B 省内存回退"
        q_use_sage2 = bool(sage2_available) and sm_major >= 8
        q_attn_mode = "sage2" if q_use_sage2 else "sdpa"
        q_attn_tag = "Sage2 (SageGP)" if q_use_sage2 else "纯 SDPA"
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
            "attention_mode": q_attn_mode,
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
            "lock_single_model": locked_l4,
            "director_cut_mode": False,
            "strategy_summary": f"L4 24GB 电影极致（14B 720p 两阶段 6+3步 + {te_tag} + Sol VAE + {q_attn_tag} · Profile 4 Dynamic）",
        }

    if not is_a100_class:
        locked_t4 = True if is_director_cut else (True if lock_single_model is None else bool(lock_single_model))
        eff_ref2va_t4 = bool(use_ref2va) and (not locked_t4)
        steps2 = 0
        if int(preset_cfg.get("guidance_phases", 1)) >= 2:
            if mode_clean == "free" and preset_cfg.get("free_t4_steps2"):
                steps2 = int(preset_cfg["free_t4_steps2"])
            else:
                steps2 = int(preset_cfg.get("steps2", 3))
        tgt_cfg = PRESET_MAP.get(str(target_preset_key or "").strip())
        resolved_cfg = (
            str(tgt_cfg["config"])
            if (is_audition and isinstance(tgt_cfg, dict) and tgt_cfg.get("config"))
            else str(preset_cfg["config"])
        )
        if triton_available is None:
            triton_t4_ok = importlib.util.find_spec("triton") is not None
        else:
            triton_t4_ok = bool(triton_available)
        sm_major_t4 = _safe_int(hw_d.get("sm_major"), 7) or 7
        t4_can_sol = (
            bool(sparsegp_t4_available)
            and tier == "t4_16g"
            and sm_major_t4 >= 7
            and triton_t4_ok
        )
        t4_summary = (
            "Free T4 导演正反打档（FL2VA-14B 6步 + 切机位轻量首帧锚定 · 单模型锁死不切 Ref2VA）"
            if is_director_cut
            else str(hw_d.get("strategy_desc") or preset_cfg.get("free_t4_label") or preset_cfg["label"])
        )
        if t4_can_sol:
            t4_summary += " · SparseGP T4 sm_75 (Sol)"
        return {
            "a100_optimized": False,
            "device_tier": tier,
            "backbone_family": "14b",
            "model_type": "minimax_h3_ref2va_hyperflow" if eff_ref2va_t4 else "minimax_h3_fl2va_hyperflow",
            "resolution": str(preset_cfg["resolution"]),
            "steps": int(preset_cfg["steps"]),
            "guidance_phases": int(preset_cfg.get("guidance_phases", 1)),
            "steps2": steps2,
            "config": resolved_cfg,
            "profile": int(hw_d.get("profile", 5)),
            "preload_mb": int(hw_d.get("preload_mb", 0)),
            "video_preload_mode": str(hw_d.get("preload_mode") or "default"),
            "transformer_quantization": "int8",
            "text_encoder_quantization": "int8",
            "attention_mode": str(hw_d.get("attention", "sdpa")),
            "attention_override": "sol" if t4_can_sol else "",
            "attention_sparsity": (1.4 if p_key == "speed" else 1.2) if t4_can_sol else None,
            "spatial_upsampling": "",
            "post_upscale_2x": bool(preset_cfg.get("post_upscale_2x", False)),
            "activated_loras": [],
            "loras_multipliers": "",
            "merge_loras": "",
            "switch_threshold": None,
            "custom_sigmas": "",
            "flow_shift": None,
            "guidance_scale": 1,
            "sample_solver": "",
            "lock_single_model": locked_t4,
            "director_cut_mode": is_director_cut,
            "strategy_summary": t4_summary,
        }

    is_80g = tier == "a100_80g"
    if triton_available is None:
        triton_ok = importlib.util.find_spec("triton") is not None
    else:
        triton_ok = bool(triton_available)
    sm_major = _safe_int(hw_d.get("sm_major"), 8) or 8
    can_sol = triton_ok and sm_major >= 8
    tgt_key = str(target_preset_key or p_key).strip()
    card_tag = "A100 80GB+" if is_80g else "A100 40GB"
    locked_a100 = True if is_director_cut else (bool(lock_single_model) if lock_single_model is not None else False)
    eff_ref2va_a100 = bool(use_ref2va) and (not locked_a100)

    # Same-backbone audition reuse: if production uses 20B (quality_480p / quality), audition also uses
    # 20B Pruned PDD at 480p (no X2 upscale) so the A100 never downloads both 14B and 20B weights.
    if is_audition and tgt_key in A100_20B_PRESETS and p_key not in A100_20B_PRESETS:
        prof = 1 if is_80g else 3
        return {
            "a100_optimized": True,
            "device_tier": tier,
            "backbone_family": "20b",
            "model_type": "minimax_h3_ref2va_pruned_pdd" if eff_ref2va_a100 else "minimax_h3_fl2va_pruned_pdd",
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
            "lock_single_model": locked_a100,
            "director_cut_mode": False,
            "strategy_summary": f"{card_tag} 试镜同骨干复用（20B Pruned PDD 480p + 32B Q4 编码器 · Profile {prof} Dynamic，省双倍下载）",
        }

    if p_key == "speed":
        return {
            "a100_optimized": True,
            "device_tier": tier,
            "backbone_family": "14b",
            "model_type": "minimax_h3_ref2va_hyperflow" if eff_ref2va_a100 else "minimax_h3_fl2va_hyperflow",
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
            "lock_single_model": locked_a100,
            "director_cut_mode": False,
            "strategy_summary": f"{card_tag} 极速档（14B HyperFlow 4步 + Sol VAE + {'Sol-Attn' if can_sol else 'SDPA'} · Profile 1 全常驻）",
        }

    if p_key == "balanced":
        prof = 1 if is_80g else 3
        prof_desc = "Profile 1 全常驻" if is_80g else "Profile 3 Dynamic 防长窗爆显存"
        return {
            "a100_optimized": True,
            "device_tier": tier,
            "backbone_family": "14b",
            "model_type": "minimax_h3_ref2va_hyperflow" if eff_ref2va_a100 else "minimax_h3_fl2va_hyperflow",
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
            "lock_single_model": locked_a100,
            "director_cut_mode": False,
            "strategy_summary": f"{card_tag} 均衡档（14B HyperFlow 8步 + 32B Q4 编码器 + Sol VAE · {prof_desc}）",
        }

    if p_key == "director_cut":
        prof = 1 if is_80g else 3
        prof_desc = "Profile 1 全常驻" if is_80g else "Profile 3 Dynamic"
        return {
            "a100_optimized": True,
            "device_tier": tier,
            "backbone_family": "14b",
            "model_type": "minimax_h3_fl2va_hyperflow",
            "resolution": "832x480",
            "steps": 6,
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
            "lock_single_model": True,
            "director_cut_mode": True,
            "strategy_summary": f"{card_tag} 导演正反打档（FL2VA-14B 6步 + 32B Q4 + Sol VAE · 单模型锁死不切 Ref2VA · {prof_desc}）",
        }

    if p_key == "quality_480p":
        prof = 1 if is_80g else 3
        vae_tag = "bf16" if is_80g else "int8_convrot"
        vae_label = "X2-Detail BF16 VAE" if is_80g else "X2-Detail INT8 VAE"
        return {
            "a100_optimized": True,
            "device_tier": tier,
            "backbone_family": "20b",
            "model_type": "minimax_h3_ref2va_pruned_pdd" if eff_ref2va_a100 else "minimax_h3_fl2va_pruned_pdd",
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
            "lock_single_model": locked_a100,
            "director_cut_mode": False,
            "strategy_summary": f"{card_tag} 高清快出（20B Pruned PDD 8步 + 32B Q4 + 原生 {vae_label} 直出 960p · Profile {prof} Dynamic）",
        }

    # p_key == "quality":
    # - A100/H100 80GB: Exclusive non-distilled cinema final (20B Pruned, no LoRA, 18-step res_multistep, BF16 VAE, pure SDPA, 720p, Profile 1)
    # - A100 40GB: Native 1280x720 Two-Phase Regenerate 2K IC (20B Pruned 8+3, Sol VAE, Profile 3)
    if is_80g:
        return {
            "a100_optimized": True,
            "device_tier": tier,
            "backbone_family": "20b",
            "model_type": "minimax_h3_ref2va_pruned" if eff_ref2va_a100 else "minimax_h3_fl2va_pruned",
            "resolution": "1280x720",
            "steps": 18,
            "guidance_phases": 1,
            "steps2": 0,
            "config": "gguf_q4_k_m,bf16",
            "profile": 1,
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
            "sample_solver": "res_multistep",
            "lock_single_model": locked_a100,
            "director_cut_mode": False,
            "strategy_summary": f"{card_tag} 电影终稿（20B Pruned 非蒸馏无 LoRA 18步 res_multistep + 32B Q4 + 完整 BF16 VAE + 纯 SDPA · Profile 1 全常驻）",
        }

    prof = 3
    vae_tag = "sol_int8"
    vae_label = "Sol VAE INT8"
    a40_use_sage2 = bool(sage2_available) and sm_major >= 8
    a40_attn_mode = "sage2" if a40_use_sage2 else "sdpa"
    a40_attn_tag = " + Sage2 (SageGP)" if a40_use_sage2 else ""
    if eff_ref2va_a100:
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
        "model_type": "minimax_h3_ref2va_pruned" if eff_ref2va_a100 else "minimax_h3_fl2va_pruned",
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
        "attention_mode": a40_attn_mode,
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
        "lock_single_model": locked_a100,
        "director_cut_mode": False,
        "strategy_summary": f"{card_tag} 电影极致（20B Pruned 720p 两阶段 Regenerate 2K 8+3步 + 32B Q4 + {vae_label}{a40_attn_tag} · Profile {prof} Dynamic）",
    }


def _calc_pw_window_count(num_frames: int) -> int:
    """Calculate Wan2GP sliding window count: <=124f -> 1 (FG), 240f -> 2 (PW), 360f -> 4 (PW)."""
    nf = int(num_frames)
    if nf <= 124:
        return 1
    if nf <= 250:
        return 2
    return max(3, 1 + int(math.ceil((nf - 124) / 101.0)))


def split_action_into_beats(action_text: str, num_windows: int) -> List[str]:
    """Split an act's action prompt into `num_windows` distinct progressive beats for PW windows.

    Supports explicit user delimiters:
      - '||' separated segments
      - '[拍1]...[拍2]...' / '【拍1】...' / '[Beat 1]...' markers
      - '[0-4s]...[4-8s]...' / '[0~4s]...' time-range markers
      - Multi-line paragraphs/lines
    When the user supplies only a single general sentence, decomposes it into progressive stages
    (opening setup -> dynamic progression -> close-up climax -> pull-back resolved end pose)
    so every PW window has a distinct `detailed_description`.
    """
    n_win = max(1, int(num_windows))
    raw = str(action_text or "").strip()
    if not raw:
        raw = "自然流畅地完成表演动作"

    if n_win == 1:
        cleaned_single, _ = guard_prompt_text(raw)
        return [re.sub(r"[\r\n]+", " ", cleaned_single).strip()]

    explicit_parts: List[str] = []
    # 1. Explicit '||' delimiter
    if "||" in raw:
        explicit_parts = [p.strip() for p in raw.split("||") if p.strip()]
    else:
        # 2. Explicit [拍k] / 【拍k】 / [Beat k] / [0-4s] / [0~4s] markers
        marker_pat = re.compile(
            r"(?:(?<=^)|(?<=\s)|(?<=[。；;，,]))"
            r"(?:\[\s*(?:拍\s*\d+|beat\s*\d+|window\s*\d+|\d+(?:\.\d+)?\s*[-~～至]\s*\d+(?:\.\d+)?\s*s?)\s*\]"
            r"|【\s*(?:拍\s*\d+|\d+(?:\.\d+)?\s*[-~～至]\s*\d+(?:\.\d+)?\s*s?)\s*】)",
            re.IGNORECASE,
        )
        matches = list(marker_pat.finditer(raw))
        if len(matches) >= 2:
            for i, m in enumerate(matches):
                start = m.start()
                end = matches[i + 1].start() if (i + 1) < len(matches) else len(raw)
                seg = raw[start:end].strip()
                if seg:
                    explicit_parts.append(seg)
        else:
            # 3. Explicit multi-line input
            lines = [ln.strip() for ln in re.split(r"[\r\n]+", raw) if ln.strip()]
            if len(lines) >= 2:
                explicit_parts = lines

    # Normalize explicit parts to single-line guarded strings
    def _clean_seg(seg: str) -> str:
        c, _ = guard_prompt_text(seg)
        return re.sub(r"[\r\n]+", " ", c).strip()

    if len(explicit_parts) >= 2:
        cleaned_parts = [_clean_seg(p) for p in explicit_parts if _clean_seg(p)]
        if len(cleaned_parts) >= n_win:
            if len(cleaned_parts) == n_win:
                result = cleaned_parts
            else:
                result = cleaned_parts[: n_win - 1] + ["；".join(cleaned_parts[n_win - 1 :])]
        else:
            # Fewer explicit beats than windows: expand proportionally with distinct continuation cues
            result = []
            for wi in range(n_win):
                src_idx = min(len(cleaned_parts) - 1, (wi * len(cleaned_parts)) // n_win)
                base_seg = cleaned_parts[src_idx]
                if base_seg in result:
                    result.append(f"[Beat {wi + 1}/{n_win} continuation] Smoothly advance and vary motion from prior beat: {base_seg}")
                else:
                    result.append(base_seg)
        # Guarantee strict uniqueness across all windows
        deduped: List[str] = []
        seen: set[str] = set()
        for wi, seg in enumerate(result):
            cand = seg
            if cand in seen:
                cand = f"[Beat {wi + 1}/{n_win}] {cand}"
            seen.add(cand)
            deduped.append(cand)
        return deduped

    # 4. Single general sentence -> automatic cinematic 4-beat (or N-beat) arc decomposition
    base_clean = _clean_seg(raw)
    if n_win == 2:
        templates = [
            f"[Beat 1/2 - Setup & Initiation] Smoothly establish framing and initiate the movement with clear starting posture and forward momentum: {base_clean}",
            f"[Beat 2/2 - Climax & Flowing Pull-Back] Push the motion into its expressive peak while the camera smoothly glides back with continuous natural follow-through: {base_clean}",
        ]
    elif n_win == 3:
        templates = [
            f"[Beat 1/3 - Opening Setup] Establish the scene and initiate the opening gesture smoothly from the starting stance: {base_clean}",
            f"[Beat 2/3 - Dynamic Climax] Accelerate movement amplitude with an engaging medium close-up accent and vivid expression: {base_clean}",
            f"[Beat 3/3 - Flowing Pull-Back Finale] Smoothly ease the camera back to wide framing while maintaining continuous gentle motion and natural breathing flow: {base_clean}",
        ]
    elif n_win == 4:
        templates = [
            f"[Beat 1/4 - Opening Setup] Establish full staging and smoothly initiate the opening motion from a clear starting pose: {base_clean}",
            f"[Beat 2/4 - Action Progression] Build kinetic momentum with wider posture shift, flowing limb motion, and gentle camera tracking: {base_clean}",
            f"[Beat 3/4 - Close-Up Climax] Subtle push-in toward expressive medium close-up at the peak dramatic beat with heightened energy: {base_clean}",
            f"[Beat 4/4 - Flowing Pull-Back Finale] Smoothly glide the camera back to balanced framing while sustaining fluid follow-through motion and natural momentum: {base_clean}",
        ]
    else:
        stage_names = [
            "Opening Setup",
            "Action Progression",
            "Dynamic Escalation",
            "Close-Up Climax",
            "Flowing Pull-Back Finale",
        ]
        templates = []
        for wi in range(n_win):
            if wi == 0:
                sname = stage_names[0]
                cue = "Establish staging and smoothly initiate the opening motion"
            elif wi == n_win - 1:
                sname = stage_names[-1]
                cue = "Smoothly glide camera back to balanced framing while sustaining continuous natural follow-through motion"
            elif wi == n_win - 2:
                sname = stage_names[3]
                cue = "Subtle push-in to highlight peak dramatic expression and motion climax"
            else:
                sname = stage_names[1 + ((wi - 1) % 2)]
                cue = f"Progress motion dynamically in phase {wi + 1} with varied posture and subtle camera motion"
            templates.append(f"[Beat {wi + 1}/{n_win} - {sname}] {cue}: {base_clean}")
    return templates


def _format_ref2va_window_prompt(
    *,
    cleaned_lock: str,
    beat_action: str,
    cleaned_soundscape: str,
    num_refs: int,
    has_leading_frame: bool,
    is_continued_window: bool,
    window_index: Optional[int] = None,
) -> str:
    """Build a single Ref2VA prompt block with exact Wan2GP Picture N numbering and zero blank lines.

    Per Wan2GP (`minimax_h3_handler.py` & `prompt_enhancer.py`):
      - Per window, pictures are numbered:
          1. start frame or PW continued frame (<Picture 1>) if present
          2. end image (not used in ref2va)
          3. injected frames (none)
          4. image_refs in order
      - Therefore:
          * When `has_leading_frame` is True (either `image_start` on Window 1/FG OR any PW Window 2+):
              <Picture 1> = start/continued frame
              <Picture 2> = image_refs[0] (anchor_ref)
              <Picture 3> = image_refs[1] (prev_mid_ref, if len(refs) >= 2)
          * Only when `has_leading_frame` is False (no `image_start` AND Window 1 / FG):
              <Picture 1> = image_refs[0] (anchor_ref)
              <Picture 2> = image_refs[1] (prev_mid_ref, if len(refs) >= 2)
    """
    ref_offset = 2 if has_leading_frame else 1
    anchor_pic = f"<Picture {ref_offset}>"
    prev_mid_pic = f"<Picture {ref_offset + 1}>" if num_refs >= 2 else ""

    if has_leading_frame:
        lead_desc = (
            "<Picture 1> is the continued frame from the previous sliding window providing seamless motion and pose continuity. "
            if is_continued_window
            else "<Picture 1> is the exact opening continuity frame anchoring starting pose and framing. "
        )
        if prev_mid_pic:
            subj_line = (
                f"{lead_desc}"
                f"<Subject 1> is the main character in {anchor_pic}, preserving consistent identity, "
                f"facial features, hairstyle, and outfit design while adapting naturally to the new shot framing and setting. "
                f"{prev_mid_pic} is the immediate previous-act continuity frame providing visual tone and costume continuity."
            )
            summary_line = (
                f"[reference generation] Continuing seamlessly from <Picture 1>, <Subject 1> performs dynamically "
                f"with consistent identity from {anchor_pic} and visual tone continuity from {prev_mid_pic}."
            )
        else:
            subj_line = (
                f"{lead_desc}"
                f"<Subject 1> is the main character in {anchor_pic}, preserving consistent identity, "
                f"facial features, hairstyle, and outfit design while adapting naturally to the new shot framing and setting."
            )
            summary_line = (
                f"[reference generation] Continuing seamlessly from <Picture 1>, <Subject 1> performs dynamically "
                f"with consistent identity from {anchor_pic}."
            )
        retention_line = (
            f"<Subject 1> (appears in [Shot 1]): identity_preserved - exact face, hair, outfit design, and lighting "
            f"atmosphere from {anchor_pic} stay consistent while continuing fluidly from <Picture 1> and evolving "
            f"body posture, gestures, movement amplitude, and camera motion following [Shot 1]."
        )
    else:
        if prev_mid_pic:
            subj_line = (
                f"<Subject 1> is the main character in {anchor_pic}, preserving consistent identity, "
                f"facial features, hairstyle, and outfit design while adapting naturally to the new shot framing and setting. "
                f"{prev_mid_pic} is the immediate previous-act continuity frame providing visual tone and costume continuity."
            )
            summary_line = (
                f"[reference generation] <Subject 1> performs dynamically inside the scene from {anchor_pic} "
                f"while smoothly evolving motion and staging from {prev_mid_pic}."
            )
        else:
            subj_line = (
                f"<Subject 1> is the main character in {anchor_pic}, preserving consistent identity, "
                f"facial features, hairstyle, and outfit design while adapting naturally to the new shot framing and setting."
            )
            summary_line = (
                f"[reference generation] <Subject 1> performs dynamically inside the scene from {anchor_pic}."
            )
        retention_line = (
            f"<Subject 1> (appears in [Shot 1]): identity_preserved - exact face, hair, outfit design, and lighting "
            f"atmosphere from {anchor_pic} stay consistent, while body posture, gestures, movement amplitude, and "
            f"subtle camera motion evolve naturally and dynamically following [Shot 1]."
        )

    lines: List[str] = []
    if window_index is not None:
        lines.append(f"# WINDOW {window_index:02d}")
        lines.append("[/duration=4s,/overlap=18]")
    lines.extend([
        "subject_definitions:",
        subj_line,
        "summary:",
        summary_line,
        "retention_analysis:",
        retention_line,
        "detailed_description:",
        f"[Shot 1] <Subject 1> {cleaned_lock}. {beat_action}",
        f"overall_soundscape: {cleaned_soundscape}",
        "non_diegetic_music: N/A",
    ])
    # Sanitize every line to guarantee zero internal newlines/blank lines inside a window
    return "\n".join(re.sub(r"[\r\n]+", " ", ln).strip() for ln in lines if str(ln).strip())


def build_wan2gp_task(
    *,
    scene_lock: str,
    action_text: str,
    preset_key: str,
    num_frames: int,
    seed: int,
    soundscape: str = "Clean natural ambient sound matching the action.",
    image_start: str = "",
    image_end: str = "",
    image_refs: Optional[List[str]] = None,
    audio_guide: str = "",
    compute_mode: str = "free",
    hw: Optional[Dict[str, Any]] = None,
    is_audition: bool = False,
    target_preset_key: str = "",
    triton_available: Optional[bool] = None,
    image_mode: int = 0,
    batch_size: int = 1,
    lock_single_model: Optional[bool] = None,
    use_32b_te: bool = False,
    act_env: str = "",
    sage2_available: bool = False,
    sparsegp_t4_available: bool = False,
    first_block_cache_threshold: Optional[float] = None,
    skip_steps_cache_type: str = "first_block",
    wan2gp_caps: Optional[Dict[str, bool]] = None,
    ref_compression: str = "off",
) -> Dict[str, Any]:
    cleaned_lock, _ = guard_prompt_text(scene_lock)
    cleaned_lock = re.sub(r"[\r\n]+", " ", cleaned_lock).strip()
    if str(act_env or "").strip():
        cleaned_env, _ = guard_prompt_text(str(act_env))
        cleaned_env = re.sub(r"[\r\n]+", " ", cleaned_env).strip()
        if cleaned_env:
            cleaned_lock = f"{cleaned_lock}. {cleaned_env}".strip(". ").strip()
    action_text, _ = normalize_h3_ref_tags(action_text)
    cleaned_soundscape = re.sub(r"[\r\n]+", " ", str(soundscape or "")).strip() or "Clean natural ambient sound matching the action."
    refs = [r for r in (image_refs or []) if r]
    has_image_start = bool(str(image_start or "").strip())
    has_image_end = bool(str(image_end or "").strip())
    raw_use_ref2va = bool(refs) and not has_image_end
    img_mode = int(image_mode or 0)
    is_still = img_mode > 0
    nf = 1 if is_still else align_h3_frames(int(num_frames), rounding="ceil")
    is_pw = (not is_still) and nf > 124
    num_windows = _calc_pw_window_count(nf) if is_pw else 1

    plan = resolve_runtime_plan(
        hw,
        preset_key,
        compute_mode=compute_mode,
        use_ref2va=raw_use_ref2va,
        is_audition=is_audition,
        target_preset_key=target_preset_key,
        triton_available=triton_available,
        use_32b_te=use_32b_te,
        lock_single_model=lock_single_model,
        sage2_available=sage2_available,
        sparsegp_t4_available=sparsegp_t4_available,
    )
    locked_single = (
        bool(plan.get("lock_single_model", False))
        if lock_single_model is None
        else bool(lock_single_model)
    ) or bool(plan.get("director_cut_mode", False))
    plan_is_ref2va = str(plan.get("model_type") or "") == "minimax_h3_ref2va_hyperflow"
    use_ref2va = (
        bool(raw_use_ref2va and plan_is_ref2va)
        if is_still
        else (False if (locked_single or not plan_is_ref2va) else raw_use_ref2va)
    )

    if is_pw:
        beats = split_action_into_beats(action_text, num_windows)
        window_blocks: List[str] = []
        for w_idx, beat_text in enumerate(beats, start=1):
            is_continued = w_idx >= 2
            has_leading = has_image_start or is_continued
            if use_ref2va:
                blk = _format_ref2va_window_prompt(
                    cleaned_lock=cleaned_lock,
                    beat_action=beat_text,
                    cleaned_soundscape=cleaned_soundscape,
                    num_refs=len(refs),
                    has_leading_frame=has_leading,
                    is_continued_window=is_continued,
                    window_index=w_idx,
                )
            else:
                blk_lines = [
                    f"# WINDOW {w_idx:02d}",
                    "[/duration=4s,/overlap=18]",
                    f"integrated_multimodal_description: [Shot 1] {cleaned_lock}. {beat_text}",
                    f"overall_soundscape: {cleaned_soundscape}",
                    "non_diegetic_music: N/A",
                ]
                blk = "\n".join(re.sub(r"[\r\n]+", " ", ln).strip() for ln in blk_lines if ln.strip())
            window_blocks.append(blk)
        prompt = "\n\n".join(window_blocks)
    elif is_still:
        cleaned_action, _ = guard_prompt_text(action_text)
        cleaned_action = re.sub(r"[\r\n]+", " ", cleaned_action).strip()
        if use_ref2va:
            ref_pic = "<Picture 1>"
            still_body = f"{cleaned_lock}. {cleaned_action}".strip(". ").strip()
            if len(refs) >= 2:
                prev_pic = "<Picture 2>"
                subj_def = (
                    f"<Subject 1> preserves all recurring character(s), exact facial features, hairstyles, outfits, and visual style from {ref_pic}. "
                    f"{prev_pic} is the preceding keyframe providing continuity of composition, lighting, and visual atmosphere."
                )
                summary_txt = (
                    f"[reference generation] Dynamic cinematic keyframe featuring <Subject 1> "
                    f"with composition and lighting continuity from {prev_pic}: {still_body}."
                )
                retention_txt = (
                    f"<Subject 1> (appears in [Shot 1]): identity_preserved - exact faces, hair, and outfits from {ref_pic} "
                    f"and lighting/composition continuity from {prev_pic} stay consistent while camera angle, body pose, "
                    f"spatial blocking, and action dynamically match the requested shot."
                )
            else:
                subj_def = (
                    f"<Subject 1> preserves all recurring character(s), exact facial features, hairstyles, outfits, and visual style from {ref_pic}."
                )
                summary_txt = f"[reference generation] Dynamic cinematic keyframe featuring <Subject 1>: {still_body}."
                retention_txt = (
                    f"<Subject 1> (appears in [Shot 1]): identity_preserved - exact faces, hair, and outfits from {ref_pic} "
                    f"stay consistent while camera angle, body pose, spatial blocking, and action dynamically match the requested shot."
                )
            prompt = (
                "subject_definitions:\n"
                f"{subj_def}\n"
                "summary:\n"
                f"{summary_txt}\n"
                "retention_analysis:\n"
                f"{retention_txt}\n"
                "detailed_description:\n"
                f"[Shot 1] Crisp cinematic frame with dynamic motion energy. <Subject 1> {still_body}."
            )
        else:
            prompt = f"{cleaned_lock}. {cleaned_action}".strip(". ").strip()
    else:
        cleaned_action, _ = guard_prompt_text(action_text)
        cleaned_action = re.sub(r"[\r\n]+", " ", cleaned_action).strip()
        if use_ref2va:
            prompt = _format_ref2va_window_prompt(
                cleaned_lock=cleaned_lock,
                beat_action=cleaned_action,
                cleaned_soundscape=cleaned_soundscape,
                num_refs=len(refs),
                has_leading_frame=has_image_start,
                is_continued_window=False,
                window_index=None,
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
        "multi_prompts_gen_type": "PW" if is_pw else "FG",
        "resolution": str(plan["resolution"]),
        "video_length": nf,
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

    if is_pw:
        task["sliding_window_size"] = align_h3_frames(124)
        task["sliding_window_overlap"] = align_h3_overlap(18)
        task["sliding_window_discard_last_frames"] = 5
        task["multi_prompts_gen_type"] = "PW"

    if image_start:
        task["image_start"] = image_start
    if has_image_end:
        task["image_end"] = str(image_end).strip()
        task["image_prompt_type"] = "SE" if image_start else "E"
    elif image_start:
        task["image_prompt_type"] = "S"
    if refs and (use_ref2va or not locked_single):
        task["video_prompt_type"] = "I"
        task["image_refs"] = refs
    if is_still:
        task["image_mode"] = 1
        task["multi_prompts_gen_type"] = "FG"
        task["video_length"] = 1
        bs = max(1, min(4, int(batch_size or 1)))
        if bs > 1:
            task["batch_size"] = bs
    elif audio_guide:
        task["audio_guide"] = audio_guide
        task["audio_prompt_type"] = "AS"

    # Optional Wan2GP native step-skipping cache: strictly non-distilled multi-step Pro runs only.
    # Forbids 4-8 step HyperFlow/distilled runs and validates upstream Wan2GP capability when provided.
    if (not is_still) and first_block_cache_threshold is not None:
        cache_type = str(skip_steps_cache_type or "first_block").strip().lower()
        try:
            fbc_thr = float(first_block_cache_threshold)
        except (TypeError, ValueError):
            fbc_thr = -1.0
        has_distill_lora = any(
            tok in str(lora).lower()
            for lora in (task.get("activated_loras") or [])
            for tok in ("hyperflow", "dwd", "turbo", "lightx2v", "dmad", "pika", "regenerate")
        )
        is_nondistilled = (
            str(compute_mode or "free").strip().lower() == "pro"
            and (not has_distill_lora)
            and (
                int(task.get("guidance_phases", 1)) >= 2
                or int(task.get("num_inference_steps", 0)) >= 16
            )
            and (not bool(plan.get("lock_single_model", False)))
        )
        caps_ok = (
            True
            if not isinstance(wan2gp_caps, dict)
            else bool(wan2gp_caps.get(f"{cache_type}_cache", False))
        )
        thr_ok = (
            math.isfinite(fbc_thr)
            and (
                (fbc_thr in FIRST_BLOCK_CACHE_VALID_THRESHOLDS)
                if cache_type == "first_block"
                else (0.0 < fbc_thr <= 0.5)
            )
        )
        if is_nondistilled and cache_type in SKIP_STEPS_CACHE_TYPES and caps_ok and thr_ok:
            task["skip_steps_cache_type"] = cache_type
            task["skip_steps_multiplier"] = fbc_thr
            task["skip_steps_start_step_perc"] = 20

    # Optional Wan2GP native Ref2VA reference compression (CodecOPSD).
    # Guard: verified on Colab T4 (sm_75, 15 GiB, 12.7 GB RAM) that WanGP v22.02 + mmgp 5.3.0 throws
    # NotImplementedError in shared/attention_kit.py:1934 (lora_rows needs offload.linear_rows_supported)
    # and the extra >510 MB CodecOPSD LoRA starves RAM pinning. Restrict to Pro sm_80+ (>=20 GiB).
    rc_mode = str(ref_compression or "off").strip().lower()
    vpt = str(task.get("video_prompt_type") or "")
    has_compressible_ref = ("I" in vpt) or ("V" in vpt and "G" not in vpt and "2" not in vpt)
    hw_d = hw if isinstance(hw, dict) else {}
    hw_tier = str(hw_d.get("device_tier") or "")
    try:
        hw_vram_gb = float(hw_d.get("vram_gb") or 0.0)
    except (TypeError, ValueError):
        hw_vram_gb = 0.0
    try:
        hw_sm_major = int(hw_d.get("sm_major") or (8 if hw_tier in {"l4_24g", "a100_40g", "a100_80g"} else 0))
    except (TypeError, ValueError):
        hw_sm_major = 0
    rc_hw_ok = (
        str(compute_mode or "free").strip().lower() == "pro"
        and hw_sm_major >= 8
        and hw_vram_gb >= 20.0
    )
    if (not is_still) and rc_hw_ok and rc_mode in H3_REF_COMPRESSION_MODES and rc_mode != "off" and has_compressible_ref:
        custom = task.setdefault("custom_settings", {})
        if isinstance(custom, dict):
            custom["h3_reference_compression"] = rc_mode
    return task


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _is_sagegp_platform_compatible(
    sys_platform: str,
    torch_ver: str,
    cuda_ver: str,
    sm_major: int,
) -> bool:
    """Guard SageGP v1.0.6 cu130 Linux prebuilt wheel compatibility."""
    if not str(sys_platform or "").lower().startswith("linux"):
        return False
    if int(sm_major or 0) < 8:
        return False
    if not str(cuda_ver or "").strip().startswith("13."):
        return False
    m = re.match(r"^\s*(\d+)\.(\d+)", str(torch_ver or ""))
    if not m:
        return False
    return (int(m.group(1)), int(m.group(2))) >= (2, 10)


def _probe_sage2_numeric(sm_major: int) -> bool:
    """Run a ~1s numerical sanity check comparing SageGP sageattn vs SDPA."""
    if int(sm_major or 0) < 8:
        return False
    try:
        import torch  # type: ignore
        import torch.nn.functional as F  # type: ignore
        import sagegp  # type: ignore

        if not torch.cuda.is_available():
            return False
        with torch.inference_mode():
            torch.manual_seed(0)
            q = torch.randn(1, 2048, 8, 128, device="cuda", dtype=torch.bfloat16)
            k = torch.randn(1, 2048, 8, 128, device="cuda", dtype=torch.bfloat16)
            v = torch.randn(1, 2048, 8, 128, device="cuda", dtype=torch.bfloat16)
            ref = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)
            out = sagegp.sageattn(q, k, v, tensor_layout="NHD", is_causal=False)
            torch.cuda.synchronize()
            if not bool(torch.isfinite(out).all().item()):
                return False
            cos = float(F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item())
            return cos > 0.99
    except Exception:
        return False


def _ensure_pro_attn_wheels(
    hw: Dict[str, Any],
    compute_mode: str,
    status_path: Path,
    t0: float,
) -> Dict[str, Any]:
    """Install prebuilt SparseGP v1.2.2 + SageGP v1.0.6 on compatible Pro GPUs with soft fallback."""
    hw_d = hw if isinstance(hw, dict) else {}
    mode_clean = str(compute_mode or "free").strip().lower()
    sm_major = int(hw_d.get("sm_major") or 0)
    res: Dict[str, Any] = {
        "sparsegp_ready": False,
        "sagegp_ready": False,
        "sage2_probe_ok": False,
        "notes": "",
    }
    if mode_clean != "pro" or sm_major < 8:
        res["notes"] = "skipped (free or sm<8)"
        return res

    notes: List[str] = []
    has_triton = importlib.util.find_spec("triton") is not None
    if has_triton:
        if importlib.util.find_spec("sparsegp") is not None:
            res["sparsegp_ready"] = True
        else:
            try:
                _atomic_write_json(
                    status_path,
                    {
                        "stage": "installing",
                        "pid": os.getpid(),
                        "step_pct": 7.0,
                        "message": "⚡ 正在安装 Pro 注意力加速包 SparseGP v1.2.2（9.6 MB）...",
                        "elapsed_sec": round(time.time() - t0, 1),
                    },
                )
                proc = subprocess.run(
                    [sys.executable, "-m", "pip", "install", "-q", "--no-deps", PRO_SPARSEGP_WHEEL_URL],
                    capture_output=True,
                    timeout=90,
                )
                if proc.returncode == 0:
                    res["sparsegp_ready"] = True
                    notes.append("sparsegp=ok")
                else:
                    notes.append(f"sparsegp=rc{proc.returncode}")
            except Exception as exc:
                notes.append(f"sparsegp=err({type(exc).__name__})")
    else:
        notes.append("sparsegp=skip(no_triton)")

    torch_ver = ""
    cuda_ver = ""
    try:
        import torch  # type: ignore

        torch_ver = str(getattr(torch, "__version__", "") or "")
        cuda_ver = str(getattr(getattr(torch, "version", None), "cuda", "") or "")
    except Exception:
        pass

    if _is_sagegp_platform_compatible(sys.platform, torch_ver, cuda_ver, sm_major):
        if importlib.util.find_spec("sagegp") is not None:
            res["sagegp_ready"] = True
        else:
            try:
                _atomic_write_json(
                    status_path,
                    {
                        "stage": "installing",
                        "pid": os.getpid(),
                        "step_pct": 8.0,
                        "message": "⚡ 正在安装 Pro 注意力加速包 SageGP v1.0.6（37.5 MB）...",
                        "elapsed_sec": round(time.time() - t0, 1),
                    },
                )
                proc = subprocess.run(
                    [sys.executable, "-m", "pip", "install", "-q", "--no-deps", PRO_SAGEGP_WHEEL_URL],
                    capture_output=True,
                    timeout=90,
                )
                if proc.returncode == 0:
                    res["sagegp_ready"] = True
                    notes.append("sagegp=ok")
                else:
                    notes.append(f"sagegp=rc{proc.returncode}")
            except Exception as exc:
                notes.append(f"sagegp=err({type(exc).__name__})")

        if res["sagegp_ready"]:
            probe_ok = _probe_sage2_numeric(sm_major)
            res["sage2_probe_ok"] = probe_ok
            notes.append("sage2_probe=ok" if probe_ok else "sage2_probe=fallback_sdpa")
    else:
        notes.append(f"sagegp=skip({sys.platform},torch={torch_ver},cuda={cuda_ver})")

    res["notes"] = ", ".join(notes)
    return res


def _probe_sparsegp_t4_numeric(sm_major: int = 7) -> Tuple[bool, str]:
    """Run a ~1s FP16 numerical sanity check for SparseGP sol3_attention on Turing sm_75."""
    if int(sm_major or 0) < 7:
        return False, f"unsupported_sm({sm_major})"
    try:
        import torch  # type: ignore
        import torch.nn.functional as F  # type: ignore

        try:
            import sparsegp as sp_mod  # type: ignore
        except ImportError:
            import spas_sage_attn as sp_mod  # type: ignore

        sol3_fn = getattr(sp_mod, "sol3_attention", None)
        if not callable(sol3_fn):
            return False, "missing_sol3_attention"
        if not torch.cuda.is_available():
            return False, "cuda_unavailable"
        with torch.inference_mode():
            torch.manual_seed(0)
            q = torch.randn(1, 1024, 8, 128, device="cuda", dtype=torch.float16)
            k = torch.randn(1, 1024, 8, 128, device="cuda", dtype=torch.float16)
            v = torch.randn(1, 1024, 8, 128, device="cuda", dtype=torch.float16)
            ref = F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            ).transpose(1, 2)
            out = sol3_fn(q, k, v)
            torch.cuda.synchronize()
            if not bool(torch.isfinite(out).all().item()):
                return False, "non_finite_output"
            cos = float(F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item())
            if cos <= 0.985:
                return False, f"low_cosine({cos:.4f})"
            return True, f"probe_ok(cos={cos:.4f})"
    except Exception as exc:
        return False, f"probe_err({type(exc).__name__})"


def _ensure_t4_sparsegp_wheel(
    hw: Dict[str, Any],
    compute_mode: str,
    status_path: Path,
    t0: float,
) -> Dict[str, Any]:
    """Safely install & probe SparseGP v1.2.2 (sm_75) on Free T4 with silent SDPA fallback.

    Default OFF on Free T4 (sm_75) based on Colab T4 benchmark (2026-12-27,
    Tesla T4 15GiB, PyTorch 2.14.1+cu130, Triton 3.8.0, B=1 H=8 D=128 FP16):
    - N=1024..16384 gaussian (tau=1.9/2.5/3.5): speedup 0.060x..0.071x, cos 0.626..0.710
    - N=1024..16384 structured_local (tau=1.9/2.5/3.5): speedup 0.087x..0.195x (5.1x-11.5x slower),
      cos=1.0, peak VRAM +56%~+195% vs SDPA.
    Set env H3_ENABLE_T4_SPARSEGP=1 to opt in experimentally (probe + SDPA fallback still enforced).
    """
    hw_d = hw if isinstance(hw, dict) else {}
    tier = str(hw_d.get("device_tier") or "")
    mode_clean = str(compute_mode or "free").strip().lower()
    try:
        sm_major = int(hw_d.get("sm_major") or (7 if tier == "t4_16g" else 0))
    except (TypeError, ValueError):
        sm_major = 0
    res: Dict[str, Any] = {
        "sparsegp_ready": False,
        "probe_ok": False,
        "attention_override": "",
        "reason": "",
        "notes": "",
    }
    if mode_clean == "pro" or tier != "t4_16g" or sm_major < 7:
        res["reason"] = f"skipped(mode={mode_clean},tier={tier},sm={sm_major})"
        res["notes"] = res["reason"]
        return res
    if not _coerce_bool(os.environ.get("H3_ENABLE_T4_SPARSEGP"), default=False):
        res["reason"] = "disabled_by_default(t4_sm75_bench_slower_than_sdpa)"
        res["notes"] = res["reason"]
        return res
    if not str(sys.platform or "").lower().startswith("linux"):
        res["reason"] = f"fallback_sdpa(platform={sys.platform})"
        res["notes"] = res["reason"]
        print(f"[SparseGP T4 sm_75] 回退 sdpa: {res['reason']}", flush=True)
        return res
    if importlib.util.find_spec("triton") is None:
        res["reason"] = "fallback_sdpa(no_triton)"
        res["notes"] = res["reason"]
        print(f"[SparseGP T4 sm_75] 回退 sdpa: {res['reason']}", flush=True)
        return res

    has_pkg = (
        importlib.util.find_spec("sparsegp") is not None
        or importlib.util.find_spec("spas_sage_attn") is not None
    )
    if not has_pkg:
        try:
            _atomic_write_json(
                status_path,
                {
                    "stage": "installing",
                    "pid": os.getpid(),
                    "step_pct": 7.5,
                    "message": "⚡ 正在尝试安装 SparseGP v1.2.2（T4 sm_75 可选加速，失败自动回退 sdpa）...",
                    "elapsed_sec": round(time.time() - t0, 1),
                },
            )
            proc = subprocess.run(
                [sys.executable, "-m", "pip", "install", "-q", "--no-deps", PRO_SPARSEGP_WHEEL_URL],
                capture_output=True,
                timeout=90,
            )
            if proc.returncode != 0:
                res["reason"] = f"fallback_sdpa(pip_rc={proc.returncode})"
                res["notes"] = res["reason"]
                print(f"[SparseGP T4 sm_75] 回退 sdpa: {res['reason']}", flush=True)
                return res
            has_pkg = True
        except Exception as exc:
            res["reason"] = f"fallback_sdpa(pip_err={type(exc).__name__})"
            res["notes"] = res["reason"]
            print(f"[SparseGP T4 sm_75] 回退 sdpa: {res['reason']}", flush=True)
            return res

    res["sparsegp_ready"] = has_pkg
    probe_ok, probe_reason = _probe_sparsegp_t4_numeric(sm_major)
    res["probe_ok"] = probe_ok
    if probe_ok:
        res["attention_override"] = "sol"
        res["reason"] = f"enabled({probe_reason})"
        res["notes"] = f"sparsegp_t4={probe_reason}"
        print(f"[SparseGP T4 sm_75] 已启用 Sol 稀疏注意力: {probe_reason}", flush=True)
    else:
        res["reason"] = f"fallback_sdpa({probe_reason})"
        res["notes"] = res["reason"]
        print(f"[SparseGP T4 sm_75] 回退 sdpa: {probe_reason}", flush=True)
    return res


def _ensure_wan2gp(hw: Dict[str, Any], status_path: Path, t0: float, plan: Optional[Dict[str, Any]] = None) -> None:
    if not WAN2GP_DIR.exists():
        _atomic_write_json(status_path, {"stage": "installing", "pid": os.getpid(), "step_pct": 3.0, "message": "正在克隆 Wan2GP 引擎...", "elapsed_sec": round(time.time() - t0, 1)})
        subprocess.check_call(
            ["git", "clone", "--depth", "1", "https://github.com/deepbeepmeep/Wan2GP.git", str(WAN2GP_DIR)],
            timeout=180,
        )

    need_pip = False
    for mod in ("optimum", "gguf", "comfy_kitchen", "git", "av"):
        try:
            __import__(mod)
        except ImportError:
            need_pip = True
            break
    if need_pip:
        _atomic_write_json(status_path, {"stage": "installing", "pid": os.getpid(), "step_pct": 6.0, "message": "正在安装云端推理依赖...", "elapsed_sec": round(time.time() - t0, 1)})
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *CORE_PACKAGES], timeout=600)

    if isinstance(plan, dict):
        _write_wgp_config(hw, plan)


def _write_wgp_config(hw: Dict[str, Any], plan: Optional[Dict[str, Any]] = None) -> None:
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
    # Multi-window ("Sliding Window K/N") or multi-prompt ("Prompt K/N") smooth sub-progress
    wm = re.search(r"(?:sliding\s+window|prompt)\s+(\d+)\s*/\s*(\d+)", low)
    if wm and int(wm.group(2)) > 1:
        w_cur = max(1, int(wm.group(1)))
        w_tot = max(2, int(wm.group(2)))
        w_lo = 40.0 + 58.0 * ((w_cur - 1) / float(w_tot))
        w_hi = 40.0 + 58.0 * (w_cur / float(w_tot))
        inner = 0.05
        if "decoding h3 stereo audio" in low or "decoding h3 audio" in low:
            inner = 0.98
        elif sm and "vae decoding" in sm.group(3).lower():
            inner = 0.85 + 0.12 * min(1.0, int(sm.group(1)) / float(max(1, int(sm.group(2)))))
        elif "vae decoding" in low or "decoding h3" in low:
            inner = 0.85 + 0.12 * (min(100, int(m.group(1))) / 100.0 if m else 0.25)
        elif sm and "denoising" in sm.group(3).lower():
            inner = 0.08 + 0.76 * min(1.0, int(sm.group(1)) / float(max(1, int(sm.group(2)))))
        elif m and ("denoising" in low or "h3 " in low):
            inner = 0.08 + 0.76 * (min(100, int(m.group(1))) / 100.0)
        elif "encoding text prompt" in low:
            inner = 0.06
        pct = max(pct, w_lo + (w_hi - w_lo) * inner)
    elif "decoding h3 stereo audio" in low or "decoding h3 audio" in low:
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
    if any(k in norm.lower() for k in ("minimax", "qwen3", "h3", "loras/", "p-h3-image-qwen3-vl-4b/")):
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
    if wants_distilled_4b and ("qwen3-vl-32b" in low or "qwen3vl-32b" in low):
        return False
    if wants_q4_te:
        if "p-h3-qwen3/" in low or "p-h3-image-qwen3-vl-4b" in low:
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


def _split_preview_frames(img: Any, expected_count: int = 0) -> List[Any]:
    """Split Wan2GP's 1xN horizontal preview strip (typically 4 frames) into individual PIL Images."""
    if img is None or not hasattr(img, "size") or not hasattr(img, "crop"):
        return []
    w, h = img.size
    if w <= 0 or h <= 0:
        return []
    n = 1
    if 2 <= int(expected_count or 0) <= 4 and w >= int(expected_count) * 32:
        panel_ar = (w / float(expected_count)) / float(h)
        if 0.35 <= panel_ar <= 3.2:
            n = int(expected_count)
    if n == 1 and (w / float(h)) >= 2.6:
        for cand in (4, 3, 2):
            panel_ar = (w / float(cand)) / float(h)
            if 0.5 <= panel_ar <= 2.4 and w >= cand * 32:
                n = cand
                break
    if n <= 1:
        return [img]
    step_w = w / float(n)
    out = []
    for idx in range(n):
        x0 = int(round(idx * step_w))
        x1 = int(round((idx + 1) * step_w)) if idx < n - 1 else w
        if x1 > x0:
            out.append(img.crop((x0, 0, x1, h)))
    return out or [img]


def _save_preview_jpeg(img: Any, preview_path: Path) -> None:
    """Downscale PIL Image to max width 480px and atomically write crisp JPEG."""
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
    rgb.save(tmp, format="JPEG", quality=72, optimize=True)
    os.replace(tmp, preview_path)


def _save_preview_frames(img: Any, preview_path: Path, expected_count: int = 0) -> int:
    """Split preview strip into individual frames (live_preview_0..N-1.jpg) and write representative live_preview.jpg."""
    frames = _split_preview_frames(img, expected_count=expected_count)
    if not frames:
        return 0
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    for idx, fr in enumerate(frames[:4]):
        _save_preview_jpeg(fr, preview_path.parent / f"live_preview_{idx}.jpg")
    for stale_idx in range(len(frames[:4]), 4):
        stale_p = preview_path.parent / f"live_preview_{stale_idx}.jpg"
        try:
            if stale_p.exists():
                stale_p.unlink()
        except OSError:
            pass
    rep_frame = frames[len(frames) // 2] if len(frames) >= 2 else frames[0]
    _save_preview_jpeg(rep_frame, preview_path)
    try:
        _atomic_write_json(
            preview_path.parent / "live_preview_meta.json",
            {"count": len(frames[:4]), "mtime": time.time()},
        )
    except Exception:
        pass
    return len(frames[:4])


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
            exp_cnt = 0
            try:
                lat = payload.get("latents") if isinstance(payload, dict) else payload
                shape = getattr(lat, "shape", None)
                if shape is not None and len(shape) >= 2:
                    exp_cnt = min(int(shape[1]), 4)
            except Exception:
                exp_cnt = 0
            _save_preview_frames(img, preview_path, expected_count=exp_cnt)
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
            timeout=180,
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
            err_tail = enc_err.decode("utf-8", errors="replace").strip()[-300:] if enc_err else ""
            warn_msg = (
                f"⚠️ AI 2x 超分失败（dec_rc={dec_rc}, enc_rc={enc_rc}, frames={idx}），"
                f"已回退保留原分辨率成片。{err_tail}"
            ).strip()
            print(warn_msg, flush=True)
            try:
                _atomic_write_json(
                    status_path,
                    {
                        "stage": "running",
                        "pid": os.getpid(),
                        "step_pct": 99.0,
                        "warning": warn_msg,
                        "message": warn_msg,
                        "elapsed_sec": round(time.time() - t0, 1),
                    },
                )
            except Exception:
                pass
            return False
        os.replace(tmp_sr, mp4_path)
        return True
    except Exception as exc:
        warn_msg = f"⚠️ AI 2x 超分异常（{type(exc).__name__}: {exc}），已回退保留原分辨率成片。"
        print(warn_msg, flush=True)
        try:
            _atomic_write_json(
                status_path,
                {
                    "stage": "running",
                    "pid": os.getpid(),
                    "step_pct": 99.0,
                    "warning": warn_msg,
                    "message": warn_msg,
                    "elapsed_sec": round(time.time() - t0, 1),
                },
            )
        except Exception:
            pass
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


def _write_crash_status(status_path: Path, t0: float, exc: BaseException) -> None:
    with contextlib.suppress(Exception):
        _atomic_write_json(
            status_path,
            {
                "stage": "failed",
                "pid": os.getpid(),
                "code": "WORKER_CRASH",
                "error": f"{type(exc).__name__}: {exc}",
                "elapsed_sec": round(time.time() - t0, 1),
            },
        )


def run_remote_spec(
    spec_path: Path,
    status_path: Path,
    output_path: Path,
    drive_auth_path: Optional[Path] = None,
) -> None:
    t0 = time.time()
    try:
        _run_remote_spec_impl(
            spec_path,
            status_path,
            output_path,
            drive_auth_path=drive_auth_path,
            t0=t0,
        )
    except SystemExit:
        raise
    except BaseException as exc:
        _write_crash_status(status_path, t0, exc)
        raise


def _run_remote_spec_impl(
    spec_path: Path,
    status_path: Path,
    output_path: Path,
    drive_auth_path: Optional[Path] = None,
    *,
    t0: Optional[float] = None,
) -> None:
    if t0 is None:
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
    image_end_val = str(spec.get("image_end", "") or "").strip()
    is_audition = bool(spec.get("is_audition", False))
    target_preset_key = str(spec.get("target_preset_key") or "")
    lock_single_opt = _coerce_bool(spec.get("lock_single_model"), default=None)
    use_32b_te_opt = bool(_coerce_bool(spec.get("use_32b_te"), default=False))
    _ensure_wan2gp(hw, status_path, t0)
    wan2gp_caps = _detect_wan2gp_capabilities(WAN2GP_DIR)
    pro_accel = _ensure_pro_attn_wheels(hw, compute_mode, status_path, t0)
    t4_sparse_accel = _ensure_t4_sparsegp_wheel(hw, compute_mode, status_path, t0)
    sage2_ok = bool(pro_accel.get("sage2_probe_ok", False))
    sparsegp_t4_ok = bool(t4_sparse_accel.get("probe_ok", False))
    plan = resolve_runtime_plan(
        hw,
        preset_key,
        compute_mode=compute_mode,
        use_ref2va=bool(image_refs_list) and not bool(image_end_val),
        is_audition=is_audition,
        target_preset_key=target_preset_key,
        use_32b_te=use_32b_te_opt,
        lock_single_model=lock_single_opt,
        sage2_available=sage2_ok,
        sparsegp_t4_available=sparsegp_t4_ok,
    )
    _write_wgp_config(hw, plan)
    work_dir = spec_path.parent / "wgp_out"
    work_dir.mkdir(parents=True, exist_ok=True)
    preview_path = spec_path.parent / "live_preview.jpg"
    for _pf in [preview_path, spec_path.parent / "live_preview_meta.json"] + [
        spec_path.parent / f"live_preview_{_i}.jpg" for _i in range(4)
    ]:
        try:
            if _pf.exists():
                _pf.unlink()
        except OSError:
            pass
    image_mode_val = int(spec.get("image_mode") or 0)
    batch_size_val = int(spec.get("batch_size") or 1)
    raw_batch_tasks = spec.get("batch_tasks") if isinstance(spec.get("batch_tasks"), list) else []
    # MiniMax-H3 HyperFlow / Flash models reject batch_size > 1 in a single forward pass
    # (Wan2GP transformer.py:895 ValueError). Expand still-image batch_size > 1 into a
    # single-process multi-task queue (batch_size=1 per item, incrementing seed) so the
    # 14B model still loads only once while producing all N distinct candidate images.
    if image_mode_val > 0 and not raw_batch_tasks and batch_size_val > 1:
        base_seed = int(spec.get("seed", 42))
        n_expand = max(1, min(4, batch_size_val))
        raw_batch_tasks = [
            {
                "seed": base_seed + idx,
                "image_mode": image_mode_val,
                "batch_size": 1,
                "num_frames": 1,
            }
            for idx in range(n_expand)
        ]
    env_fbc_raw = os.environ.get("H3_FBC_THRESHOLD", "").strip()
    env_fbc_thr: Optional[float] = None
    if env_fbc_raw:
        try:
            env_fbc_thr = float(env_fbc_raw)
        except ValueError:
            env_fbc_thr = None
    env_ref_comp = os.environ.get("H3_REF_COMPRESSION", "off").strip().lower() or "off"
    env_cache_type = os.environ.get("H3_SKIP_STEPS_CACHE_TYPE", "first_block").strip().lower() or "first_block"
    batch_tasks_built: List[Dict[str, Any]] = []
    if raw_batch_tasks:
        for sub in raw_batch_tasks:
            if not isinstance(sub, dict):
                continue
            sub_refs = list(sub["image_refs"]) if isinstance(sub.get("image_refs"), list) else image_refs_list
            sub_task = build_wan2gp_task(
                scene_lock=str(sub.get("scene_lock", spec.get("scene_lock", ""))),
                action_text=str(sub.get("action_text", spec.get("action_text", ""))),
                preset_key=preset_key,
                num_frames=int(sub.get("num_frames", spec.get("num_frames", 1 if image_mode_val > 0 else 124))),
                seed=int(sub.get("seed", spec.get("seed", 42))),
                soundscape=str(sub.get("soundscape", spec.get("soundscape", ""))),
                image_start=str(sub.get("image_start", spec.get("image_start", ""))),
                image_end=str(sub.get("image_end", image_end_val) or "").strip(),
                image_refs=sub_refs,
                audio_guide=str(sub.get("audio_guide", spec.get("audio_guide", ""))),
                compute_mode=compute_mode,
                hw=hw,
                is_audition=is_audition,
                target_preset_key=target_preset_key,
                image_mode=int(sub.get("image_mode", image_mode_val) or 0),
                batch_size=int(sub.get("batch_size", 1) or 1),
                lock_single_model=_coerce_bool(sub.get("lock_single_model", lock_single_opt), default=None),
                use_32b_te=bool(_coerce_bool(sub.get("use_32b_te", use_32b_te_opt), default=False)),
                act_env=str(sub.get("act_env", spec.get("act_env", "")) or ""),
                sage2_available=sage2_ok,
                sparsegp_t4_available=sparsegp_t4_ok,
                first_block_cache_threshold=sub.get("first_block_cache_threshold", spec.get("first_block_cache_threshold", env_fbc_thr)),
                skip_steps_cache_type=str(sub.get("skip_steps_cache_type", spec.get("skip_steps_cache_type", env_cache_type)) or "first_block"),
                wan2gp_caps=wan2gp_caps,
                ref_compression=str(sub.get("ref_compression", spec.get("ref_compression", env_ref_comp)) or "off"),
            )
            batch_tasks_built.append(sub_task)
    task = (
        batch_tasks_built[0]
        if batch_tasks_built
        else build_wan2gp_task(
            scene_lock=str(spec.get("scene_lock", "")),
            action_text=str(spec.get("action_text", "")),
            preset_key=preset_key,
            num_frames=int(spec.get("num_frames", 124)),
            seed=int(spec.get("seed", 42)),
            soundscape=str(spec.get("soundscape", "")),
            image_start=str(spec.get("image_start", "")),
            image_end=image_end_val,
            image_refs=image_refs_list,
            audio_guide=str(spec.get("audio_guide", "")),
            compute_mode=compute_mode,
            hw=hw,
            is_audition=is_audition,
            target_preset_key=target_preset_key,
            image_mode=image_mode_val,
            batch_size=batch_size_val,
            lock_single_model=lock_single_opt,
            use_32b_te=use_32b_te_opt,
            act_env=str(spec.get("act_env", "") or ""),
            sage2_available=sage2_ok,
            sparsegp_t4_available=sparsegp_t4_ok,
            first_block_cache_threshold=spec.get("first_block_cache_threshold", env_fbc_thr),
            skip_steps_cache_type=str(spec.get("skip_steps_cache_type", env_cache_type) or "first_block"),
            wan2gp_caps=wan2gp_caps,
            ref_compression=str(spec.get("ref_compression", env_ref_comp) or "off"),
        )
    )
    task_file = spec_path.parent / "wgp_task.json"
    _atomic_write_json(task_file, batch_tasks_built if len(batch_tasks_built) > 1 else task)
    two_phase = int(task.get("guidance_phases", 1)) >= 2

    # Optional Google Drive checkpoint restore (non-fatal fallback to HuggingFace; skipped in checkpoint_only tier)
    init_pct = 9.0
    init_msg = f"已就绪 {hw.get('gpu_name')} · {plan.get('strategy_summary') or '准备加载模型'}..."
    if pro_accel.get("sparsegp_ready") or pro_accel.get("sagegp_ready"):
        init_msg += f"（⚡ {pro_accel.get('notes')}）"
    elif sparsegp_t4_ok:
        init_msg += f"（⚡ SparseGP T4 sm_75: {t4_sparse_accel.get('notes')}）"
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
    _img_exts = {".png", ".jpg", ".jpeg", ".webp"}
    before_imgs = {p.resolve() for p in work_dir.rglob("*") if p.is_file() and p.suffix.lower() in _img_exts}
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
            try:
                rc = proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
                _atomic_write_json(
                    status_path,
                    {
                        "stage": "failed",
                        "code": "WGP_WAIT_TIMEOUT",
                        "error": "Wan2GP 子进程在输出结束后超时未退出（>60s），已强制终止",
                        "hardware": hw,
                        "elapsed_sec": round(time.time() - t0, 1),
                    },
                )
                raise SystemExit(124)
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

    if image_mode_val > 0:
        after_imgs = sorted(
            [
                p for p in work_dir.rglob("*")
                if p.is_file() and p.suffix.lower() in _img_exts and p.resolve() not in before_imgs and not p.name.startswith("tmp")
            ],
            key=lambda p: (p.stat().st_mtime, p.name),
        )
        if not after_imgs:
            after_imgs = sorted(
                [p for p in work_dir.rglob("*") if p.is_file() and p.suffix.lower() in _img_exts and not p.name.startswith("tmp")],
                key=lambda p: (p.stat().st_mtime, p.name),
            )
        if not after_imgs:
            _atomic_write_json(
                status_path,
                {
                    "stage": "failed",
                    "code": "NO_OUTPUT",
                    "error": "静图推理结束但未输出图片文件。",
                    "hardware": hw,
                    "elapsed_sec": round(time.time() - t0, 1),
                },
            )
            raise SystemExit(3)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        expected_imgs = (
            sum(max(1, int(t.get("batch_size") or 1)) for t in batch_tasks_built)
            if batch_tasks_built
            else max(1, batch_size_val)
        )
        max_save_imgs = min(32, max(4, expected_imgs))
        saved_imgs: List[str] = []
        for idx_i, src_img in enumerate(after_imgs[:max_save_imgs]):
            dst_img = output_path.parent / f"still_{idx_i:02d}.png"
            tmp_img = dst_img.with_suffix(".tmp.png")
            try:
                from PIL import Image
                with Image.open(src_img) as im_obj:
                    im_obj.convert("RGB").save(tmp_img, format="PNG")
            except Exception:
                shutil.copy2(src_img, tmp_img)
            os.replace(tmp_img, dst_img)
            saved_imgs.append(str(dst_img))
        tmp_primary = output_path.with_suffix(".tmp.png")
        shutil.copy2(saved_imgs[0], tmp_primary)
        os.replace(tmp_primary, output_path)
        _atomic_write_json(
            status_path,
            {
                "stage": "done",
                "hardware": hw,
                "output_path": str(output_path),
                "output_images": saved_imgs,
                "size_bytes": output_path.stat().st_size,
                "elapsed_sec": round(time.time() - t0, 1),
            },
        )
        return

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
    post_upscale_warning = ""
    if bool(plan.get("post_upscale_2x")) or (bool(spec.get("post_upscale_2x")) and not plan.get("spatial_upsampling")):
        if not _run_realesrgan_2x_postpass(output_path, status_path, t0):
            post_upscale_warning = "⚠️ AI 2x 超分后处理未成功，已保留原分辨率输出。"
            print(post_upscale_warning, flush=True)
    drive_out_fid = ""
    if drive_auth:
        try:
            drive_out_fid = _drive_backup_job_output(drive_auth, output_path)
        except Exception:
            drive_out_fid = ""
    done_payload: Dict[str, Any] = {
        "stage": "done",
        "hardware": hw,
        "output_path": str(output_path),
        "size_bytes": output_path.stat().st_size,
        "drive_output_file_id": drive_out_fid,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    if post_upscale_warning:
        done_payload["warning"] = post_upscale_warning
        done_payload["post_upscale_2x_ok"] = False
    _atomic_write_json(status_path, done_payload)


def resolve_prewarm_ckpt_targets(
    preset_key: str,
    target_gpu: str = "A100",
    *,
    high_mem: bool = False,
    audition_preset: str = "balanced",
) -> Dict[str, Any]:
    """Resolve full HF checkpoint union needed across audition (FL2VA) and production (Ref2VA) for a target GPU/preset."""
    gpu_up = str(target_gpu or "A100").strip().upper()
    p_key = preset_key if preset_key in PRESET_MAP else "quality_480p"
    aud_key = str(audition_preset or "balanced").strip().lower()
    if aud_key not in PRESET_MAP:
        aud_key = "balanced"
    sim_vram_map = {"T4": 15360, "L4": 23034, "A100": 81920 if high_mem else 40960, "G4": 96000, "H100": 81920}
    sim_ram_map = {"T4": 13.0, "L4": 53.0 if high_mem else 24.0, "A100": 167.0 if high_mem else 83.0, "G4": 96.0, "H100": 167.0}
    sim_hw = resolve_hardware_profile(
        gpu_name=f"NVIDIA {gpu_up}",
        vram_mb=sim_vram_map.get(gpu_up, 40960),
        ram_gb=sim_ram_map.get(gpu_up, 83.0),
    )
    compute_mode = "free" if gpu_up == "T4" else "pro"
    plan_ref = resolve_runtime_plan(sim_hw, p_key, compute_mode=compute_mode, use_ref2va=True)
    plan_fl = resolve_runtime_plan(sim_hw, p_key, compute_mode=compute_mode, use_ref2va=False)
    plan_aud = resolve_runtime_plan(
        sim_hw,
        aud_key,
        compute_mode=compute_mode,
        use_ref2va=False,
        is_audition=True,
        target_preset_key=p_key,
    )

    rel_paths: List[str] = []

    def _add(rel: str) -> None:
        if rel and rel not in rel_paths:
            rel_paths.append(rel)

    for pl in (plan_ref, plan_fl, plan_aud):
        backbone = str(pl.get("backbone_family") or "14b")
        mtype = str(pl.get("model_type") or "")
        cfg_tokens = {tok.strip().lower() for tok in str(pl.get("config") or "").split(",") if tok.strip()}
        spatial_up = str(pl.get("spatial_upsampling") or "").lower()

        # 1. Transformer backbone (14B HyperFlow vs 20B Pruned / PDD, covering both Ref2VA and FL2VA)
        if backbone == "20b":
            if "ref2va" in mtype:
                _add("MiniMax-H3-Ref2VA-pruned_rank8_int8_convrot.safetensors")
                if "pdd" in mtype:
                    _add("loras/minimax_h3_ref2va_pdd_8step_lora_bf16.safetensors")
            else:
                _add("MiniMax-H3-FL2VA-pruned_rank8_int8_convrot.safetensors")
                if "pdd" in mtype:
                    _add("loras/minimax_h3_fl2va_pdd_8step_lora_bf16.safetensors")
        else:
            if "ref2va" in mtype:
                _add("MiniMax-H3-Ref2VA-HyperFlow-Flash-14B_int8_convrot.safetensors")
            else:
                _add("MiniMax-H3-FL2VA-HyperFlow-Flash-14B_int8_convrot.safetensors")

        # 2. Text encoder (32B Q4 vs distilled 4B)
        if "gguf_q4_k_m" in cfg_tokens:
            _add("Qwen3-VL-32B-Instruct/qwen3vl-32B-MiniMax-H3-Q4_K_M.gguf")
        else:
            _add("P-H3-Image-Qwen3-VL-4B/P-H3-Image-Qwen3-VL-4B_int8_convrot.safetensors")

        # 3. Video VAE (X2-Detail BF16/INT8 vs Sol/LightVAE/INT8)
        if spatial_up.startswith("h3_vae"):
            if "bf16" in cfg_tokens:
                _add("minimax_h3/MiniMax-H3-X2-Detail-v1.safetensors")
            else:
                _add("minimax_h3/MiniMax-H3-X2-Detail-v1_int8_convrot.safetensors")
        elif "sol_int8" in cfg_tokens:
            _add("minimax_h3/minimax_h3_sol_vae_int8_convrot.safetensors")
        elif "lightvae_int8" in cfg_tokens:
            _add("minimax_h3/minimax_h3_lightvae_lite_int8_convrot.safetensors")
        else:
            _add("minimax_h3/minimax_h3_video_vae_int8_convrot.safetensors")

        # 4. Activated LoRAs
        for lora_url in (pl.get("activated_loras") or []):
            u = str(lora_url or "").strip()
            if u:
                fname = u.rsplit("/", 1)[-1]
                _add(f"loras/{fname}")

    # 5. Audio VAE (shared)
    _add("MiniMax-H3-audio_vae_fp32.safetensors")

    items: List[Dict[str, str]] = [
        {"rel_path": rel, "hf_url": _infer_hf_url_for_ckpt(rel)}
        for rel in rel_paths
    ]

    return {
        "preset_key": p_key,
        "audition_preset": aud_key,
        "target_gpu": gpu_up,
        "high_mem": bool(high_mem),
        "strategy_summary": str(plan_ref.get("strategy_summary") or ""),
        "items": items,
    }


def _download_hf_file_to_ckpt(hf_url: str, dst_path: Path, progress_cb: Optional[Callable[[int, int], None]] = None) -> int:
    """Download a single HF weight to dst_path using huggingface_hub (hf_xet) when available, else streaming urllib."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    m = re.match(r"^https://huggingface\.co/([^/]+/[^/]+)/resolve/main/(.+)$", hf_url)
    if m:
        repo_id, filename = m.group(1), m.group(2)
        try:
            from huggingface_hub import hf_hub_download  # type: ignore
            downloaded = hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                local_dir=str(dst_path.parent if "/" not in filename else dst_path.parents[filename.count("/")]),
            )
            p_dl = Path(downloaded)
            if p_dl.is_file():
                if p_dl.resolve() != dst_path.resolve():
                    shutil.copy2(p_dl, dst_path)
                return dst_path.stat().st_size
        except Exception:
            pass

    tmp_p = dst_path.with_suffix(dst_path.suffix + ".hfpart")
    req = urllib.request.Request(hf_url, headers={"User-Agent": "ColabMiniMaxH3Studio/2.0"})
    written = 0
    try:
        with urllib.request.urlopen(req, timeout=180) as resp, open(tmp_p, "wb") as out_f:
            total = int(resp.headers.get("Content-Length") or 0)
            while True:
                buf = resp.read(4 * 1024 * 1024)
                if not buf:
                    break
                out_f.write(buf)
                written += len(buf)
                if progress_cb:
                    progress_cb(written, total)
        os.replace(tmp_p, dst_path)
        return written
    finally:
        with contextlib.suppress(OSError):
            if tmp_p.exists():
                tmp_p.unlink()


def run_drive_prewarm(
    *,
    target_preset: str,
    target_gpu: str,
    high_mem: bool,
    drive_auth_path: Path,
    ckpts_dir: Path,
    status_path: Path,
    check_updates: bool = True,
    audition_preset: str = "balanced",
) -> Dict[str, Any]:
    """0-CCU Free CPU pre-warming: download only missing/outdated HF weights for target preset/GPU into ckpts_dir."""
    t0 = time.time()
    auth_obj = _consume_drive_auth(drive_auth_path)
    if not auth_obj:
        res = {"ok": False, "error": "missing drive auth"}
        _atomic_write_json(status_path, {"stage": "failed", "error": res["error"], "elapsed_sec": round(time.time() - t0, 1)})
        return res
    if not bool(auth_obj.get("allow_ckpt_cache", True)):
        res = {"ok": False, "error": "所选网盘处于轻量断点模式（剩余空间 <60GB），不支持 5TB 模型权重预热"}
        _atomic_write_json(status_path, {"stage": "failed", "error": res["error"], "elapsed_sec": round(time.time() - t0, 1)})
        return res

    plan_info = resolve_prewarm_ckpt_targets(target_preset, target_gpu, high_mem=high_mem, audition_preset=audition_preset)
    items = plan_info["items"]
    helper = _DriveRestHelper(auth_obj)
    manifest, _ = helper.load_manifest()
    files_meta = manifest.get("files") if isinstance(manifest.get("files"), dict) else {}

    missing: List[Dict[str, str]] = []
    skipped: List[str] = []
    for it in items:
        rel = it["rel_path"]
        url = it["hf_url"]
        entry = files_meta.get(rel) if isinstance(files_meta.get(rel), dict) else None
        if entry and entry.get("file_id") and int(entry.get("size") or 0) > 0:
            if check_updates and url:
                remote_etag, remote_size = _probe_hf_head(url)
                cached_etag = str(entry.get("hf_etag") or "")
                cached_size = int(entry.get("size") or 0)
                if (remote_etag and cached_etag and remote_etag != cached_etag) or (remote_size > 0 and remote_size != cached_size):
                    missing.append(it)
                    continue
            skipped.append(rel)
        else:
            missing.append(it)

    ckpts_dir.mkdir(parents=True, exist_ok=True)
    downloaded: List[str] = []
    failed: List[Dict[str, str]] = []
    total_missing = len(missing)

    _atomic_write_json(
        status_path,
        {
            "stage": "running",
            "step_pct": 10.0,
            "message": f"🔍 0-CCU 预热扫描完成（含试镜 FL2VA + 正片 Ref2VA 与全部所需 VAE）：已缓存 {len(skipped)} 个，待拉取 {total_missing} 个（{target_gpu} / {target_preset}）",
            "skipped_count": len(skipped),
            "missing_count": total_missing,
            "elapsed_sec": round(time.time() - t0, 1),
        },
    )

    for idx, it in enumerate(missing, 1):
        rel = it["rel_path"]
        url = it["hf_url"]
        dst = (ckpts_dir / rel).resolve()
        if not dst.is_relative_to(ckpts_dir.resolve()):
            continue
        base_pct = 10.0 + 70.0 * ((idx - 1) / max(1, total_missing))
        _atomic_write_json(
            status_path,
            {
                "stage": "running",
                "step_pct": round(base_pct, 1),
                "message": f"⬇️ [{idx}/{total_missing}] 0-CCU CPU 拉取 {Path(rel).name}...",
                "elapsed_sec": round(time.time() - t0, 1),
            },
        )
        try:
            _download_hf_file_to_ckpt(url, dst)
            downloaded.append(rel)
        except Exception as exc:
            failed.append({"rel_path": rel, "error": str(exc)[:160]})

    result = {
        "ok": len(failed) == 0 or len(downloaded) > 0,
        "preset_key": plan_info["preset_key"],
        "target_gpu": plan_info["target_gpu"],
        "downloaded": downloaded,
        "skipped": skipped,
        "failed": failed,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    if not result["ok"]:
        err_summary = "; ".join(f"{Path(it['rel_path']).name}: {it['error']}" for it in failed[:3])
        _atomic_write_json(
            status_path,
            {
                "stage": "failed",
                "error": f"CPU 模型拉取全部失败：{err_summary}" if err_summary else "CPU 模型拉取失败",
                "result": result,
                "elapsed_sec": round(time.time() - t0, 1),
            },
        )
        return result

    _atomic_write_json(
        status_path,
        {
            "stage": "done",
            "step_pct": 85.0,
            "message": f"✅ CPU 拉取完成：新增 {len(downloaded)} 个，跳过已缓存 {len(skipped)} 个，准备同步至 5TB 网盘...",
            "result": result,
            "elapsed_sec": round(time.time() - t0, 1),
        },
    )
    return result


_DIRECTOR_BEAT_MARKER_RE = re.compile(
    r"(?:\[\s*(?:拍\s*\d+|beat\s*\d+|window\s*\d+|\d+(?:\.\d+)?\s*[-~～至]\s*\d+(?:\.\d+)?\s*s?)\s*\]"
    r"|【\s*(?:拍\s*\d+|\d+(?:\.\d+)?\s*[-~～至]\s*\d+(?:\.\d+)?\s*s?)\s*】)",
    re.IGNORECASE,
)


def build_director_messages(
    idea: str,
    duration_sec: int,
    pacing_mode: str,
    num_acts: int,
    beats_per_act: int,
    existing_scene_lock: str = "",
    *,
    existing_acts: Optional[Sequence[str]] = None,
    lint_issues: Optional[Sequence[str]] = None,
    compute_mode: str = "free",
    use_storyboard: bool = False,
    director_mode: str = "generate",
) -> List[Dict[str, str]]:
    """Build chat messages for the 0-CCU CPU uncensored AI director storyboard advisor."""
    n_acts = max(1, int(num_acts))
    n_beats = max(1, int(beats_per_act))
    dur_s = max(5, int(duration_sec or 15))
    pm_key = str(pacing_mode or "narrative").strip().lower()
    cm_key = str(compute_mode or "free").strip().lower()
    dm_key = str(director_mode or "generate").strip().lower()
    act_sec = max(5, round(dur_s / n_acts))
    is_free_continuous = (cm_key != "pro") and (not bool(use_storyboard))

    if n_beats > 1:
        step = max(1, round(act_sec / n_beats))
        example_tags = []
        for bi in range(n_beats):
            s0 = bi * step
            s1 = act_sec if bi == n_beats - 1 else (bi + 1) * step
            example_tags.append(f"[{s0}-{s1}s] 统一景别连续运镜+落地持续动作")
        acts_rule = (
            f"2. acts：JSON 字符串数组，长度必须严格等于 {n_acts}。"
            f"当前为连续滑窗模式（每幕 {n_beats} 拍），每条必须使用 ` || ` 分隔并带时间拍标记，"
            f"格式如：`{' || '.join(example_tags)}`。"
            "同一幕内必须保持统一景别平滑推拉跟移（严禁在同一幕里从广角猛切特写再猛切全景），每一拍保持持续动力学运动，绝不中途停顿。"
        )
    else:
        shot_continuity_rule = (
            "当前为 Free T4 单模型（FL2VA-14B）尾帧连拍模式：相邻各幕必须保持相近景别与连续机位（例如全程 Medium full shot 跟拍），"
            "严禁跨幕硬跳景别（如 Wide shot 突然跳 Tight close-up 或 Over-the-shoulder），以免首秒闪切后定格；"
            if is_free_continuous
            else "必须显式写出景别（如 Medium full shot / Close-up）与自然运镜（方向+幅度+速度，如 The camera tracks left at fast speed），"
        )
        acts_rule = (
            f"2. acts：JSON 字符串数组，长度必须严格等于 {n_acts}（当前为 fast_cut {act_sec}s/镜 独立单窗快切模式）。"
            "严格遵守 MiniMax-H3 硬约束：每一镜只写 1 个贯穿整段 5 秒的持续主导动作（One dominant action per shot, continuous throughout the clip），"
            f"{shot_continuity_rule}"
            "严禁只写 1 秒瞬时姿势（如 raises hand / opens eyes / nods / 抬手 / 睁眼），必须搭配持续走位或平滑运镜；"
            "强烈推荐用简洁流畅的英文书写每一镜（仅对白保留原语种），画面全程保持自然连续运动。"
        )

    few_shot_hint = (
        '参考输出范例（仅示意结构与节奏）：{"scene_lock": "High-budget 2D anime cinema, 16:9 widescreen. Silver-haired agile runner in black-and-red techwear jacket on a rain-slicked neon rooftop at night.", '
        '"acts": ["Medium full shot keeping feet grounded. She sprints steadily forward across wet concrete, rain spraying off her boots as her jacket billows. Smooth tracking camera pulls backward ahead of her at steady speed."], '
        '"soundscape": "Heavy night rain on concrete, brisk tactical footsteps splashing puddles, pulsing synth bass."}'
    )

    system_prompt = (
        "你是专业 MiniMax-H3 视频导演与分镜编剧，输出可直接执行的 JSON 分镜剧本。\n"
        "严格遵守以下输出契约，只输出一个合法 JSON 对象，不要附加任何解释或多余前后缀：\n"
        '{"scene_lock": "...", "acts": ["..."], "soundscape": "..."}\n\n'
        "字段规范：\n"
        "1. scene_lock：120~250 字（推荐简洁英文或清晰中文），仅描述全程不变的主角外貌特征、发型穿搭、画风、画幅比例（明确写 16:9 或 9:16）与固定场景基调；"
        "切勿把多种冲突场景同时写进全局锁，严禁出现静止生图词（如「静止画面」「静态海报」「照片定格」「still photo」「static image」）。\n"
        f"{acts_rule}\n"
        "3. 防冻结与物理真实铁律（至关重要）：\n"
        "   - 严禁出现任何静止/冻结诱发词：「定格」「停住」「收力停住」「对峙」「并肩站立」「平稳收尾」「原地不动」「freeze」「hold still」「standing still」；"
        "哪怕是结尾镜头也必须保持镜头缓移、呼吸起伏、衣摆/发丝/光影持续流动。\n"
        "   - 严禁出现违背重力的浮空打斗词：「腾空」「半空连招」「空中翻转」「倒悬」「悬浮打斗」「mid-air combo」；"
        "动作戏必须双脚贴地发力（箭步突进、贴地滑步、格挡反击、扫腿转身）。\n"
        "   - 严禁使用「一直」「反复」「缓缓」「原地」等循环滞缓词，确保起承转合推进清晰。\n"
        "4. soundscape：纯英文（ASCII English only）环境音、动作音效与音乐节奏描述，1~2 句。\n"
        f"{few_shot_hint}"
    )

    clean_acts = [str(a or "").strip() for a in (existing_acts or []) if str(a or "").strip()]
    clean_issues = [str(x or "").strip() for x in (lint_issues or []) if str(x or "").strip()]
    is_optimize = dm_key == "optimize" or bool(clean_acts)

    user_lines = [
        f"任务模式：{'优化润色已有剧本（保留原剧情与主角核心意图，重点消除冻结/景别跳变/瞬时姿势风险）' if is_optimize else '根据创意从零生成分镜剧本'}",
        f"创意需求：{str(idea or '').strip() or '基于已有剧本草稿优化动作连贯性与镜头语言'}",
        f"目标总时长：{dur_s} 秒（运行模式：{cm_key}，{'尾帧连拍' if is_free_continuous else '分镜/多模型切镜'}）",
        f"分镜节奏模式：{pm_key}（共 {n_acts} 幕/镜，每幕 {n_beats} 拍）",
    ]
    clean_lock = str(existing_scene_lock or "").strip()
    if clean_lock:
        user_lines.append(f"已有场景锁定参考（保留核心设定并优化至 120~250 字）：{clean_lock}")
    if clean_acts:
        user_lines.append("用户当前各幕草稿（请在此基础上逐幕优化并严格保持输出幕数）：")
        for idx_a, txt_a in enumerate(clean_acts, start=1):
            user_lines.append(f"  第 {idx_a} 幕草稿：{txt_a}")
    if clean_issues:
        user_lines.append("体检发现以下必须修复的问题：")
        for iss in clean_issues[:8]:
            user_lines.append(f"  - {iss}")
    user_lines.append("请严格按 JSON 格式返回 scene_lock、acts（长度严格匹配）与纯英文 soundscape。")

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": "\n".join(user_lines)},
    ]


def _extract_json_object(raw_text: str) -> Dict[str, Any]:
    """Tolerantly extract a JSON object from markdown ```json fences or outermost {...}."""
    text = str(raw_text or "").strip()
    if not text:
        raise ValueError("导演模型返回内容为空")
    # Strip Qwen3/reasoning <think>...</think> blocks so draft braces inside reasoning never break JSON extraction
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", text, flags=re.IGNORECASE).strip()
    if cleaned:
        text = cleaned

    candidates: List[str] = []
    for m in re.finditer(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE):
        blk = m.group(1).strip()
        if blk:
            candidates.append(blk)

    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidates.append(text[first_brace : last_brace + 1].strip())
    candidates.append(text)

    last_err: Optional[Exception] = None
    for cand in candidates:
        for attempt in (cand, re.sub(r",\s*([}\]])", r"\1", cand)):
            try:
                obj = json.loads(attempt)
                if isinstance(obj, dict):
                    return obj
            except Exception as exc:
                last_err = exc
    raise ValueError(f"无法解析导演模型 JSON 输出：{last_err or 'invalid json'}")


def parse_director_json(raw_text: str, num_acts: int, beats_per_act: int) -> Dict[str, Any]:
    """Parse and normalize director JSON output to {scene_lock, acts, soundscape}."""
    n_acts = max(1, int(num_acts))
    n_beats = max(1, int(beats_per_act))
    cleaned_raw = re.sub(r"<think>[\s\S]*?</think>", "", str(raw_text or ""), flags=re.IGNORECASE).strip()
    obj = _extract_json_object(cleaned_raw)

    scene_lock = str(obj.get("scene_lock") or "").strip()
    raw_acts = obj.get("acts")
    parsed_acts: List[str] = []
    if isinstance(raw_acts, list):
        for item in raw_acts:
            if isinstance(item, dict):
                s = str(item.get("action") or item.get("text") or item.get("description") or "").strip()
                if not s:
                    s = " ".join(str(v).strip() for v in item.values() if str(v).strip())
            else:
                s = str(item or "").strip()
            if s:
                parsed_acts.append(re.sub(r"[\r\n]+", " ", s).strip())
    elif isinstance(raw_acts, str) and raw_acts.strip():
        parsed_acts = [ln.strip() for ln in re.split(r"[\r\n]+", raw_acts) if ln.strip()]

    if len(parsed_acts) > n_acts:
        parsed_acts = parsed_acts[:n_acts]
    degraded_acts: List[int] = []
    while len(parsed_acts) < n_acts:
        idx = len(parsed_acts) + 1
        degraded_acts.append(idx)
        if parsed_acts:
            base = parsed_acts[-1].split("||")[-1].strip()
            base = _DIRECTOR_BEAT_MARKER_RE.sub("", base).strip()
            parsed_acts.append(f"承接上一镜动作推进至第 {idx} 镜新景别与终态：{base[:80] or '主体转向镜头完成收尾动作'}")
        else:
            parsed_acts.append(f"中景跟拍主体完成第 {idx} 镜核心落地动作并顺势推进，衣摆与光线持续流动")

    normalized_acts: List[str] = []
    for item in parsed_acts:
        text_item = re.sub(r"[\r\n]+", " ", str(item or "").strip()).strip()
        if n_beats > 1:
            has_explicit = ("||" in text_item) or (len(_DIRECTOR_BEAT_MARKER_RE.findall(text_item)) >= 2)
            if not has_explicit:
                beats = split_action_into_beats(text_item, n_beats)
                text_item = " || ".join(beats)
        normalized_acts.append(text_item)

    raw_envs = obj.get("act_envs")
    parsed_envs: List[str] = []
    if isinstance(raw_envs, list):
        for item in raw_envs[:n_acts]:
            parsed_envs.append(re.sub(r"[\r\n]+", " ", str(item or "").strip()).strip())
        if any(parsed_envs):
            while len(parsed_envs) < n_acts:
                parsed_envs.append("")
        else:
            parsed_envs = []

    raw_transitions = obj.get("story_transitions")
    parsed_transitions: List[str] = []
    if isinstance(raw_transitions, list):
        for item in raw_transitions:
            txt = re.sub(r"[\r\n]+", " ", str(item or "").strip()).strip()
            if txt:
                parsed_transitions.append(txt)

    soundscape = str(obj.get("soundscape") or "").strip() or "Clean natural ambient sound matching the scene."
    return {
        "scene_lock": scene_lock,
        "story_transitions": parsed_transitions,
        "acts": normalized_acts,
        "act_envs": parsed_envs,
        "soundscape": soundscape,
        "degraded_acts": degraded_acts,
    }


def build_vision_director_messages(
    *,
    image_data_uri: str = "",
    image_data_uris: Optional[Sequence[str]] = None,
    image_count: int = 1,
    multi_ref_mode: str = "single",
    num_acts: int = 1,
    beats_per_act: int = 1,
    duration_sec: int = 15,
    pacing_mode: str = "fast_cut",
    compute_mode: str = "free",
    user_hint: str = "",
) -> List[Dict[str, Any]]:
    """Build multimodal chat messages for vision director script ideation (single, native multi-image, or contact sheet)."""
    uris: List[str] = [str(u).strip() for u in (image_data_uris or []) if str(u or "").strip()]
    if not uris and str(image_data_uri or "").strip():
        uris = [str(image_data_uri).strip()]

    n_acts = max(1, int(num_acts))
    n_imgs = max(1, int(image_count))
    n_beats = max(1, int(beats_per_act))
    mr_mode = str(multi_ref_mode or "single").strip().lower()
    if n_imgs <= 1:
        mr_mode = "single"
    elif mr_mode not in {"chain", "pairs"}:
        mr_mode = "chain"

    def _build_anchor_schedule(n_images: int, total_acts: int, mode: str) -> Tuple[str, int]:
        if mode == "pairs":
            segs = [(2 * i + 1, 2 * i + 2) for i in range(max(1, n_images // 2))]
        else:
            segs = [(i + 1, i + 2) for i in range(max(1, n_images - 1))]
        n_segs = len(segs)
        if total_acts <= n_segs:
            parts = [f"Act {i + 1}: #{segs[i][0]}->#{segs[i][1]}" for i in range(total_acts)]
            return ", ".join(parts), total_acts
        base = total_acts // n_segs
        rem = total_acts % n_segs
        parts = []
        cursor = 1
        for idx_s, (a_idx, b_idx) in enumerate(segs):
            span = base + (1 if idx_s < rem else 0)
            end_act = cursor + span - 1
            if span == 1:
                parts.append(f"Act {cursor}: #{a_idx}->#{b_idx}")
            else:
                parts.append(f"Acts {cursor}-{end_act}: progressive story & transition bridging #{a_idx}->#{b_idx}")
            cursor = end_act + 1
        return "; ".join(parts), n_segs

    n_transitions = 0
    if mr_mode == "single":
        panel_instruction = (
            f"You are given 1 uploaded reference image. Carefully observe the exact subject appearance "
            f"(hair, face, outfit, accessories), art style, lighting, and setting in the image. "
            f"Lock those invariant visual details into scene_lock, and write {n_acts} continuous MiniMax-H3 "
            f"video acts starting naturally from this exact frame."
        )
    elif mr_mode == "pairs":
        pair_desc, n_transitions = _build_anchor_schedule(n_imgs, n_acts, "pairs")
        media_desc = (
            f"{n_imgs} separate numbered images (#1 to #{n_imgs})"
            if len(uris) == n_imgs and len(uris) > 1
            else (
                f"{len(uris)} numbered contact sheets showing {n_imgs} images (#1 to #{n_imgs})"
                if len(uris) > 1
                else f"a numbered contact sheet of {n_imgs} images (#1 to #{n_imgs})"
            )
        )
        panel_instruction = (
            f"You are given {media_desc} in PAIRS mode to create a {int(duration_sec or 15)}s ({n_acts}-act) story. "
            f"Transition schedule: {pair_desc}. "
            f"STEP 1 (story_transitions): For EACH pair (#a->#b), explicitly analyze (a) visual delta in pose, expression, framing, and lighting from #a to #b, "
            f"(b) the causal plot beat explaining how the story moves from #a to #b, and (c) the exact camera/motion transition bridging them. "
            f"STEP 2 (acts & act_envs): Write exactly {n_acts} concrete video acts fulfilling that transition schedule with smooth intermediate progression "
            f"(when multiple acts bridge one pair, build escalating beats so the first act starts at #a, middle acts advance the plot/motion, and the final act arrives naturally at #b)."
        )
    else:
        chain_desc, n_transitions = _build_anchor_schedule(n_imgs, n_acts, "chain")
        media_desc = (
            f"{n_imgs} separate sequential images (#1 to #{n_imgs})"
            if len(uris) == n_imgs and len(uris) > 1
            else (
                f"{len(uris)} numbered contact sheets showing {n_imgs} sequential images (#1 to #{n_imgs})"
                if len(uris) > 1
                else f"a numbered contact sheet of {n_imgs} sequential images (#1 to #{n_imgs})"
            )
        )
        panel_instruction = (
            f"You are given {media_desc} in CHAIN mode to create a continuous {int(duration_sec or 15)}s ({n_acts}-act) narrative. "
            f"Story & transition schedule: {chain_desc}. "
            f"STEP 1 (story_transitions): Before writing acts, compare EVERY adjacent pair (#1->#2, #2->#3, ...) and write one clear analysis per transition: "
            f"(a) exact visual differences (subject pose/expression/outfit, camera angle/distance, setting/lighting), "
            f"(b) causal story motivation linking the two frames into one coherent plot, and "
            f"(c) the exact physical action + camera transition (e.g. dolly, pan, match-cut, lighting shift) bridging them. "
            f"STEP 2 (acts & act_envs): Write exactly {n_acts} sequential acts executing those transitions seamlessly "
            f"(when multiple acts span #a->#b, break the bridge into progressive multi-shot story beats that start at #a, develop continuously, and land on #b)."
        )

    beat_rule = (
        f"Each act in `acts` must be a 4-beat timeline separated by ` || ` (e.g. `[0-4s] ... || [4-8s] ...`)."
        if n_beats > 1
        else "Each act in `acts` must be ONE concise English paragraph (35-65 words) with ONE continuous grounded dominant action + smooth camera movement (never 1-second static poses)."
    )

    example_acts = [
        "Medium full shot tracking beside her as she walks briskly along a sunlit coastal pier toward a red lighthouse, sea breeze lifting her coat hem while the camera glides smoothly forward."
    ]
    example_envs = ["Sunlit coastal wooden pier with blue ocean waves and red lighthouse"]
    if n_acts >= 2:
        example_acts.append(
            "Medium shot continuing smoothly as she reaches the lighthouse steps, turning toward the golden horizon while gulls cross behind her and the camera arcs gently right."
        )
        example_envs.append("Golden-hour lighthouse stone steps overlooking glowing ocean")
    if n_acts >= 3:
        example_acts.append(
            "Medium full shot pulling back slowly as dusk settles, warm lantern light glowing on her coat while she climbs the coastal path with steady stride."
        )
        example_envs.append("Twilight coastal path with warm lantern glow and deep blue sky")
    example_obj: Dict[str, Any] = {
        "scene_lock": "Crisp 2D anime cinema, 16:9. Young woman with short dark hair in a cream trench coat carrying a leather satchel.",
    }
    if n_transitions > 0:
        example_obj["story_transitions"] = [
            "#1->#2: Subject moves from pier railing to lighthouse steps as sunlight warms; smooth forward tracking shot bridges her brisk walk into an upward arc."
        ]
    example_obj["acts"] = example_acts
    example_obj["act_envs"] = example_envs
    example_obj["soundscape"] = "Gentle ocean waves, seabirds calling, soft footsteps on wooden planks."
    example_json_str = json.dumps(example_obj, ensure_ascii=False)

    schema_keys = (
        "scene_lock (string), story_transitions (list of concise transition analysis strings, one per panel bridge), "
        "acts (list of strings), act_envs (list of short English setting strings), soundscape (English string)"
        if n_transitions > 0
        else "scene_lock (string), acts (list of strings), act_envs (list of short English setting strings), soundscape (English string)"
    )
    system_prompt = (
        "You are an expert MiniMax-H3 video director with vision. Inspect the image(s) carefully and return "
        f"STRICT JSON with keys: {schema_keys}.\n"
        "Rules:\n"
        "1. NEVER use placeholder strings like 'scene_lock' or 'None'. Describe real visual details visible in the image(s).\n"
        f"2. `acts` MUST contain EXACTLY {n_acts} distinct strings and `act_envs` MUST contain EXACTLY {n_acts} short strings. Do NOT return only 1 item when {n_acts} are requested.\n"
        f"3. {beat_rule}\n"
        "4. Anti-freeze rule: NEVER use words like freeze, hold still, standing still, static image, still photo, mid-air combo. Keep hair, clothes, light, or camera moving smoothly.\n"
        "5. Output ONLY valid JSON, no markdown fences or extra text.\n"
        f"Example JSON (structure only, adapt to the actual uploaded image(s)): {example_json_str}"
    )

    user_text_lines = [
        panel_instruction,
        f"Target duration: {int(duration_sec or 15)}s ({pacing_mode}, compute_mode={compute_mode}, acts={n_acts}).",
    ]
    if str(user_hint or "").strip():
        user_text_lines.append(f"User creative direction / mood hint: {str(user_hint).strip()}")
    user_text_lines.append(f"Return strict JSON now with exactly {n_acts} items in `acts` and `act_envs`.")

    user_content: List[Dict[str, Any]] = []
    if len(uris) > 1:
        for i, uri in enumerate(uris):
            user_content.append({"type": "text", "text": f"Panel #{i+1}:"})
            user_content.append({"type": "image_url", "image_url": {"url": uri}})
    elif len(uris) == 1:
        user_content.append({"type": "image_url", "image_url": {"url": uris[0]}})
    user_content.append({"type": "text", "text": "\n".join(user_text_lines)})

    return [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": user_content,
        },
    ]


def _run_vision_transformers_4bit(
    *,
    repo_id: str,
    arch_family: str,
    max_pixels: int,
    thinking_mode: bool = False,
    img_paths: Sequence[Path],
    spec: Dict[str, Any],
    m_key: str,
    m_label: str,
    vb_clean: str,
    write_st: Callable[[str, float, str, Optional[Dict[str, Any]]], None],
    output_path: Optional[Path],
    t0: float,
) -> Dict[str, Any]:
    """Run 4-bit NF4 transformers multimodal inference safely tuned for Colab Free T4 (Turing sm_75: FP16 + SDPA + max_pixels)."""
    image_count = max(1, int(spec.get("image_count") or len(img_paths) or 1))
    multi_ref_mode = str(spec.get("multi_ref_mode") or "single")
    num_acts = max(1, int(spec.get("num_acts") or 1))
    beats_per_act = max(1, int(spec.get("beats_per_act") or 1))
    duration_sec = max(5, int(spec.get("duration_sec") or (num_acts * 5)))
    pacing_mode = str(spec.get("pacing_mode") or "fast_cut")
    compute_mode = str(spec.get("compute_mode") or "free")
    user_hint = str(spec.get("user_hint") or "")

    write_st("running", 8.0, f"👁️ 初始化 Free T4 transformers 4-bit (NF4 + FP16 + SDPA) 环境（{repo_id}）...", None)
    missing_pkgs: List[str] = []
    for mod_name, pip_name in [
        ("transformers", "transformers"),
        ("accelerate", "accelerate"),
        ("bitsandbytes", "bitsandbytes"),
        ("PIL", "Pillow"),
    ]:
        try:
            __import__(mod_name)
        except ImportError:
            missing_pkgs.append(pip_name)
    if missing_pkgs:
        write_st("running", 16.0, f"📦 安装 T4 4-bit 依赖：{', '.join(missing_pkgs)}...", None)
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir", *missing_pkgs],
            check=True,
            timeout=300,
        )

    import torch  # type: ignore
    from PIL import Image  # type: ignore
    from transformers import AutoProcessor, BitsAndBytesConfig  # type: ignore

    if not torch.cuda.is_available():
        raise RuntimeError("transformers 4-bit 视觉导演需要 Free T4 CUDA GPU，当前环境未检测到可用 GPU。")

    pil_imgs = [Image.open(p).convert("RGB") for p in img_paths]
    eff_max_pixels = max(200704, min(1003520, int(max_pixels or 602112)))
    if len(pil_imgs) > 1:
        eff_max_pixels = max(200704, min(eff_max_pixels, int(1400000 // len(pil_imgs))))
    min_pixels = 256 * 28 * 28

    arch_clean = str(arch_family or "auto").strip().lower()
    trust_rc = arch_clean == "minicpm_v"
    write_st("running", 30.0, f"⬇️ 加载处理器与 4-bit NF4 权重（{repo_id} · max_pixels={eff_max_pixels}）...", None)
    try:
        processor = AutoProcessor.from_pretrained(
            repo_id,
            min_pixels=min_pixels,
            max_pixels=eff_max_pixels,
            trust_remote_code=trust_rc,
        )
    except TypeError:
        processor = AutoProcessor.from_pretrained(repo_id, trust_remote_code=trust_rc)

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    model_cls: Any = None
    if arch_clean == "minicpm_v":
        from transformers import AutoModel  # type: ignore
        model_cls = AutoModel
    elif arch_clean == "llava":
        try:
            from transformers import LlavaForConditionalGeneration  # type: ignore
            model_cls = LlavaForConditionalGeneration
        except ImportError:
            from transformers import AutoModelForImageTextToText  # type: ignore
            model_cls = AutoModelForImageTextToText
    else:
        try:
            from transformers import AutoModelForImageTextToText  # type: ignore
            model_cls = AutoModelForImageTextToText
        except ImportError:
            from transformers import AutoModelForVision2Seq  # type: ignore
            model_cls = AutoModelForVision2Seq

    model = None
    for attn_impl in ("sdpa", "eager"):
        try:
            model = model_cls.from_pretrained(
                repo_id,
                quantization_config=bnb_cfg,
                torch_dtype=torch.float16,
                device_map="auto",
                attn_implementation=attn_impl,
                trust_remote_code=trust_rc,
            )
            break
        except (ValueError, NotImplementedError, ImportError):
            if attn_impl == "eager":
                raise
    if model is None:
        raise RuntimeError(f"未能加载模型 {repo_id}")

    write_st("running", 62.0, f"👁️ 正在用 Free T4 4-bit 构思 {num_acts} 幕剧本（{image_count} 图 · FP16+SDPA）...", None)
    base_msgs = build_vision_director_messages(
        image_data_uris=[f"placeholder://{i}" for i in range(len(pil_imgs))],
        image_count=image_count,
        multi_ref_mode=multi_ref_mode,
        num_acts=num_acts,
        beats_per_act=beats_per_act,
        duration_sec=duration_sec,
        pacing_mode=pacing_mode,
        compute_mode=compute_mode,
        user_hint=user_hint,
    )
    hf_user_content: List[Dict[str, Any]] = []
    for part in base_msgs[1]["content"]:
        if isinstance(part, dict) and part.get("type") == "image_url":
            hf_user_content.append({"type": "image"})
        else:
            hf_user_content.append(part)
    hf_msgs = [
        base_msgs[0],
        {"role": "user", "content": hf_user_content},
    ]

    is_thinking = bool(thinking_mode) or ("thinking" in str(repo_id or "").lower())
    max_tok = (
        min(4096, max(1600, 900 + num_acts * beats_per_act * 200))
        if is_thinking
        else min(2600, max(900, 320 + num_acts * beats_per_act * 160))
    )
    raw_content = ""
    truncated = False
    try:
        prompt_text = processor.apply_chat_template(hf_msgs, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[prompt_text], images=pil_imgs, padding=True, return_tensors="pt")
        inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        in_len = int(inputs["input_ids"].shape[1]) if "input_ids" in inputs else 0
        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=max_tok,
                do_sample=True,
                temperature=0.45,
                top_p=0.88,
            )
        gen_ids = out_ids[:, in_len:] if in_len > 0 else out_ids
        if gen_ids.shape[1] >= max_tok:
            truncated = True
        raw_content = str(processor.batch_decode(gen_ids, skip_special_tokens=True)[0] or "")
    finally:
        with contextlib.suppress(Exception):
            del model
        with contextlib.suppress(Exception):
            del processor
        gc.collect()
        with contextlib.suppress(Exception):
            torch.cuda.empty_cache()

    parsed = parse_director_json(raw_content, num_acts=num_acts, beats_per_act=beats_per_act)
    elapsed_sec = round(time.time() - t0, 1)
    result_payload: Dict[str, Any] = {
        "scene_lock": parsed["scene_lock"],
        "story_transitions": parsed.get("story_transitions") or [],
        "acts": parsed["acts"],
        "act_envs": parsed.get("act_envs") or [],
        "soundscape": parsed["soundscape"],
        "degraded_acts": parsed.get("degraded_acts") or [],
        "duration_sec": duration_sec,
        "pacing_mode": pacing_mode,
        "num_acts": num_acts,
        "beats_per_act": beats_per_act,
        "model_key": m_key,
        "model_label": m_label,
        "vision_backend": vb_clean,
        "engine": "transformers_4bit",
        "gpu_offload": True,
        "truncated": truncated,
        "elapsed_sec": elapsed_sec,
        "image_count": image_count,
        "multi_ref_mode": multi_ref_mode,
    }
    if output_path is not None:
        _atomic_write_json(output_path, result_payload)
    write_st(
        "done",
        100.0,
        f"✅ Free T4 4-bit 视觉导演构思完成（{len(parsed['acts'])} 幕，用时 {elapsed_sec}s）",
        {"result": result_payload},
    )
    return {"ok": True, **result_payload}


def run_vision_director_suggest(
    *,
    spec_path: Path,
    image_path: Path,
    image_paths: Optional[Sequence[Path]] = None,
    drive_auth_path: Optional[Path] = None,
    director_dir: Optional[Path] = None,
    status_path: Optional[Path] = None,
    output_path: Optional[Path] = None,
    check_updates: bool = True,
    vision_backend: str = "cpu_3b",
    custom_model_cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run 0-Pro-CCU vision director (Free CPU 3B, Free T4 7B, or custom GGUF) with 5TB Google Drive caching."""
    t0 = time.time()
    d_dir = Path(director_dir) if director_dir is not None else Path("/content/h3_director")
    d_dir.mkdir(parents=True, exist_ok=True)

    def _write_st(stage: str, pct: float, message: str, extra: Optional[Dict[str, Any]] = None) -> None:
        if status_path is None:
            return
        payload: Dict[str, Any] = {
            "stage": stage,
            "step_pct": round(float(pct), 1),
            "message": message,
            "elapsed_sec": round(time.time() - t0, 1),
        }
        if extra:
            payload.update(extra)
        with contextlib.suppress(OSError):
            _atomic_write_json(status_path, payload)

    try:
        import base64
        spec = json.loads(Path(spec_path).read_text(encoding="utf-8-sig"))

        vb_raw = str(vision_backend or "").strip().lower()
        if vb_raw in VISION_DIRECTOR_MODELS:
            vb_clean = vb_raw
        elif vb_raw == "custom_local" or vb_raw.startswith("custom_"):
            vb_clean = vb_raw
        else:
            vb_clean = "cpu_3b"

        if vb_clean == "custom_local" or vb_clean.startswith("custom_"):
            eff_custom = custom_model_cfg if isinstance(custom_model_cfg, dict) else (
                spec.get("custom_model") if isinstance(spec.get("custom_model"), dict) else None
            )
            if not isinstance(eff_custom, dict):
                raise RuntimeError(f"{vb_clean} 视觉导演缺少 custom_model 配置")
            engine = str(eff_custom.get("engine") or "gguf").strip().lower()
            if engine == "transformers_4bit":
                hf_repo = str(eff_custom.get("hf_repo_id") or eff_custom.get("repo") or "").strip()
                if not hf_repo:
                    raise RuntimeError(f"{vb_clean} 缺少有效的 Hugging Face 仓库 ID")
                raw_paths = list(image_paths) if image_paths else [Path(image_path)]
                valid_paths = [Path(p) for p in raw_paths if Path(p).is_file() and Path(p).stat().st_size > 0]
                if not valid_paths:
                    raise RuntimeError("视觉导演输入图片为空")
                return _run_vision_transformers_4bit(
                    repo_id=hf_repo,
                    arch_family=str(eff_custom.get("arch_family") or "auto"),
                    max_pixels=int(eff_custom.get("max_pixels") or 602112),
                    thinking_mode=bool(eff_custom.get("thinking_mode", False)),
                    img_paths=valid_paths,
                    spec=spec,
                    m_key=str(eff_custom.get("key") or vb_clean),
                    m_label=str(eff_custom.get("label") or hf_repo),
                    vb_clean=vb_clean,
                    write_st=_write_st,
                    output_path=output_path,
                    t0=t0,
                )
            hf_url = str(eff_custom.get("hf_url") or eff_custom.get("gguf_url") or "").strip()
            mmproj_hf_url = str(eff_custom.get("mmproj_hf_url") or eff_custom.get("mmproj_url") or "").strip()
            if not hf_url or not mmproj_hf_url:
                raise RuntimeError("custom_local 视觉导演缺少有效的 GGUF 或 mmproj 下载链接")
            filename = str(
                eff_custom.get("filename")
                or Path(urllib.parse.urlparse(hf_url).path).name
                or "custom_vision.gguf"
            ).strip()
            mmproj_filename = str(
                eff_custom.get("mmproj_filename")
                or Path(urllib.parse.urlparse(mmproj_hf_url).path).name
                or "custom_mmproj.gguf"
            ).strip()
            raw_slug = str(eff_custom.get("slug") or eff_custom.get("key") or Path(filename).stem).strip().lower()
            slug = re.sub(r"[^a-z0-9._-]+", "_", raw_slug).strip("._-") or "custom"
            slug = slug[:48]
            use_gpu = bool(eff_custom.get("use_gpu", True))
            handler_type = str(eff_custom.get("handler_type") or "qwen25_vl").strip().lower()
            m_key = str(eff_custom.get("key") or f"custom_vlm_{slug}")
            m_label = str(eff_custom.get("label") or eff_custom.get("name") or f"自定义视觉模型 ({filename})").strip()
            m_short_label = str(eff_custom.get("short_label") or eff_custom.get("name") or "Custom VLM").strip()
            m_cfg: Dict[str, Any] = {
                "key": m_key,
                "backend": "custom_local",
                "label": m_label,
                "short_label": m_short_label,
                "handler_type": handler_type,
                "filename": filename,
                "hf_url": hf_url,
                "mmproj_filename": mmproj_filename,
                "mmproj_hf_url": mmproj_hf_url,
                "use_gpu": use_gpu,
                "slug": slug,
            }
            drive_model_name = f"{slug}__{filename}"
            drive_mmproj_name = f"{slug}__{mmproj_filename}"
        else:
            m_cfg = VISION_DIRECTOR_MODELS.get(vb_clean) or VISION_DIRECTOR_MODEL
            if str(m_cfg.get("engine") or "gguf").strip().lower() == "transformers_4bit":
                hf_repo = str(m_cfg.get("hf_repo_id") or m_cfg.get("repo") or "").strip()
                raw_paths = list(image_paths) if image_paths else [Path(image_path)]
                valid_paths = [Path(p) for p in raw_paths if Path(p).is_file() and Path(p).stat().st_size > 0]
                if not valid_paths:
                    raise RuntimeError("视觉导演输入图片为空")
                return _run_vision_transformers_4bit(
                    repo_id=hf_repo,
                    arch_family=str(m_cfg.get("arch_family") or "auto"),
                    max_pixels=int(m_cfg.get("max_pixels") or 602112),
                    thinking_mode=bool(m_cfg.get("thinking_mode", False)),
                    img_paths=valid_paths,
                    spec=spec,
                    m_key=str(m_cfg["key"]),
                    m_label=str(m_cfg["label"]),
                    vb_clean=vb_clean,
                    write_st=_write_st,
                    output_path=output_path,
                    t0=t0,
                )
            use_gpu = bool(m_cfg.get("use_gpu", False))
            handler_type = str(m_cfg.get("handler_type") or "qwen25_vl").strip().lower()
            m_key = str(m_cfg["key"])
            filename = str(m_cfg["filename"])
            hf_url = str(m_cfg["hf_url"])
            mmproj_filename = str(m_cfg["mmproj_filename"])
            mmproj_hf_url = str(m_cfg["mmproj_hf_url"])
            drive_model_name = filename
            drive_mmproj_name = mmproj_filename

        handler_cls_name = VISION_HANDLER_MAP.get(handler_type)
        if not handler_cls_name:
            raise RuntimeError(
                f"不支持的视觉模型 handler_type={handler_type!r}（支持：{', '.join(sorted(VISION_HANDLER_MAP))}）"
            )

        model_path = d_dir / drive_model_name
        mmproj_path = d_dir / drive_mmproj_name

        resolved_img_paths: List[Path] = []
        if image_paths:
            for p_item in image_paths:
                if p_item is not None and str(p_item).strip():
                    resolved_img_paths.append(Path(p_item))
        if not resolved_img_paths:
            resolved_img_paths = [Path(image_path)]

        image_data_uris: List[str] = []
        for p_img in resolved_img_paths:
            img_bytes = p_img.read_bytes()
            if not img_bytes:
                raise RuntimeError(f"视觉导演输入图片为空：{p_img.name}")
            image_data_uris.append("data:image/jpeg;base64," + base64.b64encode(img_bytes).decode("ascii"))
        image_data_uri = image_data_uris[0]

        image_count = max(1, int(spec.get("image_count") or 1))
        multi_ref_mode = str(spec.get("multi_ref_mode") or "single")
        num_acts = max(1, int(spec.get("num_acts") or 1))
        beats_per_act = max(1, int(spec.get("beats_per_act") or 1))
        duration_sec = max(5, int(spec.get("duration_sec") or (num_acts * 5)))
        pacing_mode = str(spec.get("pacing_mode") or "fast_cut")
        compute_mode = str(spec.get("compute_mode") or "free")
        user_hint = str(spec.get("user_hint") or "")

        _write_st("running", 6.0, f"👁️ 初始化视觉导演环境（{m_cfg['label']}）...")
        gpu_offload = False
        if use_gpu:
            probe_ok = False
            with contextlib.suppress(Exception):
                pr = subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        "import llama_cpp; print(int(bool(getattr(llama_cpp, 'llama_supports_gpu_offload', lambda: False)())))",
                    ],
                    capture_output=True,
                    timeout=30,
                )
                pr_lines = [ln.strip() for ln in _decode_bytes(pr.stdout).splitlines() if ln.strip()]
                probe_ok = (pr.returncode == 0 and bool(pr_lines) and pr_lines[-1] == "1")
            if not probe_ok:
                cuda_major = 0
                with contextlib.suppress(Exception):
                    ldc_out = _decode_bytes(
                        subprocess.run(
                            ["bash", "-lc", "ldconfig -p 2>/dev/null | grep -E 'libcudart|libcublas'"],
                            capture_output=True,
                            timeout=10,
                        ).stdout
                    )
                    if "libcudart.so.13" in ldc_out:
                        cuda_major = 13
                    elif "libcudart.so.12" in ldc_out:
                        cuda_major = 12
                if cuda_major == 0:
                    with contextlib.suppress(Exception):
                        vj_path = Path("/usr/local/cuda/version.json")
                        if vj_path.is_file():
                            vj = json.loads(vj_path.read_text(encoding="utf-8", errors="ignore"))
                            cv = str((vj.get("cuda") or {}).get("version") or vj.get("version") or "")
                            if cv.startswith("13."):
                                cuda_major = 13
                            elif cv.startswith("12."):
                                cuda_major = 12
                if cuda_major == 0:
                    with contextlib.suppress(Exception):
                        smi_out = _decode_bytes(
                            subprocess.run(
                                ["nvidia-smi"],
                                capture_output=True,
                                timeout=10,
                            ).stdout
                        )
                        m_cv = re.search(r"CUDA Version:\s*(\d+)\.", smi_out or "")
                        if m_cv:
                            cuda_major = int(m_cv.group(1))
                whl_tag = "cu130" if cuda_major >= 13 else "cu124"
                _write_st("running", 14.0, f"📦 安装 llama-cpp-python CUDA ({whl_tag}) 预编译 wheel...")
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "pip",
                        "install",
                        "-q",
                        "--force-reinstall",
                        "--only-binary=llama-cpp-python",
                        "--no-cache-dir",
                        "--extra-index-url",
                        f"https://abetlen.github.io/llama-cpp-python/whl/{whl_tag}",
                        "llama-cpp-python",
                    ],
                    check=True,
                    timeout=300,
                )
            import llama_cpp as _lcpp  # type: ignore
            from llama_cpp import Llama  # type: ignore
            from llama_cpp import llama_chat_format as _lcpp_chat_fmt  # type: ignore
            gpu_offload = bool(getattr(_lcpp, "llama_supports_gpu_offload", lambda: False)())
            if not gpu_offload:
                raise RuntimeError("Free T4 CUDA offload 未就绪，中止以避免静默 CPU 推理")
        else:
            try:
                from llama_cpp import Llama  # type: ignore
                from llama_cpp import llama_chat_format as _lcpp_chat_fmt  # type: ignore
            except ImportError:
                _write_st("running", 14.0, "📦 首次运行：安装 llama-cpp-python 预编译 CPU wheel...")
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "pip",
                        "install",
                        "-q",
                        "--only-binary=llama-cpp-python",
                        "--no-cache-dir",
                        "--extra-index-url",
                        "https://abetlen.github.io/llama-cpp-python/whl/cpu",
                        "llama-cpp-python",
                    ],
                    check=True,
                    timeout=300,
                )
                from llama_cpp import Llama  # type: ignore
                from llama_cpp import llama_chat_format as _lcpp_chat_fmt  # type: ignore

        chat_handler_cls = getattr(_lcpp_chat_fmt, handler_cls_name, None)
        if chat_handler_cls is None:
            raise RuntimeError(
                f"当前 llama-cpp-python 未提供视觉处理器 {handler_cls_name}（handler_type={handler_type}）"
            )

        auth_obj = _consume_drive_auth(drive_auth_path) if drive_auth_path is not None else None
        use_drive = bool(auth_obj and bool(auth_obj.get("allow_ckpt_cache", True)))
        drive_helper: Optional[_DriveRestHelper] = None
        director_folder_id: Optional[str] = None
        upload_queue: List[Tuple[str, Path, Optional[str]]] = []
        restored_any = False

        if use_drive and auth_obj is not None:
            try:
                drive_helper = _DriveRestHelper(auth_obj)
                director_folder_id = drive_helper.ensure_folder("director_gguf", drive_helper.root_folder_id)
            except Exception as drv_exc:
                _write_st("running", 20.0, f"⚠️ 网盘缓存检查跳过（将直连 HF）：{str(drv_exc)[:120]}")
                drive_helper = None
                director_folder_id = None

        def _ensure_weight(drv_fname: str, url: str, dst: Path, pct_dl: float) -> None:
            nonlocal restored_any
            existing_id: Optional[str] = None
            hit_valid = False
            drive_lookup_ok = bool(drive_helper is not None and director_folder_id)
            if drive_helper is not None and director_folder_id:
                try:
                    hit = drive_helper.find_child(drv_fname, director_folder_id)
                    hit_id = str(hit.get("id") or "") if isinstance(hit, dict) else ""
                    hit_size = int(hit.get("size") or 0) if isinstance(hit, dict) else 0
                    if hit_id:
                        existing_id = hit_id
                    hit_valid = bool(hit_id and hit_size > 0)
                    if hit_valid and check_updates and url:
                        _, remote_size = _probe_hf_head(url)
                        if remote_size > 0 and hit_size != remote_size:
                            hit_valid = False
                            if dst.is_file():
                                with contextlib.suppress(OSError):
                                    dst.unlink()
                    if not (dst.is_file() and dst.stat().st_size > 0) and hit_valid:
                        _write_st("running", pct_dl, f"☁️ 从 5TB 网盘恢复视觉模型 director_gguf/{drv_fname}...")
                        drive_helper.download_file_parallel(hit_id, dst, hit_size)
                        restored_any = True
                except Exception:
                    hit_valid = False
                    drive_lookup_ok = False
            if not (dst.is_file() and dst.stat().st_size > 0):
                _write_st("running", pct_dl + 4.0, f"⬇️ 从 HuggingFace 拉取 {drv_fname}...")
                _download_hf_file_to_ckpt(url, dst)
                if drive_lookup_ok and drive_helper is not None and director_folder_id:
                    upload_queue.append((drv_fname, dst, existing_id))
            elif (not hit_valid) and drive_lookup_ok and drive_helper is not None and director_folder_id:
                upload_queue.append((drv_fname, dst, existing_id))

        _ensure_weight(drive_model_name, hf_url, model_path, 24.0)
        _ensure_weight(drive_mmproj_name, mmproj_hf_url, mmproj_path, 38.0)

        for weight_label, weight_path in (("GGUF 主模型", model_path), ("mmproj 视觉投影权重", mmproj_path)):
            if not weight_path.is_file() or weight_path.stat().st_size < 4:
                raise RuntimeError(f"{weight_label}文件缺失或为空：{weight_path.name}")
            with weight_path.open("rb") as wf:
                magic = wf.read(4)
            if magic != b"GGUF":
                raise RuntimeError(
                    f"{weight_label}校验失败（非有效 GGUF 文件头，实际={magic!r}）：{weight_path.name}"
                )

        if use_gpu and "bf16" in mmproj_filename.lower():
            _write_st(
                "running",
                52.0,
                "⚠️ 检测到 BF16 mmproj，Turing T4 更推荐 Q8_0/F16 mmproj（将尝试继续加载）...",
            )

        hw_tag = str(m_cfg.get("short_label") or ("Free T4 7B GPU" if (use_gpu and gpu_offload) else "0-CCU CPU"))
        _write_st("running", 55.0, f"👁️ 正在看图构思 {num_acts} 幕剧本（{image_count} 张图 · {hw_tag} 推理中）...")
        messages = build_vision_director_messages(
            image_data_uri=image_data_uri,
            image_data_uris=image_data_uris,
            image_count=image_count,
            multi_ref_mode=multi_ref_mode,
            num_acts=num_acts,
            beats_per_act=beats_per_act,
            duration_sec=duration_sec,
            pacing_mode=pacing_mode,
            compute_mode=compute_mode,
            user_hint=user_hint,
        )
        n_threads = max(1, min(8, os.cpu_count() or 2))
        chat_handler = chat_handler_cls(clip_model_path=str(mmproj_path), verbose=False)
        llm_kwargs: Dict[str, Any] = {
            "model_path": str(model_path),
            "chat_handler": chat_handler,
            "n_ctx": 8192 if (use_gpu and gpu_offload) else 6144,
            "n_threads": n_threads,
            "n_batch": 1024 if (use_gpu and gpu_offload) else 512,
            "verbose": False,
        }
        if use_gpu and gpu_offload:
            llm_kwargs["n_gpu_layers"] = -1
        llm = Llama(**llm_kwargs)
        max_tok = min(2600, max(900, 320 + num_acts * beats_per_act * 160))
        try:
            try:
                completion = llm.create_chat_completion(
                    messages=messages,
                    temperature=0.45,
                    top_p=0.88,
                    repeat_penalty=1.15,
                    max_tokens=max_tok,
                    response_format={"type": "json_object"},
                )
            except (TypeError, ValueError, RuntimeError):
                completion = llm.create_chat_completion(
                    messages=messages,
                    temperature=0.45,
                    top_p=0.88,
                    max_tokens=max_tok,
                )
        finally:
            with contextlib.suppress(Exception):
                del llm
            with contextlib.suppress(Exception):
                del chat_handler
            gc.collect()

        choices = (completion or {}).get("choices") or []
        raw_content = ""
        truncated = False
        if choices and isinstance(choices[0], dict):
            if str(choices[0].get("finish_reason") or "").strip().lower() == "length":
                truncated = True
            msg_obj = choices[0].get("message") or {}
            if isinstance(msg_obj, dict):
                raw_content = str(msg_obj.get("content") or "")
        parsed = parse_director_json(raw_content, num_acts=num_acts, beats_per_act=beats_per_act)

        elapsed_sec = round(time.time() - t0, 1)
        result_payload: Dict[str, Any] = {
            "scene_lock": parsed["scene_lock"],
            "acts": parsed["acts"],
            "act_envs": parsed.get("act_envs") or [],
            "soundscape": parsed["soundscape"],
            "degraded_acts": parsed.get("degraded_acts") or [],
            "duration_sec": duration_sec,
            "pacing_mode": pacing_mode,
            "num_acts": num_acts,
            "beats_per_act": beats_per_act,
            "story_transitions": parsed.get("story_transitions") or [],
            "model_key": m_key,
            "model_label": str(m_cfg["label"]),
            "vision_backend": vb_clean,
            "gpu_offload": bool(use_gpu and gpu_offload),
            "elapsed_sec": elapsed_sec,
            "image_count": image_count,
            "multi_ref_mode": multi_ref_mode,
            "restored_from_drive": restored_any,
            "drive_cache_path": f"director_gguf/{drive_model_name}" if (use_drive and director_folder_id and restored_any) else "",
        }
        if truncated:
            result_payload["truncated"] = True
        if output_path is not None:
            _atomic_write_json(output_path, result_payload)

        if upload_queue and drive_helper is not None and director_folder_id:
            _write_st("running", 90.0, "☁️ 剧本已生成，正在回写视觉模型至 5TB 网盘缓存...")
            uploaded_count = 0
            drive_upload_errors: List[str] = []
            for drv_fname, dst, existing_id in upload_queue:
                if dst.is_file():
                    try:
                        drive_helper.upload_file_resumable(
                            dst, drv_fname, parent_id=director_folder_id, existing_file_id=existing_id
                        )
                        uploaded_count += 1
                    except Exception as up_exc:
                        drive_upload_errors.append(f"{drv_fname}: {up_exc}")
            if uploaded_count > 0:
                result_payload["drive_uploaded"] = True
                result_payload["drive_cache_path"] = f"director_gguf/{drive_model_name}"
            if drive_upload_errors:
                result_payload["drive_upload_errors"] = drive_upload_errors
            if (uploaded_count > 0 or drive_upload_errors) and output_path is not None:
                _atomic_write_json(output_path, result_payload)

        _write_st(
            "done",
            100.0,
            f"✅ {hw_tag} 视觉导演构思完成（{len(parsed['acts'])} 幕，用时 {elapsed_sec}s）",
            extra={"result": result_payload},
        )
        return {"ok": True, **result_payload}
    except Exception as exc:
        err_msg = str(exc)
        _write_st("failed", 100.0, f"❌ 视觉导演失败：{err_msg}", extra={"error": err_msg})
        return {"ok": False, "error": err_msg, "elapsed_sec": round(time.time() - t0, 1)}


def run_director_suggest(
    *,
    idea: str,
    duration_sec: int = 15,
    pacing_mode: str = "narrative",
    num_acts: int = 1,
    beats_per_act: int = 4,
    model_key: str = "qwen3_4b_abliterated",
    existing_scene_lock: str = "",
    existing_acts: Optional[Sequence[str]] = None,
    lint_issues: Optional[Sequence[str]] = None,
    compute_mode: str = "free",
    use_storyboard: bool = False,
    director_mode: str = "generate",
    drive_auth_path: Optional[Path] = None,
    director_dir: Optional[Path] = None,
    status_path: Optional[Path] = None,
    output_path: Optional[Path] = None,
    check_updates: bool = True,
) -> Dict[str, Any]:
    """Run 0-CCU Free CPU uncensored 4B/3B GGUF director storyboard generation with optional 5TB Drive cache."""
    t0 = time.time()
    m_key = model_key if model_key in DIRECTOR_MODELS else "qwen3_4b_abliterated"
    m_cfg = DIRECTOR_MODELS[m_key]
    filename = str(m_cfg["filename"])
    hf_url = str(m_cfg["hf_url"])
    d_dir = Path(director_dir) if director_dir is not None else Path("/content/h3_director")
    d_dir.mkdir(parents=True, exist_ok=True)
    model_path = d_dir / filename

    def _write_st(stage: str, pct: float, message: str, extra: Optional[Dict[str, Any]] = None) -> None:
        if status_path is None:
            return
        payload: Dict[str, Any] = {
            "stage": stage,
            "step_pct": round(float(pct), 1),
            "message": message,
            "elapsed_sec": round(time.time() - t0, 1),
        }
        if extra:
            payload.update(extra)
        with contextlib.suppress(OSError):
            _atomic_write_json(status_path, payload)

    try:
        _write_st("running", 5.0, f"🎬 初始化 0-CCU CPU 导演环境（{m_cfg['label']}）...")
        try:
            from llama_cpp import Llama  # type: ignore
        except ImportError:
            _write_st("running", 12.0, "📦 首次运行：安装 llama-cpp-python 预编译 CPU wheel...")
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "-q",
                    "--prefer-binary",
                    "--no-cache-dir",
                    "--extra-index-url",
                    "https://abetlen.github.io/llama-cpp-python/whl/cpu",
                    "llama-cpp-python",
                ],
                check=True,
                timeout=300,
            )
            from llama_cpp import Llama  # type: ignore

        auth_obj = _consume_drive_auth(drive_auth_path) if drive_auth_path is not None else None
        use_drive = bool(auth_obj and bool(auth_obj.get("allow_ckpt_cache", True)))
        drive_helper: Optional[_DriveRestHelper] = None
        director_folder_id: Optional[str] = None
        existing_drive_file_id: Optional[str] = None
        restored_from_drive = False
        need_drive_upload = False

        if use_drive and auth_obj is not None:
            try:
                drive_helper = _DriveRestHelper(auth_obj)
                director_folder_id = drive_helper.ensure_folder("director_gguf", drive_helper.root_folder_id)
                hit = drive_helper.find_child(filename, director_folder_id)
                hit_id = str(hit.get("id") or "") if isinstance(hit, dict) else ""
                hit_size = int(hit.get("size") or 0) if isinstance(hit, dict) else 0
                if hit_id:
                    existing_drive_file_id = hit_id
                hit_valid = bool(hit_id and hit_size > 0)
                if hit_valid and check_updates and hf_url:
                    _, remote_size = _probe_hf_head(hf_url)
                    if remote_size > 0 and hit_size != remote_size:
                        _write_st("running", 22.0, f"🔄 检测到网盘导演权重尺寸不一致或已更新（{hit_size} vs {remote_size}），改由 HF 拉取完整新版...")
                        hit_valid = False
                if not (model_path.is_file() and model_path.stat().st_size > 0):
                    if hit_valid:
                        _write_st("running", 25.0, f"☁️ 正在从 5TB 网盘恢复导演权重 director_gguf/{filename}...")
                        drive_helper.download_file_parallel(hit_id, model_path, hit_size)
                        restored_from_drive = True
                    else:
                        need_drive_upload = True
                elif not hit_valid:
                    need_drive_upload = True
            except Exception as drv_exc:
                _write_st("running", 28.0, f"⚠️ 网盘缓存检查跳过（将直连 HF）：{str(drv_exc)[:120]}")
                drive_helper = None
                director_folder_id = None
                existing_drive_file_id = None
                need_drive_upload = False

        if not (model_path.is_file() and model_path.stat().st_size > 0):
            _write_st("running", 30.0, f"⬇️ 正在从 HuggingFace 拉取导演模型 {filename}...")
            _download_hf_file_to_ckpt(hf_url, model_path)
            if use_drive and drive_helper is not None and director_folder_id:
                need_drive_upload = True

        _write_st("running", 58.0, f"🧠 正在使用 0-CCU CPU 加载并推理分镜剧本（{m_cfg['label']}）...")
        messages = build_director_messages(
            idea=idea,
            duration_sec=duration_sec,
            pacing_mode=pacing_mode,
            num_acts=num_acts,
            beats_per_act=beats_per_act,
            existing_scene_lock=existing_scene_lock,
            existing_acts=existing_acts,
            lint_issues=lint_issues,
            compute_mode=compute_mode,
            use_storyboard=use_storyboard,
            director_mode=director_mode,
        )
        n_threads = max(1, min(8, os.cpu_count() or 2))
        llm = Llama(
            model_path=str(model_path),
            n_ctx=6144,
            n_threads=n_threads,
            n_batch=512,
            verbose=False,
        )
        max_tok = min(2800, max(1600, 320 + num_acts * beats_per_act * 130))
        try:
            completion = llm.create_chat_completion(
                messages=messages,
                temperature=0.5,
                top_p=0.88,
                repeat_penalty=1.1,
                max_tokens=max_tok,
                response_format={"type": "json_object"},
            )
        except TypeError:
            completion = llm.create_chat_completion(
                messages=messages,
                temperature=0.5,
                top_p=0.88,
                max_tokens=max_tok,
            )
        choices = (completion or {}).get("choices") or []
        raw_content = ""
        if choices and isinstance(choices[0], dict):
            msg_obj = choices[0].get("message") or {}
            if isinstance(msg_obj, dict):
                raw_content = str(msg_obj.get("content") or "")
        parsed = parse_director_json(raw_content, num_acts=num_acts, beats_per_act=beats_per_act)

        elapsed_sec = round(time.time() - t0, 1)
        result_payload: Dict[str, Any] = {
            "scene_lock": parsed["scene_lock"],
            "acts": parsed["acts"],
            "act_envs": parsed.get("act_envs") or [],
            "soundscape": parsed["soundscape"],
            "degraded_acts": parsed.get("degraded_acts") or [],
            "duration_sec": duration_sec,
            "pacing_mode": pacing_mode,
            "num_acts": num_acts,
            "beats_per_act": beats_per_act,
            "model_key": m_key,
            "model_label": str(m_cfg["label"]),
            "elapsed_sec": elapsed_sec,
            "restored_from_drive": restored_from_drive,
            "drive_cache_path": f"director_gguf/{filename}" if (use_drive and director_folder_id and restored_from_drive) else "",
        }
        if output_path is not None:
            _atomic_write_json(output_path, result_payload)

        if use_drive and need_drive_upload and drive_helper is not None and director_folder_id and model_path.is_file():
            _write_st("running", 88.0, f"☁️ 分镜已生成，正在回写导演权重至 5TB 网盘 director_gguf/{filename}...")
            try:
                drive_helper.upload_file_resumable(
                    model_path,
                    filename,
                    parent_id=director_folder_id,
                    existing_file_id=existing_drive_file_id,
                )
                result_payload["drive_uploaded"] = True
                result_payload["drive_cache_path"] = f"director_gguf/{filename}"
            except Exception:
                result_payload["drive_uploaded"] = False
                result_payload["drive_cache_path"] = ""
            if output_path is not None:
                _atomic_write_json(output_path, result_payload)

        _write_st(
            "done",
            100.0,
            f"✅ 0-CCU CPU 导演分镜生成完成（{len(parsed['acts'])} 段，用时 {elapsed_sec}s）",
            extra={"result": result_payload},
        )
        return {"ok": True, **result_payload}
    except Exception as exc:
        err_msg = str(exc)
        _write_st("failed", 100.0, f"❌ 导演分镜生成失败：{err_msg}", extra={"error": err_msg})
        return {"ok": False, "error": err_msg, "elapsed_sec": round(time.time() - t0, 1)}


if __name__ == "__main__":
    if "--vision-director-suggest" in sys.argv:
        p_vd = argparse.ArgumentParser()
        p_vd.add_argument("--vision-director-suggest", action="store_true")
        p_vd.add_argument("--spec", required=True)
        p_vd.add_argument("--image", required=True)
        p_vd.add_argument("--images-json", default="")
        p_vd.add_argument("--drive-auth", default="")
        p_vd.add_argument("--director-dir", default="/content/h3_director")
        p_vd.add_argument("--status", required=True)
        p_vd.add_argument("--output", required=True)
        p_vd.add_argument("--no-check-updates", action="store_true")
        p_vd.add_argument("--vision-backend", default="cpu_3b")
        vd_args = p_vd.parse_args()
        _vd_images_list: Optional[List[Path]] = None
        if str(vd_args.images_json or "").strip():
            with contextlib.suppress(Exception):
                _parsed_imgs = json.loads(vd_args.images_json)
                if isinstance(_parsed_imgs, list) and _parsed_imgs:
                    _vd_images_list = [Path(str(p)) for p in _parsed_imgs if str(p or "").strip()]
        res_vd = run_vision_director_suggest(
            spec_path=Path(vd_args.spec),
            image_path=Path(vd_args.image),
            image_paths=_vd_images_list,
            drive_auth_path=Path(vd_args.drive_auth) if str(vd_args.drive_auth or "").strip() else None,
            director_dir=Path(vd_args.director_dir),
            status_path=Path(vd_args.status),
            output_path=Path(vd_args.output),
            check_updates=not bool(vd_args.no_check_updates),
            vision_backend=str(vd_args.vision_backend or "cpu_3b"),
        )
        print(json.dumps(res_vd, ensure_ascii=False))
        raise SystemExit(0 if res_vd.get("ok") else 1)
    if "--director-suggest" in sys.argv:
        p_dir = argparse.ArgumentParser()
        p_dir.add_argument("--director-suggest", action="store_true")
        p_dir.add_argument("--idea", required=True)
        p_dir.add_argument("--duration-sec", type=int, default=15)
        p_dir.add_argument("--pacing-mode", default="narrative")
        p_dir.add_argument("--num-acts", type=int, default=1)
        p_dir.add_argument("--beats-per-act", type=int, default=4)
        p_dir.add_argument("--model-key", default="qwen3_4b_abliterated")
        p_dir.add_argument("--existing-scene-lock", default="")
        p_dir.add_argument("--existing-acts-json", default="[]")
        p_dir.add_argument("--lint-issues-json", default="[]")
        p_dir.add_argument("--compute-mode", default="free")
        p_dir.add_argument("--director-mode", default="generate")
        p_dir.add_argument("--use-storyboard", action="store_true")
        p_dir.add_argument("--drive-auth", default="")
        p_dir.add_argument("--director-dir", default="/content/h3_director")
        p_dir.add_argument("--status", required=True)
        p_dir.add_argument("--output", required=True)
        p_dir.add_argument("--no-check-updates", action="store_true")
        d_args = p_dir.parse_args()
        try:
            _ex_acts = json.loads(d_args.existing_acts_json) if str(d_args.existing_acts_json or "").strip() else []
        except Exception:
            _ex_acts = []
        try:
            _l_issues = json.loads(d_args.lint_issues_json) if str(d_args.lint_issues_json or "").strip() else []
        except Exception:
            _l_issues = []
        res_dir = run_director_suggest(
            idea=d_args.idea,
            duration_sec=int(d_args.duration_sec),
            pacing_mode=d_args.pacing_mode,
            num_acts=int(d_args.num_acts),
            beats_per_act=int(d_args.beats_per_act),
            model_key=d_args.model_key,
            existing_scene_lock=d_args.existing_scene_lock,
            existing_acts=_ex_acts if isinstance(_ex_acts, list) else [],
            lint_issues=_l_issues if isinstance(_l_issues, list) else [],
            compute_mode=d_args.compute_mode,
            use_storyboard=bool(d_args.use_storyboard),
            director_mode=d_args.director_mode,
            drive_auth_path=Path(d_args.drive_auth) if str(d_args.drive_auth or "").strip() else None,
            director_dir=Path(d_args.director_dir),
            status_path=Path(d_args.status),
            output_path=Path(d_args.output),
            check_updates=not bool(d_args.no_check_updates),
        )
        print(json.dumps(res_dir, ensure_ascii=False))
        raise SystemExit(0 if res_dir.get("ok") else 1)
    if "--prewarm-drive-cache" in sys.argv:
        p_pw = argparse.ArgumentParser()
        p_pw.add_argument("--prewarm-drive-cache", action="store_true")
        p_pw.add_argument("--target-preset", default="quality_480p")
        p_pw.add_argument("--target-gpu", default="A100")
        p_pw.add_argument("--audition-preset", default="balanced")
        p_pw.add_argument("--high-mem", action="store_true")
        p_pw.add_argument("--drive-auth", required=True)
        p_pw.add_argument("--ckpts-dir", default=str(WAN2GP_DIR / "ckpts"))
        p_pw.add_argument("--status", required=True)
        p_pw.add_argument("--no-check-updates", action="store_true")
        pw_args = p_pw.parse_args()
        res_pw = run_drive_prewarm(
            target_preset=pw_args.target_preset,
            target_gpu=pw_args.target_gpu,
            high_mem=bool(pw_args.high_mem),
            drive_auth_path=Path(pw_args.drive_auth),
            ckpts_dir=Path(pw_args.ckpts_dir),
            status_path=Path(pw_args.status),
            check_updates=not bool(pw_args.no_check_updates),
            audition_preset=pw_args.audition_preset,
        )
        print(json.dumps(res_pw, ensure_ascii=False))
        raise SystemExit(0 if res_pw.get("ok") else 1)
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
