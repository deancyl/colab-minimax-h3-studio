#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Colab MiniMax-H3 Studio — Standalone Windows Desktop GUI for Multi-Account Coherent Video Generation.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import ctypes
import hashlib
import inspect
import ipaddress
import re
import json
import mimetypes
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

SRC_DIR = Path(__file__).resolve().parent
BASE_DIR = SRC_DIR.parent
CONFIG_DIR = BASE_DIR / "config"
DATA_DIR = BASE_DIR / "data"
LOGS_DIR = BASE_DIR / "logs"
STATIC_DIR = SRC_DIR / "static"

for _d in (CONFIG_DIR, DATA_DIR, LOGS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

def ensure_valid_stdio() -> None:
    """Guarantee sys.stdout/sys.stderr are valid writable streams under pythonw.exe."""
    if sys.stdout is None or sys.stderr is None:
        null_fp = open(os.devnull, "w", encoding="utf-8")
        if sys.stdout is None:
            sys.stdout = null_fp
        if sys.stderr is None:
            sys.stderr = null_fp


def _install_crash_hook() -> None:
    orig_hook = sys.excepthook

    def _hook(exc_type, exc_value, exc_tb):
        import traceback as _tb

        with contextlib.suppress(Exception):
            LOGS_DIR.mkdir(parents=True, exist_ok=True)
            msg = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] UNCAUGHT EXCEPTION:\n" + "".join(
                _tb.format_exception(exc_type, exc_value, exc_tb)
            )
            append_bounded_log(LOGS_DIR / "crash.log", msg + "\n", max_bytes=1024 * 1024, keep_bytes=512 * 1024)
        with contextlib.suppress(Exception):
            orig_hook(exc_type, exc_value, exc_tb)

    sys.excepthook = _hook


ensure_valid_stdio()

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

try:
    from .bridge_adapter import BridgeAdapterError, ColabBridgeAdapter
    from .colab_mcp_client import COLAB_OAUTH_SCOPE, DEFAULT_COLAB_MCP_ENDPOINT, OfficialColabMCPClient
    from .job_manager import AccountConflictError, H3JobManager, VALID_PRO_GPUS, WAIT_POLICY_MAP, atomic_write_json, safe_read_json, sanitize_filename
    from .prompt_engine import (
        CAMERA_MOTIONS,
        H3_BLUEPRINTS,
        SHOT_SIZES,
        auto_fix_prompts,
        build_byo_chat_pack,
        compile_structured_shots,
        import_byo_chat_json,
        lint_prompts,
    )
    from .remote_worker import DIRECTOR_MODELS, DURATION_MAP, PACING_MODES, PRESET_MAP, TEMPLATES, resolve_runtime_plan
    from .video_media import extract_bridge_keyframes, find_ffmpeg_binaries
except (ImportError, ValueError):
    from bridge_adapter import BridgeAdapterError, ColabBridgeAdapter
    from colab_mcp_client import COLAB_OAUTH_SCOPE, DEFAULT_COLAB_MCP_ENDPOINT, OfficialColabMCPClient
    from job_manager import AccountConflictError, H3JobManager, VALID_PRO_GPUS, WAIT_POLICY_MAP, atomic_write_json, safe_read_json, sanitize_filename
    from prompt_engine import (
        CAMERA_MOTIONS,
        H3_BLUEPRINTS,
        SHOT_SIZES,
        auto_fix_prompts,
        build_byo_chat_pack,
        compile_structured_shots,
        import_byo_chat_json,
        lint_prompts,
    )
    from remote_worker import DIRECTOR_MODELS, DURATION_MAP, PACING_MODES, PRESET_MAP, TEMPLATES, resolve_runtime_plan
    from video_media import extract_bridge_keyframes, find_ffmpeg_binaries

APP_ID = "colab-minimax-h3-gui"
APP_TITLE = "Colab MiniMax-H3 Studio"
API_VERSION = 2
MUTEX_NAME = "Local\\ColabMiniMaxH3StudioMutex"
CONFIG_FILE = CONFIG_DIR / "config.json"
PID_FILE = DATA_DIR / "app.pid"
ACTIVE_PORT_FILE = DATA_DIR / "active_port.txt"


def _compute_disk_build_id() -> str:
    h = hashlib.sha256()
    watched: List[Path] = list(sorted(SRC_DIR.glob("*.py")))
    if STATIC_DIR.is_dir():
        for ext in ("*.html", "*.js", "*.css"):
            watched.extend(sorted(STATIC_DIR.glob(ext)))
    for p in watched:
        try:
            st = p.stat()
            rel = p.relative_to(SRC_DIR).as_posix()
            h.update(f"{rel}:{st.st_mtime_ns}:{st.st_size};".encode("utf-8"))
        except OSError:
            continue
    return h.hexdigest()[:12]


STARTUP_BUILD_ID = _compute_disk_build_id()

RUNTIME_STATE: Dict[str, Any] = {
    "port": 18775,
    "url": "http://127.0.0.1:18775",
    "stop_event": threading.Event(),
    "mutex_handle": None,
}


def _is_runtime_token_expired(rt: Dict[str, Any], grace_sec: float = 60.0) -> bool:
    exp_raw = str(rt.get("token_expires_at") or "").strip()
    if not exp_raw:
        return False
    try:
        dt = datetime.fromisoformat(exp_raw.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp() < (time.time() - grace_sec)
    except Exception:
        return False


def append_bounded_log(
    log_path: Path,
    text: str,
    *,
    max_bytes: int = 2 * 1024 * 1024,
    keep_bytes: int = 1 * 1024 * 1024,
) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if log_path.is_file():
        with contextlib.suppress(OSError):
            size = log_path.stat().st_size
            if size > max_bytes:
                raw = log_path.read_bytes()
                tail = raw[-max(256, int(keep_bytes)):]
                nl = tail.find(b"\n")
                if 0 <= nl < len(tail) - 1:
                    tail = tail[nl + 1:]
                log_path.write_bytes(tail)
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(text)


def log_line(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n"
    with contextlib.suppress(Exception):
        append_bounded_log(LOGS_DIR / "app.log", line)
    with contextlib.suppress(Exception):
        print(msg, flush=True)


def load_config(config_file: Optional[Path] = None) -> Dict[str, Any]:
    defaults: Dict[str, Any] = {
        "port": 18775,
        "colab_bridge_dir": "",
        "default_session_name": "h3-studio-task",
        "heartbeat_interval_sec": 150,
        "free_wait_keepalive_max_sec": 2700,
        "pro_audition_idle_stop_sec": 180,
        "pro_post_idle_stop_sec": 180,
        "max_upload_mb": 200,
        "drive_cache_enabled": True,
        "drive_cache_account": "auto",
        "drive_cache_preferred": "auto",
        "drive_check_updates": True,
        "drive_quota_projects": {},
        "http_proxy": "",
        "colab_backend": "bridge",
        "colab_mcp_endpoint": DEFAULT_COLAB_MCP_ENDPOINT,
        "colab_mcp_quota_project": "",
    }
    loaded = safe_read_json(config_file or CONFIG_FILE)
    if isinstance(loaded, dict):
        defaults.update(loaded)
    use_default_config = (config_file is None) or (Path(config_file).resolve() == CONFIG_FILE.resolve())
    if use_default_config:
        local_override = safe_read_json(DATA_DIR / "local_config.json")
        if isinstance(local_override, dict):
            defaults.update(local_override)
    if not isinstance(defaults.get("drive_quota_projects"), dict):
        defaults["drive_quota_projects"] = {}
    return defaults


_LOCAL_OVERRIDE_KEYS = (
    "drive_quota_projects",
    "drive_cache_enabled",
    "drive_cache_account",
    "drive_cache_preferred",
    "drive_check_updates",
    "vision_director_custom",
    "vision_director_custom_models",
)
_VALID_CUSTOM_VISION_DEVICES = {"cpu", "gpu_t4"}
_VALID_CUSTOM_VISION_HANDLERS = {"qwen25_vl", "qwen3_vl", "llava15", "llava16", "minicpm_v"}
_VALID_CUSTOM_VISION_ENGINES = {"gguf", "transformers_4bit"}
_VALID_CUSTOM_VISION_ARCHS = {"auto", "qwen25_vl", "qwen3_vl", "qwen2_vl", "llava", "minicpm_v"}
_HF_REPO_ID_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")


def _validate_hf_repo_id(raw_repo: Any) -> str:
    repo = str(raw_repo or "").strip()
    if not repo or len(repo) > 120 or ".." in repo or not _HF_REPO_ID_RE.match(repo):
        raise ValueError("Hugging Face 仓库格式无效，请填写形如 org/model-name 的仓库 ID。")
    return repo


def _sanitize_custom_vision_slot(raw: Any) -> Dict[str, Any]:
    src = raw if isinstance(raw, dict) else {}
    engine_raw = str(src.get("engine") or "gguf").strip().lower()
    if engine_raw not in _VALID_CUSTOM_VISION_ENGINES:
        raise ValueError("加载引擎仅支持 gguf 或 transformers_4bit。")
    enabled = bool(src.get("enabled", True))
    label = str(src.get("label") or "").strip()[:60]
    raw_id = re.sub(r"[^a-z0-9_-]+", "_", str(src.get("id") or "").strip().lower()).strip("_-")[:24]
    if engine_raw == "transformers_4bit":
        hf_repo = _validate_hf_repo_id(src.get("hf_repo_id") or src.get("repo"))
        arch_raw = str(src.get("arch_family") or "auto").strip().lower()
        arch_family = arch_raw if arch_raw in _VALID_CUSTOM_VISION_ARCHS else "auto"
        try:
            max_px = int(src.get("max_pixels") or 602112)
        except (TypeError, ValueError):
            max_px = 602112
        max_px = max(200704, min(1003520, max_px))
        if not label:
            label = hf_repo.split("/")[-1][:60]
        slot_id = raw_id or re.sub(r"[^a-z0-9_-]+", "_", hf_repo.split("/")[-1].lower()).strip("_-")[:24] or "hf4b"
        return {
            "id": slot_id,
            "enabled": enabled,
            "label": label,
            "engine": "transformers_4bit",
            "device": "gpu_t4",
            "hf_repo_id": hf_repo,
            "arch_family": arch_family,
            "max_pixels": max_px,
            "thinking_mode": bool(src.get("thinking_mode", False)),
        }
    clean_gguf = _sanitize_custom_vision_cfg({**src, "enabled": enabled})
    slot_id = raw_id or re.sub(r"[^a-z0-9_-]+", "_", (clean_gguf.get("filename") or label or "gguf").lower()).strip("_-")[:24] or "gguf"
    return {
        "id": slot_id,
        "enabled": clean_gguf["enabled"],
        "label": clean_gguf["label"],
        "engine": "gguf",
        "device": clean_gguf["device"],
        "handler_type": clean_gguf["handler_type"],
        "gguf_url": clean_gguf["gguf_url"],
        "mmproj_url": clean_gguf["mmproj_url"],
        "filename": clean_gguf["filename"],
        "mmproj_filename": clean_gguf["mmproj_filename"],
    }


def _validate_custom_gguf_url(raw_url: Any, field_label: str) -> tuple[str, str]:
    url_str = str(raw_url or "").strip()
    if not url_str:
        raise ValueError(f"启用自定义视觉模型时必须填写 {field_label}。")
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in url_str):
        raise ValueError(f"{field_label} 不能包含空白字符或控制字符。")
    parsed = urllib.parse.urlparse(url_str)
    if parsed.scheme.lower() != "https":
        raise ValueError(f"{field_label} 必须使用 https:// 协议链接。")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError(f"{field_label} 缺少有效的主机域名。")
    if (
        host in {"localhost", "localhost.localdomain", "ip6-localhost", "ip6-loopback"}
        or host.endswith(".localhost")
        or host.endswith(".local")
    ):
        raise ValueError(f"{field_label} 不允许指向本地或内网地址。")
    try:
        ip_obj = ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        ip_obj = None
    if ip_obj is not None and (
        ip_obj.is_loopback
        or ip_obj.is_private
        or ip_obj.is_link_local
        or ip_obj.is_reserved
        or ip_obj.is_multicast
        or ip_obj.is_unspecified
    ):
        raise ValueError(f"{field_label} 不允许指向本地回环或私有网段 IP。")
    url_path = urllib.parse.unquote(parsed.path or "")
    if not url_path.lower().endswith(".gguf"):
        raise ValueError(f"{field_label} 的路径必须以 .gguf 结尾。")
    raw_base = os.path.basename(url_path.rstrip("/"))
    safe_name = sanitize_filename(raw_base, fallback="model.gguf")
    if not safe_name.lower().endswith(".gguf"):
        safe_name = f"{safe_name}.gguf"
    return url_str, safe_name


def _sanitize_custom_vision_cfg(raw: Any) -> Dict[str, Any]:
    src = raw if isinstance(raw, dict) else {}
    enabled = bool(src.get("enabled", False))
    label = str(src.get("label") or "").strip()[:60] or "自定义视觉模型 (GGUF)"
    device_raw = str(src.get("device") or "").strip().lower()
    if not device_raw:
        device = "gpu_t4"
    elif device_raw in _VALID_CUSTOM_VISION_DEVICES:
        device = device_raw
    elif enabled:
        raise ValueError("运行设备仅支持 cpu 或 gpu_t4。")
    else:
        device = "gpu_t4"

    handler_raw = str(src.get("handler_type") or "").strip().lower()
    if not handler_raw:
        handler_type = "qwen25_vl"
    elif handler_raw in _VALID_CUSTOM_VISION_HANDLERS:
        handler_type = handler_raw
    elif enabled:
        raise ValueError("视觉处理器类型仅支持 qwen25_vl / llava15 / llava16 / minicpm_v。")
    else:
        handler_type = "qwen25_vl"

    gguf_url = str(src.get("gguf_url") or "").strip()
    mmproj_url = str(src.get("mmproj_url") or "").strip()
    filename = ""
    mmproj_filename = ""

    if enabled:
        gguf_url, filename = _validate_custom_gguf_url(gguf_url, "GGUF 模型链接")
        mmproj_url, mmproj_filename = _validate_custom_gguf_url(mmproj_url, "mmproj 视觉投影链接")
    else:
        if gguf_url:
            p1 = urllib.parse.unquote(urllib.parse.urlparse(gguf_url).path or "")
            b1 = os.path.basename(p1.rstrip("/"))
            if b1:
                filename = sanitize_filename(b1, fallback="model.gguf")
        if mmproj_url:
            p2 = urllib.parse.unquote(urllib.parse.urlparse(mmproj_url).path or "")
            b2 = os.path.basename(p2.rstrip("/"))
            if b2:
                mmproj_filename = sanitize_filename(b2, fallback="mmproj.gguf")

    return {
        "enabled": enabled,
        "label": label,
        "device": device,
        "handler_type": handler_type,
        "gguf_url": gguf_url,
        "mmproj_url": mmproj_url,
        "filename": filename,
        "mmproj_filename": mmproj_filename,
    }


def _build_public_vision_models(cfg_obj: Optional[Dict[str, Any]] = None) -> Dict[str, Dict[str, Any]]:
    models: Dict[str, Dict[str, Any]] = {
        "cpu_3b": {
            "key": "qwen25_vl_3b",
            "backend": "cpu_3b",
            "label": "Qwen2.5-VL-3B-Instruct 视觉导演（0-CCU CPU）",
            "short_label": "CPU 3B（免抢卡）",
            "use_gpu": False,
            "is_custom": False,
            "handler_type": "qwen25_vl",
        },
        "gpu_t4_7b": {
            "key": "qwen25_vl_7b",
            "backend": "gpu_t4_7b",
            "label": "Qwen2.5-VL-7B-Instruct 视觉导演（Free T4 精准 · 0 Pro CCU）",
            "short_label": "Free T4 7B（精准看图）",
            "use_gpu": True,
            "is_custom": False,
            "engine": "gguf",
            "handler_type": "qwen25_vl",
            "thinking_mode": False,
        },
        "gpu_t4_qwen3_8b": {
            "key": "qwen3_vl_8b",
            "backend": "gpu_t4_qwen3_8b",
            "label": "Qwen3-VL-8B-Instruct 视觉导演（Free T4 4-bit · 新代强理解）",
            "short_label": "Free T4 Qwen3-VL 8B",
            "use_gpu": True,
            "is_custom": False,
            "engine": "transformers_4bit",
            "arch_family": "qwen3_vl",
            "thinking_mode": False,
        },
        "gpu_t4_qwen3_8b_thinking": {
            "key": "qwen3_vl_8b_thinking",
            "backend": "gpu_t4_qwen3_8b_thinking",
            "label": "Qwen3-VL-8B-Thinking 视觉导演（Free T4 4-bit · 深度推理）",
            "short_label": "Free T4 Qwen3-VL Thinking",
            "use_gpu": True,
            "is_custom": False,
            "engine": "transformers_4bit",
            "arch_family": "qwen3_vl",
            "thinking_mode": True,
        },
        "gpu_t4_minicpm_v45": {
            "key": "minicpm_v_4_5",
            "backend": "gpu_t4_minicpm_v45",
            "label": "MiniCPM-V 4.5 视觉导演（Free T4 4-bit · 高分多图）",
            "short_label": "Free T4 MiniCPM-V 4.5",
            "use_gpu": True,
            "is_custom": False,
            "engine": "transformers_4bit",
            "arch_family": "minicpm_v",
            "thinking_mode": False,
        },
    }
    raw_custom = (cfg_obj or {}).get("vision_director_custom")
    if isinstance(raw_custom, dict) and raw_custom.get("enabled"):
        try:
            clean = _sanitize_custom_vision_cfg(raw_custom)
        except ValueError:
            clean = None
        if clean and clean.get("enabled") and clean.get("gguf_url") and clean.get("mmproj_url"):
            dev = clean["device"]
            lbl = clean["label"]
            models["custom_local"] = {
                "key": "custom_local",
                "backend": "custom_local",
                "label": lbl,
                "short_label": f"{lbl}（{'Free T4' if dev == 'gpu_t4' else 'CPU'}）",
                "use_gpu": dev == "gpu_t4",
                "is_custom": True,
                "engine": "gguf",
                "handler_type": clean["handler_type"],
            }
    raw_slots = (cfg_obj or {}).get("vision_director_custom_models")
    if isinstance(raw_slots, list):
        for idx, slot in enumerate(raw_slots):
            if not isinstance(slot, dict) or not slot.get("enabled", True):
                continue
            try:
                clean_s = _sanitize_custom_vision_slot(slot)
            except ValueError:
                continue
            b_key = f"custom_{clean_s['id']}"
            if b_key in models:
                b_key = f"custom_{clean_s['id']}_{idx + 1}"
            eng = clean_s["engine"]
            dev = clean_s["device"]
            lbl = clean_s["label"]
            tag = "T4 4-bit" if eng == "transformers_4bit" else ("Free T4" if dev == "gpu_t4" else "CPU")
            models[b_key] = {
                "key": b_key,
                "backend": b_key,
                "label": lbl,
                "short_label": f"{lbl}（{tag}）",
                "use_gpu": (dev == "gpu_t4") or (eng == "transformers_4bit"),
                "is_custom": True,
                "engine": eng,
                "handler_type": clean_s.get("handler_type", ""),
                "arch_family": clean_s.get("arch_family", ""),
                "thinking_mode": bool(clean_s.get("thinking_mode", False)),
            }
    return models


def create_app(
    config_override: Optional[Dict[str, Any]] = None,
    adapter_override: Any = None,
    config_file: Optional[Path] = None,
) -> FastAPI:
    active_config_file = Path(config_file) if config_file is not None else CONFIG_FILE
    cfg = load_config(active_config_file)
    if config_override:
        cfg.update(config_override)

    adapter = adapter_override or ColabBridgeAdapter(
        base_dir=BASE_DIR,
        bridge_dir_override=str(cfg.get("colab_bridge_dir") or ""),
        http_proxy=str(cfg.get("http_proxy") or ""),
        colab_backend=str(cfg.get("colab_backend") or "bridge"),
        colab_mcp_endpoint=str(cfg.get("colab_mcp_endpoint") or DEFAULT_COLAB_MCP_ENDPOINT),
        colab_mcp_quota_project=str(cfg.get("colab_mcp_quota_project") or ""),
        account_quota_projects=dict(cfg.get("drive_quota_projects") or {}),
    )
    persist_config = (config_override is None) or (config_file is not None)
    cfg_lock = threading.Lock()

    def _save_cfg_locked() -> None:
        if not persist_config:
            return
        with contextlib.suppress(Exception):
            if active_config_file.resolve() == CONFIG_FILE.resolve():
                local_cfg_path = DATA_DIR / "local_config.json"
                existing = safe_read_json(local_cfg_path)
                payload: Dict[str, Any] = dict(existing) if isinstance(existing, dict) else {}
                for k in _LOCAL_OVERRIDE_KEYS:
                    if k in cfg:
                        payload[k] = cfg[k]
                atomic_write_json(local_cfg_path, payload)
            else:
                atomic_write_json(active_config_file, cfg)

    def _get_vision_custom_cfg() -> Dict[str, Any]:
        with cfg_lock:
            raw = cfg.get("vision_director_custom")
        try:
            return _sanitize_custom_vision_cfg(raw)
        except ValueError:
            raw_copy = dict(raw) if isinstance(raw, dict) else {}
            raw_copy["enabled"] = False
            return _sanitize_custom_vision_cfg(raw_copy)

    def _on_quota_updated(new_map: Dict[str, str]) -> None:
        with cfg_lock:
            cfg["drive_quota_projects"] = dict(new_map)
            _save_cfg_locked()
        if hasattr(adapter, "update_quota_projects"):
            with contextlib.suppress(Exception):
                adapter.update_quota_projects(dict(new_map))

    def _get_drive_prefs() -> Dict[str, Any]:
        with cfg_lock:
            return {
                "drive_cache_enabled": bool(cfg.get("drive_cache_enabled", True)),
                "drive_cache_account": str(cfg.get("drive_cache_account") or "auto").strip() or "auto",
                "drive_cache_preferred": str(cfg.get("drive_cache_preferred") or "auto").strip() or "auto",
                "drive_check_updates": bool(cfg.get("drive_check_updates", True)),
            }

    jobs_dir = Path(str(cfg.get("jobs_dir") or (DATA_DIR / "jobs")))
    job_mgr = H3JobManager(
        adapter=adapter,
        jobs_dir=jobs_dir,
        default_session_name=str(cfg.get("default_session_name") or "h3-studio-task"),
        heartbeat_interval_sec=float(cfg.get("heartbeat_interval_sec") or 150.0),
        free_wait_keepalive_max_sec=float(cfg.get("free_wait_keepalive_max_sec") or 2700.0),
        pro_audition_idle_stop_sec=float(cfg.get("pro_audition_idle_stop_sec") or 180.0),
        pro_post_idle_stop_sec=float(cfg.get("pro_post_idle_stop_sec", 180.0)),
        drive_quota_projects=dict(cfg.get("drive_quota_projects") or {}),
        on_quota_projects_updated=_on_quota_updated,
        drive_cache_preferred=str(cfg.get("drive_cache_preferred") or "auto"),
    )

    def _persist_drive_prefs(
        *,
        enabled: Optional[bool] = None,
        account: Optional[str] = None,
        check_updates: Optional[bool] = None,
        resolved_account: Optional[str] = None,
    ) -> Dict[str, Any]:
        with cfg_lock:
            if enabled is not None:
                cfg["drive_cache_enabled"] = bool(enabled)
            if check_updates is not None:
                cfg["drive_check_updates"] = bool(check_updates)
            if account is not None:
                clean_acct = str(account or "").strip() or "auto"
                cfg["drive_cache_account"] = clean_acct
                if clean_acct != "auto":
                    cfg["drive_cache_preferred"] = clean_acct
            if resolved_account is not None:
                clean_res = str(resolved_account or "").strip()
                if clean_res and clean_res != "auto":
                    cfg["drive_cache_preferred"] = clean_res
            pref_now = str(cfg.get("drive_cache_preferred") or "auto")
            _save_cfg_locked()
        job_mgr.set_drive_cache_preferred(pref_now)
        return _get_drive_prefs()

    job_mgr._on_drive_account_resolved = lambda acct_name: _persist_drive_prefs(resolved_account=acct_name)

    api = FastAPI(title=APP_TITLE, version="1.0.0")
    api.state.adapter = adapter
    api.state.job_mgr = job_mgr
    api.state.config = cfg

    if STATIC_DIR.is_dir():
        api.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @api.api_route("/", methods=["GET", "HEAD"], response_class=HTMLResponse, include_in_schema=False)
    def index_page():
        index_file = STATIC_DIR / "index.html"
        if not index_file.is_file():
            raise HTTPException(status_code=500, detail="Frontend index.html missing")
        return HTMLResponse(
            index_file.read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-store, max-age=0"},
        )

    def _is_loopback_request(request: Optional[Request]) -> bool:
        host = str(request.client.host or "").strip().lower() if (request is not None and request.client is not None) else ""
        return host in {"127.0.0.1", "::1", "localhost", "testclient"}

    @api.get("/api/health")
    def api_health(request: Request):
        disk_bid = _compute_disk_build_id()
        stale = bool(disk_bid != STARTUP_BUILD_ID)
        return {
            "ok": True,
            "app": APP_ID,
            "title": APP_TITLE,
            "api_version": API_VERSION,
            "build_id": STARTUP_BUILD_ID,
            "disk_build_id": disk_bid,
            "buildStale": stale,
            "build_stale": stale,
            "needs_restart": stale,
            "pid": os.getpid(),
            "port": RUNTIME_STATE["port"],
            "os_name": os.name,
            "is_local_client": _is_loopback_request(request),
            "bridge": adapter.health_check(),
            "ffmpeg": find_ffmpeg_binaries(),
        }

    @api.get("/api/colab-mcp/status")
    def api_colab_mcp_status():
        endpoint = str(cfg.get("colab_mcp_endpoint") or DEFAULT_COLAB_MCP_ENDPOINT).strip()
        proxy_url = str(cfg.get("http_proxy") or "").strip()
        quota_proj = str(cfg.get("colab_mcp_quota_project") or "").strip()
        client = OfficialColabMCPClient(
            endpoint=endpoint,
            quota_project=quota_proj,
            http_proxy=proxy_url,
            timeout_sec=12.0,
        )
        t0 = time.monotonic()
        try:
            tools = client.list_tools(timeout_sec=12.0)
            tool_names = [str(t.get("name") or "") for t in tools if isinstance(t, dict) and t.get("name")]
            adapter_mcp = adapter.get_mcp_status_summary() if hasattr(adapter, "get_mcp_status_summary") else {}
            return {
                "ok": True,
                "reachable": True,
                "endpoint": endpoint,
                "backend": str(cfg.get("colab_backend") or "bridge"),
                "http_proxy_configured": bool(proxy_url),
                "quota_project_configured": bool(quota_proj or cfg.get("drive_quota_projects")),
                "adapter_mcp": adapter_mcp,
                "required_scope": COLAB_OAUTH_SCOPE,
                "tools_count": len(tool_names),
                "tools": tool_names,
                "elapsed_ms": int((time.monotonic() - t0) * 1000),
            }
        except Exception as exc:
            return {
                "ok": False,
                "reachable": False,
                "endpoint": endpoint,
                "backend": str(cfg.get("colab_backend") or "bridge"),
                "quota_project_configured": bool(quota_proj or cfg.get("drive_quota_projects")),
                "required_scope": COLAB_OAUTH_SCOPE,
                "error": str(exc),
                "elapsed_ms": int((time.monotonic() - t0) * 1000),
            }

    def _build_gpu_tier_routing() -> Dict[str, str]:
        return {
            "free": "free_t4",
            "hybrid": "free_t4",
            "T4": "free_t4",
            "L4": "pro_l4",
            "A100": "pro_a100_40g",
            "A100:high_mem": "pro_a100_80g",
            "H100": "pro_a100_80g",
            "G4": "pro_a100_80g",
        }

    def _build_gpu_preset_matrix() -> Dict[str, Any]:
        all_keys = list(PRESET_MAP.keys())
        free_keys = [k for k in ("speed", "balanced", "director_cut", "quality_480p") if k in PRESET_MAP]
        if len(free_keys) < 3:
            for k in all_keys:
                if k not in free_keys:
                    free_keys.append(k)
                if len(free_keys) >= 3:
                    break

        def _parse_wh(res_s: str, cfg_p: Dict[str, Any]) -> tuple[int, int]:
            w = int(cfg_p.get("width") or 0)
            h = int(cfg_p.get("height") or 0)
            res_low = str(res_s or cfg_p.get("resolution") or "").lower()
            if "x" in res_low:
                parts = res_low.split("x", 1)
                if parts[0].strip().isdigit() and parts[1].strip().isdigit():
                    return int(parts[0].strip()), int(parts[1].strip())
            return w, h

        def _tier_item(
            pk: str,
            *,
            compute_mode: str,
            hw: Dict[str, Any],
            label_fields: tuple[str, ...],
            desc_fields: tuple[str, ...],
            est_field: str,
            recommended_key: str,
        ) -> Dict[str, Any]:
            cfg_p = PRESET_MAP[pk]
            plan = resolve_runtime_plan(hw, pk, compute_mode=compute_mode, triton_available=True)
            res_str = str(plan.get("resolution") or cfg_p.get("resolution") or "")
            w, h = _parse_wh(res_str, cfg_p)
            label_val = ""
            for lf in label_fields:
                if cfg_p.get(lf):
                    label_val = str(cfg_p[lf])
                    break
            desc_val = ""
            for df in desc_fields:
                if cfg_p.get(df):
                    desc_val = str(cfg_p[df])
                    break
            post_up = bool(plan.get("post_upscale_2x", False))
            spatial_up = str(plan.get("spatial_upsampling") or "")
            if post_up:
                upscale_mode = "post_2x"
            elif spatial_up == "h3_vae*2":
                upscale_mode = "native_x2_vae"
            else:
                upscale_mode = "none"
            return {
                "preset_key": pk,
                "label": label_val or str(cfg_p.get("label") or pk),
                "description": desc_val or str(plan.get("strategy_summary") or ""),
                "resolution": res_str,
                "width": w,
                "height": h,
                "steps": int(plan.get("steps") or cfg_p.get("steps") or 0),
                "guidance_phases": int(plan.get("guidance_phases") or 1),
                "steps2": int(plan.get("steps2") or 0),
                "post_upscale_2x": post_up,
                "spatial_upsampling": spatial_up,
                "upscale_mode": upscale_mode,
                "profile": int(plan.get("profile") or 0),
                "backbone_family": str(plan.get("backbone_family") or "14b"),
                "sample_solver": str(plan.get("sample_solver") or ""),
                "lock_single_model": bool(plan.get("lock_single_model", False)),
                "est_min_per_5s": float(cfg_p.get(est_field) or 0.0),
                "strategy_summary": str(plan.get("strategy_summary") or ""),
                "recommended": pk == recommended_key,
            }

        hw_free_t4 = {"device_tier": "t4_16g", "device_type": "t4_gpu", "vram_gb": 15.0, "ram_gb": 12.7, "sm_major": 7, "profile": 5}
        hw_pro_l4 = {"device_tier": "l4_24g", "device_type": "l4_gpu", "vram_gb": 22.5, "ram_gb": 53.0, "sm_major": 8, "profile": 4}
        hw_pro_a40 = {"device_tier": "a100_40g", "device_type": "a100_gpu", "vram_gb": 40.0, "ram_gb": 83.5, "sm_major": 8, "profile": 3}
        hw_pro_a80 = {"device_tier": "a100_80g", "device_type": "high_vram_gpu", "vram_gb": 80.0, "ram_gb": 167.0, "sm_major": 8, "profile": 1}

        return {
            "free_t4": {
                "mode": "free",
                "gpu": "T4",
                "high_mem": False,
                "label": "Free T4 (15GB)",
                "tiers": [
                    _tier_item(
                        k,
                        compute_mode="free",
                        hw=hw_free_t4,
                        label_fields=("free_t4_label", "label"),
                        desc_fields=("free_t4_desc",),
                        est_field="t4_min_per_5s",
                        recommended_key="balanced",
                    )
                    for k in free_keys
                ],
            },
            "pro_l4": {
                "mode": "pro",
                "gpu": "L4",
                "high_mem": False,
                "label": "Pro L4 (24GB)",
                "tiers": [
                    _tier_item(
                        k,
                        compute_mode="pro",
                        hw=hw_pro_l4,
                        label_fields=("l4_label", "label"),
                        desc_fields=("l4_desc",),
                        est_field="l4_min_per_5s",
                        recommended_key="quality_480p" if "quality_480p" in PRESET_MAP else "balanced",
                    )
                    for k in all_keys
                ],
            },
            "pro_a100_40g": {
                "mode": "pro",
                "gpu": "A100",
                "high_mem": False,
                "label": "Pro A100 40GB",
                "tiers": [
                    _tier_item(
                        k,
                        compute_mode="pro",
                        hw=hw_pro_a40,
                        label_fields=("a100_40g_label", "a100_label", "label"),
                        desc_fields=("a100_40g_desc", "a100_desc"),
                        est_field="a100_min_per_5s",
                        recommended_key="quality" if "quality" in PRESET_MAP else "balanced",
                    )
                    for k in all_keys
                ],
            },
            "pro_a100_80g": {
                "mode": "pro",
                "gpu": "A100",
                "high_mem": True,
                "label": "Pro A100 / H100 / G4 80GB+",
                "tiers": [
                    _tier_item(
                        k,
                        compute_mode="pro",
                        hw=hw_pro_a80,
                        label_fields=("a100_80g_label", "a100_label", "label"),
                        desc_fields=("a100_80g_desc", "a100_desc"),
                        est_field="a100_min_per_5s",
                        recommended_key="quality" if "quality" in PRESET_MAP else "balanced",
                    )
                    for k in all_keys
                ],
            },
        }

    @api.get("/api/presets")
    def api_presets():
        with cfg_lock:
            vision_models = _build_public_vision_models(cfg)
            custom_slots = list(cfg.get("vision_director_custom_models") or [])
        return {
            "ok": True,
            "presets": PRESET_MAP,
            "gpu_preset_matrix": _build_gpu_preset_matrix(),
            "gpu_tier_routing": _build_gpu_tier_routing(),
            "compute_modes": ["free", "pro", "hybrid"],
            "durations": DURATION_MAP,
            "pacing_modes": PACING_MODES,
            "director_models": DIRECTOR_MODELS,
            "vision_director_models": vision_models,
            "vision_director_custom": _get_vision_custom_cfg(),
            "vision_director_custom_models": custom_slots,
            "templates": TEMPLATES,
            "h3_blueprints": H3_BLUEPRINTS,
            "shot_sizes": SHOT_SIZES,
            "camera_motions": CAMERA_MOTIONS,
            "pro_gpus": list(VALID_PRO_GPUS),
            "wait_policies": WAIT_POLICY_MAP,
            "drive_preferences": _get_drive_prefs(),
        }

    @api.get("/api/config")
    def api_config():
        return api_presets()

    @api.post("/api/prompt/lint")
    def api_prompt_lint(payload: Optional[Dict[str, Any]] = None):
        body = payload if isinstance(payload, dict) else {}
        res = lint_prompts(
            str(body.get("scene_lock") or ""),
            list(body.get("acts") or []),
            pacing_mode=str(body.get("pacing_mode") or "narrative"),
            preset_key=str(body.get("preset_key") or "balanced"),
            seam_mode=str(body.get("seam_mode") or ""),
            skip_audition=bool(body.get("skip_audition", False)),
            use_storyboard=bool(body.get("use_storyboard", False)),
        )
        return {"ok": True, **res}

    @api.post("/api/prompt/autofix")
    def api_prompt_autofix(payload: Optional[Dict[str, Any]] = None):
        body = payload if isinstance(payload, dict) else {}
        res = auto_fix_prompts(
            str(body.get("scene_lock") or ""),
            list(body.get("acts") or []),
            pacing_mode=str(body.get("pacing_mode") or "narrative"),
            preset_key=str(body.get("preset_key") or "balanced"),
        )
        return {"ok": True, **res}

    @api.post("/api/prompt/compile")
    def api_prompt_compile(payload: Optional[Dict[str, Any]] = None):
        body = payload if isinstance(payload, dict) else {}
        res = compile_structured_shots(body)
        return {"ok": True, **res}

    @api.post("/api/prompt/byo-pack")
    def api_prompt_byo_pack(payload: Optional[Dict[str, Any]] = None):
        body = payload if isinstance(payload, dict) else {}
        try:
            dur = int(body.get("duration_sec") or 30)
            pm = str(body.get("pacing_mode") or "narrative").strip().lower()
            plan = (PACING_MODES.get(pm) or PACING_MODES["narrative"])["plans"].get(str(dur), {"acts": 2, "beats_per_act": 4})
            actual_num_acts = int(body.get("num_acts") or plan["acts"])
            actual_beats_per_act = int(body.get("beats_per_act") or plan["beats_per_act"])
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=f"参数格式错误: {exc}") from exc
        pack = build_byo_chat_pack(
            str(body.get("idea") or "30秒高燃电影动作短片"),
            duration_sec=dur,
            pacing_mode=pm,
            num_acts=actual_num_acts,
            beats_per_act=actual_beats_per_act,
            existing_scene_lock=str(body.get("existing_scene_lock") or ""),
        )
        return {"ok": True, "pack": pack, "num_acts": actual_num_acts, "beats_per_act": actual_beats_per_act}

    @api.post("/api/prompt/import-json")
    def api_prompt_import_json(payload: Optional[Dict[str, Any]] = None):
        body = payload if isinstance(payload, dict) else {}
        try:
            dur = int(body.get("duration_sec") or 30)
            pm = str(body.get("pacing_mode") or "narrative").strip().lower()
            plan = (PACING_MODES.get(pm) or PACING_MODES["narrative"])["plans"].get(str(dur), {"acts": 2, "beats_per_act": 4})
            res = import_byo_chat_json(
                str(body.get("raw_text") or ""),
                num_acts=int(body.get("num_acts") or plan["acts"]),
                beats_per_act=int(body.get("beats_per_act") or plan["beats_per_act"]),
                pacing_mode=pm,
                preset_key=str(body.get("preset_key") or "balanced"),
            )
            return {"ok": True, **res}
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.get("/api/director/models")
    def api_director_models():
        return {"ok": True, "models": DIRECTOR_MODELS, "director_models": DIRECTOR_MODELS}

    @api.post("/api/director/suggest")
    def api_director_suggest(payload: Optional[Dict[str, Any]] = None):
        body = payload if isinstance(payload, dict) else {}
        prefs = _get_drive_prefs()
        try:
            job = job_mgr.start_director_suggest_job(
                idea=str(body.get("idea") or ""),
                duration_sec=int(body.get("duration_sec") or 15),
                pacing_mode=str(body.get("pacing_mode") or "narrative"),
                model_key=str(body.get("model_key") or "qwen3_4b_abliterated"),
                free_account=str(body.get("free_account") or "auto"),
                existing_scene_lock=str(body.get("existing_scene_lock") or ""),
                existing_acts=list(body.get("existing_acts") or []) if isinstance(body.get("existing_acts"), list) else [],
                lint_issues=list(body.get("lint_issues") or []) if isinstance(body.get("lint_issues"), list) else [],
                compute_mode=str(body.get("compute_mode") or "free"),
                use_storyboard=bool(body.get("use_storyboard", False)),
                director_mode=str(body.get("director_mode") or "generate"),
                bypass_cache=bool(body.get("bypass_cache", False)),
                drive_cache=bool(body.get("drive_cache", prefs["drive_cache_enabled"])),
                drive_cache_account=str(body.get("drive_cache_account") or prefs["drive_cache_account"]),
                drive_check_updates=bool(body.get("drive_check_updates", prefs["drive_check_updates"])),
            )
            return {"ok": True, "job": job}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/api/director/vision-custom")
    def api_director_vision_custom(payload: Optional[Dict[str, Any]] = None):
        body = payload if isinstance(payload, dict) else {}
        try:
            clean_custom = _sanitize_custom_vision_cfg(body)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        with cfg_lock:
            cfg["vision_director_custom"] = clean_custom
            _save_cfg_locked()
            vision_models = _build_public_vision_models(cfg)
        return {
            "ok": True,
            "vision_director_models": vision_models,
            "vision_director_custom": clean_custom,
        }

    @api.post("/api/director/vision-custom-models")
    def api_director_vision_custom_models(payload: Optional[Dict[str, Any]] = None):
        body = payload if isinstance(payload, dict) else {}
        action = str(body.get("action") or "upsert").strip().lower()
        with cfg_lock:
            cur_list = [dict(x) for x in (cfg.get("vision_director_custom_models") or []) if isinstance(x, dict)]
            if action == "delete":
                del_id = str(body.get("id") or "").strip().lower()
                cur_list = [x for x in cur_list if str(x.get("id") or "").strip().lower() != del_id]
            elif action == "upsert":
                slot_raw = body.get("slot") if isinstance(body.get("slot"), dict) else body
                try:
                    clean_slot = _sanitize_custom_vision_slot(slot_raw)
                except ValueError as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc
                replaced = False
                for idx, ex in enumerate(cur_list):
                    if str(ex.get("id") or "").strip().lower() == clean_slot["id"]:
                        cur_list[idx] = clean_slot
                        replaced = True
                        break
                if not replaced:
                    if len(cur_list) >= 12:
                        raise HTTPException(status_code=400, detail="最多保存 12 个本地自定义视觉模型槽位，请先删除旧槽位。")
                    cur_list.append(clean_slot)
            else:
                raise HTTPException(status_code=400, detail=f"不支持的操作类型：{action}")
            cfg["vision_director_custom_models"] = cur_list
            _save_cfg_locked()
            vision_models = _build_public_vision_models(cfg)
        return {
            "ok": True,
            "vision_director_models": vision_models,
            "vision_director_custom_models": cur_list,
        }

    @api.post("/api/director/vision-suggest")
    async def api_director_vision_suggest(
        ref_images: List[UploadFile] = File(default=[]),
        ref_image: Optional[UploadFile] = File(default=None),
        multi_ref_mode: str = Form(default="chain"),
        duration_sec: int = Form(default=15),
        pacing_mode: str = Form(default="narrative"),
        compute_mode: str = Form(default="free"),
        user_hint: str = Form(default=""),
        vision_backend: str = Form(default="cpu_3b"),
        bypass_cache: bool = Form(default=False),
        free_account: str = Form(default="auto"),
    ):
        prefs = _get_drive_prefs()
        with cfg_lock:
            allowed_vision_models = _build_public_vision_models(cfg)
            raw_custom_v = cfg.get("vision_director_custom")
            custom_vision_cfg = dict(raw_custom_v) if isinstance(raw_custom_v, dict) else None
            raw_custom_list = cfg.get("vision_director_custom_models")
            custom_vision_models = [dict(x) for x in raw_custom_list if isinstance(x, dict)] if isinstance(raw_custom_list, list) else []
        clean_backend = str(vision_backend or "cpu_3b").strip() or "cpu_3b"
        if clean_backend not in allowed_vision_models:
            raise HTTPException(status_code=400, detail=f"不支持或未启用的视觉模型引擎：{clean_backend}")
        max_bytes = int(max(10, int(cfg.get("max_upload_mb") or 200))) * 1024 * 1024
        files_in: List[UploadFile] = [f for f in (ref_images or []) if f is not None and (f.filename or "")]
        if not files_in and ref_image is not None and (ref_image.filename or ""):
            files_in = [ref_image]
        if not files_in:
            raise HTTPException(status_code=400, detail="请至少上传 1 张参考图片用于看图构思。")
        if len(files_in) > 24:
            raise HTTPException(status_code=400, detail="看图构思最多支持 24 张参考图。")

        total_bytes = 0
        parsed_refs: List[Tuple[str, bytes]] = []
        for idx, up in enumerate(files_in):
            raw = await up.read()
            if not raw:
                continue
            total_bytes += len(raw)
            if total_bytes > max_bytes:
                raise HTTPException(status_code=413, detail="上传参考图总大小超过限制。")
            parsed_refs.append((str(up.filename or f"ref_{idx + 1}.jpg"), raw))

        if not parsed_refs:
            raise HTTPException(status_code=400, detail="上传图片内容为空，请重新选择图片。")

        try:
            job = job_mgr.start_vision_director_job(
                ref_images=parsed_refs,
                multi_ref_mode=multi_ref_mode,
                duration_sec=int(duration_sec or 15),
                pacing_mode=pacing_mode,
                compute_mode=compute_mode,
                user_hint=user_hint,
                vision_backend=clean_backend,
                free_account=free_account,
                bypass_cache=bool(bypass_cache),
                drive_cache=bool(prefs["drive_cache_enabled"]),
                drive_cache_account=str(prefs["drive_cache_account"]),
                drive_check_updates=bool(prefs["drive_check_updates"]),
                custom_vision_cfg=custom_vision_cfg,
                custom_vision_models=custom_vision_models,
            )
            return {"ok": True, "job": job}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.get("/api/accounts")
    def api_accounts(refresh: bool = Query(default=False)):
        rt_warning = ""
        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                fut_acc = pool.submit(adapter.list_accounts, refresh_usage=refresh)
                fut_rt = pool.submit(adapter.list_runtimes, sync_remote=refresh)
                acc_data = fut_acc.result()
                try:
                    rt_data = fut_rt.result()
                except BridgeAdapterError as rt_exc:
                    rt_data = {"runtimes": []}
                    rt_warning = str(rt_exc)
        except BridgeAdapterError as exc:
            return JSONResponse(
                status_code=502,
                content={"ok": False, "error": str(exc), "code": exc.code, "accounts": [], "runtimes": []},
            )

        raw_accounts = acc_data.get("accounts") if isinstance(acc_data, dict) else []
        raw_runtimes_all = rt_data.get("runtimes") if isinstance(rt_data, dict) else []
        raw_runtimes: List[Dict[str, Any]] = []
        stale_filtered = 0
        for rt in (raw_runtimes_all or []):
            if not isinstance(rt, dict):
                continue
            if (not refresh) and _is_runtime_token_expired(rt):
                stale_filtered += 1
                continue
            raw_runtimes.append(rt)

        rt_by_acc: Dict[str, List[Dict[str, Any]]] = {}
        for rt in raw_runtimes:
            acc_name = str(rt.get("account") or "")
            rt_by_acc.setdefault(acc_name, []).append(rt)

        enriched: List[Dict[str, Any]] = []
        for acc in (raw_accounts or []):
            if not isinstance(acc, dict):
                continue
            name = str(acc.get("account") or acc.get("name") or "")
            tier = str(acc.get("tier") or "free").lower()
            rts = rt_by_acc.get(name, [])
            enriched.append({
                **acc,
                "account": name,
                "tier": tier,
                "active_runtimes": rts,
            })

        enriched.sort(key=lambda a: (0 if a["tier"] == "free" else 1, a["account"]))
        return {
            "ok": True,
            "refreshed_at": time.strftime("%H:%M:%S"),
            "warning": rt_warning,
            "stale_runtimes_filtered": stale_filtered,
            "default_account": acc_data.get("default_account") if isinstance(acc_data, dict) else None,
            "low_ccu_warnings": acc_data.get("low_ccu_warnings") if isinstance(acc_data, dict) else [],
            "accounts": enriched,
            "runtimes": raw_runtimes,
        }

    @api.post("/api/accounts/login/start")
    def api_login_start(payload: Dict[str, Any]):
        try:
            res = adapter.login_start(
                account_hint=payload.get("account_hint") or None,
                label=payload.get("label") or None,
            )
            return {"ok": True, "data": res}
        except BridgeAdapterError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/api/accounts/login/finish")
    def api_login_finish(payload: Dict[str, Any]):
        flow_id = str(payload.get("flow_id") or "").strip()
        code = str(payload.get("code") or "").strip()
        if not flow_id or not code:
            raise HTTPException(status_code=400, detail="flow_id 和授权码均不能为空")
        try:
            res = adapter.login_finish(
                flow_id=flow_id,
                code=code,
                account=payload.get("account") or None,
                label=payload.get("label") or None,
            )
            return {"ok": True, "data": res}
        except BridgeAdapterError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/api/accounts/remove")
    def api_remove_account(payload: Dict[str, Any]):
        account = str(payload.get("account") or "").strip()
        if not account:
            raise HTTPException(status_code=400, detail="account 不能为空")
        busy_jobs = []
        for j in job_mgr.list_jobs(limit=100):
            if not isinstance(j, dict):
                continue
            if str(j.get("state") or "") not in {"running", "waiting_gpu", "pending"}:
                continue
            j_accts = [str(a) for a in (j.get("accounts") or [])]
            rt = j.get("active_runtime") if isinstance(j.get("active_runtime"), dict) else {}
            if account in j_accts or str(rt.get("account") or "") == account:
                busy_jobs.append(str(j.get("job_id") or ""))
        if busy_jobs:
            raise HTTPException(
                status_code=409,
                detail=f"账号「{account}」正在执行活跃任务（{', '.join(busy_jobs[:3])}），请先停止任务后再解绑。",
            )
        try:
            res = adapter.remove_account(account)
        except BridgeAdapterError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        with cfg_lock:
            changed = False
            if str(cfg.get("drive_cache_account") or "").strip() == account:
                cfg["drive_cache_account"] = "auto"
                changed = True
            if str(cfg.get("drive_cache_preferred") or "").strip() == account:
                cfg["drive_cache_preferred"] = "auto"
                changed = True
            qp_map = cfg.get("drive_quota_projects")
            if isinstance(qp_map, dict) and account in qp_map:
                qp_map.pop(account, None)
                changed = True
            pref_now = str(cfg.get("drive_cache_preferred") or "auto")
            if changed:
                _save_cfg_locked()
        if changed:
            job_mgr.set_drive_cache_preferred(pref_now)
        return {"ok": True, "data": res}

    @api.post("/api/runtimes/stop")
    def api_stop_runtime(payload: Dict[str, Any]):
        account = str(payload.get("account") or "").strip()
        session_name = payload.get("session_name") or None
        stop_all = bool(payload.get("stop_all_for_account", False))
        if not account:
            raise HTTPException(status_code=400, detail="account 不能为空")
        try:
            res = adapter.stop_runtime(
                account=account,
                session_name=session_name,
                stop_all_for_account=stop_all,
            )
            return {"ok": True, "data": res}
        except BridgeAdapterError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @api.get("/api/drive/status")
    def api_drive_status(account: str = Query(default=""), auto_enable: bool = Query(default=False)):
        if not hasattr(adapter, "prepare_drive_cache"):
            return {"ok": True, "enabled": False, "reason": "适配器未启用 Drive 缓存", "drive_preferences": _get_drive_prefs()}
        try:
            prefs = _get_drive_prefs()
            target_acct = (account or "").strip() or prefs["drive_cache_account"]
            prep_kwargs: Dict[str, Any] = {
                "account": target_acct,
                "preferred_account": prefs["drive_cache_preferred"],
                "cached_quota_projects": dict(cfg.get("drive_quota_projects") or {}),
                "include_token": False,
                "auto_enable": bool(auto_enable),
            }
            with contextlib.suppress(Exception):
                sig = inspect.signature(adapter.prepare_drive_cache)
                if "timeout_sec" in sig.parameters:
                    prep_kwargs["timeout_sec"] = 45.0 if auto_enable else 15.0
            res = adapter.prepare_drive_cache(**prep_kwargs)
            if isinstance(res, dict) and isinstance(res.get("quota_map_updates"), dict) and res["quota_map_updates"]:
                _on_quota_updated({**(cfg.get("drive_quota_projects") or {}), **res["quota_map_updates"]})
            if isinstance(res, dict) and res.get("enabled") and res.get("account") and not res.get("preferred_action"):
                _persist_drive_prefs(resolved_account=str(res["account"]))
            res.pop("access_token", None)
            res["drive_preferences"] = _get_drive_prefs()
            return res
        except Exception as exc:
            return {"ok": False, "enabled": False, "reason": str(exc), "drive_preferences": _get_drive_prefs()}

    @api.post("/api/drive/preferences")
    def api_save_drive_preferences(payload: Optional[Dict[str, Any]] = None):
        body = payload if isinstance(payload, dict) else {}
        prefs = _persist_drive_prefs(
            enabled=bool(body["drive_cache_enabled"]) if "drive_cache_enabled" in body else None,
            account=str(body["drive_cache_account"]) if "drive_cache_account" in body else None,
            check_updates=bool(body["drive_check_updates"]) if "drive_check_updates" in body else None,
        )
        return {"ok": True, "drive_preferences": prefs}

    @api.post("/api/drive/prewarm")
    def api_drive_prewarm(payload: Optional[Dict[str, Any]] = None):
        body = payload if isinstance(payload, dict) else {}
        prefs = _get_drive_prefs()
        try:
            job = job_mgr.start_drive_prewarm_job(
                target_preset=str(body.get("target_preset") or "quality_480p"),
                target_gpu=str(body.get("target_gpu") or "A100"),
                audition_preset=str(body.get("audition_preset") or "balanced"),
                high_mem=bool(body.get("high_mem", False)),
                free_account=str(body.get("free_account") or "auto"),
                drive_cache_account=str(body.get("drive_cache_account") or prefs["drive_cache_account"]),
                drive_check_updates=bool(body.get("drive_check_updates", prefs["drive_check_updates"])),
            )
            return {"ok": True, "job": job}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/api/remix/extract-frames")
    async def api_remix_extract_frames(
        source_video: Optional[UploadFile] = File(default=None),
        source_job_id: str = Form(default=""),
        count: int = Form(default=3),
    ):
        max_bytes = int(cfg.get("max_upload_mb", 200)) * 1024 * 1024
        src_job_clean = (source_job_id or "").strip()
        if src_job_clean and (source_video is None or not getattr(source_video, "filename", "")):
            src_job = job_mgr.get_job(src_job_clean)
            if not src_job:
                raise HTTPException(status_code=404, detail="未找到指定历史任务")
            fin_p = Path(str(((src_job.get("final_output") or {}).get("path")) or ""))
            if not fin_p.is_file():
                raise HTTPException(status_code=400, detail="该历史任务尚未生成最终成片")
            staging_id = f"rmx_{time.strftime('%Y%m%d_%H%M%S')}_{hashlib.sha1(src_job_clean.encode('utf-8')).hexdigest()[:6]}"
            staging_dir = (job_mgr.jobs_dir / "_remix_staging" / staging_id).resolve()
            staging_dir.mkdir(parents=True, exist_ok=True)
            src_path = fin_p
        else:
            if source_video is None:
                raise HTTPException(status_code=400, detail="请先上传源视频或选择已有成片")
            raw = await source_video.read(max_bytes + 1)
            if not raw:
                raise HTTPException(status_code=400, detail="上传的源视频为空")
            if len(raw) > max_bytes:
                raise HTTPException(status_code=413, detail="上传视频超出大小限制")
            staging_id = f"rmx_{time.strftime('%Y%m%d_%H%M%S')}_{hashlib.sha1(raw[:4096]).hexdigest()[:6]}"
            staging_dir = (job_mgr.jobs_dir / "_remix_staging" / staging_id).resolve()
            staging_dir.mkdir(parents=True, exist_ok=True)
            src_name = sanitize_filename(source_video.filename or "source.mp4", fallback="source.mp4")
            src_path = staging_dir / src_name
            src_path.write_bytes(raw)
        try:
            res = await asyncio.to_thread(
                extract_bridge_keyframes,
                src_path,
                staging_dir,
                count=max(2, min(5, int(count or 3))),
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"提取关键帧失败: {exc}") from exc
        frames_out = [
            {
                "index": f["index"],
                "filename": f["filename"],
                "timestamp": f["timestamp"],
                "url": f"/api/remix/staging/{staging_id}/{f['filename']}",
            }
            for f in res.get("frames", [])
        ]
        return {
            "ok": True,
            "staging_id": staging_id,
            "duration_sec": res.get("duration_sec", 0.0),
            "width": res.get("width", 0),
            "height": res.get("height", 0),
            "frames": frames_out,
        }

    @api.get("/api/remix/staging/{staging_id}/{filename}")
    def api_serve_remix_staging(staging_id: str, filename: str, download: bool = Query(default=False)):
        base_dir = (job_mgr.jobs_dir / "_remix_staging" / sanitize_filename(staging_id, fallback="invalid")).resolve()
        root_dir = (job_mgr.jobs_dir / "_remix_staging").resolve()
        target = (base_dir / sanitize_filename(filename, fallback="invalid")).resolve()
        if not target.is_relative_to(root_dir) or not target.is_file():
            raise HTTPException(status_code=404, detail="关键帧文件不存在")
        media_type, _ = mimetypes.guess_type(str(target))
        if download:
            return FileResponse(str(target), media_type=media_type or "image/png", filename=target.name)
        return FileResponse(str(target), media_type=media_type or "image/png")

    @api.post("/api/system/open-url")
    def api_open_url(payload: Dict[str, Any]):
        url = str((payload or {}).get("url") or "").strip()
        allowed_prefixes = (
            "https://console.developers.google.com/",
            "https://console.cloud.google.com/",
        )
        if not any(url.startswith(p) for p in allowed_prefixes):
            raise HTTPException(status_code=403, detail="仅允许打开 Google Cloud 官方条款与 API 启用页面")
        webbrowser.open(url, new=2)
        return {"ok": True, "url": url}

    @api.get("/api/jobs")
    def api_list_jobs(limit: int = Query(default=25, ge=1, le=100)):
        return {"ok": True, "jobs": job_mgr.list_jobs(limit=limit)}

    @api.post("/api/jobs/cleanup")
    def api_cleanup_jobs(payload: Optional[Dict[str, Any]] = None):
        body = payload if isinstance(payload, dict) else {}
        scope = str(body.get("scope") or "failed_and_aux").strip().lower()
        try:
            res = job_mgr.cleanup_jobs(scope=scope)
            return {"ok": True, **res}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.get("/api/jobs/{job_id}")
    def api_get_job(job_id: str):
        job = job_mgr.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="任务不存在")
        return {"ok": True, "job": job}

    @api.post("/api/jobs")
    async def api_create_job(
        mode: str = Form(default="free"),
        compute_mode: str = Form(default=""),
        accounts_json: str = Form(...),
        account_tiers_json: str = Form(default="{}"),
        gpu: str = Form(default="T4"),
        high_mem: bool = Form(default=False),
        duration_sec: int = Form(default=15),
        pacing_mode: str = Form(default="narrative"),
        audition_mode: str = Form(default="video_5s"),
        audition_candidates: int = Form(default=4),
        use_storyboard: bool = Form(default=False),
        preset_key: str = Form(default="balanced"),
        scene_lock: str = Form(...),
        acts_json: str = Form(...),
        act_envs_json: str = Form(default="[]"),
        soundscape: str = Form(default=""),
        seed: int = Form(default=2028),
        title: str = Form(default=""),
        skip_audition: bool = Form(default=False),
        wait_policy: str = Form(default="balanced_15m"),
        audition_preset: str = Form(default="balanced"),
        auto_preview: bool = Form(default=True),
        drive_cache: bool = Form(default=True),
        drive_cache_account: str = Form(default="auto"),
        drive_check_updates: bool = Form(default=True),
        force_interrupt: bool = Form(default=False),
        allow_parallel: bool = Form(default=False),
        goal_mode: bool = Form(default=False),
        goal_auto_anchor: bool = Form(default=True),
        goal_max_hours: float = Form(default=6.0),
        goal_min_ccu_guard: float = Form(default=15.0),
        reuse_warm_job_id: str = Form(default=""),
        job_type: str = Form(default="standard"),
        remix_staging_id: str = Form(default=""),
        multi_ref_mode: str = Form(default="chain"),
        multi_ref_aspect: str = Form(default="auto"),
        first_block_cache_threshold: Optional[str] = Form(default=None),
        h3_reference_compression: Optional[str] = Form(default=None),
        use_32b_te: Optional[str] = Form(default=None),
        lock_single_model: Optional[str] = Form(default=None),
        ref_image: Optional[UploadFile] = File(default=None),
        ref_images: Optional[List[UploadFile]] = File(default=None),
        bgm_audio: Optional[UploadFile] = File(default=None),
        remix_frame_1: Optional[UploadFile] = File(default=None),
        remix_frame_2: Optional[UploadFile] = File(default=None),
        remix_frame_3: Optional[UploadFile] = File(default=None),
    ):
        try:
            accounts = json.loads(accounts_json)
            if not isinstance(accounts, list):
                raise ValueError("accounts_json must be a JSON array")
            acts = json.loads(acts_json)
            if not isinstance(acts, list):
                raise ValueError("acts_json must be a JSON array")
            act_envs = json.loads(act_envs_json) if (act_envs_json or "").strip() else []
            if not isinstance(act_envs, list):
                raise ValueError("act_envs_json must be a JSON array")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"表单参数格式错误: {exc}") from exc

        try:
            tiers = json.loads(account_tiers_json) if account_tiers_json else {}
            if not isinstance(tiers, dict):
                tiers = {}
        except Exception:
            tiers = {}

        max_bytes = int(cfg.get("max_upload_mb", 200)) * 1024 * 1024
        ref_tuple = None
        total_bytes = 0
        if ref_image is not None and ref_image.filename:
            data = await ref_image.read(max_bytes + 1)
            total_bytes += len(data)
            if total_bytes > max_bytes:
                raise HTTPException(status_code=413, detail="上传文件超出大小限制")
            if data:
                ref_tuple = (ref_image.filename, data)

        multi_ref_tuples: List[tuple] = []
        for mr in (ref_images or [])[:24]:
            if mr is not None and mr.filename:
                data = await mr.read(max_bytes + 1)
                total_bytes += len(data)
                if total_bytes > max_bytes:
                    raise HTTPException(status_code=413, detail="上传文件总大小超出限制")
                if data:
                    multi_ref_tuples.append((mr.filename, data))

        bgm_tuple = None
        if bgm_audio is not None and bgm_audio.filename:
            data = await bgm_audio.read(max_bytes + 1)
            total_bytes += len(data)
            if total_bytes > max_bytes:
                raise HTTPException(status_code=413, detail="上传文件超出大小限制")
            if data:
                bgm_tuple = (bgm_audio.filename, data)

        remix_tuples: List[Optional[tuple]] = []
        for rf in (remix_frame_1, remix_frame_2, remix_frame_3):
            if rf is not None and rf.filename:
                data = await rf.read(max_bytes + 1)
                total_bytes += len(data)
                if total_bytes > max_bytes:
                    raise HTTPException(status_code=413, detail="上传文件超出大小限制")
                remix_tuples.append((rf.filename, data) if data else None)
            else:
                remix_tuples.append(None)

        def _parse_opt_float(raw: Optional[str], field_name: str) -> Optional[float]:
            s = str(raw or "").strip().lower()
            if not s or s in {"auto", "none", "null"}:
                return None
            try:
                return float(s)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=f"{field_name} 必须是合法数字") from exc

        def _parse_opt_bool(raw: Optional[str]) -> Optional[bool]:
            s = str(raw or "").strip().lower()
            if not s or s in {"auto", "none", "null"}:
                return None
            if s in {"true", "1", "yes", "on"}:
                return True
            if s in {"false", "0", "no", "off"}:
                return False
            return None

        def _parse_opt_ref_comp(raw: Optional[str]) -> Optional[str]:
            s = str(raw or "").strip().lower()
            if not s or s in {"auto", "none", "null"}:
                return None
            if s not in {"off", "on", "strong"}:
                raise HTTPException(status_code=400, detail="h3_reference_compression 仅支持 off / on / strong")
            return s

        fbc_opt = _parse_opt_float(first_block_cache_threshold, "first_block_cache_threshold")
        ref_comp_opt = _parse_opt_ref_comp(h3_reference_compression)
        use_32b_te_opt = _parse_opt_bool(use_32b_te)
        lock_single_opt = _parse_opt_bool(lock_single_model)

        try:
            job = await asyncio.to_thread(
                job_mgr.create_and_start_job,
                mode=mode,
                compute_mode=(compute_mode.strip() or None),
                accounts=accounts,
                account_tiers={str(k): str(v) for k, v in tiers.items()},
                gpu=gpu,
                high_mem=bool(high_mem),
                duration_sec=int(duration_sec),
                pacing_mode=pacing_mode,
                audition_mode=audition_mode,
                audition_candidates=int(audition_candidates or 4),
                use_storyboard=bool(use_storyboard),
                preset_key=preset_key,
                scene_lock=scene_lock,
                acts=acts,
                act_envs=act_envs,
                soundscape=soundscape,
                seed=int(seed),
                title=title,
                skip_audition=bool(skip_audition),
                wait_policy=wait_policy,
                audition_preset=audition_preset,
                auto_preview=bool(auto_preview),
                drive_cache=bool(drive_cache),
                drive_cache_account=drive_cache_account,
                drive_check_updates=bool(drive_check_updates),
                force_interrupt=bool(force_interrupt),
                allow_parallel=bool(allow_parallel),
                goal_mode=bool(goal_mode),
                goal_auto_anchor=bool(goal_auto_anchor),
                goal_max_hours=float(goal_max_hours),
                goal_min_ccu_guard=float(goal_min_ccu_guard),
                user_ref=ref_tuple,
                user_refs=multi_ref_tuples or None,
                multi_ref_mode=multi_ref_mode,
                multi_ref_aspect=multi_ref_aspect,
                user_bgm=bgm_tuple,
                reuse_warm_job_id=reuse_warm_job_id,
                job_type=job_type,
                remix_staging_id=remix_staging_id,
                remix_frames=remix_tuples if job_type.strip().lower() == "remix" else None,
                first_block_cache_threshold=fbc_opt,
                h3_reference_compression=ref_comp_opt,
                use_32b_te=use_32b_te_opt,
                lock_single_model=lock_single_opt,
            )
            _persist_drive_prefs(
                enabled=bool(drive_cache),
                account=str(drive_cache_account or "auto"),
                check_updates=bool(drive_check_updates),
            )
            return {"ok": True, "job": job}
        except AccountConflictError as exc:
            confs = exc.conflicts or []
            has_overlap = any(c.get("account_overlap", True) for c in confs)
            has_local_overlap = any(c.get("account_overlap", True) and c.get("kind") == "local_job" for c in confs)
            has_remote_overlap = any(c.get("account_overlap", True) and c.get("kind") == "remote_runtime" for c in confs)
            return JSONResponse(
                status_code=409,
                content={
                    "ok": False,
                    "code": "ACCOUNT_BUSY",
                    "detail": str(exc),
                    "conflicts": confs,
                    "has_account_overlap": has_overlap,
                    "can_parallel_after_remote_stop": (not has_local_overlap) and has_remote_overlap,
                },
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/api/jobs/{job_id}/handoff-pro")
    def api_handoff_job_to_pro(job_id: str, payload: Optional[Dict[str, Any]] = None):
        body = payload if isinstance(payload, dict) else {}
        target_gpu = str(body.get("target_gpu") or "l4")
        preset_key_val = str(body["preset_key"]).strip() if body.get("preset_key") else None
        reuse_anchor_id = str(body["reuse_anchor_job_id"]).strip() if body.get("reuse_anchor_job_id") else None
        auto_start_val = bool(body.get("auto_start", True))
        try:
            res = job_mgr.handoff_job_to_pro(
                source_job_id=job_id,
                target_gpu=target_gpu,
                preset_key=preset_key_val,
                reuse_anchor_job_id=reuse_anchor_id,
                auto_start=auto_start_val,
            )
            return {
                "ok": True,
                "job_id": res["job_id"],
                "source_job_id": res["source_job_id"],
                "reused_anchor": res["reused_anchor"],
                "auto_started": res["auto_started"],
                "job": res["job"],
            }
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except AccountConflictError as exc:
            confs = exc.conflicts or []
            has_overlap = any(c.get("account_overlap", True) for c in confs)
            has_local_overlap = any(c.get("account_overlap", True) and c.get("kind") == "local_job" for c in confs)
            has_remote_overlap = any(c.get("account_overlap", True) and c.get("kind") == "remote_runtime" for c in confs)
            return JSONResponse(
                status_code=409,
                content={
                    "ok": False,
                    "code": "ACCOUNT_BUSY",
                    "detail": str(exc),
                    "conflicts": confs,
                    "has_account_overlap": has_overlap,
                    "can_parallel_after_remote_stop": (not has_local_overlap) and has_remote_overlap,
                },
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/api/jobs/{job_id}/continue")
    def api_continue_job(job_id: str, payload: Optional[Dict[str, Any]] = None):
        body = payload if isinstance(payload, dict) else {}
        choice = str(body.get("anchor_choice") or "cand_2")
        gen_sb = bool(body.get("generate_storyboard", False))
        try:
            job = job_mgr.continue_production(job_id, anchor_choice=choice, generate_storyboard=gen_sb)
            return {"ok": True, "job": job}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/api/jobs/{job_id}/storyboard/{kf_index}/regenerate")
    def api_regen_storyboard_kf(job_id: str, kf_index: int, payload: Optional[Dict[str, Any]] = None):
        body = payload if isinstance(payload, dict) else {}
        try:
            job = job_mgr.regenerate_storyboard_keyframe(
                job_id,
                kf_index,
                prompt=str(body.get("prompt") or ""),
                seed=int(body["seed"]) if body.get("seed") is not None else None,
            )
            return {"ok": True, "job": job}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/api/jobs/{job_id}/storyboard/{kf_index}/upload")
    async def api_upload_storyboard_kf(job_id: str, kf_index: int, image: UploadFile = File(...)):
        max_bytes = 20 * 1024 * 1024
        raw = await image.read(max_bytes + 1)
        if not raw:
            raise HTTPException(status_code=400, detail="上传图片为空")
        if len(raw) > max_bytes:
            raise HTTPException(status_code=413, detail="分镜图片不能超过 20 MB")
        try:
            job = await asyncio.to_thread(
                job_mgr.upload_storyboard_keyframe,
                job_id,
                kf_index,
                image.filename or "kf.png",
                raw,
            )
            return {"ok": True, "job": job}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/api/jobs/{job_id}/storyboard/confirm")
    def api_confirm_storyboard(job_id: str):
        try:
            job = job_mgr.confirm_storyboard_and_produce(job_id)
            return {"ok": True, "job": job}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/api/jobs/{job_id}/cancel")
    def api_cancel_job(job_id: str):
        return {"ok": job_mgr.cancel_job(job_id)}

    @api.post("/api/jobs/{job_id}/goal-stop")
    def api_goal_stop_job(job_id: str):
        return {"ok": job_mgr.cancel_job(job_id)}

    @api.post("/api/jobs/{job_id}/dismiss-auto-resume")
    def api_dismiss_auto_resume(job_id: str):
        return {"ok": job_mgr.dismiss_auto_resume(job_id)}

    @api.post("/api/jobs/{job_id}/retry-now")
    def api_retry_now_job(job_id: str, payload: Optional[Dict[str, Any]] = None):
        body = payload if isinstance(payload, dict) else {}
        force_412 = bool(body.get("force_interrupt_412", False))
        res = job_mgr.trigger_retry_now(job_id, force_interrupt_412=force_412)
        if not res.get("ok"):
            raise HTTPException(status_code=404, detail="任务不存在")
        return res

    @api.post("/api/jobs/{job_id}/preview-now")
    def api_preview_now_job(job_id: str):
        return job_mgr.fetch_live_preview_now(job_id)

    @api.post("/api/jobs/{job_id}/preview-mode")
    def api_preview_mode_job(job_id: str, payload: Optional[Dict[str, Any]] = None):
        body = payload if isinstance(payload, dict) else {}
        enabled = bool(body.get("auto_preview", True))
        if not job_mgr.set_auto_preview(job_id, enabled):
            raise HTTPException(status_code=404, detail="任务不存在")
        return {"ok": True, "auto_preview": enabled}

    @api.post("/api/jobs/{job_id}/resume")
    def api_resume_job(job_id: str, payload: Optional[Dict[str, Any]] = None):
        body = payload if isinstance(payload, dict) else {}
        accounts = body.get("accounts")
        tiers = body.get("account_tiers")
        try:
            job = job_mgr.resume_job(
                job_id,
                accounts=accounts if isinstance(accounts, list) else None,
                account_tiers=tiers if isinstance(tiers, dict) else None,
                drive_cache=bool(body["drive_cache"]) if "drive_cache" in body else None,
                drive_cache_account=str(body["drive_cache_account"]) if "drive_cache_account" in body else None,
                drive_check_updates=bool(body["drive_check_updates"]) if "drive_check_updates" in body else None,
                wait_policy=str(body["wait_policy"]) if "wait_policy" in body else None,
                force_interrupt=bool(body.get("force_interrupt", False)),
                allow_parallel=bool(body.get("allow_parallel", False)),
                goal_mode=bool(body["goal_mode"]) if "goal_mode" in body else None,
                goal_auto_anchor=bool(body["goal_auto_anchor"]) if "goal_auto_anchor" in body else None,
                goal_max_hours=float(body["goal_max_hours"]) if "goal_max_hours" in body else None,
                goal_min_ccu_guard=float(body["goal_min_ccu_guard"]) if "goal_min_ccu_guard" in body else None,
            )
            _persist_drive_prefs(
                enabled=bool(body["drive_cache"]) if "drive_cache" in body else None,
                account=str(body["drive_cache_account"]) if ("drive_cache_account" in body and str(body["drive_cache_account"]).strip() != "auto") else None,
                check_updates=bool(body["drive_check_updates"]) if "drive_check_updates" in body else None,
            )
            return {"ok": True, "job": job}
        except AccountConflictError as exc:
            confs = exc.conflicts or []
            has_overlap = any(c.get("account_overlap", True) for c in confs)
            has_local_overlap = any(c.get("account_overlap", True) and c.get("kind") == "local_job" for c in confs)
            has_remote_overlap = any(c.get("account_overlap", True) and c.get("kind") == "remote_runtime" for c in confs)
            return JSONResponse(
                status_code=409,
                content={
                    "ok": False,
                    "code": "ACCOUNT_BUSY",
                    "detail": str(exc),
                    "conflicts": confs,
                    "has_account_overlap": has_overlap,
                    "can_parallel_after_remote_stop": (not has_local_overlap) and has_remote_overlap,
                },
            )
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/api/jobs/{job_id}/release")
    def api_release_job_runtime(job_id: str):
        try:
            return job_mgr.release_job_runtime(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @api.get("/api/jobs/{job_id}/files/{kind}/{filename}")
    def api_serve_job_file(job_id: str, kind: str, filename: str, download: bool = Query(default=False)):
        target = job_mgr.resolve_job_file(job_id, kind, filename)
        if target is None:
            raise HTTPException(status_code=404, detail="文件不存在")
        media_type, _ = mimetypes.guess_type(str(target))
        headers = {"Cache-Control": "no-store, max-age=0"} if kind in ("live", "storyboard") else None
        if download:
            return FileResponse(str(target), media_type=media_type or "application/octet-stream", filename=target.name, headers=headers)
        return FileResponse(str(target), media_type=media_type or "application/octet-stream", headers=headers)

    @api.post("/api/system/open-folder")
    def api_open_folder(payload: Dict[str, Any]):
        raw_path = str(payload.get("path") or "").strip()
        target = job_mgr.jobs_dir if not raw_path else Path(raw_path).resolve()
        if not target.is_relative_to(job_mgr.jobs_dir):
            raise HTTPException(status_code=403, detail="仅允许打开本工具输出目录")
        if not target.exists():
            raise HTTPException(status_code=404, detail=f"路径不存在: {target}")
        if os.name == "nt":
            if target.is_file():
                subprocess.Popen(["explorer.exe", "/select,", str(target)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                subprocess.Popen(["explorer.exe", str(target)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return {"ok": True, "path": str(target)}
        return {"ok": False, "unsupported": True, "message": "当前运行在 Linux 容器/局域网模式，请在任务卡片直接下载成片。"}

    @api.post("/api/system/open-gui")
    def api_open_gui():
        threading.Thread(target=launch_edge_app, args=(RUNTIME_STATE["url"],), daemon=True).start()
        return {"ok": True, "url": RUNTIME_STATE["url"]}

    @api.post("/api/system/shutdown")
    def api_shutdown(request: Request):
        if not _is_loopback_request(request):
            raise HTTPException(status_code=403, detail="出于安全保护，局域网远程访问禁止关闭服务，请在本机或容器宿主机操作。")
        RUNTIME_STATE["stop_event"].set()
        job_mgr.shutdown()
        if hasattr(adapter, "close"):
            with contextlib.suppress(Exception):
                adapter.close()
        cleanup_runtime_files()
        threading.Thread(target=lambda: (time.sleep(0.35), os._exit(0)), daemon=True).start()
        return {"ok": True}

    return api


# ----------------- WINDOWS DESKTOP SHELL (EDGE --APP, MUTEX, TRAY) -----------------


def _local_urlopen(url_or_req: Any, timeout: float = 2.0):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return opener.open(url_or_req, timeout=timeout)


def _force_window_foreground(hwnd: int) -> None:
    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32
    if user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, 9)
    else:
        user32.ShowWindow(hwnd, 5)
    fg_hwnd = user32.GetForegroundWindow()
    cur_tid = kernel32.GetCurrentThreadId()
    fg_tid = user32.GetWindowThreadProcessId(fg_hwnd, None) if fg_hwnd else 0
    attached = bool(fg_tid and fg_tid != cur_tid and user32.AttachThreadInput(cur_tid, fg_tid, True))
    try:
        user32.AllowSetForegroundWindow(0xFFFFFFFF)
        user32.BringWindowToTop(hwnd)
        user32.SetWindowPos(hwnd, -1, 0, 0, 0, 0, 0x0043)
        user32.SetWindowPos(hwnd, -2, 0, 0, 0, 0, 0x0043)
        user32.SetForegroundWindow(hwnd)
        with contextlib.suppress(Exception):
            user32.SwitchToThisWindow(hwnd, True)
    finally:
        if attached:
            user32.AttachThreadInput(cur_tid, fg_tid, False)


def focus_existing_gui_window() -> bool:
    if os.name != "nt":
        return False
    try:
        import ctypes.wintypes as wt

        user32 = ctypes.windll.user32
        dwmapi = getattr(ctypes.windll, "dwmapi", None)
        found: List[tuple] = []
        EnumWindowsProc = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)

        def callback(hwnd, _lparam):
            if user32.IsWindowVisible(hwnd):
                length = user32.GetWindowTextLengthW(hwnd)
                if length > 0:
                    buf = ctypes.create_unicode_buffer(length + 1)
                    user32.GetWindowTextW(hwnd, buf, length + 1)
                    title = buf.value
                    if title.startswith(APP_TITLE):
                        if dwmapi is not None:
                            cloaked = ctypes.c_int(0)
                            if dwmapi.DwmGetWindowAttribute(hwnd, 14, ctypes.byref(cloaked), ctypes.sizeof(cloaked)) == 0:
                                if cloaked.value != 0:
                                    return True
                        if not user32.IsIconic(hwnd):
                            rect = wt.RECT()
                            user32.GetWindowRect(hwnd, ctypes.byref(rect))
                            if (rect.right - rect.left) < 200 or (rect.bottom - rect.top) < 150:
                                return True
                        found.append((hwnd, title))
                        return False
            return True

        user32.EnumWindows(EnumWindowsProc(callback), 0)
        if found:
            _force_window_foreground(found[0][0])
            return True
    except Exception:
        pass
    return False


def _find_chromium_browsers() -> List[tuple]:
    candidates = [
        ("edge", r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", str(DATA_DIR / "edge-profile")),
        ("edge", r"C:\Program Files\Microsoft\Edge\Application\msedge.exe", str(DATA_DIR / "edge-profile")),
        ("edge", os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\Edge\Application\msedge.exe"), str(DATA_DIR / "edge-profile")),
        ("chrome", r"C:\Program Files\Google\Chrome\Application\chrome.exe", str(DATA_DIR / "chrome-profile")),
        ("chrome", r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe", str(DATA_DIR / "chrome-profile")),
        ("chrome", os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"), str(DATA_DIR / "chrome-profile")),
    ]
    found, seen = [], set()
    for name, exe_path, profile_dir in candidates:
        if name not in seen and exe_path and os.path.isfile(exe_path):
            found.append((name, exe_path, profile_dir))
            seen.add(name)
    return found


def launch_edge_app(url: str) -> bool:
    if focus_existing_gui_window():
        return True
    for name, exe_path, profile_dir in _find_chromium_browsers():
        try:
            os.makedirs(profile_dir, exist_ok=True)
            cmd = [
                exe_path,
                f"--app={url}",
                f"--user-data-dir={profile_dir}",
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-extensions",
                "--disable-background-mode",
                "--new-window",
                "--window-size=1380,900",
            ]
            startupinfo = None
            if os.name == "nt":
                with contextlib.suppress(Exception):
                    ctypes.windll.user32.AllowSetForegroundWindow(0xFFFFFFFF)
                startupinfo = subprocess.STARTUPINFO()
                startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
                startupinfo.wShowWindow = 1
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                startupinfo=startupinfo,
                close_fds=True,
            )
            time.sleep(0.8)
            if proc.poll() in (None, 0):
                for _ in range(8):
                    time.sleep(0.25)
                    if focus_existing_gui_window():
                        break
                log_line(f"已通过 {name} 拉起桌面应用窗口: {url}")
                return True
        except Exception as exc:
            log_line(f"拉起 {name} 失败: {exc}")
    with contextlib.suppress(Exception):
        webbrowser.open(url)
        return True
    return False


def acquire_single_instance_mutex() -> bool:
    if os.name != "nt":
        return True
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.CreateMutexW(None, False, MUTEX_NAME)
    RUNTIME_STATE["mutex_handle"] = handle
    return kernel32.GetLastError() != 183


def wake_existing_instance() -> None:
    if os.name == "nt":
        with contextlib.suppress(Exception):
            ctypes.windll.user32.AllowSetForegroundWindow(0xFFFFFFFF)
    if focus_existing_gui_window():
        return
    if ACTIVE_PORT_FILE.is_file():
        port_s = ACTIVE_PORT_FILE.read_text(encoding="utf-8-sig").strip()
        if port_s.isdigit():
            url = f"http://127.0.0.1:{port_s}"
            with contextlib.suppress(Exception):
                with _local_urlopen(f"{url}/api/health", timeout=2.5) as resp:
                    if resp.status == 200:
                        launch_edge_app(url)
                        return


def find_available_port(start_port: int = 18775, max_tries: int = 25) -> int:
    for offset in range(max_tries):
        port = start_port + offset
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            else:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError(f"Unable to bind any port in range {start_port}..{start_port + max_tries - 1}")


def wait_for_server_ready(port: int, timeout_sec: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout_sec
    url = f"http://127.0.0.1:{port}/api/health"
    while time.monotonic() < deadline:
        with contextlib.suppress(Exception):
            with _local_urlopen(url, timeout=1.5) as resp:
                if resp.status == 200 and json.loads(resp.read().decode("utf-8")).get("app") == APP_ID:
                    return True
        time.sleep(0.25)
    return False


def cleanup_runtime_files() -> None:
    for p in (PID_FILE, ACTIVE_PORT_FILE):
        with contextlib.suppress(OSError):
            if p.is_file():
                p.unlink()


def _build_tray_icon_image() -> Any:
    from PIL import Image, ImageDraw

    ico_cand = BASE_DIR / "assets" / "colab-minimax-h3-studio.ico"
    if ico_cand.is_file():
        with contextlib.suppress(Exception):
            with Image.open(ico_cand) as im:
                return im.convert("RGBA").resize((64, 64))
    img = Image.new("RGBA", (64, 64), (15, 23, 42, 255))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle((6, 6, 58, 58), radius=14, fill=(37, 99, 235, 255))
    draw.polygon([(22, 18), (48, 32), (22, 46)], fill=(255, 255, 255, 255))
    return img


def _job_needs_gpu_release(job: Any) -> bool:
    if not isinstance(job, dict) or not str(job.get("job_id") or "").strip():
        return False
    wl = job.get("warm_lease") if isinstance(job.get("warm_lease"), dict) else {}
    return bool(
        job.get("active_runtime")
        or wl.get("active")
        or job.get("touched_pro_sessions")
    )


def run_tray_main_loop(
    url: str,
    stop_event: threading.Event,
    job_mgr: H3JobManager,
    adapter: Optional[ColabBridgeAdapter] = None,
) -> None:
    try:
        import pystray

        img = _build_tray_icon_image()

        def on_open(_icon, _item):
            threading.Thread(target=launch_edge_app, args=(url,), daemon=True).start()

        def on_open_jobs(_icon, _item):
            if os.name == "nt":
                subprocess.Popen(["explorer.exe", str(job_mgr.jobs_dir)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        def on_release_gpu(_icon, _item):
            def _release_bg():
                released = 0
                jobs_snapshot: List[Dict[str, Any]] = []
                with contextlib.suppress(Exception):
                    jobs_snapshot = list(job_mgr.list_jobs() or [])
                for j in jobs_snapshot:
                    if _job_needs_gpu_release(j):
                        jid = str(j.get("job_id") or "")
                        with contextlib.suppress(Exception):
                            job_mgr.release_job_runtime(jid)
                            released += 1
                log_line(f"托盘一键释放云端 GPU 完成（释放 {released} 个活跃/预登记/热机会话）。")

            threading.Thread(target=_release_bg, daemon=True).start()

        def on_exit(icon, _item):
            stop_event.set()
            with contextlib.suppress(Exception):
                icon.stop()

            def _shutdown_bg():
                with contextlib.suppress(Exception):
                    job_mgr.shutdown()
                if adapter is not None and hasattr(adapter, "close"):
                    with contextlib.suppress(Exception):
                        adapter.close()
                cleanup_runtime_files()

            th = threading.Thread(target=_shutdown_bg, daemon=True)
            th.start()

            def _force_exit_after_wait():
                th.join(timeout=8.0)
                os._exit(0)

            threading.Thread(target=_force_exit_after_wait, daemon=True).start()

        menu = pystray.Menu(
            pystray.MenuItem("打开 Colab MiniMax-H3 Studio", on_open, default=True),
            pystray.MenuItem("打开成片目录", on_open_jobs),
            pystray.MenuItem("释放云端 GPU（止费）", on_release_gpu),
            pystray.MenuItem("退出程序（释放算力）", on_exit),
        )
        icon = pystray.Icon("ColabMiniMaxH3Studio", img, f"{APP_TITLE} (云端连贯视频客户端)", menu)

        def _watch():
            stop_event.wait()
            with contextlib.suppress(Exception):
                icon.stop()

        threading.Thread(target=_watch, daemon=True).start()
        icon.run()
    except Exception as exc:
        log_line(f"系统托盘不可用 ({exc})，转入后台常驻。")
        while not stop_event.is_set():
            time.sleep(0.5)


def main(argv: Optional[List[str]] = None) -> int:
    ensure_valid_stdio()
    _install_crash_hook()
    parser = argparse.ArgumentParser(description=APP_TITLE)
    parser.add_argument("--port", type=int, default=0, help="Override listen port")
    parser.add_argument("--no-browser", action="store_true", help="Run server without opening desktop GUI window")
    parser.add_argument("--no-tray", action="store_true", help="Disable system tray loop")
    args = parser.parse_args(argv)

    owns_pid_files = not args.no_browser
    if owns_pid_files and not acquire_single_instance_mutex():
        wake_existing_instance()
        return 0

    cfg = load_config()
    preferred_port = args.port if args.port > 0 else int(cfg.get("port", 18775))
    port = find_available_port(preferred_port)
    app_url = f"http://127.0.0.1:{port}"
    RUNTIME_STATE["port"] = port
    RUNTIME_STATE["url"] = app_url
    stop_event = RUNTIME_STATE["stop_event"]

    if owns_pid_files:
        PID_FILE.write_text(str(os.getpid()), encoding="utf-8")
        ACTIVE_PORT_FILE.write_text(str(port), encoding="utf-8")

    app = create_app(config_override=cfg, config_file=CONFIG_FILE)
    log_line(f"{APP_TITLE} 启动 (PID={os.getpid()}, URL={app_url})")

    def _run_uvicorn():
        uv_cfg = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", log_config=None)
        uvicorn.Server(uv_cfg).run()

    threading.Thread(target=_run_uvicorn, daemon=True).start()

    if not args.no_browser:
        def _open_when_ready():
            wait_for_server_ready(port, timeout_sec=10.0)
            launch_edge_app(app_url)

        threading.Thread(target=_open_when_ready, daemon=True).start()

    try:
        if args.no_tray:
            while not stop_event.is_set():
                time.sleep(0.4)
        else:
            run_tray_main_loop(app_url, stop_event, app.state.job_mgr, adapter=app.state.adapter)
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        app.state.job_mgr.shutdown()
        if hasattr(app.state, "adapter") and hasattr(app.state.adapter, "close"):
            with contextlib.suppress(Exception):
                app.state.adapter.close()
        if owns_pid_files:
            cleanup_runtime_files()
        log_line(f"{APP_TITLE} 已优雅退出")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
