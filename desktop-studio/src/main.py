#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Colab MiniMax-H3 Studio — Standalone Windows Desktop GUI for Multi-Account Coherent Video Generation.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import hashlib
import json
import mimetypes
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from concurrent.futures import ThreadPoolExecutor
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

if sys.stdout is None or sys.stderr is None:
    _null_fp = open(os.devnull, "w", encoding="utf-8")
    if sys.stdout is None:
        sys.stdout = _null_fp
    if sys.stderr is None:
        sys.stderr = _null_fp

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

try:
    from .bridge_adapter import BridgeAdapterError, ColabBridgeAdapter
    from .job_manager import AccountConflictError, H3JobManager, VALID_PRO_GPUS, WAIT_POLICY_MAP, atomic_write_json, safe_read_json, sanitize_filename
    from .remote_worker import DIRECTOR_MODELS, DURATION_MAP, PACING_MODES, PRESET_MAP, TEMPLATES
    from .video_media import extract_bridge_keyframes, find_ffmpeg_binaries
except (ImportError, ValueError):
    from bridge_adapter import BridgeAdapterError, ColabBridgeAdapter
    from job_manager import AccountConflictError, H3JobManager, VALID_PRO_GPUS, WAIT_POLICY_MAP, atomic_write_json, safe_read_json, sanitize_filename
    from remote_worker import DIRECTOR_MODELS, DURATION_MAP, PACING_MODES, PRESET_MAP, TEMPLATES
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
    for p in sorted(SRC_DIR.glob("*.py")):
        try:
            st = p.stat()
            h.update(f"{p.name}:{st.st_mtime_ns}:{st.st_size};".encode("utf-8"))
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


def log_line(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n"
    with contextlib.suppress(Exception):
        with open(LOGS_DIR / "app.log", "a", encoding="utf-8") as fh:
            fh.write(line)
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
    }
    loaded = safe_read_json(config_file or CONFIG_FILE)
    if isinstance(loaded, dict):
        defaults.update(loaded)
    if not isinstance(defaults.get("drive_quota_projects"), dict):
        defaults["drive_quota_projects"] = {}
    return defaults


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
    )
    persist_config = (config_override is None) or (config_file is not None)
    cfg_lock = threading.Lock()

    def _save_cfg_locked() -> None:
        if persist_config:
            with contextlib.suppress(Exception):
                atomic_write_json(active_config_file, cfg)

    def _on_quota_updated(new_map: Dict[str, str]) -> None:
        with cfg_lock:
            cfg["drive_quota_projects"] = dict(new_map)
            _save_cfg_locked()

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

    @api.get("/", response_class=HTMLResponse)
    def index_page():
        index_file = STATIC_DIR / "index.html"
        if not index_file.is_file():
            raise HTTPException(status_code=500, detail="Frontend index.html missing")
        return HTMLResponse(
            index_file.read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-store, max-age=0"},
        )

    @api.get("/api/health")
    def api_health():
        return {
            "ok": True,
            "app": APP_ID,
            "title": APP_TITLE,
            "api_version": API_VERSION,
            "build_id": STARTUP_BUILD_ID,
            "disk_build_id": _compute_disk_build_id(),
            "pid": os.getpid(),
            "port": RUNTIME_STATE["port"],
            "bridge": adapter.health_check(),
            "ffmpeg": find_ffmpeg_binaries(),
        }

    @api.get("/api/presets")
    def api_presets():
        return {
            "ok": True,
            "presets": PRESET_MAP,
            "durations": DURATION_MAP,
            "pacing_modes": PACING_MODES,
            "director_models": DIRECTOR_MODELS,
            "templates": TEMPLATES,
            "pro_gpus": list(VALID_PRO_GPUS),
            "wait_policies": WAIT_POLICY_MAP,
            "drive_preferences": _get_drive_prefs(),
        }

    @api.get("/api/config")
    def api_config():
        return {
            "ok": True,
            "presets": PRESET_MAP,
            "durations": DURATION_MAP,
            "pacing_modes": PACING_MODES,
            "director_models": DIRECTOR_MODELS,
            "templates": TEMPLATES,
            "pro_gpus": list(VALID_PRO_GPUS),
            "wait_policies": WAIT_POLICY_MAP,
            "drive_preferences": _get_drive_prefs(),
        }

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
                drive_cache=bool(body.get("drive_cache", prefs["drive_cache_enabled"])),
                drive_cache_account=str(body.get("drive_cache_account") or prefs["drive_cache_account"]),
                drive_check_updates=bool(body.get("drive_check_updates", prefs["drive_check_updates"])),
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
        raw_runtimes = rt_data.get("runtimes") if isinstance(rt_data, dict) else []

        rt_by_acc: Dict[str, List[Dict[str, Any]]] = {}
        for rt in (raw_runtimes or []):
            if isinstance(rt, dict):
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
            "default_account": acc_data.get("default_account") if isinstance(acc_data, dict) else None,
            "low_ccu_warnings": acc_data.get("low_ccu_warnings") if isinstance(acc_data, dict) else [],
            "accounts": enriched,
            "runtimes": raw_runtimes or [],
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
            res = adapter.prepare_drive_cache(
                account=target_acct,
                preferred_account=prefs["drive_cache_preferred"],
                cached_quota_projects=dict(cfg.get("drive_quota_projects") or {}),
                include_token=False,
                auto_enable=bool(auto_enable),
            )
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
        source_video: UploadFile = File(...),
        count: int = Form(default=3),
    ):
        max_bytes = int(cfg.get("max_upload_mb", 200)) * 1024 * 1024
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
            res = extract_bridge_keyframes(src_path, staging_dir, count=max(2, min(5, int(count or 3))))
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

    @api.get("/api/jobs/{job_id}")
    def api_get_job(job_id: str):
        job = job_mgr.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="任务不存在")
        return {"ok": True, "job": job}

    @api.post("/api/jobs")
    async def api_create_job(
        mode: str = Form(default="free"),
        accounts_json: str = Form(...),
        account_tiers_json: str = Form(default="{}"),
        gpu: str = Form(default="T4"),
        high_mem: bool = Form(default=False),
        duration_sec: int = Form(default=15),
        pacing_mode: str = Form(default="narrative"),
        audition_mode: str = Form(default="video_5s"),
        use_storyboard: bool = Form(default=False),
        preset_key: str = Form(default="balanced"),
        scene_lock: str = Form(...),
        acts_json: str = Form(...),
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
        ref_image: Optional[UploadFile] = File(default=None),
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

        try:
            job = job_mgr.create_and_start_job(
                mode=mode,
                accounts=accounts,
                account_tiers={str(k): str(v) for k, v in tiers.items()},
                gpu=gpu,
                high_mem=bool(high_mem),
                duration_sec=int(duration_sec),
                pacing_mode=pacing_mode,
                audition_mode=audition_mode,
                use_storyboard=bool(use_storyboard),
                preset_key=preset_key,
                scene_lock=scene_lock,
                acts=acts,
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
                user_bgm=bgm_tuple,
                reuse_warm_job_id=reuse_warm_job_id,
                job_type=job_type,
                remix_staging_id=remix_staging_id,
                remix_frames=remix_tuples if job_type.strip().lower() == "remix" else None,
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
            job = job_mgr.upload_storyboard_keyframe(job_id, kf_index, image.filename or "kf.png", raw)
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
        except ValueError as exc:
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

    @api.post("/api/system/open-gui")
    def api_open_gui():
        threading.Thread(target=launch_edge_app, args=(RUNTIME_STATE["url"],), daemon=True).start()
        return {"ok": True, "url": RUNTIME_STATE["url"]}

    @api.post("/api/system/shutdown")
    def api_shutdown():
        RUNTIME_STATE["stop_event"].set()
        job_mgr.shutdown()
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


def run_tray_main_loop(url: str, stop_event: threading.Event, job_mgr: H3JobManager) -> None:
    try:
        import pystray
        from PIL import Image, ImageDraw

        img = Image.new("RGBA", (64, 64), (15, 23, 42, 255))
        draw = ImageDraw.Draw(img)
        draw.rounded_rectangle((6, 6, 58, 58), radius=14, fill=(37, 99, 235, 255))
        draw.polygon([(22, 18), (48, 32), (22, 46)], fill=(255, 255, 255, 255))

        def on_open(_icon, _item):
            threading.Thread(target=launch_edge_app, args=(url,), daemon=True).start()

        def on_open_jobs(_icon, _item):
            if os.name == "nt":
                subprocess.Popen(["explorer.exe", str(job_mgr.jobs_dir)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        def on_exit(icon, _item):
            stop_event.set()
            job_mgr.shutdown()
            cleanup_runtime_files()
            icon.stop()
            os._exit(0)

        menu = pystray.Menu(
            pystray.MenuItem("打开 Colab MiniMax-H3 Studio", on_open, default=True),
            pystray.MenuItem("打开成片目录", on_open_jobs),
            pystray.MenuItem("退出程序", on_exit),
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
    parser = argparse.ArgumentParser(description=APP_TITLE)
    parser.add_argument("--port", type=int, default=0, help="Override listen port")
    parser.add_argument("--no-browser", action="store_true", help="Run server without opening desktop GUI window")
    parser.add_argument("--no-tray", action="store_true", help="Disable system tray loop")
    args = parser.parse_args(argv)

    if not args.no_browser and not acquire_single_instance_mutex():
        wake_existing_instance()
        return 0

    cfg = load_config()
    preferred_port = args.port if args.port > 0 else int(cfg.get("port", 18775))
    port = find_available_port(preferred_port)
    app_url = f"http://127.0.0.1:{port}"
    RUNTIME_STATE["port"] = port
    RUNTIME_STATE["url"] = app_url
    stop_event = RUNTIME_STATE["stop_event"]

    PID_FILE.write_text(str(os.getpid()), encoding="utf-8")
    ACTIVE_PORT_FILE.write_text(str(port), encoding="utf-8")

    app = create_app(cfg)
    log_line(f"{APP_TITLE} 启动 (PID={os.getpid()}, URL={app_url})")

    threading.Thread(
        target=lambda: uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning"),
        daemon=True,
    ).start()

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
            run_tray_main_loop(app_url, stop_event, app.state.job_mgr)
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        app.state.job_mgr.shutdown()
        cleanup_runtime_files()
        log_line(f"{APP_TITLE} 已优雅退出")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
