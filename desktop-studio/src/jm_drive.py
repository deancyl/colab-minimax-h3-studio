"""Multi-account MiniMax-H3 video job orchestrator: 5s audition, Free keepalive, Pro 3m auto-stop, Ref2VA failover & FFmpeg merge."""

from __future__ import annotations

import base64
import contextlib
import json
import os
import random
import re
import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from PIL import Image

try:
    from .bridge_adapter import BridgeAdapterError
    from .remote_worker import DIRECTOR_MODELS, DURATION_MAP, PACING_MODES, PRESET_MAP, TEMPLATES, guard_prompt_text, split_action_into_beats
    from .video_media import (
        convert_audio_to_wav32k,
        extract_best_tail_frame,
        extract_bridge_keyframes,
        extract_last_frame,
        extract_mid_reference_frame,
        extract_preview_frames,
        merge_acts_seamless,
        probe_media,
        select_best_anchor_frame,
        slice_audio_wav,
    )
except (ImportError, ValueError):
    from bridge_adapter import BridgeAdapterError
    from remote_worker import DIRECTOR_MODELS, DURATION_MAP, PACING_MODES, PRESET_MAP, TEMPLATES, guard_prompt_text, split_action_into_beats
    from video_media import (
        convert_audio_to_wav32k,
        extract_best_tail_frame,
        extract_bridge_keyframes,
        extract_last_frame,
        extract_mid_reference_frame,
        extract_preview_frames,
        merge_acts_seamless,
        probe_media,
        select_best_anchor_frame,
        slice_audio_wav,
    )
import sys

try:
    from .jm_common import (
        AUX_JOB_TYPES,
        AccountConflictError,
        VALID_PRO_GPUS,
        WAIT_POLICY_MAP,
        _GPU_READY_PROBE_CODE,
        _atomic_replace_with_retry,
        _build_micro_act_action,
        _classify_acquire_error,
        _is_failover_error,
        _is_non_retryable_remote_error,
        _probe_result_has_gpu,
        _summarize_acquire_error,
        atomic_write_json,
        safe_read_json,
        sanitize_filename,
        validate_mode_and_accounts,
    )
except ImportError:
    from jm_common import (
        AUX_JOB_TYPES,
        AccountConflictError,
        VALID_PRO_GPUS,
        WAIT_POLICY_MAP,
        _GPU_READY_PROBE_CODE,
        _atomic_replace_with_retry,
        _build_micro_act_action,
        _classify_acquire_error,
        _is_failover_error,
        _is_non_retryable_remote_error,
        _probe_result_has_gpu,
        _summarize_acquire_error,
        atomic_write_json,
        safe_read_json,
        sanitize_filename,
        validate_mode_and_accounts,
    )

class DriveCacheMixin:
    def set_drive_cache_preferred(self, account: str) -> None:
        clean = str(account or "").strip()
        if clean and clean != "auto":
            with self._lock:
                self._drive_cache_preferred = clean


    def _prepare_ephemeral_drive_auth(
        self,
        *,
        job_id: str,
        acct: str,
        sess: str,
        remote_auth_rel: str,
        cache_account: str,
        local_scratch_dir: Path,
        cancel_ev: threading.Event,
        step_tag: str = "",
    ) -> Tuple[str, str]:
        """Mint a fresh short-lived Drive access_token, upload ephemeral auth JSON, and delete local temp."""
        if not hasattr(self.adapter, "prepare_drive_cache"):
            return "", ""
        with self._lock:
            qp_snapshot = dict(self._drive_quota_projects)
            pref_snapshot = self._drive_cache_preferred
        try:
            ctx = self.adapter.prepare_drive_cache(
                account=cache_account or "auto",
                preferred_account=pref_snapshot,
                cached_quota_projects=qp_snapshot,
                include_token=True,
                auto_enable=True,
            )
        except Exception as exc:
            self._log(job_id, f"ℹ️ Google Drive 缓存初始化跳过（回退 HuggingFace）：{str(exc)[:100]}")
            return "", ""

        if isinstance(ctx, dict) and isinstance(ctx.get("quota_map_updates"), dict) and ctx["quota_map_updates"]:
            with self._lock:
                self._drive_quota_projects.update({str(k): str(v) for k, v in ctx["quota_map_updates"].items() if v})
                updated_map = dict(self._drive_quota_projects)
            if callable(self._on_quota_projects_updated):
                with contextlib.suppress(Exception):
                    self._on_quota_projects_updated(updated_map)

        if not isinstance(ctx, dict) or not ctx.get("enabled") or not ctx.get("access_token"):
            reason = str((ctx or {}).get("reason") or "无可用 Drive 缓存账号")
            self._log(job_id, f"ℹ️ Google Drive 模型缓存未启用（{reason[:120]}），本次走 HuggingFace 下载。")
            return "", ""

        drive_acct = str(ctx.get("account") or cache_account)
        allow_ckpt_cache = bool(ctx.get("allow_ckpt_cache", True))
        storage_tier = str(ctx.get("storage_tier") or ("full_cache" if allow_ckpt_cache else "checkpoint_only"))
        auth_payload = {
            "access_token": str(ctx["access_token"]),
            "quota_project_id": str(ctx.get("quota_project_id") or ""),
            "root_folder_id": str(ctx.get("root_folder_id") or ""),
            "ckpts_folder_id": str(ctx.get("ckpts_folder_id") or ""),
            "jobs_folder_id": str(ctx.get("jobs_folder_id") or ""),
            "allow_ckpt_cache": allow_ckpt_cache,
            "storage_tier": storage_tier,
            "storage_free_gb": float(ctx.get("storage_free_gb") or 0.0),
            "job_id": job_id,
            "step_tag": step_tag,
        }
        for opt_k in ("drive_api_base", "drive_upload_base"):
            if ctx.get(opt_k):
                auth_payload[opt_k] = str(ctx[opt_k])
        tmp_auth = local_scratch_dir / f".drive_auth_{uuid.uuid4().hex[:8]}.json"
        try:
            atomic_write_json(tmp_auth, auth_payload)
            self._call_with_transient_retry(
                job_id, acct, "注入临时 Drive 缓存令牌",
                lambda: self.adapter.upload_file(
                    account=acct,
                    session_name=sess,
                    local_path=str(tmp_auth),
                    remote_path=remote_auth_rel,
                ),
                cancel_ev,
                max_attempts=2,
            )
            free_gb = ctx.get("storage_free_gb")
            free_txt = f"（剩余 {free_gb} GB）" if free_gb else ""
            tier_txt = "模型缓存+分幕断点" if allow_ckpt_cache else "轻量断点模式（<60GB 禁传 14GB 模型防爆 Gmail）"
            if drive_acct and drive_acct != "auto":
                with self._lock:
                    j_res = self._jobs.get(job_id)
                    if j_res is not None:
                        j_res["drive_cache_resolved_account"] = drive_acct
                        self._save_job_locked(j_res)
                if callable(self._on_drive_account_resolved):
                    with contextlib.suppress(Exception):
                        self._on_drive_account_resolved(drive_acct)
            self._log(job_id, f"☁️ 已挂载 Google Drive 存储仓：{drive_acct}{free_txt} · {tier_txt}")
            return f"/{remote_auth_rel}", drive_acct
        except Exception as exc:
            self._log(job_id, f"ℹ️ 注入 Drive 缓存令牌失败（回退 HuggingFace）：{str(exc)[:100]}")
            return "", ""
        finally:
            with contextlib.suppress(OSError):
                if tmp_auth.exists():
                    tmp_auth.unlink()


    @staticmethod
    def _validate_clip_integrity(
        mp4_path: Path,
        probe_frame_path: Path,
        *,
        min_duration: float = 2.0,
    ) -> Tuple[bool, Dict[str, Any]]:
        """Verify MP4 is readable by ffprobe AND its tail frame genuinely decodes (catches truncated/corrupted files)."""
        _jm_mod = sys.modules.get("job_manager") or (
            sys.modules.get(f"{__package__}.job_manager") if __package__ else None
        )
        _probe_fn = getattr(_jm_mod, "probe_media", probe_media) if _jm_mod is not None else probe_media
        info = _probe_fn(mp4_path)
        if not (info.get("ok") and float(info.get("duration") or 0.0) > min_duration):
            return False, info
        try:
            probe_frame_path.parent.mkdir(parents=True, exist_ok=True)
            extract_last_frame(mp4_path, probe_frame_path)
            if not probe_frame_path.is_file() or probe_frame_path.stat().st_size < 128:
                return False, info
            return True, info
        except Exception:
            return False, info


    def _sync_local_file_to_drive(
        self,
        *,
        job_id: str,
        filename: str,
        local_path: Path,
        cache_account: str,
        fallback_accounts: Optional[Sequence[str]] = None,
    ) -> bool:
        """Complementary local->Drive sync (idempotent MD5 check; protects checkpoints if Colab VM died early)."""
        if not local_path.is_file() or not hasattr(self.adapter, "prepare_drive_cache") or not hasattr(self.adapter, "upload_drive_job_file"):
            return False
        with self._lock:
            qp_snapshot = dict(self._drive_quota_projects)
            pref_snapshot = self._drive_cache_preferred
        cand = str(cache_account or "auto").strip() or "auto"
        if cand == "auto" and fallback_accounts:
            for fb in fallback_accounts:
                if fb and fb != "auto":
                    cand = str(fb)
                    break
        try:
            ctx = self.adapter.prepare_drive_cache(
                account=cand,
                preferred_account=pref_snapshot,
                cached_quota_projects=qp_snapshot,
                include_token=False,
                auto_enable=True,
            )
            if not isinstance(ctx, dict) or not ctx.get("enabled") or not ctx.get("jobs_folder_id"):
                return False
            free_gb = float(ctx.get("storage_free_gb") or 0.0)
            total_gb = float(ctx.get("storage_total_gb") or 0.0)
            if total_gb > 0.0 and free_gb < 2.0:
                return False
            resolved = str(ctx.get("account") or "")
            if not resolved:
                return False
            res = self.adapter.upload_drive_job_file(
                account=resolved,
                quota_project_id=str(ctx.get("quota_project_id") or ""),
                jobs_folder_id=str(ctx["jobs_folder_id"]),
                job_id=job_id,
                filename=filename,
                local_path=str(local_path),
            )
            if isinstance(res, dict) and res.get("ok"):
                with self._lock:
                    j_u = self._jobs.get(job_id)
                    if j_u is not None and not j_u.get("drive_cache_resolved_account"):
                        j_u["drive_cache_resolved_account"] = resolved
                        self._save_job_locked(j_u)
                return True
        except Exception:
            pass
        return False


    def _sync_job_manifest_to_drive(self, job_id: str) -> None:
        job = self.get_job(job_id)
        if not job or not job.get("drive_cache"):
            return
        manifest_path = self.jobs_dir / job_id / "manifest.json"
        manifest = {
            "job_id": job.get("job_id"),
            "title": job.get("title"),
            "mode": job.get("mode"),
            "gpu": job.get("gpu"),
            "duration_sec": job.get("duration_sec"),
            "pacing_mode": job.get("pacing_mode", "narrative"),
            "num_acts": job.get("num_acts"),
            "frames_per_act": job.get("frames_per_act"),
            "preset_key": job.get("preset_key"),
            "audition_preset": job.get("audition_preset"),
            "scene_lock": job.get("scene_lock"),
            "acts_prompt": job.get("acts_prompt"),
            "act_envs": job.get("act_envs") or [],
            "soundscape": job.get("soundscape"),
            "seed": job.get("seed"),
            "phase": job.get("phase"),
            "anchor_choice": job.get("anchor_choice"),
            "acts": [
                {
                    "act_index": a.get("act_index"),
                    "status": a.get("status"),
                    "duration_sec": a.get("duration_sec"),
                }
                for a in (job.get("acts") or [])
            ],
            "updated_at": job.get("updated_at"),
        }
        try:
            atomic_write_json(manifest_path, manifest)
            self._sync_local_file_to_drive(
                job_id=job_id,
                filename="manifest.json",
                local_path=manifest_path,
                cache_account=str(job.get("drive_cache_account") or "auto"),
                fallback_accounts=[str(job.get("drive_cache_resolved_account") or "")],
            )
        except Exception:
            pass


    def _try_resume_file_from_drive(
        self,
        *,
        job_id: str,
        filename: str,
        local_path: Path,
        cache_account: str,
        fallback_accounts: Optional[Sequence[str]] = None,
    ) -> bool:
        """Download a job support file (e.g. anchor_ref.png) from Google Drive jobs/<job_id>/<filename>."""
        if not hasattr(self.adapter, "prepare_drive_cache") or not hasattr(self.adapter, "download_drive_job_file"):
            return False
        with self._lock:
            qp_snapshot = dict(self._drive_quota_projects)
            pref_snapshot = self._drive_cache_preferred
        probe_list: List[str] = [str(cache_account or "auto").strip() or "auto"]
        for fb in (fallback_accounts or []):
            clean_fb = str(fb or "").strip()
            if clean_fb and clean_fb != "auto" and clean_fb not in probe_list:
                probe_list.append(clean_fb)
        tried_resolved: set = set()
        for cand_acct in probe_list:
            try:
                ctx = self.adapter.prepare_drive_cache(
                    account=cand_acct,
                    preferred_account=pref_snapshot,
                    cached_quota_projects=qp_snapshot,
                    include_token=False,
                    auto_enable=True,
                )
                if not isinstance(ctx, dict) or not ctx.get("enabled") or not ctx.get("jobs_folder_id"):
                    continue
                resolved = str(ctx.get("account") or "")
                if not resolved or resolved in tried_resolved:
                    continue
                tried_resolved.add(resolved)
                res = self.adapter.download_drive_job_file(
                    account=resolved,
                    quota_project_id=str(ctx.get("quota_project_id") or ""),
                    jobs_folder_id=str(ctx["jobs_folder_id"]),
                    job_id=job_id,
                    filename=filename,
                    local_path=str(local_path),
                )
                if isinstance(res, dict) and res.get("ok") and res.get("found") and local_path.is_file() and local_path.stat().st_size > 128:
                    return True
            except Exception:
                continue
        return False


    def _try_resume_clip_from_drive(
        self,
        *,
        job_id: str,
        step_tag: str,
        local_out_mp4: Path,
        cache_account: str,
        fallback_accounts: Optional[Sequence[str]] = None,
    ) -> bool:
        """Attempt L2 resumable download of a completed clip from Google Drive jobs/<job_id>/<step_tag>.mp4."""
        if not hasattr(self.adapter, "prepare_drive_cache") or not hasattr(self.adapter, "download_drive_job_file"):
            return False
        with self._lock:
            qp_snapshot = dict(self._drive_quota_projects)
            pref_snapshot = self._drive_cache_preferred
        probe_list: List[str] = [str(cache_account or "auto").strip() or "auto"]
        for fb in (fallback_accounts or []):
            clean_fb = str(fb or "").strip()
            if clean_fb and clean_fb != "auto" and clean_fb not in probe_list:
                probe_list.append(clean_fb)
        tried_resolved: set = set()
        for cand_acct in probe_list:
            try:
                ctx = self.adapter.prepare_drive_cache(
                    account=cand_acct,
                    preferred_account=pref_snapshot,
                    cached_quota_projects=qp_snapshot,
                    include_token=False,
                    auto_enable=True,
                )
                if not isinstance(ctx, dict) or not ctx.get("enabled") or not ctx.get("jobs_folder_id"):
                    continue
                resolved = str(ctx.get("account") or "")
                if not resolved or resolved in tried_resolved:
                    continue
                tried_resolved.add(resolved)
                res = self.adapter.download_drive_job_file(
                    account=resolved,
                    quota_project_id=str(ctx.get("quota_project_id") or ""),
                    jobs_folder_id=str(ctx["jobs_folder_id"]),
                    job_id=job_id,
                    filename=f"{step_tag}.mp4",
                    local_path=str(local_out_mp4),
                )
                if isinstance(res, dict) and res.get("ok") and res.get("found") and local_out_mp4.is_file():
                    probe_png = local_out_mp4.parent / f".{step_tag}_verify_last.png"
                    ok_clip, _ = self._validate_clip_integrity(local_out_mp4, probe_png)
                    with contextlib.suppress(OSError):
                        if probe_png.exists():
                            probe_png.unlink()
                    if ok_clip:
                        return True
            except Exception as exc:
                self._log(job_id, f"ℹ️ 检查 Drive 云端断点 ({step_tag}/{cand_acct}) 跳过：{str(exc)[:100]}")
        return False


    def _sync_drive_cache_upload(
        self,
        *,
        job_id: str,
        acct: str,
        sess: str,
        remote_base: str,
        step_tag: str,
        cache_account: str,
        local_scratch_dir: Path,
        cancel_ev: threading.Event,
    ) -> bool:
        """Mint a fresh token after output.mp4 is safely saved locally, and upload new/updated ckpts & L2 clip to Drive."""
        if cancel_ev.is_set() or self._shutting_down or not hasattr(self.adapter, "prepare_drive_cache"):
            return False
        is_prewarm = str(step_tag or "").strip().lower() == "prewarm"
        remote_up_rel = f"{remote_base}/.drive_upload_auth.json"
        remote_auth_abs, drive_acct = self._prepare_ephemeral_drive_auth(
            job_id=job_id,
            acct=acct,
            sess=sess,
            remote_auth_rel=remote_up_rel,
            cache_account=cache_account,
            local_scratch_dir=local_scratch_dir,
            cancel_ev=cancel_ev,
            step_tag=step_tag,
        )
        if not remote_auth_abs:
            return False
        with self._lock:
            j_st = self._jobs.get(job_id)
            if j_st:
                if is_prewarm:
                    j_st["status_text"] = f"☁️ [{acct}] 正在同步预热模型权重至 Google Drive ({drive_acct})..."
                else:
                    j_st["status_text"] = f"☁️ [{acct}] 正在备份 {step_tag}.mp4 与新模型至 Google Drive ({drive_acct})..."
                self._save_job_locked(j_st)
        if is_prewarm:
            self._log(job_id, f"☁️ 正在将预热拉取的模型权重同步至 Google Drive（{drive_acct}）...")
        else:
            self._log(job_id, f"☁️ 正在检查并回写新模型与断点产物至 Google Drive（{drive_acct}）...")
        remote_out_abs = "" if is_prewarm else f"/{remote_base}/output.mp4"
        remote_status_abs = f"/{remote_base}/drive_upload_status.json"
        remote_log_abs = f"/{remote_base}/drive_upload.log"
        remote_pid_abs = "/content/h3_jobs/drive_upload.pid"
        launch_code = (
            "import json, os, pathlib, subprocess, time\n"
            f"st_p = pathlib.Path({remote_status_abs!r})\n"
            f"pid_p = pathlib.Path({remote_pid_abs!r})\n"
            f"want_out = {remote_out_abs!r}\n"
            "adopted_pid = 0\n"
            "busy_pid = 0\n"
            f"adopted_status = {remote_status_abs!r}\n"
            "def _is_upload_alive(check_pid):\n"
            "    if check_pid <= 0:\n"
            "        return False\n"
            "    try:\n"
            "        os.kill(check_pid, 0)\n"
            "    except OSError:\n"
            "        return False\n"
            "    sp = pathlib.Path(f'/proc/{check_pid}/stat')\n"
            "    if sp.is_file():\n"
            "        try:\n"
            "            parts = sp.read_text(encoding='utf-8', errors='ignore').rsplit(')', 1)[-1].split()\n"
            "            if parts and parts[0] == 'Z':\n"
            "                return False\n"
            "        except Exception:\n"
            "            pass\n"
            "    cp = pathlib.Path(f'/proc/{check_pid}/cmdline')\n"
            "    if cp.is_file():\n"
            "        try:\n"
            "            cmd_txt = cp.read_bytes().decode('utf-8', errors='ignore')\n"
            "            if '--sync-drive-upload' not in cmd_txt:\n"
            "                return False\n"
            "        except Exception:\n"
            "            return False\n"
            "    return True\n"
            "if pid_p.is_file():\n"
            "    old_pid = 0\n"
            "    old_job_output = None\n"
            "    try:\n"
            "        raw_pid = pid_p.read_text(encoding='utf-8').strip()\n"
            "        if raw_pid.startswith('{'):\n"
            "            meta = json.loads(raw_pid)\n"
            "            old_pid = int(meta.get('pid') or 0)\n"
            "            if meta.get('status_path'):\n"
            "                adopted_status = str(meta['status_path'])\n"
            "            if 'job_output' in meta:\n"
            "                old_job_output = str(meta.get('job_output') or '')\n"
            "        elif raw_pid:\n"
            "            old_pid = int(raw_pid)\n"
            "    except Exception:\n"
            "        old_pid = 0\n"
            "    if _is_upload_alive(old_pid):\n"
            "        if old_job_output == want_out:\n"
            "            adopted_pid = old_pid\n"
            "        else:\n"
            "            deadline = time.time() + 10.0\n"
            "            while time.time() < deadline and _is_upload_alive(old_pid):\n"
            "                time.sleep(1.0)\n"
            "            if _is_upload_alive(old_pid):\n"
            "                busy_pid = old_pid\n"
            "if adopted_pid > 0:\n"
            "    print(f'ADOPTED:{adopted_pid}:{adopted_status}')\n"
            "elif busy_pid > 0:\n"
            "    print(f'BUSY:{busy_pid}')\n"
            "else:\n"
            "    pid_p.parent.mkdir(parents=True, exist_ok=True)\n"
            "    st_p.unlink(missing_ok=True)\n"
            "    pid_p.unlink(missing_ok=True)\n"
            f"    log_f = open({remote_log_abs!r}, 'w', encoding='utf-8')\n"
            f"    proc = subprocess.Popen(['/usr/bin/python3', '-u', '/content/h3_bin/remote_worker.py', "
            f"'--sync-drive-upload', '--drive-auth', {remote_auth_abs!r}, '--job-output', {remote_out_abs!r}, "
            f"'--status', {remote_status_abs!r}], stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)\n"
            f"    pid_p.write_text(json.dumps({{'pid': proc.pid, 'status_path': {remote_status_abs!r}, 'job_output': {remote_out_abs!r}}}), encoding='utf-8')\n"
            "    print(f'LAUNCHED:{proc.pid}')\n"
        )
        try:
            info: Dict[str, Any] = {}
            pid = 0
            poll_status_abs = remote_status_abs
            wait_busy_logged = False
            busy_deadline = time.time() + 600.0
            while True:
                launch_res = self.adapter.exec_code(
                    account=acct,
                    session_name=sess,
                    code=launch_code,
                    auto_create=False,
                    timeout_sec=60.0,
                )
                launch_out = str((launch_res or {}).get("stdout") or "").strip()
                if not launch_out:
                    break
                last_line = launch_out.splitlines()[-1].strip()
                if last_line.startswith("BUSY:"):
                    old_busy_pid = last_line.split(":", 1)[1].strip()
                    if not wait_busy_logged:
                        self._log(
                            job_id,
                            f"⏳ 检测到旧分幕 Drive 上传进程（PID={old_busy_pid}）仍在运行，等待其结束后再为当前分幕启动上传...",
                        )
                        wait_busy_logged = True
                    if time.time() >= busy_deadline or self._is_cancelled(job_id):
                        break
                    time.sleep(5.0)
                    continue
                if last_line.startswith("ADOPTED:"):
                    parts = last_line.split(":", 2)
                    with contextlib.suppress(ValueError):
                        pid = int(parts[1].strip())
                    if len(parts) >= 3 and parts[2].strip():
                        poll_status_abs = parts[2].strip()
                    if pid > 0:
                        self._log(job_id, f"♻️ 检测到同会话已有活跃的 Drive 缓存上传进程（PID={pid}），直接复用并继续轮询进度...")
                elif last_line.startswith("LAUNCHED:"):
                    with contextlib.suppress(ValueError):
                        pid = int(last_line.split(":", 1)[1].strip())
                else:
                    with contextlib.suppress(Exception):
                        parsed = json.loads(last_line)
                        if isinstance(parsed, dict) and "ok" in parsed:
                            info = parsed
                break

            if not info and pid > 0:
                poll_code = (
                    "import json, os, pathlib\n"
                    f"st_p = pathlib.Path({poll_status_abs!r})\n"
                    "alive = False\n"
                    f"try:\n    os.kill({pid}, 0)\n    alive = True\nexcept OSError:\n    alive = False\n"
                    "if alive:\n"
                    f"    sp = pathlib.Path('/proc/{pid}/stat')\n"
                    "    if sp.is_file():\n"
                    "        try:\n"
                    "            parts = sp.read_text(encoding='utf-8', errors='ignore').rsplit(')', 1)[-1].split()\n"
                    "            if parts and parts[0] == 'Z':\n"
                    "                alive = False\n"
                    "        except Exception:\n            pass\n"
                    "st = {}\n"
                    "if st_p.is_file():\n"
                    "    try:\n        st = json.loads(st_p.read_text(encoding='utf-8-sig'))\n"
                    "    except Exception:\n        st = {}\n"
                    "print(json.dumps({'alive': alive, 'status': st}, ensure_ascii=False))\n"
                )
                deadline = time.monotonic() + 900.0
                last_prog_sig = ""
                consecutive_poll_errs = 0
                max_poll_errs = 5
                while time.monotonic() < deadline:
                    if cancel_ev.is_set() or self._shutting_down:
                        return False
                    if cancel_ev.wait(self.drive_upload_poll_sec):
                        return False
                    try:
                        p_res = self.adapter.exec_code(
                            account=acct,
                            session_name=sess,
                            code=poll_code,
                            auto_create=False,
                            timeout_sec=35.0,
                        )
                    except Exception as poll_exc:
                        p_msg = str(poll_exc)
                        p_code = str(getattr(poll_exc, "code", "") or "")
                        if _is_failover_error(p_msg, p_code):
                            consecutive_poll_errs += 1
                            if consecutive_poll_errs <= max_poll_errs:
                                self._log(
                                    job_id,
                                    f"🩺 [{acct}] Drive 缓存回写轮询瞬断 ({p_msg[:80]})，后台上传仍在运行，重试中（{consecutive_poll_errs}/{max_poll_errs}）...",
                                )
                                if cancel_ev.is_set() or self._shutting_down:
                                    return False
                                if cancel_ev.wait(min(self.drive_upload_poll_sec, 3.0)):
                                    return False
                                if self._shutting_down:
                                    return False
                                continue
                        raise
                    consecutive_poll_errs = 0
                    p_out = str((p_res or {}).get("stdout") or "").strip()
                    p_obj: Dict[str, Any] = {}
                    if p_out:
                        with contextlib.suppress(Exception):
                            parsed_p = json.loads(p_out.splitlines()[-1])
                            if isinstance(parsed_p, dict):
                                p_obj = parsed_p
                    alive = bool(p_obj.get("alive"))
                    st = p_obj.get("status") if isinstance(p_obj.get("status"), dict) else {}
                    st_name = str(st.get("state") or "")
                    if st_name == "done" and isinstance(st.get("result"), dict):
                        info = st["result"]
                        break
                    if st_name == "error":
                        info = {"ok": False, "error": str(st.get("error") or "upload_error")}
                        break
                    if st_name == "uploading":
                        up_gb = int(st.get("total_uploaded_bytes") or 0) / (1024.0 ** 3)
                        tot_gb = max(0.01, int(st.get("total_bytes") or 0) / (1024.0 ** 3))
                        pct = min(100, int(round((up_gb / tot_gb) * 100.0)))
                        mbps = float(st.get("mbps") or 0.0)
                        eta_s = int(st.get("eta_sec") or 0)
                        f_idx = int(st.get("file_index") or 1)
                        f_tot = max(1, int(st.get("total_files") or 1))
                        cur_f = Path(str(st.get("current_file") or "")).name or "权重文件"
                        eta_txt = f"{eta_s // 60} 分 {eta_s % 60} 秒" if eta_s >= 60 else (f"{eta_s} 秒" if eta_s > 0 else "计算中")
                        sig = f"{f_idx}:{up_gb:.1f}:{pct}"
                        if sig != last_prog_sig:
                            last_prog_sig = sig
                            msg_line = (
                                f"☁️ 正在回写模型缓存至 Google Drive（{drive_acct}）：[{f_idx}/{f_tot}] {cur_f} · "
                                f"{up_gb:.1f} / {tot_gb:.1f} GB（{pct}%，{mbps:.1f} MB/s，预计还剩 {eta_txt}）"
                            )
                            with self._lock:
                                j_u = self._jobs.get(job_id)
                                if j_u:
                                    j_u["status_text"] = msg_line
                                    self._save_job_locked(j_u)
                            self._log(job_id, msg_line)
                    elif not alive:
                        info = {"ok": False, "error": "upload_process_exited"}
                        break
                if not info:
                    info = {"ok": False, "error": "upload_timeout_900s"}

            if info.get("ok"):
                up_cnt = len(info.get("uploaded") or [])
                sk_cnt = int(info.get("skipped") or 0)
                if up_cnt > 0:
                    gb = (int(info.get("bytes_uploaded") or 0)) / (1024.0 ** 3)
                    spd = info.get("avg_mbps") or 0.0
                    self._log(job_id, f"☁️ Google Drive 模型缓存已更新：新上传 {up_cnt} 个文件（{gb:.1f} GB, {spd} MB/s），跳过 {sk_cnt} 个已缓存。")
                else:
                    self._log(job_id, f"☁️ Google Drive 模型缓存已是最新（{sk_cnt} 个文件无需重复上传）。")
                return True
            err_suffix = "" if is_prewarm else "（不影响成片）"
            self._log(job_id, f"⚠️ Drive 缓存回写未完成{err_suffix}：{str(info.get('error') or 'unknown')[:120]}")
            return False
        except Exception as exc:
            err_suffix = "" if is_prewarm else "（不影响成片）"
            self._log(job_id, f"⚠️ Drive 缓存回写跳过{err_suffix}：{str(exc)[:120]}")
            return False
