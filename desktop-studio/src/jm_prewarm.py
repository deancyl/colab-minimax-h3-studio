"""Drive prewarm background job mixin (split from jm_aux_jobs.py)."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import os
import re
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw, ImageOps


def _is_transient_rpc_error(err_text: str) -> bool:
    low = str(err_text or "").lower()
    return any(
        tok in low
        for tok in (
            "timed out",
            "timeout",
            "connection reset",
            "remotedisconnected",
            "connection aborted",
            "broken pipe",
            "bad gateway",
            "service unavailable",
            "gateway timeout",
            "temporarily unavailable",
            "http 502",
            "http 503",
            "http 504",
            "ssl",
            "eof occurred",
            "permissionerror",
        )
    )

try:
    from .bridge_adapter import BridgeAdapterError
    from .remote_worker import DIRECTOR_MODELS, DURATION_MAP, PACING_MODES, PRESET_MAP, TEMPLATES, VISION_DIRECTOR_MODEL, VISION_DIRECTOR_MODELS, guard_prompt_text, split_action_into_beats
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
    from remote_worker import DIRECTOR_MODELS, DURATION_MAP, PACING_MODES, PRESET_MAP, TEMPLATES, VISION_DIRECTOR_MODEL, VISION_DIRECTOR_MODELS, guard_prompt_text, split_action_into_beats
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
from urllib.parse import urlparse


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


class DrivePrewarmMixin:
    def start_drive_prewarm_job(
        self,
        *,
        target_preset: str = "quality_480p",
        target_gpu: str = "A100",
        audition_preset: str = "balanced",
        high_mem: bool = False,
        free_account: str = "auto",
        drive_cache_account: str = "auto",
        drive_check_updates: bool = True,
    ) -> Dict[str, Any]:
        """Spin up a 0-CCU Free CPU runtime to download missing HF weights and sync them into 5TB Google Drive cache."""
        p_key = target_preset if target_preset in PRESET_MAP else "quality_480p"
        aud_key = str(audition_preset or "balanced").strip().lower()
        if aud_key not in PRESET_MAP:
            aud_key = "balanced"
        gpu_up = str(target_gpu or "A100").strip().upper()

        acc_data = self.adapter.list_accounts(refresh_usage=False) if hasattr(self.adapter, "list_accounts") else {}
        rt_data = self.adapter.list_runtimes(sync_remote=False) if hasattr(self.adapter, "list_runtimes") else {}
        raw_accts = acc_data.get("accounts") if isinstance(acc_data, dict) else []
        raw_rts = rt_data.get("runtimes") if isinstance(rt_data, dict) else []

        free_accts = [
            str(a.get("account") or a.get("name") or "")
            for a in (raw_accts or [])
            if isinstance(a, dict) and str(a.get("tier") or "free").lower() == "free" and (a.get("account") or a.get("name"))
        ]
        if not free_accts:
            raise ValueError("未检测到已绑定的 Free 账号，无法执行 0-CCU 免费 CPU 预热（严禁使用 Pro 账号）。")

        req_acct = str(free_account or "auto").strip()
        if req_acct and req_acct != "auto":
            if req_acct not in free_accts:
                raise ValueError(f"账号 {req_acct} 不是 Free 账号，0-CCU 预热仅允许使用 Free 账号。")
            chosen_acct = req_acct
        else:
            busy_accts = {
                str(r.get("account") or "")
                for r in (raw_rts or [])
                if isinstance(r, dict) and r.get("account")
            }
            with self._lock:
                for j in self._jobs.values():
                    if j.get("state") in {"running", "waiting_gpu", "awaiting_anchor"}:
                        for a in (j.get("accounts") or []):
                            busy_accts.add(str(a))
            idle_free = [a for a in free_accts if a not in busy_accts]
            chosen_acct = idle_free[0] if idle_free else free_accts[0]

        job_id = f"prewarm_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        job_dir = self.jobs_dir / job_id
        for sub in ("input", "output", "live"):
            (job_dir / sub).mkdir(parents=True, exist_ok=True)

        job: Dict[str, Any] = {
            "job_id": job_id,
            "job_type": "drive_prewarm",
            "title": f"0-CCU 预热 ({gpu_up} · {p_key})",
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "phase": "prewarm",
            "state": "running",
            "progress_pct": 2.0,
            "status_text": f"🆓 正在使用 Free 账号 {chosen_acct} 启动 0-CCU 纯 CPU 预热（目标 {gpu_up} / {p_key}）...",
            "mode": "free",
            "accounts": [chosen_acct],
            "account_tiers": {chosen_acct: "free"},
            "gpu": "CPU",
            "target_gpu": gpu_up,
            "high_mem": False,
            "target_high_mem": bool(high_mem),
            "duration_sec": 0,
            "num_acts": 0,
            "frames_per_act": 0,
            "preset_key": p_key,
            "audition_preset": aud_key,
            "preset_label": f"0-CCU 预热 · {gpu_up} / {p_key}",
            "drive_cache": True,
            "drive_cache_account": (drive_cache_account or "auto").strip() or "auto",
            "drive_cache_resolved_account": "",
            "drive_check_updates": bool(drive_check_updates),
            "acts": [],
            "audition": {"video_url": "", "mp4_path": "", "frames": []},
            "final_output": {"filename": "", "path": "", "url": "", "duration_sec": 0.0, "bytes": 0},
            "active_runtime": None,
            "touched_pro_sessions": [],
            "warm_lease": {"active": False, "account": "", "session_name": "", "gpu": "", "high_mem": False, "expires_at": 0.0, "remaining_sec": 0},
            "keepalive": {"active": False, "count": 0, "last_at": ""},
            "pro_countdown_sec": 0,
            "goal_mode": False,
            "logs": [],
            "error": "",
        }
        with self._lock:
            self._jobs[job_id] = job
            self._cancel_events[job_id] = threading.Event()
            self._retry_events[job_id] = threading.Event()
            self._save_job_locked(job)

        th = threading.Thread(
            target=self._run_drive_prewarm_worker,
            args=(job_id,),
            name=f"h3-prewarm-{job_id}",
            daemon=True,
        )
        with self._lock:
            self._worker_threads[job_id] = th
        th.start()
        return self.get_job(job_id) or job


    def _run_drive_prewarm_worker(self, job_id: str) -> None:
        job = self.get_job(job_id)
        if not job:
            return
        cancel_ev = self._cancel_events.get(job_id) or threading.Event()
        job_dir = self.jobs_dir / job_id
        acct = str((job.get("accounts") or [""])[0])
        sess = f"h3-prewarm-{job_id[-6:]}"
        remote_base = f"content/h3_jobs/{job_id}/prewarm"
        target_preset = str(job.get("preset_key") or "quality_480p")
        audition_preset = str(job.get("audition_preset") or "balanced")
        target_gpu = str(job.get("target_gpu") or "A100")
        target_hm = bool(job.get("target_high_mem", False))
        cache_acct = str(job.get("drive_cache_account") or "auto")
        check_updates = bool(job.get("drive_check_updates", True))
        cpu_attempted = False

        try:
            self._log(job_id, f"🆓 [{acct}] 正在连接 Free CPU 运行时（gpu=None, high_mem=False, 0 CCU）...")
            cpu_attempted = True
            self.adapter.exec_code(
                account=acct,
                session_name=sess,
                code="import pathlib; pathlib.Path('/content/h3_bin').mkdir(parents=True, exist_ok=True); print('cpu_ready')",
                gpu=None,
                high_mem=False,
                auto_create=True,
                timeout_sec=120.0,
            )
            self._record_touched_session(job_id, acct, sess, "free")

            self._call_with_transient_retry(
                job_id,
                acct,
                "上传预热脚本",
                lambda: self.adapter.upload_file(
                    account=acct,
                    session_name=sess,
                    local_path=self.remote_worker_path,
                    remote_path="content/h3_bin/remote_worker.py",
                ),
                cancel_ev,
            )
            remote_auth_abs, resolved_drive = self._prepare_ephemeral_drive_auth(
                job_id=job_id,
                acct=acct,
                sess=sess,
                remote_auth_rel=f"{remote_base}/.drive_prewarm_auth.json",
                cache_account=cache_acct,
                local_scratch_dir=job_dir / "input",
                cancel_ev=cancel_ev,
                step_tag="prewarm",
            )
            if not remote_auth_abs:
                raise RuntimeError("未获取到可用 Google Drive 缓存凭据，无法执行 5TB 网盘预热。")

            remote_status = f"/{remote_base}/prewarm_status.json"
            remote_log = f"/{remote_base}/prewarm.log"
            hm_flag = ", '--high-mem'" if target_hm else ""
            upd_flag = "" if check_updates else ", '--no-check-updates'"
            launch_code = (
                "import pathlib, subprocess\n"
                f"st_p = pathlib.Path({remote_status!r})\n"
                "st_p.parent.mkdir(parents=True, exist_ok=True)\n"
                "st_p.unlink(missing_ok=True)\n"
                f"log_f = open({remote_log!r}, 'w', encoding='utf-8')\n"
                "proc = subprocess.Popen(['/usr/bin/python3', '-u', '/content/h3_bin/remote_worker.py', "
                f"'--prewarm-drive-cache', '--target-preset', {target_preset!r}, '--target-gpu', {target_gpu!r}, "
                f"'--audition-preset', {audition_preset!r}"
                f"{hm_flag}{upd_flag}, '--drive-auth', {remote_auth_abs!r}, '--status', {remote_status!r}], "
                "stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)\n"
                "print(f'LAUNCHED:{proc.pid}')\n"
            )
            l_res = self._call_with_transient_retry(
                job_id,
                acct,
                "启动 0-CCU 预热进程",
                lambda: self.adapter.exec_code(
                    account=acct,
                    session_name=sess,
                    code=launch_code,
                    gpu=None,
                    high_mem=False,
                    auto_create=False,
                    timeout_sec=60.0,
                ),
                cancel_ev,
            )
            l_out = str((l_res or {}).get("stdout") or "").strip()
            pid = 0
            if l_out and l_out.splitlines()[-1].startswith("LAUNCHED:"):
                with contextlib.suppress(ValueError):
                    pid = int(l_out.splitlines()[-1].split(":", 1)[1].strip())

            poll_code = (
                "import json, os, pathlib\n"
                f"st_p = pathlib.Path({remote_status!r})\n"
                "alive = False\n"
                f"if {pid} > 0:\n"
                "    try:\n"
                f"        os.kill({pid}, 0)\n"
                "        alive = True\n"
                "    except OSError:\n"
                "        alive = False\n"
                "    if alive:\n"
                f"        sp = pathlib.Path('/proc/{pid}/stat')\n"
                "        if sp.is_file():\n"
                "            try:\n"
                "                parts = sp.read_text(encoding='utf-8', errors='ignore').rsplit(')', 1)[-1].split()\n"
                "                if parts and parts[0] == 'Z':\n"
                "                    alive = False\n"
                "            except Exception:\n                pass\n"
                "st = {}\n"
                "if st_p.is_file():\n"
                "    try:\n        st = json.loads(st_p.read_text(encoding='utf-8-sig'))\n"
                "    except Exception:\n        st = {}\n"
                "print(json.dumps({'alive': alive, 'status': st}, ensure_ascii=False))\n"
            )
            deadline = time.monotonic() + 2400.0
            pw_result: Dict[str, Any] = {}
            pw_done = False
            consecutive_poll_errs = 0
            while time.monotonic() < deadline:
                if cancel_ev.is_set() or self._shutting_down:
                    raise InterruptedError("预热任务已取消")
                try:
                    p_res = self.adapter.exec_code(
                        account=acct,
                        session_name=sess,
                        code=poll_code,
                        gpu=None,
                        high_mem=False,
                        auto_create=False,
                        timeout_sec=35.0,
                    )
                    consecutive_poll_errs = 0
                except Exception as poll_exc:
                    consecutive_poll_errs += 1
                    self._log(job_id, f"⚠️ 预热轮询瞬态异常（第 {consecutive_poll_errs} 次）：{poll_exc}")
                    if consecutive_poll_errs >= 5:
                        raise RuntimeError(f"预热任务轮询连续失败：{poll_exc}") from poll_exc
                    if cancel_ev.wait(min(self.drive_upload_poll_sec, 3.0)):
                        raise InterruptedError("预热任务已取消")
                    continue
                p_out = str((p_res or {}).get("stdout") or "").strip()
                p_obj: Dict[str, Any] = {}
                if p_out:
                    with contextlib.suppress(Exception):
                        p_obj = json.loads(p_out.splitlines()[-1])
                st = p_obj.get("status") if isinstance(p_obj.get("status"), dict) else {}
                stage = str(st.get("stage") or "")
                if st.get("message"):
                    with self._lock:
                        j_u = self._jobs.get(job_id)
                        if j_u:
                            j_u["status_text"] = str(st["message"])
                            if st.get("step_pct") is not None:
                                j_u["progress_pct"] = float(st["step_pct"])
                            self._save_job_locked(j_u)
                if stage == "done":
                    pw_result = st.get("result") if isinstance(st.get("result"), dict) else {}
                    pw_done = True
                    break
                if stage == "failed":
                    raise RuntimeError(str(st.get("error") or "CPU 预热下载失败"))
                if not p_obj.get("alive", True) and pid > 0:
                    raise RuntimeError("CPU 预热进程意外中止（可能 OOM 或被回收）")
                if cancel_ev.wait(min(self.drive_upload_poll_sec, 5.0)):
                    raise InterruptedError("预热任务已取消")

            if not pw_done:
                raise RuntimeError("CPU 预热任务超时（未收到完成状态）")

            sync_ok = self._sync_drive_cache_upload(
                job_id=job_id,
                acct=acct,
                sess=sess,
                remote_base=remote_base,
                step_tag="prewarm",
                cache_account=resolved_drive or cache_acct,
                local_scratch_dir=job_dir / "input",
                cancel_ev=cancel_ev,
            )
            dl_cnt = len(pw_result.get("downloaded") or [])
            sk_cnt = len(pw_result.get("skipped") or [])
            if dl_cnt > 0 and not sync_ok:
                raise RuntimeError("已拉取权重但同步至 Google Drive 未完成，请稍后重试预热。")

            with self._lock:
                j = self._jobs[job_id]
                j["state"] = "completed"
                j["progress_pct"] = 100.0
                j["status_text"] = f"✅ 0-CCU 预热完成（{target_gpu}/{target_preset} · 含试镜+正片全部权重 · 新增 {dl_cnt} 个，复用 {sk_cnt} 个已缓存）"
                self._save_job_locked(j)
            self._log(job_id, "✅ 0-CCU 5TB 网盘预热完成，已自动释放 Free CPU 运行时。")
        except InterruptedError:
            self._log(job_id, "🛑 0-CCU 预热任务已取消。")
            with self._lock:
                j = self._jobs.get(job_id)
                if j:
                    j["state"] = "cancelled"
                    j["status_text"] = "0-CCU 预热任务已取消"
                    self._save_job_locked(j)
        except Exception as exc:
            self._log(job_id, f"❌ 0-CCU 预热失败：{exc}")
            with self._lock:
                j = self._jobs.get(job_id)
                if j:
                    j["state"] = "failed"
                    j["error"] = str(exc)
                    j["status_text"] = f"预热失败：{exc}"
                    self._save_job_locked(j)
        finally:
            if cpu_attempted:
                with contextlib.suppress(Exception):
                    self.adapter.stop_runtime(account=acct, session_name=sess, stop_all_for_account=False)
            with self._lock:
                j = self._jobs.get(job_id)
                if j:
                    j["active_runtime"] = None
                    self._save_job_locked(j)


