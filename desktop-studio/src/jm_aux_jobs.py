"""Multi-account MiniMax-H3 video job orchestrator: 5s audition, Free keepalive, Pro 3m auto-stop, Ref2VA failover & FFmpeg merge."""

from __future__ import annotations

import base64
import contextlib
import hashlib
import io
import json
import math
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


def build_vision_director_registry(
    custom_vision_cfg: Optional[Dict[str, Any]] = None,
    custom_vision_models: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Return built-in vision director models plus enabled local custom GGUF / transformers_4bit slots."""
    reg: Dict[str, Dict[str, Any]] = {k: dict(v) for k, v in VISION_DIRECTOR_MODELS.items()}

    def _register_slot(raw: Dict[str, Any], backend_key: str) -> None:
        if not isinstance(raw, dict) or not bool(raw.get("enabled", False)):
            return
        if backend_key in VISION_DIRECTOR_MODELS:
            return
        engine = str(raw.get("engine") or "gguf").strip().lower()
        if engine == "transformers_4bit":
            hf_repo = str(raw.get("hf_repo_id") or raw.get("repo") or "").strip()
            if not hf_repo or "/" not in hf_repo:
                return
            arch_family = str(raw.get("arch_family") or "auto").strip().lower() or "auto"
            max_pixels = max(200704, min(1003520, int(raw.get("max_pixels") or 602112)))
            raw_name = str(raw.get("label") or raw.get("name") or hf_repo.split("/")[-1]).strip()
            short_label = str(raw.get("short_label") or raw_name or "Custom 4-bit").strip()[:36]
            raw_slug = str(raw.get("id") or raw.get("slug") or hf_repo.replace("/", "_")).strip().lower()
            slug = re.sub(r"[^a-z0-9._-]+", "_", raw_slug).strip("._-")[:48] or "custom4b"
            reg[backend_key] = {
                "key": f"custom_hf4b_{slug}",
                "backend": backend_key,
                "engine": "transformers_4bit",
                "label": f"{raw_name}（Free T4 4-bit · FP16+SDPA）",
                "short_label": f"{short_label}（T4 4-bit）",
                "hf_repo_id": hf_repo,
                "repo": hf_repo,
                "arch_family": arch_family,
                "max_pixels": max_pixels,
                "thinking_mode": bool(raw.get("thinking_mode", False)),
                "use_gpu": True,
                "slug": slug,
                "custom": True,
            }
            return

        gguf_url = str(raw.get("gguf_url") or raw.get("hf_url") or "").strip()
        mmproj_url = str(raw.get("mmproj_url") or raw.get("mmproj_hf_url") or "").strip()
        if not (gguf_url.startswith(("http://", "https://")) and mmproj_url.startswith(("http://", "https://"))):
            return
        fname = str(raw.get("filename") or Path(urlparse(gguf_url).path).name or "custom_vision.gguf").strip()
        mmproj_fname = str(raw.get("mmproj_filename") or Path(urlparse(mmproj_url).path).name or "custom_mmproj.gguf").strip()
        handler_type = str(raw.get("handler_type") or "qwen25_vl").strip().lower()
        dev_str = str(raw.get("device") or "").strip().lower()
        use_gpu = (dev_str != "cpu") if dev_str else bool(raw.get("use_gpu", True))
        raw_name = str(raw.get("name") or raw.get("label") or Path(fname).stem).strip()
        short_label = str(raw.get("short_label") or raw_name or "Custom VLM").strip()[:36]
        hw_suffix = "Free T4 GPU" if use_gpu else "0-CCU CPU"
        label = str(raw.get("label") or f"{raw_name} 视觉导演（自定义 · {hw_suffix}）").strip()
        raw_slug = str(raw.get("id") or raw.get("slug") or Path(fname).stem).strip().lower()
        slug = re.sub(r"[^a-z0-9._-]+", "_", raw_slug).strip("._-")[:48] or "custom"
        reg[backend_key] = {
            "key": f"custom_vlm_{slug}",
            "backend": backend_key,
            "engine": "gguf",
            "label": label,
            "short_label": short_label,
            "handler_type": handler_type,
            "filename": fname,
            "hf_url": gguf_url,
            "gguf_url": gguf_url,
            "mmproj_filename": mmproj_fname,
            "mmproj_hf_url": mmproj_url,
            "mmproj_url": mmproj_url,
            "use_gpu": use_gpu,
            "slug": slug,
            "custom": True,
        }

    if isinstance(custom_vision_cfg, dict):
        _register_slot(custom_vision_cfg, "custom_local")
    for idx, slot in enumerate(custom_vision_models or []):
        if not isinstance(slot, dict):
            continue
        raw_id = re.sub(r"[^a-z0-9_-]+", "_", str(slot.get("id") or f"slot{idx + 1}").strip().lower()).strip("_-")
        b_key = f"custom_{raw_id or f'slot{idx + 1}'}"
        _register_slot(slot, b_key)
    return reg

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

class AuxJobsMixin:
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


    def _select_idle_free_account(self, free_account: str = "auto") -> str:
        """Select a Free-only account for 0-CCU CPU workloads, avoiding busy, active-runtime, cooldown, and 412 accounts."""
        acc_data = self.adapter.list_accounts(refresh_usage=False) if hasattr(self.adapter, "list_accounts") else {}
        rt_data = self.adapter.list_runtimes(sync_remote=False) if hasattr(self.adapter, "list_runtimes") else {}
        raw_accts = acc_data.get("accounts") if isinstance(acc_data, dict) else []
        raw_rts = rt_data.get("runtimes") if isinstance(rt_data, dict) else []

        free_accts: List[str] = []
        restricted_accts: set = set()
        now_utc = datetime.now(timezone.utc)
        for item in (raw_accts or []):
            if not isinstance(item, dict):
                continue
            name = str(item.get("account") or item.get("name") or "").strip()
            if not name:
                continue
            tier = str(item.get("tier") or "free").lower()
            if tier != "free":
                continue
            free_accts.append(name)
            if item.get("blocked_412") or str(item.get("status") or "").lower() in {"cooldown", "blocked_412", "412"}:
                restricted_accts.add(name)
            cds = item.get("cooldowns")
            if isinstance(cds, dict):
                for until_val in cds.values():
                    if isinstance(until_val, (int, float)) and float(until_val) > 0:
                        restricted_accts.add(name)
                        break
                    if isinstance(until_val, str) and until_val.strip():
                        try:
                            dt = datetime.fromisoformat(until_val.strip().replace("Z", "+00:00"))
                            if dt.tzinfo is None:
                                dt = dt.replace(tzinfo=timezone.utc)
                            if (dt - now_utc).total_seconds() > 0:
                                restricted_accts.add(name)
                                break
                        except ValueError:
                            continue

        if not free_accts:
            raise ValueError("未检测到已绑定的 Free 账号，无法执行 0-CCU 免费 CPU 导演编排（严禁使用 Pro 账号）。")

        req_acct = str(free_account or "auto").strip()
        if req_acct and req_acct != "auto":
            if req_acct not in free_accts:
                raise ValueError(f"账号 {req_acct} 不是 Free 账号，0-CCU 导演编排仅允许使用 Free 账号（严禁使用 Pro 账号）。")
            return req_acct

        busy_accts = {
            str(r.get("account") or "").strip()
            for r in (raw_rts or [])
            if isinstance(r, dict) and r.get("account")
        }
        with self._lock:
            for j in self._jobs.values():
                if j.get("state") in {"running", "waiting_gpu", "awaiting_anchor", "awaiting_storyboard"}:
                    for a in (j.get("accounts") or []):
                        busy_accts.add(str(a))
                gw = j.get("gpu_wait")
                if isinstance(gw, dict):
                    for a412 in (gw.get("blocked_412_accounts") or []):
                        if a412:
                            restricted_accts.add(str(a412))

        ideal_free = [a for a in free_accts if a not in busy_accts and a not in restricted_accts]
        if ideal_free:
            return ideal_free[0]
        not_busy_free = [a for a in free_accts if a not in busy_accts]
        if not_busy_free:
            return not_busy_free[0]
        raise ValueError("当前所有 Free 账号均在执行任务中，请等待任一账号空闲后再启动 0-CCU CPU 导演（避免误抢视频会话）。")


    def _director_cache_file(self) -> Path:
        return self.jobs_dir.parent / "director_cache.json"

    def _build_director_cache_key(
        self,
        *,
        director_mode: str,
        idea: str,
        existing_scene_lock: str,
        existing_acts: Sequence[str],
        lint_issues: Sequence[str] = (),
        duration_sec: int,
        pacing_mode: str,
        model_key: str,
        compute_mode: str,
        use_storyboard: bool,
    ) -> str:
        import hashlib
        payload = {
            "v": 3,
            "mode": str(director_mode or "generate").strip().lower(),
            "idea": str(idea or "").strip(),
            "lock": str(existing_scene_lock or "").strip(),
            "acts": [str(a or "").strip() for a in (existing_acts or [])],
            "issues": [str(x or "").strip() for x in (lint_issues or [])],
            "dur": int(duration_sec),
            "pm": str(pacing_mode or "narrative").strip().lower(),
            "mk": str(model_key or "qwen3_4b_abliterated").strip(),
            "cm": str(compute_mode or "free").strip().lower(),
            "sb": bool(use_storyboard),
        }
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:24]

    def _read_director_cache(self, cache_key: str) -> Optional[Dict[str, Any]]:
        cf = self._director_cache_file()
        with self._lock:
            if not cf.is_file():
                return None
            try:
                data = json.loads(cf.read_text(encoding="utf-8-sig"))
                if isinstance(data, dict) and isinstance(data.get(cache_key), dict):
                    entry = data[cache_key]
                    if isinstance(entry.get("acts"), list) and entry.get("acts"):
                        return dict(entry)
            except Exception:
                return None
        return None

    def _write_director_cache(self, cache_key: str, result_obj: Dict[str, Any]) -> None:
        cf = self._director_cache_file()
        with self._lock:
            try:
                data: Dict[str, Any] = {}
                if cf.is_file():
                    raw = json.loads(cf.read_text(encoding="utf-8-sig"))
                    if isinstance(raw, dict):
                        data = raw
                entry = dict(result_obj)
                entry["cached_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
                data[cache_key] = entry
                if len(data) > 50:
                    keys_sorted = sorted(
                        data.keys(),
                        key=lambda k: str((data.get(k) or {}).get("cached_at") or ""),
                    )
                    for old_k in keys_sorted[: len(data) - 50]:
                        data.pop(old_k, None)
                atomic_write_json(cf, data)
            except Exception:
                pass

    def start_director_suggest_job(
        self,
        *,
        idea: str,
        duration_sec: int = 15,
        pacing_mode: str = "narrative",
        model_key: str = "qwen3_4b_abliterated",
        free_account: str = "auto",
        existing_scene_lock: str = "",
        existing_acts: Optional[Sequence[str]] = None,
        lint_issues: Optional[Sequence[str]] = None,
        compute_mode: str = "free",
        use_storyboard: bool = False,
        director_mode: str = "generate",
        bypass_cache: bool = False,
        drive_cache: bool = True,
        drive_cache_account: str = "auto",
        drive_check_updates: bool = True,
    ) -> Dict[str, Any]:
        """Spin up a 0-CCU Free CPU runtime (or instant local cache hit) to generate/optimize a storyboard script."""
        clean_acts = [str(a or "").strip() for a in (existing_acts or []) if str(a or "").strip()]
        clean_lock_in = str(existing_scene_lock or "").strip()
        clean_issues = [str(x or "").strip() for x in (lint_issues or []) if str(x or "").strip()]
        dm_clean = "optimize" if (str(director_mode or "").strip().lower() == "optimize" or (clean_acts and not str(idea or "").strip())) else "generate"
        clean_idea = str(idea or "").strip()
        if not clean_idea and dm_clean == "optimize" and (clean_lock_in or clean_acts):
            clean_idea = "基于当前剧本草稿优化动作连贯性、镜头衔接与防冻结表现"
        if not clean_idea:
            raise ValueError("请先输入创意想法或分镜梗概。")
        with self._lock:
            for existing_j in self._jobs.values():
                if existing_j.get("job_type") == "director_suggest" and existing_j.get("state") in {"running", "waiting_gpu"}:
                    raise ValueError(f"当前已有正在执行的 AI 导演任务（{existing_j.get('job_id')}），请等待完成或先点击「停止导演任务」。")

        m_key = model_key if model_key in DIRECTOR_MODELS else "qwen3_4b_abliterated"
        m_cfg = DIRECTOR_MODELS[m_key]
        dur_key = str(duration_sec) if str(duration_sec) in DURATION_MAP else "15"
        dur_sec = int(DURATION_MAP[dur_key]["seconds"])
        pm_key = (pacing_mode or "narrative").strip().lower()
        pm_cfg = PACING_MODES.get(pm_key) or PACING_MODES["narrative"]
        pm_key = str(pm_cfg["key"])
        cm_clean = str(compute_mode or "free").strip().lower()
        if cm_clean not in {"free", "pro", "hybrid"}:
            cm_clean = "free"
        plan = (pm_cfg.get("plans") or {}).get(dur_key) or {"acts": DURATION_MAP[dur_key]["acts"], "beats_per_act": 4 if dur_sec >= 15 else 1}
        num_acts = max(1, int(plan.get("acts") or 1))
        beats_per_act = max(1, int(plan.get("beats_per_act") or 1))

        cache_key = self._build_director_cache_key(
            director_mode=dm_clean,
            idea=clean_idea,
            existing_scene_lock=clean_lock_in,
            existing_acts=clean_acts,
            lint_issues=clean_issues,
            duration_sec=dur_sec,
            pacing_mode=pm_key,
            model_key=m_key,
            compute_mode=cm_clean,
            use_storyboard=bool(use_storyboard),
        )
        cached_hit = None if bypass_cache else self._read_director_cache(cache_key)
        if cached_hit is not None:
            job_id = f"director_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
            job_dir = self.jobs_dir / job_id
            for sub in ("input", "output", "live"):
                (job_dir / sub).mkdir(parents=True, exist_ok=True)
            cached_res = dict(cached_hit)
            cached_res["cached"] = True
            cached_res["elapsed_sec"] = 0.0
            cached_res.setdefault("duration_sec", dur_sec)
            cached_res.setdefault("pacing_mode", pm_key)
            cached_res.setdefault("num_acts", num_acts)
            cached_res.setdefault("beats_per_act", beats_per_act)
            job_cached: Dict[str, Any] = {
                "job_id": job_id,
                "job_type": "director_suggest",
                "title": f"0-CCU AI导演 ({dur_sec}s · {pm_key} · 缓存)",
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "phase": "director",
                "state": "completed",
                "progress_pct": 100.0,
                "status_text": f"⚡ 命中本地剧本缓存（0 秒 · 0 算力 · {len(cached_res.get('acts') or [])} 段）",
                "mode": "free",
                "accounts": [],
                "account_tiers": {},
                "gpu": "CACHE",
                "high_mem": False,
                "duration_sec": dur_sec,
                "pacing_mode": pm_key,
                "num_acts": num_acts,
                "beats_per_act": beats_per_act,
                "frames_per_act": int(plan.get("frames_per_act") or 360),
                "preset_key": m_key,
                "preset_label": str(m_cfg["label"]),
                "director_idea": clean_idea,
                "director_mode": dm_clean,
                "director_model_key": m_key,
                "director_model_label": str(m_cfg["label"]),
                "existing_scene_lock": clean_lock_in,
                "existing_acts": clean_acts,
                "lint_issues": clean_issues,
                "director_compute_mode": cm_clean,
                "director_use_storyboard": bool(use_storyboard),
                "director_cache_key": cache_key,
                "director_result": cached_res,
                "acts": [],
                "audition": {"video_url": "", "mp4_path": "", "frames": []},
                "final_output": {"filename": "", "path": "", "url": "", "duration_sec": 0.0, "bytes": 0},
                "active_runtime": None,
                "touched_pro_sessions": [],
                "warm_lease": {"active": False, "account": "", "session_name": "", "gpu": "", "high_mem": False, "expires_at": 0.0, "remaining_sec": 0},
                "keepalive": {"active": False, "count": 0, "last_at": ""},
                "pro_countdown_sec": 0,
                "goal_mode": False,
                "logs": [f"[{time.strftime('%H:%M:%S')}] ⚡ 命中本地 CPU AI 剧本缓存（key={cache_key[:8]}，0 秒返回，未占用任何云端算力）。"],
                "error": "",
            }
            with self._lock:
                self._jobs[job_id] = job_cached
                self._cancel_events[job_id] = threading.Event()
                self._retry_events[job_id] = threading.Event()
                self._save_job_locked(job_cached)
            return self.get_job(job_id) or job_cached

        chosen_acct = self._select_idle_free_account(free_account=free_account)

        job_id = f"director_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        job_dir = self.jobs_dir / job_id
        for sub in ("input", "output", "live"):
            (job_dir / sub).mkdir(parents=True, exist_ok=True)

        job: Dict[str, Any] = {
            "job_id": job_id,
            "job_type": "director_suggest",
            "title": f"0-CCU AI导演 ({dur_sec}s · {pm_key})",
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "phase": "director",
            "state": "running",
            "progress_pct": 2.0,
            "status_text": f"🎬 正在使用 Free 账号 {chosen_acct} 启动 0-CCU 纯 CPU 导演编排（{m_cfg['label']}）...",
            "mode": "free",
            "accounts": [chosen_acct],
            "account_tiers": {chosen_acct: "free"},
            "gpu": "CPU",
            "high_mem": False,
            "duration_sec": dur_sec,
            "pacing_mode": pm_key,
            "num_acts": num_acts,
            "beats_per_act": beats_per_act,
            "frames_per_act": int(plan.get("frames_per_act") or 360),
            "preset_key": m_key,
            "preset_label": str(m_cfg["label"]),
            "director_idea": clean_idea,
            "director_mode": dm_clean,
            "director_model_key": m_key,
            "director_model_label": str(m_cfg["label"]),
            "existing_scene_lock": clean_lock_in,
            "existing_acts": clean_acts,
            "lint_issues": clean_issues,
            "director_compute_mode": cm_clean,
            "director_use_storyboard": bool(use_storyboard),
            "director_cache_key": cache_key,
            "drive_cache": bool(drive_cache),
            "drive_cache_account": (drive_cache_account or "auto").strip() or "auto",
            "drive_cache_resolved_account": "",
            "drive_check_updates": bool(drive_check_updates),
            "director_result": None,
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
            target=self._run_director_suggest_worker,
            args=(job_id,),
            name=f"h3-director-{job_id}",
            daemon=True,
        )
        with self._lock:
            self._worker_threads[job_id] = th
        th.start()
        return self.get_job(job_id) or job


    def _run_director_suggest_worker(self, job_id: str) -> None:
        job = self.get_job(job_id)
        if not job:
            return
        cancel_ev = self._cancel_events.get(job_id) or threading.Event()
        job_dir = self.jobs_dir / job_id
        acct = str((job.get("accounts") or [""])[0])
        sess = f"h3-director-{job_id[-6:]}"
        remote_base = f"content/h3_jobs/{job_id}/director"
        idea = str(job.get("director_idea") or "")
        duration_sec = int(job.get("duration_sec") or 15)
        pacing_mode = str(job.get("pacing_mode") or "narrative")
        num_acts = int(job.get("num_acts") or 1)
        beats_per_act = int(job.get("beats_per_act") or 4)
        model_key = str(job.get("director_model_key") or "qwen3_4b_abliterated")
        model_label = str(job.get("director_model_label") or DIRECTOR_MODELS.get(model_key, {}).get("label") or model_key)
        existing_scene_lock = str(job.get("existing_scene_lock") or "")
        existing_acts = list(job.get("existing_acts") or [])
        lint_issues = list(job.get("lint_issues") or [])
        dir_compute_mode = str(job.get("director_compute_mode") or "free")
        dir_use_storyboard = bool(job.get("director_use_storyboard", False))
        dir_mode = str(job.get("director_mode") or "generate")
        dir_cache_key = str(job.get("director_cache_key") or "")
        use_drive = bool(job.get("drive_cache", True))
        cache_acct = str(job.get("drive_cache_account") or "auto")
        check_updates = bool(job.get("drive_check_updates", True))
        cpu_attempted = False
        t0 = time.monotonic()

        try:
            self._log(job_id, f"🆓 [{acct}] 正在连接 Free CPU 运行时（gpu=None, high_mem=False, 0 CCU）...")
            cpu_attempted = True
            for _conn_try in range(2):
                try:
                    self.adapter.exec_code(
                        account=acct,
                        session_name=sess,
                        code="import pathlib; pathlib.Path('/content/h3_bin').mkdir(parents=True, exist_ok=True); print('cpu_ready')",
                        gpu=None,
                        high_mem=False,
                        auto_create=True,
                        timeout_sec=120.0,
                    )
                    break
                except Exception as conn_exc:
                    if _conn_try >= 1 or not _is_transient_rpc_error(str(conn_exc)):
                        raise
                    self._log(job_id, f"⚠️ [{acct}] 连接 Free CPU 运行时瞬态波动，重试中：{conn_exc}")
                    if cancel_ev.wait(min(2.0, max(0.05, float(getattr(self, "drive_upload_poll_sec", 4.0)) * 0.5))):
                        raise InterruptedError("AI 导演任务已取消")
            self._record_touched_session(job_id, acct, sess, "free")
            with self._lock:
                j_rt = self._jobs.get(job_id)
                if j_rt:
                    j_rt["active_runtime"] = {"account": acct, "session_name": sess, "mode": "free"}
                    self._save_job_locked(j_rt)

            self._call_with_transient_retry(
                job_id,
                acct,
                "上传导演脚本",
                lambda: self.adapter.upload_file(
                    account=acct,
                    session_name=sess,
                    local_path=self.remote_worker_path,
                    remote_path="content/h3_bin/remote_worker.py",
                ),
                cancel_ev,
            )

            remote_auth_abs = ""
            if use_drive:
                try:
                    remote_auth_abs, _ = self._prepare_ephemeral_drive_auth(
                        job_id=job_id,
                        acct=acct,
                        sess=sess,
                        remote_auth_rel=f"{remote_base}/.drive_director_auth.json",
                        cache_account=cache_acct,
                        local_scratch_dir=job_dir / "input",
                        cancel_ev=cancel_ev,
                        step_tag="director",
                    )
                except Exception as drv_exc:
                    self._log(job_id, f"⚠️ 未能获取 Drive 凭据，将直接从 HF 拉取导演模型：{drv_exc}")
                    remote_auth_abs = ""

            remote_status = f"/{remote_base}/director_status.json"
            remote_output = f"/{remote_base}/director_output.json"
            remote_log = f"/{remote_base}/director.log"
            cmd_args = [
                "/usr/bin/python3",
                "-u",
                "/content/h3_bin/remote_worker.py",
                "--director-suggest",
                f"--idea={idea}",
                "--duration-sec",
                str(duration_sec),
                "--pacing-mode",
                pacing_mode,
                "--num-acts",
                str(num_acts),
                "--beats-per-act",
                str(beats_per_act),
                "--model-key",
                model_key,
                f"--existing-scene-lock={existing_scene_lock}",
                f"--existing-acts-json={json.dumps(existing_acts, ensure_ascii=False)}",
                f"--lint-issues-json={json.dumps(lint_issues, ensure_ascii=False)}",
                "--compute-mode",
                dir_compute_mode,
                "--director-mode",
                dir_mode,
                "--director-dir",
                "/content/h3_director",
                "--status",
                remote_status,
                "--output",
                remote_output,
            ]
            if dir_use_storyboard:
                cmd_args.append("--use-storyboard")
            if remote_auth_abs:
                cmd_args.extend(["--drive-auth", remote_auth_abs])
            if not check_updates:
                cmd_args.append("--no-check-updates")

            launch_code = (
                "import pathlib, subprocess\n"
                f"st_p = pathlib.Path({remote_status!r})\n"
                f"out_p = pathlib.Path({remote_output!r})\n"
                "st_p.parent.mkdir(parents=True, exist_ok=True)\n"
                "st_p.unlink(missing_ok=True)\n"
                "out_p.unlink(missing_ok=True)\n"
                f"log_f = open({remote_log!r}, 'w', encoding='utf-8')\n"
                f"cmd = {cmd_args!r}\n"
                "proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)\n"
                "print(f'LAUNCHED:{proc.pid}')\n"
            )
            l_res = self._call_with_transient_retry(
                job_id,
                acct,
                "启动 0-CCU 导演进程",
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
                f"out_p = pathlib.Path({remote_output!r})\n"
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
                "out_data = None\n"
                "if out_p.is_file():\n"
                "    try:\n        out_data = json.loads(out_p.read_text(encoding='utf-8-sig'))\n"
                "    except Exception:\n        out_data = None\n"
                "print(json.dumps({'alive': alive, 'status': st, 'output': out_data}, ensure_ascii=False))\n"
            )

            deadline = time.monotonic() + 1800.0
            dir_result: Optional[Dict[str, Any]] = None
            consecutive_poll_errs = 0
            while time.monotonic() < deadline:
                if cancel_ev.is_set() or self._shutting_down:
                    raise InterruptedError("AI 导演任务已取消")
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
                    self._log(job_id, f"⚠️ 导演轮询瞬态异常（第 {consecutive_poll_errs} 次）：{poll_exc}")
                    if consecutive_poll_errs >= 5:
                        raise RuntimeError(f"导演任务轮询连续失败：{poll_exc}") from poll_exc
                    if cancel_ev.wait(min(self.drive_upload_poll_sec, 3.0)):
                        raise InterruptedError("AI 导演任务已取消")
                    continue

                p_out = str((p_res or {}).get("stdout") or "").strip()
                p_obj: Dict[str, Any] = {}
                if p_out:
                    with contextlib.suppress(Exception):
                        p_obj = json.loads(p_out.splitlines()[-1])
                st = p_obj.get("status") if isinstance(p_obj.get("status"), dict) else {}
                out_obj = p_obj.get("output") if isinstance(p_obj.get("output"), dict) else None
                if out_obj is not None:
                    dir_result = out_obj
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
                    if dir_result is None and isinstance(st.get("result"), dict):
                        dir_result = dict(st["result"])
                    break
                if stage == "failed":
                    raise RuntimeError(str(st.get("error") or "CPU AI 导演推理失败"))
                if not p_obj.get("alive", True) and pid > 0:
                    if dir_result is None and isinstance(st.get("result"), dict):
                        dir_result = dict(st["result"])
                    break
                if cancel_ev.wait(min(self.drive_upload_poll_sec, 4.0)):
                    raise InterruptedError("AI 导演任务已取消")

            if not isinstance(dir_result, dict) or not isinstance(dir_result.get("acts"), list):
                read_out_res = self.adapter.exec_code(
                    account=acct,
                    session_name=sess,
                    code=f"import pathlib; p = pathlib.Path({remote_output!r}); print(p.read_text(encoding='utf-8-sig') if p.is_file() else '')",
                    gpu=None,
                    high_mem=False,
                    auto_create=False,
                    timeout_sec=30.0,
                )
                raw_out_txt = str((read_out_res or {}).get("stdout") or "").strip()
                if raw_out_txt:
                    with contextlib.suppress(Exception):
                        parsed_out = json.loads(raw_out_txt)
                        if isinstance(parsed_out, dict):
                            dir_result = parsed_out

            if not isinstance(dir_result, dict) or not isinstance(dir_result.get("acts"), list):
                raise RuntimeError("未获取到 AI 导演生成的分镜结果 JSON。")

            final_director_result: Dict[str, Any] = {
                "scene_lock": str(dir_result.get("scene_lock") or "").strip(),
                "acts": [str(a or "").strip() for a in (dir_result.get("acts") or [])],
                "act_envs": [str(e or "").strip() for e in (dir_result.get("act_envs") or [])],
                "soundscape": str(dir_result.get("soundscape") or "").strip(),
                "degraded_acts": [int(x) for x in (dir_result.get("degraded_acts") or []) if str(x).isdigit()],
                "duration_sec": duration_sec,
                "pacing_mode": pacing_mode,
                "num_acts": num_acts,
                "beats_per_act": beats_per_act,
                "model_key": str(dir_result.get("model_key") or model_key),
                "model_label": str(dir_result.get("model_label") or model_label),
                "elapsed_sec": round(float(dir_result.get("elapsed_sec") or (time.monotonic() - t0)), 1),
                "cached": False,
                "director_mode": dir_mode,
            }
            if dir_result.get("drive_cache_path"):
                final_director_result["drive_cache_path"] = str(dir_result["drive_cache_path"])
            try:
                from .prompt_engine import lint_prompts as _lint_prompts
                final_director_result["lint"] = _lint_prompts(
                    final_director_result["scene_lock"],
                    final_director_result["acts"],
                    pacing_mode=pacing_mode,
                    preset_key="balanced",
                    seam_mode="continuous" if (dir_compute_mode != "pro" and not dir_use_storyboard) else "",
                    use_storyboard=dir_use_storyboard,
                )
            except Exception:
                pass
            if dir_cache_key:
                self._write_director_cache(dir_cache_key, final_director_result)

            with self._lock:
                j = self._jobs[job_id]
                j["director_result"] = final_director_result
                j["state"] = "completed"
                j["progress_pct"] = 100.0
                j["status_text"] = (
                    f"✅ 0-CCU AI 导演分镜已生成（{len(final_director_result['acts'])} 段 · "
                    f"{final_director_result['model_label']} · {final_director_result['elapsed_sec']}s）"
                )
                self._save_job_locked(j)
            self._log(job_id, "✅ 0-CCU AI 导演分镜生成完成，已持久化并释放 Free CPU 运行时。")
        except InterruptedError:
            self._log(job_id, "🛑 0-CCU AI 导演任务已取消。")
            with self._lock:
                j = self._jobs.get(job_id)
                if j:
                    j["state"] = "cancelled"
                    j["status_text"] = "AI 导演任务已取消"
                    self._save_job_locked(j)
        except Exception as exc:
            self._log(job_id, f"❌ 0-CCU AI 导演失败：{exc}")
            with self._lock:
                j = self._jobs.get(job_id)
                if j:
                    j["state"] = "failed"
                    j["error"] = str(exc)
                    j["status_text"] = f"AI 导演失败：{exc}"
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

    @staticmethod
    def _decode_vision_ref_images(
        ref_images: Sequence[Tuple[str, bytes]],
    ) -> Tuple[List[Image.Image], str]:
        valid_items = [(str(fn or f"img_{i+1}.jpg"), bytes(raw)) for i, (fn, raw) in enumerate(ref_images or []) if raw]
        if not valid_items:
            raise ValueError("请至少上传 1 张参考图片用于看图构思。")
        if len(valid_items) > 24:
            raise ValueError("看图构思最多支持 24 张参考图。")

        hasher = hashlib.sha256()
        pil_imgs: List[Image.Image] = []
        for idx, (fname, raw) in enumerate(valid_items):
            hasher.update(f"{idx}:{len(raw)}:".encode("utf-8"))
            hasher.update(raw)
            try:
                with Image.open(io.BytesIO(raw)) as im_raw:
                    im = ImageOps.exif_transpose(im_raw).convert("RGB")
                    pil_imgs.append(im.copy())
            except Exception as exc:
                raise ValueError(f"第 {idx + 1} 张图片（{fname}）无法解析：{exc}") from exc
        return pil_imgs, hasher.hexdigest()[:24]

    @staticmethod
    def _resize_vision_aligned_28(
        im: Image.Image,
        max_side: int,
        *,
        max_pixels: int = 0,
    ) -> Image.Image:
        out = im.copy()
        out.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        w, h = out.size
        if max_pixels > 0 and (w * h) > max_pixels:
            scale = math.sqrt(max_pixels / float(w * h))
            w = max(28, int(w * scale))
            h = max(28, int(h * scale))
        w28 = max(28, (w // 28) * 28)
        h28 = max(28, (h // 28) * 28)
        if (w28, h28) != out.size:
            out = out.resize((w28, h28), Image.Resampling.LANCZOS)
        return out

    @staticmethod
    def _render_vision_contact_sheet(
        pil_imgs: Sequence[Image.Image],
        out_path: Path,
        *,
        start_index: int = 1,
        max_canvas: int = 896,
        quality: int = 85,
    ) -> None:
        n_imgs = len(pil_imgs)
        if n_imgs <= 4:
            cols = 2
        elif n_imgs <= 9:
            cols = 3
        elif n_imgs <= 16:
            cols = 4
        else:
            cols = 6

        rows = math.ceil(n_imgs / cols)
        pad = 8
        header_h = 22
        tile_w = max(96, (max_canvas - pad * (cols + 1)) // cols)
        tile_img_h = max(84, int(round(tile_w * 0.78)))
        cell_h = header_h + tile_img_h
        canvas_w = cols * tile_w + (cols + 1) * pad
        canvas_h = rows * cell_h + (rows + 1) * pad
        if canvas_h > max_canvas:
            avail_img_total = max(rows * 60, max_canvas - pad * (rows + 1) - rows * header_h)
            scale = min(1.0, avail_img_total / float(max(1, rows * tile_img_h)))
            tile_w = max(80, int(tile_w * scale))
            tile_img_h = max(60, int(tile_img_h * scale))
            cell_h = header_h + tile_img_h
            canvas_w = cols * tile_w + (cols + 1) * pad
            canvas_h = rows * cell_h + (rows + 1) * pad

        sheet = Image.new("RGB", (canvas_w, canvas_h), (20, 22, 28))
        draw = ImageDraw.Draw(sheet)
        for idx, im in enumerate(pil_imgs):
            r = idx // cols
            c = idx % cols
            x0 = pad + c * (tile_w + pad)
            y0 = pad + r * (cell_h + pad)
            draw.rectangle([x0, y0, x0 + tile_w, y0 + header_h], fill=(12, 14, 20))
            badge = f"#{start_index + idx}"
            draw.text((x0 + 8, y0 + 5), badge, fill=(245, 248, 255))
            img_y0 = y0 + header_h
            draw.rectangle([x0, img_y0, x0 + tile_w, img_y0 + tile_img_h], fill=(15, 17, 23))
            contained = ImageOps.contain(im, (tile_w, tile_img_h), method=Image.Resampling.LANCZOS)
            ox = x0 + (tile_w - contained.width) // 2
            oy = img_y0 + (tile_img_h - contained.height) // 2
            sheet.paste(contained, (ox, oy))

        out_path.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(out_path, format="JPEG", quality=quality)

    @staticmethod
    def _prepare_vision_input_image(
        ref_images: Sequence[Tuple[str, bytes]],
        out_path: Path,
    ) -> Tuple[int, str]:
        """Resize 1 image (<=448px) or stitch 2-24 images into a numbered contact sheet (<=768/896px) without portrait cropping."""
        pil_imgs, sha24 = AuxJobsMixin._decode_vision_ref_images(ref_images)
        n_imgs = len(pil_imgs)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if n_imgs == 1:
            im0 = pil_imgs[0]
            im0.thumbnail((448, 448), Image.Resampling.LANCZOS)
            im0.save(out_path, format="JPEG", quality=85)
            return 1, sha24

        max_canvas = 768 if n_imgs <= 6 else 896
        AuxJobsMixin._render_vision_contact_sheet(
            pil_imgs,
            out_path,
            start_index=1,
            max_canvas=max_canvas,
            quality=85,
        )
        return n_imgs, sha24

    @staticmethod
    def _prepare_vision_inputs(
        ref_images: Sequence[Tuple[str, bytes]],
        out_dir: Path,
        *,
        use_gpu: bool = False,
    ) -> Tuple[int, str, List[Path]]:
        """Prepare CPU single/contact-sheet input or GPU high-res / native multi-image / 1280px sheets."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        if not use_gpu:
            single_path = out_dir / "vision_input.jpg"
            n_imgs, sha24 = AuxJobsMixin._prepare_vision_input_image(ref_images, single_path)
            return n_imgs, sha24, [single_path]

        pil_imgs, sha24 = AuxJobsMixin._decode_vision_ref_images(ref_images)
        n_imgs = len(pil_imgs)
        if n_imgs == 1:
            im0 = AuxJobsMixin._resize_vision_aligned_28(pil_imgs[0], 1008, max_pixels=650_000)
            p0 = out_dir / "vision_input.jpg"
            im0.save(p0, format="JPEG", quality=90)
            return 1, sha24, [p0]

        if n_imgs <= 6:
            out_paths: List[Path] = []
            for idx, im in enumerate(pil_imgs):
                im_r = AuxJobsMixin._resize_vision_aligned_28(im, 560)
                p_i = out_dir / f"vision_input_{idx + 1:02d}.jpg"
                im_r.save(p_i, format="JPEG", quality=88)
                out_paths.append(p_i)
            return n_imgs, sha24, out_paths

        if n_imgs <= 12:
            p_sheet = out_dir / "vision_input_sheet_01.jpg"
            AuxJobsMixin._render_vision_contact_sheet(
                pil_imgs,
                p_sheet,
                start_index=1,
                max_canvas=1280,
                quality=88,
            )
            return n_imgs, sha24, [p_sheet]

        mid = math.ceil(n_imgs / 2)
        p_sheet1 = out_dir / "vision_input_sheet_01.jpg"
        p_sheet2 = out_dir / "vision_input_sheet_02.jpg"
        AuxJobsMixin._render_vision_contact_sheet(
            pil_imgs[:mid],
            p_sheet1,
            start_index=1,
            max_canvas=1280,
            quality=88,
        )
        AuxJobsMixin._render_vision_contact_sheet(
            pil_imgs[mid:],
            p_sheet2,
            start_index=mid + 1,
            max_canvas=1280,
            quality=88,
        )
        return n_imgs, sha24, [p_sheet1, p_sheet2]

    def _build_vision_director_cache_key(
        self,
        *,
        images_sha256: str,
        image_count: int,
        multi_ref_mode: str,
        num_acts: int,
        beats_per_act: int,
        duration_sec: int,
        pacing_mode: str,
        compute_mode: str,
        user_hint: str,
        model_key: str = "",
        custom_fp: str = "",
    ) -> str:
        payload: Dict[str, Any] = {
            "v": 1,
            "kind": "vision",
            "img_sha": str(images_sha256 or ""),
            "img_n": int(image_count),
            "mr": str(multi_ref_mode or "single").strip().lower(),
            "acts": int(num_acts),
            "bpa": int(beats_per_act),
            "dur": int(duration_sec),
            "pm": str(pacing_mode or "fast_cut").strip().lower(),
            "cm": str(compute_mode or "free").strip().lower(),
            "hint": str(user_hint or "").strip(),
            "mk": str(model_key or VISION_DIRECTOR_MODEL["key"]),
        }
        if str(custom_fp or "").strip():
            payload["cfp"] = str(custom_fp).strip()
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:24]

    def start_vision_director_job(
        self,
        *,
        ref_images: Sequence[Tuple[str, bytes]],
        multi_ref_mode: str = "chain",
        duration_sec: int = 15,
        pacing_mode: str = "fast_cut",
        compute_mode: str = "free",
        user_hint: str = "",
        vision_backend: str = "cpu_3b",
        custom_vision_cfg: Optional[Dict[str, Any]] = None,
        custom_vision_models: Optional[Sequence[Dict[str, Any]]] = None,
        free_account: str = "auto",
        bypass_cache: bool = False,
        drive_cache: bool = True,
        drive_cache_account: str = "auto",
        drive_check_updates: bool = True,
    ) -> Dict[str, Any]:
        """Spin up a 0-Pro-CCU vision director (CPU 3B, Free T4 7B, or custom_local) from 1-24 uploaded images."""
        with self._lock:
            for existing_j in self._jobs.values():
                if existing_j.get("job_type") == "director_suggest" and existing_j.get("state") in {"running", "waiting_gpu"}:
                    raise ValueError(f"当前已有正在执行的 AI 导演任务（{existing_j.get('job_id')}），请等待完成或先点击「停止导演任务」。")

        registry = build_vision_director_registry(
            custom_vision_cfg=custom_vision_cfg,
            custom_vision_models=custom_vision_models,
        )
        vb_clean = str(vision_backend or "cpu_3b").strip().lower() or "cpu_3b"
        if vb_clean not in registry:
            raise ValueError(f"不支持或未启用的视觉导演后端：{vb_clean}（可用：{', '.join(registry.keys())}）")
        m_cfg = registry[vb_clean]
        use_gpu = bool(m_cfg.get("use_gpu", False))
        short_label = str(m_cfg.get("short_label") or ("Free T4 7B" if use_gpu else "CPU 3B"))

        job_id = f"vdirector_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        job_dir = self.jobs_dir / job_id
        for sub in ("input", "output", "live"):
            (job_dir / sub).mkdir(parents=True, exist_ok=True)

        n_imgs, img_sha, vision_input_paths = self._prepare_vision_inputs(
            ref_images,
            job_dir / "input",
            use_gpu=use_gpu,
        )
        vision_img_path = vision_input_paths[0]

        cm_clean = str(compute_mode or "free").strip().lower()
        if cm_clean not in {"free", "pro", "hybrid"}:
            cm_clean = "free"

        dur_key = str(duration_sec) if str(duration_sec) in DURATION_MAP else "15"
        plan_dur_sec = int(DURATION_MAP[dur_key]["seconds"])
        pm_req = (pacing_mode or "fast_cut").strip().lower()
        pm_cfg = PACING_MODES.get(pm_req) or PACING_MODES["fast_cut"]
        plan_pm_key = str(pm_cfg["key"])
        plan = (pm_cfg.get("plans") or {}).get(dur_key) or {"acts": DURATION_MAP[dur_key]["acts"], "beats_per_act": 1}
        plan_num_acts = max(1, int(plan.get("acts") or 1))
        plan_beats = max(1, int(plan.get("beats_per_act") or 1))

        if n_imgs >= 2:
            mr_clean = "pairs" if str(multi_ref_mode or "").strip().lower() == "pairs" else "chain"
            natural_acts = max(1, min(12, (n_imgs // 2) if mr_clean == "pairs" else (n_imgs - 1)))
            if plan_dur_sec > natural_acts * 5:
                dur_sec = plan_dur_sec
                num_acts = plan_num_acts
                beats_per_act = plan_beats
                pm_key = plan_pm_key
            else:
                num_acts = natural_acts
                beats_per_act = 1
                pm_key = "fast_cut"
                dur_sec = num_acts * 5
        else:
            mr_clean = "single"
            dur_sec = plan_dur_sec
            pm_key = plan_pm_key
            num_acts = plan_num_acts
            beats_per_act = plan_beats

        custom_fp = ""
        persisted_custom_cfg: Optional[Dict[str, Any]] = None
        if vb_clean == "custom_local" or vb_clean.startswith("custom_"):
            persisted_custom_cfg = dict(m_cfg)
            eng = str(m_cfg.get("engine") or "gguf")
            hf_repo = str(m_cfg.get("hf_repo_id") or "")
            gguf_u = str(m_cfg.get("gguf_url") or m_cfg.get("hf_url") or "")
            mmproj_u = str(m_cfg.get("mmproj_url") or m_cfg.get("mmproj_hf_url") or "")
            h_type = str(m_cfg.get("handler_type") or "qwen25_vl")
            arch_f = str(m_cfg.get("arch_family") or "auto")
            max_px = int(m_cfg.get("max_pixels") or 0)
            th_m = bool(m_cfg.get("thinking_mode", False))
            custom_fp = hashlib.sha256(
                f"{eng}|{hf_repo}|{gguf_u}|{mmproj_u}|{use_gpu}|{h_type}|{arch_f}|{max_px}|{th_m}".encode("utf-8")
            ).hexdigest()[:12]

        clean_hint = str(user_hint or "").strip()
        cache_key = self._build_vision_director_cache_key(
            images_sha256=img_sha,
            image_count=n_imgs,
            multi_ref_mode=mr_clean,
            num_acts=num_acts,
            beats_per_act=beats_per_act,
            duration_sec=dur_sec,
            pacing_mode=pm_key,
            compute_mode=cm_clean,
            user_hint=clean_hint,
            model_key=str(m_cfg["key"]),
            custom_fp=custom_fp,
        )
        cached_hit = None if bypass_cache else self._read_director_cache(cache_key)
        if cached_hit is not None:
            cached_res = dict(cached_hit)
            cached_res["cached"] = True
            cached_res["elapsed_sec"] = 0.0
            cached_res["image_count"] = n_imgs
            cached_res["multi_ref_mode"] = mr_clean
            cached_res.setdefault("vision_backend", vb_clean)
            cached_res.setdefault("duration_sec", dur_sec)
            cached_res.setdefault("pacing_mode", pm_key)
            cached_res.setdefault("num_acts", num_acts)
            cached_res.setdefault("beats_per_act", beats_per_act)
            job_cached: Dict[str, Any] = {
                "job_id": job_id,
                "job_type": "director_suggest",
                "title": f"{short_label} 视觉导演 ({n_imgs}图 · {num_acts}幕 · 缓存)",
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "phase": "director",
                "state": "completed",
                "progress_pct": 100.0,
                "status_text": f"⚡ 命中本地看图剧本缓存（0 秒 · 0 算力 · {short_label} · {n_imgs} 图 → {len(cached_res.get('acts') or [])} 幕）",
                "mode": "free",
                "accounts": [],
                "account_tiers": {},
                "gpu": "CACHE",
                "high_mem": False,
                "vision_backend": vb_clean,
                "duration_sec": dur_sec,
                "pacing_mode": pm_key,
                "num_acts": num_acts,
                "beats_per_act": beats_per_act,
                "frames_per_act": 121 if beats_per_act == 1 else 360,
                "preset_key": str(m_cfg["key"]),
                "preset_label": str(m_cfg["label"]),
                "director_idea": clean_hint or f"看图构思（{n_imgs}张 · {mr_clean}）",
                "director_mode": "vision",
                "director_model_key": str(m_cfg["key"]),
                "director_model_label": str(m_cfg["label"]),
                "director_compute_mode": cm_clean,
                "director_cache_key": cache_key,
                "vision_image_count": n_imgs,
                "vision_multi_ref_mode": mr_clean,
                "vision_images_sha256": img_sha,
                "vision_input_path": str(vision_img_path),
                "vision_input_paths": [str(p) for p in vision_input_paths],
                "vision_custom_cfg": persisted_custom_cfg,
                "director_result": cached_res,
                "acts": [],
                "audition": {"video_url": "", "mp4_path": "", "frames": []},
                "final_output": {"filename": "", "path": "", "url": "", "duration_sec": 0.0, "bytes": 0},
                "active_runtime": None,
                "touched_pro_sessions": [],
                "warm_lease": {"active": False, "account": "", "session_name": "", "gpu": "", "high_mem": False, "expires_at": 0.0, "remaining_sec": 0},
                "keepalive": {"active": False, "count": 0, "last_at": ""},
                "pro_countdown_sec": 0,
                "goal_mode": False,
                "logs": [f"[{time.strftime('%H:%M:%S')}] ⚡ 命中本地视觉导演缓存（{short_label}，key={cache_key[:8]}，0 秒返回）。"],
                "error": "",
            }
            with self._lock:
                self._jobs[job_id] = job_cached
                self._cancel_events[job_id] = threading.Event()
                self._retry_events[job_id] = threading.Event()
                self._save_job_locked(job_cached)
            return self.get_job(job_id) or job_cached

        chosen_acct = self._select_idle_free_account(free_account=free_account)
        job: Dict[str, Any] = {
            "job_id": job_id,
            "job_type": "director_suggest",
            "title": f"{short_label} 视觉导演 ({n_imgs}图 · {num_acts}幕)",
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "phase": "director",
            "state": "running",
            "progress_pct": 2.0,
            "status_text": (
                f"👁️ 正在用 Free 账号 {chosen_acct} 启动 {short_label} 视觉导演（{n_imgs} 图 → {num_acts} 幕）..."
            ),
            "mode": "free",
            "accounts": [chosen_acct],
            "account_tiers": {chosen_acct: "free"},
            "gpu": "T4" if use_gpu else "CPU",
            "high_mem": False,
            "vision_backend": vb_clean,
            "duration_sec": dur_sec,
            "pacing_mode": pm_key,
            "num_acts": num_acts,
            "beats_per_act": beats_per_act,
            "frames_per_act": 121 if beats_per_act == 1 else 360,
            "preset_key": str(m_cfg["key"]),
            "preset_label": str(m_cfg["label"]),
            "director_idea": clean_hint,
            "director_mode": "vision",
            "director_model_key": str(m_cfg["key"]),
            "director_model_label": str(m_cfg["label"]),
            "director_compute_mode": cm_clean,
            "director_cache_key": cache_key,
            "vision_image_count": n_imgs,
            "vision_multi_ref_mode": mr_clean,
            "vision_images_sha256": img_sha,
            "vision_input_path": str(vision_img_path),
            "vision_input_paths": [str(p) for p in vision_input_paths],
            "vision_custom_cfg": persisted_custom_cfg,
            "drive_cache": bool(drive_cache),
            "drive_cache_account": (drive_cache_account or "auto").strip() or "auto",
            "drive_cache_resolved_account": "",
            "drive_check_updates": bool(drive_check_updates),
            "director_result": None,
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
            target=self._run_vision_director_worker,
            args=(job_id,),
            name=f"h3-vdirector-{job_id}",
            daemon=True,
        )
        with self._lock:
            self._worker_threads[job_id] = th
        th.start()
        return self.get_job(job_id) or job

    def _run_vision_director_worker(self, job_id: str) -> None:
        job = self.get_job(job_id)
        if not job:
            return
        cancel_ev = self._cancel_events.get(job_id) or threading.Event()
        job_dir = self.jobs_dir / job_id
        acct = str((job.get("accounts") or [""])[0])
        sess = f"h3-vdir-{job_id[-6:]}"
        remote_base = f"content/h3_jobs/{job_id}/director"
        n_imgs = int(job.get("vision_image_count") or 1)
        mr_mode = str(job.get("vision_multi_ref_mode") or "single")
        num_acts = int(job.get("num_acts") or 1)
        beats_per_act = int(job.get("beats_per_act") or 1)
        duration_sec = int(job.get("duration_sec") or 15)
        pacing_mode = str(job.get("pacing_mode") or "fast_cut")
        compute_mode = str(job.get("director_compute_mode") or "free")
        user_hint = str(job.get("director_idea") or "")
        custom_cfg = job.get("vision_custom_cfg") if isinstance(job.get("vision_custom_cfg"), dict) else None
        vb_clean = str(job.get("vision_backend") or "cpu_3b").strip().lower() or "cpu_3b"
        registry = build_vision_director_registry(custom_cfg)
        if vb_clean in registry:
            m_cfg = registry[vb_clean]
        elif vb_clean.startswith("custom_") and isinstance(custom_cfg, dict):
            m_cfg = dict(custom_cfg)
        else:
            vb_clean = "cpu_3b"
            m_cfg = VISION_DIRECTOR_MODEL
        target_gpu: Optional[str] = "T4" if bool(m_cfg.get("use_gpu", False)) else None
        backend_label = str(m_cfg.get("short_label") or m_cfg.get("label") or vb_clean)
        dir_cache_key = str(job.get("director_cache_key") or "")
        img_sha = str(job.get("vision_images_sha256") or "")
        use_drive = bool(job.get("drive_cache", True))
        cache_acct = str(job.get("drive_cache_account") or "auto")
        check_updates = bool(job.get("drive_check_updates", True))
        raw_img_paths = job.get("vision_input_paths")
        if isinstance(raw_img_paths, list) and raw_img_paths:
            local_img_paths = [Path(str(p)) for p in raw_img_paths if str(p or "").strip()]
        else:
            local_img_paths = [Path(str(job.get("vision_input_path") or (job_dir / "input" / "vision_input.jpg")))]
        local_spec_path = job_dir / "input" / "vision_spec.json"
        spec_payload: Dict[str, Any] = {
            "image_count": n_imgs,
            "multi_ref_mode": mr_mode,
            "num_acts": num_acts,
            "beats_per_act": beats_per_act,
            "duration_sec": duration_sec,
            "pacing_mode": pacing_mode,
            "compute_mode": compute_mode,
            "user_hint": user_hint,
        }
        if vb_clean.startswith("custom_") and isinstance(custom_cfg, dict):
            spec_payload["custom_model"] = dict(custom_cfg)
        atomic_write_json(local_spec_path, spec_payload)
        cpu_attempted = False
        t0 = time.monotonic()

        try:
            hw_label = f"{backend_label} Free T4 运行时（gpu=T4, 0 Pro CCU）" if target_gpu else f"{backend_label} Free CPU 运行时（gpu=None, 0 CCU）"
            self._log(job_id, f"🆓 [{acct}] 正在连接 {hw_label} 执行视觉导演...")
            cpu_attempted = True
            connected = False
            for _conn_try in range(2):
                try:
                    self.adapter.exec_code(
                        account=acct,
                        session_name=sess,
                        code=f"import pathlib; pathlib.Path('/content/h3_bin').mkdir(parents=True, exist_ok=True); pathlib.Path('/{remote_base}').mkdir(parents=True, exist_ok=True); print('rt_ready')",
                        gpu=target_gpu,
                        high_mem=False,
                        auto_create=True,
                        timeout_sec=120.0,
                    )
                    connected = True
                    break
                except Exception as conn_exc:
                    if target_gpu == "T4" and (_conn_try >= 1 or not _is_transient_rpc_error(str(conn_exc))):
                        self._log(job_id, f"⚠️ [{acct}] Free T4 不可用（{conn_exc}），自动降级为 0-CCU Free CPU 3B 视觉导演...")
                        fallback_m_cfg = VISION_DIRECTOR_MODEL
                        vb_clean = "cpu_3b"
                        target_gpu = None
                        m_cfg = fallback_m_cfg
                        backend_label = str(fallback_m_cfg.get("short_label") or "CPU 3B")
                        if img_sha:
                            dir_cache_key = self._build_vision_director_cache_key(
                                images_sha256=img_sha,
                                image_count=n_imgs,
                                multi_ref_mode=mr_mode,
                                num_acts=num_acts,
                                beats_per_act=beats_per_act,
                                duration_sec=duration_sec,
                                pacing_mode=pacing_mode,
                                compute_mode=compute_mode,
                                user_hint=user_hint,
                                model_key=str(fallback_m_cfg["key"]),
                            )
                        else:
                            dir_cache_key = ""
                        with self._lock:
                            j_fb = self._jobs.get(job_id)
                            if j_fb:
                                j_fb["vision_backend"] = "cpu_3b"
                                j_fb["gpu"] = "CPU"
                                j_fb["director_model_key"] = str(fallback_m_cfg["key"])
                                j_fb["director_model_label"] = str(fallback_m_cfg["label"])
                                j_fb["director_cache_key"] = dir_cache_key
                                j_fb["title"] = f"{backend_label} 视觉导演 ({n_imgs}图 · {num_acts}幕)"
                                j_fb["status_text"] = "⚠️ Free T4 暂不可用，已自动降级为 0-CCU CPU 3B 看图构思..."
                                self._save_job_locked(j_fb)
                        break
                    if _conn_try >= 1 or not _is_transient_rpc_error(str(conn_exc)):
                        raise
                    self._log(job_id, f"⚠️ [{acct}] 连接 {hw_label} 瞬态波动，重试中：{conn_exc}")
                    if cancel_ev.wait(min(2.0, max(0.05, float(getattr(self, "drive_upload_poll_sec", 4.0)) * 0.5))):
                        raise InterruptedError("视觉导演任务已取消")
            if not connected:
                self._call_with_transient_retry(
                    job_id,
                    acct,
                    "连接降级 CPU 运行时",
                    lambda: self.adapter.exec_code(
                        account=acct,
                        session_name=sess,
                        code=f"import pathlib; pathlib.Path('/content/h3_bin').mkdir(parents=True, exist_ok=True); pathlib.Path('/{remote_base}').mkdir(parents=True, exist_ok=True); print('cpu_fallback_ready')",
                        gpu=None,
                        high_mem=False,
                        auto_create=True,
                        timeout_sec=120.0,
                    ),
                    cancel_ev,
                )
            self._record_touched_session(job_id, acct, sess, "free")
            with self._lock:
                j_rt = self._jobs.get(job_id)
                if j_rt:
                    j_rt["active_runtime"] = {"account": acct, "session_name": sess, "mode": "free"}
                    self._save_job_locked(j_rt)

            upload_items: List[Tuple[str, Path, str]] = [
                ("上传导演脚本", self.remote_worker_path, "content/h3_bin/remote_worker.py"),
                ("上传视觉规格", local_spec_path, f"{remote_base}/vision_spec.json"),
            ]
            remote_img_abs_list: List[str] = []
            for idx_img, lp_img in enumerate(local_img_paths):
                r_fname = lp_img.name or f"vision_input_{idx_img + 1:02d}.jpg"
                r_rel = f"{remote_base}/{r_fname}"
                upload_items.append((f"上传视觉输入图 #{idx_img + 1}", lp_img, r_rel))
                remote_img_abs_list.append(f"/{r_rel}")

            for tag, lp, rp in upload_items:
                self._call_with_transient_retry(
                    job_id,
                    acct,
                    tag,
                    lambda _lp=lp, _rp=rp: self.adapter.upload_file(
                        account=acct,
                        session_name=sess,
                        local_path=_lp,
                        remote_path=_rp,
                    ),
                    cancel_ev,
                )

            remote_auth_abs = ""
            if use_drive:
                try:
                    remote_auth_abs, _ = self._prepare_ephemeral_drive_auth(
                        job_id=job_id,
                        acct=acct,
                        sess=sess,
                        remote_auth_rel=f"{remote_base}/.drive_vdir_auth.json",
                        cache_account=cache_acct,
                        local_scratch_dir=job_dir / "input",
                        cancel_ev=cancel_ev,
                        step_tag="vdirector",
                    )
                except Exception as drv_exc:
                    self._log(job_id, f"⚠️ 未能获取 Drive 凭据，将直连 HF 拉取视觉模型：{drv_exc}")
                    remote_auth_abs = ""

            remote_spec = f"/{remote_base}/vision_spec.json"
            remote_img = remote_img_abs_list[0]
            remote_status = f"/{remote_base}/vdir_status.json"
            remote_output = f"/{remote_base}/vdir_output.json"
            remote_log = f"/{remote_base}/vdir.log"
            cmd_args = [
                "/usr/bin/python3",
                "-u",
                "/content/h3_bin/remote_worker.py",
                "--vision-director-suggest",
                "--spec",
                remote_spec,
                "--image",
                remote_img,
                "--images-json",
                json.dumps(remote_img_abs_list, ensure_ascii=False),
                "--director-dir",
                "/content/h3_director",
                "--status",
                remote_status,
                "--output",
                remote_output,
                "--vision-backend",
                vb_clean,
            ]
            if remote_auth_abs:
                cmd_args.extend(["--drive-auth", remote_auth_abs])
            if not check_updates:
                cmd_args.append("--no-check-updates")

            launch_code = (
                "import pathlib, subprocess\n"
                f"st_p = pathlib.Path({remote_status!r})\n"
                f"out_p = pathlib.Path({remote_output!r})\n"
                "st_p.parent.mkdir(parents=True, exist_ok=True)\n"
                "st_p.unlink(missing_ok=True)\n"
                "out_p.unlink(missing_ok=True)\n"
                f"log_f = open({remote_log!r}, 'w', encoding='utf-8')\n"
                f"proc = subprocess.Popen({cmd_args!r}, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)\n"
                "print(f'LAUNCHED:{proc.pid}')\n"
            )
            l_res = self._call_with_transient_retry(
                job_id,
                acct,
                "启动视觉导演进程",
                lambda: self.adapter.exec_code(
                    account=acct,
                    session_name=sess,
                    code=launch_code,
                    gpu=target_gpu,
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
                f"out_p = pathlib.Path({remote_output!r})\n"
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
                "out_data = None\n"
                "if out_p.is_file():\n"
                "    try:\n        out_data = json.loads(out_p.read_text(encoding='utf-8-sig'))\n"
                "    except Exception:\n        out_data = None\n"
                "print(json.dumps({'alive': alive, 'status': st, 'output': out_data}, ensure_ascii=False))\n"
            )

            deadline = time.monotonic() + 1800.0
            dir_result: Optional[Dict[str, Any]] = None
            consecutive_poll_errs = 0
            while time.monotonic() < deadline:
                if cancel_ev.is_set() or self._shutting_down:
                    raise InterruptedError("视觉导演任务已取消")
                try:
                    p_res = self.adapter.exec_code(
                        account=acct,
                        session_name=sess,
                        code=poll_code,
                        gpu=target_gpu,
                        high_mem=False,
                        auto_create=False,
                        timeout_sec=35.0,
                    )
                    consecutive_poll_errs = 0
                except Exception as poll_exc:
                    consecutive_poll_errs += 1
                    self._log(job_id, f"⚠️ 视觉导演轮询瞬态异常（第 {consecutive_poll_errs} 次）：{poll_exc}")
                    if consecutive_poll_errs >= 5:
                        raise RuntimeError(f"视觉导演轮询连续失败：{poll_exc}") from poll_exc
                    if cancel_ev.wait(min(self.drive_upload_poll_sec, 3.0)):
                        raise InterruptedError("视觉导演任务已取消")
                    continue

                p_out = str((p_res or {}).get("stdout") or "").strip()
                p_obj: Dict[str, Any] = {}
                if p_out:
                    with contextlib.suppress(Exception):
                        p_obj = json.loads(p_out.splitlines()[-1])
                st = p_obj.get("status") if isinstance(p_obj.get("status"), dict) else {}
                out_obj = p_obj.get("output") if isinstance(p_obj.get("output"), dict) else None
                if out_obj is not None:
                    dir_result = out_obj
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
                    if dir_result is None and isinstance(st.get("result"), dict):
                        dir_result = dict(st["result"])
                    break
                if stage == "failed":
                    raise RuntimeError(str(st.get("error") or f"{backend_label} 视觉导演推理失败"))
                if not p_obj.get("alive", True) and pid > 0:
                    if dir_result is None and isinstance(st.get("result"), dict):
                        dir_result = dict(st["result"])
                    break
                if cancel_ev.wait(min(self.drive_upload_poll_sec, 4.0)):
                    raise InterruptedError("视觉导演任务已取消")

            if not isinstance(dir_result, dict) or not isinstance(dir_result.get("acts"), list):
                raise RuntimeError("未获取到视觉导演生成的分镜结果 JSON。")

            final_director_result: Dict[str, Any] = {
                "scene_lock": str(dir_result.get("scene_lock") or "").strip(),
                "acts": [str(a or "").strip() for a in (dir_result.get("acts") or [])],
                "act_envs": [str(e or "").strip() for e in (dir_result.get("act_envs") or [])],
                "soundscape": str(dir_result.get("soundscape") or "").strip(),
                "degraded_acts": [int(x) for x in (dir_result.get("degraded_acts") or []) if str(x).isdigit()],
                "duration_sec": duration_sec,
                "pacing_mode": pacing_mode,
                "num_acts": num_acts,
                "beats_per_act": beats_per_act,
                "model_key": str(dir_result.get("model_key") or m_cfg["key"]),
                "model_label": str(dir_result.get("model_label") or m_cfg["label"]),
                "vision_backend": str(dir_result.get("vision_backend") or vb_clean),
                "gpu_offload": bool(dir_result.get("gpu_offload", False)),
                "elapsed_sec": round(float(dir_result.get("elapsed_sec") or (time.monotonic() - t0)), 1),
                "cached": False,
                "director_mode": "vision",
                "story_transitions": [str(t or "").strip() for t in (dir_result.get("story_transitions") or []) if str(t or "").strip()],
                "image_count": n_imgs,
                "multi_ref_mode": mr_mode,
            }
            if dir_result.get("truncated"):
                final_director_result["truncated"] = True
            if dir_result.get("drive_cache_path"):
                final_director_result["drive_cache_path"] = str(dir_result["drive_cache_path"])
            try:
                from .prompt_engine import lint_prompts as _lint_prompts
                final_director_result["lint"] = _lint_prompts(
                    final_director_result["scene_lock"],
                    final_director_result["acts"],
                    pacing_mode=pacing_mode,
                    preset_key="balanced",
                    seam_mode="continuous" if (mr_mode in {"single", "chain"} and compute_mode != "pro") else "hard_cut",
                    use_storyboard=(mr_mode in {"chain", "pairs"}),
                )
            except Exception:
                pass
            if dir_cache_key:
                self._write_director_cache(dir_cache_key, final_director_result)

            runtime_desc = "Free T4 运行时" if target_gpu else "Free CPU 运行时"
            with self._lock:
                j = self._jobs[job_id]
                j["director_result"] = final_director_result
                j["state"] = "completed"
                j["progress_pct"] = 100.0
                j["status_text"] = (
                    f"✅ {backend_label} 看图构思完成（{n_imgs} 图 → {len(final_director_result['acts'])} 幕 · "
                    f"{final_director_result['elapsed_sec']}s）"
                )
                self._save_job_locked(j)
            self._log(job_id, f"✅ {backend_label} 视觉导演构思完成，已缓存并释放 {runtime_desc}。")
        except InterruptedError:
            self._log(job_id, f"🛑 {backend_label} 视觉导演任务已取消。")
            with self._lock:
                j = self._jobs.get(job_id)
                if j:
                    j["state"] = "cancelled"
                    j["status_text"] = f"{backend_label} 视觉导演任务已取消"
                    self._save_job_locked(j)
        except Exception as exc:
            self._log(job_id, f"❌ {backend_label} 视觉导演失败：{exc}")
            with self._lock:
                j = self._jobs.get(job_id)
                if j:
                    j["state"] = "failed"
                    j["error"] = str(exc)
                    j["status_text"] = f"{backend_label} 视觉导演失败：{exc}"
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
