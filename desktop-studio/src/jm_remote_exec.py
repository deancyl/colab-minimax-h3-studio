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
from concurrent.futures import ThreadPoolExecutor, wait as futures_wait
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
        FreePoolCooldownPauseError,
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
        FreePoolCooldownPauseError,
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

class HybridFreeTimeoutError(FreePoolCooldownPauseError):
    """Raised when a hybrid compute_mode job exhausts its Free T4 short circuit-breaker budget."""

    def __init__(self, reason: str, *, rounds_tried: int = 0, elapsed_sec: float = 0.0) -> None:
        super().__init__(reason)
        self.rounds_tried = int(rounds_tried)
        self.elapsed_sec = float(elapsed_sec)
        self.reason = str(reason or "")


class RemoteExecMixin:
    def _call_with_transient_retry(
        self,
        job_id: str,
        acct: str,
        op_name: str,
        fn: Callable[[], Any],
        cancel_ev: threading.Event,
        *,
        max_attempts: int = 3,
        backoff_sec: float = 4.0,
    ) -> Any:
        for attempt in range(1, max_attempts + 1):
            try:
                return fn()
            except Exception as exc:
                msg = str(exc)
                code = str(getattr(exc, "code", "") or "")
                if attempt >= max_attempts or not _is_failover_error(msg, code):
                    raise
                self._log(job_id, f"⚠️ [{acct}] {op_name} 连接瞬断（第 {attempt}/{max_attempts} 次），原地重试...")
                with self._lock:
                    j_tr = self._jobs.get(job_id)
                    if j_tr:
                        gs_t = j_tr.setdefault("goal_stats", {})
                        gs_t["recoveries"] = int(gs_t.get("recoveries") or 0) + 1
                        gs_t["last_interrupt_reason"] = msg[:120]
                        self._save_job_locked(j_tr)
                if cancel_ev.wait(backoff_sec):
                    raise InterruptedError("任务已取消")


    def _execute_on_session(
        self,
        *,
        job_id: str,
        acct: str,
        sess: str,
        mode: str,
        gpu: str,
        high_mem: bool,
        step_tag: str,
        spec: Dict[str, Any],
        local_out_mp4: Path,
        uploads: Sequence[Tuple[Path, str]],
        cancel_ev: threading.Event,
        progress_span: Tuple[float, float] = (0.0, 24.5),
    ) -> Tuple[str, str]:
        self._record_touched_session(job_id, acct, sess, mode)
        remote_base = f"content/h3_jobs/{job_id}/{step_tag}"
        t_prep_0 = time.monotonic()
        self._call_with_transient_retry(
            job_id, acct, "上传推理脚本",
            lambda: self.adapter.upload_file(
                account=acct,
                session_name=sess,
                local_path=str(self.remote_worker_path),
                remote_path="content/h3_bin/remote_worker.py",
            ),
            cancel_ev,
        )
        t_prep_1 = time.monotonic()
        img_upload_count = 0
        for lpath, rpath in uploads:
            if lpath.is_file():
                img_upload_count += 1
                self._call_with_transient_retry(
                    job_id, acct, f"上传素材 {lpath.name}",
                    lambda lp=lpath, rp=rpath: self.adapter.upload_file(
                        account=acct,
                        session_name=sess,
                        local_path=str(lp),
                        remote_path=rp,
                    ),
                    cancel_ev,
                )
        t_prep_2 = time.monotonic()

        spec_local = local_out_mp4.parent / f".{step_tag}_spec.json"
        atomic_write_json(spec_local, spec)
        try:
            self._call_with_transient_retry(
                job_id, acct, "上传任务配置",
                lambda: self.adapter.upload_file(
                    account=acct,
                    session_name=sess,
                    local_path=str(spec_local),
                    remote_path=f"{remote_base}/spec.json",
                ),
                cancel_ev,
            )
        finally:
            with contextlib.suppress(OSError):
                spec_local.unlink()
        t_prep_3 = time.monotonic()

        remote_status = f"/{remote_base}/status.json"
        remote_output = f"/{remote_base}/output.mp4"
        remote_log = f"/{remote_base}/runner.log"
        remote_preview = f"/{remote_base}/live_preview.jpg"
        with self._lock:
            j = self._jobs.get(job_id)
            use_drive_cache = bool(j.get("drive_cache", False)) if j else False
            drive_cache_acct = str(j.get("drive_cache_account") or "auto") if j else "auto"
            prev_resolved_drive = str(j.get("drive_cache_resolved_account") or "").strip() if j else ""
            if drive_cache_acct == "auto" and prev_resolved_drive:
                drive_cache_acct = prev_resolved_drive
            if j:
                j["remote_preview_path"] = remote_preview
                self._save_job_locked(j)

        remote_drive_auth = ""
        resolved_drive_acct = ""
        t_drive_0 = time.monotonic()
        if use_drive_cache:
            remote_drive_auth, resolved_drive_acct = self._prepare_ephemeral_drive_auth(
                job_id=job_id,
                acct=acct,
                sess=sess,
                remote_auth_rel=f"{remote_base}/.drive_restore_auth.json",
                cache_account=drive_cache_acct,
                local_scratch_dir=local_out_mp4.parent,
                cancel_ev=cancel_ev,
                step_tag=step_tag,
            )
        t_drive_1 = time.monotonic()
        self._log(
            job_id,
            f"⏱️ [{step_tag}] 幕前准备耗时: "
            f"worker={int((t_prep_1 - t_prep_0) * 1000)}ms | "
            f"img({img_upload_count})={int((t_prep_2 - t_prep_1) * 1000)}ms | "
            f"spec={int((t_prep_3 - t_prep_2) * 1000)}ms | "
            f"drive_auth={int((t_drive_1 - t_drive_0) * 1000)}ms | "
            f"total={int((t_drive_1 - t_prep_0) * 1000)}ms",
        )
        active_drive_acct = resolved_drive_acct or drive_cache_acct

        launch_cmd_tail = (
            f", '--drive-auth', {remote_drive_auth!r}" if remote_drive_auth else ""
        )
        launch_code = (
            "import json, os, pathlib, subprocess, time\n"
            f"spec_p = pathlib.Path('/{remote_base}/spec.json')\n"
            f"stat_p = pathlib.Path('{remote_status}')\n"
            f"out_p = pathlib.Path('{remote_output}')\n"
            "existing = {}\n"
            "if stat_p.exists():\n"
            "    try: existing = json.loads(stat_p.read_text())\n"
            "    except Exception: existing = {}\n"
            "if existing.get('stage') == 'done' and out_p.is_file() and out_p.stat().st_size > 1024:\n"
            "    print(json.dumps({'reattached': True, 'stage': 'done'}))\n"
            "else:\n"
            "    alive_pid = None\n"
            "    old_pid = existing.get('pid')\n"
            "    if old_pid and existing.get('stage') in ('starting', 'installing', 'running'):\n"
            "        try:\n"
            "            os.kill(int(old_pid), 0)\n"
            "            alive_pid = int(old_pid)\n"
            "        except OSError:\n"
            "            alive_pid = None\n"
            "        if alive_pid is not None:\n"
            "            sp = pathlib.Path(f'/proc/{alive_pid}/stat')\n"
            "            if sp.is_file():\n"
            "                try:\n"
            "                    parts = sp.read_text(encoding='utf-8', errors='ignore').rsplit(')', 1)[-1].split()\n"
            "                    if parts and parts[0] == 'Z':\n"
            "                        alive_pid = None\n"
            "                except Exception:\n"
            "                    pass\n"
            "    if alive_pid is not None:\n"
            "        print(json.dumps({'pid': alive_pid, 'reattached': True, 'stage': existing.get('stage')}))\n"
            "    else:\n"
            f"        log_f = open('{remote_log}', 'w')\n"
            "        p = subprocess.Popen("
            "['/usr/bin/python3', '-u', '/content/h3_bin/remote_worker.py', "
            f"'--spec', str(spec_p), '--status', str(stat_p), '--output', str(out_p){launch_cmd_tail}], "
            "stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)\n"
            "        stat_p.write_text(json.dumps({'stage': 'starting', 'pid': p.pid, 'elapsed_sec': 0.0}))\n"
            "        time.sleep(1.5)\n"
            "        print(json.dumps({'pid': p.pid, 'poll': p.poll(), 'reattached': False}))\n"
        )
        launch_res = self._call_with_transient_retry(
            job_id, acct, "启动云端推理",
            lambda: self.adapter.exec_code(
                account=acct,
                session_name=sess,
                code=launch_code,
                gpu=gpu,
                high_mem=high_mem,
                auto_create=False,
                timeout_sec=60.0,
            ),
            cancel_ev,
        )
        reattached = False
        with contextlib.suppress(Exception):
            l_out = str((launch_res or {}).get("stdout") or "").strip()
            if l_out:
                reattached = bool(json.loads(l_out.splitlines()[-1]).get("reattached"))

        poll_interval = min(self.heartbeat_interval_sec, 25.0)
        if reattached:
            self._log(job_id, f"[{acct}] 已无损重新挂接云端进行中的推理进程，继续每 {max(1, int(round(poll_interval)))}s 轮询...")
        else:
            self._log(job_id, f"[{acct}] 云端生成已后台启动，每 {max(1, int(round(poll_interval)))}s 轮询进度与保活...")

        p_lo, p_hi = progress_span
        last_msg_logged = ""
        last_preview_mtime = 0.0
        consecutive_poll_errs = 0
        max_poll_errs = 5
        while not self._shutting_down:
            wait_gap = min(5.0, poll_interval) if consecutive_poll_errs > 0 else poll_interval
            if cancel_ev.wait(wait_gap):
                raise InterruptedError("任务已取消")
            with self._lock:
                j_cur = self._jobs.get(job_id)
                want_preview = bool(j_cur.get("auto_preview", True)) if j_cur else False
            poll_code = (
                "import base64, json, pathlib, os\n"
                f"stat_p = pathlib.Path('{remote_status}')\n"
                f"prev_p = pathlib.Path('{remote_preview}')\n"
                "data = {'stage': 'starting'}\n"
                "if stat_p.exists():\n"
                "    try: data = json.loads(stat_p.read_text(encoding='utf-8-sig'))\n"
                "    except Exception: data = {'stage': 'starting'}\n"
                "pid = data.get('pid')\n"
                "alive = True\n"
                "if pid and data.get('stage') not in ('done', 'failed'):\n"
                "    try: os.kill(int(pid), 0)\n"
                "    except OSError: alive = False\n"
                "    if alive:\n"
                "        sp = pathlib.Path(f'/proc/{int(pid)}/stat')\n"
                "        if sp.is_file():\n"
                "            try:\n"
                "                parts = sp.read_text(encoding='utf-8', errors='ignore').rsplit(')', 1)[-1].split()\n"
                "                if parts and parts[0] == 'Z': alive = False\n"
                "            except Exception:\n"
                "                pass\n"
                "data['pid_alive'] = alive\n"
                f"if {want_preview!r}:\n"
                "    p_frames = []\n"
                "    p_mt = 0.0\n"
                "    p_tot = 0\n"
                "    for _fi in range(4):\n"
                "        _fp = prev_p.parent / f'live_preview_{_fi}.jpg'\n"
                "        if _fp.is_file():\n"
                "            _fst = _fp.stat()\n"
                "            if 0 < _fst.st_size <= 90000 and p_tot + _fst.st_size <= 320000:\n"
                "                p_frames.append(_fp)\n"
                "                p_tot += _fst.st_size\n"
                "                if _fst.st_mtime > p_mt: p_mt = _fst.st_mtime\n"
                f"    if p_frames and p_mt > {last_preview_mtime!r}:\n"
                "        data['preview_frames_b64'] = [base64.b64encode(_fp.read_bytes()).decode('ascii') for _fp in p_frames]\n"
                "        data['preview_mtime'] = p_mt\n"
                "    elif prev_p.is_file():\n"
                "        st_p = prev_p.stat()\n"
                f"        if st_p.st_mtime > {last_preview_mtime!r} and 0 < st_p.st_size <= 120000:\n"
                "            data['preview_b64'] = base64.b64encode(prev_p.read_bytes()).decode('ascii')\n"
                "            data['preview_mtime'] = st_p.st_mtime\n"
                "print(json.dumps(data, ensure_ascii=False))\n"
            )
            try:
                res = self.adapter.exec_code(
                    account=acct,
                    session_name=sess,
                    code=poll_code,
                    auto_create=False,
                    timeout_sec=45.0,
                )
                if isinstance(res, dict) and res.get("ok") is False:
                    raise RuntimeError(str(res.get("error") or res.get("stderr") or "poll exec_code returned ok=False"))
                stdout = str((res or {}).get("stdout") or "").strip()
                st = json.loads(stdout.splitlines()[-1]) if stdout else {}
                if not isinstance(st, dict):
                    raise ValueError(f"poll returned non-dict json: {type(st).__name__}")
            except Exception as poll_exc:
                p_msg = str(poll_exc)
                p_code = str(getattr(poll_exc, "code", "") or "")
                is_parse_or_payload_err = isinstance(poll_exc, (json.JSONDecodeError, ValueError, RuntimeError))
                if _is_failover_error(p_msg, p_code) or is_parse_or_payload_err:
                    consecutive_poll_errs += 1
                    if consecutive_poll_errs < max_poll_errs:
                        p_low = p_msg.lower()
                        is_idle_drop = any(
                            tok in p_low
                            for tok in ("connection was lost", "remotedisconnected", "connection aborted", "broken pipe")
                        )
                        log_steps = (2, 4) if is_idle_drop else (1, 3)
                        if consecutive_poll_errs in log_steps:
                            self._log(
                                job_id,
                                f"🩺 [{acct}] 轮询连接瞬断 ({p_msg[:80]})，云端进程仍在后台运行，原地重连中（{consecutive_poll_errs}/{max_poll_errs}）...",
                            )
                        continue
                raise
            consecutive_poll_errs = 0
            stage = str(st.get("stage") or "running")
            msg = str(st.get("message") or "")
            step_pct = st.get("step_pct")
            prev_frames_b64 = st.get("preview_frames_b64")
            prev_b64 = str(st.get("preview_b64") or "")
            if isinstance(prev_frames_b64, list) and prev_frames_b64:
                with contextlib.suppress(Exception):
                    prev_mt = float(st.get("preview_mtime") or time.time())
                    raw_frames = [base64.b64decode(str(x)) for x in prev_frames_b64 if x]
                    if raw_frames:
                        self._save_live_preview_frames(job_id, raw_frames, prev_mt)
                        last_preview_mtime = prev_mt
            elif prev_b64:
                with contextlib.suppress(Exception):
                    prev_mt = float(st.get("preview_mtime") or time.time())
                    self._save_live_preview_bytes(job_id, base64.b64decode(prev_b64), prev_mt)
                    last_preview_mtime = prev_mt
            if msg or isinstance(step_pct, (int, float)):
                with self._lock:
                    j = self._jobs.get(job_id)
                    if j:
                        if msg:
                            j["status_text"] = f"[{acct}] {msg}"
                        if isinstance(step_pct, (int, float)) and step_pct > 0:
                            clamped = max(0.0, min(99.0, float(step_pct)))
                            mapped = round(p_lo + (p_hi - p_lo) * (clamped / 100.0), 1)
                            j["progress_pct"] = max(float(j.get("progress_pct") or 0.0), mapped)
                        self._save_job_locked(j)
                if msg and msg != last_msg_logged:
                    last_msg_logged = msg
                    self._log(job_id, f"[{acct}] {msg}")

            if stage == "done":
                out_imgs = list(st.get("output_images") or [])
                if int(spec.get("image_mode") or 0) > 0 and out_imgs:
                    local_out_mp4.parent.mkdir(parents=True, exist_ok=True)
                    batch_tasks_cnt = len(spec.get("batch_tasks") or []) if isinstance(spec.get("batch_tasks"), list) else 0
                    max_dl_imgs = min(32, max(4, batch_tasks_cnt, int(spec.get("batch_size") or 1)))
                    imgs_to_dl = out_imgs[:max_dl_imgs]
                    for idx_img, r_img in enumerate(imgs_to_dl):
                        r_img_clean = str(r_img).strip().lstrip("/")
                        dst_local = local_out_mp4.parent / f"still_{idx_img:02d}.png"
                        self._call_with_transient_retry(
                            job_id, acct, f"下载静图 {idx_img + 1}/{len(imgs_to_dl)}",
                            lambda rp=r_img_clean, lp=str(dst_local): self.adapter.download_file(
                                account=acct,
                                session_name=sess,
                                remote_path=rp,
                                local_path=lp,
                            ),
                            cancel_ev,
                        )
                    first_still = local_out_mp4.parent / "still_00.png"
                    if first_still.is_file() and first_still.resolve() != local_out_mp4.resolve():
                        shutil.copyfile(first_still, local_out_mp4)
                    self._cleanup_remote_step(job_id, acct, sess, remote_base)
                    return acct, sess
                try:
                    self._call_with_transient_retry(
                        job_id, acct, "下载成片",
                        lambda: self.adapter.download_file(
                            account=acct,
                            session_name=sess,
                            remote_path=f"{remote_base}/output.mp4",
                            local_path=str(local_out_mp4),
                        ),
                        cancel_ev,
                    )
                except Exception as dl_exc:
                    rescued = False
                    if use_drive_cache:
                        self._log(job_id, f"⚠️ Colab 直连下载失败 ({str(dl_exc)[:80]})，尝试从 Google Drive 云端断点抢救成片...")
                        rescued = self._try_resume_clip_from_drive(
                            job_id=job_id,
                            step_tag=step_tag,
                            local_out_mp4=local_out_mp4,
                            cache_account=active_drive_acct,
                            fallback_accounts=[prev_resolved_drive] if prev_resolved_drive else None,
                        )
                        if rescued:
                            self._log(job_id, f"☁️ 已从 Google Drive 断点续传成功抢救 {step_tag}.mp4！")
                    if not rescued:
                        raise
                if not local_out_mp4.is_file() or local_out_mp4.stat().st_size < 1024:
                    raise RuntimeError("下载的视频文件损坏或为空")
                if use_drive_cache:
                    self._sync_drive_cache_upload(
                        job_id=job_id,
                        acct=acct,
                        sess=sess,
                        remote_base=remote_base,
                        step_tag=step_tag,
                        cache_account=active_drive_acct,
                        local_scratch_dir=local_out_mp4.parent,
                        cancel_ev=cancel_ev,
                    )
                self._cleanup_remote_step(job_id, acct, sess, remote_base)
                return acct, sess

            if stage == "failed":
                code_err = str(st.get("code") or "REMOTE_FAILED")
                err_msg = str(st.get("error") or "远端执行失败")
                if code_err == "NO_GPU":
                    raise RuntimeError(f"NO_GPU::{err_msg}")
                raise RuntimeError(f"{code_err}: {err_msg}")

            if stage not in {"done", "failed"} and st.get("pid_alive") is False:
                raise RuntimeError("远端生成进程意外中止（可能 OOM 或被回收）")

        raise InterruptedError("任务已取消")


    def _cleanup_remote_step(self, job_id: str, acct: str, sess: str, remote_base: str) -> None:
        clean_base = str(remote_base or "").strip().strip("/")
        if not clean_base.startswith("content/h3_jobs/"):
            return
        target = f"/{clean_base}"
        try:
            self.adapter.exec_code(
                account=acct,
                session_name=sess,
                code=f"import shutil; shutil.rmtree({target!r}, ignore_errors=True)",
                auto_create=False,
                timeout_sec=20.0,
            )
        except Exception as exc:
            self._log(job_id, f"⚠️ 清理云端临时目录失败 ({target}，不影响成片): {exc}")


    def _try_adopt_pending_t4(
        self,
        job_id: str,
        acct: str,
        dead_sessions: set,
        *,
        session_name: str = "",
    ) -> Optional[Tuple[str, str]]:
        """Check if a timed-out assign actually succeeded on Colab and attach without re-assigning."""
        if not hasattr(self.adapter, "adopt_runtime"):
            return None
        sess_hint = str(session_name or "").strip() or f"h3-free-{job_id[-6:]}"
        try:
            res = self.adapter.adopt_runtime(account=acct, session_name=sess_hint, gpu="T4")
        except Exception:
            return None
        if not isinstance(res, dict) or not res.get("adopted"):
            return None
        sess = str(res.get("session_name") or sess_hint)
        if (acct, sess) in dead_sessions:
            return None
        try:
            self.adapter.exec_code(
                account=acct,
                session_name=sess,
                code="import pathlib; pathlib.Path('/content/h3_bin').mkdir(parents=True, exist_ok=True); print('ready')",
                gpu="T4",
                high_mem=False,
                auto_create=False,
                timeout_sec=45.0,
            )
            self._log(job_id, f"⚡ 探查到账号 {acct} 首次申请的 T4 已在远端就绪（{sess}），直接接管挂载，免二次申请冲突！")
            return acct, sess
        except Exception:
            dead_sessions.add((acct, sess))
            return None


    def _find_warm_free_t4(
        self,
        job_id: str,
        candidates: Sequence[str],
        auth_dead: set,
        dead_sessions: set,
        pending_assign_accts: Optional[set] = None,
        allow_remote_list: bool = True,
        session_epochs: Optional[Dict[str, int]] = None,
    ) -> Optional[Tuple[str, str]]:
        """Reuse an already-alive managed T4 runtime (or adopt a timed-out assign) to skip /assign."""
        if pending_assign_accts:
            for acct in list(candidates):
                if acct in pending_assign_accts and acct not in auth_dead:
                    ep_p = int((session_epochs or {}).get(acct, 0))
                    hint_p = f"h3-free-{job_id[-6:]}" if ep_p == 0 else f"h3-free-{job_id[-6:]}-e{ep_p}"
                    adopted = self._try_adopt_pending_t4(job_id, acct, dead_sessions, session_name=hint_p)
                    if adopted is not None:
                        pending_assign_accts.discard(acct)
                        return adopted
                    pending_assign_accts.discard(acct)
        job = self.get_job(job_id) or {}
        to_probe: List[Tuple[str, str]] = []
        rt = job.get("active_runtime")
        if isinstance(rt, dict) and rt.get("account") in candidates and rt.get("session_name"):
            to_probe.append((str(rt["account"]), str(rt["session_name"])))

        if allow_remote_list:
            with contextlib.suppress(Exception):
                recent_sync = (time.monotonic() - float(getattr(self, "_last_remote_rt_sync_mono", 0.0))) < 30.0
                if recent_sync:
                    rt_items = list(getattr(self, "_last_remote_rt_cache", []) or [])
                else:
                    rt_res = self.adapter.list_runtimes(sync_remote=True)
                    rt_items = list(rt_res.get("runtimes") or [] if isinstance(rt_res, dict) else [])
                for item in rt_items:
                    if not isinstance(item, dict):
                        continue
                    acct = str(item.get("account") or "")
                    sess = str(item.get("session_name") or "")
                    hw = str(item.get("hardware") or item.get("accelerator") or "").upper()
                    if acct in candidates and sess and ("T4" in hw or hw == "GPU"):
                        pair = (acct, sess)
                        if pair not in to_probe:
                            to_probe.append(pair)

        for acct, sess in to_probe:
            if acct in auth_dead or (acct, sess) in dead_sessions:
                continue
            try:
                self.adapter.exec_code(
                    account=acct,
                    session_name=sess,
                    code="import pathlib; pathlib.Path('/content/h3_bin').mkdir(parents=True, exist_ok=True); print('ready')",
                    gpu="T4",
                    high_mem=False,
                    auto_create=False,
                    timeout_sec=45.0,
                )
                self._log(job_id, f"⚡ 命中 Free 账号 {acct} 已存活的 T4 热实例（{sess}），零排队直连。")
                return acct, sess
            except Exception:
                dead_sessions.add((acct, sess))
        return None


    def _run_free_with_t4_preemption(
        self,
        *,
        job_id: str,
        step_tag: str,
        spec: Dict[str, Any],
        local_out_mp4: Path,
        uploads: Sequence[Tuple[Path, str]],
        cancel_ev: threading.Event,
        progress_span: Tuple[float, float] = (0.0, 24.5),
        max_rounds: Optional[int] = None,
        max_wait_sec: Optional[float] = None,
    ) -> Tuple[str, str]:
        job = self.get_job(job_id) or {}
        candidates = self._ordered_accounts(job)
        compute_mode = str(job.get("compute_mode") or job.get("mode") or "free").strip().lower()
        is_hybrid = compute_mode == "hybrid"
        policy_key = str(job.get("wait_policy") or "balanced_15m")
        goal_max_hours = float(job.get("goal_max_hours") or 0.0)
        if is_hybrid:
            # Hybrid short circuit-breaker: cap at 2 rounds / 180s by default and forbid persistent/goal infinite waits.
            eff_max_rounds: Optional[int] = int(max_rounds) if (max_rounds is not None and int(max_rounds) > 0) else 2
            eff_max_wait_sec = float(max_wait_sec) if (max_wait_sec is not None and float(max_wait_sec) > 0.0) else 180.0
        else:
            eff_max_rounds = int(max_rounds) if (max_rounds is not None and int(max_rounds) > 0) else None
            if max_wait_sec is not None and float(max_wait_sec) > 0.0:
                eff_max_wait_sec = float(max_wait_sec)
            else:
                eff_max_wait_sec = float((WAIT_POLICY_MAP.get(policy_key) or WAIT_POLICY_MAP["balanced_15m"])["max_wait_sec"])
                if bool(job.get("goal_mode")) and goal_max_hours > 0:
                    eff_max_wait_sec = goal_max_hours * 3600.0
        with self._lock:
            retry_ev = self._retry_events.setdefault(job_id, threading.Event())
            retry_ev.clear()

        wait_elapsed_sec = 0.0
        auth_dead: set = set()
        auth_strikes: Dict[str, int] = {}
        session_epochs: Dict[str, int] = {}
        dead_warm: set = set()
        rescued_warm: set = set()
        pending_assign_accts: set = set()
        cooldown_until: Dict[str, float] = {}
        err_kinds: Dict[str, str] = {}
        unavail_strikes: Dict[str, int] = {}
        empty_pool_rounds = 0
        round_num = 0
        total_attempts = 0
        last_err_text = ""

        while not self._shutting_down:
            if cancel_ev.is_set():
                raise InterruptedError("任务已取消")

            round_num += 1
            if bool(job.get("goal_mode")):
                with self._lock:
                    j_gr = self._jobs.get(job_id)
                    if j_gr:
                        gs_f = j_gr.setdefault("goal_stats", {})
                        gs_f["gpu_wait_rounds"] = int(gs_f.get("gpu_wait_rounds") or 0) + 1
                        self._save_job_locked(j_gr)
            round_probe_start = time.monotonic()
            with self._lock:
                j_pre = self._jobs.get(job_id)
                if j_pre:
                    j_pre["status_text"] = f"🔎 第 {round_num} 轮：正在预检 {len(candidates)} 个 Free 账号运行态与资格..."
                    j_pre["gpu_wait"] = {
                        "round": round_num,
                        "attempts": total_attempts,
                        "next_retry_sec": 0,
                        "last_reason": last_err_text[:180],
                        "blocked_412_accounts": sorted(a for a, k in err_kinds.items() if k == "too_many" and a not in auth_dead),
                    }
                    self._save_job_locked(j_pre)
            won_pair = self._find_warm_free_t4(
                job_id,
                candidates,
                auth_dead,
                dead_warm,
                pending_assign_accts,
                allow_remote_list=(round_num == 1),
                session_epochs=session_epochs,
            )
            now_mono = time.monotonic()
            # Query-first eligibility check (zero side-effect GET /tun/m/ccu-info):
            # - Probe candidate accounts concurrently so slow/unreachable networks don't stall serially.
            eligible_to_grab: List[str] = []
            throttled_by_query: List[str] = []
            cooled_by_state: List[str] = []
            if not won_pair:
                probe_fn = getattr(self.adapter, "probe_account_eligibility", None)
                probe_results: Dict[str, Any] = {}
                probe_targets = [a for a in list(candidates) if a not in auth_dead]
                if callable(probe_fn) and len(probe_targets) > 1:
                    def _safe_probe(acct_name: str) -> Any:
                        try:
                            return probe_fn(acct_name, gpu="T4")
                        except Exception:
                            return None
                    with ThreadPoolExecutor(max_workers=min(4, len(probe_targets))) as pool:
                        futs = {a: pool.submit(_safe_probe, a) for a in probe_targets}
                        for a, fut in futs.items():
                            try:
                                probe_results[a] = fut.result()
                            except Exception:
                                probe_results[a] = None
                elif callable(probe_fn) and len(probe_targets) == 1:
                    try:
                        probe_results[probe_targets[0]] = probe_fn(probe_targets[0], gpu="T4")
                    except Exception:
                        probe_results[probe_targets[0]] = None

                for a in probe_targets:
                    in_cd = cooldown_until.get(a, 0.0) > now_mono
                    if callable(probe_fn):
                        info = probe_results.get(a)
                        if isinstance(info, dict) and info.get("ok"):
                            if not info.get("gpu_eligible", True):
                                throttled_by_query.append(a)
                                err_kinds[a] = "quota"
                                cooldown_until[a] = now_mono + min(60.0, self.t4_quota_cooldown_sec)
                                continue
                            if int(info.get("assignments_count") or 0) > 0:
                                ep_a = int(session_epochs.get(a, 0))
                                hint_a = f"h3-free-{job_id[-6:]}" if ep_a == 0 else f"h3-free-{job_id[-6:]}-e{ep_a}"
                                adopted = self._try_adopt_pending_t4(job_id, a, dead_warm, session_name=hint_a)
                                if adopted is not None:
                                    won_pair = adopted
                                    self._log(job_id, f"🏆 账号 {adopted[0]} 已有远端 T4 就绪，直接接管挂载！")
                                    break
                                err_kinds[a] = "too_many"
                                cooldown_until[a] = now_mono + self.t4_too_many_cooldown_sec
                                cooled_by_state.append(a)
                                continue
                            if in_cd and (
                                err_kinds.get(a) in {"forbidden_transient", "quota"}
                                or int(unavail_strikes.get(a, 0)) >= 2
                            ):
                                cooled_by_state.append(a)
                                continue
                            # Confirmed eligible & idle by live read-only query -> clear transient/412 cooldown and grab!
                            cooldown_until[a] = 0.0
                            err_kinds.pop(a, None)
                            eligible_to_grab.append(a)
                            continue
                    if not in_cd:
                        eligible_to_grab.append(a)
                    else:
                        cooled_by_state.append(a)

            ready_accts = list(eligible_to_grab)
            if not ready_accts and won_pair is None and not throttled_by_query and not cooled_by_state:
                ready_accts = [a for a in candidates if a not in auth_dead]

            if not won_pair and not ready_accts and all(a in auth_dead for a in candidates):
                raise RuntimeError("所选 Free 账号 Google 授权均已失效，请重新绑定后再试。")

            if not won_pair and not ready_accts and throttled_by_query:
                last_err_text = f"只读查询显示 {', '.join(throttled_by_query)} 当前暂不可申请 T4（限流观察中）"
                self._log(job_id, f"🔎 第 {round_num} 轮只读预检：{last_err_text}，暂不盲打 /assign，继续观察...")
            elif not won_pair and not ready_accts and cooled_by_state:
                last_err_text = f"账号 {', '.join(cooled_by_state)} 当前处于冷却期（412/503/限流退避），暂不盲打 /assign"
                self._log(job_id, f"🧊 第 {round_num} 轮：{last_err_text}，继续冷却观察...")

            timed_out_this_round: List[str] = []
            if not won_pair and ready_accts:
                with self._lock:
                    j = self._jobs.get(job_id)
                    if j:
                        j["status_text"] = (
                            f"🔍 第 {round_num} 轮正在错峰探针抢占 Free T4（{', '.join(ready_accts)} · 先到先得，仅保留 1 张卡）..."
                            if len(ready_accts) > 1
                            else f"🔍 第 {round_num} 轮正在探测 Free T4（{ready_accts[0]}）..."
                        )
                        self._save_job_locked(j)
                self._log(
                    job_id,
                    f"🔍 第 {round_num} 轮{'错峰竞速' if len(ready_accts) > 1 else '单号'}探针抢占 Free T4（就绪池 {len(ready_accts)} 个账号）...",
                )
                winner_lock = threading.Lock()
                winner_event = threading.Event()
                race_state: Dict[str, Any] = {
                    "won_pair": None,
                    "fatal_exc": None,
                    "last_err": last_err_text,
                }
                st_lo, st_hi = getattr(self, "free_race_stagger_sec", (0.0, 0.0))

                def _attempt_one(idx_r: int, acct: str) -> None:
                    nonlocal total_attempts
                    if idx_r > 0 and st_hi > 0.0:
                        stagger = random.uniform(max(0.0, st_lo), max(st_lo, st_hi)) * idx_r
                        if winner_event.wait(stagger):
                            return
                    if winner_event.is_set() or cancel_ev.is_set() or self._shutting_down:
                        return
                    with winner_lock:
                        ep = int(session_epochs.get(acct, 0))
                        if round_num == 1 and ep == 0:
                            sess = f"h3-free-{job_id[-6:]}"
                        elif ep == 0:
                            sess = f"h3-free-{job_id[-6:]}-r{round_num}"
                        else:
                            sess = f"h3-free-{job_id[-6:]}-r{round_num}-e{ep}"
                        total_attempts += 1
                        cur_attempts = total_attempts
                    with self._lock:
                        j_att = self._jobs.get(job_id)
                        if j_att:
                            gw_cur = dict(j_att.get("gpu_wait") or {})
                            gw_cur["round"] = round_num
                            gw_cur["attempts"] = cur_attempts
                            j_att["gpu_wait"] = gw_cur
                            self._save_job_locked(j_att)
                    try:
                        self.adapter.exec_code(
                            account=acct,
                            session_name=sess,
                            code="import pathlib; pathlib.Path('/content/h3_bin').mkdir(parents=True, exist_ok=True); print('ready')",
                            gpu="T4",
                            high_mem=False,
                            auto_create=True,
                            timeout_sec=55.0,
                        )
                        claimed = False
                        with winner_lock:
                            if race_state["won_pair"] is None:
                                race_state["won_pair"] = (acct, sess)
                                auth_strikes.pop(acct, None)
                                unavail_strikes.pop(acct, None)
                                winner_event.set()
                                claimed = True
                        if claimed:
                            self._log(job_id, f"🏆 账号 {acct} 抢占免费 T4 成功（第 {round_num} 轮，已锁定该单号执行）！")
                        else:
                            # Another account won milliseconds earlier -> immediately release redundant T4!
                            with contextlib.suppress(Exception):
                                self.adapter.stop_runtime(account=acct, session_name=sess, stop_all_for_account=False)
                            self._log(job_id, f"♻️ 已有赢家账号接管，立即归还多余 T4 实例（{acct} / {sess}），零资源浪费。")
                    except Exception as exc_e:
                        if winner_event.is_set():
                            low_late = str(exc_e).lower()
                            if any(tok in low_late for tok in ("timed out", "timeout", "rpc_timeout")):
                                with contextlib.suppress(Exception):
                                    self.adapter.stop_runtime(account=acct, session_name=sess, stop_all_for_account=False)
                            return
                        now_after = time.monotonic()
                        code_e = str(getattr(exc_e, "code", "") or "")
                        msg_e = str(exc_e)
                        low_e = msg_e.lower()
                        kind = _classify_acquire_error(msg_e, code_e)
                        with winner_lock:
                            race_state["last_err"] = msg_e
                            err_kinds[acct] = kind
                        is_zombie_404 = any(
                            tok in low_e for tok in ("404", "no longer active", "not longer active", "sessionnotfound")
                        )
                        if is_zombie_404 or kind == "forbidden_transient":
                            with winner_lock:
                                dead_warm.add((acct, sess))
                                session_epochs[acct] = ep + 1
                            with contextlib.suppress(Exception):
                                self.adapter.stop_runtime(account=acct, session_name=sess)
                        if kind == "fatal":
                            with winner_lock:
                                if race_state["fatal_exc"] is None:
                                    race_state["fatal_exc"] = exc_e
                            winner_event.set()
                            return
                        if kind == "auth":
                            with winner_lock:
                                strikes = int(auth_strikes.get(acct, 0)) + 1
                                auth_strikes[acct] = strikes
                            if strikes >= 2:
                                with winner_lock:
                                    auth_dead.add(acct)
                                self._log(job_id, f"🔒 账号 {acct} 连续 2 次授权校验失效，本轮已排除（请稍后重新绑定）。")
                            else:
                                with winner_lock:
                                    cooldown_until[acct] = now_after + min(60.0, self.t4_quota_cooldown_sec)
                                self._log(job_id, f"⚠️ 账号 {acct} 遭遇疑似授权异常，60s 后自动复检确认（防单次抖动误踢）。")
                        elif kind == "forbidden_transient":
                            with winner_lock:
                                cooldown_until[acct] = now_after + min(180.0, self.t4_quota_cooldown_sec)
                            self._log(job_id, f"⏳ 账号 {acct} 遇临时 403/代理过期，已清理旧会话并冷却 3 分钟后自动回归抢卡池。")
                        elif kind == "quota":
                            with winner_lock:
                                cooldown_until[acct] = now_after + self.t4_quota_cooldown_sec
                            self._log(job_id, f"⏳ 账号 {acct} 今日免费 T4 配额受限，转入只读查询避让。")
                        elif kind == "too_many":
                            if acct in pending_assign_accts:
                                adopted = self._try_adopt_pending_t4(job_id, acct, dead_warm, session_name=sess)
                                if adopted is not None:
                                    claimed_ad = False
                                    with winner_lock:
                                        pending_assign_accts.discard(acct)
                                        if race_state["won_pair"] is None:
                                            race_state["won_pair"] = adopted
                                            winner_event.set()
                                            claimed_ad = True
                                    if claimed_ad:
                                        self._log(job_id, f"🏆 账号 {adopted[0]} 抢占免费 T4 成功（第 {round_num} 轮）！")
                                    else:
                                        with contextlib.suppress(Exception):
                                            self.adapter.stop_runtime(account=adopted[0], session_name=adopted[1], stop_all_for_account=False)
                                    return
                            with winner_lock:
                                cooldown_until[acct] = now_after + self.t4_too_many_cooldown_sec
                            self._log(job_id, f"ℹ️ 账号 {acct} 已有运行中的实例 (412)，暂避让不干扰网页端。")
                        else:
                            if any(
                                tok in low_e or tok in code_e.lower()
                                for tok in (
                                    "timed out", "timeout", "max retries", "rpc_timeout", "connection",
                                    "winerror 5", "winerror 32", "permission", "拒绝访问", "另一个程序正在使用此文件",
                                )
                            ):
                                with winner_lock:
                                    pending_assign_accts.add(acct)
                                    timed_out_this_round.append(acct)
                                self._log(job_id, f"🔎 账号 {acct} 申请遇临时波动（{msg_e[:64]}），先探查远端是否已分配 T4（避免重复申请触发 412）...")
                                adopted = self._try_adopt_pending_t4(job_id, acct, dead_warm, session_name=sess)
                                if adopted is not None:
                                    claimed_ad2 = False
                                    with winner_lock:
                                        pending_assign_accts.discard(acct)
                                        if race_state["won_pair"] is None:
                                            race_state["won_pair"] = adopted
                                            winner_event.set()
                                            claimed_ad2 = True
                                    if claimed_ad2:
                                        self._log(job_id, f"🏆 账号 {adopted[0]} 抢占免费 T4 成功（第 {round_num} 轮）！")
                                    else:
                                        with contextlib.suppress(Exception):
                                            self.adapter.stop_runtime(account=adopted[0], session_name=adopted[1], stop_all_for_account=False)
                                    return
                                if any(tok in low_e for tok in ("winerror 5", "winerror 32", "permission", "拒绝访问")):
                                    time.sleep(0.6)
                                with winner_lock:
                                    cooldown_until[acct] = 0.0
                            else:
                                # Per-account 503 / Service Unavailable cooldown avoidance (2 consecutive -> cool down)
                                is_unavail = any(tok in low_e for tok in ("service unavailable", "503", "unavailable", "no backend", "busy"))
                                with winner_lock:
                                    if is_unavail:
                                        st_cnt = int(unavail_strikes.get(acct, 0)) + 1
                                        unavail_strikes[acct] = st_cnt
                                        if st_cnt >= 2 and getattr(self, "free_cooldown_strike_limit", 0) > 0:
                                            cooldown_until[acct] = now_after + min(600.0, self.t4_quota_cooldown_sec)
                                        else:
                                            cooldown_until[acct] = 0.0
                                    else:
                                        cooldown_until[acct] = 0.0

                if len(ready_accts) == 1:
                    _attempt_one(0, ready_accts[0])
                else:
                    max_w = min(3, len(ready_accts))
                    race_pool = ThreadPoolExecutor(max_workers=max_w)
                    futs = [race_pool.submit(_attempt_one, i_r, a_r) for i_r, a_r in enumerate(ready_accts)]
                    while not winner_event.is_set() and not all(f.done() for f in futs):
                        winner_event.wait(0.05)
                    if winner_event.is_set() and race_state["won_pair"] is not None:
                        # Give near-simultaneous stragglers a brief 0.35s grace window to finish & refund
                        # redundant T4s cleanly, while never blocking up to 55s on a hung loser.
                        futures_wait(futs, timeout=0.35)
                        race_pool.shutdown(wait=False)
                    else:
                        for fut in futs:
                            fut.result()
                        race_pool.shutdown(wait=True)

                if race_state["fatal_exc"] is not None:
                    raise race_state["fatal_exc"]
                last_err_text = str(race_state["last_err"] or last_err_text)
                if race_state["won_pair"] is not None:
                    won_pair = race_state["won_pair"]

                for slow_a in timed_out_this_round:
                    if len(candidates) > 1 and slow_a in candidates:
                        candidates = [c for c in candidates if c != slow_a] + [slow_a]

            if won_pair is not None:
                empty_pool_rounds = 0
                acct_w, sess_w = won_pair
                with self._lock:
                    j = self._jobs.get(job_id)
                    if j:
                        j["state"] = "running"
                        j["gpu_wait"] = {"round": round_num, "attempts": total_attempts, "next_retry_sec": 0, "last_reason": ""}
                        j["status_text"] = f"[{acct_w}] 已抢到 T4，正在上传并启动生成..."
                        self._save_job_locked(j)
                try:
                    return self._execute_on_session(
                        job_id=job_id,
                        acct=acct_w,
                        sess=sess_w,
                        mode="free",
                        gpu="T4",
                        high_mem=False,
                        step_tag=step_tag,
                        spec=spec,
                        local_out_mp4=local_out_mp4,
                        uploads=uploads,
                        cancel_ev=cancel_ev,
                        progress_span=progress_span,
                    )
                except InterruptedError:
                    raise
                except Exception as run_exc:
                    msg_s = str(run_exc)
                    code_s = str(getattr(run_exc, "code", "") or "")
                    if msg_s.startswith("NO_GPU::"):
                        raise RuntimeError(msg_s.split("NO_GPU::", 1)[1]) from run_exc
                    if not _is_failover_error(msg_s, code_s):
                        raise
                    last_err_text = msg_s
                    err_kind_s = _classify_acquire_error(msg_s, code_s)
                    if err_kind_s == "transient" and (acct_w, sess_w) not in rescued_warm:
                        rescued_warm.add((acct_w, sess_w))
                        self._log(job_id, f"🩺 账号 {acct_w} 连接瞬断 ({msg_s[:90]})，原地探活热机以保留已缓存权重...")
                        try:
                            self.adapter.exec_code(
                                account=acct_w,
                                session_name=sess_w,
                                code="print('warm_alive')",
                                auto_create=False,
                                timeout_sec=30.0,
                            )
                            self._log(job_id, f"✅ 热机 {acct_w} 仍在线，继续原地续跑无需重新拉取权重。")
                            with self._lock:
                                j_rec_w = self._jobs.get(job_id)
                                if j_rec_w:
                                    gs_w = j_rec_w.setdefault("goal_stats", {})
                                    gs_w["recoveries"] = int(gs_w.get("recoveries") or 0) + 1
                                    gs_w["last_interrupt_reason"] = msg_s[:120]
                                    self._save_job_locked(j_rec_w)
                            continue
                        except Exception:
                            pass
                    dead_warm.add((acct_w, sess_w))
                    session_epochs[acct_w] = int(session_epochs.get(acct_w, 0)) + 1
                    with contextlib.suppress(Exception):
                        self.adapter.stop_runtime(account=acct_w, session_name=sess_w)
                    with self._lock:
                        j_dead = self._jobs.get(job_id)
                        if j_dead:
                            rt_cur = j_dead.get("active_runtime")
                            if isinstance(rt_cur, dict) and rt_cur.get("account") == acct_w:
                                j_dead["active_runtime"] = None
                            j_dead["live_preview_url"] = ""
                            j_dead["live_preview_frames"] = []
                            j_dead["live_preview_at"] = ""
                            j_dead["remote_preview_path"] = ""
                            gs_d = j_dead.setdefault("goal_stats", {})
                            gs_d["recoveries"] = int(gs_d.get("recoveries") or 0) + 1
                            gs_d["last_interrupt_reason"] = msg_s[:120]
                            self._save_job_locked(j_dead)
                    cooldown_until[acct_w] = time.monotonic() + min(30.0, self.t4_retry_schedule_sec[0])
                    err_kinds[acct_w] = "transient"
                    self._log(job_id, f"⚠️ 账号 {acct_w} 运行中断 ({msg_s[:120]})，自动重新抢卡接力...")
                    # Reorder so next round prefers other accounts first
                    if len(candidates) > 1:
                        candidates = [c for c in candidates if c != acct_w] + [acct_w]
                    continue

            # Round finished with no winner -> inspect whether wait budget allows next wave.
            if all(a in auth_dead for a in candidates):
                raise RuntimeError("所选 Free 账号 Google 授权均已失效，请重新绑定后再试。")

            wait_elapsed_sec += max(0.0, time.monotonic() - round_probe_start)
            hit_rounds = eff_max_rounds is not None and round_num >= eff_max_rounds
            hit_time = eff_max_wait_sec > 0 and wait_elapsed_sec >= eff_max_wait_sec
            if hit_rounds or hit_time:
                if is_hybrid:
                    reason_text = (
                        f"混合流 Free T4 短熔断触发（已试 {round_num} 轮 / 累计 {wait_elapsed_sec:.1f}s）："
                        f"{last_err_text or '503 Service Unavailable'}，可一键转 Pro L4 续拍"
                    )
                    hb_err = HybridFreeTimeoutError(
                        reason_text,
                        rounds_tried=round_num,
                        elapsed_sec=wait_elapsed_sec,
                    )
                    record_fn = getattr(self, "_record_hybrid_free_timeout", None)
                    if callable(record_fn):
                        record_fn(job_id, hb_err)
                    raise hb_err
                if hit_rounds:
                    raise RuntimeError(
                        f"已达最大重试轮次（{round_num} 轮 / 累计 {int(wait_elapsed_sec)}s），Free T4 暂未空出：{last_err_text or '503 Service Unavailable'}"
                    )
                if bool(job.get("goal_mode")) and goal_max_hours > 0:
                    raise RuntimeError(
                        f"Free 挂机已达最长守望时长（累计 {int(wait_elapsed_sec)}s / {round_num} 轮），暂未抢到 T4：{last_err_text or '503 Service Unavailable'}"
                    )
                raise RuntimeError(
                    f"已在累计排队 {int(wait_elapsed_sec)} 秒内重试抢占 {round_num} 轮（共 {total_attempts} 次），Free T4 暂未空出：{last_err_text or '503 Service Unavailable'}"
                )

            all_net_timeout = (
                bool(ready_accts)
                and len(timed_out_this_round) >= len(ready_accts)
                and any(
                    tok in (last_err_text or "").lower()
                    for tok in ("timed out", "timeout", "超时", "connection", "rpc_timeout")
                )
            )
            if not all_net_timeout:
                empty_pool_rounds += 1
                strike_lim = int(getattr(self, "free_cooldown_strike_limit", 0) or 0)
                if strike_lim > 0 and empty_pool_rounds >= strike_lim:
                    raise FreePoolCooldownPauseError(
                        f"当前 Free 账号池已连续 {empty_pool_rounds} 轮暂无可用 T4（{_summarize_acquire_error(last_err_text)}），"
                        "为避免高频请求触发风控已自动暂停，断点已保留，可稍后点击恢复继续或切换 Pro。"
                    )

            sched_idx = min(round_num - 1, len(self.t4_retry_schedule_sec) - 1)
            base_wait = self.t4_retry_schedule_sec[sched_idx]
            wait_s = max(0.03, base_wait * random.uniform(0.8, 1.2))
            if eff_max_wait_sec > 0:
                wait_s = min(wait_s, max(0.05, eff_max_wait_sec - wait_elapsed_sec))
            if wait_s >= 2.0:
                if all_net_timeout:
                    self._log(
                        job_id,
                        f"⚠️ 本轮 {len(ready_accts)} 个免费号全部连接超时（疑似本机/容器无法直连 Google Colab，请检查网络或代理配置），{int(round(wait_s))}s 后重试第 {round_num + 1} 轮...",
                    )
                else:
                    self._log(
                        job_id,
                        f"🕒 本轮 {len(ready_accts)} 个免费号暂无可用 T4（{_summarize_acquire_error(last_err_text)}），{int(round(wait_s))}s 后开启第 {round_num + 1} 轮抢卡...",
                    )

            sleep_start = time.monotonic()
            deadline = sleep_start + wait_s
            blocked_412 = sorted(a for a, k in err_kinds.items() if k == "too_many" and a not in auth_dead)
            while not self._shutting_down:
                if cancel_ev.is_set():
                    raise InterruptedError("任务已取消")
                rem = max(0.0, deadline - time.monotonic())
                with self._lock:
                    j = self._jobs.get(job_id)
                    if j and not cancel_ev.is_set():
                        j["state"] = "waiting_gpu"
                        j["gpu_wait"] = {
                            "round": round_num,
                            "attempts": total_attempts,
                            "next_retry_sec": int(round(rem)),
                            "last_reason": last_err_text[:180],
                            "blocked_412_accounts": blocked_412,
                            "network_unreachable": all_net_timeout,
                        }
                        if blocked_412:
                            j["status_text"] = (
                                f"⚠️ 账号 {', '.join(blocked_412)} 已有运行中的 Colab 实例 (HTTP 412)，"
                                f"{int(round(rem))}s 后再试（可点「打断已有实例并重试」立即接管）"
                            )
                        elif all_net_timeout:
                            j["status_text"] = (
                                f"⚠️ 第 {round_num} 轮全部连接超时（疑似无法直连 Google Colab，请检查网络或代理），"
                                f"{int(round(rem))}s 后重试"
                            )
                        else:
                            j["status_text"] = f"⏳ 排队抢占免费 T4：第 {round_num} 轮暂满，{int(round(rem))}s 后自动再抢（或点「立即再抢一轮」）"
                        self._save_job_locked(j)
                if rem <= 0.0:
                    break
                step = min(1.0, rem) if wait_s >= 1.0 else rem
                if retry_ev.wait(step):
                    retry_ev.clear()
                    if cancel_ev.is_set() or self._shutting_down:
                        raise InterruptedError("任务已取消")
                    for a in candidates:
                        if a not in auth_dead and err_kinds.get(a) != "quota":
                            cooldown_until[a] = 0.0
                            err_kinds.pop(a, None)
                    # If every remaining account is quota-cooled and user forced immediate retry, probe once.
                    if all(cooldown_until.get(a, 0.0) > time.monotonic() for a in candidates if a not in auth_dead):
                        for a in candidates:
                            if a not in auth_dead:
                                cooldown_until[a] = 0.0
                    self._log(job_id, f"⚡ 收到手动触发，立即发起第 {round_num + 1} 轮抢卡！")
                    break
            wait_elapsed_sec += max(0.0, time.monotonic() - sleep_start)
            if is_hybrid and eff_max_wait_sec > 0 and wait_elapsed_sec >= eff_max_wait_sec:
                reason_text = (
                    f"混合流 Free T4 短熔断触发（已试 {round_num} 轮 / 累计 {wait_elapsed_sec:.1f}s）："
                    f"{last_err_text or '503 Service Unavailable'}，可一键转 Pro L4 续拍"
                )
                hb_err = HybridFreeTimeoutError(
                    reason_text,
                    rounds_tried=round_num,
                    elapsed_sec=wait_elapsed_sec,
                )
                record_fn = getattr(self, "_record_hybrid_free_timeout", None)
                if callable(record_fn):
                    record_fn(job_id, hb_err)
                raise hb_err

            with self._lock:
                j = self._jobs.get(job_id)
                if j and not cancel_ev.is_set():
                    j["state"] = "running"
                    j["gpu_wait"] = {"round": round_num, "attempts": total_attempts, "next_retry_sec": 0, "last_reason": "", "blocked_412_accounts": []}
                    self._save_job_locked(j)

        raise InterruptedError("任务已取消")
