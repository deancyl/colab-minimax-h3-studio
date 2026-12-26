"""Multi-account MiniMax-H3 video job orchestrator: 5s audition, Free keepalive, Pro 3m auto-stop, Ref2VA failover & FFmpeg merge."""

from __future__ import annotations

import base64
import contextlib
import json
import os
import re
import shutil
import threading
import time
import uuid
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

try:
    from .jm_aux_jobs import AuxJobsMixin
    from .jm_drive import DriveCacheMixin
    from .jm_pipeline import ProductionPipelineMixin
    from .jm_pro_runtime import ProRuntimeMixin
    from .jm_remote_exec import HybridFreeTimeoutError, RemoteExecMixin
except ImportError:
    from jm_aux_jobs import AuxJobsMixin
    from jm_drive import DriveCacheMixin
    from jm_pipeline import ProductionPipelineMixin
    from jm_pro_runtime import ProRuntimeMixin
    from jm_remote_exec import HybridFreeTimeoutError, RemoteExecMixin


class H3JobManager(
    ProRuntimeMixin,
    RemoteExecMixin,
    DriveCacheMixin,
    ProductionPipelineMixin,
    AuxJobsMixin,
):
    """Async video job orchestrator with persisted checkpoints, Free keepalive, and Pro auto-stop."""

    def __init__(
        self,
        *,
        adapter: Any,
        jobs_dir: Path,
        default_session_name: str = "h3-studio-task",
        heartbeat_interval_sec: float = 150.0,
        free_wait_keepalive_max_sec: float = 2700.0,
        pro_audition_idle_stop_sec: float = 180.0,
        pro_post_idle_stop_sec: float = 180.0,
        pro_warm_heartbeat_sec: float = 240.0,
        t4_retry_schedule_sec: Optional[Sequence[float]] = None,
        t4_stagger_sec: float = 1.5,
        t4_quota_cooldown_sec: float = 600.0,
        t4_too_many_cooldown_sec: float = 180.0,
        free_cooldown_strike_limit: Optional[int] = None,
        pro_assign_retry_delays_sec: Optional[Sequence[float]] = None,
        pro_goal_wait_schedule_sec: Optional[Sequence[float]] = None,
        drive_upload_poll_sec: float = 12.0,
        remote_worker_path: Optional[Path] = None,
        drive_quota_projects: Optional[Dict[str, str]] = None,
        on_quota_projects_updated: Optional[Callable[[Dict[str, str]], None]] = None,
        drive_cache_preferred: str = "auto",
        on_drive_account_resolved: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.adapter = adapter
        self.jobs_dir = Path(jobs_dir).resolve()
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.default_session_name = default_session_name
        self.heartbeat_interval_sec = max(0.05, float(heartbeat_interval_sec))
        self.free_wait_keepalive_max_sec = max(0.2, float(free_wait_keepalive_max_sec))
        self.pro_audition_idle_stop_sec = max(0.2, float(pro_audition_idle_stop_sec))
        self.pro_post_idle_stop_sec = max(0.0, float(pro_post_idle_stop_sec))
        self.pro_warm_heartbeat_sec = max(0.0, float(pro_warm_heartbeat_sec))
        self.t4_retry_schedule_sec = tuple(float(x) for x in (t4_retry_schedule_sec or (45.0, 120.0, 240.0, 420.0)))
        self.t4_stagger_sec = max(0.0, float(t4_stagger_sec))
        self.t4_quota_cooldown_sec = max(0.05, float(t4_quota_cooldown_sec))
        self.t4_too_many_cooldown_sec = max(0.05, float(t4_too_many_cooldown_sec))
        is_fast_test_sched = bool(self.t4_retry_schedule_sec) and max(self.t4_retry_schedule_sec) < 5.0
        if free_cooldown_strike_limit is None:
            self.free_cooldown_strike_limit = 0 if is_fast_test_sched else 4
        else:
            self.free_cooldown_strike_limit = max(0, int(free_cooldown_strike_limit))
        self.free_race_stagger_sec = (
            (0.0, 0.0)
            if (is_fast_test_sched or self.t4_stagger_sec <= 0.0)
            else (min(1.0, self.t4_stagger_sec), min(1.6, self.t4_stagger_sec + 0.5))
        )
        self.pro_assign_retry_delays_sec = tuple(
            max(0.0, float(x))
            for x in (
                pro_assign_retry_delays_sec
                if pro_assign_retry_delays_sec is not None
                else (8.0, 12.0, 18.0, 25.0)
            )
        )
        self.pro_goal_wait_schedule_sec = tuple(
            max(0.02, float(x))
            for x in (
                pro_goal_wait_schedule_sec
                if pro_goal_wait_schedule_sec is not None
                else (15.0, 25.0, 45.0, 75.0, 90.0)
            )
        )
        self.drive_upload_poll_sec = max(0.02, float(drive_upload_poll_sec))
        self.goal_retry_delays_sec = (2.0, 4.0, 6.0, 10.0, 15.0, 20.0, 30.0)
        self.remote_worker_path = (
            Path(remote_worker_path).resolve()
            if remote_worker_path
            else (Path(__file__).resolve().parent / "remote_worker.py")
        )
        self._drive_quota_projects: Dict[str, str] = dict(drive_quota_projects or {})
        self._on_quota_projects_updated = on_quota_projects_updated
        self._drive_cache_preferred: str = str(drive_cache_preferred or "auto").strip() or "auto"
        self._on_drive_account_resolved = on_drive_account_resolved

        self._lock = threading.RLock()
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._cancel_events: Dict[str, threading.Event] = {}
        self._retry_events: Dict[str, threading.Event] = {}
        self._watcher_stops: Dict[str, threading.Event] = {}
        self._watcher_gens: Dict[str, int] = {}
        self._worker_threads: Dict[str, threading.Thread] = {}
        self._watcher_threads: Dict[str, threading.Thread] = {}
        self._warm_lease_stops: Dict[str, threading.Event] = {}
        self._warm_lease_gens: Dict[str, int] = {}
        self._warm_lease_threads: Dict[str, threading.Thread] = {}
        self._last_remote_rt_sync_mono: float = 0.0
        self._last_remote_rt_cache: List[Dict[str, Any]] = []
        self._shutting_down = False
        self._load_existing_jobs()


    def _load_existing_jobs(self) -> None:
        if not self.jobs_dir.is_dir():
            return
        for d in sorted(self.jobs_dir.iterdir(), reverse=True):
            if not d.is_dir():
                continue
            jf = d / "job.json"
            data = safe_read_json(jf)
            if not isinstance(data, dict) or not data.get("job_id"):
                continue
            jid = str(data["job_id"])
            is_interrupted_live = data.get("state") in {"running", "queued", "waiting_gpu"}
            is_interrupted_goal_anchor = (
                bool(data.get("goal_mode"))
                and bool(data.get("goal_auto_anchor", True))
                and data.get("state") in {"awaiting_anchor", "awaiting_storyboard"}
            )
            if is_interrupted_live or is_interrupted_goal_anchor:
                if str(data.get("job_type") or "") in AUX_JOB_TYPES:
                    data["state"] = "failed"
                    data["auto_resume_pending"] = False
                    data["status_text"] = "检测到上次辅助任务因重启中断，请重新发起"
                else:
                    data["state"] = "paused"
                    if data.get("goal_mode"):
                        data["auto_resume_pending"] = True
                        data["status_text"] = "检测到上次挂机任务因重启/断电中断，已就绪自动断点续拍"
                    else:
                        data["status_text"] = "检测到上次任务中断，点击恢复可从断点续拍"
                atomic_write_json(jf, data)
            wl = data.get("warm_lease")
            if isinstance(wl, dict) and wl.get("active"):
                wl["active"] = False
                wl["remaining_sec"] = 0
                data["active_runtime"] = None
                atomic_write_json(jf, data)
            self._jobs[jid] = data


    def _save_job_locked(self, job: Dict[str, Any]) -> None:
        jid = str(job["job_id"])
        atomic_write_json(self.jobs_dir / jid / "job.json", job)


    def _log(self, job_id: str, msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            logs = job.setdefault("logs", [])
            logs.append(line)
            if len(logs) > 250:
                del logs[: len(logs) - 250]
            job["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            self._save_job_locked(job)


    def list_jobs(self, limit: int = 25) -> List[Dict[str, Any]]:
        with self._lock:
            items = list(self._jobs.values())
            items.sort(key=lambda x: str(x.get("created_at") or ""), reverse=True)
            return [json.loads(json.dumps(x, ensure_ascii=False)) for x in items[:limit]]

    def cleanup_jobs(self, scope: str = "failed_and_aux") -> Dict[str, Any]:
        """Safely delete terminal failed/cancelled or completed auxiliary jobs (never active, paused, or completed video jobs)."""
        sc = str(scope or "failed_and_aux").strip().lower()
        if sc not in {"failed", "aux", "failed_and_aux"}:
            raise ValueError("scope 仅支持 failed / aux / failed_and_aux")
        active_states = {"running", "waiting_gpu", "awaiting_anchor", "awaiting_storyboard", "paused"}
        to_delete: List[str] = []
        with self._lock:
            for jid, j in list(self._jobs.items()):
                st = str(j.get("state") or "").strip().lower()
                jtype = str(j.get("job_type") or "standard").strip().lower()
                if st in active_states:
                    continue
                is_aux = jtype in AUX_JOB_TYPES
                if (not is_aux) and st == "completed":
                    continue
                match_failed = st in {"failed", "cancelled"}
                match_aux = is_aux
                if (
                    (sc == "failed" and match_failed)
                    or (sc == "aux" and match_aux)
                    or (sc == "failed_and_aux" and (match_failed or match_aux))
                ):
                    to_delete.append(jid)
            for jid in to_delete:
                self._jobs.pop(jid, None)
                self._cancel_events.pop(jid, None)
                self._retry_events.pop(jid, None)
                self._worker_threads.pop(jid, None)
            remaining = len(self._jobs)

        jobs_root = self.jobs_dir.resolve()
        for jid in to_delete:
            if not re.fullmatch(r"[a-zA-Z0-9_-]{4,80}", jid or ""):
                continue
            jdir = (self.jobs_dir / jid).resolve()
            if jdir.is_relative_to(jobs_root) and jdir != jobs_root and jdir.is_dir():
                shutil.rmtree(jdir, ignore_errors=True)
        return {"deleted": len(to_delete), "deleted_ids": to_delete, "remaining": remaining}


    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
            return json.loads(json.dumps(job, ensure_ascii=False)) if job is not None else None


    def resolve_job_file(self, job_id: str, kind: str, filename: str) -> Optional[Path]:
        if not re.fullmatch(r"[a-zA-Z0-9_-]{4,64}", job_id or ""):
            return None
        safe_name = sanitize_filename(filename)
        job_root = (self.jobs_dir / job_id).resolve()
        if not job_root.is_dir():
            return None
        folder_map = {
            "input": job_root / "input",
            "audition": job_root / "audition",
            "output": job_root / "output",
            "live": job_root / "live",
            "storyboard": job_root / "storyboard",
        }
        if kind.startswith("act_prev_"):
            sub = sanitize_filename(kind)
            base_dir = (job_root / "acts_previews" / sub).resolve()
        elif kind in folder_map:
            base_dir = folder_map[kind].resolve()
        else:
            return None

        target = (base_dir / safe_name).resolve()
        if not target.is_relative_to(base_dir) or not target.is_file():
            return None
        return target


    def find_account_conflicts(
        self,
        accounts: Sequence[str],
        *,
        check_remote: bool = True,
        exclude_job_id: str = "",
        include_any_active_job: bool = True,
        exclude_sessions: Optional[Sequence[Tuple[str, str]]] = None,
    ) -> List[Dict[str, Any]]:
        excluded_sess_set = {(str(a), str(s)) for a, s in (exclude_sessions or []) if a and s}
        """Detect active local jobs (account-overlapping or global) and blocking remote runtimes."""
        target_set = {str(a).strip() for a in accounts if str(a).strip()}
        if not target_set:
            return []

        conflicts: List[Dict[str, Any]] = []
        seen_keys = set()

        with self._lock:
            for j in self._jobs.values():
                if j.get("state") not in {"running", "waiting_gpu", "awaiting_anchor", "awaiting_storyboard"}:
                    continue
                if exclude_job_id and str(j.get("job_id") or "") == exclude_job_id:
                    continue
                rt = j.get("active_runtime")
                rt_acct = str(rt.get("account") or "") if isinstance(rt, dict) else ""
                rt_sess = str(rt.get("session_name") or "") if isinstance(rt, dict) else ""
                job_accts = [str(a) for a in (j.get("accounts") or [])]

                overlap = [a for a in job_accts if a in target_set]
                rt_overlap = bool(rt_acct and rt_acct in target_set)

                if rt_overlap or overlap:
                    matched_acct = rt_acct if rt_overlap else overlap[0]
                    key = ("job", str(j["job_id"]), matched_acct)
                    if key not in seen_keys:
                        seen_keys.add(key)
                        conflicts.append({
                            "kind": "local_job",
                            "account_overlap": True,
                            "account": matched_acct,
                            "accounts": job_accts,
                            "job_id": str(j["job_id"]),
                            "title": str(j.get("title") or j["job_id"]),
                            "state": str(j.get("state") or ""),
                            "session_name": rt_sess,
                            "managed": True,
                            "hardware": str(j.get("gpu") or "T4"),
                        })
                elif include_any_active_job:
                    primary_acct = rt_acct or (job_accts[0] if job_accts else "当前任务")
                    key = ("global_job", str(j["job_id"]))
                    if key not in seen_keys:
                        seen_keys.add(key)
                        conflicts.append({
                            "kind": "global_active_job",
                            "account_overlap": False,
                            "account": primary_acct,
                            "accounts": job_accts,
                            "job_id": str(j["job_id"]),
                            "title": str(j.get("title") or j["job_id"]),
                            "state": str(j.get("state") or ""),
                            "session_name": rt_sess,
                            "managed": True,
                            "hardware": str(j.get("gpu") or "T4"),
                        })

        if check_remote:
            remote_by_acc: Dict[str, List[Dict[str, Any]]] = {}
            with contextlib.suppress(Exception):
                acct_arg = next(iter(target_set)) if len(target_set) == 1 else None
                rt_res = self.adapter.list_runtimes(account=acct_arg, sync_remote=True)
                self._last_remote_rt_sync_mono = time.monotonic()
                self._last_remote_rt_cache = [
                    dict(it) for it in (rt_res.get("runtimes") or [] if isinstance(rt_res, dict) else [])
                    if isinstance(it, dict)
                ]
                for item in (rt_res.get("runtimes") or [] if isinstance(rt_res, dict) else []):
                    if isinstance(item, dict):
                        a_name = str(item.get("account") or "")
                        if a_name in target_set:
                            remote_by_acc.setdefault(a_name, []).append(item)

            local_covered = {c["account"] for c in conflicts if c.get("account_overlap")}
            if target_set.issubset(set(remote_by_acc.keys()) | local_covered):
                for a_name, rts in remote_by_acc.items():
                    for item in rts:
                        sess = str(item.get("session_name") or "")
                        if (a_name, sess) in excluded_sess_set:
                            continue
                        managed = bool(sess and item.get("managed", True))
                        key = ("remote", a_name, sess)
                        if any(c["account"] == a_name and c.get("session_name") == sess and sess for c in conflicts):
                            continue
                        if key not in seen_keys:
                            seen_keys.add(key)
                            conflicts.append({
                                "kind": "remote_runtime",
                                "account_overlap": True,
                                "account": a_name,
                                "job_id": "",
                                "title": "在线 Colab 运行时" if managed else "网页端 Colab 实例",
                                "state": "running",
                                "session_name": sess,
                                "managed": managed,
                                "hardware": str(item.get("hardware") or item.get("accelerator") or "GPU"),
                            })
        return conflicts


    def _interrupt_conflicting_work(
        self,
        conflicts: List[Dict[str, Any]],
        *,
        target_mode: str,
        target_gpu: str,
    ) -> Optional[Dict[str, Any]]:
        """Cancel prior conflicting jobs cleanly and reclaim compatible warm T4 or stop stale runtimes."""
        handoff_rt: Optional[Dict[str, Any]] = None
        seen_jobs = set()
        seen_sessions = set()

        for c in conflicts:
            old_jid = str(c.get("job_id") or "")
            if old_jid and old_jid not in seen_jobs:
                seen_jobs.add(old_jid)
                self.cancel_job(old_jid)
                with self._lock:
                    old_j = self._jobs.get(old_jid)
                    if old_j is not None:
                        old_j["status_text"] = "已被同一账号的新任务打断并接管"
                        old_j["active_runtime"] = None
                        self._save_job_locked(old_j)
                th = self._worker_threads.get(old_jid)
                if th is not None and th.is_alive():
                    th.join(timeout=1.5)

        for c in conflicts:
            acct = str(c.get("account") or "")
            sess = str(c.get("session_name") or "")
            managed = bool(c.get("managed", False))
            hw = str(c.get("hardware") or "").upper()
            pair = (acct, sess, managed)
            if not acct or pair in seen_sessions:
                continue
            seen_sessions.add(pair)

            can_handoff = (
                handoff_rt is None
                and target_mode == "free"
                and target_gpu.upper() == "T4"
                and managed
                and sess.startswith("h3-free-")
                and ("T4" in hw or not hw or hw == "GPU")
            )
            if can_handoff:
                cleanup_code = (
                    "import os, pathlib, signal, time\n"
                    "for p in pathlib.Path('/proc').iterdir():\n"
                    "    if not p.name.isdigit(): continue\n"
                    "    try:\n"
                    "        cmd = (p / 'cmdline').read_bytes().replace(b'\\x00', b' ').decode('utf-8', 'ignore')\n"
                    "        if 'remote_worker.py' in cmd:\n"
                    "            os.kill(int(p.name), signal.SIGKILL)\n"
                    "    except Exception:\n"
                    "        pass\n"
                    "time.sleep(0.5)\n"
                    "pathlib.Path('/content/h3_bin').mkdir(parents=True, exist_ok=True)\n"
                    "print('ready')\n"
                )
                try:
                    self.adapter.exec_code(
                        account=acct,
                        session_name=sess,
                        code=cleanup_code,
                        gpu="T4",
                        high_mem=False,
                        auto_create=False,
                        timeout_sec=35.0,
                    )
                    handoff_rt = {"account": acct, "session_name": sess, "mode": "free"}
                    continue
                except Exception:
                    pass

            with contextlib.suppress(Exception):
                self.adapter.stop_runtime(
                    account=acct,
                    session_name=sess if (managed and sess) else None,
                    stop_all_for_account=not (managed and sess),
                )

        return handoff_rt


    def create_and_start_job(
        self,
        *,
        mode: str,
        accounts: Sequence[str],
        account_tiers: Dict[str, str],
        gpu: str,
        high_mem: bool,
        duration_sec: int,
        preset_key: str,
        scene_lock: str,
        acts: Sequence[str],
        act_envs: Optional[Sequence[str]] = None,
        soundscape: str = "",
        seed: int = 2028,
        title: str = "",
        skip_audition: bool = False,
        wait_policy: str = "balanced_15m",
        audition_preset: str = "balanced",
        auto_preview: bool = True,
        drive_cache: bool = True,
        drive_cache_account: str = "auto",
        drive_check_updates: bool = True,
        force_interrupt: bool = False,
        allow_parallel: bool = False,
        goal_mode: bool = False,
        goal_auto_anchor: bool = True,
        goal_max_hours: float = 6.0,
        goal_min_ccu_guard: float = 15.0,
        user_ref: Optional[Tuple[str, bytes]] = None,
        user_refs: Optional[Sequence[Tuple[str, bytes]]] = None,
        multi_ref_mode: str = "chain",
        multi_ref_aspect: str = "auto",
        user_bgm: Optional[Tuple[str, bytes]] = None,
        reuse_warm_job_id: str = "",
        job_type: str = "standard",
        remix_staging_id: str = "",
        remix_frames: Optional[Sequence[Optional[Tuple[str, bytes]]]] = None,
        pacing_mode: str = "narrative",
        audition_mode: str = "video_5s",
        audition_candidates: int = 4,
        use_storyboard: bool = False,
        compute_mode: Optional[str] = None,
        source_hybrid_job_id: str = "",
        gpu_type: str = "",
        first_block_cache_threshold: Optional[float] = None,
        h3_reference_compression: Optional[str] = None,
        use_32b_te: Optional[bool] = None,
        lock_single_model: Optional[bool] = None,
        auto_start: bool = True,
    ) -> Dict[str, Any]:
        cm_raw = (compute_mode or "").strip().lower()
        mode_raw = (mode or "free").strip().lower()
        if cm_raw in {"free", "pro", "hybrid"}:
            compute_mode_clean = cm_raw
        elif mode_raw == "hybrid":
            compute_mode_clean = "hybrid"
        else:
            compute_mode_clean = mode_raw if mode_raw in {"free", "pro"} else "free"
        exec_mode = "free" if compute_mode_clean == "hybrid" else mode
        exec_gpu = "T4" if compute_mode_clean == "hybrid" else gpu
        exec_high_mem = False if compute_mode_clean == "hybrid" else high_mem

        validated = validate_mode_and_accounts(
            mode=exec_mode,
            accounts=accounts,
            account_tiers=account_tiers,
            gpu=exec_gpu,
            high_mem=exec_high_mem,
        )
        policy_clean = (wait_policy or "balanced_15m").strip().lower()
        if policy_clean not in WAIT_POLICY_MAP:
            policy_clean = "balanced_15m"
        if bool(goal_mode) and validated["mode"] == "free" and compute_mode_clean != "hybrid":
            policy_clean = "persistent"
        aud_preset_clean = (audition_preset or "balanced").strip().lower()
        if aud_preset_clean not in {"balanced", "speed"}:
            aud_preset_clean = "balanced"
        dur_key = str(int(duration_sec))
        if dur_key not in DURATION_MAP:
            raise ValueError(f"不支持的视频时长: {duration_sec} 秒（可选 5 / 15 / 30 / 60）")
        if preset_key not in PRESET_MAP:
            raise ValueError(f"不支持的画质档位: {preset_key}")

        scene_clean = (scene_lock or "").strip()
        if not scene_clean:
            raise ValueError("请填写「主角与固定场景」，或先套用一个示例模板。")

        pacing_clean = (pacing_mode or "narrative").strip().lower()
        if pacing_clean not in PACING_MODES:
            pacing_clean = "narrative"
        dur_cfg = DURATION_MAP[dur_key]
        plan_acts, plan_frames, is_micro_720p = self._resolve_act_plan(
            validated["mode"], preset_key, dur_cfg, pacing_mode=pacing_clean
        )

        raw_acts = [str(a or "").strip() for a in (acts or [])][:12]
        non_empty_indices = [i for i, v in enumerate(raw_acts) if v]
        if not non_empty_indices:
            norm_acts: List[str] = ["自然流畅地完成表演动作"]
        else:
            # Preserve exact user-entered acts up to the last non-empty entry (trimming trailing blanks)
            # without cloning act_1 into unfilled slots; runtime _build_micro_act_action handles progression.
            last_non_empty = min(12, non_empty_indices[-1] + 1)
            norm_acts = raw_acts[:last_non_empty]

        raw_act_envs = [str(e or "").strip() for e in (act_envs or [])][:12]
        norm_act_envs = raw_act_envs if any(raw_act_envs) else []

        job_type_clean = (job_type or "standard").strip().lower()
        if job_type_clean not in {"standard", "remix"}:
            job_type_clean = "standard"
        is_remix = job_type_clean == "remix"

        valid_multi_refs = [
            (str(fn or f"ref_{i + 1:02d}.png"), bytes(raw))
            for i, item in enumerate(user_refs or [])
            if item and len(item) >= 2 and item[1]
            for fn, raw in [(item[0], item[1])]
        ][:24]
        if len(valid_multi_refs) == 1 and not (user_ref and user_ref[1]):
            user_ref = valid_multi_refs[0]
            valid_multi_refs = []
        is_multi_ref = (not is_remix) and len(valid_multi_refs) >= 2

        has_ref = bool(user_ref and user_ref[1]) or is_multi_ref
        if (not is_remix) and skip_audition and not has_ref:
            raise ValueError("仅当上传了「主角定妆图」或「多张分镜图」时才可跳过 5 秒试镜直接连拍。")

        warm_match = self._find_warm_pro_lease_for_job(
            mode=validated["mode"],
            accounts=validated["accounts"],
            gpu=validated["gpu"],
            high_mem=validated["high_mem"],
            reuse_warm_job_id=reuse_warm_job_id,
        )
        exclude_warm_sess = (
            [(str(warm_match[1]["account"]), str(warm_match[1]["session_name"]))]
            if warm_match
            else []
        )

        conflicts = self.find_account_conflicts(
            validated["accounts"],
            check_remote=True,
            include_any_active_job=True,
            exclude_sessions=exclude_warm_sess,
        )
        handoff_rt: Optional[Dict[str, Any]] = None
        if conflicts:
            has_hard_overlap = any(c.get("account_overlap", True) for c in conflicts)
            has_local_overlap = any(
                c.get("account_overlap", True) and c.get("kind") == "local_job" for c in conflicts
            )
            if force_interrupt and allow_parallel and not has_local_overlap:
                overlapping_only = [c for c in conflicts if c.get("account_overlap", True)]
                handoff_rt = (
                    self._interrupt_conflicting_work(
                        overlapping_only,
                        target_mode=validated["mode"],
                        target_gpu=validated["gpu"],
                    )
                    if overlapping_only
                    else None
                )
            elif force_interrupt:
                handoff_rt = self._interrupt_conflicting_work(
                    conflicts,
                    target_mode=validated["mode"],
                    target_gpu=validated["gpu"],
                )
            elif allow_parallel and not has_hard_overlap:
                handoff_rt = None
            else:
                first = conflicts[0]
                desc = f"{first['account']}（{first['title']}）"
                msg = (
                    f"账号 {desc} 当前有进行中任务或已占用 Colab 实例，直接新建会互抢算力并触发 412 冲突；请确认是否打断旧任务再执行。"
                    if has_hard_overlap
                    else f"当前已有任务「{first['title']}」正在处理中（{first['account']}），同时启动新任务可能竞争网盘与本机资源，请二次确认。"
                )
                raise AccountConflictError(msg, conflicts=conflicts)

        job_id = f"{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        job_dir = self.jobs_dir / job_id
        for sub in ("input", "audition", "acts", "acts_previews", "output", "live"):
            (job_dir / sub).mkdir(parents=True, exist_ok=True)

        user_ref_path = ""
        anchor_ref_path = ""
        remix_keyframe_paths: List[str] = []
        multi_ref_mode_clean = ""
        multi_ref_count = 0
        multi_ref_res_str = ""
        effective_duration_sec = dur_cfg["seconds"]
        if is_remix:
            resolved_kfs: List[Path] = []
            raw_rframes = list(remix_frames or [])
            staging_root = (self.jobs_dir / "_remix_staging" / sanitize_filename(remix_staging_id, fallback="")).resolve() if remix_staging_id else None
            staging_base = (self.jobs_dir / "_remix_staging").resolve()
            if staging_root is not None and not staging_root.is_relative_to(staging_base):
                staging_root = None
            slot_count = max(3, len(raw_rframes))
            for slot_idx in range(1, slot_count + 1):
                up_item = raw_rframes[slot_idx - 1] if (slot_idx - 1) < len(raw_rframes) else None
                dst_png = job_dir / "input" / f"remix_kf_{slot_idx}.png"
                if up_item and up_item[1]:
                    raw_dst = job_dir / "input" / f"remix_kf_{slot_idx}_raw_{sanitize_filename(up_item[0], fallback='frame.png')}"
                    raw_dst.write_bytes(up_item[1])
                    self._normalize_image_to_png(raw_dst, dst_png)
                    resolved_kfs.append(dst_png)
                elif staging_root is not None and (staging_root / f"bridge_kf_{slot_idx}.png").is_file():
                    self._normalize_image_to_png(staging_root / f"bridge_kf_{slot_idx}.png", dst_png)
                    resolved_kfs.append(dst_png)
            if len(resolved_kfs) < 2:
                raise ValueError("Remix 模式至少需要 2 张关键帧（请先提取原视频关键帧或上传 2~3 张关键帧）。")
            remix_keyframe_paths = [str(p) for p in resolved_kfs]
            anc_dst = job_dir / "input" / "anchor_ref.png"
            shutil.copy2(resolved_kfs[0], anc_dst)
            anchor_ref_path = str(anc_dst)
            user_ref_path = str(resolved_kfs[0])
            skip_audition = True
            plan_acts = len(resolved_kfs) - 1
            plan_frames = 124
            is_micro_720p = False
        elif is_multi_ref:
            from PIL import Image, ImageEnhance, ImageFilter, ImageOps

            multi_ref_mode_clean = "pairs" if str(multi_ref_mode or "").strip().lower() == "pairs" else "chain"
            aspect_req = str(multi_ref_aspect or "auto").strip().lower()
            raw_paths: List[Path] = []
            for r_idx, (r_fn, r_bytes) in enumerate(valid_multi_refs, start=1):
                raw_p = job_dir / "input" / f"multi_raw_{r_idx:02d}_{sanitize_filename(r_fn, fallback=f'img_{r_idx:02d}.png')}"
                raw_p.write_bytes(r_bytes)
                raw_paths.append(raw_p)

            if aspect_req == "16:9":
                target_w, target_h = 832, 480
            elif aspect_req == "9:16":
                target_w, target_h = 480, 800
            else:
                with Image.open(raw_paths[0]) as im0:
                    im0_t = ImageOps.exif_transpose(im0)
                    w0, h0 = im0_t.size
                target_w, target_h = (832, 480) if w0 >= h0 else (480, 800)
            multi_ref_res_str = f"{target_w}x{target_h}"
            target_ratio = target_w / float(target_h)

            norm_paths: List[Path] = []
            for r_idx, raw_p in enumerate(raw_paths, start=1):
                dst_p = job_dir / "input" / f"multi_ref_{r_idx:02d}.png"
                with Image.open(raw_p) as im_src:
                    im_rgb = ImageOps.exif_transpose(im_src).convert("RGB")
                    iw, ih = im_rgb.size
                    src_ratio = iw / float(max(1, ih))
                    if abs(src_ratio - target_ratio) / target_ratio <= 0.06:
                        out_im = ImageOps.fit(im_rgb, (target_w, target_h), method=Image.Resampling.LANCZOS)
                    else:
                        bg = ImageOps.fit(im_rgb, (target_w, target_h), method=Image.Resampling.LANCZOS)
                        bg = bg.filter(ImageFilter.GaussianBlur(radius=22))
                        bg = ImageEnhance.Brightness(bg).enhance(0.82)
                        fg = ImageOps.contain(im_rgb, (target_w, target_h), method=Image.Resampling.LANCZOS)
                        ox = (target_w - fg.width) // 2
                        oy = (target_h - fg.height) // 2
                        bg.paste(fg, (ox, oy))
                        out_im = bg
                    out_im.save(dst_p, format="PNG")
                norm_paths.append(dst_p)

            if multi_ref_mode_clean == "pairs":
                pair_list = [(norm_paths[2 * i], norm_paths[2 * i + 1]) for i in range(len(norm_paths) // 2)][:12]
            else:
                pair_list = [(norm_paths[i], norm_paths[i + 1]) for i in range(len(norm_paths) - 1)][:12]
            if not pair_list:
                raise ValueError("多图模式至少需要 2 张有效图片以组成首尾帧配对。")

            for p_idx, (sp, ep) in enumerate(pair_list, start=1):
                shutil.copy2(sp, job_dir / "input" / f"act_{p_idx:02d}_start.png")
                shutil.copy2(ep, job_dir / "input" / f"act_{p_idx:02d}_end.png")
            anc_dst = job_dir / "input" / "anchor_ref.png"
            shutil.copy2(norm_paths[0], anc_dst)
            anchor_ref_path = str(anc_dst)
            user_ref_path = str(norm_paths[0])
            multi_ref_count = len(norm_paths)
            skip_audition = True
            use_storyboard = False
            pacing_clean = "fast_cut"
            plan_acts = len(pair_list)
            plan_frames = 124
            is_micro_720p = False
            effective_duration_sec = plan_acts * 5
            if norm_acts == ["自然流畅地完成表演动作"]:
                norm_acts = ["Smoothly transition from the opening frame to the target ending frame with natural continuous motion and subtle camera movement."]
        elif user_ref and user_ref[1]:
            ref_name = sanitize_filename(user_ref[0], fallback="user_ref.png")
            ref_dst = job_dir / "input" / ref_name
            ref_dst.write_bytes(user_ref[1])
            user_ref_path = str(ref_dst)
            if skip_audition:
                anc_dst = job_dir / "input" / "anchor_ref.png"
                self._normalize_image_to_png(ref_dst, anc_dst)
                anchor_ref_path = str(anc_dst)

        if handoff_rt is None and warm_match is not None:
            claimed = self._claim_warm_pro_lease(warm_match[0], job_id)
            if claimed is not None:
                handoff_rt = claimed

        bgm_wav_path = ""
        if user_bgm and user_bgm[1]:
            bgm_name = sanitize_filename(user_bgm[0], fallback="bgm.mp3")
            bgm_raw = job_dir / "input" / bgm_name
            bgm_raw.write_bytes(user_bgm[1])
            wav_dst = job_dir / "input" / "user_bgm_32k.wav"
            convert_audio_to_wav32k(bgm_raw, wav_dst)
            bgm_wav_path = str(wav_dst)

        _, hit_warn = guard_prompt_text(scene_clean + " " + " ".join(norm_acts))
        safe_title = sanitize_filename(title or f"h3_{dur_key}s", fallback=f"h3_{dur_key}s")
        start_phase = "production" if skip_audition else "audition"
        act_items = []
        for i in range(1, plan_acts + 1):
            _, m_idx, s_idx, s_tot = _build_micro_act_action(norm_acts, i, plan_acts)
            act_items.append({
                "act_index": i,
                "macro_act_index": m_idx,
                "sub_act_index": s_idx,
                "sub_act_total": s_tot,
                "status": "pending",
                "account": "",
                "duration_sec": 0.0,
                "mp4_path": "",
                "previews": [],
                "message": "等待排期",
            })

        _preset_cfg = PRESET_MAP[preset_key]
        _gpu_up = str(validated["gpu"]).upper()
        _is_a100_class = validated["mode"] == "pro" and _gpu_up in {"A100", "H100", "G4"}
        _is_l4_pro = validated["mode"] == "pro" and _gpu_up == "L4"
        if _is_a100_class:
            _resolved_preset_label = str(_preset_cfg.get("a100_label") or _preset_cfg["label"])
        elif _is_l4_pro:
            _resolved_preset_label = str(_preset_cfg.get("l4_label") or _preset_cfg["label"])
        else:
            _resolved_preset_label = str(_preset_cfg["label"])

        fbc_clean: Optional[float] = None
        if first_block_cache_threshold is not None:
            fbc_clean = float(first_block_cache_threshold)
        ref_comp_clean: Optional[str] = None
        if h3_reference_compression is not None:
            rc_val = str(h3_reference_compression).strip().lower()
            if rc_val in {"off", "on", "strong"}:
                ref_comp_clean = rc_val
        use_32b_te_clean: Optional[bool] = None if use_32b_te is None else bool(use_32b_te)
        lock_single_clean: Optional[bool] = None if lock_single_model is None else bool(lock_single_model)

        job: Dict[str, Any] = {
            "job_id": job_id,
            "job_type": job_type_clean,
            "remix_keyframes": remix_keyframe_paths,
            "title": safe_title,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "phase": start_phase,
            "state": "running" if auto_start else "queued",
            "progress_pct": 0.0,
            "status_text": (
                "已从混合流派生 Pro 任务，等待启动"
                if not auto_start
                else (
                    "正在调度跳过试镜直接连拍..."
                    if skip_audition
                    else (
                        "正在启动文生图角色定妆（4 选 1）..."
                        if str(audition_mode or "").strip().lower() == "t2i"
                        else ("正在启动 5 秒清晰试镜..." if aud_preset_clean == "balanced" else "正在启动 5 秒极速试镜...")
                    )
                )
            ),
            "mode": validated["mode"],
            "compute_mode": compute_mode_clean,
            "gpu_type": (gpu_type or validated["gpu"]).strip().lower(),
            "source_hybrid_job_id": str(source_hybrid_job_id or ""),
            "hybrid_fallback": {
                "triggered": False,
                "reason": "",
                "rounds_tried": 0,
                "elapsed_sec": 0.0,
                "can_fallback_pro_l4": False,
                "can_reuse_anchor": False,
            },
            "accounts": validated["accounts"],
            "account_tiers": {k: account_tiers.get(k, validated["mode"]) for k in validated["accounts"]},
            "gpu": validated["gpu"],
            "high_mem": validated["high_mem"],
            "duration_sec": effective_duration_sec,
            "pacing_mode": pacing_clean,
            "num_acts": plan_acts,
            "frames_per_act": plan_frames,
            "micro_720p_sliced": is_micro_720p,
            "multi_ref_mode": multi_ref_mode_clean,
            "multi_ref_count": multi_ref_count,
            "multi_ref_aspect": multi_ref_res_str,
            "preset_key": preset_key,
            "preset_label": _resolved_preset_label,
            "audition_preset": aud_preset_clean,
            "audition_mode": "t2i" if str(audition_mode or "").strip().lower() == "t2i" else "video_5s",
            "audition_candidates": max(1, min(4, int(audition_candidates or 4))),
            "use_storyboard": bool(use_storyboard),
            "first_block_cache_threshold": fbc_clean,
            "h3_reference_compression": ref_comp_clean,
            "use_32b_te": use_32b_te_clean,
            "lock_single_model": lock_single_clean,
            "storyboard": {"keyframes": [], "confirmed": False},
            "live_preview_frames": [],
            "auto_preview": bool(auto_preview),
            "drive_cache": bool(drive_cache),
            "drive_cache_account": (drive_cache_account or "auto").strip() or "auto",
            "drive_cache_resolved_account": "",
            "drive_check_updates": bool(drive_check_updates),
            "live_preview_url": "",
            "live_preview_at": "",
            "remote_preview_path": "",
            "last_preview_fetch_ts": 0.0,
            "scene_lock": scene_clean,
            "acts_prompt": norm_acts,
            "act_envs": norm_act_envs,
            "soundscape": soundscape.strip() or "Clean natural ambient sound matching the scene.",
            "seed": int(seed),
            "hallucination_guarded": hit_warn,
            "user_ref_path": user_ref_path,
            "bgm_wav_path": bgm_wav_path,
            "anchor_ref_path": anchor_ref_path,
            "anchor_choice": "user_ref" if skip_audition else "",
            "audition": {"video_url": "", "mp4_path": "", "frames": []},
            "acts": act_items,
            "final_output": {"filename": "", "path": "", "url": "", "duration_sec": 0.0, "bytes": 0},
            "active_runtime": handoff_rt,
            "touched_pro_sessions": (
                [{"account": str(handoff_rt["account"]), "session_name": str(handoff_rt["session_name"])}]
                if (isinstance(handoff_rt, dict) and handoff_rt.get("mode") == "pro" and handoff_rt.get("account") and handoff_rt.get("session_name"))
                else []
            ),
            "warm_lease": {"active": False, "account": "", "session_name": "", "gpu": "", "high_mem": False, "expires_at": 0.0, "remaining_sec": 0},
            "keepalive": {"active": False, "count": 0, "last_at": ""},
            "pro_countdown_sec": 0,
            "wait_policy": policy_clean,
            "goal_mode": bool(goal_mode),
            "goal_auto_anchor": bool(goal_auto_anchor),
            "goal_max_hours": max(0.0, float(goal_max_hours)),
            "goal_min_ccu_guard": max(0.0, float(goal_min_ccu_guard)),
            "auto_resume_pending": False,
            "goal_stats": {
                "recoveries": 0,
                "gpu_wait_rounds": 0,
                "last_interrupt_reason": "",
                "started_at": time.strftime("%Y-%m-%d %H:%M:%S") if goal_mode else "",
            },
            "gpu_wait": {"round": 0, "attempts": 0, "next_retry_sec": 0, "last_reason": ""},
            "logs": [],
            "error": "",
        }
        with self._lock:
            self._jobs[job_id] = job
            self._cancel_events[job_id] = threading.Event()
            self._retry_events[job_id] = threading.Event()
            self._save_job_locked(job)

        if hit_warn:
            self._log(job_id, "⚠️ 文案含易触发动物幻觉词汇，已自动注入防动物约束。")
        if is_micro_720p:
            per_act_hint = "~23–26 分钟" if preset_key == "quality" else "~12–14 分钟"
            self._log(
                job_id,
                f"🛡️ Free T4 防超时保护已启用：自动拆分为 {plan_acts} 段 × 5 秒短幕（每段约 {per_act_hint} 即落盘并同步网盘断点）。",
            )
        if handoff_rt:
            if handoff_rt.get("reused_from_job_id"):
                self._log(
                    job_id,
                    f"🔥 已接管前序 Pro 任务 {handoff_rt['reused_from_job_id']} 的热机（{handoff_rt['account']} / {handoff_rt['session_name']}），跳过冷启动与模型下载！",
                )
            else:
                self._log(job_id, f"🔄 已打断前序任务并接管账号 {handoff_rt['account']} 的热 T4 实例（{handoff_rt['session_name']}），免重新排卡直连。")
        if auto_start:
            self._launch_phase_thread(job_id, start_phase)
        return self.get_job(job_id) or job

    def _record_hybrid_free_timeout(self, job_id: str, exc: HybridFreeTimeoutError) -> None:
        """Pause a hybrid job cleanly with structured fallback metadata without touching Pro state."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            job["state"] = "paused"
            job["status_text"] = str(exc)
            job["error"] = str(exc)
            gw_cur = dict(job.get("gpu_wait") or {})
            gw_cur["round"] = int(exc.rounds_tried)
            gw_cur["next_retry_sec"] = 0
            gw_cur["last_reason"] = str(exc.reason or exc)[:180]
            job["gpu_wait"] = gw_cur
            job["hybrid_fallback"] = {
                "triggered": True,
                "reason": str(exc),
                "rounds_tried": int(exc.rounds_tried),
                "elapsed_sec": round(float(exc.elapsed_sec), 1),
                "can_fallback_pro_l4": True,
                "can_reuse_anchor": True,
            }
            self._save_job_locked(job)
        self._log(job_id, f"⚡ {exc}")

    def handoff_job_to_pro(
        self,
        source_job_id: str,
        target_gpu: str = "l4",
        preset_key: Optional[str] = None,
        reuse_anchor_job_id: Optional[str] = None,
        auto_start: bool = False,
    ) -> Dict[str, Any]:
        """Derive a brand-new decoupled Pro job from an existing hybrid/free job without mutating source mode."""
        src_job = self.get_job(source_job_id)
        if src_job is None:
            raise KeyError(f"源任务不存在: {source_job_id}")

        gpu_raw = (target_gpu or "l4").strip().lower()
        if gpu_raw == "a100_80g":
            gpu_norm = "A100"
            high_mem_norm = True
        elif gpu_raw == "a100_40g":
            gpu_norm = "A100"
            high_mem_norm = False
        else:
            gpu_up = gpu_raw.upper()
            gpu_norm = gpu_up if gpu_up in VALID_PRO_GPUS else "L4"
            high_mem_norm = bool(src_job.get("high_mem")) if gpu_norm != "L4" else False

        pro_acct = ""
        pro_tiers: Dict[str, str] = {}
        with contextlib.suppress(Exception):
            acc_data = self.adapter.list_accounts(refresh_usage=False)
            for item in (acc_data.get("accounts") or [] if isinstance(acc_data, dict) else []):
                if not isinstance(item, dict):
                    continue
                an = str(item.get("account") or item.get("name") or "").strip()
                tier = str(item.get("tier") or "free").strip().lower()
                if an:
                    pro_tiers[an] = tier
                    if not pro_acct and tier in {"pro", "pro_plus"}:
                        pro_acct = an
        if not pro_acct:
            for an, tier in (src_job.get("account_tiers") or {}).items():
                t_low = str(tier or "").strip().lower()
                if t_low in {"pro", "pro_plus"}:
                    pro_acct = str(an)
                    pro_tiers[pro_acct] = t_low
                    break
        if not pro_acct:
            raise ValueError("未检测到已绑定的 Pro 账号，请先绑定 Colab Pro 账号后再派生 Pro 任务。")

        anchor_src_id = (reuse_anchor_job_id or source_job_id).strip()
        anchor_candidates: List[Path] = [
            self.jobs_dir / anchor_src_id / "input" / "anchor_ref.png",
            self.jobs_dir / anchor_src_id / "anchor_ref.png",
        ]
        anchor_src_job = self.get_job(anchor_src_id) if anchor_src_id != source_job_id else src_job
        if isinstance(anchor_src_job, dict):
            for k in ("anchor_ref_path", "anchor_ref"):
                if anchor_src_job.get(k):
                    anchor_candidates.append(Path(str(anchor_src_job[k])))
            aud = anchor_src_job.get("audition")
            if isinstance(aud, dict):
                for k in ("anchor_path", "anchor_ref"):
                    if aud.get(k):
                        anchor_candidates.append(Path(str(aud[k])))

        reused_anchor = False
        user_ref_tuple: Optional[Tuple[str, bytes]] = None
        for cand_p in anchor_candidates:
            if cand_p.is_file() and cand_p.stat().st_size > 0:
                user_ref_tuple = ("anchor_ref.png", cand_p.read_bytes())
                reused_anchor = True
                break
        if not reused_anchor and src_job.get("user_ref_path"):
            orig_ref = Path(str(src_job["user_ref_path"]))
            if orig_ref.is_file() and orig_ref.stat().st_size > 0:
                user_ref_tuple = (orig_ref.name, orig_ref.read_bytes())

        user_bgm_tuple: Optional[Tuple[str, bytes]] = None
        if src_job.get("bgm_wav_path"):
            orig_bgm = Path(str(src_job["bgm_wav_path"]))
            if orig_bgm.is_file() and orig_bgm.stat().st_size > 0:
                user_bgm_tuple = (orig_bgm.name, orig_bgm.read_bytes())

        eff_preset = (preset_key or "").strip()
        if not eff_preset or eff_preset not in PRESET_MAP:
            eff_preset = str(src_job.get("preset_key") or "balanced")

        preserved_drive_acct = (
            str(src_job.get("drive_cache_resolved_account") or "").strip()
            or str(src_job.get("drive_cache_account") or "auto").strip()
            or "auto"
        )
        src_title = str(src_job.get("title") or "h3").strip()
        new_title = f"{src_title}_pro" if not src_title.endswith("_pro") else src_title

        new_job = self.create_and_start_job(
            mode="pro",
            compute_mode="pro",
            accounts=[pro_acct],
            account_tiers={pro_acct: pro_tiers.get(pro_acct, "pro")},
            gpu=gpu_norm,
            gpu_type=gpu_raw,
            high_mem=high_mem_norm,
            duration_sec=int(src_job.get("duration_sec") or 15),
            preset_key=eff_preset,
            scene_lock=str(src_job.get("scene_lock") or ""),
            acts=list(src_job.get("acts_prompt") or []),
            act_envs=list(src_job.get("act_envs") or []),
            soundscape=str(src_job.get("soundscape") or ""),
            seed=int(src_job.get("seed") or 2028),
            title=new_title,
            skip_audition=reused_anchor,
            wait_policy=str(src_job.get("wait_policy") or "balanced_15m"),
            audition_preset=str(src_job.get("audition_preset") or "balanced"),
            auto_preview=bool(src_job.get("auto_preview", True)),
            drive_cache=bool(src_job.get("drive_cache", True)),
            drive_cache_account=preserved_drive_acct,
            drive_check_updates=bool(src_job.get("drive_check_updates", True)),
            allow_parallel=True,
            pacing_mode=str(src_job.get("pacing_mode") or "narrative"),
            audition_mode=str(src_job.get("audition_mode") or "video_5s"),
            audition_candidates=int(src_job.get("audition_candidates") or 4),
            use_storyboard=bool(src_job.get("use_storyboard", False)),
            user_ref=user_ref_tuple,
            user_bgm=user_bgm_tuple,
            source_hybrid_job_id=source_job_id,
            auto_start=bool(auto_start),
        )
        return {
            "ok": True,
            "job_id": str(new_job["job_id"]),
            "source_job_id": source_job_id,
            "reused_anchor": reused_anchor,
            "auto_started": bool(auto_start),
            "job": new_job,
        }


    @staticmethod
    def _normalize_image_to_png(src: Path, dst: Path) -> None:
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(f".{dst.stem}.{uuid.uuid4().hex[:6]}.tmp.png")
        try:
            with Image.open(src) as img:
                img.convert("RGB").save(tmp, format="PNG")
            _atomic_replace_with_retry(tmp, dst)
        finally:
            with contextlib.suppress(OSError):
                if tmp.exists():
                    tmp.unlink()


    def _stop_anchor_watcher(self, job_id: str) -> None:
        with self._lock:
            self._watcher_gens[job_id] = self._watcher_gens.get(job_id, 0) + 1
            ev = self._watcher_stops.pop(job_id, None)
            if ev is not None:
                ev.set()
            job = self._jobs.get(job_id)
            if job is not None:
                ka = job.get("keepalive") if isinstance(job.get("keepalive"), dict) else {}
                ka["active"] = False
                job["keepalive"] = ka
                job["pro_countdown_sec"] = 0
                self._save_job_locked(job)


    def _start_anchor_watcher(self, job_id: str) -> None:
        self._stop_anchor_watcher(job_id)
        with self._lock:
            job = self._jobs.get(job_id)
            if not job or not job.get("active_runtime"):
                return
            mode = str(job.get("mode", "free"))
            rt = dict(job["active_runtime"])
            gen = self._watcher_gens.get(job_id, 0) + 1
            self._watcher_gens[job_id] = gen
            stop_ev = threading.Event()
            self._watcher_stops[job_id] = stop_ev
            if mode == "free":
                job["keepalive"] = {"active": True, "count": 0, "last_at": ""}
                job["pro_countdown_sec"] = 0
            else:
                job["keepalive"] = {"active": False, "count": 0, "last_at": ""}
                job["pro_countdown_sec"] = int(round(self.pro_audition_idle_stop_sec))
            self._save_job_locked(job)

        acct = str(rt.get("account") or "")
        sess = str(rt.get("session_name") or "")

        def _watch_free() -> None:
            started_mono = time.monotonic()
            while not self._shutting_down:
                if stop_ev.wait(self.heartbeat_interval_sec):
                    return
                elapsed = time.monotonic() - started_mono
                if elapsed > self.free_wait_keepalive_max_sec:
                    self._log(job_id, "ℹ️ Free T4 等待选帧已满 45 分钟，停止继续保活（随时点下一步可自动重连）。")
                    with self._lock:
                        j = self._jobs.get(job_id)
                        if j and self._watcher_gens.get(job_id) == gen:
                            j["keepalive"]["active"] = False
                            self._save_job_locked(j)
                    return
                with self._lock:
                    if self._watcher_gens.get(job_id) != gen:
                        return
                try:
                    self.adapter.exec_code(
                        account=acct,
                        session_name=sess,
                        code="import time, pathlib; pathlib.Path('/content/h3_ka').write_text(str(time.time())); print('ka_ok')",
                        auto_create=False,
                        timeout_sec=30.0,
                    )
                    with self._lock:
                        j = self._jobs.get(job_id)
                        if j and self._watcher_gens.get(job_id) == gen:
                            j["keepalive"]["count"] = int(j["keepalive"].get("count") or 0) + 1
                            j["keepalive"]["last_at"] = time.strftime("%H:%M:%S")
                            self._save_job_locked(j)
                except Exception as exc:
                    self._log(job_id, f"⚠️ 免费 T4 保活检测失效（{acct} 可能已被平台临时回收），后续点击连拍将自动重连：{exc}")
                    with self._lock:
                        j = self._jobs.get(job_id)
                        if j and self._watcher_gens.get(job_id) == gen:
                            j["keepalive"]["active"] = False
                            j["active_runtime"] = None
                            self._save_job_locked(j)
                    return

        def _watch_pro() -> None:
            deadline = time.monotonic() + self.pro_audition_idle_stop_sec
            while not self._shutting_down:
                rem = max(0.0, deadline - time.monotonic())
                with self._lock:
                    if self._watcher_gens.get(job_id) != gen:
                        return
                    j = self._jobs.get(job_id)
                    if j:
                        j["pro_countdown_sec"] = int(round(rem))
                        self._save_job_locked(j)
                if rem <= 0.0:
                    break
                step = min(1.0, rem) if self.pro_audition_idle_stop_sec <= 10.0 else min(5.0, rem)
                if stop_ev.wait(step):
                    return
            with self._lock:
                if self._watcher_gens.get(job_id) != gen:
                    return
            try:
                self.adapter.stop_runtime(account=acct, session_name=sess, stop_all_for_account=False)
                self._log(job_id, f"⏱️ Pro 账号 {acct} 试镜后超 {int(self.pro_audition_idle_stop_sec)}s 未继续，已自动停机止费。")
            except Exception as exc:
                self._log(job_id, f"⚠️ Pro 自动停机失败 ({acct}): {exc}")
            finally:
                with self._lock:
                    j = self._jobs.get(job_id)
                    if j and self._watcher_gens.get(job_id) == gen:
                        j["active_runtime"] = None
                        j["pro_countdown_sec"] = 0
                        j["touched_pro_sessions"] = [
                            s for s in (j.get("touched_pro_sessions") or [])
                            if not (isinstance(s, dict) and s.get("account") == acct and s.get("session_name") == sess)
                        ]
                        self._save_job_locked(j)

        target = _watch_free if mode == "free" else _watch_pro
        th = threading.Thread(target=target, name=f"h3-anchor-watch-{job_id}", daemon=True)
        with self._lock:
            self._watcher_threads[job_id] = th
        th.start()


    def _await_previous_worker_exit(self, job_id: str, timeout_sec: float = 10.0) -> None:
        with self._lock:
            prev_th = self._worker_threads.get(job_id)
            prev_ev = self._cancel_events.get(job_id)
        if prev_th is None or not prev_th.is_alive():
            return
        if prev_th is threading.current_thread():
            return
        if prev_ev is not None:
            prev_ev.set()
        prev_th.join(timeout=max(0.1, float(timeout_sec)))
        if prev_th.is_alive():
            raise ValueError(f"旧工作线程尚未完全退出（等待 {timeout_sec:.0f}s 超时），请稍后重试。")


    def continue_production(
        self,
        job_id: str,
        anchor_choice: str = "cand_2",
        *,
        generate_storyboard: bool = False,
    ) -> Dict[str, Any]:
        self._await_previous_worker_exit(job_id)
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError(f"任务不存在: {job_id}")
            if job.get("state") == "running":
                raise ValueError("任务正在运行中，请稍候。")

            job_dir = self.jobs_dir / job_id
            anchor_dst = job_dir / "input" / "anchor_ref.png"
            choice = (anchor_choice or "cand_2").strip()
            if choice == "user_ref" and job.get("user_ref_path") and Path(job["user_ref_path"]).is_file():
                self._normalize_image_to_png(Path(job["user_ref_path"]), anchor_dst)
            elif choice in {"cand_1", "cand_2", "cand_3", "cand_4"}:
                cand = job_dir / "audition" / f"{choice}.png"
                if not cand.is_file():
                    raise ValueError(f"未找到定妆候选图 {choice}，请先完成第 1 步定妆。")
                shutil.copy2(cand, anchor_dst)
            elif not anchor_dst.is_file():
                raise ValueError("请先选定角色定妆图或上传主角定妆图。")

            job["anchor_ref_path"] = str(anchor_dst)
            job["anchor_choice"] = choice
            next_phase = "storyboard" if generate_storyboard else "production"
            job["phase"] = next_phase
            job["use_storyboard"] = bool(generate_storyboard)
            job["state"] = "running"
            job["error"] = ""
            job["status_text"] = (
                "已锁定角色定妆照，正在生成各幕串联首尾分镜关键帧..."
                if generate_storyboard
                else "已锁定定妆帧，准备连拍完整视频..."
            )
            self._cancel_events[job_id] = threading.Event()
            self._retry_events[job_id] = threading.Event()
            self._save_job_locked(job)

        self._stop_anchor_watcher(job_id)
        self._launch_phase_thread(job_id, next_phase)
        return self.get_job(job_id) or {}

    def regenerate_storyboard_keyframe(
        self,
        job_id: str,
        kf_index: int,
        *,
        prompt: str = "",
        seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        self._await_previous_worker_exit(job_id)
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError(f"任务不存在: {job_id}")
            if job.get("state") == "running":
                raise ValueError("任务正在运行中，请稍候。")
            kfs = list(job.get("storyboard", {}).get("keyframes") or [])
            target = next((item for item in kfs if int(item.get("index", -1)) == int(kf_index)), None)
            if target is None:
                raise ValueError(f"未找到分镜关键帧 #{kf_index + 1}")
            new_prompt = str(prompt or target.get("prompt") or "").strip()
            new_seed = int(seed) if seed is not None else (int(target.get("seed") or job["seed"]) + 19)
            job["_pending_kf_regen"] = {"index": int(kf_index), "prompt": new_prompt, "seed": new_seed}
            job["state"] = "running"
            job["phase"] = "storyboard_regen"
            job["error"] = ""
            job["status_text"] = f"🔄 正在重抽分镜关键帧 #{int(kf_index) + 1}..."
            self._cancel_events[job_id] = threading.Event()
            self._retry_events[job_id] = threading.Event()
            self._save_job_locked(job)
        self._stop_anchor_watcher(job_id)
        self._launch_phase_thread(job_id, "storyboard_regen")
        return self.get_job(job_id) or {}

    def upload_storyboard_keyframe(
        self,
        job_id: str,
        kf_index: int,
        filename: str,
        raw_bytes: bytes,
    ) -> Dict[str, Any]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError(f"任务不存在: {job_id}")
            if job.get("state") == "running":
                raise ValueError("任务正在运行中，请稍候。")
            kfs = list(job.get("storyboard", {}).get("keyframes") or [])
            target = next((item for item in kfs if int(item.get("index", -1)) == int(kf_index)), None)
            if target is None:
                raise ValueError(f"未找到分镜关键帧 #{kf_index + 1}")
            sb_dir = self.jobs_dir / job_id / "storyboard"
            sb_dir.mkdir(parents=True, exist_ok=True)
            tmp_raw = sb_dir / f".upload_{uuid.uuid4().hex[:6]}_{sanitize_filename(filename or 'kf.png')}"
            kf_png = sb_dir / f"kf_{int(kf_index):02d}.png"
            try:
                tmp_raw.write_bytes(raw_bytes)
                self._normalize_image_to_png(tmp_raw, kf_png)
            finally:
                with contextlib.suppress(OSError):
                    if tmp_raw.exists():
                        tmp_raw.unlink()
            ts_int = int(time.time())
            target["path"] = str(kf_png)
            target["url"] = f"/api/jobs/{job_id}/files/storyboard/{kf_png.name}?t={ts_int}"
            target["status"] = "done"
            job["storyboard"] = {"keyframes": kfs, "confirmed": False}
            self._save_job_locked(job)
        return self.get_job(job_id) or {}

    def confirm_storyboard_and_produce(self, job_id: str) -> Dict[str, Any]:
        self._await_previous_worker_exit(job_id)
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError(f"任务不存在: {job_id}")
            if job.get("state") == "running":
                raise ValueError("任务正在运行中，请稍候。")
            num_acts = int(job["num_acts"])
            sb = job.get("storyboard") if isinstance(job.get("storyboard"), dict) else {}
            kfs = list(sb.get("keyframes") or [])
            if len(kfs) < num_acts + 1:
                raise ValueError(f"分镜关键帧数量不足（需 {num_acts + 1} 张，当前 {len(kfs)} 张）。")
            for item in kfs[: num_acts + 1]:
                if not Path(str(item.get("path") or "")).is_file():
                    raise ValueError(f"缺少分镜关键帧文件：{item.get('label') or item.get('index')}")
            job["storyboard"] = {"keyframes": kfs, "confirmed": True}
            job["phase"] = "production"
            job["state"] = "running"
            job["error"] = ""
            job["status_text"] = "已确认分镜关键帧，准备启动 FL2VA 首尾帧连拍..."
            self._cancel_events[job_id] = threading.Event()
            self._retry_events[job_id] = threading.Event()
            self._save_job_locked(job)
        self._stop_anchor_watcher(job_id)
        self._launch_phase_thread(job_id, "production")
        return self.get_job(job_id) or {}


    def trigger_retry_now(self, job_id: str, *, force_interrupt_412: bool = False) -> Dict[str, Any]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return {"ok": False}
            blocked_412 = list((job.get("gpu_wait") or {}).get("blocked_412_accounts") or [])
            if not blocked_412 and force_interrupt_412:
                blocked_412 = list(job.get("accounts") or [])
            ev = self._retry_events.get(job_id)

        stopped_accounts: List[str] = []
        if force_interrupt_412 and blocked_412:
            for acct in blocked_412:
                try:
                    self.adapter.stop_runtime(account=str(acct), session_name=None, stop_all_for_account=True)
                    stopped_accounts.append(str(acct))
                    self._log(job_id, f"🛑 已按用户确认释放账号 {acct} 的已有 Colab 实例 (412)，立即重新抢卡...")
                except Exception as exc:
                    self._log(job_id, f"⚠️ 释放账号 {acct} 已有实例失败：{exc}")

        if ev is not None:
            ev.set()
        return {"ok": True, "stopped_accounts": stopped_accounts}


    def cancel_job(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return False
            ev = self._cancel_events.get(job_id)
            if ev is not None:
                ev.set()
            rev = self._retry_events.get(job_id)
            if rev is not None:
                rev.set()
            job["state"] = "cancelled"
            job["auto_resume_pending"] = False
            job["gpu_wait"] = {"round": 0, "attempts": 0, "next_retry_sec": 0, "last_reason": ""}
            job["status_text"] = "已手动中止挂机并释放算力" if job.get("goal_mode") else "已请求取消任务"
            self._save_job_locked(job)
        self._stop_anchor_watcher(job_id)
        if (self._jobs.get(job_id) or {}).get("mode") == "pro":
            self._stop_all_pro_sessions_for_job(job_id)
        return True


    def dismiss_auto_resume(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return False
            job["auto_resume_pending"] = False
            self._save_job_locked(job)
            return True


    @staticmethod
    def _resolve_act_plan(
        mode: str,
        preset_key: str,
        dur_cfg: Dict[str, Any],
        pacing_mode: str = "narrative",
    ) -> Tuple[int, int, bool]:
        """Resolve (num_acts, frames_per_act, is_micro_720p) with pacing_mode support and Free T4 5s micro-act protection."""
        secs = int(dur_cfg["seconds"])
        if mode == "free" and preset_key in {"quality", "quality_480p"} and secs > 5:
            return max(1, secs // 5), 124, True
        pm_key = (pacing_mode or "narrative").strip().lower()
        pm_cfg = PACING_MODES.get(pm_key) or PACING_MODES["narrative"]
        plan = (pm_cfg.get("plans") or {}).get(str(secs))
        if isinstance(plan, dict):
            return int(plan["acts"]), int(plan["frames_per_act"]), False
        return int(dur_cfg["acts"]), int(dur_cfg["frames_per_act"]), False


    def resume_job(
        self,
        job_id: str,
        accounts: Optional[Sequence[str]] = None,
        *,
        account_tiers: Optional[Dict[str, str]] = None,
        drive_cache: Optional[bool] = None,
        drive_cache_account: Optional[str] = None,
        drive_check_updates: Optional[bool] = None,
        wait_policy: Optional[str] = None,
        force_interrupt: bool = False,
        allow_parallel: bool = False,
        goal_mode: Optional[bool] = None,
        goal_auto_anchor: Optional[bool] = None,
        goal_max_hours: Optional[float] = None,
        goal_min_ccu_guard: Optional[float] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise ValueError(f"任务不存在: {job_id}")
            if str(job.get("job_type") or "") in AUX_JOB_TYPES:
                raise ValueError("预热或 AI 导演等辅助任务不支持断点续拍，请重新发起。")
            if job.get("state") == "running":
                return self.get_job(job_id) or job
            mode_s = str(job["mode"])
            merged_tiers = dict(job.get("account_tiers") or {})
            if isinstance(account_tiers, dict):
                merged_tiers.update({str(k): str(v) for k, v in account_tiers.items()})
            target_accts = list(accounts) if accounts is not None else list(job.get("accounts") or [])

        self._await_previous_worker_exit(job_id)

        # Refresh missing tiers from local adapter cache so multi-account Pro/Free resume always validates cleanly
        if any(a not in merged_tiers for a in target_accts):
            with contextlib.suppress(Exception):
                acc_data = self.adapter.list_accounts(refresh_usage=False)
                for item in (acc_data.get("accounts") or [] if isinstance(acc_data, dict) else []):
                    if isinstance(item, dict):
                        an = str(item.get("account") or item.get("name") or "")
                        if an:
                            merged_tiers.setdefault(an, str(item.get("tier") or "free").lower())

        validated = validate_mode_and_accounts(
            mode=mode_s,
            accounts=target_accts,
            account_tiers=merged_tiers,
            gpu=str(job.get("gpu") or "T4"),
            high_mem=bool(job.get("high_mem")),
        )
        local_conflicts = self.find_account_conflicts(
            validated["accounts"],
            check_remote=False,
            exclude_job_id=job_id,
            include_any_active_job=True,
        )
        if local_conflicts:
            has_hard_overlap = any(c.get("account_overlap", True) for c in local_conflicts)
            if force_interrupt:
                self._interrupt_conflicting_work(
                    local_conflicts,
                    target_mode=mode_s,
                    target_gpu=str(job.get("gpu") or "T4"),
                )
            elif allow_parallel and not has_hard_overlap:
                pass
            else:
                first = local_conflicts[0]
                msg = (
                    f"账号 {first['account']} 当前正被任务「{first['title']}」占用，直接断点续拍会互抢算力；请确认是否停止旧任务后再续拍。"
                    if has_hard_overlap
                    else f"当前已有任务「{first['title']}」正在处理中（{first['account']}），同时断点续拍可能竞争资源，请二次确认。"
                )
                raise AccountConflictError(msg, conflicts=local_conflicts)

        upgraded_micro = False
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise ValueError(f"任务不存在: {job_id}")
            job["accounts"] = validated["accounts"]
            job["account_tiers"] = {k: merged_tiers.get(k, mode_s) for k in validated["accounts"]}
            if drive_cache is not None:
                job["drive_cache"] = bool(drive_cache)
            if drive_cache_account is not None:
                req_drive_acct = str(drive_cache_account).strip() or "auto"
                prev_resolved = str(job.get("drive_cache_resolved_account") or "").strip()
                prev_acct = str(job.get("drive_cache_account") or "auto").strip()
                if req_drive_acct == "auto" and prev_resolved:
                    job["drive_cache_account"] = prev_resolved
                elif req_drive_acct == "auto" and prev_acct and prev_acct != "auto":
                    job["drive_cache_account"] = prev_acct
                else:
                    job["drive_cache_account"] = req_drive_acct
            if drive_check_updates is not None:
                job["drive_check_updates"] = bool(drive_check_updates)
            if wait_policy is not None and str(wait_policy).strip().lower() in WAIT_POLICY_MAP:
                job["wait_policy"] = str(wait_policy).strip().lower()
            if goal_mode is not None:
                job["goal_mode"] = bool(goal_mode)
            if goal_auto_anchor is not None:
                job["goal_auto_anchor"] = bool(goal_auto_anchor)
            if goal_max_hours is not None:
                job["goal_max_hours"] = max(0.0, float(goal_max_hours))
            if goal_min_ccu_guard is not None:
                job["goal_min_ccu_guard"] = max(0.0, float(goal_min_ccu_guard))
            if job.get("goal_mode") and mode_s == "free":
                job["wait_policy"] = "persistent"
            job["auto_resume_pending"] = False

            phase = str(job.get("phase") or "audition")
            sb_confirmed = bool((job.get("storyboard") or {}).get("confirmed"))
            if phase == "audition" and job.get("anchor_ref_path") and Path(str(job["anchor_ref_path"])).is_file():
                if bool(job.get("use_storyboard")) and not sb_confirmed:
                    phase = "storyboard"
                    job["phase"] = "storyboard"
                else:
                    phase = "production"
                    job["phase"] = "production"
            elif phase == "storyboard_regen" and not job.get("_pending_kf_regen"):
                phase = "storyboard"
                job["phase"] = "storyboard"

            # Upgrade unstarted Free T4 720p (>5s) jobs from 15s/act to 5s micro-acts to avoid ~100m VM recycle loss
            done_cnt = sum(1 for a in (job.get("acts") or []) if a.get("status") in {"done", "completed"})
            if (
                mode_s == "free"
                and str(job.get("preset_key") or "") == "quality"
                and int(job.get("duration_sec") or 0) > 5
                and int(job.get("frames_per_act") or 360) > 124
                and done_cnt == 0
            ):
                new_acts = max(1, int(job["duration_sec"]) // 5)
                job["num_acts"] = new_acts
                job["frames_per_act"] = 124
                job["micro_720p_sliced"] = True
                job["acts"] = [
                    {
                        "act_index": i,
                        "status": "pending",
                        "account": "",
                        "duration_sec": 0.0,
                        "mp4_path": "",
                        "previews": [],
                        "message": "等待排期",
                    }
                    for i in range(1, new_acts + 1)
                ]
                upgraded_micro = True
            else:
                for act in (job.get("acts") or []):
                    if act.get("status") == "running":
                        act["status"] = "pending"

            # Clear stale runtime/preview/progress from dead previous run so cooled dead accounts never jump priority
            if job.get("state") in {"failed", "cancelled", "paused"}:
                job["active_runtime"] = None
            job["live_preview_url"] = ""
            job["live_preview_at"] = ""
            job["remote_preview_path"] = ""
            num_a = max(1, int(job.get("num_acts") or 1))
            done_now = sum(1 for a in (job.get("acts") or []) if a.get("status") in {"done", "completed"})
            job["progress_pct"] = (
                round(25.0 + 70.0 * (done_now / num_a), 1)
                if phase == "production"
                else (25.0 if phase in {"storyboard", "storyboard_regen"} else 0.0)
            )
            job["state"] = "running"
            job["error"] = ""
            job["status_text"] = "正在从断点恢复任务..."
            self._cancel_events[job_id] = threading.Event()
            self._retry_events[job_id] = threading.Event()
            self._save_job_locked(job)

        if upgraded_micro:
            self._log(job_id, f"🛡️ 续拍已自动切换为 {job['num_acts']} 段 × 5 秒微幕（Free T4 720p 防 100 分钟回收保护）。")
        self._stop_anchor_watcher(job_id)
        self._launch_phase_thread(job_id, phase)
        return self.get_job(job_id) or {}


    def _launch_phase_thread(self, job_id: str, phase: str) -> None:
        target_map = {
            "audition": self._run_audition_worker,
            "storyboard": self._run_storyboard_worker,
            "storyboard_regen": self._run_storyboard_regen_worker,
            "production": self._run_production_worker,
        }
        target = target_map.get(phase, self._run_production_worker)

        def _guarded_target(jid: str) -> None:
            try:
                target(jid)
            except HybridFreeTimeoutError as hb_exc:
                self._record_hybrid_free_timeout(jid, hb_exc)

        th = threading.Thread(target=_guarded_target, args=(job_id,), name=f"h3-{phase}-{job_id}", daemon=True)
        with self._lock:
            self._worker_threads[job_id] = th
        th.start()


    def _save_live_preview_bytes(self, job_id: str, raw_bytes: bytes, mtime_val: float) -> Tuple[str, str]:
        live_dir = self.jobs_dir / job_id / "live"
        live_dir.mkdir(parents=True, exist_ok=True)
        dst = live_dir / "live_preview.jpg"
        tmp = live_dir / f".live_preview.{uuid.uuid4().hex[:6]}.tmp"
        try:
            tmp.write_bytes(raw_bytes)
            _atomic_replace_with_retry(tmp, dst)
        finally:
            with contextlib.suppress(OSError):
                if tmp.exists():
                    tmp.unlink()
        ts_int = int(mtime_val or time.time())
        url = f"/api/jobs/{job_id}/files/live/live_preview.jpg?t={ts_int}"
        at = time.strftime("%H:%M:%S")
        with self._lock:
            j = self._jobs.get(job_id)
            if j:
                j["live_preview_url"] = url
                j["live_preview_frames"] = [url]
                j["live_preview_at"] = at
                self._save_job_locked(j)
        return url, at


    def _save_live_preview_frames(self, job_id: str, frames_bytes: List[bytes], mtime_val: float) -> Tuple[List[str], str]:
        live_dir = self.jobs_dir / job_id / "live"
        live_dir.mkdir(parents=True, exist_ok=True)
        ts_int = int(mtime_val or time.time())
        urls: List[str] = []
        for idx, raw_b in enumerate(frames_bytes[:4]):
            fname = f"live_preview_{idx}.jpg"
            dst = live_dir / fname
            tmp = live_dir / f".{fname}.{uuid.uuid4().hex[:6]}.tmp"
            try:
                tmp.write_bytes(raw_b)
                _atomic_replace_with_retry(tmp, dst)
            finally:
                with contextlib.suppress(OSError):
                    if tmp.exists():
                        tmp.unlink()
            urls.append(f"/api/jobs/{job_id}/files/live/{fname}?t={ts_int}")
        if frames_bytes:
            rep_b = frames_bytes[len(frames_bytes) // 2] if len(frames_bytes) >= 2 else frames_bytes[0]
            dst_main = live_dir / "live_preview.jpg"
            tmp_main = live_dir / f".live_preview.{uuid.uuid4().hex[:6]}.tmp"
            try:
                tmp_main.write_bytes(rep_b)
                _atomic_replace_with_retry(tmp_main, dst_main)
            finally:
                with contextlib.suppress(OSError):
                    if tmp_main.exists():
                        tmp_main.unlink()
        primary_url = urls[len(urls) // 2] if len(urls) >= 2 else (urls[0] if urls else "")
        at = time.strftime("%H:%M:%S")
        with self._lock:
            j = self._jobs.get(job_id)
            if j:
                j["live_preview_url"] = primary_url
                j["live_preview_frames"] = urls
                j["live_preview_at"] = at
                self._save_job_locked(j)
        return urls, at


    def set_auto_preview(self, job_id: str, enabled: bool) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return False
            job["auto_preview"] = bool(enabled)
            self._save_job_locked(job)
        return True


    def fetch_live_preview_now(self, job_id: str) -> Dict[str, Any]:
        now = time.time()
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return {"ok": False, "message": "任务不存在"}
            if job.get("state") != "running":
                return {"ok": False, "message": "任务当前未处于运行中，无法抓取实时预览"}
            rt = job.get("active_runtime")
            remote_prev = str(job.get("remote_preview_path") or "")
            if not isinstance(rt, dict) or not rt.get("account") or not rt.get("session_name") or not remote_prev:
                return {"ok": False, "message": "云端推理尚未就绪，请稍候再试"}
            last_ts = float(job.get("last_preview_fetch_ts") or 0.0)
            if now - last_ts < 8.0:
                rem = max(1, int(round(8.0 - (now - last_ts))))
                return {"ok": False, "rate_limited": True, "message": f"请 {rem} 秒后再手动刷新（防频繁请求风控）"}
            job["last_preview_fetch_ts"] = now
            acct = str(rt["account"])
            sess = str(rt["session_name"])
            self._save_job_locked(job)

        code = (
            "import base64, json, pathlib\n"
            f"p = pathlib.Path({remote_prev!r})\n"
            "frames = []\n"
            "mt = 0.0\n"
            "tot = 0\n"
            "for _fi in range(4):\n"
            "    _fp = p.parent / f'live_preview_{_fi}.jpg'\n"
            "    if _fp.is_file():\n"
            "        _fst = _fp.stat()\n"
            "        if 0 < _fst.st_size <= 90000 and tot + _fst.st_size <= 320000:\n"
            "            frames.append(_fp)\n"
            "            tot += _fst.st_size\n"
            "            if _fst.st_mtime > mt: mt = _fst.st_mtime\n"
            "if frames:\n"
            "    print(json.dumps({'frames_b64': [base64.b64encode(_fp.read_bytes()).decode('ascii') for _fp in frames], 'mtime': mt}))\n"
            "elif p.is_file() and 0 < p.stat().st_size <= 120000:\n"
            "    print(json.dumps({'b64': base64.b64encode(p.read_bytes()).decode('ascii'), 'mtime': p.stat().st_mtime}))\n"
            "else:\n"
            "    print(json.dumps({'b64': ''}))\n"
        )
        try:
            res = self.adapter.exec_code(
                account=acct,
                session_name=sess,
                code=code,
                auto_create=False,
                timeout_sec=20.0,
            )
            stdout = str(res.get("stdout") or "").strip()
            payload = json.loads(stdout.splitlines()[-1]) if stdout else {}
            frames_b64 = payload.get("frames_b64")
            if isinstance(frames_b64, list) and frames_b64:
                raw_frames = [base64.b64decode(str(x)) for x in frames_b64 if x]
                if raw_frames:
                    urls, at = self._save_live_preview_frames(job_id, raw_frames, float(payload.get("mtime") or time.time()))
                    return {"ok": True, "url": urls[0], "frames": urls, "updated_at": at}
            b64 = str(payload.get("b64") or "")
            if not b64:
                return {"ok": False, "message": "暂无可预览画面（模型尚在下载/加载或未出首帧）"}
            raw = base64.b64decode(b64)
            url, at = self._save_live_preview_bytes(job_id, raw, float(payload.get("mtime") or time.time()))
            return {"ok": True, "url": url, "frames": [url], "updated_at": at}
        except Exception as exc:
            return {"ok": False, "message": f"抓取预览失败：{exc}"}


    def shutdown(self) -> None:
        self._shutting_down = True
        for jid in list(self._cancel_events):
            self._cancel_events[jid].set()
        for jid in list(self._retry_events):
            self._retry_events[jid].set()
        for jid in list(self._watcher_stops):
            self._stop_anchor_watcher(jid)
        pro_stop_jids: List[str] = list(self._warm_lease_stops)
        with self._lock:
            for jid, job in self._jobs.items():
                if not isinstance(job, dict):
                    continue
                if str(job.get("mode") or "") != "pro":
                    continue
                wl = job.get("warm_lease") if isinstance(job.get("warm_lease"), dict) else {}
                if (
                    job.get("active_runtime")
                    or job.get("touched_pro_sessions")
                    or bool(wl.get("active"))
                ):
                    if jid not in pro_stop_jids:
                        pro_stop_jids.append(jid)
        for jid in pro_stop_jids:
            try:
                self._stop_all_pro_sessions_for_job(jid)
            except Exception:
                pass
        cur = threading.current_thread()
        with self._lock:
            threads = (
                list(self._worker_threads.values())
                + list(self._watcher_threads.values())
                + list(self._warm_lease_threads.values())
            )
        for th in threads:
            if th.is_alive() and th is not cur:
                th.join(timeout=3.0)
