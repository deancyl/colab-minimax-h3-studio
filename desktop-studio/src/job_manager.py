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

VALID_PRO_GPUS = ("L4", "T4", "A100", "G4", "H100")
WAIT_POLICY_MAP: Dict[str, Dict[str, Any]] = {
    "balanced_15m": {"key": "balanced_15m", "label": "持续守卡（默认 · 最多等 15 分钟）", "max_wait_sec": 900.0},
    "fast_3m": {"key": "fast_3m", "label": "快速重试（最多等 3 分钟）", "max_wait_sec": 180.0},
    "persistent": {"key": "persistent", "label": "死磕挂机（直到抢到 T4 或手动停止）", "max_wait_sec": 0.0},
}
_WIN_RESERVED_NAMES = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}
AUX_JOB_TYPES = frozenset({"drive_prewarm", "director_suggest"})


class AccountConflictError(ValueError):
    """Raised when selected account(s) already run another job or Colab session without force_interrupt."""

    def __init__(self, message: str, *, conflicts: Optional[List[Dict[str, Any]]] = None) -> None:
        super().__init__(message)
        self.conflicts = conflicts or []


def sanitize_filename(name: str, fallback: str = "file.bin") -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", (name or "").strip()).strip(". ")
    if not cleaned:
        cleaned = fallback
    if Path(cleaned).stem.upper() in _WIN_RESERVED_NAMES:
        cleaned = f"_{cleaned}"
    return cleaned


def _atomic_replace_with_retry(src: Path, dst: Path, retries: int = 8, base_delay: float = 0.04) -> None:
    delay = max(0.01, float(base_delay))
    for attempt in range(max(1, int(retries))):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt >= retries - 1:
                raise
            time.sleep(delay)
            delay = min(0.5, delay * 1.5)


def atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
            fh.flush()
        _atomic_replace_with_retry(tmp, path)
    finally:
        with contextlib.suppress(OSError):
            if tmp.exists():
                tmp.unlink()


def safe_read_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else None
    except Exception:
        backup = path.with_name(f"{path.name}.corrupted.{int(time.time())}")
        with contextlib.suppress(OSError):
            if not backup.exists():
                shutil.copy2(path, backup)
        return None


def validate_mode_and_accounts(
    *,
    mode: str,
    accounts: Sequence[str],
    account_tiers: Dict[str, str],
    gpu: str = "T4",
    high_mem: bool = False,
) -> Dict[str, Any]:
    mode_clean = (mode or "free").strip().lower()
    if mode_clean not in {"free", "pro"}:
        raise ValueError(f"不支持的运行模式: {mode!r}")

    unique_accounts: List[str] = []
    seen = set()
    for a in accounts:
        s = str(a or "").strip()
        if s and s not in seen:
            seen.add(s)
            unique_accounts.append(s)
    if not unique_accounts:
        raise ValueError("请先选择至少 1 个 Colab 账号。")

    tiers_norm = {k: str(v or "free").strip().lower() for k, v in (account_tiers or {}).items()}
    if mode_clean == "free":
        bad = [a for a in unique_accounts if tiers_norm.get(a, "free") != "free"]
        if bad:
            raise ValueError(f"免费模式严禁混入付费 Pro 账号（请仅勾选免费账号）：{', '.join(bad)}")
        return {
            "mode": "free",
            "accounts": unique_accounts,
            "gpu": "T4",
            "high_mem": False,
        }

    bad_free = [a for a in unique_accounts if tiers_norm.get(a, "free") != "pro"]
    if bad_free:
        raise ValueError(f"Pro 付费模式请选择 Pro 账号（不可包含免费号）：{', '.join(bad_free)}")
    gpu_up = (gpu or "L4").strip().upper()
    if gpu_up not in VALID_PRO_GPUS:
        raise ValueError(f"不支持的 Pro 显卡型号: {gpu_up}（可选 {', '.join(VALID_PRO_GPUS)}）")
    return {
        "mode": "pro",
        "accounts": unique_accounts,
        "gpu": gpu_up,
        "high_mem": bool(high_mem),
    }


def _is_failover_error(err_text: str, code: str = "") -> bool:
    c = (code or "").upper()
    if c == "NO_GPU":
        return False
    low = (err_text or "").lower()
    markers = (
        "503", "502", "504", "429", "412", "404", "rate_limit", "too many", "toomanyassignments",
        "service unavailable", "connection was lost", "sessionnotfound", "not longer active",
        "no longer active", "rpc_timeout", "proxy", "unavail", "quota", "timeout", "timed out",
        "oom", "outofmemory", "sslerror", "ssleoferror", "unexpected_eof_while_reading",
        "eof occurred in violation of protocol", "max retries exceeded", "connection aborted",
        "connection reset", "remotedisconnected", "broken pipe", "httpsconnectionpool",
        "connectionerror", "chunkedencodingerror", "protocolerror", "incompleteread",
        "no space left", "localentrynotfounderror", "hf_hub", "killed",
        "winerror 5", "winerror 32", "permissionerror", "permission denied",
        "拒绝访问", "另一个程序正在使用此文件", "rpc_process_error",
    )
    return any(m in low or m in c.lower() for m in markers)


def _is_non_retryable_remote_error(err_text: str, code: str = "") -> bool:
    """Detect deterministic config/syntax/auth/budget errors that must fail fast instead of burning retries/CCU."""
    low = (err_text or "").lower()
    c_low = (code or "").lower()
    if any(
        tok in low or tok in c_low
        for tok in (
            "multi_prompts_gen_type",
            "syntaxerror",
            "invalid_hardware",
            "no_gpu",
            "止损红线",
            "授权失效",
            "最长守望时长",
            "need_auth",
            "invalid_grant",
            "不支持的",
        )
    ):
        return True
    return False


def _classify_acquire_error(err_text: str, code: str = "") -> str:
    c = (code or "").upper()
    if c == "NO_GPU":
        return "fatal"
    low = (err_text or "").lower()
    if c in {"NEED_AUTH", "ACCOUNT_NOT_FOUND"} or any(
        m in low for m in ("401", "invalid_grant", "unauthorized", "need_auth", "re-authenticate", "token expired")
    ):
        return "auth"
    if "403" in low or "forbidden" in low:
        return "forbidden_transient"
    if c == "TOO_MANY_ASSIGNMENTS" or "412" in low or "too many" in low or "toomanyassignments" in low:
        return "too_many"
    if c == "QUOTA_EXCEEDED" or any(
        m in low for m in ("429", "usage limit", "quota", "insufficient", "cannot connect to gpu backend", "resource exhausted")
    ):
        return "quota"
    if _is_failover_error(err_text, code):
        return "transient"
    return "fatal"


def _summarize_acquire_error(err_text: str, limit: int = 96) -> str:
    text = " ".join(str(err_text or "").split())
    if not text:
        return "503"
    if len(text) <= limit:
        return text
    if ": " in text:
        head, tail = text.rsplit(": ", 1)
        tail = tail.strip()
        if tail and len(tail) + 6 < limit:
            prefix_len = max(16, limit - len(tail) - 5)
            return f"{head[:prefix_len]}... : {tail}"
    return f"{text[:max(16, limit - 3)]}..."


def _build_micro_act_action(
    prompts_list: Sequence[str],
    act_idx_1based: int,
    total_acts: int,
) -> Tuple[str, int, int, int]:
    """Map micro-act index to (progressive_action_text, macro_act_1based, sub_idx_1based, sub_total).

    When 4 macro acts are sliced into 12x5s micro-acts, injects 3-stage progression cues so
    consecutive 5s clips evolve smoothly instead of repeating the same static phrase 3 times.
    """
    plist = [str(p or "").strip() for p in (prompts_list or []) if str(p or "").strip()] or ["自然流畅地完成表演动作"]
    n_macro = len(plist)
    tot = max(1, int(total_acts))
    idx0 = max(0, min(tot - 1, int(act_idx_1based) - 1))
    if tot <= n_macro:
        macro_idx = min(idx0, n_macro - 1)
        return plist[macro_idx], macro_idx + 1, 1, 1

    macro_idx = min(n_macro - 1, (idx0 * n_macro) // tot)
    base_action = plist[macro_idx]
    group_indices = [k for k in range(tot) if min(n_macro - 1, (k * n_macro) // tot) == macro_idx]
    sub_total = max(1, len(group_indices))
    sub_idx = (group_indices.index(idx0) + 1) if idx0 in group_indices else 1
    if sub_total <= 1:
        return base_action, macro_idx + 1, 1, 1
    has_explicit_beats = (
        "||" in base_action
        or "\n" in base_action
        or bool(re.search(r"\[\s*(?:拍\s*\d+|beat\s*\d+|\d+(?:\.\d+)?\s*[-~～至]\s*\d+(?:\.\d+)?\s*s?)\s*\]", base_action, re.IGNORECASE))
    )
    if has_explicit_beats:
        beats = split_action_into_beats(base_action, sub_total)
        return beats[min(len(beats) - 1, sub_idx - 1)], macro_idx + 1, sub_idx, sub_total
    if sub_idx == 1:
        cue = f"[Stage 1/{sub_total} - Entry] Smoothly initiate the movement from the previous pose: {base_action}"
    elif sub_idx >= sub_total:
        cue = f"[Stage {sub_idx}/{sub_total} - Flowing Transition] Complete the gesture gracefully with natural posture progression and prepare a smooth lead-in to the next beat: {base_action}"
    else:
        mid_stages = (
            ("Action Progression", "Develop the motion with fluid body weight shift and subtle camera tracking"),
            ("Dynamic Peak", "Amplify the gesture into an expressive mid-shot climax with lively movement"),
            ("Expressive Follow-Through", "Sustain kinetic momentum with natural secondary motion and framing shift"),
        )
        stage_label, stage_desc = mid_stages[(sub_idx - 2) % len(mid_stages)]
        cue = f"[Stage {sub_idx}/{sub_total} - {stage_label}] {stage_desc}: {base_action}"
    return cue, macro_idx + 1, sub_idx, sub_total


class H3JobManager:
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
        t4_retry_schedule_sec: Optional[Sequence[float]] = None,
        t4_stagger_sec: float = 1.5,
        t4_quota_cooldown_sec: float = 600.0,
        t4_too_many_cooldown_sec: float = 180.0,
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
        self.t4_retry_schedule_sec = tuple(float(x) for x in (t4_retry_schedule_sec or (4.0, 6.0, 9.0, 12.0)))
        self.t4_stagger_sec = max(0.0, float(t4_stagger_sec))
        self.t4_quota_cooldown_sec = max(0.05, float(t4_quota_cooldown_sec))
        self.t4_too_many_cooldown_sec = max(0.05, float(t4_too_many_cooldown_sec))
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
                and data.get("state") == "awaiting_anchor"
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
                if j.get("state") not in {"running", "waiting_gpu", "awaiting_anchor"}:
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
        user_bgm: Optional[Tuple[str, bytes]] = None,
        reuse_warm_job_id: str = "",
        job_type: str = "standard",
        remix_staging_id: str = "",
        remix_frames: Optional[Sequence[Optional[Tuple[str, bytes]]]] = None,
        pacing_mode: str = "narrative",
    ) -> Dict[str, Any]:
        validated = validate_mode_and_accounts(
            mode=mode,
            accounts=accounts,
            account_tiers=account_tiers,
            gpu=gpu,
            high_mem=high_mem,
        )
        policy_clean = (wait_policy or "balanced_15m").strip().lower()
        if policy_clean not in WAIT_POLICY_MAP:
            policy_clean = "balanced_15m"
        if bool(goal_mode) and validated["mode"] == "free":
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

        job_type_clean = (job_type or "standard").strip().lower()
        if job_type_clean not in {"standard", "remix"}:
            job_type_clean = "standard"
        is_remix = job_type_clean == "remix"

        has_ref = bool(user_ref and user_ref[1])
        if (not is_remix) and skip_audition and not has_ref:
            raise ValueError("仅当上传了「主角定妆图」时才可跳过 5 秒试镜直接连拍。")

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

        job: Dict[str, Any] = {
            "job_id": job_id,
            "job_type": job_type_clean,
            "remix_keyframes": remix_keyframe_paths,
            "title": safe_title,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "phase": start_phase,
            "state": "running",
            "progress_pct": 0.0,
            "status_text": (
                "正在调度跳过试镜直接连拍..."
                if skip_audition
                else ("正在启动 5 秒清晰试镜..." if aud_preset_clean == "balanced" else "正在启动 5 秒极速试镜...")
            ),
            "mode": validated["mode"],
            "accounts": validated["accounts"],
            "account_tiers": {k: account_tiers.get(k, validated["mode"]) for k in validated["accounts"]},
            "gpu": validated["gpu"],
            "high_mem": validated["high_mem"],
            "duration_sec": dur_cfg["seconds"],
            "pacing_mode": pacing_clean,
            "num_acts": plan_acts,
            "frames_per_act": plan_frames,
            "micro_720p_sliced": is_micro_720p,
            "preset_key": preset_key,
            "preset_label": _resolved_preset_label,
            "audition_preset": aud_preset_clean,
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
        self._launch_phase_thread(job_id, start_phase)
        return self.get_job(job_id) or job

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

    def continue_production(self, job_id: str, anchor_choice: str = "cand_2") -> Dict[str, Any]:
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
                    raise ValueError(f"未找到试镜候选图 {choice}，请先完成 5 秒试镜。")
                shutil.copy2(cand, anchor_dst)
            elif not anchor_dst.is_file():
                raise ValueError("请先选定试镜候选帧或上传主角定妆图。")

            job["anchor_ref_path"] = str(anchor_dst)
            job["anchor_choice"] = choice
            job["phase"] = "production"
            job["state"] = "running"
            job["error"] = ""
            job["status_text"] = "已锁定定妆帧，准备连拍完整视频..."
            self._cancel_events[job_id] = threading.Event()
            self._retry_events[job_id] = threading.Event()
            self._save_job_locked(job)

        self._stop_anchor_watcher(job_id)
        self._launch_phase_thread(job_id, "production")
        return self.get_job(job_id) or {}

    def _stop_pro_warm_lease_watcher(self, job_id: str) -> None:
        with self._lock:
            self._warm_lease_gens[job_id] = self._warm_lease_gens.get(job_id, 0) + 1
            ev = self._warm_lease_stops.pop(job_id, None)
            if ev is not None:
                ev.set()

    def _start_pro_warm_lease_watcher(self, job_id: str) -> None:
        self._stop_pro_warm_lease_watcher(job_id)
        with self._lock:
            job = self._jobs.get(job_id)
            wl = job.get("warm_lease") if isinstance(job, dict) else None
            if not job or not isinstance(wl, dict) or not wl.get("active"):
                return
            acct = str(wl.get("account") or "")
            sess = str(wl.get("session_name") or "")
            if not acct or not sess:
                return
            gen = self._warm_lease_gens.get(job_id, 0) + 1
            self._warm_lease_gens[job_id] = gen
            stop_ev = threading.Event()
            self._warm_lease_stops[job_id] = stop_ev
            grace_sec = max(0.05, float(self.pro_post_idle_stop_sec))

        def _watch_warm_lease() -> None:
            deadline = time.monotonic() + grace_sec
            while not self._shutting_down:
                rem = max(0.0, deadline - time.monotonic())
                with self._lock:
                    if self._warm_lease_gens.get(job_id) != gen:
                        return
                    j = self._jobs.get(job_id)
                    if not j or not isinstance(j.get("warm_lease"), dict) or not j["warm_lease"].get("active"):
                        return
                    j["warm_lease"]["remaining_sec"] = int(round(rem))
                    self._save_job_locked(j)
                if rem <= 0.0:
                    break
                step = min(0.2, rem) if grace_sec <= 5.0 else (min(1.0, rem) if grace_sec <= 15.0 else min(5.0, rem))
                if stop_ev.wait(step):
                    return
            with self._lock:
                if self._warm_lease_gens.get(job_id) != gen:
                    return
                j = self._jobs.get(job_id)
                if not j or not isinstance(j.get("warm_lease"), dict) or not j["warm_lease"].get("active"):
                    return
            self._stop_all_pro_sessions_for_job(job_id)
            self._log(job_id, f"⏱️ Pro 热机宽限期（{int(round(grace_sec))}s）已到期，已自动停机止损（{acct} / {sess}）。")

        th = threading.Thread(target=_watch_warm_lease, name=f"h3-warm-lease-{job_id}", daemon=True)
        with self._lock:
            self._warm_lease_threads[job_id] = th
        th.start()

    def _find_warm_pro_lease_for_job(
        self,
        *,
        mode: str,
        accounts: Sequence[str],
        gpu: str,
        high_mem: bool,
        reuse_warm_job_id: str = "",
    ) -> Optional[Tuple[str, Dict[str, Any]]]:
        if str(mode).lower() != "pro":
            return None
        acct_set = {str(a).strip() for a in accounts if str(a).strip()}
        gpu_up = str(gpu or "").strip().upper()
        want_hm = bool(high_mem)
        now_ts = time.time()

        def _matches(j: Dict[str, Any]) -> bool:
            if j.get("state") != "completed" or str(j.get("mode") or "").lower() != "pro":
                return False
            wl = j.get("warm_lease")
            if not isinstance(wl, dict) or not wl.get("active"):
                return False
            if float(wl.get("expires_at") or 0.0) <= now_ts and int(wl.get("remaining_sec") or 0) <= 0:
                return False
            if str(wl.get("account") or "") not in acct_set:
                return False
            if str(wl.get("gpu") or "").upper() != gpu_up:
                return False
            if bool(wl.get("high_mem", False)) != want_hm:
                return False
            return bool(wl.get("session_name"))

        with self._lock:
            if reuse_warm_job_id:
                j_pref = self._jobs.get(str(reuse_warm_job_id).strip())
                if j_pref and _matches(j_pref):
                    return str(j_pref["job_id"]), dict(j_pref["warm_lease"])
            cands = [
                (str(j["job_id"]), dict(j["warm_lease"]))
                for j in self._jobs.values()
                if _matches(j)
            ]
        if not cands:
            return None
        cands.sort(key=lambda item: float(item[1].get("expires_at") or 0.0), reverse=True)
        return cands[0]

    def _claim_warm_pro_lease(self, donor_job_id: str, new_job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            donor = self._jobs.get(donor_job_id)
            if not donor or not isinstance(donor.get("warm_lease"), dict) or not donor["warm_lease"].get("active"):
                return None
            wl = donor["warm_lease"]
            acct = str(wl.get("account") or "")
            sess = str(wl.get("session_name") or "")
            gpu = str(wl.get("gpu") or donor.get("gpu") or "")
            hm = bool(wl.get("high_mem", donor.get("high_mem", False)))
            if not acct or not sess:
                return None
            self._stop_pro_warm_lease_watcher(donor_job_id)
            wl["active"] = False
            wl["remaining_sec"] = 0
            wl["handed_off_to"] = new_job_id
            donor["active_runtime"] = None
            donor["touched_pro_sessions"] = []
            self._save_job_locked(donor)
        self._log(donor_job_id, f"🔥 热机已无损移交给新任务 {new_job_id}（{acct} / {sess}）。")
        return {
            "account": acct,
            "session_name": sess,
            "mode": "pro",
            "gpu": gpu,
            "high_mem": hm,
            "reused_from_job_id": donor_job_id,
        }

    def release_job_runtime(self, job_id: str) -> Dict[str, Any]:
        self._stop_anchor_watcher(job_id)
        self._stop_pro_warm_lease_watcher(job_id)
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError(f"任务不存在: {job_id}")
            rt = job.get("active_runtime")
            wl = job.get("warm_lease") if isinstance(job.get("warm_lease"), dict) else None
            targets: List[Dict[str, Any]] = []
            if isinstance(rt, dict) and rt.get("account") and rt.get("session_name"):
                targets.append({"account": str(rt["account"]), "session_name": str(rt["session_name"])})
            if wl and wl.get("active") and wl.get("account") and wl.get("session_name"):
                pair = {"account": str(wl["account"]), "session_name": str(wl["session_name"])}
                if pair not in targets:
                    targets.append(pair)
        stopped = []
        for target in targets:
            try:
                self.adapter.stop_runtime(
                    account=str(target["account"]),
                    session_name=str(target["session_name"]),
                    stop_all_for_account=False,
                )
                stopped.append(target)
                self._log(job_id, f"🛑 已手动释放运行时：{target['account']} / {target['session_name']}")
            except Exception as exc:
                self._log(job_id, f"⚠️ 释放运行时失败：{exc}")
        with self._lock:
            j = self._jobs.get(job_id)
            if j is not None:
                j["active_runtime"] = None
                j["touched_pro_sessions"] = []
                j["pro_countdown_sec"] = 0
                if isinstance(j.get("warm_lease"), dict):
                    j["warm_lease"]["active"] = False
                    j["warm_lease"]["remaining_sec"] = 0
                self._save_job_locked(j)
        return {"ok": True, "stopped": stopped}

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
            if phase == "audition" and job.get("anchor_ref_path") and Path(str(job["anchor_ref_path"])).is_file():
                phase = "production"
                job["phase"] = "production"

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
            job["progress_pct"] = round(25.0 + 70.0 * (done_now / num_a), 1) if phase == "production" else 0.0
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
        target = self._run_audition_worker if phase == "audition" else self._run_production_worker
        th = threading.Thread(target=target, args=(job_id,), name=f"h3-{phase}-{job_id}", daemon=True)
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
                j["live_preview_at"] = at
                self._save_job_locked(j)
        return url, at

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
            "if p.is_file() and 0 < p.stat().st_size <= 120000:\n"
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
            b64 = str(payload.get("b64") or "")
            if not b64:
                return {"ok": False, "message": "暂无可预览画面（模型尚在下载/加载或未出首帧）"}
            raw = base64.b64decode(b64)
            url, at = self._save_live_preview_bytes(job_id, raw, float(payload.get("mtime") or time.time()))
            return {"ok": True, "url": url, "updated_at": at}
        except Exception as exc:
            return {"ok": False, "message": f"抓取预览失败：{exc}"}

    def _ordered_accounts(self, job: Dict[str, Any]) -> List[str]:
        accounts = list(job.get("accounts") or [])
        if len(accounts) <= 1:
            return accounts
        rt = job.get("active_runtime")
        warm = str(rt.get("account") or "") if isinstance(rt, dict) else ""

        cooldown_rem: Dict[str, float] = {}
        try:
            acc_data = self.adapter.list_accounts(refresh_usage=False)
            raw_list = acc_data.get("accounts") if isinstance(acc_data, dict) else []
            now_utc = datetime.now(timezone.utc)
            for item in (raw_list or []):
                if not isinstance(item, dict):
                    continue
                name = str(item.get("account") or item.get("name") or "")
                cds = item.get("cooldowns")
                if not name or not isinstance(cds, dict):
                    continue
                max_rem = 0.0
                for until_str in cds.values():
                    if not isinstance(until_str, str) or not until_str.strip():
                        continue
                    try:
                        dt = datetime.fromisoformat(until_str.strip().replace("Z", "+00:00"))
                        if dt.tzinfo is None:
                            dt = dt.replace(tzinfo=timezone.utc)
                        rem = (dt - now_utc).total_seconds()
                        if rem > max_rem:
                            max_rem = rem
                    except ValueError:
                        continue
                if max_rem > 0:
                    cooldown_rem[name] = max_rem
        except Exception:
            pass

        orig_idx = {a: i for i, a in enumerate(accounts)}
        accounts.sort(
            key=lambda a: (
                0 if (warm and a == warm and cooldown_rem.get(a, 0.0) <= 0.0) else (1 if cooldown_rem.get(a, 0.0) <= 0.0 else 2),
                cooldown_rem.get(a, 0.0),
                orig_idx.get(a, 999),
            )
        )
        return accounts

    def _record_touched_session(self, job_id: str, account: str, session_name: str, mode: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            job["active_runtime"] = {"account": account, "session_name": session_name, "mode": mode}
            if mode == "pro":
                touched = job.setdefault("touched_pro_sessions", [])
                pair = {"account": account, "session_name": session_name}
                if pair not in touched:
                    touched.append(pair)
            self._save_job_locked(job)

    def _release_failed_pro_session(self, job_id: str, account: str, session_name: str) -> None:
        acct = str(account or "").strip()
        sess = str(session_name or "").strip()
        if not acct or not sess:
            return
        try:
            self.adapter.stop_runtime(account=acct, session_name=sess, stop_all_for_account=False)
            self._log(job_id, f"🛡️ Pro 账号 {acct} 故障切换前已释放异常运行时（{sess}），防暗烧 CCU")
        except Exception as exc:
            self._log(job_id, f"⚠️ 故障切换前释放 Pro 运行时失败 ({acct}/{sess}): {exc}")
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return
            touched = job.get("touched_pro_sessions")
            if isinstance(touched, list):
                job["touched_pro_sessions"] = [
                    p
                    for p in touched
                    if not (
                        isinstance(p, dict)
                        and str(p.get("account") or "") == acct
                        and str(p.get("session_name") or "") == sess
                    )
                ]
            rt = job.get("active_runtime")
            if (
                isinstance(rt, dict)
                and str(rt.get("account") or "") == acct
                and str(rt.get("session_name") or "") == sess
            ):
                job["active_runtime"] = None
            self._save_job_locked(job)

    def _stop_all_pro_sessions_for_job(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return
            pairs = list(job.get("touched_pro_sessions") or [])
            rt = job.get("active_runtime")
            if isinstance(rt, dict) and rt.get("account") and rt.get("session_name"):
                p = {"account": str(rt["account"]), "session_name": str(rt["session_name"])}
                if p not in pairs:
                    pairs.append(p)
        for pair in pairs:
            acct, sess = str(pair.get("account") or ""), str(pair.get("session_name") or "")
            if not acct or not sess:
                continue
            try:
                self.adapter.stop_runtime(account=acct, session_name=sess, stop_all_for_account=False)
                self._log(job_id, f"🛡️ Pro 运行时已安全释放：{acct} / {sess}")
            except Exception as exc:
                self._log(job_id, f"⚠️ 释放 Pro 运行时失败 ({acct}): {exc}")
        self._stop_pro_warm_lease_watcher(job_id)
        with self._lock:
            job = self._jobs.get(job_id)
            if job:
                job["active_runtime"] = None
                job["touched_pro_sessions"] = []
                job["pro_countdown_sec"] = 0
                if isinstance(job.get("warm_lease"), dict):
                    job["warm_lease"]["active"] = False
                    job["warm_lease"]["remaining_sec"] = 0
                self._save_job_locked(job)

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
        info = probe_media(mp4_path)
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
            "import json, os, pathlib, subprocess\n"
            f"st_p = pathlib.Path({remote_status_abs!r})\n"
            f"pid_p = pathlib.Path({remote_pid_abs!r})\n"
            "adopted_pid = 0\n"
            f"adopted_status = {remote_status_abs!r}\n"
            "if pid_p.is_file():\n"
            "    old_pid = 0\n"
            "    try:\n"
            "        raw_pid = pid_p.read_text(encoding='utf-8').strip()\n"
            "        if raw_pid.startswith('{'):\n"
            "            meta = json.loads(raw_pid)\n"
            "            old_pid = int(meta.get('pid') or 0)\n"
            "            if meta.get('status_path'):\n"
            "                adopted_status = str(meta['status_path'])\n"
            "        elif raw_pid:\n"
            "            old_pid = int(raw_pid)\n"
            "    except Exception:\n"
            "        old_pid = 0\n"
            "    if old_pid > 0:\n"
            "        alive_old = False\n"
            "        try:\n"
            "            os.kill(old_pid, 0)\n"
            "            alive_old = True\n"
            "        except OSError:\n"
            "            alive_old = False\n"
            "        if alive_old:\n"
            "            sp = pathlib.Path(f'/proc/{old_pid}/stat')\n"
            "            if sp.is_file():\n"
            "                try:\n"
            "                    parts = sp.read_text(encoding='utf-8', errors='ignore').rsplit(')', 1)[-1].split()\n"
            "                    if parts and parts[0] == 'Z':\n"
            "                        alive_old = False\n"
            "                except Exception:\n"
            "                    pass\n"
            "        if alive_old:\n"
            "            cp = pathlib.Path(f'/proc/{old_pid}/cmdline')\n"
            "            if cp.is_file():\n"
            "                try:\n"
            "                    cmd_txt = cp.read_bytes().decode('utf-8', errors='ignore')\n"
            "                    if '--sync-drive-upload' not in cmd_txt:\n"
            "                        alive_old = False\n"
            "                except Exception:\n"
            "                    alive_old = False\n"
            "        if alive_old:\n"
            "            adopted_pid = old_pid\n"
            "if adopted_pid > 0:\n"
            "    print(f'ADOPTED:{adopted_pid}:{adopted_status}')\n"
            "else:\n"
            "    pid_p.parent.mkdir(parents=True, exist_ok=True)\n"
            "    st_p.unlink(missing_ok=True)\n"
            "    pid_p.unlink(missing_ok=True)\n"
            f"    log_f = open({remote_log_abs!r}, 'w', encoding='utf-8')\n"
            f"    proc = subprocess.Popen(['/usr/bin/python3', '-u', '/content/h3_bin/remote_worker.py', "
            f"'--sync-drive-upload', '--drive-auth', {remote_auth_abs!r}, '--job-output', {remote_out_abs!r}, "
            f"'--status', {remote_status_abs!r}], stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)\n"
            f"    pid_p.write_text(json.dumps({{'pid': proc.pid, 'status_path': {remote_status_abs!r}}}), encoding='utf-8')\n"
            "    print(f'LAUNCHED:{proc.pid}')\n"
        )
        try:
            launch_res = self.adapter.exec_code(
                account=acct,
                session_name=sess,
                code=launch_code,
                auto_create=False,
                timeout_sec=60.0,
            )
            launch_out = str((launch_res or {}).get("stdout") or "").strip()
            info: Dict[str, Any] = {}
            pid = 0
            poll_status_abs = remote_status_abs
            if launch_out:
                last_line = launch_out.splitlines()[-1].strip()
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
        for lpath, rpath in uploads:
            if lpath.is_file():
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
            "    if old_pid and existing.get('stage') in ('starting', 'running'):\n"
            "        try:\n"
            "            os.kill(int(old_pid), 0)\n"
            "            alive_pid = int(old_pid)\n"
            "        except OSError:\n"
            "            alive_pid = None\n"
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
                "data = json.loads(stat_p.read_text()) if stat_p.exists() else {'stage': 'starting'}\n"
                "pid = data.get('pid')\n"
                "alive = True\n"
                "if pid and data.get('stage') not in ('done', 'failed'):\n"
                "    try: os.kill(int(pid), 0)\n"
                "    except OSError: alive = False\n"
                "data['pid_alive'] = alive\n"
                f"if {want_preview!r} and prev_p.is_file():\n"
                "    st_p = prev_p.stat()\n"
                f"    if st_p.st_mtime > {last_preview_mtime!r} and 0 < st_p.st_size <= 120000:\n"
                "        data['preview_b64'] = base64.b64encode(prev_p.read_bytes()).decode('ascii')\n"
                "        data['preview_mtime'] = st_p.st_mtime\n"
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
            except Exception as poll_exc:
                p_msg = str(poll_exc)
                p_code = str(getattr(poll_exc, "code", "") or "")
                if _is_failover_error(p_msg, p_code):
                    consecutive_poll_errs += 1
                    if consecutive_poll_errs < max_poll_errs:
                        if consecutive_poll_errs in (1, 3):
                            self._log(
                                job_id,
                                f"🩺 [{acct}] 轮询连接瞬断 ({p_msg[:80]})，云端进程仍在后台运行，原地重连中（{consecutive_poll_errs}/{max_poll_errs}）...",
                            )
                        continue
                raise
            consecutive_poll_errs = 0
            stdout = str(res.get("stdout") or "").strip()
            st = json.loads(stdout.splitlines()[-1]) if stdout else {}
            stage = str(st.get("stage") or "running")
            msg = str(st.get("message") or "")
            step_pct = st.get("step_pct")
            prev_b64 = str(st.get("preview_b64") or "")
            if prev_b64:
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

    def _try_adopt_pending_t4(
        self,
        job_id: str,
        acct: str,
        dead_sessions: set,
    ) -> Optional[Tuple[str, str]]:
        """Check if a timed-out assign actually succeeded on Colab and attach without re-assigning."""
        if not hasattr(self.adapter, "adopt_runtime"):
            return None
        sess_hint = f"h3-free-{job_id[-6:]}"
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
    ) -> Optional[Tuple[str, str]]:
        """Reuse an already-alive managed T4 runtime (or adopt a timed-out assign) to skip /assign."""
        if pending_assign_accts:
            for acct in list(candidates):
                if acct in pending_assign_accts and acct not in auth_dead:
                    adopted = self._try_adopt_pending_t4(job_id, acct, dead_sessions)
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
                rt_res = self.adapter.list_runtimes(sync_remote=True)
                for item in (rt_res.get("runtimes") or [] if isinstance(rt_res, dict) else []):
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
    ) -> Tuple[str, str]:
        job = self.get_job(job_id) or {}
        candidates = self._ordered_accounts(job)
        policy_key = str(job.get("wait_policy") or "balanced_15m")
        max_wait_sec = float((WAIT_POLICY_MAP.get(policy_key) or WAIT_POLICY_MAP["balanced_15m"])["max_wait_sec"])
        goal_max_hours = float(job.get("goal_max_hours") or 0.0)
        if bool(job.get("goal_mode")) and goal_max_hours > 0:
            max_wait_sec = goal_max_hours * 3600.0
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
            won_pair = self._find_warm_free_t4(
                job_id,
                candidates,
                auth_dead,
                dead_warm,
                pending_assign_accts,
                allow_remote_list=(round_num == 1),
            )
            now_mono = time.monotonic()
            # Query-first eligibility check (zero side-effect GET /tun/m/ccu-info):
            # - If an account is rate-limited/ineligible for T4, keep observing via read-only query without hammering /assign.
            # - If an account already has assignmentsCount > 0, try adopting first or mark 412 without blind /assign.
            # - Once confirmed eligible & idle, aggressively grab serially!
            eligible_to_grab: List[str] = []
            throttled_by_query: List[str] = []
            if not won_pair:
                probe_fn = getattr(self.adapter, "probe_account_eligibility", None)
                for a in list(candidates):
                    if a in auth_dead:
                        continue
                    in_cd = cooldown_until.get(a, 0.0) > now_mono
                    if callable(probe_fn):
                        try:
                            info = probe_fn(a, gpu="T4")
                        except Exception:
                            info = None
                        if isinstance(info, dict) and info.get("ok"):
                            if not info.get("gpu_eligible", True):
                                throttled_by_query.append(a)
                                err_kinds[a] = "quota"
                                cooldown_until[a] = now_mono + min(60.0, self.t4_quota_cooldown_sec)
                                continue
                            if int(info.get("assignments_count") or 0) > 0:
                                adopted = self._try_adopt_pending_t4(job_id, a, dead_warm)
                                if adopted is not None:
                                    won_pair = adopted
                                    self._log(job_id, f"🏆 账号 {adopted[0]} 已有远端 T4 就绪，直接接管挂载！")
                                    break
                                err_kinds[a] = "too_many"
                                cooldown_until[a] = now_mono + self.t4_too_many_cooldown_sec
                                continue
                            if in_cd and err_kinds.get(a) in {"forbidden_transient", "quota"}:
                                continue
                            # Confirmed eligible & idle by live read-only query -> clear transient/412 cooldown and grab!
                            cooldown_until[a] = 0.0
                            err_kinds.pop(a, None)
                            eligible_to_grab.append(a)
                            continue
                    if not in_cd:
                        eligible_to_grab.append(a)

            ready_accts = list(eligible_to_grab)
            if not ready_accts and won_pair is None and not throttled_by_query:
                ready_accts = [a for a in candidates if a not in auth_dead]

            if not won_pair and not ready_accts and all(a in auth_dead for a in candidates):
                raise RuntimeError("所选 Free 账号 Google 授权均已失效，请重新绑定账号后再试。")

            if not won_pair and not ready_accts and throttled_by_query:
                last_err_text = f"只读查询显示 {', '.join(throttled_by_query)} 当前暂不可申请 T4（限流观察中）"
                self._log(job_id, f"🔎 第 {round_num} 轮只读预检：{last_err_text}，暂不盲打 /assign，继续观察...")

            if not won_pair and ready_accts:
                with self._lock:
                    j = self._jobs.get(job_id)
                    if j:
                        j["status_text"] = f"🔍 第 {round_num} 轮正在串行抢占 Free T4（{', '.join(ready_accts)}）..."
                        self._save_job_locked(j)
                self._log(job_id, f"🔍 第 {round_num} 轮串行抢占 Free T4（就绪池 {len(ready_accts)} 个账号）...")
                timed_out_this_round: List[str] = []
                for acct in ready_accts:
                    if cancel_ev.is_set() or self._shutting_down:
                        raise InterruptedError("任务已取消")
                    ep = int(session_epochs.get(acct, 0))
                    sess = f"h3-free-{job_id[-6:]}" if ep == 0 else f"h3-free-{job_id[-6:]}-e{ep}"
                    total_attempts += 1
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
                        won_pair = (acct, sess)
                        auth_strikes.pop(acct, None)
                        self._log(job_id, f"🏆 账号 {acct} 抢占免费 T4 成功（第 {round_num} 轮）！")
                        break
                    except Exception as exc_e:
                        now_after = time.monotonic()
                        code_e = str(getattr(exc_e, "code", "") or "")
                        msg_e = str(exc_e)
                        low_e = msg_e.lower()
                        last_err_text = msg_e
                        kind = _classify_acquire_error(msg_e, code_e)
                        err_kinds[acct] = kind
                        is_zombie_404 = any(
                            tok in low_e for tok in ("404", "no longer active", "not longer active", "sessionnotfound")
                        )
                        if is_zombie_404 or kind == "forbidden_transient":
                            dead_warm.add((acct, sess))
                            session_epochs[acct] = ep + 1
                            with contextlib.suppress(Exception):
                                self.adapter.stop_runtime(account=acct, session_name=sess)
                        if kind == "fatal":
                            raise exc_e
                        if kind == "auth":
                            strikes = int(auth_strikes.get(acct, 0)) + 1
                            auth_strikes[acct] = strikes
                            if strikes >= 2:
                                auth_dead.add(acct)
                                self._log(job_id, f"🔒 账号 {acct} 连续 2 次授权校验失效，本轮已排除（请稍后重新绑定）。")
                            else:
                                cooldown_until[acct] = now_after + min(60.0, self.t4_quota_cooldown_sec)
                                self._log(job_id, f"⚠️ 账号 {acct} 遭遇疑似授权异常，60s 后自动复检确认（防单次抖动误踢）。")
                        elif kind == "forbidden_transient":
                            cooldown_until[acct] = now_after + min(180.0, self.t4_quota_cooldown_sec)
                            self._log(job_id, f"⏳ 账号 {acct} 遇临时 403/代理过期，已清理旧会话并冷却 3 分钟后自动回归抢卡池。")
                        elif kind == "quota":
                            cooldown_until[acct] = now_after + self.t4_quota_cooldown_sec
                            self._log(job_id, f"⏳ 账号 {acct} 今日免费 T4 配额受限，转入只读查询避让。")
                        elif kind == "too_many":
                            if acct in pending_assign_accts:
                                adopted = self._try_adopt_pending_t4(job_id, acct, dead_warm)
                                if adopted is not None:
                                    pending_assign_accts.discard(acct)
                                    won_pair = adopted
                                    self._log(job_id, f"🏆 账号 {adopted[0]} 抢占免费 T4 成功（第 {round_num} 轮）！")
                                    break
                            cooldown_until[acct] = now_after + self.t4_too_many_cooldown_sec
                            self._log(job_id, f"ℹ️ 账号 {acct} 已有运行中的实例 (412)，暂避让不干扰网页端。")
                        else:
                            low_e = msg_e.lower()
                            if any(
                                tok in low_e or tok in code_e.lower()
                                for tok in (
                                    "timed out", "timeout", "max retries", "rpc_timeout", "connection",
                                    "winerror 5", "winerror 32", "permission", "拒绝访问", "另一个程序正在使用此文件",
                                )
                            ):
                                pending_assign_accts.add(acct)
                                timed_out_this_round.append(acct)
                                self._log(job_id, f"🔎 账号 {acct} 申请遇临时波动（{msg_e[:64]}），先探查远端是否已分配 T4（避免重复申请触发 412）...")
                                adopted = self._try_adopt_pending_t4(job_id, acct, dead_warm)
                                if adopted is not None:
                                    pending_assign_accts.discard(acct)
                                    won_pair = adopted
                                    self._log(job_id, f"🏆 账号 {adopted[0]} 抢占免费 T4 成功（第 {round_num} 轮）！")
                                    break
                                if any(tok in low_e for tok in ("winerror 5", "winerror 32", "permission", "拒绝访问")):
                                    time.sleep(0.6)
                            cooldown_until[acct] = 0.0

                for slow_a in timed_out_this_round:
                    if len(candidates) > 1 and slow_a in candidates:
                        candidates = [c for c in candidates if c != slow_a] + [slow_a]

            if won_pair is not None:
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
            if max_wait_sec > 0 and wait_elapsed_sec >= max_wait_sec:
                if bool(job.get("goal_mode")) and goal_max_hours > 0:
                    raise RuntimeError(
                        f"Free 挂机已达最长守望时长（累计 {int(wait_elapsed_sec)}s / {round_num} 轮），暂未抢到 T4：{last_err_text or '503 Service Unavailable'}"
                    )
                raise RuntimeError(
                    f"已在累计排队 {int(wait_elapsed_sec)} 秒内重试抢占 {round_num} 轮（共 {total_attempts} 次），Free T4 暂未空出：{last_err_text or '503 Service Unavailable'}"
                )

            sched_idx = min(round_num - 1, len(self.t4_retry_schedule_sec) - 1)
            base_wait = self.t4_retry_schedule_sec[sched_idx]
            wait_s = max(0.03, base_wait * random.uniform(0.85, 1.15))
            if max_wait_sec > 0:
                wait_s = min(wait_s, max(0.05, max_wait_sec - wait_elapsed_sec))

            if wait_s >= 2.0:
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
                        }
                        if blocked_412:
                            j["status_text"] = (
                                f"⚠️ 账号 {', '.join(blocked_412)} 已有运行中的 Colab 实例 (HTTP 412)，"
                                f"{int(round(rem))}s 后再试（可点「打断已有实例并重试」立即接管）"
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

            with self._lock:
                j = self._jobs.get(job_id)
                if j and not cancel_ev.is_set():
                    j["state"] = "running"
                    j["gpu_wait"] = {"round": round_num, "attempts": total_attempts, "next_retry_sec": 0, "last_reason": "", "blocked_412_accounts": []}
                    self._save_job_locked(j)

        raise InterruptedError("任务已取消")

    def _run_remote_single_clip(
        self,
        *,
        job_id: str,
        step_tag: str,
        spec: Dict[str, Any],
        local_out_mp4: Path,
        uploads: Sequence[Tuple[Path, str]],
        cancel_ev: threading.Event,
        progress_span: Tuple[float, float] = (0.0, 24.5),
    ) -> Tuple[str, str]:
        job = self.get_job(job_id)
        if not job:
            raise RuntimeError("任务已被清理")

        mode = str(job["mode"])
        if mode == "free":
            return self._run_free_with_t4_preemption(
                job_id=job_id,
                step_tag=step_tag,
                spec=spec,
                local_out_mp4=local_out_mp4,
                uploads=uploads,
                cancel_ev=cancel_ev,
                progress_span=progress_span,
            )

        if bool(job.get("goal_mode")):
            return self._run_pro_with_goal_watchdog(
                job_id=job_id,
                step_tag=step_tag,
                spec=spec,
                local_out_mp4=local_out_mp4,
                uploads=uploads,
                cancel_ev=cancel_ev,
                progress_span=progress_span,
            )

        gpu = str(job["gpu"])
        high_mem = bool(job["high_mem"])
        candidates = self._ordered_accounts(job)
        last_err: Optional[Exception] = None

        warm_rt_cur = job.get("active_runtime") if isinstance(job.get("active_runtime"), dict) else None
        for acct in candidates:
            if cancel_ev.is_set() or self._shutting_down:
                raise InterruptedError("任务已取消")

            reuse_warm_sess = (
                warm_rt_cur
                and str(warm_rt_cur.get("account") or "") == acct
                and str(warm_rt_cur.get("session_name") or "")
            )
            sess = str(reuse_warm_sess) if reuse_warm_sess else f"h3-{mode}-{job_id[-6:]}"
            sess_may_be_live = False
            try:
                if reuse_warm_sess:
                    try:
                        self.adapter.exec_code(
                            account=acct,
                            session_name=sess,
                            code="import pathlib; pathlib.Path('/content/h3_bin').mkdir(parents=True, exist_ok=True); print('warm_ready')",
                            gpu=gpu,
                            high_mem=high_mem,
                            auto_create=False,
                            timeout_sec=45.0,
                        )
                        self._log(job_id, f"🔥 [{acct}] 命中 Pro 热机复用（{sess}），零冷启动直连！")
                        self._record_touched_session(job_id, acct, sess, mode)
                        sess_may_be_live = True
                    except Exception:
                        reuse_warm_sess = ""
                        sess = f"h3-{mode}-{job_id[-6:]}"

                retry_delays = self.pro_assign_retry_delays_sec
                total_conn_attempts = 1 + len(retry_delays)
                for _conn_idx in range(0 if reuse_warm_sess else total_conn_attempts):
                    if cancel_ev.is_set() or self._shutting_down:
                        raise InterruptedError("任务已取消")
                    attempt_tag = f"（第 {_conn_idx + 1}/{total_conn_attempts} 次尝试）" if _conn_idx > 0 else ""
                    self._log(job_id, f"[{acct}] 正在连接 {gpu}{' + 高RAM' if high_mem else ''} 运行时（{sess}）{attempt_tag}...")
                    try:
                        self.adapter.exec_code(
                            account=acct,
                            session_name=sess,
                            code="import pathlib; pathlib.Path('/content/h3_bin').mkdir(parents=True, exist_ok=True); print('ready')",
                            gpu=gpu,
                            high_mem=high_mem,
                            auto_create=True,
                            timeout_sec=180.0,
                        )
                        break
                    except Exception as conn_exc:
                        low_c = str(conn_exc).lower()
                        code_c = str(getattr(conn_exc, "code", "") or "").lower()
                        is_hard_block = any(
                            tok in low_c or tok in code_c
                            for tok in ("412", "too_many_assignments", "401", "403", "need_auth", "low_ccu_protection", "invalid_hardware")
                        )
                        is_ambiguous_assign = (not is_hard_block) and any(
                            tok in low_c or tok in code_c
                            for tok in ("timed out", "timeout", "rpc_timeout", "connection", "service unavailable", "503", "502", "504")
                        )
                        adopted_sess = ""
                        if is_ambiguous_assign and hasattr(self.adapter, "adopt_runtime"):
                            self._log(job_id, f"🔎 Pro 账号 {acct} 申请 {gpu} 遇网关超时/503，先探查远端是否已分配（防孤儿付费机暗烧 CCU）...")
                            with contextlib.suppress(Exception):
                                ad_res = self.adapter.adopt_runtime(account=acct, session_name=sess, gpu=gpu)
                                if isinstance(ad_res, dict) and ad_res.get("adopted"):
                                    adopted_sess = str(ad_res.get("session_name") or sess)
                        if adopted_sess:
                            sess = adopted_sess
                            self._record_touched_session(job_id, acct, sess, mode)
                            sess_may_be_live = True
                            self.adapter.exec_code(
                                account=acct,
                                session_name=sess,
                                code="import pathlib; pathlib.Path('/content/h3_bin').mkdir(parents=True, exist_ok=True); print('ready')",
                                gpu=gpu,
                                high_mem=high_mem,
                                auto_create=False,
                                timeout_sec=45.0,
                            )
                            self._log(job_id, f"⚡ 已领养 Pro 账号 {acct} 远端就绪的 {gpu}（{sess}），已纳入止损监管。")
                            break
                        can_retry_same = (not is_hard_block) and (is_ambiguous_assign or code_c == "colab_api_error")
                        if can_retry_same and _conn_idx < len(retry_delays):
                            wait_s = retry_delays[_conn_idx]
                            self._log(
                                job_id,
                                f"⏳ Pro 账号 {acct} 申请 {gpu} 遇 Google 机房 503/超时，{wait_s:.0f}s 后自动进行第 {_conn_idx + 2}/{total_conn_attempts} 次重试...",
                            )
                            if wait_s > 0 and cancel_ev.wait(wait_s):
                                raise InterruptedError("任务已取消")
                            continue
                        raise

                self._record_touched_session(job_id, acct, sess, mode)
                sess_may_be_live = True
                for _pro_try in range(2):
                    try:
                        return self._execute_on_session(
                            job_id=job_id,
                            acct=acct,
                            sess=sess,
                            mode=mode,
                            gpu=gpu,
                            high_mem=high_mem,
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
                        if _pro_try == 0 and _is_failover_error(str(run_exc), str(getattr(run_exc, "code", "") or "")):
                            self._log(job_id, f"🩺 Pro 账号 {acct} 连接瞬断，原地探活已付费 {gpu} 避免误开第二张付费卡...")
                            try:
                                self.adapter.exec_code(
                                    account=acct,
                                    session_name=sess,
                                    code="print('pro_warm_alive')",
                                    auto_create=False,
                                    timeout_sec=30.0,
                                )
                                self._log(job_id, f"✅ Pro 热机 {acct} 仍在线，原地续跑不另开新卡。")
                                continue
                            except Exception:
                                pass
                        raise
            except InterruptedError:
                raise
            except BridgeAdapterError as exc:
                last_err = exc
                if _is_failover_error(str(exc), exc.code):
                    if sess_may_be_live:
                        self._release_failed_pro_session(job_id, acct, sess)
                    if len(candidates) > 1:
                        self._log(job_id, f"⚠️ 账号 {acct} 遭遇可恢复异常 ({exc.code})，自动切换下一个同级账号重试...")
                    else:
                        self._log(job_id, f"⚠️ 账号 {acct} 多次重试后仍无法分配 {gpu} ({exc.code})。")
                    continue
                raise
            except Exception as exc:
                last_err = exc
                msg_s = str(exc)
                if msg_s.startswith("NO_GPU::"):
                    raise RuntimeError(msg_s.split("NO_GPU::", 1)[1]) from exc
                if _is_failover_error(msg_s):
                    if sess_may_be_live:
                        self._release_failed_pro_session(job_id, acct, sess)
                    self._log(job_id, f"⚠️ 账号 {acct} 中断（{msg_s}），自动切换下一个账号接力...")
                    continue
                raise

        raise RuntimeError(f"当前账号池中所有账号均暂时不可用：{last_err or '全部 503/受限'}")

    def _run_pro_with_goal_watchdog(
        self,
        *,
        job_id: str,
        step_tag: str,
        spec: Dict[str, Any],
        local_out_mp4: Path,
        uploads: Sequence[Tuple[Path, str]],
        cancel_ev: threading.Event,
        progress_span: Tuple[float, float] = (0.0, 24.5),
    ) -> Tuple[str, str]:
        """Goal-Loop Pro GPU watchdog: continuous capacity monitoring, CCU guard, adopt-first & interrupt self-heal."""
        job = self.get_job(job_id) or {}
        gpu = str(job.get("gpu") or "L4")
        high_mem = bool(job.get("high_mem"))
        candidates = self._ordered_accounts(job)
        max_hours = float(job.get("goal_max_hours") or 0.0)
        min_ccu = float(job.get("goal_min_ccu_guard") or 0.0)
        deadline_mono = (time.monotonic() + max_hours * 3600.0) if max_hours > 0 else 0.0

        with self._lock:
            retry_ev = self._retry_events.setdefault(job_id, threading.Event())
            retry_ev.clear()

        schedule = self.pro_goal_wait_schedule_sec
        pro_session_epochs: Dict[str, int] = {}
        round_num = 0
        total_attempts = 0
        last_err_text = ""

        while not self._shutting_down:
            if cancel_ev.is_set():
                raise InterruptedError("任务已取消")
            if deadline_mono > 0 and time.monotonic() >= deadline_mono:
                raise RuntimeError(f"Pro 挂机已达设定的最长守望时长（{max_hours:g} 小时），已安全止损停止。")

            round_num += 1
            with self._lock:
                j_st = self._jobs.get(job_id)
                if j_st:
                    gs = j_st.setdefault("goal_stats", {})
                    gs["gpu_wait_rounds"] = int(gs.get("gpu_wait_rounds") or 0) + 1
                    self._save_job_locked(j_st)

            all_low_ccu = True
            any_ccu_checked = False
            probe_fn = getattr(self.adapter, "probe_account_eligibility", None)

            for acct in candidates:
                if cancel_ev.is_set() or self._shutting_down:
                    raise InterruptedError("任务已取消")

                # 1. Read-only CCU & eligibility pre-flight (zero CCU drain)
                if callable(probe_fn):
                    try:
                        p_info = probe_fn(acct, gpu=gpu)
                    except Exception:
                        p_info = None
                    if isinstance(p_info, dict) and p_info.get("ok"):
                        ccu_val = p_info.get("ccu_balance")
                        if ccu_val is not None:
                            any_ccu_checked = True
                            if min_ccu > 0 and float(ccu_val) < min_ccu:
                                self._log(
                                    job_id,
                                    f"🛡️ Pro 账号 {acct} 余额 {float(ccu_val):.1f} CCU 低于止损红线 ({min_ccu:.1f} CCU)，跳过该账号以防烧穿额度。",
                                )
                                last_err_text = f"CCU 余额 ({float(ccu_val):.1f}) 低于止损红线 ({min_ccu:.1f})"
                                continue
                            all_low_ccu = False
                        if not p_info.get("gpu_eligible", True):
                            self._log(job_id, f"🕒 Pro 账号 {acct} 当前暂未开放 {gpu} 资格，继续守望观察...")
                            last_err_text = f"{acct} 暂不可申请 {gpu}"
                            continue

                total_attempts += 1
                p_ep = int(pro_session_epochs.get(acct, 0))
                sess = f"h3-pro-{job_id[-6:]}" if p_ep == 0 else f"h3-pro-{job_id[-6:]}-e{p_ep}"
                try:
                    with self._lock:
                        j_r = self._jobs.get(job_id)
                        if j_r:
                            j_r["state"] = "running"
                            j_r["gpu_wait"] = {"round": round_num, "attempts": total_attempts, "next_retry_sec": 0, "last_reason": ""}
                            j_r["status_text"] = f"🎯 挂机守望第 {round_num} 轮：正在连接 {acct} 的 {gpu}..."
                            self._save_job_locked(j_r)
                    self._log(job_id, f"🎯 [挂机第 {round_num} 轮] [{acct}] 正在连接 {gpu}{' + 高RAM' if high_mem else ''} 运行时（{sess}）...")
                    try:
                        self.adapter.exec_code(
                            account=acct,
                            session_name=sess,
                            code="import pathlib; pathlib.Path('/content/h3_bin').mkdir(parents=True, exist_ok=True); print('ready')",
                            gpu=gpu,
                            high_mem=high_mem,
                            auto_create=True,
                            timeout_sec=180.0,
                        )
                    except Exception as conn_exc:
                        low_c = str(conn_exc).lower()
                        code_c = str(getattr(conn_exc, "code", "") or "").lower()
                        if any(tok in low_c or tok in code_c for tok in ("401", "403", "need_auth")):
                            raise
                        if any(tok in low_c or tok in code_c for tok in ("timed out", "timeout", "rpc_timeout", "connection", "service unavailable", "503", "502", "504")) and hasattr(self.adapter, "adopt_runtime"):
                            self._log(job_id, f"🔎 [挂机] Pro 账号 {acct} 遇网关超时/503，先探查远端是否已分配 {gpu}（防孤儿付费机）...")
                            adopted_sess = ""
                            with contextlib.suppress(Exception):
                                ad_res = self.adapter.adopt_runtime(account=acct, session_name=sess, gpu=gpu)
                                if isinstance(ad_res, dict) and ad_res.get("adopted"):
                                    adopted_sess = str(ad_res.get("session_name") or sess)
                            if adopted_sess:
                                sess = adopted_sess
                                self._record_touched_session(job_id, acct, sess, "pro")
                                self.adapter.exec_code(
                                    account=acct,
                                    session_name=sess,
                                    code="import pathlib; pathlib.Path('/content/h3_bin').mkdir(parents=True, exist_ok=True); print('ready')",
                                    gpu=gpu,
                                    high_mem=high_mem,
                                    auto_create=False,
                                    timeout_sec=45.0,
                                )
                                self._log(job_id, f"⚡ [挂机] 已领养 Pro 账号 {acct} 远端就绪的 {gpu}（{sess}）。")
                            else:
                                raise
                        else:
                            raise

                    self._record_touched_session(job_id, acct, sess, "pro")
                    for _pro_try in range(2):
                        try:
                            return self._execute_on_session(
                                job_id=job_id,
                                acct=acct,
                                sess=sess,
                                mode="pro",
                                gpu=gpu,
                                high_mem=high_mem,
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
                            if _pro_try == 0 and _is_failover_error(str(run_exc), str(getattr(run_exc, "code", "") or "")):
                                self._log(job_id, f"🩺 [挂机] Pro 账号 {acct} 连接瞬断，原地探活已付费 {gpu} 避免误开第二张付费卡...")
                                try:
                                    self.adapter.exec_code(
                                        account=acct,
                                        session_name=sess,
                                        code="print('pro_warm_alive')",
                                        auto_create=False,
                                        timeout_sec=30.0,
                                    )
                                    self._log(job_id, f"✅ [挂机] Pro 热机 {acct} 仍在线，原地续跑。")
                                    continue
                                except Exception:
                                    pass
                            raise
                except InterruptedError:
                    raise
                except Exception as exc:
                    msg_s = str(exc)
                    code_s = str(getattr(exc, "code", "") or "")
                    low_s = msg_s.lower()
                    if any(tok in low_s or tok in code_s.lower() for tok in ("401", "403", "need_auth")):
                        raise RuntimeError(f"Pro 账号 {acct} 授权失效，请重新登录：{msg_s}") from exc
                    if msg_s.startswith("NO_GPU::"):
                        raise RuntimeError(msg_s.split("NO_GPU::", 1)[1]) from exc
                    if _is_non_retryable_remote_error(msg_s, code_s):
                        self._stop_all_pro_sessions_for_job(job_id)
                        raise RuntimeError(f"确定性错误（已止损停止挂机防空烧 CCU）：{msg_s}") from exc
                    last_err_text = msg_s
                    if any(tok in low_s for tok in ("404", "no longer active", "not longer active", "sessionnotfound", "403")):
                        pro_session_epochs[acct] = int(pro_session_epochs.get(acct, 0)) + 1
                    self._stop_all_pro_sessions_for_job(job_id)
                    with self._lock:
                        j_rec = self._jobs.get(job_id)
                        if j_rec:
                            gs = j_rec.setdefault("goal_stats", {})
                            gs["recoveries"] = int(gs.get("recoveries") or 0) + 1
                            gs["last_interrupt_reason"] = msg_s[:120]
                            self._save_job_locked(j_rec)
                    self._log(job_id, f"🔄 [挂机自愈] Pro 账号 {acct} 本轮未就绪/中断（{msg_s[:100]}），已清理现场准备继续守望...")

            if any_ccu_checked and all_low_ccu and min_ccu > 0:
                raise RuntimeError(f"触发 Pro CCU 余额止损红线（低于 {min_ccu:.1f} CCU），挂机已安全停止以保护额度。")

            wait_s = schedule[min(round_num - 1, len(schedule) - 1)]
            with self._lock:
                j_w = self._jobs.get(job_id)
                if j_w:
                    j_w["state"] = "waiting_gpu"
                    j_w["gpu_wait"] = {
                        "round": round_num,
                        "attempts": total_attempts,
                        "next_retry_sec": int(round(wait_s)),
                        "last_reason": last_err_text[:160],
                    }
                    j_w["status_text"] = f"🎯 Pro 挂机守望中（第 {round_num} 轮暂未抢到 {gpu}，{wait_s:.0f}s 后自动续抢 · 可随时手动打断）"
                    self._save_job_locked(j_w)
            self._log(job_id, f"🕒 [Pro 挂机守望] 第 {round_num} 轮暂未拿到 {gpu}，{wait_s:.0f}s 后自动开启第 {round_num + 1} 轮抢卡（可随时手动停止）...")

            retry_ev.clear()
            step_deadline = time.monotonic() + wait_s
            while time.monotonic() < step_deadline:
                if cancel_ev.is_set() or self._shutting_down:
                    raise InterruptedError("任务已取消")
                if retry_ev.is_set():
                    retry_ev.clear()
                    self._log(job_id, "⚡ 收到手动立即重抢指令，马上开启下一轮 Pro 抢卡...")
                    break
                rem = max(0.0, step_deadline - time.monotonic())
                if cancel_ev.wait(min(0.5, rem)):
                    raise InterruptedError("任务已取消")

        raise InterruptedError("任务已取消")

    def _run_audition_worker(self, job_id: str) -> None:
        job = self.get_job(job_id)
        if not job:
            return
        cancel_ev = self._cancel_events.get(job_id) or threading.Event()
        job_dir = self.jobs_dir / job_id
        aud_mp4 = job_dir / "audition" / "audition_5s.mp4"
        uploads: List[Tuple[Path, str]] = []

        image_start = ""
        image_refs: List[str] = []
        if job.get("user_ref_path") and Path(str(job["user_ref_path"])).is_file():
            up_p = Path(str(job["user_ref_path"]))
            r_ref = f"content/h3_jobs/{job_id}/audition/{up_p.name}"
            uploads.append((up_p, r_ref))
            image_start = f"/{r_ref}"
            image_refs = [f"/{r_ref}"]

        audio_guide = ""
        if job.get("bgm_wav_path") and Path(str(job["bgm_wav_path"])).is_file():
            aud_wav = job_dir / "audition" / "audition_bgm.wav"
            slice_audio_wav(Path(str(job["bgm_wav_path"])), aud_wav, 0.0, 6.0)
            r_wav = f"content/h3_jobs/{job_id}/audition/audition_bgm.wav"
            uploads.append((aud_wav, r_wav))
            audio_guide = f"/{r_wav}"

        aud_preset = str(job.get("audition_preset") or "balanced")
        if aud_preset not in PRESET_MAP:
            aud_preset = "balanced"
        first_valid_act = next(
            (str(a).strip() for a in (job.get("acts_prompt") or []) if str(a).strip()),
            "自然流畅地完成表演动作",
        )
        spec = {
            "scene_lock": job["scene_lock"],
            "action_text": first_valid_act,
            "preset_key": aud_preset,
            "target_preset_key": str(job.get("preset_key") or aud_preset),
            "target_gpu": str(job.get("gpu") or "T4"),
            "is_audition": True,
            "compute_mode": str(job.get("mode") or "free"),
            "num_frames": 124,
            "seed": int(job["seed"]),
            "soundscape": job["soundscape"],
            "image_start": image_start,
            "image_refs": image_refs,
            "audio_guide": audio_guide,
            "drive_check_updates": bool(job.get("drive_check_updates", True)),
        }
        try:
            aud_probe_png = job_dir / "audition" / ".audition_verify_last.png"
            aud_valid, _ = self._validate_clip_integrity(aud_mp4, aud_probe_png)
            resumed_aud_src = "本地断点"
            if not aud_valid and job.get("drive_cache"):
                if aud_mp4.is_file():
                    with contextlib.suppress(OSError):
                        aud_mp4.unlink()
                if self._try_resume_clip_from_drive(
                    job_id=job_id,
                    step_tag="audition",
                    local_out_mp4=aud_mp4,
                    cache_account=str(job.get("drive_cache_account") or "auto"),
                    fallback_accounts=[str(job.get("drive_cache_resolved_account") or "")],
                ):
                    aud_valid, _ = self._validate_clip_integrity(aud_mp4, aud_probe_png)
                    resumed_aud_src = "Google Drive 云端断点"
            with contextlib.suppress(OSError):
                if aud_probe_png.exists():
                    aud_probe_png.unlink()

            if aud_valid:
                acct, sess = "checkpoint", "resumed"
                self._log(job_id, f"⏭️ 5 秒试镜已从{resumed_aud_src}恢复，跳过重复拍摄！")
            else:
                aud_goal_mode = bool(job.get("goal_mode"))
                aud_attempt = 0
                while True:
                    aud_attempt += 1
                    try:
                        acct, sess = self._run_remote_single_clip(
                            job_id=job_id,
                            step_tag="audition",
                            spec=spec,
                            local_out_mp4=aud_mp4,
                            uploads=uploads,
                            cancel_ev=cancel_ev,
                            progress_span=(0.0, 24.5),
                        )
                        break
                    except InterruptedError:
                        raise
                    except Exception as aud_exc:
                        msg_aud = str(aud_exc)
                        is_fatal_aud = _is_non_retryable_remote_error(msg_aud) or (not _is_failover_error(msg_aud) and "确定性错误" in msg_aud)
                        if (not aud_goal_mode) or is_fatal_aud or aud_attempt >= 8:
                            raise
                        with contextlib.suppress(OSError):
                            if aud_mp4.is_file():
                                aud_mp4.unlink()
                        with self._lock:
                            j_ag = self._jobs.get(job_id)
                            if j_ag:
                                gs_a = j_ag.setdefault("goal_stats", {})
                                gs_a["recoveries"] = int(gs_a.get("recoveries") or 0) + 1
                                gs_a["last_interrupt_reason"] = msg_aud[:120]
                                self._save_job_locked(j_ag)
                        self._log(
                            job_id,
                            f"🔄 [挂机自愈] 5 秒试镜遭遇异常（{msg_aud[:100]}），已清理残片并自动重试（第 {aud_attempt + 1} 次）...",
                        )
                        retry_wait = self.goal_retry_delays_sec[min(aud_attempt - 1, len(self.goal_retry_delays_sec) - 1)]
                        if cancel_ev.wait(retry_wait):
                            raise InterruptedError("任务已取消")
            if job.get("drive_cache"):
                self._sync_local_file_to_drive(
                    job_id=job_id,
                    filename="audition.mp4",
                    local_path=aud_mp4,
                    cache_account=str(job.get("drive_cache_account") or "auto"),
                    fallback_accounts=[str(job.get("drive_cache_resolved_account") or "")],
                )
            frames = extract_preview_frames(aud_mp4, job_dir / "audition", count=4)
            info = probe_media(aud_mp4)
            self._sync_job_manifest_to_drive(job_id)
            with self._lock:
                j = self._jobs[job_id]
                j["state"] = "awaiting_anchor"
                j["progress_pct"] = 25.0
                j["status_text"] = "✅ 5 秒试镜已完成，请点选满意定妆帧并开启全片连拍"
                j["audition"] = {
                    "mp4_path": str(aud_mp4),
                    "video_url": f"/api/jobs/{job_id}/files/audition/{aud_mp4.name}",
                    "duration_sec": info.get("duration", 0.0),
                    "frames": [
                        {
                            "index": f["index"],
                            "key": f"cand_{f['index']}",
                            "timestamp": f["timestamp"],
                            "url": f"/api/jobs/{job_id}/files/audition/{f['filename']}",
                        }
                        for f in frames
                    ],
                }
                self._save_job_locked(j)
            self._log(job_id, f"✅ [{acct}] 5 秒试镜完成，已提取 4 张候选帧（会话 {sess}）。")

            if bool(job.get("goal_mode")) and bool(job.get("goal_auto_anchor", True)) and frames:
                cand_paths = [Path(str(f["path"])) for f in frames if f.get("path")]
                best_idx, best_path, best_score = select_best_anchor_frame(cand_paths)
                anchor_dst = job_dir / "input" / "anchor_ref.png"
                anchor_dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(best_path, anchor_dst)
                with self._lock:
                    j = self._jobs[job_id]
                    j["anchor_ref_path"] = str(anchor_dst)
                    j["anchor_choice"] = f"cand_{best_idx}"
                    j["phase"] = "production"
                    j["state"] = "running"
                    j["status_text"] = f"🎯 挂机模式已自动优选第 {best_idx} 帧为定妆锚点，无缝进入全片连拍..."
                    self._save_job_locked(j)
                self._log(
                    job_id,
                    f"🎯 [挂机自动选帧] 已按清晰度与曝光评分自动锁定第 {best_idx} 帧（评分 {best_score:.1f}），复用当前热机直奔全片连拍！",
                )
                self._run_production_worker(job_id)
                return

            self._start_anchor_watcher(job_id)
        except InterruptedError:
            self._log(job_id, "🛑 5 秒试镜已取消。")
            if job["mode"] == "pro":
                self._stop_all_pro_sessions_for_job(job_id)
        except Exception as exc:
            self._log(job_id, f"❌ 5 秒试镜失败：{exc}")
            with self._lock:
                j = self._jobs.get(job_id)
                if j:
                    j["state"] = "failed"
                    j["error"] = str(exc)
                    j["active_runtime"] = None
                    j["status_text"] = f"试镜失败：{exc}"
                    self._save_job_locked(j)
            if job["mode"] == "pro":
                self._stop_all_pro_sessions_for_job(job_id)

    def _run_production_worker(self, job_id: str) -> None:
        job = self.get_job(job_id)
        if not job:
            return
        cancel_ev = self._cancel_events.get(job_id) or threading.Event()
        job_dir = self.jobs_dir / job_id
        preset_key = str(job["preset_key"])
        num_acts = int(job["num_acts"])
        frames_per_act = int(job["frames_per_act"])
        target_sec = int(job["duration_sec"])
        acts_dir = job_dir / "acts" / preset_key
        acts_dir.mkdir(parents=True, exist_ok=True)
        anchor_local = Path(str(job["anchor_ref_path"]))
        bgm_wav = Path(str(job["bgm_wav_path"])) if job.get("bgm_wav_path") and Path(str(job["bgm_wav_path"])).is_file() else None
        keep_warm_lease = False

        try:
            # Complementary anchor_ref.png protection: recover from Drive if missing locally, or back up if present
            if not anchor_local.is_file() and job.get("drive_cache"):
                anchor_local.parent.mkdir(parents=True, exist_ok=True)
                if self._try_resume_file_from_drive(
                    job_id=job_id,
                    filename="anchor_ref.png",
                    local_path=anchor_local,
                    cache_account=str(job.get("drive_cache_account") or "auto"),
                    fallback_accounts=[str(job.get("drive_cache_resolved_account") or "")],
                ):
                    self._log(job_id, "☁️ 本地定妆锚点图缺失，已自动从 Google Drive 云端断点恢复！")
            if anchor_local.is_file() and job.get("drive_cache"):
                self._sync_local_file_to_drive(
                    job_id=job_id,
                    filename="anchor_ref.png",
                    local_path=anchor_local,
                    cache_account=str(job.get("drive_cache_account") or "auto"),
                    fallback_accounts=[str(job.get("drive_cache_resolved_account") or "")],
                )
                self._sync_job_manifest_to_drive(job_id)

            act_files: List[Path] = []
            act_cut_ends: List[Optional[float]] = []
            aud_mp4 = Path(str(job.get("audition", {}).get("mp4_path") or ""))
            aud_preset_used = str(job.get("audition_preset") or "speed")
            can_reuse_audition = (
                target_sec == 5
                and preset_key == aud_preset_used
                and job.get("anchor_choice") != "user_ref"
                and aud_mp4.is_file()
                and probe_media(aud_mp4)["duration"] > 2.0
            )
            if can_reuse_audition:
                self._log(job_id, f"⚡ 5 秒成片档位（{PRESET_MAP[preset_key]['label']}）与试镜一致，直接复用试镜成片无需重复等待！")
                act_files = [aud_mp4]
                with self._lock:
                    j = self._jobs[job_id]
                    aud_dur = probe_media(aud_mp4)["duration"]
                    j["acts"][0]["status"] = "done"
                    j["acts"][0]["mp4_path"] = str(aud_mp4)
                    j["acts"][0]["duration_sec"] = aud_dur
                    j["acts"][0]["message"] = f"已复用试镜成片（{aud_dur:.1f}s）"
                    self._save_job_locked(j)
            else:
                for idx in range(1, num_acts + 1):
                    if cancel_ev.is_set() or self._shutting_down:
                        raise InterruptedError("任务已取消")

                    act_mp4 = acts_dir / f"act_{idx:02d}.mp4"
                    verify_png = job_dir / "input" / f"act_{idx:02d}_last.png"
                    ok_local, existing = self._validate_clip_integrity(act_mp4, verify_png)
                    resumed_src = "本地断点"
                    if not ok_local and job.get("drive_cache"):
                        if act_mp4.is_file():
                            self._log(job_id, f"⚠️ 检测到本地第 {idx} 幕断点文件损坏/截断，自动从 Google Drive 拉取健康副本自愈...")
                            with contextlib.suppress(OSError):
                                act_mp4.unlink()
                        if self._try_resume_clip_from_drive(
                            job_id=job_id,
                            step_tag=f"act_{idx:02d}",
                            local_out_mp4=act_mp4,
                            cache_account=str(job.get("drive_cache_account") or "auto"),
                            fallback_accounts=[str(job.get("drive_cache_resolved_account") or "")],
                        ):
                            ok_local, existing = self._validate_clip_integrity(act_mp4, verify_png)
                            resumed_src = "Google Drive 云端断点"
                    if ok_local:
                        self._log(job_id, f"⏭️ 第 {idx}/{num_acts} 幕已从{resumed_src}通过完整性校验并恢复（{existing['duration']:.1f}s），自动跳过！")
                        if resumed_src == "本地断点" and job.get("drive_cache"):
                            self._sync_local_file_to_drive(
                                job_id=job_id,
                                filename=f"act_{idx:02d}.mp4",
                                local_path=act_mp4,
                                cache_account=str(job.get("drive_cache_account") or "auto"),
                                fallback_accounts=[str(job.get("drive_cache_resolved_account") or "")],
                            )
                        act_files.append(act_mp4)
                        act_cut_ends.append(None)
                        with self._lock:
                            j = self._jobs[job_id]
                            j["acts"][idx - 1]["status"] = "done"
                            j["acts"][idx - 1]["mp4_path"] = str(act_mp4)
                            j["acts"][idx - 1]["duration_sec"] = existing["duration"]
                            j["acts"][idx - 1]["message"] = f"已从{resumed_src}恢复（{existing['duration']:.1f}s）"
                            j["progress_pct"] = round(25.0 + 70.0 * (idx / num_acts), 1)
                            self._save_job_locked(j)
                        continue

                    uploads: List[Tuple[Path, str]] = []
                    r_anchor = f"content/h3_jobs/{job_id}/anchor_ref.png"
                    uploads.append((anchor_local, r_anchor))
                    image_refs_remote: List[str] = [f"/{r_anchor}"]
                    r_end = ""
                    remix_kfs = list(job.get("remix_keyframes") or [])
                    is_remix_bridge = (job.get("job_type") == "remix") and (len(remix_kfs) >= idx + 1)

                    if is_remix_bridge:
                        kf_start_p = Path(str(remix_kfs[idx - 1]))
                        kf_end_p = Path(str(remix_kfs[idx]))
                        r_start = f"content/h3_jobs/{job_id}/remix_bridge_{idx:02d}_start.png"
                        r_end = f"content/h3_jobs/{job_id}/remix_bridge_{idx:02d}_end.png"
                        uploads.append((kf_start_p, r_start))
                        uploads.append((kf_end_p, r_end))
                    elif idx == 1:
                        r_start = r_anchor
                    else:
                        last_png = job_dir / "input" / f"act_{idx - 1:02d}_last.png"
                        _, prev_cut_end = extract_best_tail_frame(act_files[-1], last_png, window_frames=8)
                        if len(act_cut_ends) >= idx - 1:
                            act_cut_ends[idx - 2] = prev_cut_end
                        r_start = f"content/h3_jobs/{job_id}/act_{idx - 1:02d}_last.png"
                        uploads.append((last_png, r_start))
                        prev_mid_png = job_dir / "input" / f"act_{idx - 1:02d}_mid_ref.png"
                        if extract_mid_reference_frame(act_files[-1], prev_mid_png) is not None:
                            r_prev_mid = f"content/h3_jobs/{job_id}/act_{idx - 1:02d}_mid_ref.png"
                            uploads.append((prev_mid_png, r_prev_mid))
                            image_refs_remote.append(f"/{r_prev_mid}")

                    r_audio = ""
                    if bgm_wav is not None:
                        act_step_sec = max(4.8, round((frames_per_act / 24.0) - 0.15, 2))
                        slice_start = (idx - 1) * act_step_sec
                        slice_dur = max(6.0, frames_per_act / 24.0 + 1.5)
                        local_slice = job_dir / "input" / f"bgm_act_{idx:02d}.wav"
                        slice_audio_wav(bgm_wav, local_slice, slice_start, slice_dur)
                        r_audio = f"content/h3_jobs/{job_id}/bgm_act_{idx:02d}.wav"
                        uploads.append((local_slice, r_audio))

                    with self._lock:
                        j = self._jobs[job_id]
                        j["acts"][idx - 1]["status"] = "running"
                        j["status_text"] = f"正在拍摄第 {idx}/{num_acts} 幕（Ref2VA 四维锁）..."
                        self._save_job_locked(j)

                    prompts_list = list(job.get("acts_prompt") or ["自然流畅地完成表演动作"])
                    action_text_resolved, m_act, s_act, s_tot = _build_micro_act_action(prompts_list, idx, num_acts)
                    spec = {
                        "scene_lock": job["scene_lock"],
                        "action_text": action_text_resolved,
                        "preset_key": preset_key,
                        "target_preset_key": preset_key,
                        "target_gpu": str(job.get("gpu") or "T4"),
                        "is_audition": False,
                        "compute_mode": str(job.get("mode") or "free"),
                        "num_frames": frames_per_act,
                        "seed": int(job["seed"]) + idx * (17 if s_tot > 1 else 1),
                        "soundscape": job["soundscape"],
                        "image_start": f"/{r_start}",
                        "image_end": f"/{r_end}" if r_end else "",
                        "image_refs": image_refs_remote,
                        "audio_guide": f"/{r_audio}" if r_audio else "",
                        "drive_check_updates": bool(job.get("drive_check_updates", True)),
                    }
                    span_lo = round(25.0 + 70.0 * ((idx - 1) / num_acts), 1)
                    span_hi = round(25.0 + 70.0 * (idx / num_acts), 1)
                    act_goal_mode = bool(job.get("goal_mode"))
                    act_attempt = 0
                    while True:
                        act_attempt += 1
                        try:
                            acct, _ = self._run_remote_single_clip(
                                job_id=job_id,
                                step_tag=f"act_{idx:02d}",
                                spec=spec,
                                local_out_mp4=act_mp4,
                                uploads=uploads,
                                cancel_ev=cancel_ev,
                                progress_span=(span_lo, span_hi),
                            )
                            break
                        except InterruptedError:
                            raise
                        except Exception as act_exc:
                            msg_a = str(act_exc)
                            is_fatal_stop = _is_non_retryable_remote_error(msg_a) or "确定性错误" in msg_a
                            if (not act_goal_mode) or is_fatal_stop or act_attempt >= 8:
                                raise
                            with contextlib.suppress(OSError):
                                if act_mp4.is_file():
                                    act_mp4.unlink()
                            with self._lock:
                                j_g = self._jobs.get(job_id)
                                if j_g:
                                    gs = j_g.setdefault("goal_stats", {})
                                    gs["recoveries"] = int(gs.get("recoveries") or 0) + 1
                                    gs["last_interrupt_reason"] = msg_a[:120]
                                    self._save_job_locked(j_g)
                            self._log(
                                job_id,
                                f"🔄 [挂机自愈] 第 {idx}/{num_acts} 幕中断（{msg_a[:100]}），已清理残片并自动重试（第 {act_attempt + 1} 次）...",
                            )
                            retry_wait = self.goal_retry_delays_sec[min(act_attempt - 1, len(self.goal_retry_delays_sec) - 1)]
                            if cancel_ev.wait(retry_wait):
                                raise InterruptedError("任务已取消")
                    act_info = probe_media(act_mp4)
                    if job.get("drive_cache"):
                        self._sync_local_file_to_drive(
                            job_id=job_id,
                            filename=f"act_{idx:02d}.mp4",
                            local_path=act_mp4,
                            cache_account=str(job.get("drive_cache_account") or "auto"),
                            fallback_accounts=[str(job.get("drive_cache_resolved_account") or "")],
                        )
                    prev_dir = job_dir / "acts_previews" / f"act_prev_{idx:02d}"
                    prev_frames = extract_preview_frames(act_mp4, prev_dir, count=4)
                    act_files.append(act_mp4)
                    act_cut_ends.append(None)
                    with self._lock:
                        j = self._jobs[job_id]
                        j["acts"][idx - 1].update({
                            "status": "done",
                            "account": acct,
                            "mp4_path": str(act_mp4),
                            "duration_sec": act_info.get("duration", 0.0),
                            "message": f"已完成（{acct} · {act_info.get('duration', 0.0):.1f}s）",
                            "previews": [
                                f"/api/jobs/{job_id}/files/act_prev_{idx:02d}/{f['filename']}"
                                for f in prev_frames
                            ],
                        })
                        j["progress_pct"] = round(25.0 + 70.0 * (idx / num_acts), 1)
                        self._save_job_locked(j)
                    self._sync_job_manifest_to_drive(job_id)
                    self._log(job_id, f"✅ 第 {idx}/{num_acts} 幕完成（{acct} · {act_info.get('duration', 0):.1f}s）。")

            final_name = f"{job['title']}_{target_sec}s_final.mp4"
            final_mp4 = job_dir / "output" / final_name
            self._log(job_id, "🧩 正在无缝去重拼接全片（精准尾帧衔接 + 音频平滑交叉淡化）并封装 faststart...")
            merge_acts_seamless(
                act_files,
                final_mp4,
                target_seconds=target_sec,
                full_bgm_wav=bgm_wav,
                act_cut_ends=act_cut_ends,
            )
            final_info = probe_media(final_mp4)

            warm_lease_obj: Optional[Dict[str, Any]] = None
            if (
                job["mode"] == "pro"
                and (not bool(job.get("goal_mode")))
                and (not cancel_ev.is_set())
                and (not self._shutting_down)
                and self.pro_post_idle_stop_sec > 0.0
            ):
                with self._lock:
                    j_cur = self._jobs.get(job_id) or {}
                    cur_rt = j_cur.get("active_runtime") if isinstance(j_cur.get("active_runtime"), dict) else None
                    touched = list(j_cur.get("touched_pro_sessions") or [])
                keep_acct = str((cur_rt or {}).get("account") or "")
                keep_sess = str((cur_rt or {}).get("session_name") or "")
                if (not keep_acct or not keep_sess) and touched:
                    keep_acct = str(touched[-1].get("account") or "")
                    keep_sess = str(touched[-1].get("session_name") or "")
                if keep_acct and keep_sess:
                    for pair in touched:
                        p_a, p_s = str(pair.get("account") or ""), str(pair.get("session_name") or "")
                        if p_a and p_s and (p_a, p_s) != (keep_acct, keep_sess):
                            with contextlib.suppress(Exception):
                                self.adapter.stop_runtime(account=p_a, session_name=p_s, stop_all_for_account=False)
                    keep_warm_lease = True
                    warm_lease_obj = {
                        "active": True,
                        "account": keep_acct,
                        "session_name": keep_sess,
                        "gpu": str(job.get("gpu") or "L4"),
                        "high_mem": bool(job.get("high_mem", False)),
                        "expires_at": round(time.time() + self.pro_post_idle_stop_sec, 1),
                        "remaining_sec": int(round(self.pro_post_idle_stop_sec)),
                    }
            if job["mode"] == "pro" and not keep_warm_lease:
                self._stop_all_pro_sessions_for_job(job_id)

            with self._lock:
                j = self._jobs[job_id]
                j["state"] = "completed"
                j["progress_pct"] = 100.0
                j["status_text"] = f"🎉 完成！{final_info.get('duration', target_sec):.2f}s 成片已保存"
                j["final_output"] = {
                    "filename": final_name,
                    "path": str(final_mp4),
                    "url": f"/api/jobs/{job_id}/files/output/{final_name}",
                    "duration_sec": final_info.get("duration", 0.0),
                    "bytes": final_mp4.stat().st_size if final_mp4.is_file() else 0,
                }
                if warm_lease_obj is not None:
                    j["warm_lease"] = warm_lease_obj
                    j["active_runtime"] = {
                        "account": warm_lease_obj["account"],
                        "session_name": warm_lease_obj["session_name"],
                        "mode": "pro",
                    }
                    j["touched_pro_sessions"] = [
                        {"account": warm_lease_obj["account"], "session_name": warm_lease_obj["session_name"]}
                    ]
                self._save_job_locked(j)
            self._log(job_id, f"🎉 完整成品已保存至：{final_mp4}")
            if keep_warm_lease and warm_lease_obj is not None:
                self._log(
                    job_id,
                    f"🔥 Pro 热机宽限期已开启（{int(round(self.pro_post_idle_stop_sec))}s · {warm_lease_obj['account']} / {warm_lease_obj['gpu']}），可直接复拍下一条或点击立即释放止损。",
                )
                self._start_pro_warm_lease_watcher(job_id)
        except InterruptedError:
            keep_warm_lease = False
            self._log(job_id, "🛑 连拍任务已取消。")
        except Exception as exc:
            keep_warm_lease = False
            self._log(job_id, f"❌ 连拍中断：{exc}")
            with self._lock:
                j = self._jobs.get(job_id)
                if j:
                    j["state"] = "failed"
                    j["error"] = str(exc)
                    j["active_runtime"] = None
                    j["status_text"] = f"中断：{exc}（已拍完分幕已保留，点击恢复可断点续拍）"
                    self._save_job_locked(j)
        finally:
            if job["mode"] == "pro" and not keep_warm_lease:
                self._stop_all_pro_sessions_for_job(job_id)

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
                    break
                if stage == "failed":
                    raise RuntimeError(str(st.get("error") or "CPU 预热下载失败"))
                if not p_obj.get("alive", True) and pid > 0:
                    break
                if cancel_ev.wait(min(self.drive_upload_poll_sec, 5.0)):
                    raise InterruptedError("预热任务已取消")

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
                if j.get("state") in {"running", "waiting_gpu", "awaiting_anchor"}:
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
        return free_accts[0]

    def start_director_suggest_job(
        self,
        *,
        idea: str,
        duration_sec: int = 15,
        pacing_mode: str = "narrative",
        model_key: str = "qwen3_4b_abliterated",
        free_account: str = "auto",
        existing_scene_lock: str = "",
        drive_cache: bool = True,
        drive_cache_account: str = "auto",
        drive_check_updates: bool = True,
    ) -> Dict[str, Any]:
        """Spin up a 0-CCU Free CPU runtime to generate a storyboard script via uncensored 4B/3B GGUF."""
        clean_idea = str(idea or "").strip()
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
        plan = (pm_cfg.get("plans") or {}).get(dur_key) or {"acts": DURATION_MAP[dur_key]["acts"], "beats_per_act": 4 if dur_sec >= 15 else 1}
        num_acts = max(1, int(plan.get("acts") or 1))
        beats_per_act = max(1, int(plan.get("beats_per_act") or 1))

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
            "director_model_key": m_key,
            "director_model_label": str(m_cfg["label"]),
            "existing_scene_lock": str(existing_scene_lock or "").strip(),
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
        use_drive = bool(job.get("drive_cache", True))
        cache_acct = str(job.get("drive_cache_account") or "auto")
        check_updates = bool(job.get("drive_check_updates", True))
        cpu_attempted = False
        t0 = time.monotonic()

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
                "--director-dir",
                "/content/h3_director",
                "--status",
                remote_status,
                "--output",
                remote_output,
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
                "soundscape": str(dir_result.get("soundscape") or "").strip(),
                "model_key": str(dir_result.get("model_key") or model_key),
                "model_label": str(dir_result.get("model_label") or model_label),
                "elapsed_sec": round(float(dir_result.get("elapsed_sec") or (time.monotonic() - t0)), 1),
            }
            if dir_result.get("drive_cache_path"):
                final_director_result["drive_cache_path"] = str(dir_result["drive_cache_path"])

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

    def shutdown(self) -> None:
        self._shutting_down = True
        for jid in list(self._cancel_events):
            self._cancel_events[jid].set()
        for jid in list(self._retry_events):
            self._retry_events[jid].set()
        for jid in list(self._watcher_stops):
            self._stop_anchor_watcher(jid)
        for jid in list(self._warm_lease_stops):
            self._stop_all_pro_sessions_for_job(jid)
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
