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

class ProRuntimeMixin:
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
            hb_gap = max(0.0, float(self.pro_warm_heartbeat_sec))

        def _watch_warm_lease() -> None:
            now_m = time.monotonic()
            deadline = now_m + grace_sec
            send_hb = hb_gap > 0.0 and grace_sec > hb_gap * 1.25
            next_hb_at = (now_m + hb_gap) if send_hb else 0.0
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
                if send_hb and time.monotonic() >= next_hb_at and (deadline - time.monotonic()) > 0.0:
                    with self._lock:
                        if self._warm_lease_gens.get(job_id) != gen:
                            return
                        j_chk = self._jobs.get(job_id)
                        if not j_chk or not isinstance(j_chk.get("warm_lease"), dict) or not j_chk["warm_lease"].get("active"):
                            return
                    hb_ok = False
                    hb_last_exc: Optional[Exception] = None
                    _gone_tokens = (
                        "404",
                        "not_found",
                        "not found",
                        "no longer active",
                        "not longer active",
                        "sessionnotfound",
                        "runtime_not_found",
                    )
                    for hb_attempt in range(2):
                        try:
                            self.adapter.exec_code(
                                account=acct,
                                session_name=sess,
                                code="print('warm_hb')",
                                auto_create=False,
                                timeout_sec=20.0,
                            )
                            hb_ok = True
                            break
                        except Exception as hb_exc:
                            hb_last_exc = hb_exc
                            hb_low = f"{hb_exc} {getattr(hb_exc, 'code', '')}".lower()
                            if any(tok in hb_low for tok in _gone_tokens):
                                break
                            if hb_attempt == 0:
                                self._log(job_id, f"🩺 Pro 热机宽限期心跳瞬断（{acct} / {sess}: {hb_exc}），重试 1 次...")
                                if stop_ev.wait(1.0):
                                    return
                    if hb_ok:
                        next_hb_at = time.monotonic() + hb_gap
                    else:
                        hb_low = f"{hb_last_exc} {getattr(hb_last_exc, 'code', '')}".lower()
                        is_gone = any(tok in hb_low for tok in _gone_tokens)
                        with self._lock:
                            if self._warm_lease_gens.get(job_id) != gen:
                                return
                            j_dead = self._jobs.get(job_id)
                            if not j_dead or not isinstance(j_dead.get("warm_lease"), dict) or not j_dead["warm_lease"].get("active"):
                                return
                            j_dead["warm_lease"]["active"] = False
                            j_dead["warm_lease"]["remaining_sec"] = 0
                            self._save_job_locked(j_dead)
                        confirmed_removed = is_gone
                        if not is_gone:
                            try:
                                self.adapter.stop_runtime(
                                    account=acct,
                                    session_name=sess,
                                    stop_all_for_account=False,
                                )
                                confirmed_removed = True
                            except Exception as stop_exc:
                                st_low = f"{stop_exc} {getattr(stop_exc, 'code', '')}".lower()
                                if any(tok in st_low for tok in _gone_tokens):
                                    confirmed_removed = True
                                else:
                                    self._log(
                                        job_id,
                                        f"⚠️ Pro 热机宽限期心跳失败后止损停机失败（{acct} / {sess}: {stop_exc}），保留 touched_pro_sessions 以便后续重试释放。",
                                    )
                        with self._lock:
                            j_dead = self._jobs.get(job_id)
                            if j_dead:
                                rt_d = j_dead.get("active_runtime")
                                if (
                                    isinstance(rt_d, dict)
                                    and str(rt_d.get("account") or "") == acct
                                    and str(rt_d.get("session_name") or "") == sess
                                ):
                                    j_dead["active_runtime"] = None
                                if confirmed_removed:
                                    touched_d = j_dead.get("touched_pro_sessions")
                                    if isinstance(touched_d, list):
                                        j_dead["touched_pro_sessions"] = [
                                            p
                                            for p in touched_d
                                            if not (
                                                isinstance(p, dict)
                                                and str(p.get("account") or "") == acct
                                                and str(p.get("session_name") or "") == sess
                                            )
                                        ]
                                self._save_job_locked(j_dead)
                        if is_gone:
                            self._log(job_id, f"⚠️ Pro 热机宽限期心跳失败（{acct} / {sess}: {hb_last_exc}），判定会话已被回收，已清除可复用状态。")
                        elif confirmed_removed:
                            self._log(job_id, f"🛡️ Pro 热机宽限期心跳连续失败（{acct} / {sess}: {hb_last_exc}），已主动停机止损。")
                        return
            with self._lock:
                if self._warm_lease_gens.get(job_id) != gen:
                    return
                j = self._jobs.get(job_id)
                if not j or not isinstance(j.get("warm_lease"), dict) or not j["warm_lease"].get("active"):
                    return
                j["warm_lease"]["active"] = False
                j["warm_lease"]["remaining_sec"] = 0
                self._save_job_locked(j)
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
            for p in list(job.get("touched_pro_sessions") or []):
                if isinstance(p, dict) and p.get("account") and p.get("session_name"):
                    pair = {"account": str(p["account"]), "session_name": str(p["session_name"])}
                    if pair not in targets:
                        targets.append(pair)
            if isinstance(rt, dict) and rt.get("account") and rt.get("session_name"):
                pair = {"account": str(rt["account"]), "session_name": str(rt["session_name"])}
                if pair not in targets:
                    targets.append(pair)
            if wl and wl.get("active") and wl.get("account") and wl.get("session_name"):
                pair = {"account": str(wl["account"]), "session_name": str(wl["session_name"])}
                if pair not in targets:
                    targets.append(pair)
            if wl is not None:
                wl["active"] = False
                wl["remaining_sec"] = 0
            job["active_runtime"] = None
            job["pro_countdown_sec"] = 0
            self._save_job_locked(job)
        stopped = []
        confirmed_pairs = set()
        _gone_tokens = (
            "404",
            "not_found",
            "not found",
            "no longer active",
            "not longer active",
            "sessionnotfound",
            "runtime_not_found",
        )
        for target in targets:
            t_acct = str(target["account"])
            t_sess = str(target["session_name"])
            try:
                self.adapter.stop_runtime(
                    account=t_acct,
                    session_name=t_sess,
                    stop_all_for_account=False,
                )
                stopped.append(target)
                confirmed_pairs.add((t_acct, t_sess))
                self._log(job_id, f"🛑 已手动释放运行时：{t_acct} / {t_sess}")
            except Exception as exc:
                low_e = f"{exc} {getattr(exc, 'code', '')}".lower()
                if any(tok in low_e for tok in _gone_tokens):
                    confirmed_pairs.add((t_acct, t_sess))
                self._log(job_id, f"⚠️ 释放运行时失败：{exc}")
        with self._lock:
            j = self._jobs.get(job_id)
            if j is not None:
                j["active_runtime"] = None
                j["pro_countdown_sec"] = 0
                if isinstance(j.get("touched_pro_sessions"), list):
                    j["touched_pro_sessions"] = [
                        p
                        for p in j["touched_pro_sessions"]
                        if not (
                            isinstance(p, dict)
                            and (str(p.get("account") or ""), str(p.get("session_name") or "")) in confirmed_pairs
                        )
                    ]
                if isinstance(j.get("warm_lease"), dict):
                    j["warm_lease"]["active"] = False
                    j["warm_lease"]["remaining_sec"] = 0
                self._save_job_locked(j)
        return {"ok": True, "stopped": stopped}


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


    def _record_pending_pro_session(self, job_id: str, account: str, session_name: str) -> None:
        acct = str(account or "").strip()
        sess = str(session_name or "").strip()
        if not acct or not sess:
            return
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            touched = job.setdefault("touched_pro_sessions", [])
            if not any(
                isinstance(p, dict)
                and str(p.get("account") or "") == acct
                and str(p.get("session_name") or "") == sess
                for p in touched
            ):
                touched.append({"account": acct, "session_name": sess, "pending": True})
                self._save_job_locked(job)


    def _clear_pending_pro_session(self, job_id: str, account: str, session_name: str) -> None:
        acct = str(account or "").strip()
        sess = str(session_name or "").strip()
        if not acct or not sess:
            return
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            touched = job.get("touched_pro_sessions")
            if not isinstance(touched, list):
                return
            new_touched = [
                p
                for p in touched
                if not (
                    isinstance(p, dict)
                    and str(p.get("account") or "") == acct
                    and str(p.get("session_name") or "") == sess
                    and bool(p.get("pending"))
                )
            ]
            if len(new_touched) != len(touched):
                job["touched_pro_sessions"] = new_touched
                self._save_job_locked(job)


    @staticmethod
    def _is_definite_pro_reject(err_text: str, code: str = "") -> bool:
        low_e = (err_text or "").lower()
        code_e = (code or "").lower()
        return any(
            tok in low_e or tok in code_e
            for tok in (
                "401",
                "need_auth",
                "412",
                "too_many",
                "invalid_hardware",
                "quota",
                "usage limit",
                "ineligible",
                "denylisted",
                "low_ccu_protection",
            )
        )


    def _record_touched_session(self, job_id: str, account: str, session_name: str, mode: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            job["active_runtime"] = {"account": account, "session_name": session_name, "mode": mode}
            if mode == "pro":
                touched = job.setdefault("touched_pro_sessions", [])
                pair = {"account": account, "session_name": session_name}
                replaced = False
                for idx, existing in enumerate(touched):
                    if (
                        isinstance(existing, dict)
                        and str(existing.get("account") or "") == account
                        and str(existing.get("session_name") or "") == session_name
                    ):
                        touched[idx] = pair
                        replaced = True
                        break
                if not replaced:
                    touched.append(pair)
            self._save_job_locked(job)


    def _release_failed_pro_session(
        self,
        job_id: str,
        account: str,
        session_name: str,
        stop_all_for_account: bool = False,
    ) -> None:
        acct = str(account or "").strip()
        sess = str(session_name or "").strip()
        if not acct or not sess:
            return
        try:
            self.adapter.stop_runtime(account=acct, session_name=sess, stop_all_for_account=bool(stop_all_for_account))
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
            pairs: List[Dict[str, str]] = []
            seen_pair_keys = set()
            for p in list(job.get("touched_pro_sessions") or []):
                if isinstance(p, dict) and p.get("account") and p.get("session_name"):
                    key = (str(p["account"]), str(p["session_name"]))
                    if key not in seen_pair_keys:
                        seen_pair_keys.add(key)
                        pairs.append({"account": key[0], "session_name": key[1]})
            rt = job.get("active_runtime")
            if isinstance(rt, dict) and rt.get("account") and rt.get("session_name"):
                key = (str(rt["account"]), str(rt["session_name"]))
                if key not in seen_pair_keys:
                    seen_pair_keys.add(key)
                    pairs.append({"account": key[0], "session_name": key[1]})
            wl = job.get("warm_lease") if isinstance(job.get("warm_lease"), dict) else None
            if wl and wl.get("account") and wl.get("session_name"):
                key = (str(wl["account"]), str(wl["session_name"]))
                if key not in seen_pair_keys:
                    seen_pair_keys.add(key)
                    pairs.append({"account": key[0], "session_name": key[1]})
            if wl is not None:
                wl["active"] = False
                wl["remaining_sec"] = 0
            job["active_runtime"] = None
            job["pro_countdown_sec"] = 0
            self._save_job_locked(job)
        confirmed_pairs = set()
        _gone_tokens = (
            "404",
            "not_found",
            "not found",
            "no longer active",
            "not longer active",
            "sessionnotfound",
            "runtime_not_found",
        )
        for pair in pairs:
            acct, sess = str(pair.get("account") or ""), str(pair.get("session_name") or "")
            if not acct or not sess:
                continue
            try:
                self.adapter.stop_runtime(account=acct, session_name=sess, stop_all_for_account=False)
                confirmed_pairs.add((acct, sess))
                self._log(job_id, f"🛡️ Pro 运行时已安全释放：{acct} / {sess}")
            except Exception as exc:
                low_e = f"{exc} {getattr(exc, 'code', '')}".lower()
                if any(tok in low_e for tok in _gone_tokens):
                    confirmed_pairs.add((acct, sess))
                self._log(job_id, f"⚠️ 释放 Pro 运行时失败 ({acct}): {exc}")
        self._stop_pro_warm_lease_watcher(job_id)
        with self._lock:
            job = self._jobs.get(job_id)
            if job:
                job["active_runtime"] = None
                if isinstance(job.get("touched_pro_sessions"), list):
                    job["touched_pro_sessions"] = [
                        p
                        for p in job["touched_pro_sessions"]
                        if not (
                            isinstance(p, dict)
                            and (str(p.get("account") or ""), str(p.get("session_name") or "")) in confirmed_pairs
                        )
                    ]
                job["pro_countdown_sec"] = 0
                if isinstance(job.get("warm_lease"), dict):
                    job["warm_lease"]["active"] = False
                    job["warm_lease"]["remaining_sec"] = 0
                self._save_job_locked(job)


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
        for acct_idx, acct in enumerate(candidates):
            if cancel_ev.is_set() or self._shutting_down:
                raise InterruptedError("任务已取消")

            has_next_candidate = acct_idx < (len(candidates) - 1)
            reuse_warm_sess = (
                warm_rt_cur
                and str(warm_rt_cur.get("account") or "") == acct
                and str(warm_rt_cur.get("session_name") or "")
            )
            sess = str(reuse_warm_sess) if reuse_warm_sess else f"h3-{mode}-{job_id[-6:]}"
            sess_may_be_live = False
            pending_tracked = False
            ready_res: Any = None
            try:
                if reuse_warm_sess:
                    try:
                        ready_res = self.adapter.exec_code(
                            account=acct,
                            session_name=sess,
                            code=_GPU_READY_PROBE_CODE,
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
                    created_ok = False
                    self._record_pending_pro_session(job_id, acct, sess)
                    pending_tracked = True
                    try:
                        create_fn = getattr(self.adapter, "create_runtime", None)
                        if callable(create_fn):
                            create_fn(
                                account=acct,
                                session_name=sess,
                                gpu=gpu,
                                high_mem=high_mem,
                            )
                            created_ok = True
                            sess_may_be_live = True
                            ready_res = self.adapter.exec_code(
                                account=acct,
                                session_name=sess,
                                code=_GPU_READY_PROBE_CODE,
                                gpu=gpu,
                                high_mem=high_mem,
                                auto_create=False,
                                timeout_sec=45.0,
                            )
                        else:
                            ready_res = self.adapter.exec_code(
                                account=acct,
                                session_name=sess,
                                code=_GPU_READY_PROBE_CODE,
                                gpu=gpu,
                                high_mem=high_mem,
                                auto_create=True,
                                timeout_sec=180.0,
                            )
                            created_ok = True
                            sess_may_be_live = True
                        break
                    except Exception as conn_exc:
                        low_c = str(conn_exc).lower()
                        code_c = str(getattr(conn_exc, "code", "") or "").lower()
                        if (not created_ok) and self._is_definite_pro_reject(str(conn_exc), code_c):
                            self._clear_pending_pro_session(job_id, acct, sess)
                            pending_tracked = False
                        is_hard_block = any(
                            tok in low_c or tok in code_c
                            for tok in (
                                "412",
                                "too_many_assignments",
                                "too_many_active_runtimes",
                                "401",
                                "403",
                                "need_auth",
                                "low_ccu_protection",
                                "invalid_hardware",
                                "denylisted",
                                "quota_exceeded_usage_time",
                            )
                        )
                        is_no_runtimes = ("no_runtimes" in low_c) or (code_c == "no_runtimes")
                        is_ambiguous_assign = (not is_hard_block) and (not is_no_runtimes) and any(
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
                            ready_res = self.adapter.exec_code(
                                account=acct,
                                session_name=sess,
                                code=_GPU_READY_PROBE_CODE,
                                gpu=gpu,
                                high_mem=high_mem,
                                auto_create=False,
                                timeout_sec=45.0,
                            )
                            self._log(job_id, f"⚡ 已领养 Pro 账号 {acct} 远端就绪的 {gpu}（{sess}），已纳入止损监管。")
                            break
                        can_retry_same = (not is_hard_block) and (
                            is_ambiguous_assign or is_no_runtimes or code_c == "colab_api_error"
                        )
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

                if not _probe_result_has_gpu(ready_res):
                    self._release_failed_pro_session(job_id, acct, sess, True)
                    last_err = RuntimeError(f"Pro 账号 {acct} 分配到无卡 CPU 运行时（未检测到 {gpu}），已当场止损释放")
                    self._log(job_id, f"🚨 Pro 账号 {acct} 请求 {gpu} 却回落为无卡运行时（{sess}），已当场停机止损并切换账号...")
                    continue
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
                    is_uncertain_timeout = any(
                        tok in f"{exc} {exc.code}".lower()
                        for tok in ("timed out", "timeout", "rpc_timeout", "connection reset", "broken pipe")
                    )
                    if sess_may_be_live or (pending_tracked and has_next_candidate and is_uncertain_timeout):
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
                    is_uncertain_timeout = any(
                        tok in msg_s.lower()
                        for tok in ("timed out", "timeout", "rpc_timeout", "connection reset", "broken pipe")
                    )
                    if sess_may_be_live or (pending_tracked and has_next_candidate and is_uncertain_timeout):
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
        blocked_412_accts: List[str] = []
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
                warm_sess = ""
                with self._lock:
                    j_warm = self._jobs.get(job_id)
                    if j_warm and isinstance(j_warm.get("active_runtime"), dict):
                        rt_cand = j_warm["active_runtime"]
                        if (
                            str(rt_cand.get("account") or "") == acct
                            and str(rt_cand.get("session_name") or "").strip()
                        ):
                            warm_sess = str(rt_cand.get("session_name") or "").strip()
                try:
                    with self._lock:
                        j_r = self._jobs.get(job_id)
                        if j_r:
                            j_r["state"] = "running"
                            j_r["gpu_wait"] = {
                                "round": round_num,
                                "attempts": total_attempts,
                                "next_retry_sec": 0,
                                "last_reason": "",
                                "blocked_412_accounts": list(blocked_412_accts),
                            }
                            j_r["status_text"] = f"🎯 挂机守望第 {round_num} 轮：正在连接 {acct} 的 {gpu}..."
                            self._save_job_locked(j_r)
                    ready_res: Any = None
                    if warm_sess:
                        try:
                            warm_res = self.adapter.exec_code(
                                account=acct,
                                session_name=warm_sess,
                                code=_GPU_READY_PROBE_CODE,
                                gpu=gpu,
                                high_mem=high_mem,
                                auto_create=False,
                                timeout_sec=45.0,
                            )
                            if _probe_result_has_gpu(warm_res):
                                sess = warm_sess
                                ready_res = warm_res
                                self._log(job_id, f"🔥 [挂机第 {round_num} 轮] [{acct}] 复用已有 Pro 热机直连成功（{sess}）！")
                        except Exception as warm_exc:
                            self._log(job_id, f"ℹ️ [挂机第 {round_num} 轮] [{acct}] 热机直连失败（{warm_sess}: {warm_exc}），回退常规申请...")
                            with self._lock:
                                j_clr = self._jobs.get(job_id)
                                if j_clr and isinstance(j_clr.get("active_runtime"), dict):
                                    rt_c = j_clr["active_runtime"]
                                    if (
                                        str(rt_c.get("account") or "") == acct
                                        and str(rt_c.get("session_name") or "") == warm_sess
                                    ):
                                        j_clr["active_runtime"] = None
                                        self._save_job_locked(j_clr)
                    if ready_res is None:
                        self._log(job_id, f"🎯 [挂机第 {round_num} 轮] [{acct}] 正在连接 {gpu}{' + 高RAM' if high_mem else ''} 运行时（{sess}）...")
                        created_ok = False
                        self._record_pending_pro_session(job_id, acct, sess)
                        try:
                            create_fn = getattr(self.adapter, "create_runtime", None)
                            if callable(create_fn):
                                create_fn(
                                    account=acct,
                                    session_name=sess,
                                    gpu=gpu,
                                    high_mem=high_mem,
                                )
                                created_ok = True
                                ready_res = self.adapter.exec_code(
                                    account=acct,
                                    session_name=sess,
                                    code=_GPU_READY_PROBE_CODE,
                                    gpu=gpu,
                                    high_mem=high_mem,
                                    auto_create=False,
                                    timeout_sec=45.0,
                                )
                            else:
                                ready_res = self.adapter.exec_code(
                                    account=acct,
                                    session_name=sess,
                                    code=_GPU_READY_PROBE_CODE,
                                    gpu=gpu,
                                    high_mem=high_mem,
                                    auto_create=True,
                                    timeout_sec=180.0,
                                )
                                created_ok = True
                        except Exception as conn_exc:
                            low_c = str(conn_exc).lower()
                            code_c = str(getattr(conn_exc, "code", "") or "").lower()
                            if (not created_ok) and self._is_definite_pro_reject(str(conn_exc), code_c):
                                self._clear_pending_pro_session(job_id, acct, sess)
                            if any(tok in low_c or tok in code_c for tok in ("401", "need_auth", "invalid_grant")):
                                raise
                            is_no_runtimes = ("no_runtimes" in low_c) or (code_c == "no_runtimes")
                            is_quota_or_denied = any(
                                tok in low_c or tok in code_c
                                for tok in ("quota_exceeded_usage_time", "denylisted")
                            )
                            is_412 = (
                                (not is_no_runtimes)
                                and (not is_quota_or_denied)
                                and any(
                                    tok in low_c or tok in code_c
                                    for tok in (
                                        "412",
                                        "too_many_assignments",
                                        "too many assignments",
                                        "too_many_active_runtimes",
                                        "too_many",
                                        "precondition",
                                    )
                                )
                            )
                            is_transient = any(
                                tok in low_c or tok in code_c
                                for tok in ("timed out", "timeout", "rpc_timeout", "connection", "service unavailable", "503", "502", "504")
                            )
                            if (is_transient or is_412) and hasattr(self.adapter, "adopt_runtime"):
                                reason_tag = "412 配额占用" if is_412 else "网关超时/503"
                                self._log(job_id, f"🔎 [挂机] Pro 账号 {acct} 遇{reason_tag}，先探查远端是否已分配 {gpu}（尝试领养）...")
                                adopted_sess = ""
                                with contextlib.suppress(Exception):
                                    ad_res = self.adapter.adopt_runtime(account=acct, session_name=sess, gpu=gpu)
                                    if isinstance(ad_res, dict) and ad_res.get("adopted"):
                                        adopted_sess = str(ad_res.get("session_name") or sess)
                                if adopted_sess:
                                    sess = adopted_sess
                                    self._record_touched_session(job_id, acct, sess, "pro")
                                    ready_res = self.adapter.exec_code(
                                        account=acct,
                                        session_name=sess,
                                        code=_GPU_READY_PROBE_CODE,
                                        gpu=gpu,
                                        high_mem=high_mem,
                                        auto_create=False,
                                        timeout_sec=45.0,
                                    )
                                    self._log(job_id, f"⚡ [挂机] 已领养 Pro 账号 {acct} 远端就绪的 {gpu}（{sess}）。")
                                else:
                                    if is_412 and acct not in blocked_412_accts:
                                        blocked_412_accts.append(acct)
                                    raise
                            else:
                                if is_412 and acct not in blocked_412_accts:
                                    blocked_412_accts.append(acct)
                                raise

                    if acct in blocked_412_accts:
                        blocked_412_accts.remove(acct)
                    if not _probe_result_has_gpu(ready_res):
                        self._release_failed_pro_session(job_id, acct, sess, True)
                        last_err_text = f"Pro 账号 {acct} 分配到无卡 CPU 运行时（未检测到 {gpu}）"
                        self._log(job_id, f"🚨 [挂机] Pro 账号 {acct} 请求 {gpu} 却回落为无卡运行时（{sess}），已当场停机止损并切换账号...")
                        continue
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
                    if any(tok in low_s or tok in code_s.lower() for tok in ("401", "need_auth", "invalid_grant")):
                        raise RuntimeError(f"Pro 账号 {acct} 授权失效，请重新登录：{msg_s}") from exc
                    if msg_s.startswith("NO_GPU::"):
                        raise RuntimeError(msg_s.split("NO_GPU::", 1)[1]) from exc
                    if _is_non_retryable_remote_error(msg_s, code_s):
                        self._stop_all_pro_sessions_for_job(job_id)
                        raise RuntimeError(f"确定性错误（已止损停止挂机防空烧 CCU）：{msg_s}") from exc
                    last_err_text = msg_s
                    is_no_runtimes_outer = ("no_runtimes" in low_s) or (code_s.lower() == "no_runtimes")
                    is_quota_or_denied_outer = any(
                        tok in low_s or tok in code_s.lower()
                        for tok in ("quota_exceeded_usage_time", "denylisted")
                    )
                    if (
                        (not is_no_runtimes_outer)
                        and (not is_quota_or_denied_outer)
                        and any(
                            tok in low_s or tok in code_s.lower()
                            for tok in (
                                "412",
                                "too_many_assignments",
                                "too many assignments",
                                "too_many_active_runtimes",
                                "too_many",
                                "precondition",
                            )
                        )
                    ):
                        if acct not in blocked_412_accts:
                            blocked_412_accts.append(acct)
                    if any(tok in low_s for tok in ("404", "no longer active", "not longer active", "sessionnotfound", "403")):
                        pro_session_epochs[acct] = int(pro_session_epochs.get(acct, 0)) + 1
                    self._stop_all_pro_sessions_for_job(job_id)
                    with self._lock:
                        j_rec = self._jobs.get(job_id)
                        if j_rec:
                            gs = j_rec.setdefault("goal_stats", {})
                            gs["recoveries"] = int(gs.get("recoveries") or 0) + 1
                            gs["last_interrupt_reason"] = msg_s[:120]
                            gw_rec = j_rec.setdefault("gpu_wait", {})
                            if isinstance(gw_rec, dict):
                                gw_rec["blocked_412_accounts"] = list(blocked_412_accts)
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
                        "blocked_412_accounts": list(blocked_412_accts),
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
