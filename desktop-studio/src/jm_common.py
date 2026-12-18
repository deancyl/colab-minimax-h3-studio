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
    "balanced_15m": {"key": "balanced_15m", "label": "拟人温和守卡（默认 · 最多等 15 分钟）", "max_wait_sec": 900.0},
    "fast_3m": {"key": "fast_3m", "label": "轻试 3 分钟", "max_wait_sec": 180.0},
    "persistent": {"key": "persistent", "label": "长间隔守望（连续多轮无卡自动暂停防风控）", "max_wait_sec": 0.0},
}
_WIN_RESERVED_NAMES = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}
AUX_JOB_TYPES = frozenset({"drive_prewarm", "director_suggest"})
_GPU_READY_PROBE_CODE = (
    "import json, pathlib, subprocess\n"
    "pathlib.Path('/content/h3_bin').mkdir(parents=True, exist_ok=True)\n"
    "gpus = []\n"
    "try:\n"
    "    p = subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True, timeout=10)\n"
    "    if p.returncode == 0:\n"
    "        gpus = [ln.strip() for ln in (p.stdout or '').splitlines() if 'GPU ' in ln]\n"
    "except Exception:\n"
    "    gpus = []\n"
    "print(json.dumps({'ready': True, 'has_gpu': bool(gpus), 'gpus': gpus}, ensure_ascii=False))\n"
)


def _probe_result_has_gpu(res: Any) -> bool:
    """Return False only when the ready probe explicitly reports has_gpu=False; unparseable output returns True."""
    if not isinstance(res, dict):
        return True
    stdout = str(res.get("stdout") or "").strip()
    if not stdout:
        return True
    for line in reversed(stdout.splitlines()):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            data = json.loads(line)
        except Exception:
            continue
        if isinstance(data, dict) and "has_gpu" in data:
            return bool(data["has_gpu"])
    return True


class AccountConflictError(ValueError):
    """Raised when selected account(s) already run another job or Colab session without force_interrupt."""

    def __init__(self, message: str, *, conflicts: Optional[List[Dict[str, Any]]] = None) -> None:
        super().__init__(message)
        self.conflicts = conflicts or []


class FreePoolCooldownPauseError(RuntimeError):
    """Raised when all Free accounts in the pool appear cooled down so the job pauses gracefully."""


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
    low = (err_text or "").lower()
    if c in {"NO_GPU", "DENYLISTED"} or "denylisted" in low:
        return False
    markers = (
        "503", "502", "504", "429", "412", "404", "rate_limit", "too many", "toomanyassignments",
        "no_runtimes", "too_many_active_runtimes", "quota_exceeded_usage_time",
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
            "denylisted",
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
    low = (err_text or "").lower()
    if c in {"NO_GPU", "DENYLISTED"} or "denylisted" in low:
        return "fatal"
    if c == "NO_RUNTIMES" or "no_runtimes" in low:
        return "transient"
    if c in {"NEED_AUTH", "ACCOUNT_NOT_FOUND"} or any(
        m in low for m in ("401", "invalid_grant", "unauthorized", "need_auth", "re-authenticate", "token expired")
    ):
        return "auth"
    if "403" in low or "forbidden" in low:
        return "forbidden_transient"
    if (
        c in {"TOO_MANY_ASSIGNMENTS", "TOO_MANY_ACTIVE_RUNTIMES"}
        or "412" in low
        or "too many" in low
        or "toomanyassignments" in low
        or "too_many_active_runtimes" in low
    ):
        return "too_many"
    if c in {"QUOTA_EXCEEDED", "QUOTA_EXCEEDED_USAGE_TIME"} or any(
        m in low
        for m in (
            "429",
            "usage limit",
            "quota",
            "quota_exceeded_usage_time",
            "insufficient",
            "cannot connect to gpu backend",
            "resource exhausted",
        )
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
    *,
    director_cut: bool = False,
) -> Tuple[str, int, int, int]:
    """Map micro-act index to (progressive_action_text, macro_act_1based, sub_idx_1based, sub_total).

    When 4 macro acts are sliced into 12x5s micro-acts, injects 3-stage progression cues so
    consecutive 5s clips evolve smoothly instead of repeating the same static phrase 3 times.
    When `total_acts <= len(prompts_list)` (e.g. fast_cut 3-act scenes), injects gentle
    inter-act continuity guidance from Act 2 onward unless `director_cut=True`.
    """
    plist = [str(p or "").strip() for p in (prompts_list or []) if str(p or "").strip()] or ["自然流畅地完成表演动作"]
    n_macro = len(plist)
    tot = max(1, int(total_acts))
    idx0 = max(0, min(tot - 1, int(act_idx_1based) - 1))
    if tot <= n_macro:
        macro_idx = min(idx0, n_macro - 1)
        base_text = plist[macro_idx]
        if tot >= 2 and idx0 >= 1 and not director_cut:
            base_text = (
                f"[Act {idx0 + 1}/{tot} - Continuous Handoff] "
                f"Smoothly continue motion, lighting, and camera flow from the previous shot's ending pose: {base_text}"
            )
        return base_text, macro_idx + 1, 1, 1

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
