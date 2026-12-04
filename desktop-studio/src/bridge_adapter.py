"""Dual-mode adapter communicating with sibling `colab-bridge` or portable `vendor/colab-bridge`."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0
_WIN_ACCESS_RETRY_DELAYS: tuple[float, ...] = (0.15, 0.35, 0.75, 1.5)
_IDEMPOTENT_READ_ACTIONS = frozenset({
    "list_accounts",
    "list_runtimes",
    "probe_account_eligibility",
    "adopt_runtime",
    "stop_runtime",
    "prepare_drive_cache",
    "download_drive_job_file",
    "upload_drive_job_file",
    "download_file",
    "upload_file",
})


def _is_transient_windows_access_error(text: str, code: str = "") -> bool:
    low = f"{code} {text}".lower()
    return any(
        tok in low
        for tok in (
            "winerror 5",
            "winerror 32",
            "permissionerror",
            "permission denied",
            "拒绝访问",
            "另一个程序正在使用此文件",
        )
    )


def _is_idempotent_rpc_retry_safe(action: str, params: Optional[Dict[str, Any]]) -> bool:
    if action in _IDEMPOTENT_READ_ACTIONS:
        return True
    if action in {"exec_code", "exec_file"} and not bool((params or {}).get("auto_create", True)):
        return True
    return False


class BridgeAdapterError(RuntimeError):
    def __init__(self, message: str, code: str = "BRIDGE_ERROR", details: Any = None) -> None:
        super().__init__(message)
        self.code = code
        self.details = details


def _safe_decode(raw: bytes) -> str:
    if not raw:
        return ""
    for enc in ("utf-8-sig", "utf-8", "gbk"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _venv_python(root: Path) -> Optional[Path]:
    for cand in (
        root / ".venv" / "Scripts" / "python.exe",
        root / ".venv" / "bin" / "python",
    ):
        if cand.is_file():
            return cand
    return None


class ColabBridgeAdapter:
    """Calls Colab Bridge via isolated JSON-RPC subprocess (shared sibling or self-contained portable)."""

    def __init__(self, base_dir: Path, bridge_dir_override: str = "") -> None:
        self.base_dir = Path(base_dir).resolve()
        self.bridge_dir_override = (bridge_dir_override or "").strip()
        self.worker_cli = Path(__file__).resolve().parent / "bridge_worker_cli.py"

    def resolve_runtime_paths(self) -> Dict[str, Any]:
        # 1. Explicit configured colab-bridge directory
        if self.bridge_dir_override:
            cfg_root = Path(self.bridge_dir_override).resolve()
            py_exe = _venv_python(cfg_root)
            src_dir = cfg_root / "src"
            if py_exe and src_dir.is_dir():
                return {
                    "ok": True,
                    "mode": "workspace_configured",
                    "python": py_exe,
                    "src_dir": src_dir,
                    "home_dir": cfg_root,
                }

        # 2. Sibling tools/colab-bridge (default on author's workspace PC: shares bound tokens)
        sibling = (self.base_dir.parent / "colab-bridge").resolve()
        sib_py = _venv_python(sibling)
        sib_src = sibling / "src"
        if sib_py and sib_src.is_dir():
            return {
                "ok": True,
                "mode": "workspace_shared",
                "python": sib_py,
                "src_dir": sib_src,
                "home_dir": sibling,
            }

        # 3. Portable standalone mode (vendor/colab-bridge/src inside distributed tool folder)
        vendor_src = (self.base_dir / "vendor" / "colab-bridge" / "src").resolve()
        local_py = _venv_python(self.base_dir) or Path(sys.executable)
        if vendor_src.is_dir() and local_py.is_file():
            standalone_home = (self.base_dir / "data" / "standalone-bridge").resolve()
            return {
                "ok": True,
                "mode": "portable_standalone",
                "python": local_py,
                "src_dir": vendor_src,
                "home_dir": standalone_home,
            }

        return {
            "ok": False,
            "mode": "unconfigured",
            "python": None,
            "src_dir": None,
            "home_dir": None,
        }

    def health_check(self) -> Dict[str, Any]:
        resolved = self.resolve_runtime_paths()
        ok = bool(resolved["ok"] and self.worker_cli.is_file())
        return {
            "ok": ok,
            "mode": resolved["mode"],
            "bridge_home": str(resolved["home_dir"]) if resolved["home_dir"] else "",
            "bridge_python": str(resolved["python"]) if resolved["python"] else "",
            "worker_cli_exists": self.worker_cli.is_file(),
        }

    def _call(self, action: str, params: Optional[Dict[str, Any]] = None, timeout_sec: float = 180.0) -> Any:
        resolved = self.resolve_runtime_paths()
        if not resolved["ok"]:
            raise BridgeAdapterError(
                "未找到 Colab 连接环境（colab-bridge 或便携内置组件）。请先运行 install.ps1 完成初始化。",
                code="BRIDGE_NOT_CONFIGURED",
            )
        if not self.worker_cli.is_file():
            raise BridgeAdapterError(f"bridge_worker_cli.py missing: {self.worker_cli}", code="WORKER_MISSING")

        env = os.environ.copy()
        env["COLAB_BRIDGE_SRC"] = str(resolved["src_dir"])
        env["COLAB_BRIDGE_HOME"] = str(resolved["home_dir"])
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUNBUFFERED"] = "1"

        req_bytes = json.dumps({"action": action, "params": params or {}}, ensure_ascii=False).encode("utf-8")
        delays = (0.0,) + _WIN_ACCESS_RETRY_DELAYS
        last_parsed_err: Optional[BridgeAdapterError] = None
        proc: Optional[subprocess.CompletedProcess[bytes]] = None
        parsed: Optional[Dict[str, Any]] = None
        stdout_text = ""
        stderr_text = ""

        for attempt_idx, delay in enumerate(delays):
            if delay > 0:
                time.sleep(delay)
            try:
                proc = subprocess.run(
                    [str(resolved["python"]), str(self.worker_cli)],
                    input=req_bytes,
                    capture_output=True,
                    env=env,
                    timeout=timeout_sec,
                    creationflags=CREATE_NO_WINDOW,
                )
            except subprocess.TimeoutExpired as exc:
                raise BridgeAdapterError(
                    f"Colab 请求 '{action}' 超时（>{timeout_sec:.0f}s）",
                    code="RPC_TIMEOUT",
                ) from exc
            except OSError as exc:
                is_win_lock = isinstance(exc, PermissionError) or getattr(exc, "winerror", None) in {5, 32}
                if is_win_lock and attempt_idx < len(delays) - 1:
                    continue
                raise

            stdout_text = _safe_decode(proc.stdout).strip()
            stderr_text = _safe_decode(proc.stderr).strip()

            parsed = None
            if stdout_text:
                for line in reversed(stdout_text.splitlines()):
                    line_s = line.strip()
                    if line_s.startswith("{") and line_s.endswith("}"):
                        try:
                            cand = json.loads(line_s)
                            if isinstance(cand, dict) and "ok" in cand:
                                parsed = cand
                                break
                        except json.JSONDecodeError:
                            pass
                if parsed is None:
                    try:
                        cand = json.loads(stdout_text)
                        if isinstance(cand, dict):
                            parsed = cand
                    except json.JSONDecodeError:
                        parsed = None

            if isinstance(parsed, dict) and parsed.get("ok"):
                return parsed.get("data")

            if isinstance(parsed, dict) and not parsed.get("ok"):
                err_msg = str(parsed.get("error") or stderr_text or f"RPC '{action}' failed")
                err_code = str(parsed.get("code") or "RPC_FAILED")
                last_parsed_err = BridgeAdapterError(
                    err_msg,
                    code=err_code,
                    details=parsed.get("details"),
                )
                if (
                    attempt_idx < len(delays) - 1
                    and _is_idempotent_rpc_retry_safe(action, params)
                    and _is_transient_windows_access_error(err_msg, err_code)
                ):
                    continue
                raise last_parsed_err

            if (
                attempt_idx < len(delays) - 1
                and _is_idempotent_rpc_retry_safe(action, params)
                and _is_transient_windows_access_error(stderr_text or stdout_text, "")
            ):
                continue
            break

        if last_parsed_err is not None:
            raise last_parsed_err
        rc = proc.returncode if proc is not None else -1
        raise BridgeAdapterError(
            stderr_text or stdout_text or f"colab-bridge RPC '{action}' exited with code {rc}",
            code="RPC_PROCESS_ERROR",
        )

    def list_accounts(self, refresh_usage: bool = False) -> Dict[str, Any]:
        res = self._call(
            "list_accounts",
            {"refresh_usage": refresh_usage},
            timeout_sec=95.0 if refresh_usage else 60.0,
        )
        return res if isinstance(res, dict) else {"accounts": []}

    def list_runtimes(self, account: Optional[str] = None, sync_remote: bool = True) -> Dict[str, Any]:
        res = self._call(
            "list_runtimes",
            {"account": account, "sync_remote": sync_remote},
            timeout_sec=95.0 if sync_remote else 60.0,
        )
        return res if isinstance(res, dict) else {"runtimes": []}

    def create_runtime(
        self,
        *,
        account: str,
        session_name: str,
        gpu: Optional[str] = None,
        high_mem: bool = False,
    ) -> Dict[str, Any]:
        res = self._call(
            "create_runtime",
            {
                "account": account,
                "session_name": session_name,
                "gpu": gpu,
                "high_mem": high_mem,
            },
            timeout_sec=180.0,
        )
        return res if isinstance(res, dict) else {}

    def stop_runtime(
        self,
        *,
        account: str,
        session_name: Optional[str] = None,
        stop_all_for_account: bool = False,
    ) -> Dict[str, Any]:
        res = self._call(
            "stop_runtime",
            {
                "account": account,
                "session_name": session_name,
                "stop_all_for_account": stop_all_for_account,
            },
            timeout_sec=60.0,
        )
        return res if isinstance(res, dict) else {}

    def upload_file(
        self,
        *,
        account: str,
        session_name: str,
        local_path: str,
        remote_path: str,
        timeout_sec: float = 180.0,
    ) -> Dict[str, Any]:
        res = self._call(
            "upload_file",
            {
                "account": account,
                "session_name": session_name,
                "local_path": str(Path(local_path).resolve()),
                "remote_path": remote_path.lstrip("/"),
            },
            timeout_sec=timeout_sec,
        )
        return res if isinstance(res, dict) else {}

    def download_file(
        self,
        *,
        account: str,
        session_name: str,
        remote_path: str,
        local_path: str,
    ) -> Dict[str, Any]:
        res = self._call(
            "download_file",
            {
                "account": account,
                "session_name": session_name,
                "remote_path": remote_path.lstrip("/"),
                "local_path": str(Path(local_path).resolve()),
            },
            timeout_sec=240.0,
        )
        return res if isinstance(res, dict) else {}

    def exec_code(
        self,
        *,
        account: str,
        session_name: str,
        code: str,
        gpu: Optional[str] = None,
        high_mem: bool = False,
        auto_create: bool = True,
        timeout_sec: float = 60.0,
    ) -> Dict[str, Any]:
        res = self._call(
            "exec_code",
            {
                "account": account,
                "session_name": session_name,
                "code": code,
                "gpu": gpu,
                "high_mem": high_mem,
                "auto_create": auto_create,
                "timeout_sec": timeout_sec,
            },
            timeout_sec=timeout_sec + 20.0,
        )
        return res if isinstance(res, dict) else {}

    def adopt_runtime(
        self,
        *,
        account: str,
        session_name: str,
        gpu: str = "T4",
    ) -> Dict[str, Any]:
        res = self._call(
            "adopt_runtime",
            {"account": account, "session_name": session_name, "gpu": gpu},
            timeout_sec=45.0,
        )
        return res if isinstance(res, dict) else {"adopted": False}

    def probe_account_eligibility(
        self,
        account: str,
        gpu: str = "T4",
    ) -> Dict[str, Any]:
        res = self._call(
            "probe_account_eligibility",
            {"account": account, "gpu": gpu},
            timeout_sec=20.0,
        )
        return res if isinstance(res, dict) else {"ok": False, "gpu_eligible": True, "assignments_count": 0}

    def prepare_drive_cache(
        self,
        *,
        account: str = "auto",
        preferred_account: str = "auto",
        cached_quota_projects: Optional[Dict[str, str]] = None,
        include_token: bool = True,
        auto_enable: bool = True,
        root_folder: str = "ColabMiniMaxH3_Cache",
    ) -> Dict[str, Any]:
        res = self._call(
            "prepare_drive_cache",
            {
                "account": account or "auto",
                "preferred_account": preferred_account or "auto",
                "cached_quota_projects": cached_quota_projects or {},
                "include_token": include_token,
                "auto_enable": auto_enable,
                "root_folder": root_folder,
            },
            timeout_sec=60.0,
        )
        return res if isinstance(res, dict) else {"ok": False, "enabled": False}

    def download_drive_job_file(
        self,
        *,
        account: str,
        quota_project_id: str,
        jobs_folder_id: str,
        job_id: str,
        filename: str,
        local_path: str,
    ) -> Dict[str, Any]:
        res = self._call(
            "download_drive_job_file",
            {
                "account": account,
                "quota_project_id": quota_project_id,
                "jobs_folder_id": jobs_folder_id,
                "job_id": job_id,
                "filename": filename,
                "local_path": str(Path(local_path).resolve()),
            },
            timeout_sec=240.0,
        )
        return res if isinstance(res, dict) else {"ok": False, "found": False}

    def upload_drive_job_file(
        self,
        *,
        account: str,
        quota_project_id: str,
        jobs_folder_id: str,
        job_id: str,
        filename: str,
        local_path: str,
    ) -> Dict[str, Any]:
        res = self._call(
            "upload_drive_job_file",
            {
                "account": account,
                "quota_project_id": quota_project_id,
                "jobs_folder_id": jobs_folder_id,
                "job_id": job_id,
                "filename": filename,
                "local_path": str(Path(local_path).resolve()),
            },
            timeout_sec=240.0,
        )
        return res if isinstance(res, dict) else {"ok": False, "uploaded": False}

    def login_start(self, account_hint: Optional[str] = None, label: Optional[str] = None) -> Dict[str, Any]:
        res = self._call(
            "login_start",
            {"account_hint": account_hint, "label": label, "open_browser": True},
            timeout_sec=30.0,
        )
        return res if isinstance(res, dict) else {}

    def login_finish(
        self,
        flow_id: str,
        code: str,
        account: Optional[str] = None,
        label: Optional[str] = None,
    ) -> Dict[str, Any]:
        res = self._call(
            "login_finish",
            {"flow_id": flow_id, "code": code, "account": account, "label": label},
            timeout_sec=60.0,
        )
        return res if isinstance(res, dict) else {}
