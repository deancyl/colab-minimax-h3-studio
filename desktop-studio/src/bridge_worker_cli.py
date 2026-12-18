"""Subprocess JSON-RPC helper executed inside colab-bridge's Python runtime.

Works identically with sibling `tools/colab-bridge` or portable `vendor/colab-bridge`
without requiring the `mcp` package.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict


def _setup_sys_path() -> Path:
    src_override = (os.environ.get("COLAB_BRIDGE_SRC") or "").strip()
    bridge_home = Path(os.environ.get("COLAB_BRIDGE_HOME", "")).resolve()
    src_dir = Path(src_override).resolve() if src_override else (bridge_home / "src")
    if not src_dir.is_dir():
        raise FileNotFoundError(f"colab-bridge src directory not found: {src_dir}")
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    return bridge_home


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


def _patch_bridge_storage_retries(storage_mod: Any) -> None:
    """Retry transient Windows WinError 5/32 locks in colab-bridge's atomic_write_bytes without editing colab-bridge."""
    orig: Callable[[Path, bytes], None] | None = getattr(storage_mod, "atomic_write_bytes", None)
    if orig is None or getattr(orig, "_h3_win_retry_patched", False):
        return

    def _retrying_atomic_write_bytes(path: Path, payload: bytes) -> None:
        delay = 0.04
        for attempt in range(8):
            try:
                orig(path, payload)
                return
            except PermissionError:
                if attempt >= 7:
                    raise
                time.sleep(delay)
                delay = min(0.5, delay * 1.5)

    setattr(_retrying_atomic_write_bytes, "_h3_win_retry_patched", True)
    storage_mod.atomic_write_bytes = _retrying_atomic_write_bytes


def _parse_env_ws_proxy() -> Dict[str, Any]:
    raw = (
        os.environ.get("HTTPS_PROXY")
        or os.environ.get("https_proxy")
        or os.environ.get("HTTP_PROXY")
        or os.environ.get("http_proxy")
        or ""
    ).strip()
    if not raw:
        return {}
    from urllib.parse import unquote, urlparse

    url_s = raw if "://" in raw else f"http://{raw}"
    parsed = urlparse(url_s)
    if not parsed.hostname or not parsed.port:
        return {}
    scheme = (parsed.scheme or "http").lower()
    if scheme in {"http", "https"}:
        ptype = "http"
    elif scheme in {"socks5h", "socks5", "socks4", "socks4a"}:
        ptype = scheme
    else:
        ptype = "http"
    opts: Dict[str, Any] = {
        "http_proxy_host": parsed.hostname,
        "http_proxy_port": int(parsed.port),
        "proxy_type": ptype,
    }
    if parsed.username is not None:
        opts["http_proxy_auth"] = (unquote(parsed.username), unquote(parsed.password or ""))
    no_raw = (os.environ.get("NO_PROXY") or os.environ.get("no_proxy") or "").strip()
    if no_raw:
        no_list = [item.strip() for item in no_raw.split(",") if item.strip()]
        if no_list:
            opts["http_no_proxy"] = no_list
    return opts


def _patch_websocket_env_proxy(ws_mod: Any = None) -> bool:
    """Make websocket-client honor HTTP_PROXY/HTTPS_PROXY when callers omit http_proxy_host."""
    proxy_opts = _parse_env_ws_proxy()
    if not proxy_opts:
        return False
    if ws_mod is None:
        try:
            import websocket as ws_mod  # type: ignore[no-redef]
        except Exception:
            return False

    def _inject(kwargs: Dict[str, Any]) -> Dict[str, Any]:
        if kwargs.get("http_proxy_host"):
            return kwargs
        merged = dict(kwargs)
        for k, v in proxy_opts.items():
            merged.setdefault(k, v)
        return merged

    ws_app = getattr(ws_mod, "WebSocketApp", None)
    orig_rf = getattr(ws_app, "run_forever", None) if ws_app is not None else None
    if callable(orig_rf) and not getattr(orig_rf, "_h3_ws_proxy_patched", False):
        def _patched_run_forever(self_app: Any, *args: Any, **kwargs: Any) -> Any:
            return orig_rf(self_app, *args, **_inject(kwargs))
        setattr(_patched_run_forever, "_h3_ws_proxy_patched", True)
        ws_app.run_forever = _patched_run_forever

    ws_cls = getattr(ws_mod, "WebSocket", None)
    orig_conn = getattr(ws_cls, "connect", None) if ws_cls is not None else None
    if callable(orig_conn) and not getattr(orig_conn, "_h3_ws_proxy_patched", False):
        def _patched_connect(self_ws: Any, url: str, **options: Any) -> Any:
            return orig_conn(self_ws, url, **_inject(options))
        setattr(_patched_connect, "_h3_ws_proxy_patched", True)
        ws_cls.connect = _patched_connect

    orig_create = getattr(ws_mod, "create_connection", None)
    if callable(orig_create) and not getattr(orig_create, "_h3_ws_proxy_patched", False):
        def _patched_create_connection(url: str, *args: Any, **options: Any) -> Any:
            return orig_create(url, *args, **_inject(options))
        setattr(_patched_create_connection, "_h3_ws_proxy_patched", True)
        ws_mod.create_connection = _patched_create_connection

    return True


def _build_local_service(bridge_home: Path) -> Any:
    _patch_websocket_env_proxy()
    import storage as _bridge_storage
    _patch_bridge_storage_retries(_bridge_storage)

    from auth_manager import AuthManager
    from colab_service import ColabService
    from router import AccountRouter
    from storage import BridgePaths, StateRepository, TokenStore, load_config, setup_logging

    paths = BridgePaths(home=bridge_home)
    paths.ensure_dirs()
    setup_logging(paths.logs_dir, log_to_stderr=False)
    config = load_config(paths)
    repo = StateRepository(paths)
    token_store = TokenStore(paths.tokens_dir)
    auth_manager = AuthManager(paths, repo, token_store, config)
    router = AccountRouter()
    return ColabService(paths, repo, token_store, config, auth_manager, router)


def _dispatch_with_service(svc: Any, action: str, params: Dict[str, Any]) -> Any:
    # Fail fast inside colab_cli so job_manager handles Free T4 multi-round preemption directly.
    if action in {"create_runtime", "exec_code", "exec_file"}:
        os.environ["COLAB_CLI_ASSIGN_RETRIES"] = str(int(params.get("assign_retries", 0)))

    if action == "get_access_token":
        acc_name = str(params.get("account") or "").strip()
        if not acc_name:
            raise ValueError("get_access_token requires account")
        creds = svc.auth_manager.get_credentials(acc_name)
        tok = str(getattr(creds, "token", "") or "").strip()
        if not tok:
            raise RuntimeError(f"账号 {acc_name} 缺少有效 Google OAuth 令牌")
        expiry_obj = getattr(creds, "expiry", None)
        expiry_iso = expiry_obj.isoformat() if hasattr(expiry_obj, "isoformat") else ""
        return {
            "ok": True,
            "account": acc_name,
            "token": tok,
            "expiry": expiry_iso,
        }

    if action == "list_accounts":
        return svc.list_accounts(refresh_usage=bool(params.get("refresh_usage", False)))

    if action == "list_runtimes":
        return svc.sync_and_list_runtimes(
            account=params.get("account") or None,
            sync_remote=bool(params.get("sync_remote", True)),
        )

    if action == "adopt_runtime":
        import uuid as _uuid
        from colab_service import _accelerator_to_str, _shape_value_to_label, _variant_to_str
        from models import SessionRecord, utc_now_iso

        acct = str(params.get("account") or "").strip()
        sess_name = str(params.get("session_name") or f"h3-adopt-{_uuid.uuid4().hex[:6]}").strip()
        target_gpu = str(params.get("gpu") or "T4").strip().upper()
        if not acct:
            return {"ok": True, "adopted": False}

        client = svc._client_factory(acct)
        assignments = client.list_assignments()
        local_sessions = svc.repo.list_sessions(acct)
        by_ep = {s.endpoint: s for s in local_sessions}

        for remote in assignments:
            acc_val = _accelerator_to_str(remote.accelerator)
            hw = "CPU" if acc_val == "NONE" else acc_val.upper()
            if target_gpu and target_gpu not in hw and hw != "GPU":
                continue
            proxy = remote.runtime_proxy_info
            exp_at = proxy.expires_at().isoformat() if hasattr(proxy, "expires_at") else None
            if remote.endpoint in by_ep:
                existing = by_ep[remote.endpoint]
                existing.url = proxy.url
                existing.token = proxy.token
                existing.token_expires_at = exp_at
                svc.repo.upsert_session(existing)
                return {
                    "ok": True,
                    "adopted": True,
                    "account": acct,
                    "session_name": existing.session_name,
                    "endpoint": existing.endpoint,
                    "hardware": hw,
                }
            chosen = sess_name
            if svc.repo.get_session(acct, chosen) is not None:
                chosen = f"{sess_name}-{_uuid.uuid4().hex[:4]}"
            now_iso = utc_now_iso()
            rec = SessionRecord(
                account=acct,
                session_name=chosen,
                endpoint=remote.endpoint,
                notebook_hash=str(_uuid.uuid4()),
                url=proxy.url,
                token=proxy.token,
                token_expires_at=exp_at,
                accelerator=acc_val,
                variant=_variant_to_str(remote.variant),
                machine_shape=_shape_value_to_label(getattr(remote, "machine_shape", 0)),
                created_at=now_iso,
                last_used_at=now_iso,
            )
            svc.repo.upsert_session(rec)
            return {
                "ok": True,
                "adopted": True,
                "account": acct,
                "session_name": rec.session_name,
                "endpoint": rec.endpoint,
                "hardware": hw,
            }
        return {"ok": True, "adopted": False}

    if action == "create_runtime":
        return svc.create_runtime(
            account=params.get("account") or None,
            session_name=params.get("session_name") or None,
            gpu=params.get("gpu") or None,
            tpu=params.get("tpu") or None,
            high_mem=bool(params.get("high_mem", False)),
            fallback_gpus=params.get("fallback_gpus") or None,
        )

    if action == "stop_runtime":
        return svc.stop_runtime(
            account=params.get("account") or None,
            session_name=params.get("session_name") or None,
            stop_all_for_account=bool(params.get("stop_all_for_account", False)),
        )

    if action == "upload_file":
        return svc.upload_file(
            local_path=str(params["local_path"]),
            remote_path=str(params["remote_path"]),
            account=str(params["account"]),
            session_name=params.get("session_name") or None,
        )

    if action == "download_file":
        return svc.download_file(
            remote_path=str(params["remote_path"]),
            local_path=str(params["local_path"]),
            account=params.get("account") or None,
            session_name=params.get("session_name") or None,
        )

    if action == "exec_code":
        return svc.exec_code(
            code=str(params["code"]),
            account=params.get("account") or None,
            session_name=params.get("session_name") or None,
            gpu=params.get("gpu") or None,
            high_mem=bool(params.get("high_mem", False)),
            auto_create=bool(params.get("auto_create", True)),
            timeout_sec=float(params.get("timeout_sec", 120.0)),
            env=params.get("env") or None,
            save_images=False,
        )

    if action == "exec_file":
        return svc.exec_file(
            local_path=str(params["local_path"]),
            account=params.get("account") or None,
            session_name=params.get("session_name") or None,
            gpu=params.get("gpu") or None,
            high_mem=bool(params.get("high_mem", False)),
            auto_create=bool(params.get("auto_create", True)),
            timeout_sec=float(params.get("timeout_sec", 180.0)),
            env=params.get("env") or None,
            save_images=False,
        )

    if action == "login_start":
        return svc.auth_manager.start_login(
            account_hint=params.get("account_hint") or None,
            label=params.get("label") or None,
            open_browser=bool(params.get("open_browser", True)),
        )

    if action == "login_finish":
        return svc.auth_manager.finish_login(
            flow_id=str(params["flow_id"]),
            code=str(params["code"]),
            account=params.get("account") or None,
            label=params.get("label") or None,
        )

    if action == "remove_account":
        acc_name = str(params.get("account") or "").strip()
        if not acc_name:
            raise ValueError("remove_account requires account")
        if hasattr(svc.auth_manager, "remove_account"):
            res = svc.auth_manager.remove_account(acc_name)
            return res if isinstance(res, dict) else {"ok": True, "removed": acc_name}
        if hasattr(svc, "remove_account"):
            res = svc.remove_account(acc_name)
            return res if isinstance(res, dict) else {"ok": True, "removed": acc_name}
        raise RuntimeError("当前 colab-bridge 版本不支持 remove_account")

    if action == "prepare_drive_cache":
        import time as _time
        import urllib.error as _uerr
        import urllib.parse as _uparse
        import urllib.request as _ureq

        def _http_json(url: str, token: str, *, qp: str = "", method: str = "GET", payload: Any = None, timeout: float = 20.0):
            hdrs = {"Authorization": f"Bearer {token}"}
            if qp:
                hdrs["X-Goog-User-Project"] = qp
            data_b = None
            if payload is not None:
                data_b = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                hdrs["Content-Type"] = "application/json; charset=UTF-8"
            req = _ureq.Request(url, data=data_b, headers=hdrs, method=method)
            try:
                with _ureq.urlopen(req, timeout=timeout) as resp:
                    raw = resp.read().decode("utf-8", errors="replace")
                    return resp.status, (json.loads(raw) if raw else {})
            except _uerr.HTTPError as he:
                raw = he.read().decode("utf-8", errors="replace")
                try:
                    return he.code, json.loads(raw)
                except Exception:
                    return he.code, {"error": raw[:300]}

        def _resolve_qp(aname: str, token: str, preferred_pid: str, auto_enable: bool):
            pid = (preferred_pid or "").strip()
            if not pid:
                st_p, d_p = _http_json("https://cloudresourcemanager.googleapis.com/v1/projects", token)
                if st_p != 200:
                    return "", f"列出 GCP 项目失败 (HTTP {st_p})", None
                projs = [p.get("projectId") for p in (d_p.get("projects") or []) if p.get("lifecycleState") == "ACTIVE" and p.get("projectId")]
                if not projs:
                    return "", "该账号暂无 ACTIVE GCP 项目", {
                        "code": "CREATE_GCP_PROJECT",
                        "account": aname,
                        "project_id": "",
                        "url": "https://console.cloud.google.com/projectcreate",
                        "button_label": f"打开浏览器为 {aname} 创建免费 GCP 项目",
                        "message": f"账号 {aname} 尚未创建 GCP 项目，请点击按钮在浏览器新建免费项目后点「我已完成，重新检测」。",
                    }
                pid = str(projs[0])
            svc_url = f"https://serviceusage.googleapis.com/v1/projects/{_uparse.quote(pid)}/services/drive.googleapis.com"
            st_s, d_s = _http_json(svc_url, token)
            if st_s != 200:
                return "", f"检查 drive.googleapis.com 状态失败 (HTTP {st_s})", None
            if d_s.get("state") == "ENABLED":
                return pid, "", None
            if not auto_enable:
                return "", f"项目 {pid} 尚未启用 drive.googleapis.com", {
                    "code": "ENABLE_DRIVE_API",
                    "account": aname,
                    "project_id": pid,
                    "url": "https://console.developers.google.com/terms/universal",
                    "enable_url": f"https://console.cloud.google.com/apis/library/drive.googleapis.com?project={_uparse.quote(pid)}",
                    "button_label": f"打开浏览器同意条款（{aname}）",
                    "message": f"账号 {aname}（项目 {pid}）尚未启用 Google Drive API；请先点下方按钮尝试自动启用，或在浏览器用该账号同意条款/手动启用。",
                }
            st_en, d_en = _http_json(f"{svc_url}:enable", token, method="POST", payload={})
            if st_en not in (200, 201, 202):
                err_txt = json.dumps(d_en, ensure_ascii=False)
                if "UREQ_TOS_NOT_ACCEPTED" in err_txt or "terms/universal" in err_txt:
                    return "", f"项目 {pid} 需先同意 Google Cloud 服务条款", {
                        "code": "ACCEPT_GCP_TOS",
                        "account": aname,
                        "project_id": pid,
                        "url": "https://console.developers.google.com/terms/universal",
                        "enable_url": f"https://console.cloud.google.com/apis/library/drive.googleapis.com?project={_uparse.quote(pid)}",
                        "button_label": f"打开浏览器同意条款（{aname}）",
                        "message": f"账号 {aname}（项目 {pid}）需先在浏览器用该账号点一次「同意条款」，完成后点右侧「我已点完，立即启用」。",
                    }
                return "", f"自动启用 drive.googleapis.com 失败 (HTTP {st_en})", {
                    "code": "ENABLE_DRIVE_API",
                    "account": aname,
                    "project_id": pid,
                    "url": f"https://console.cloud.google.com/apis/library/drive.googleapis.com?project={_uparse.quote(pid)}",
                    "button_label": f"打开浏览器手动启用 Drive API（{aname}）",
                    "message": f"账号 {aname}（项目 {pid}）自动启用 Drive API 返回 HTTP {st_en}，请点按钮在浏览器手工启用。",
                }
            op_name = d_en.get("name")
            if op_name and not d_en.get("done"):
                deadline = _time.monotonic() + 30.0
                while _time.monotonic() < deadline:
                    st_o, d_o = _http_json(f"https://serviceusage.googleapis.com/v1/{op_name}", token)
                    if st_o == 200 and d_o.get("done"):
                        break
                    _time.sleep(1.5)
            _time.sleep(1.5)
            return pid, "", None

        def _ensure_folder(token: str, qp: str, name: str, parent_id: str = "") -> str:
            esc = name.replace("\\", "\\\\").replace("'", "\\'")
            clauses = [f"name = '{esc}'", "mimeType = 'application/vnd.google-apps.folder'", "trashed = false"]
            if parent_id:
                clauses.append(f"'{parent_id}' in parents")
            q = _uparse.quote(" and ".join(clauses))
            st_l, d_l = _http_json(
                f"https://www.googleapis.com/drive/v3/files?q={q}&fields=files(id,name)&pageSize=5",
                token, qp=qp,
            )
            if st_l == 200:
                files = d_l.get("files") or []
                if files and files[0].get("id"):
                    return str(files[0]["id"])
            meta: Dict[str, Any] = {"name": name, "mimeType": "application/vnd.google-apps.folder"}
            if parent_id:
                meta["parents"] = [parent_id]
            st_c, d_c = _http_json(
                "https://www.googleapis.com/drive/v3/files?fields=id,name",
                token, qp=qp, method="POST", payload=meta,
            )
            if st_c not in (200, 201) or not d_c.get("id"):
                raise RuntimeError(f"创建 Drive 目录 {name} 失败 (HTTP {st_c}): {str(d_c)[:200]}")
            return str(d_c["id"])

        req_acc = str(params.get("account") or "auto").strip()
        pref_acc = str(params.get("preferred_account") or "auto").strip()
        cached_qp = params.get("cached_quota_projects") if isinstance(params.get("cached_quota_projects"), dict) else {}
        include_token = bool(params.get("include_token", True))
        auto_enable = bool(params.get("auto_enable", True))
        root_name = str(params.get("root_folder") or "ColabMiniMaxH3_Cache").strip() or "ColabMiniMaxH3_Cache"

        all_accts = svc.repo.list_accounts()
        if req_acc and req_acc.lower() != "auto":
            cand_accts = [a for a in all_accts if a.account == req_acc]
        else:
            # Prefer configured preferred_account first, then cached quota projects, then free, then pro
            cand_accts = sorted(
                all_accts,
                key=lambda a: (
                    0 if (pref_acc and a.account == pref_acc) else 1,
                    0 if cached_qp.get(a.account) else 1,
                    0 if a.effective_tier == "free" else 1,
                ),
            )

        quota_updates: Dict[str, str] = {}
        reasons: List[str] = []
        action_by_acc: Dict[str, Dict[str, Any]] = {}
        # When auto + auto_enable, try preferred account with auto_enable first, else check already-enabled pass then auto_enable pass
        passes = [False, True] if (req_acc.lower() == "auto" and auto_enable) else [auto_enable]
        for allow_en in passes:
            for acc_rec in cand_accts:
                aname = acc_rec.account
                allow_en_acc = True if (auto_enable and pref_acc and aname == pref_acc) else allow_en
                try:
                    creds = svc.auth_manager.get_credentials(aname)
                    tok = str(creds.token or "")
                    if not tok:
                        reasons.append(f"{aname}: 缺少有效令牌")
                        continue
                    pref_pid = str(cached_qp.get(aname) or "")
                    pid = ""
                    if pref_pid:
                        st_fast, d_fast = _http_json(
                            "https://www.googleapis.com/drive/v3/about?fields=user(emailAddress),storageQuota(limit,usage)",
                            tok, qp=pref_pid,
                        )
                        if st_fast == 200:
                            pid = pref_pid
                            about_d = d_fast
                        else:
                            pid, err_r, act_info = _resolve_qp(aname, tok, pref_pid, allow_en_acc)
                            if act_info:
                                action_by_acc[aname] = act_info
                            if not pid:
                                reasons.append(f"{aname}: {err_r}")
                                continue
                            st_fast, about_d = _http_json(
                                "https://www.googleapis.com/drive/v3/about?fields=user(emailAddress),storageQuota(limit,usage)",
                                tok, qp=pid,
                            )
                            if st_fast != 200:
                                reasons.append(f"{aname}: Drive 访问失败 (HTTP {st_fast})")
                                continue
                    else:
                        pid, err_r, act_info = _resolve_qp(aname, tok, "", allow_en_acc)
                        if act_info:
                            action_by_acc[aname] = act_info
                        if not pid:
                            reasons.append(f"{aname}: {err_r}")
                            continue
                        st_fast, about_d = _http_json(
                            "https://www.googleapis.com/drive/v3/about?fields=user(emailAddress),storageQuota(limit,usage)",
                            tok, qp=pid,
                        )
                        if st_fast != 200:
                            reasons.append(f"{aname}: Drive 访问失败 (HTTP {st_fast})")
                            continue

                    sq = about_d.get("storageQuota") or {}
                    lim_gb = int(sq.get("limit", 0)) / (1024 ** 3) if sq.get("limit") else 0.0
                    use_gb = int(sq.get("usage", 0)) / (1024 ** 3) if sq.get("usage") else 0.0
                    free_gb = max(0.0, lim_gb - use_gb) if lim_gb > 0 else 0.0
                    if lim_gb > 0 and free_gb < 5.0:
                        reasons.append(f"{aname}: Drive 剩余空间不足 ({free_gb:.1f} GB < 5 GB，已保护防爆 Gmail)")
                        continue
                    is_full_cache = (lim_gb == 0.0) or (free_gb >= 60.0)
                    storage_tier = "full_cache" if is_full_cache else "checkpoint_only"

                    quota_updates[aname] = pid
                    root_fid = _ensure_folder(tok, pid, root_name)
                    ckpts_fid = _ensure_folder(tok, pid, "ckpts", parent_id=root_fid) if is_full_cache else ""
                    jobs_fid = _ensure_folder(tok, pid, "jobs", parent_id=root_fid)
                    out_res: Dict[str, Any] = {
                        "ok": True,
                        "enabled": True,
                        "account": aname,
                        "email": str((about_d.get("user") or {}).get("emailAddress") or ""),
                        "quota_project_id": pid,
                        "root_folder_id": root_fid,
                        "ckpts_folder_id": ckpts_fid,
                        "jobs_folder_id": jobs_fid,
                        "storage_total_gb": round(lim_gb, 1),
                        "storage_free_gb": round(free_gb, 1),
                        "storage_tier": storage_tier,
                        "allow_ckpt_cache": is_full_cache,
                        "allow_job_checkpoints": True,
                        "quota_map_updates": quota_updates,
                    }
                    if req_acc.lower() == "auto" and not is_full_cache and not allow_en:
                        if "_fallback_ckpt_only" not in action_by_acc:
                            if include_token:
                                out_res["access_token"] = tok
                            action_by_acc["_fallback_ckpt_only"] = out_res
                        continue
                    if req_acc.lower() == "auto" and pref_acc and aname != pref_acc and pref_acc in action_by_acc:
                        out_res["preferred_action"] = action_by_acc[pref_acc]
                    if include_token:
                        out_res["access_token"] = tok
                    return out_res
                except Exception as exc:
                    reasons.append(f"{aname}: {exc}")
                    continue

        if "_fallback_ckpt_only" in action_by_acc:
            fb_res = dict(action_by_acc["_fallback_ckpt_only"])
            if pref_acc and fb_res.get("account") != pref_acc and pref_acc in action_by_acc:
                fb_res["preferred_action"] = action_by_acc[pref_acc]
            return fb_res

        first_action = action_by_acc.get(req_acc) or action_by_acc.get(pref_acc) or (next(iter(action_by_acc.values()), None))
        fail_res: Dict[str, Any] = {
            "ok": True,
            "enabled": False,
            "reason": "；".join(reasons[:4]) or "未找到可用的 Google Drive 缓存账号",
            "quota_map_updates": quota_updates,
        }
        if first_action:
            fail_res["action_required"] = first_action
        return fail_res

    if action == "download_drive_job_file":
        import urllib.error as _uerr
        import urllib.parse as _uparse
        import urllib.request as _ureq

        aname = str(params.get("account") or "").strip()
        qp = str(params.get("quota_project_id") or "").strip()
        jobs_fid = str(params.get("jobs_folder_id") or "").strip()
        job_id_s = str(params.get("job_id") or "").strip()
        filename = str(params.get("filename") or "").strip()
        local_dest = Path(str(params["local_path"])).resolve()
        if not aname or not jobs_fid or not job_id_s or not filename:
            return {"ok": True, "found": False}

        creds = svc.auth_manager.get_credentials(aname)
        tok = str(creds.token or "")
        hdrs = {"Authorization": f"Bearer {tok}"}
        if qp:
            hdrs["X-Goog-User-Project"] = qp

        def _find_child(name_s: str, parent_s: str, folder_only: bool = False):
            esc = name_s.replace("\\", "\\\\").replace("'", "\\'")
            clauses = [f"name = '{esc}'", f"'{parent_s}' in parents", "trashed = false"]
            if folder_only:
                clauses.append("mimeType = 'application/vnd.google-apps.folder'")
            q = _uparse.quote(" and ".join(clauses))
            req = _ureq.Request(
                f"https://www.googleapis.com/drive/v3/files?q={q}&fields=files(id,name,size)&pageSize=5",
                headers=hdrs,
            )
            with _ureq.urlopen(req, timeout=25.0) as resp:
                files = json.loads(resp.read().decode("utf-8", errors="replace")).get("files") or []
                return files[0] if files else None

        job_folder = _find_child(job_id_s, jobs_fid, folder_only=True)
        if not job_folder or not job_folder.get("id"):
            return {"ok": True, "found": False}
        target_file = _find_child(filename, str(job_folder["id"]), folder_only=False)
        if not target_file or not target_file.get("id"):
            return {"ok": True, "found": False}

        fid = str(target_file["id"])
        total_sz = int(target_file.get("size") or 0)
        local_dest.parent.mkdir(parents=True, exist_ok=True)
        part_p = local_dest.with_name(f".{local_dest.name}.drv.part")
        cur_off = part_p.stat().st_size if part_p.is_file() else 0
        if total_sz > 0 and cur_off > total_sz:
            part_p.unlink()
            cur_off = 0

        chunk_sz = 4 * 1024 * 1024
        dl_url = f"https://www.googleapis.com/drive/v3/files/{_uparse.quote(fid)}?alt=media"
        mode = "ab" if cur_off > 0 else "wb"
        with open(part_p, mode) as fh:
            if total_sz <= 0:
                req = _ureq.Request(dl_url, headers=hdrs)
                with _ureq.urlopen(req, timeout=180.0) as resp:
                    while True:
                        blk = resp.read(256 * 1024)
                        if not blk:
                            break
                        fh.write(blk)
            else:
                while cur_off < total_sz:
                    end_b = min(total_sz - 1, cur_off + chunk_sz - 1)
                    r_hdrs = {**hdrs, "Range": f"bytes={cur_off}-{end_b}"}
                    req = _ureq.Request(dl_url, headers=r_hdrs)
                    with _ureq.urlopen(req, timeout=120.0) as resp:
                        part = resp.read()
                    if not part:
                        break
                    fh.write(part)
                    fh.flush()
                    cur_off += len(part)
        if total_sz > 0 and part_p.stat().st_size != total_sz:
            return {"ok": False, "found": True, "error": "partial_download_incomplete"}
        _atomic_replace_with_retry(part_p, local_dest)
        return {"ok": True, "found": True, "file_id": fid, "size": local_dest.stat().st_size}

    if action == "upload_drive_job_file":
        import hashlib as _hl
        import urllib.error as _uerr
        import urllib.parse as _uparse
        import urllib.request as _ureq

        aname = str(params.get("account") or "").strip()
        qp = str(params.get("quota_project_id") or "").strip()
        jobs_fid = str(params.get("jobs_folder_id") or "").strip()
        job_id_s = str(params.get("job_id") or "").strip()
        filename = str(params.get("filename") or "").strip()
        local_src = Path(str(params.get("local_path") or "")).resolve()
        if not aname or not jobs_fid or not job_id_s or not filename or not local_src.is_file():
            return {"ok": False, "uploaded": False, "error": "invalid_params"}

        creds = svc.auth_manager.get_credentials(aname)
        tok = str(creds.token or "")
        hdrs = {"Authorization": f"Bearer {tok}"}
        if qp:
            hdrs["X-Goog-User-Project"] = qp

        def _req_json_up(url: str, method: str = "GET", payload: Optional[Dict[str, Any]] = None) -> Tuple[int, Dict[str, Any]]:
            h = dict(hdrs)
            raw_b = None
            if payload is not None:
                raw_b = json.dumps(payload).encode("utf-8")
                h["Content-Type"] = "application/json"
            req = _ureq.Request(url, data=raw_b, headers=h, method=method)
            try:
                with _ureq.urlopen(req, timeout=30.0) as resp:
                    txt = resp.read().decode("utf-8", errors="replace")
                    return resp.status, (json.loads(txt) if txt.strip() else {})
            except _uerr.HTTPError as he:
                txt = he.read().decode("utf-8", errors="replace")
                try:
                    return he.code, json.loads(txt)
                except Exception:
                    return he.code, {"raw": txt[:200]}

        esc_j = job_id_s.replace("\\", "\\\\").replace("'", "\\'")
        q_j = _uparse.quote(f"name = '{esc_j}' and '{jobs_fid}' in parents and mimeType = 'application/vnd.google-apps.folder' and trashed = false")
        st_j, d_j = _req_json_up(f"https://www.googleapis.com/drive/v3/files?q={q_j}&fields=files(id)&pageSize=1")
        j_files = d_j.get("files") or [] if st_j == 200 else []
        if j_files and j_files[0].get("id"):
            job_fid = str(j_files[0]["id"])
        else:
            st_c, d_c = _req_json_up(
                "https://www.googleapis.com/drive/v3/files?fields=id",
                method="POST",
                payload={"name": job_id_s, "mimeType": "application/vnd.google-apps.folder", "parents": [jobs_fid]},
            )
            if st_c not in (200, 201) or not d_c.get("id"):
                return {"ok": False, "uploaded": False, "error": f"create_job_folder_http_{st_c}"}
            job_fid = str(d_c["id"])

        total_sz = local_src.stat().st_size
        h_md5 = _hl.md5()
        with open(local_src, "rb") as fh:
            for blk in iter(lambda: fh.read(1024 * 1024), b""):
                h_md5.update(blk)
        local_md5 = h_md5.hexdigest()

        esc_f = filename.replace("\\", "\\\\").replace("'", "\\'")
        q_f = _uparse.quote(f"name = '{esc_f}' and '{job_fid}' in parents and trashed = false")
        st_f, d_f = _req_json_up(f"https://www.googleapis.com/drive/v3/files?q={q_f}&fields=files(id,size,md5Checksum)&pageSize=1")
        existing_fid = ""
        if st_f == 200 and (d_f.get("files") or []):
            f0 = d_f["files"][0]
            existing_fid = str(f0.get("id") or "")
            if int(f0.get("size") or -1) == total_sz and str(f0.get("md5Checksum") or "").lower() == local_md5:
                return {"ok": True, "uploaded": False, "skipped": True, "file_id": existing_fid, "size": total_sz}

        init_hdrs = {
            **hdrs,
            "Content-Type": "application/json; charset=UTF-8",
            "X-Upload-Content-Type": "application/octet-stream",
            "X-Upload-Content-Length": str(total_sz),
        }
        if existing_fid:
            init_url = f"https://www.googleapis.com/upload/drive/v3/files/{_uparse.quote(existing_fid)}?uploadType=resumable&fields=id,size"
            init_method = "PATCH"
            init_meta = {"name": filename}
        else:
            init_url = "https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable&fields=id,size"
            init_method = "POST"
            init_meta = {"name": filename, "parents": [job_fid]}

        req_i = _ureq.Request(init_url, data=json.dumps(init_meta).encode("utf-8"), headers=init_hdrs, method=init_method)
        with _ureq.urlopen(req_i, timeout=30.0) as resp_i:
            sess_url = resp_i.headers.get("Location") or ""
        if not sess_url:
            return {"ok": False, "uploaded": False, "error": "missing_resumable_location"}

        chunk_sz = 8 * 1024 * 1024
        uploaded_fid = existing_fid
        with open(local_src, "rb") as fh:
            if total_sz == 0:
                req_p = _ureq.Request(sess_url, data=b"", headers={"Content-Length": "0"}, method="PUT")
                with _ureq.urlopen(req_p, timeout=60.0) as resp_p:
                    body = json.loads(resp_p.read().decode("utf-8", errors="replace") or "{}")
                    uploaded_fid = str(body.get("id") or uploaded_fid)
            else:
                offset = 0
                while offset < total_sz:
                    chunk = fh.read(chunk_sz)
                    if not chunk:
                        break
                    end_b = offset + len(chunk) - 1
                    p_hdrs = {
                        "Content-Length": str(len(chunk)),
                        "Content-Range": f"bytes {offset}-{end_b}/{total_sz}",
                    }
                    req_p = _ureq.Request(sess_url, data=chunk, headers=p_hdrs, method="PUT")
                    try:
                        with _ureq.urlopen(req_p, timeout=180.0) as resp_p:
                            txt = resp_p.read().decode("utf-8", errors="replace")
                            if txt.strip():
                                body = json.loads(txt)
                                uploaded_fid = str(body.get("id") or uploaded_fid)
                    except _uerr.HTTPError as he:
                        if he.code != 308:
                            raise
                    offset += len(chunk)
        return {"ok": True, "uploaded": True, "skipped": False, "file_id": uploaded_fid, "size": total_sz}

    if action == "probe_account_eligibility":
        from pydantic import BaseModel, ConfigDict

        class _RawCcu(BaseModel):
            model_config = ConfigDict(extra="allow")

        acct_name = str(params.get("account") or "").strip()
        gpu_want = str(params.get("gpu") or "T4").strip().upper() or "T4"
        if not acct_name:
            raise ValueError("probe_account_eligibility requires account")
        cli = svc._client_factory(acct_name)
        raw_obj = cli._issue_request(f"{cli.colab_domain}/tun/m/ccu-info", schema=_RawCcu)
        raw_d = raw_obj.model_dump() if hasattr(raw_obj, "model_dump") else {}
        elig_gpus = [str(g).upper() for g in (raw_d.get("eligibleGpus") or [])]
        inelig_gpus = [str(g).upper() for g in (raw_d.get("ineligibleGpus") or [])]
        assign_cnt = int(raw_d.get("assignmentsCount") or 0)
        bal = float(raw_d.get("currentBalance") or 0.0)
        return {
            "ok": True,
            "account": acct_name,
            "gpu": gpu_want,
            "eligible_gpus": elig_gpus,
            "ineligible_gpus": inelig_gpus,
            "gpu_eligible": (gpu_want in elig_gpus) if (elig_gpus or inelig_gpus) else True,
            "assignments_count": assign_cnt,
            "ccu_balance": bal,
        }

    raise ValueError(f"Unsupported bridge RPC action: {action!r}")


def _dispatch(action: str, params: Dict[str, Any]) -> Any:
    bridge_home = _setup_sys_path()
    svc = _build_local_service(bridge_home)
    return _dispatch_with_service(svc, action, params)


def _serve_forever() -> int:
    """Persistent NDJSON RPC loop keeping ColabService & imports warm across calls."""
    proto_fd = os.dup(1)
    proto_out = os.fdopen(proto_fd, "w", encoding="utf-8", buffering=1)
    # Isolate protocol stream from any stray third-party library print()
    sys.stdout = sys.stderr

    svc: Any = None

    def _get_service() -> Any:
        nonlocal svc
        if svc is None:
            bridge_home = _setup_sys_path()
            svc = _build_local_service(bridge_home)
        return svc

    try:
        for raw_bytes in sys.stdin.buffer:
            line = raw_bytes.decode("utf-8-sig", errors="replace").strip()
            if not line:
                continue
            req_id: Any = None
            try:
                req = json.loads(line)
                req_id = req.get("id")
                action = str(req.get("action") or "").strip()
                params = req.get("params") if isinstance(req.get("params"), dict) else {}
                if action == "__shutdown__":
                    proto_out.write(json.dumps({"id": req_id, "ok": True, "data": {"shutdown": True}}, ensure_ascii=False) + "\n")
                    proto_out.flush()
                    return 0
                if action == "__ping__":
                    data: Any = {"ok": True, "pid": os.getpid()}
                else:
                    data = _dispatch_with_service(_get_service(), action, params)
                resp = {"id": req_id, "ok": True, "data": data}
            except Exception as exc:
                code = getattr(exc, "code", type(exc).__name__)
                details = getattr(exc, "details", None)
                resp = {"id": req_id, "ok": False, "error": str(exc), "code": str(code)}
                if details is not None:
                    resp["details"] = details
            proto_out.write(json.dumps(resp, ensure_ascii=False) + "\n")
            proto_out.flush()
        return 0
    finally:
        try:
            proto_out.close()
        except Exception:
            pass


def main() -> int:
    if "--serve" in sys.argv[1:]:
        return _serve_forever()
    raw = sys.stdin.buffer.read().decode("utf-8-sig").strip()
    if not raw:
        sys.stdout.write(json.dumps({"ok": False, "error": "Empty RPC request", "code": "EMPTY_REQUEST"}))
        return 1
    try:
        req = json.loads(raw)
        action = str(req.get("action") or "").strip()
        params = req.get("params") if isinstance(req.get("params"), dict) else {}
        data = _dispatch(action, params)
        sys.stdout.write(json.dumps({"ok": True, "data": data}, ensure_ascii=False))
        return 0
    except Exception as exc:
        code = getattr(exc, "code", type(exc).__name__)
        details = getattr(exc, "details", None)
        payload = {"ok": False, "error": str(exc), "code": str(code)}
        if details is not None:
            payload["details"] = details
        sys.stdout.write(json.dumps(payload, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
