"""Drive resumable cache & multi-account failover tests (split from test_gui_app.py)."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi.testclient import TestClient
from PIL import Image

TOOL_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = TOOL_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from bridge_adapter import BridgeAdapterError, ColabBridgeAdapter  # noqa: E402
from job_manager import H3JobManager, safe_read_json, validate_mode_and_accounts  # noqa: E402
from main import create_app  # noqa: E402
from remote_worker import (
    PRESET_MAP,
    _DriveRestHelper,
    _consume_drive_auth,
    _drive_restore_ckpts,
    _drive_upload_ckpts,
    _parse_stage_pct,
    _summarize_ckpt_download,
    guard_prompt_text,
    resolve_hardware_profile,
)
from video_media import (
    CREATE_NO_WINDOW,
    convert_audio_to_wav32k,
    extract_last_frame,
    extract_preview_frames,
    find_ffmpeg_binaries,
    merge_acts_seamless,
    probe_media,
    slice_audio_wav,
)
from test_gui_app import FakeAdapter, _make_sample_mp4, _make_sample_png_bytes, _make_sample_wav  # noqa: E402


class TestDriveResumable(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._media_tmp = tempfile.TemporaryDirectory()
        cls.sample_mp4 = Path(cls._media_tmp.name) / "sample.mp4"
        cls.sample_mp4_2 = Path(cls._media_tmp.name) / "sample2.mp4"
        cls.sample_wav = Path(cls._media_tmp.name) / "bgm.wav"
        _make_sample_mp4(cls.sample_mp4, color="navy", duration_sec=2.5)
        _make_sample_mp4(cls.sample_mp4_2, color="green", duration_sec=2.5)
        _make_sample_wav(cls.sample_wav, duration_sec=4.0)
        cls.sample_mp4_bytes = cls.sample_mp4.read_bytes()

    @classmethod
    def tearDownClass(cls) -> None:
        cls._media_tmp.cleanup()

    def _wait_until(self, pred, timeout: float = 15.0) -> Any:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            val = pred()
            if val:
                return val
            time.sleep(0.05)
        raise AssertionError("Timed out waiting for async job state")

    def test_drive_cache_upload_range_restore_and_hf_update_detection(self) -> None:
        import hashlib
        import re as _re
        import urllib.parse
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        store: Dict[str, Dict[str, Any]] = {}
        sessions: Dict[str, Dict[str, Any]] = {}
        hf_etags: Dict[str, str] = {"fl2va": "etag-v1", "ref2va": "etag-ref-v1"}
        seen_quota_headers: List[str] = []
        range_requests = [0]
        patch_updates = [0]
        seq = [0]
        srv_lock = threading.Lock()

        class _MockDriveAndHfHandler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def _check_drive_hdrs(self) -> bool:
                qp = self.headers.get("X-Goog-User-Project", "")
                if qp:
                    seen_quota_headers.append(qp)
                return self.headers.get("Authorization") == "Bearer tok-secret-123" and qp == "qp-demo-1"

            def do_HEAD(self) -> None:
                if self.path.startswith("/hf/"):
                    key = "fl2va" if "FL2VA" in self.path else "ref2va"
                    self.send_response(200)
                    self.send_header("X-Linked-Etag", f'"{hf_etags[key]}"')
                    self.end_headers()
                    return
                self.send_response(404)
                self.end_headers()

            def do_GET(self) -> None:
                if not self._check_drive_hdrs():
                    self.send_response(403)
                    self.end_headers()
                    return
                parsed = urllib.parse.urlparse(self.path)
                qs = urllib.parse.parse_qs(parsed.query)
                if parsed.path == "/drive/v3/files":
                    q = (qs.get("q") or [""])[0]
                    m_name = _re.search(r"name = '([^']+)'", q)
                    m_par = _re.search(r"'([^']+)' in parents", q)
                    want_name = m_name.group(1) if m_name else ""
                    want_par = m_par.group(1) if m_par else ""
                    with srv_lock:
                        hits = [
                            {"id": fid, "name": rec["name"], "size": str(len(rec["data"])), "md5Checksum": rec["md5"]}
                            for fid, rec in store.items()
                            if (not want_name or rec["name"] == want_name) and (not want_par or rec["parent"] == want_par)
                        ]
                    body = json.dumps({"files": hits}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                    return

                m_f = _re.match(r"^/drive/v3/files/([^/]+)$", parsed.path)
                if m_f and (qs.get("alt") or [""])[0] == "media":
                    fid = m_f.group(1)
                    with srv_lock:
                        rec = store.get(fid)
                    if not rec:
                        self.send_response(404)
                        self.end_headers()
                        return
                    data = rec["data"]
                    rng = self.headers.get("Range")
                    if rng and rng.startswith("bytes="):
                        range_requests[0] += 1
                        s_s, e_s = rng[6:].split("-", 1)
                        s_i, e_i = int(s_s), int(e_s)
                        part = data[s_i : e_i + 1]
                        self.send_response(206)
                        self.send_header("Content-Length", str(len(part)))
                        self.end_headers()
                        self.wfile.write(part)
                        return
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return

                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:
                if not self._check_drive_hdrs():
                    self.send_response(403)
                    self.end_headers()
                    return
                n = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(n) if n > 0 else b"{}"
                meta = json.loads(raw.decode("utf-8"))
                with srv_lock:
                    seq[0] += 1
                    sid = f"sess-{seq[0]}"
                    fid = f"fid-{seq[0]}"
                    sessions[sid] = {
                        "fid": fid,
                        "name": meta.get("name", ""),
                        "parent": (meta.get("parents") or ["root"])[0],
                        "buf": bytearray(),
                        "total": int(self.headers.get("X-Upload-Content-Length") or 0),
                    }
                self.send_response(200)
                self.send_header("Location", f"http://127.0.0.1:{self.server.server_port}/upload_session/{sid}")
                self.end_headers()

            def do_PATCH(self) -> None:
                if not self._check_drive_hdrs():
                    self.send_response(403)
                    self.end_headers()
                    return
                parsed = urllib.parse.urlparse(self.path)
                qs = urllib.parse.parse_qs(parsed.query)
                m_f = _re.match(r"^/upload/drive/v3/files/([^/]+)$", parsed.path)
                if not m_f:
                    self.send_response(404)
                    self.end_headers()
                    return
                fid = m_f.group(1)
                n = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(n) if n > 0 else b""
                if (qs.get("uploadType") or [""])[0] == "media":
                    with srv_lock:
                        rec = store[fid]
                        rec["data"] = raw
                        rec["md5"] = hashlib.md5(raw).hexdigest()
                    body = json.dumps({"id": fid, "name": rec["name"], "size": str(len(raw)), "md5Checksum": rec["md5"]}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                    return

                patch_updates[0] += 1
                with srv_lock:
                    seq[0] += 1
                    sid = f"sess-{seq[0]}"
                    rec = store[fid]
                    sessions[sid] = {
                        "fid": fid,
                        "name": rec["name"],
                        "parent": rec["parent"],
                        "buf": bytearray(),
                        "total": int(self.headers.get("X-Upload-Content-Length") or 0),
                    }
                self.send_response(200)
                self.send_header("Location", f"http://127.0.0.1:{self.server.server_port}/upload_session/{sid}")
                self.end_headers()

            def do_PUT(self) -> None:
                if not self._check_drive_hdrs():
                    self.send_response(403)
                    self.end_headers()
                    return
                sid = self.path.rsplit("/", 1)[-1]
                n = int(self.headers.get("Content-Length") or 0)
                chunk = self.rfile.read(n) if n > 0 else b""
                with srv_lock:
                    sess = sessions[sid]
                    sess["buf"].extend(chunk)
                    done = len(sess["buf"]) >= sess["total"]
                    if done:
                        data = bytes(sess["buf"])
                        md5_hex = hashlib.md5(data).hexdigest()
                        store[sess["fid"]] = {
                            "name": sess["name"],
                            "parent": sess["parent"],
                            "data": data,
                            "md5": md5_hex,
                        }
                        body = json.dumps({"id": sess["fid"], "name": sess["name"], "size": str(len(data)), "md5Checksum": md5_hex}).encode("utf-8")
                if done:
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(308)
                    self.end_headers()

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockDriveAndHfHandler)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            port = srv.server_port
            base_api = f"http://127.0.0.1:{port}/drive/v3"
            base_up = f"http://127.0.0.1:{port}/upload/drive/v3"
            auth_ctx = {
                "access_token": "tok-secret-123",
                "quota_project_id": "qp-demo-1",
                "root_folder_id": "root-folder",
                "ckpts_folder_id": "ckpts-folder",
                "drive_api_base": base_api,
                "drive_upload_base": base_up,
            }
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                # Ephemeral auth consume deletes file immediately
                ephem = root / ".drive_auth.json"
                ephem.write_text(json.dumps(auth_ctx), encoding="utf-8")
                loaded = _consume_drive_auth(ephem)
                self.assertIsNotNone(loaded)
                self.assertFalse(ephem.exists())

                ckpts1 = root / "ckpts1"
                (ckpts1 / "P-H3-Qwen3").mkdir(parents=True, exist_ok=True)
                fl_bytes = b"FL2VA-V1-" * 5000  # 45 KB > min_large_bytes
                ref_bytes = b"REF2VA-V1" * 5000
                (ckpts1 / "MiniMax-H3-FL2VA-HyperFlow-Flash-14B_int8_convrot.safetensors").write_bytes(fl_bytes)
                (ckpts1 / "MiniMax-H3-Ref2VA-HyperFlow-Flash-14B_int8_convrot.safetensors").write_bytes(ref_bytes)
                (ckpts1 / "P-H3-Qwen3" / "config.json").write_text('{"ok": true}', encoding="utf-8")
                dl_meta = ckpts1 / ".cache" / "huggingface" / "download"
                dl_meta.mkdir(parents=True, exist_ok=True)
                (dl_meta / "MiniMax-H3-FL2VA-HyperFlow-Flash-14B_int8_convrot.safetensors.metadata").write_text("commit1\netag-v1\n", encoding="utf-8")
                (dl_meta / "MiniMax-H3-Ref2VA-HyperFlow-Flash-14B_int8_convrot.safetensors.metadata").write_text("commit1\netag-ref-v1\n", encoding="utf-8")

                # Step A: Initial upload
                up1 = _drive_upload_ckpts(auth_ctx, ckpts1, min_large_bytes=16384, chunk_size=16384)
                self.assertTrue(up1["ok"])
                self.assertEqual(len(up1["uploaded"]), 2)
                self.assertTrue(all(q == "qp-demo-1" for q in seen_quota_headers))

                # Inject mock local HF URLs into stored manifest for deterministic update test
                for rec in store.values():
                    if rec["name"] == "manifest.json":
                        mf = json.loads(rec["data"].decode("utf-8"))
                        mf["files"]["MiniMax-H3-FL2VA-HyperFlow-Flash-14B_int8_convrot.safetensors"]["hf_url"] = f"http://127.0.0.1:{port}/hf/FL2VA"
                        mf["files"]["MiniMax-H3-Ref2VA-HyperFlow-Flash-14B_int8_convrot.safetensors"]["hf_url"] = f"http://127.0.0.1:{port}/hf/Ref2VA"
                        rec["data"] = json.dumps(mf).encode("utf-8")
                        orig_fl_fid = mf["files"]["MiniMax-H3-FL2VA-HyperFlow-Flash-14B_int8_convrot.safetensors"]["file_id"]

                # Step B: Second upload is idempotent (0 uploads)
                up2 = _drive_upload_ckpts(auth_ctx, ckpts1, min_large_bytes=16384, chunk_size=16384)
                self.assertEqual(up2["uploaded"], [])
                self.assertEqual(up2["skipped"], 2)

                # Step C: Selective restore for FL2VA skips Ref2VA & uses HTTP 206 parallel Range
                ckpts2 = root / "ckpts2"
                res_fl = _drive_restore_ckpts(
                    auth_ctx,
                    ckpts2,
                    task={"model_type": "minimax_h3_fl2va_hyperflow", "minimax_h3_video_vae_type": "int8_convrot", "guidance_phases": 1},
                    check_updates=True,
                )
                self.assertEqual(res_fl["restored"], ["MiniMax-H3-FL2VA-HyperFlow-Flash-14B_int8_convrot.safetensors"])
                self.assertEqual((ckpts2 / "MiniMax-H3-FL2VA-HyperFlow-Flash-14B_int8_convrot.safetensors").read_bytes(), fl_bytes)
                self.assertFalse((ckpts2 / "MiniMax-H3-Ref2VA-HyperFlow-Flash-14B_int8_convrot.safetensors").exists())
                self.assertEqual((ckpts2 / "P-H3-Qwen3" / "config.json").read_text(encoding="utf-8"), '{"ok": true}')

                # Step D: Upstream HF ETag changes -> skips stale Drive cache & PATCHes existing file_id on re-upload
                hf_etags["fl2va"] = "etag-v2-updated"
                ckpts3 = root / "ckpts3"
                res_upd = _drive_restore_ckpts(
                    auth_ctx,
                    ckpts3,
                    task={"model_type": "minimax_h3_fl2va_hyperflow", "minimax_h3_video_vae_type": "int8_convrot", "guidance_phases": 1},
                    check_updates=True,
                )
                self.assertEqual(res_upd["restored"], [])
                self.assertIn("MiniMax-H3-FL2VA-HyperFlow-Flash-14B_int8_convrot.safetensors", res_upd["skipped_updated"])

                # Simulate Wan2GP downloading new v2 weights, then Drive cache PATCHes existing file_id
                fl_v2 = b"FL2VA-V2!" * 5200
                (ckpts1 / "MiniMax-H3-FL2VA-HyperFlow-Flash-14B_int8_convrot.safetensors").write_bytes(fl_v2)
                (dl_meta / "MiniMax-H3-FL2VA-HyperFlow-Flash-14B_int8_convrot.safetensors.metadata").write_text("commit2\netag-v2-updated\n", encoding="utf-8")
                up3 = _drive_upload_ckpts(auth_ctx, ckpts1, min_large_bytes=16384, chunk_size=16384)
                self.assertEqual(up3["uploaded"], ["MiniMax-H3-FL2VA-HyperFlow-Flash-14B_int8_convrot.safetensors"])
                self.assertEqual(patch_updates[0], 1)
                self.assertEqual(store[orig_fl_fid]["data"], fl_v2)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_job_manager_drive_cache_integration_and_token_secrecy(self) -> None:
        secret_tok = "ya29.NEVER_LEAK_THIS_TOKEN"

        class _DriveCacheAdapter(FakeAdapter):
            def __init__(self, mp4_bytes: bytes) -> None:
                super().__init__(sample_mp4_bytes=mp4_bytes)
                self.drive_prep_calls = 0
                self.sync_upload_calls = 0
                self.launch_had_drive_auth = False

            def prepare_drive_cache(self, *, account="auto", preferred_account="drive_main", cached_quota_projects=None, include_token=True, auto_enable=True, root_folder="ColabMiniMaxH3_Cache"):
                self.drive_prep_calls += 1
                out = {
                    "ok": True,
                    "enabled": True,
                    "account": "free1@gmail.com",
                    "quota_project_id": "qp-free1",
                    "root_folder_id": "rf-1",
                    "ckpts_folder_id": "cf-1",
                    "storage_free_gb": 5119.0,
                    "quota_map_updates": {"free1@gmail.com": "qp-free1"},
                }
                if include_token:
                    out["access_token"] = secret_tok
                return out

            def exec_code(self, *, account: str, session_name: str, code: str, gpu=None, high_mem=False, auto_create=True, timeout_sec=180.0):
                if "--drive-auth" in code and "--spec" in code:
                    self.launch_had_drive_auth = True
                if "--sync-drive-upload" in code:
                    self.sync_upload_calls += 1
                    return {"stdout": json.dumps({"ok": True, "uploaded": ["a.safetensors"], "skipped": 1, "bytes_uploaded": 1024**3, "avg_mbps": 180.0})}
                return super().exec_code(
                    account=account, session_name=session_name, code=code,
                    gpu=gpu, high_mem=high_mem, auto_create=auto_create, timeout_sec=timeout_sec,
                )

        with tempfile.TemporaryDirectory() as td:
            adapter = _DriveCacheAdapter(self.sample_mp4_bytes)
            app = create_app(
                config_override={"jobs_dir": str(Path(td) / "jobs"), "heartbeat_interval_sec": 0.05},
                adapter_override=adapter,
            )
            try:
                with TestClient(app) as client:
                    ds = client.get("/api/drive/status").json()
                    self.assertTrue(ds["enabled"])
                    self.assertNotIn("access_token", ds)
                    # open-url strictly rejects non-Google-Console URLs
                    bad_u = client.post("/api/system/open-url", json={"url": "https://evil.example.com"})
                    self.assertEqual(bad_u.status_code, 403)

                    r = client.post(
                        "/api/jobs",
                        data={
                            "mode": "free",
                            "accounts_json": json.dumps(["free1@gmail.com"]),
                            "account_tiers_json": json.dumps({"free1@gmail.com": "free"}),
                            "gpu": "T4",
                            "duration_sec": "5",
                            "preset_key": "speed",
                            "audition_preset": "speed",
                            "drive_cache": "true",
                            "drive_cache_account": "auto",
                            "drive_check_updates": "true",
                            "scene_lock": "动漫少女舞台",
                            "acts_json": json.dumps(["热身"]),
                        },
                    )
                    self.assertEqual(r.status_code, 200)
                    jid = r.json()["job"]["job_id"]
                    self._wait_until(lambda: app.state.job_mgr.get_job(jid)["state"] == "awaiting_anchor")
                    self.assertTrue(adapter.launch_had_drive_auth)
                    self.assertEqual(adapter.sync_upload_calls, 1)
                    # Verify access_token NEVER leaked into job.json or logs
                    raw_job_txt = (Path(td) / "jobs" / jid / "job.json").read_text(encoding="utf-8")
                    self.assertNotIn(secret_tok, raw_job_txt)
                    client.post(f"/api/jobs/{jid}/cancel")
            finally:
                app.state.job_mgr.shutdown()

    def test_drive_true_resumable_upload_download_and_l2_job_resume(self) -> None:
        import hashlib
        import re as _re
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        payload_data = bytes((i % 251) for i in range(48 * 1024))  # 48 KB = 3 x 16 KB chunks
        sessions: Dict[str, Dict[str, Any]] = {}
        store: Dict[str, bytes] = {"dl-fid-1": payload_data}
        upload_put_ranges: List[str] = []
        download_ranges: List[str] = []
        injected_drop = [False]
        srv_lock = threading.Lock()

        class _ResumeHandler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length") or 0)
                if n > 0:
                    self.rfile.read(n)
                total = int(self.headers.get("X-Upload-Content-Length") or 0)
                with srv_lock:
                    sessions["s1"] = {"buf": bytearray(), "total": total}
                self.send_response(200)
                self.send_header("Location", f"http://127.0.0.1:{self.server.server_port}/up/s1")
                self.end_headers()

            def do_PUT(self) -> None:
                cr = self.headers.get("Content-Range") or ""
                upload_put_ranges.append(cr)
                n = int(self.headers.get("Content-Length") or 0)
                chunk = self.rfile.read(n) if n > 0 else b""
                with srv_lock:
                    sess = sessions["s1"]
                    if cr.startswith("bytes */"):
                        have = len(sess["buf"])
                        self.send_response(308)
                        if have > 0:
                            self.send_header("Range", f"bytes=0-{have - 1}")
                        self.end_headers()
                        return
                    m = _re.match(r"bytes (\d+)-(\d+)/(\d+)", cr)
                    assert m is not None
                    s_b, e_b, tot = int(m.group(1)), int(m.group(2)), int(m.group(3))
                    # Simulate a transient 503 drop on the 2nd chunk once
                    if s_b == 16384 and not injected_drop[0]:
                        injected_drop[0] = True
                        self.send_response(503)
                        self.end_headers()
                        return
                    assert s_b == len(sess["buf"]), f"Expected offset {len(sess['buf'])}, got {s_b}"
                    sess["buf"].extend(chunk)
                    done = len(sess["buf"]) >= tot
                    if done:
                        data = bytes(sess["buf"])
                        store["up-fid-1"] = data
                        body = json.dumps({"id": "up-fid-1", "name": "weights.bin", "size": str(len(data)), "md5Checksum": hashlib.md5(data).hexdigest()}).encode("utf-8")
                if done:
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(308)
                    self.send_header("Range", f"bytes=0-{len(sess['buf']) - 1}")
                    self.end_headers()

            def do_GET(self) -> None:
                rng = self.headers.get("Range") or ""
                download_ranges.append(rng)
                m = _re.match(r"bytes=(\d+)-(\d+)", rng)
                assert m is not None
                s_b, e_b = int(m.group(1)), int(m.group(2))
                part = store["dl-fid-1"][s_b : e_b + 1]
                self.send_response(206)
                self.send_header("Content-Length", str(len(part)))
                self.end_headers()
                self.wfile.write(part)

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _ResumeHandler)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            port = srv.server_port
            helper = _DriveRestHelper({
                "access_token": "tok-resume",
                "quota_project_id": "qp-1",
                "root_folder_id": "rf",
                "ckpts_folder_id": "cf",
                "drive_api_base": f"http://127.0.0.1:{port}/drive/v3",
                "drive_upload_base": f"http://127.0.0.1:{port}/upload/drive/v3",
            })
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                src = root / "weights.bin"
                src.write_bytes(payload_data)
                rstate = root / ".drive_upload_resume.json"

                # 1. Resumable upload recovers from 503 on chunk 2 via PUT bytes */total without re-sending chunk 0
                up_info = helper.upload_file_resumable(src, "weights.bin", parent_id="cf", chunk_size=16384, resume_state_path=rstate)
                self.assertEqual(up_info["id"], "up-fid-1")
                self.assertEqual(store["up-fid-1"], payload_data)
                self.assertTrue(any(r.startswith("bytes */") for r in upload_put_ranges))
                self.assertEqual(sum(1 for r in upload_put_ranges if r.startswith("bytes 0-16383/")), 1)

                # 2. Resumable parallel download skips chunk 0 already recorded in .drv.part.json
                dst = root / "restored.bin"
                part_p = root / ".restored.bin.drv.part"
                meta_p = root / ".restored.bin.drv.part.json"
                part_buf = bytearray(len(payload_data))
                part_buf[0:16384] = payload_data[0:16384]
                part_p.write_bytes(bytes(part_buf))
                meta_p.write_text(
                    json.dumps({"file_id": "dl-fid-1", "size": len(payload_data), "chunk_size": 16384, "done_chunks": [0]}),
                    encoding="utf-8",
                )
                helper.download_file_parallel("dl-fid-1", dst, len(payload_data), chunk_size=16384, max_workers=2)
                self.assertEqual(dst.read_bytes(), payload_data)
                self.assertFalse(meta_p.exists())
                self.assertNotIn("bytes=0-16383", download_ranges)
                self.assertIn("bytes=16384-32767", download_ranges)
                self.assertIn("bytes=32768-49151", download_ranges)
        finally:
            srv.shutdown()
            srv.server_close()

        # 3. L2 Google Drive job checkpoint rescue (Colab download_file drops) + Act 1 resume from Drive
        class _L2DriveResumeAdapter(FakeAdapter):
            def __init__(self, mp4_bytes: bytes) -> None:
                super().__init__(sample_mp4_bytes=mp4_bytes)
                self.fail_colab_audition_dl = True
                self.remote_steps_launched: List[str] = []
                self.drive_rescues: List[str] = []

            def prepare_drive_cache(self, *, account="auto", preferred_account="drive_main", cached_quota_projects=None, include_token=True, auto_enable=True, root_folder="ColabMiniMaxH3_Cache"):
                out = {
                    "ok": True,
                    "enabled": True,
                    "account": "free1@gmail.com",
                    "quota_project_id": "qp-1",
                    "root_folder_id": "rf",
                    "ckpts_folder_id": "cf",
                    "jobs_folder_id": "jf",
                    "quota_map_updates": {"free1@gmail.com": "qp-1"},
                }
                if include_token:
                    out["access_token"] = "tok-l2"
                return out

            def download_file(self, *, account: str, session_name: str, remote_path: str, local_path: str):
                if self.fail_colab_audition_dl and "audition/output.mp4" in remote_path:
                    raise BridgeAdapterError("Connection was lost.", code="CONNECTION_LOST")
                return super().download_file(account=account, session_name=session_name, remote_path=remote_path, local_path=local_path)

            def download_drive_job_file(self, *, account: str, quota_project_id: str, jobs_folder_id: str, job_id: str, filename: str, local_path: str):
                if filename in {"audition.mp4", "act_01.mp4"}:
                    self.drive_rescues.append(filename)
                    p = Path(local_path)
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(self.sample_mp4_bytes)
                    return {"ok": True, "found": True, "file_id": f"drv-{filename}", "size": len(self.sample_mp4_bytes)}
                return {"ok": True, "found": False}

            def exec_code(self, *, account: str, session_name: str, code: str, gpu=None, high_mem=False, auto_create=True, timeout_sec=180.0):
                if "remote_worker.py" in code and "--spec" in code:
                    for tag in ("audition", "act_01", "act_02"):
                        if f"/{tag}/spec.json" in code:
                            self.remote_steps_launched.append(tag)
                if "--sync-drive-upload" in code:
                    return {"stdout": json.dumps({"ok": True, "uploaded": [], "skipped": 2, "bytes_uploaded": 0, "avg_mbps": 0.0})}
                return super().exec_code(
                    account=account, session_name=session_name, code=code,
                    gpu=gpu, high_mem=high_mem, auto_create=auto_create, timeout_sec=timeout_sec,
                )

        with tempfile.TemporaryDirectory() as td:
            adapter = _L2DriveResumeAdapter(self.sample_mp4_bytes)
            app = create_app(
                config_override={"jobs_dir": str(Path(td) / "jobs"), "heartbeat_interval_sec": 0.05},
                adapter_override=adapter,
            )
            try:
                with TestClient(app) as client:
                    r = client.post(
                        "/api/jobs",
                        data={
                            "mode": "free",
                            "accounts_json": json.dumps(["free1@gmail.com"]),
                            "account_tiers_json": json.dumps({"free1@gmail.com": "free"}),
                            "gpu": "T4",
                            "duration_sec": "30",
                            "preset_key": "speed",
                            "audition_preset": "speed",
                            "drive_cache": "true",
                            "scene_lock": "动漫少女舞台",
                            "acts_json": json.dumps(["热身", "转身"]),
                        },
                    )
                    self.assertEqual(r.status_code, 200)
                    jid = r.json()["job"]["job_id"]
                    # Audition Colab download fails -> automatically rescued from Drive!
                    self._wait_until(lambda: app.state.job_mgr.get_job(jid)["state"] == "awaiting_anchor")
                    self.assertIn("audition.mp4", adapter.drive_rescues)

                    # Continue to 30s (2 acts) -> act_01 rescued from Drive (not rendered on Colab), only act_02 rendered!
                    c_r = client.post(f"/api/jobs/{jid}/continue", json={"anchor_choice": "cand_2"})
                    self.assertEqual(c_r.status_code, 200)
                    self._wait_until(lambda: app.state.job_mgr.get_job(jid)["state"] == "completed")
                    self.assertIn("act_01.mp4", adapter.drive_rescues)
                    self.assertNotIn("act_01", adapter.remote_steps_launched)
                    self.assertIn("act_02", adapter.remote_steps_launched)
            finally:
                app.state.job_mgr.shutdown()

    def test_four_account_failover_fast_winner_resume_and_micro_720p(self) -> None:
        from datetime import datetime, timedelta, timezone

        future_cd = (datetime.now(timezone.utc) + timedelta(minutes=15)).isoformat()

        class _FourAccountRaceAdapter(FakeAdapter):
            def __init__(self, mp4_bytes: bytes) -> None:
                super().__init__(
                    sample_mp4_bytes=mp4_bytes,
                    accounts=[
                        {"account": "free_cooled", "tier": "free", "cooldowns": {"T4": future_cd}},
                        {"account": "free_hung", "tier": "free", "cooldowns": {}},
                        {"account": "free_fast", "tier": "free", "cooldowns": {}},
                        {"account": "free_backup", "tier": "free", "cooldowns": {}},
                    ],
                )
                self.hung_release = threading.Event()
                self.winner_accts: List[str] = []

            def exec_code(self, *, account: str, session_name: str, code: str, gpu=None, high_mem=False, auto_create=True, timeout_sec=180.0):
                if auto_create and account == "free_hung":
                    # Simulate a timed-out Colab assign call; serial loop immediately falls over to free_fast and demotes free_hung
                    self.hung_release.wait(timeout=0.08)
                    raise BridgeAdapterError("Read timed out.", code="RPC_TIMEOUT")
                if auto_create and account == "free_fast":
                    self.winner_accts.append(account)
                return super().exec_code(
                    account=account, session_name=session_name, code=code,
                    gpu=gpu, high_mem=high_mem, auto_create=auto_create, timeout_sec=timeout_sec,
                )

        with tempfile.TemporaryDirectory() as td:
            adapter = _FourAccountRaceAdapter(self.sample_mp4_bytes)
            app = create_app(
                config_override={"jobs_dir": str(Path(td) / "jobs"), "heartbeat_interval_sec": 0.05},
                adapter_override=adapter,
            )
            app.state.job_mgr.t4_stagger_sec = 0.0
            try:
                with TestClient(app) as client:
                    # 1. Cooled warm account NEVER jumps ahead of un-cooled accounts
                    ordered = app.state.job_mgr._ordered_accounts({
                        "accounts": ["free_cooled", "free_hung", "free_fast", "free_backup"],
                        "active_runtime": {"account": "free_cooled", "session_name": "dead-sess"},
                    })
                    self.assertEqual(ordered[-1], "free_cooled")
                    self.assertEqual(ordered[0], "free_hung")

                    # 2. Free T4 + 720p (15s) automatically slices into 3 x 5s micro-acts (124f) & fast winner doesn't wait for hung sibling
                    t0 = time.monotonic()
                    r = client.post(
                        "/api/jobs",
                        data={
                            "mode": "free",
                            "accounts_json": json.dumps(["free_hung", "free_fast", "free_backup", "free_cooled"]),
                            "account_tiers_json": json.dumps({
                                "free_hung": "free", "free_fast": "free", "free_backup": "free", "free_cooled": "free",
                            }),
                            "gpu": "T4",
                            "duration_sec": "15",
                            "preset_key": "quality",
                            "audition_preset": "balanced",
                            "drive_cache": "false",
                            "scene_lock": "动漫少女舞台",
                            "acts_json": json.dumps(["动作1"]),
                        },
                    )
                    self.assertEqual(r.status_code, 200)
                    job = r.json()["job"]
                    jid = job["job_id"]
                    self.assertEqual(job["num_acts"], 3)
                    self.assertEqual(job["frames_per_act"], 124)
                    self.assertTrue(job["micro_720p_sliced"])

                    self._wait_until(lambda: app.state.job_mgr.get_job(jid)["state"] == "awaiting_anchor", timeout=2.5)
                    elapsed = time.monotonic() - t0
                    self.assertLess(elapsed, 2.5, "Fast winner must not stall waiting on hung sibling thread")
                    self.assertIn("free_fast", adapter.winner_accts)

                    # 3. Partial-overlap multi-account conflict check while another job has no settled active_runtime
                    with app.state.job_mgr._lock:
                        app.state.job_mgr._jobs[jid]["state"] = "waiting_gpu"
                        app.state.job_mgr._jobs[jid]["active_runtime"] = None
                    c_hits = app.state.job_mgr.find_account_conflicts(["free_fast", "other_free"], check_remote=False)
                    self.assertEqual(len(c_hits), 1)
                    self.assertEqual(c_hits[0]["account"], "free_fast")

                    # 4. Legacy failed 60s 720p job resume inherits Drive cache, clears stale runtime/preview/pct, upgrades to 12 micro-acts
                    client.post(f"/api/jobs/{jid}/cancel")
                    legacy_dir = Path(td) / "jobs" / "20261202_legacy_60s"
                    (legacy_dir / "input").mkdir(parents=True, exist_ok=True)
                    anc_p = legacy_dir / "input" / "anchor_ref.png"
                    anc_p.write_bytes(_make_sample_png_bytes())
                    legacy_job = {
                        "job_id": "20261202_legacy_60s",
                        "title": "legacy_60s",
                        "created_at": "2026-12-02 14:28:11",
                        "updated_at": "2026-12-02 16:10:57",
                        "phase": "production",
                        "state": "failed",
                        "progress_pct": 41.5,
                        "status_text": "中断",
                        "mode": "free",
                        "accounts": ["free_cooled"],
                        "account_tiers": {"free_cooled": "free"},
                        "gpu": "T4",
                        "high_mem": False,
                        "duration_sec": 60,
                        "num_acts": 4,
                        "frames_per_act": 360,
                        "preset_key": "quality",
                        "preset_label": PRESET_MAP["quality"]["label"],
                        "scene_lock": "动漫少女舞台",
                        "acts_prompt": ["动作1", "动作2", "动作3", "动作4"],
                        "soundscape": "ambient",
                        "seed": 2028,
                        "anchor_ref_path": str(anc_p),
                        "anchor_choice": "cand_2",
                        "audition": {"video_url": "", "mp4_path": "", "frames": []},
                        "acts": [{"act_index": i, "status": "running" if i == 1 else "pending", "account": "", "duration_sec": 0.0, "mp4_path": "", "previews": [], "message": ""} for i in range(1, 5)],
                        "final_output": {"filename": "", "path": "", "url": "", "duration_sec": 0.0, "bytes": 0},
                        "active_runtime": {"account": "free_cooled", "session_name": "dead-404", "mode": "free"},
                        "live_preview_url": "/api/jobs/20261202_legacy_60s/files/live/live_preview.jpg?t=1",
                        "live_preview_at": "16:07:32",
                        "remote_preview_path": "/content/old/live_preview.jpg",
                        "logs": [],
                        "error": "404",
                    }
                    with app.state.job_mgr._lock:
                        app.state.job_mgr._jobs["20261202_legacy_60s"] = legacy_job
                        app.state.job_mgr._save_job_locked(legacy_job)

                    res_r = client.post(
                        "/api/jobs/20261202_legacy_60s/resume",
                        json={
                            "accounts": ["free_fast", "free_backup", "free_cooled"],
                            "account_tiers": {"free_fast": "free", "free_backup": "free", "free_cooled": "free"},
                            "drive_cache": True,
                            "drive_cache_account": "drive_main",
                            "drive_check_updates": True,
                        },
                    )
                    self.assertEqual(res_r.status_code, 200)
                    rj = res_r.json()["job"]
                    self.assertTrue(rj["drive_cache"])
                    self.assertEqual(rj["drive_cache_account"], "drive_main")
                    self.assertEqual(rj["num_acts"], 12)
                    self.assertEqual(rj["frames_per_act"], 124)
                    self.assertIsNone(rj["active_runtime"])
                    self.assertEqual(rj["live_preview_url"], "")
                    self.assertEqual(rj["progress_pct"], 25.0)
                    client.post("/api/jobs/20261202_legacy_60s/cancel")
            finally:
                adapter.hung_release.set()
                app.state.job_mgr.shutdown()

    def test_drive_account_persistence_across_restart_and_job_resume(self) -> None:
        class _StickyDriveAdapter(FakeAdapter):
            def __init__(self, mp4_bytes: bytes) -> None:
                super().__init__(sample_mp4_bytes=mp4_bytes)
                self.prep_calls: List[Tuple[str, str]] = []
                self.download_calls: List[Tuple[str, str]] = []

            def prepare_drive_cache(
                self,
                *,
                account: str = "auto",
                preferred_account: str = "drive_main",
                cached_quota_projects=None,
                include_token: bool = True,
                auto_enable: bool = True,
                root_folder: str = "ColabMiniMaxH3_Cache",
            ) -> Dict[str, Any]:
                self.prep_calls.append((account, preferred_account))
                chosen = preferred_account if account == "auto" else account
                out = {
                    "ok": True,
                    "enabled": True,
                    "account": chosen,
                    "quota_project_id": f"qp-{chosen}",
                    "root_folder_id": f"rf-{chosen}",
                    "ckpts_folder_id": f"cf-{chosen}",
                    "jobs_folder_id": f"jf-{chosen}",
                    "storage_free_gb": 5096.9,
                    "quota_map_updates": {chosen: f"qp-{chosen}"},
                }
                if include_token:
                    out["access_token"] = f"tok-{chosen}"
                return out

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
                self.download_calls.append((account, filename))
                # Pretend only "drive_main" actually has the backed-up act_01.mp4
                if account == "drive_main" and filename == "act_01.mp4":
                    Path(local_path).parent.mkdir(parents=True, exist_ok=True)
                    Path(local_path).write_bytes(self.sample_mp4_bytes)
                    return {"ok": True, "found": True, "bytes": len(self.sample_mp4_bytes)}
                return {"ok": True, "found": False}

        with tempfile.TemporaryDirectory() as td:
            cfg_file = Path(td) / "config.json"
            jobs_dir = Path(td) / "jobs"
            cfg_file.write_text(
                json.dumps(
                    {
                        "jobs_dir": str(jobs_dir),
                        "heartbeat_interval_sec": 0.05,
                        "drive_cache_enabled": True,
                        "drive_cache_account": "auto",
                        "drive_cache_preferred": "drive_main",
                        "drive_check_updates": True,
                    }
                ),
                encoding="utf-8",
            )

            # Session 1: user selects explicit Drive account "free_alt", toggles check_updates=False, then safely exits
            adapter1 = _StickyDriveAdapter(self.sample_mp4_bytes)
            app1 = create_app(adapter_override=adapter1, config_file=cfg_file)
            try:
                with TestClient(app1) as c1:
                    r_pref = c1.post(
                        "/api/drive/preferences",
                        json={
                            "drive_cache_enabled": True,
                            "drive_cache_account": "free_alt",
                            "drive_check_updates": False,
                        },
                    )
                    self.assertEqual(r_pref.status_code, 200)
                    self.assertEqual(r_pref.json()["drive_preferences"]["drive_cache_account"], "free_alt")
                    self.assertFalse(r_pref.json()["drive_preferences"]["drive_check_updates"])
            finally:
                app1.state.job_mgr.shutdown()

            # Session 2 (after safe exit + restart): preferences MUST be restored from config.json
            adapter2 = _StickyDriveAdapter(self.sample_mp4_bytes)
            app2 = create_app(adapter_override=adapter2, config_file=cfg_file)
            try:
                with TestClient(app2) as c2:
                    pr = c2.get("/api/presets").json()
                    dp = pr.get("drive_preferences") or {}
                    self.assertEqual(dp.get("drive_cache_account"), "free_alt")
                    self.assertEqual(dp.get("drive_cache_preferred"), "free_alt")
                    self.assertFalse(dp.get("drive_check_updates"))

                    # Switch back to drive_main and run a job so job.json locks drive_cache_resolved_account
                    r_job = c2.post(
                        "/api/jobs",
                        data={
                            "mode": "free",
                            "accounts_json": json.dumps(["free1@gmail.com"]),
                            "account_tiers_json": json.dumps({"free1@gmail.com": "free"}),
                            "gpu": "T4",
                            "duration_sec": "15",
                            "preset_key": "speed",
                            "audition_preset": "speed",
                            "drive_cache": "true",
                            "drive_cache_account": "drive_main",
                            "drive_check_updates": "true",
                            "scene_lock": "动漫少女舞台",
                            "acts_json": json.dumps(["热身"]),
                        },
                    )
                    self.assertEqual(r_job.status_code, 200)
                    jid = r_job.json()["job"]["job_id"]
                    self._wait_until(lambda: app2.state.job_mgr.get_job(jid)["state"] == "awaiting_anchor")
                    job_after = app2.state.job_mgr.get_job(jid)
                    self.assertEqual(job_after.get("drive_cache_resolved_account"), "drive_main")
                    c2.post(f"/api/jobs/{jid}/cancel")
            finally:
                app2.state.job_mgr.shutdown()

            # Session 3 (another restart): job created with drive_main must remember drive_main even if UI sends "auto",
            # and L2 Drive resume must fallback to drive_cache_resolved_account ("drive_main") if user switched UI to another Drive.
            adapter3 = _StickyDriveAdapter(self.sample_mp4_bytes)
            app3 = create_app(adapter_override=adapter3, config_file=cfg_file)
            try:
                with TestClient(app3) as c3:
                    pr3 = c3.get("/api/presets").json()
                    self.assertEqual(pr3["drive_preferences"]["drive_cache_account"], "drive_main")

                    # Verify L2 fallback to previously resolved account ("drive_main") even when UI asks "free_alt"
                    out_mp4 = jobs_dir / jid / "acts" / "act_01.mp4"
                    ok_dl = app3.state.job_mgr._try_resume_clip_from_drive(
                        job_id=jid,
                        step_tag="act_01",
                        local_out_mp4=out_mp4,
                        cache_account="free_alt",
                        fallback_accounts=["drive_main"],
                    )
                    self.assertTrue(ok_dl)
                    self.assertEqual(
                        [a for a, _ in adapter3.download_calls],
                        ["free_alt", "drive_main"],
                    )

                    # Verify resume_job with "auto" keeps the job's previously resolved "drive_main" instead of drifting
                    r_res = c3.post(
                        f"/api/jobs/{jid}/resume",
                        json={
                            "accounts": ["free1@gmail.com"],
                            "account_tiers": {"free1@gmail.com": "free"},
                            "drive_cache": True,
                            "drive_cache_account": "auto",
                        },
                    )
                    self.assertEqual(r_res.status_code, 200)
                    self.assertEqual(r_res.json()["job"]["drive_cache_account"], "drive_main")
                    c3.post(f"/api/jobs/{jid}/cancel")
            finally:
                app3.state.job_mgr.shutdown()

    def test_free_t4_720p_6plus2_and_hd_upscale_preset(self) -> None:
        from remote_worker import _run_realesrgan_2x_postpass, build_wan2gp_task

        # Exactly 5 presets with crisp naming and expected properties (including Free T4 director_cut)
        self.assertEqual(list(PRESET_MAP.keys()), ["speed", "balanced", "director_cut", "quality_480p", "quality"])
        self.assertTrue(PRESET_MAP["quality_480p"].get("post_upscale_2x"))
        self.assertEqual(PRESET_MAP["quality_480p"]["steps"], 8)
        self.assertEqual(PRESET_MAP["quality_480p"]["guidance_phases"], 1)

        # Free T4 720p uses 6+2 steps (avoiding 60m recycle), Pro keeps full 6+3 steps
        t_free = build_wan2gp_task(
            scene_lock="舞台少女",
            action_text="微笑热身",
            preset_key="quality",
            num_frames=124,
            seed=42,
            compute_mode="free",
        )
        self.assertEqual(t_free["resolution"], "1280x720")
        self.assertEqual(t_free["guidance_phases"], 2)
        self.assertEqual(t_free["num_inference_steps"], 6)
        self.assertEqual(t_free["num_inference_steps2"], 2)

        t_pro = build_wan2gp_task(
            scene_lock="舞台少女",
            action_text="微笑热身",
            preset_key="quality",
            num_frames=124,
            seed=42,
            compute_mode="pro",
        )
        self.assertEqual(t_pro["num_inference_steps2"], 3)

        # Real FFmpeg 2x postpass test with lightweight frame doubler (verifies 2x width/height, audio preserved, zero Windows file locks)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mp4_p = root / "clip.mp4"
            stat_p = root / "status.json"
            mp4_p.write_bytes(self.sample_mp4_bytes)
            before_info = probe_media(mp4_p)
            self.assertTrue(before_info["ok"])

            def _mock_2x(rgb_bytes: bytes, w: int, h: int) -> bytes:
                # Nearest-neighbor 2x pure-Python RGB24 doubler (no GPU required for unit test)
                row_bytes = w * 3
                out = bytearray(w * 2 * h * 2 * 3)
                dst_row = w * 2 * 3
                for y in range(h):
                    src_off = y * row_bytes
                    line = bytearray(dst_row)
                    for x in range(w):
                        px = rgb_bytes[src_off + x * 3 : src_off + x * 3 + 3]
                        o = x * 6
                        line[o : o + 3] = px
                        line[o + 3 : o + 6] = px
                    d0 = (y * 2) * dst_row
                    out[d0 : d0 + dst_row] = line
                    out[d0 + dst_row : d0 + 2 * dst_row] = line
                return bytes(out)

            ok = _run_realesrgan_2x_postpass(
                mp4_p,
                stat_p,
                time.time(),
                frame_upscaler=_mock_2x,
            )
            self.assertTrue(ok)
            after_info = probe_media(mp4_p)
            self.assertTrue(after_info["ok"])
            self.assertEqual(after_info["width"], before_info["width"] * 2)
            self.assertEqual(after_info["height"], before_info["height"] * 2)
            self.assertGreater(after_info["duration"], 1.0)

            # Fallback safety: if upscaler raises, original MP4 must remain intact & unlocked
            orig_bytes = mp4_p.read_bytes()
            ok_fail = _run_realesrgan_2x_postpass(
                mp4_p,
                stat_p,
                time.time(),
                frame_upscaler=lambda b, w, h: (_ for _ in ()).throw(RuntimeError("boom")),
            )
            self.assertFalse(ok_fail)
            self.assertEqual(mp4_p.read_bytes(), orig_bytes)
            mp4_p.unlink()  # Windows handle release assertion

    def test_global_active_job_conflict_guard_on_create_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            adapter = FakeAdapter(sample_mp4_bytes=self.sample_mp4_bytes)
            app = create_app(
                config_override={"jobs_dir": str(Path(td) / "jobs"), "heartbeat_interval_sec": 0.05},
                adapter_override=adapter,
            )
            try:
                with TestClient(app) as client:
                    # Start Job 1 on free1@gmail.com
                    r1 = client.post(
                        "/api/jobs",
                        data={
                            "mode": "free",
                            "accounts_json": json.dumps(["free1@gmail.com"]),
                            "account_tiers_json": json.dumps({"free1@gmail.com": "free"}),
                            "gpu": "T4",
                            "duration_sec": "5",
                            "preset_key": "speed",
                            "audition_preset": "speed",
                            "scene_lock": "动漫少女舞台",
                            "acts_json": json.dumps(["热身"]),
                        },
                    )
                    self.assertEqual(r1.status_code, 200)
                    jid1 = r1.json()["job"]["job_id"]
                    self._wait_until(lambda: app.state.job_mgr.get_job(jid1)["state"] == "awaiting_anchor")

                    # Attempt Job 2 on a DIFFERENT account (free2@gmail.com) without confirmation -> MUST 409 global conflict!
                    form2 = {
                        "mode": "free",
                        "accounts_json": json.dumps(["free2@gmail.com"]),
                        "account_tiers_json": json.dumps({"free2@gmail.com": "free"}),
                        "gpu": "T4",
                        "duration_sec": "5",
                        "preset_key": "speed",
                        "audition_preset": "speed",
                        "scene_lock": "科幻飞船",
                        "acts_json": json.dumps(["起飞"]),
                    }
                    r2 = client.post("/api/jobs", data=form2)
                    self.assertEqual(r2.status_code, 409)
                    b2 = r2.json()
                    self.assertEqual(b2["code"], "ACCOUNT_BUSY")
                    self.assertFalse(b2.get("has_account_overlap", True))
                    self.assertEqual(b2["conflicts"][0]["kind"], "global_active_job")

                    # Confirm with allow_parallel=true (disjoint accounts) -> succeeds without cancelling jid1
                    r2_par = client.post("/api/jobs", data={**form2, "allow_parallel": "true"})
                    self.assertEqual(r2_par.status_code, 200)
                    jid2 = r2_par.json()["job"]["job_id"]
                    self._wait_until(lambda: app.state.job_mgr.get_job(jid2)["state"] == "awaiting_anchor")
                    self.assertEqual(app.state.job_mgr.get_job(jid1)["state"], "awaiting_anchor")

                    # Stop jid2 and try resuming jid2 while jid1 is still active -> MUST 409 unless force_interrupt/allow_parallel
                    client.post(f"/api/jobs/{jid2}/cancel")
                    r_res_block = client.post(
                        f"/api/jobs/{jid2}/resume",
                        json={
                            "accounts": ["free2@gmail.com"],
                            "account_tiers": {"free2@gmail.com": "free"},
                        },
                    )
                    self.assertEqual(r_res_block.status_code, 409)
                    self.assertEqual(r_res_block.json()["code"], "ACCOUNT_BUSY")

                    # Confirm resume with force_interrupt=true -> cleanly interrupts jid1 and resumes jid2
                    r_res_force = client.post(
                        f"/api/jobs/{jid2}/resume",
                        json={
                            "accounts": ["free2@gmail.com"],
                            "account_tiers": {"free2@gmail.com": "free"},
                            "force_interrupt": True,
                        },
                    )
                    self.assertEqual(r_res_force.status_code, 200)
                    self.assertEqual(app.state.job_mgr.get_job(jid1)["state"], "cancelled")
                    client.post(f"/api/jobs/{jid2}/cancel")
            finally:
                app.state.job_mgr.shutdown()

    def test_query_first_eligibility_drive_tiering_and_pro_guards(self) -> None:
        from remote_worker import _classify_drive_storage_tier

        # 1. Drive 3-tier classification: >=60GB full_cache, 5..60GB checkpoint_only (protects 15GB Gmail), <5GB insufficient
        t_big = _classify_drive_storage_tier(5096.9, 5120.0)
        self.assertEqual(t_big["storage_tier"], "full_cache")
        self.assertTrue(t_big["allow_ckpt_cache"])
        self.assertTrue(t_big["enabled"])

        t_free15 = _classify_drive_storage_tier(13.8, 15.0)
        self.assertEqual(t_free15["storage_tier"], "checkpoint_only")
        self.assertFalse(t_free15["allow_ckpt_cache"])
        self.assertTrue(t_free15["allow_job_checkpoints"])
        self.assertTrue(t_free15["enabled"])

        t_tiny = _classify_drive_storage_tier(3.2, 5.0)
        self.assertEqual(t_tiny["storage_tier"], "insufficient_space")
        self.assertFalse(t_tiny["enabled"])

        # 2. Query-first eligibility + strict serial assign (never fires /assign at ineligible account; max_in_flight == 1)
        class _QueryFirstAdapter(FakeAdapter):
            def __init__(self, mp4_bytes: bytes) -> None:
                super().__init__(
                    sample_mp4_bytes=mp4_bytes,
                    accounts=[
                        {"account": "free_throttled", "tier": "free", "cooldowns": {}},
                        {"account": "free_ready", "tier": "free", "cooldowns": {}},
                        {"account": "pro_one", "tier": "pro", "ccu_balance": 100.0, "cooldowns": {}},
                        {"account": "pro_two", "tier": "pro", "ccu_balance": 100.0, "cooldowns": {}},
                    ],
                )
                self.probe_calls: List[str] = []
                self.assign_accts: List[str] = []
                self.in_flight = 0
                self.max_in_flight = 0
                self.pro_timeout_once = True
                self.pro_adopted = 0

            def probe_account_eligibility(self, account: str, gpu: str = "T4") -> Dict[str, Any]:
                self.probe_calls.append(f"{account}:{gpu}")
                if account == "free_throttled":
                    return {
                        "ok": True, "account": account,
                        "eligible_gpus": [], "ineligible_gpus": ["T4"],
                        "gpu_eligible": False, "assignments_count": 0, "ccu_balance": 0.0,
                    }
                return {
                    "ok": True, "account": account,
                    "eligible_gpus": ["T4", "L4"], "ineligible_gpus": [],
                    "gpu_eligible": True, "assignments_count": 0, "ccu_balance": 100.0 if account.startswith("pro") else 0.0,
                }

            def adopt_runtime(self, *, account: str, session_name: str, gpu: str = "T4") -> Dict[str, Any]:
                if account == "pro_one":
                    self.pro_adopted += 1
                    return {"ok": True, "adopted": True, "account": account, "session_name": session_name, "hardware": gpu}
                return {"ok": True, "adopted": False}

            def exec_code(self, *, account: str, session_name: str, code: str, gpu=None, high_mem=False, auto_create=True, timeout_sec=180.0):
                if auto_create and "pathlib.Path('/content/h3_bin').mkdir" in code:
                    with self.lock:
                        self.assign_accts.append(account)
                        self.in_flight += 1
                        self.max_in_flight = max(self.max_in_flight, self.in_flight)
                    try:
                        time.sleep(0.05)
                        if account == "pro_one" and self.pro_timeout_once:
                            self.pro_timeout_once = False
                            raise BridgeAdapterError("Read timed out.", code="RPC_TIMEOUT")
                        return {"stdout": "ready\n"}
                    finally:
                        with self.lock:
                            self.in_flight -= 1
                return super().exec_code(
                    account=account, session_name=session_name, code=code,
                    gpu=gpu, high_mem=high_mem, auto_create=auto_create, timeout_sec=timeout_sec,
                )

        with tempfile.TemporaryDirectory() as td:
            adapter = _QueryFirstAdapter(self.sample_mp4_bytes)
            mgr = H3JobManager(
                adapter=adapter,
                jobs_dir=Path(td) / "jobs",
                heartbeat_interval_sec=0.05,
                t4_retry_schedule_sec=(0.05, 0.05),
            )
            try:
                j_free = mgr.create_and_start_job(
                    mode="free",
                    accounts=["free_throttled", "free_ready"],
                    account_tiers={"free_throttled": "free", "free_ready": "free"},
                    gpu="T4",
                    high_mem=False,
                    duration_sec=5,
                    preset_key="speed",
                    scene_lock="舞台动漫少女",
                    acts=["热身"],
                )
                self._wait_until(lambda: mgr.get_job(j_free["job_id"])["state"] == "awaiting_anchor")
                self.assertIn("free_throttled:T4", adapter.probe_calls)
                self.assertNotIn("free_throttled", adapter.assign_accts)
                self.assertIn("free_ready", adapter.assign_accts)
                self.assertEqual(adapter.max_in_flight, 1)
                mgr.cancel_job(j_free["job_id"])

                # 3. Pro timeout adopts already-assigned L4 instead of leaking CCU on pro_one and opening pro_two
                j_pro = mgr.create_and_start_job(
                    mode="pro",
                    accounts=["pro_one", "pro_two"],
                    account_tiers={"pro_one": "pro", "pro_two": "pro"},
                    gpu="L4",
                    high_mem=False,
                    duration_sec=5,
                    preset_key="speed",
                    scene_lock="舞台动漫少女",
                    acts=["热身"],
                )
                self._wait_until(lambda: mgr.get_job(j_pro["job_id"])["state"] == "awaiting_anchor")
                self.assertEqual(adapter.pro_adopted, 1)
                self.assertNotIn("pro_two", adapter.assign_accts)
                mgr.cancel_job(j_pro["job_id"])
                self.assertTrue(any(c.get("account") == "pro_one" for c in adapter.stop_calls))
            finally:
                mgr.shutdown()

    def test_complementary_drive_checkpoint_resume_and_corrupt_self_heal(self) -> None:
        sample_png = _make_sample_png_bytes()

        class _ComplementaryDriveAdapter(FakeAdapter):
            def __init__(self, mp4_bytes: bytes) -> None:
                super().__init__(sample_mp4_bytes=mp4_bytes)
                self.cloud_jobs: Dict[Tuple[str, str], bytes] = {}
                self.uploaded_files: List[Tuple[str, str]] = []
                self.exec_calls = 0

            def prepare_drive_cache(
                self,
                *,
                account: str = "auto",
                preferred_account: str = "drive_main",
                cached_quota_projects=None,
                include_token: bool = True,
                auto_enable: bool = True,
                root_folder: str = "ColabMiniMaxH3_Cache",
            ) -> Dict[str, Any]:
                out = {
                    "ok": True,
                    "enabled": True,
                    "account": "drive_vault",
                    "quota_project_id": "qp-vault",
                    "root_folder_id": "rf-vault",
                    "ckpts_folder_id": "cf-vault",
                    "jobs_folder_id": "jf-vault",
                    "storage_free_gb": 5000.0,
                    "storage_tier": "full_cache",
                    "allow_ckpt_cache": True,
                    "allow_job_checkpoints": True,
                }
                if include_token:
                    out["access_token"] = "tok-vault"
                return out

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
                data = Path(local_path).read_bytes()
                self.cloud_jobs[(job_id, filename)] = data
                self.uploaded_files.append((job_id, filename))
                return {"ok": True, "uploaded": True, "size": len(data)}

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
                data = self.cloud_jobs.get((job_id, filename))
                if data is None:
                    return {"ok": True, "found": False}
                p = Path(local_path)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(data)
                return {"ok": True, "found": True, "size": len(data)}

            def exec_code(self, *, account: str, session_name: str, code: str, gpu=None, high_mem=False, auto_create=True, timeout_sec=180.0):
                self.exec_calls += 1
                return super().exec_code(
                    account=account, session_name=session_name, code=code,
                    gpu=gpu, high_mem=high_mem, auto_create=auto_create, timeout_sec=timeout_sec,
                )

        with tempfile.TemporaryDirectory() as td:
            adapter = _ComplementaryDriveAdapter(self.sample_mp4_bytes)
            mgr = H3JobManager(
                adapter=adapter,
                jobs_dir=Path(td) / "jobs",
                heartbeat_interval_sec=0.05,
            )
            try:
                # Scenario A: Audition already backed up in Drive -> resume recovers without ANY Colab exec_code!
                j_aud = mgr.create_and_start_job(
                    mode="free",
                    accounts=["free1@gmail.com"],
                    account_tiers={"free1@gmail.com": "free"},
                    gpu="T4",
                    high_mem=False,
                    duration_sec=30,
                    preset_key="speed",
                    drive_cache=True,
                    drive_cache_account="drive_vault",
                    scene_lock="动漫少女舞台",
                    acts=["动作1", "动作2"],
                )
                jid_a = j_aud["job_id"]
                self._wait_until(lambda: mgr.get_job(jid_a)["state"] == "awaiting_anchor")
                # Confirm complementary local->Drive upload backed up audition.mp4 & manifest.json
                self.assertIn((jid_a, "audition.mp4"), adapter.cloud_jobs)
                self.assertIn((jid_a, "manifest.json"), adapter.cloud_jobs)

                # Now simulate local audition deleted & job failed in audition phase -> resume must pull from Drive with 0 Colab exec!
                mgr.cancel_job(jid_a)
                (Path(td) / "jobs" / jid_a / "audition" / "audition_5s.mp4").unlink()
                with mgr._lock:
                    mgr._jobs[jid_a]["phase"] = "audition"
                    mgr._jobs[jid_a]["state"] = "failed"
                    mgr._save_job_locked(mgr._jobs[jid_a])
                calls_before = adapter.exec_calls
                mgr.resume_job(jid_a)
                self._wait_until(lambda: mgr.get_job(jid_a)["state"] == "awaiting_anchor")
                self.assertEqual(adapter.exec_calls, calls_before, "Audition resume from Drive must skip remote Colab GPU")

                # Scenario B: Production with corrupted local act_01.mp4 & missing local anchor_ref.png -> self-heals both from Drive!
                mgr.continue_production(jid_a, anchor_choice="cand_2")
                self._wait_until(lambda: mgr.get_job(jid_a)["state"] == "completed", timeout=15.0)
                self.assertIn((jid_a, "anchor_ref.png"), adapter.cloud_jobs)
                self.assertIn((jid_a, "act_01.mp4"), adapter.cloud_jobs)
                self.assertIn((jid_a, "act_02.mp4"), adapter.cloud_jobs)

                # Corrupt local act_01.mp4 and delete local anchor_ref.png, reset act_02 pending, then resume -> must self-heal!
                act1_p = Path(td) / "jobs" / jid_a / "acts" / "speed" / "act_01.mp4"
                act1_p.write_bytes(b"CORRUPTED_TRUNCATED_MP4_BYTES")
                anc_p = Path(mgr.get_job(jid_a)["anchor_ref_path"])
                anc_p.unlink()
                with mgr._lock:
                    mgr._jobs[jid_a]["state"] = "failed"
                    mgr._jobs[jid_a]["acts"][0]["status"] = "pending"
                    mgr._jobs[jid_a]["acts"][1]["status"] = "pending"
                    mgr._save_job_locked(mgr._jobs[jid_a])
                calls_heal_before = adapter.exec_calls
                mgr.resume_job(jid_a)
                self._wait_until(lambda: mgr.get_job(jid_a)["state"] == "completed", timeout=15.0)
                self.assertTrue(anc_p.is_file(), "Missing local anchor_ref.png must self-heal from Drive")
                self.assertEqual(act1_p.read_bytes(), self.sample_mp4_bytes, "Corrupted local act_01.mp4 must self-heal from Drive")
                self.assertEqual(adapter.exec_calls, calls_heal_before, "Both acts already valid in Drive -> 0 Colab calls needed")
            finally:
                mgr.shutdown()


if __name__ == "__main__":
    unittest.main()
