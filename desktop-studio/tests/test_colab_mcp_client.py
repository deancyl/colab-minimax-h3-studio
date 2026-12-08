from __future__ import annotations

import base64
import http.server
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from colab_mcp_client import ColabMCPError, OfficialColabMCPClient


class _MockColabMCPState:
    def __init__(self) -> None:
        self.rpc_calls = []
        self.create_attempts = 0
        self.exec_attempts = 0
        self.created_dirs = []
        self.uploaded_chunks = []
        self.download_payload = b"hello-colab-mcp-binary-bytes-12345"


def _start_mock_server(state: _MockColabMCPState):
    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            method = body.get("method")
            params = body.get("params") or {}
            state.rpc_calls.append((method, params, dict(self.headers)))

            if method == "tools/list":
                resp = {
                    "jsonrpc": "2.0",
                    "id": body.get("id"),
                    "result": {
                        "tools": [
                            {"name": "create_runtime"},
                            {"name": "execute_code"},
                            {"name": "get_runtime"},
                            {"name": "list_runtimes"},
                        ]
                    },
                }
                self._send_json(200, resp)
                return

            if method == "tools/call":
                tname = params.get("name")
                targs = params.get("arguments") or {}
                if tname == "create_runtime":
                    state.create_attempts += 1
                    if state.create_attempts == 1:
                        # First call returns DEADLINE_EXCEEDED via SSE to test idempotent retry with same requestId
                        sse = (
                            "event: message\n"
                            + "data: "
                            + json.dumps(
                                {
                                    "jsonrpc": "2.0",
                                    "id": body.get("id"),
                                    "result": {
                                        "isError": True,
                                        "content": [{"type": "text", "text": "DEADLINE_EXCEEDED: still provisioning"}],
                                    },
                                }
                            )
                            + "\n\n"
                        )
                        raw = sse.encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Content-Length", str(len(raw)))
                        self.end_headers()
                        self.wfile.write(raw)
                        return
                    self._send_json(
                        200,
                        {
                            "jsonrpc": "2.0",
                            "id": body.get("id"),
                            "result": {
                                "structuredContent": {
                                    "name": "runtimes/rt-123",
                                    "requestId": targs.get("requestId"),
                                    "connectionInfo": {"url": f"http://127.0.0.1:{self.server.server_port}", "token": "tok_abc"},
                                }
                            },
                        },
                    )
                    return

                if tname == "execute_code":
                    state.exec_attempts += 1
                    if state.exec_attempts == 1:
                        self._send_json(
                            200,
                            {
                                "jsonrpc": "2.0",
                                "id": body.get("id"),
                                "result": {
                                    "isError": True,
                                    "content": [{"type": "text", "text": "UNAVAILABLE: transient backend drop"}],
                                },
                            },
                        )
                        return
                    self._send_json(
                        200,
                        {
                            "jsonrpc": "2.0",
                            "id": body.get("id"),
                            "result": {
                                "content": [
                                    {
                                        "type": "text",
                                        "text": json.dumps(
                                            {
                                                "stdout": "ok_reattached\n",
                                                "executionId": targs.get("executionId"),
                                                "session": targs.get("session"),
                                            }
                                        ),
                                    }
                                ]
                            },
                        },
                    )
                    return

            self._send_json(404, {"error": "unknown"})

        def do_PUT(self):
            assert self.headers.get("X-Colab-Runtime-Proxy-Token") == "tok_abc"
            length = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            if payload.get("type") == "directory":
                state.created_dirs.append(self.path)
            else:
                state.uploaded_chunks.append((self.path, payload.get("chunk"), len(base64.b64decode(payload["content"]))))
            self._send_json(200, {"ok": True})

        def do_GET(self):
            assert self.headers.get("X-Colab-Runtime-Proxy-Token") == "tok_abc"
            raw = state.download_payload
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _send_json(self, code: int, obj):
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv


class ColabMCPClientTests(unittest.TestCase):
    def test_idempotent_create_runtime_execute_reattach_and_chunked_file_transfer(self):
        state = _MockColabMCPState()
        srv = _start_mock_server(state)
        try:
            endpoint = f"http://127.0.0.1:{srv.server_port}/mcp"
            client = OfficialColabMCPClient(
                endpoint=endpoint,
                token_provider=lambda: "fake_oauth_token",
                quota_project="my-gcp-proj",
                timeout_sec=10.0,
            )

            # 1. Unauthenticated tools/list
            tools = client.list_tools()
            self.assertEqual([t["name"] for t in tools], ["create_runtime", "execute_code", "get_runtime", "list_runtimes"])

            # 2. create_runtime retries DEADLINE_EXCEEDED with exact same requestId
            rt = client.create_runtime("runtimeSpecs/t4", max_deadline_retries=2)
            self.assertEqual(rt["name"], "runtimes/rt-123")
            create_calls = [c for c in state.rpc_calls if c[0] == "tools/call" and c[1].get("name") == "create_runtime"]
            self.assertEqual(len(create_calls), 2)
            self.assertEqual(create_calls[0][1]["arguments"]["requestId"], create_calls[1][1]["arguments"]["requestId"])
            hdrs_low = {k.lower(): v for k, v in create_calls[0][2].items()}
            self.assertEqual(hdrs_low.get("x-goog-user-project"), "my-gcp-proj")

            # 3. execute_code reattaches with exact same executionId on UNAVAILABLE
            ex = client.execute_code("print('hi')", session="runtimes/rt-123/sessions/s1", max_reattach_retries=2)
            self.assertEqual(ex["stdout"], "ok_reattached\n")
            exec_calls = [c for c in state.rpc_calls if c[0] == "tools/call" and c[1].get("name") == "execute_code"]
            self.assertEqual(len(exec_calls), 2)
            self.assertEqual(exec_calls[0][1]["arguments"]["executionId"], exec_calls[1][1]["arguments"]["executionId"])

            # Reject passing both session and runtime
            with self.assertRaises(ValueError):
                client.execute_code("print(1)", session="s1", runtime="r1")

            # 4. Chunked upload (> chunk_bytes) + streaming download via connectionInfo
            conn = rt["connectionInfo"]
            with tempfile.TemporaryDirectory() as td:
                tmp = Path(td)
                big_f = tmp / "big.bin"
                big_f.write_bytes(b"A" * (2 * 1024 * 1024 + 512))
                up = client.upload_file(conn, big_f, "content/h3_jobs/j1/big.bin", chunk_bytes=1024 * 1024)
                self.assertTrue(up["ok"])
                self.assertEqual(up["chunks"], 3)
                self.assertEqual([c[1] for c in state.uploaded_chunks], [1, 2, -1])
                self.assertIn("/api/contents/content/h3_jobs/j1", state.created_dirs)

                dl_f = tmp / "out.bin"
                dl = client.download_file(conn, "content/h3_jobs/j1/out.bin", dl_f)
                self.assertTrue(dl["ok"])
                self.assertEqual(dl_f.read_bytes(), state.download_payload)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_api_colab_mcp_status_route(self):
        from fastapi.testclient import TestClient
        from main import create_app

        state = _MockColabMCPState()
        srv = _start_mock_server(state)
        try:
            with tempfile.TemporaryDirectory() as td:
                app = create_app(
                    config_override={
                        "jobs_dir": str(Path(td) / "jobs"),
                        "colab_mcp_endpoint": f"http://127.0.0.1:{srv.server_port}/mcp",
                        "colab_mcp_quota_project": "proj-1",
                    }
                )
                with TestClient(app) as client:
                    r = client.get("/api/colab-mcp/status")
                    self.assertEqual(r.status_code, 200)
                    d = r.json()
                    self.assertTrue(d["ok"])
                    self.assertTrue(d["reachable"])
                    self.assertEqual(d["tools_count"], 4)
                    self.assertTrue(d["quota_project_configured"])
                app.state.job_mgr.shutdown()
        finally:
            srv.shutdown()
            srv.server_close()

    def test_load_config_merges_local_override_for_default_config_file(self):
        import main as main_mod

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            fake_cfg = td_path / "config.json"
            fake_cfg.write_text('{"http_proxy": "", "port": 18775}', encoding="utf-8")
            fake_data = td_path / "data"
            fake_data.mkdir()
            (fake_data / "local_config.json").write_text(
                '{"http_proxy": "http://127.0.0.1:7897", "colab_backend": "official_mcp"}',
                encoding="utf-8",
            )
            other_cfg = td_path / "isolated.json"
            other_cfg.write_text('{"http_proxy": ""}', encoding="utf-8")

            orig_cfg_file = main_mod.CONFIG_FILE
            orig_data_dir = main_mod.DATA_DIR
            try:
                main_mod.CONFIG_FILE = fake_cfg
                main_mod.DATA_DIR = fake_data
                # Both None and explicit CONFIG_FILE must load local_config.json
                c1 = main_mod.load_config(None)
                c2 = main_mod.load_config(fake_cfg)
                self.assertEqual(c1["http_proxy"], "http://127.0.0.1:7897")
                self.assertEqual(c2["http_proxy"], "http://127.0.0.1:7897")
                self.assertEqual(c2["colab_backend"], "official_mcp")
                # Custom isolated config_file must NOT merge local_config.json
                c3 = main_mod.load_config(other_cfg)
                self.assertEqual(c3["http_proxy"], "")
            finally:
                main_mod.CONFIG_FILE = orig_cfg_file
                main_mod.DATA_DIR = orig_data_dir

    def test_bridge_adapter_official_mcp_lifecycle_and_fallback(self):
        from bridge_adapter import ColabBridgeAdapter
        from colab_mcp_client import ColabMCPError

        class _FakeMCPClient:
            def __init__(self, *, fail_permission: bool = False):
                self.fail_permission = fail_permission
                self.calls = []
                self.files = {}

            def list_runtime_specs(self):
                self.calls.append("list_runtime_specs")
                return [
                    {"name": "runtimeSpecs/cpu", "acceleratorType": "ACCELERATOR_TYPE_UNSPECIFIED"},
                    {"name": "runtimeSpecs/t4-std", "acceleratorType": "NVIDIA_TESLA_T4"},
                    {"name": "runtimeSpecs/l4-highmem", "acceleratorType": "NVIDIA_L4", "highMem": True},
                ]

            def create_runtime(self, runtime_spec, **_kw):
                self.calls.append(("create_runtime", runtime_spec))
                if self.fail_permission:
                    raise ColabMCPError("colaboratory.googleapis.com has not been used in project", code="PERMISSION_DENIED")
                return {
                    "name": "runtimes/rt-mcp-1",
                    "connectionInfo": {"url": "http://127.0.0.1:9", "token": "tok-proxy"},
                }

            def create_session(self, parent_runtime, **_kw):
                self.calls.append(("create_session", parent_runtime))
                return {"name": f"{parent_runtime}/sessions/s-1"}

            def execute_code(self, code, *, session="", **_kw):
                self.calls.append(("execute_code", session, code))
                return {"stdout": "hello-mcp\n", "stderr": "", "result": "42", "outputTruncated": False}

            def upload_file(self, conn_info, local_path, remote_path, **_kw):
                self.calls.append(("upload_file", remote_path))
                self.files[remote_path] = Path(local_path).read_bytes()
                return {"ok": True, "remote_path": remote_path, "size_bytes": len(self.files[remote_path])}

            def download_file(self, conn_info, remote_path, local_path, **_kw):
                self.calls.append(("download_file", remote_path))
                data = self.files.get(remote_path, b"downloaded")
                Path(local_path).write_bytes(data)
                return {"ok": True, "local_path": str(local_path), "size_bytes": len(data)}

            def list_runtimes(self):
                self.calls.append("list_runtimes")
                return [{"name": "runtimes/rt-mcp-1", "state": "ACTIVE"}]

            def delete_runtime(self, name, *, allow_missing=True):
                self.calls.append(("delete_runtime", name))
                return {"ok": True}

        fake_client = _FakeMCPClient()
        legacy_calls = []

        adapter = ColabBridgeAdapter(
            base_dir=Path.cwd(),
            colab_backend="official_mcp",
            colab_mcp_quota_project="gcp-proj-test",
            mcp_client_factory=lambda acc, qp: fake_client,
        )

        def _fake_legacy_call(action, params=None, timeout_sec=180.0):
            legacy_calls.append((action, params))
            return {"ok": True, "backend": "bridge", "action": action, "accounts": [{"account": "pro1", "ccu": 190.0}]}

        adapter._call = _fake_legacy_call  # type: ignore[method-assign]

        # 1. Full lifecycle on official_mcp without touching legacy _call
        rt = adapter.create_runtime(account="acc1", session_name="sess1", gpu="T4", high_mem=False)
        self.assertEqual(rt["backend"], "official_mcp")
        self.assertEqual(rt["runtime_name"], "runtimes/rt-mcp-1")
        self.assertIn(("create_runtime", "runtimeSpecs/t4-std"), fake_client.calls)

        ex = adapter.exec_code(account="acc1", session_name="sess1", code="print(42)", gpu="T4")
        self.assertTrue(ex["ok"])
        self.assertEqual(ex["backend"], "official_mcp")
        self.assertEqual(ex["stdout"], "hello-mcp\n")

        with tempfile.TemporaryDirectory() as td:
            src_f = Path(td) / "in.bin"
            dst_f = Path(td) / "out.bin"
            src_f.write_bytes(b"abc123")
            up = adapter.upload_file(account="acc1", session_name="sess1", local_path=str(src_f), remote_path="work/in.bin")
            self.assertEqual(up["backend"], "official_mcp")
            dn = adapter.download_file(account="acc1", session_name="sess1", remote_path="work/in.bin", local_path=str(dst_f))
            self.assertEqual(dn["backend"], "official_mcp")
            self.assertEqual(dst_f.read_bytes(), b"abc123")

        rts = adapter.list_runtimes(account="acc1", sync_remote=True)
        self.assertEqual(rts["backend"], "official_mcp")
        self.assertEqual(len(rts["runtimes"]), 1)

        st = adapter.stop_runtime(account="acc1", session_name="sess1")
        self.assertEqual(st["backend"], "official_mcp")
        self.assertEqual(len(legacy_calls), 0)

        # 2. Pro CCU balance (list_accounts) MUST always delegate to legacy bridge
        accts = adapter.list_accounts(refresh_usage=True)
        self.assertEqual(accts["backend"], "bridge")
        self.assertEqual(legacy_calls[-1][0], "list_accounts")

        # 3. Automatic fallback to bridge when MCP returns PERMISSION_DENIED
        fail_client = _FakeMCPClient(fail_permission=True)
        adapter_fb = ColabBridgeAdapter(
            base_dir=Path.cwd(),
            colab_backend="official_mcp",
            colab_mcp_quota_project="gcp-proj-disabled",
            mcp_client_factory=lambda acc, qp: fail_client,
        )
        adapter_fb._call = _fake_legacy_call  # type: ignore[method-assign]
        fb_res = adapter_fb.create_runtime(account="acc2", session_name="sess2", gpu="L4")
        self.assertEqual(fb_res["backend"], "bridge")
        self.assertEqual(legacy_calls[-1][0], "create_runtime")


if __name__ == "__main__":
    unittest.main()
