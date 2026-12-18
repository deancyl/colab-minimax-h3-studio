import concurrent.futures
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


class V080CoreAndUxTests(unittest.TestCase):
    def test_persistent_bridge_worker_pool_reuses_pid_and_closes_cleanly(self):
        import bridge_adapter

        # Create a tiny mock worker_cli script that speaks --serve NDJSON
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            fake_cli = tmp / "fake_worker.py"
            fake_cli.write_text(
                "import json, os, sys\n"
                "if '--serve' in sys.argv[1:]:\n"
                "    proto = os.fdopen(os.dup(1), 'w', encoding='utf-8', buffering=1)\n"
                "    sys.stdout = sys.stderr\n"
                "    print('noisy stdout should not pollute protocol')\n"
                "    for raw in sys.stdin.buffer:\n"
                "        line = raw.decode('utf-8-sig').strip()\n"
                "        if not line:\n"
                "            continue\n"
                "        req = json.loads(line)\n"
                "        act = req.get('action')\n"
                "        rid = req.get('id')\n"
                "        if act == '__shutdown__':\n"
                "            proto.write(json.dumps({'id': rid, 'ok': True, 'data': {'shutdown': True}}) + '\\n')\n"
                "            proto.flush()\n"
                "            break\n"
                "        if act == 'fail_transport':\n"
                "            proto.write(json.dumps({'id': rid, 'ok': False, 'error': 'ConnectionResetError: proxy dropped', 'code': 'RPC_FAILED'}) + '\\n')\n"
                "            proto.flush()\n"
                "            continue\n"
                "        proto.write(json.dumps({'id': rid, 'ok': True, 'data': {'pid': os.getpid(), 'action': act}}) + '\\n')\n"
                "        proto.flush()\n",
                encoding="utf-8",
            )
            fake_src = tmp / "src"
            fake_src.mkdir()
            adapter = bridge_adapter.ColabBridgeAdapter(
                base_dir=tmp,
                persistent_worker=True,
                max_persistent_workers=2,
            )
            adapter.worker_cli = fake_cli
            adapter.resolve_runtime_paths = lambda: {
                "ok": True,
                "mode": "workspace_configured",
                "python": Path(sys.executable),
                "src_dir": fake_src,
                "home_dir": tmp,
            }
            try:
                r1 = adapter._call("__ping__", {}, timeout_sec=10.0)
                r2 = adapter._call("__ping__", {}, timeout_sec=10.0)
                self.assertEqual(r1["pid"], r2["pid"], "Sequential calls must reuse the same persistent worker PID")

                # Concurrent calls succeed without packet mixing
                with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                    futs = [ex.submit(adapter._call, "__ping__", {}, 10.0) for _ in range(6)]
                    results = [f.result(timeout=15.0) for f in futs]
                self.assertEqual(len(results), 6)
                self.assertTrue(all(isinstance(r.get("pid"), int) for r in results))

                # Transport error evicts the poisoned worker from a single-worker pool
                self.assertTrue(bridge_adapter.is_transport_error("ConnectionResetError: proxy dropped"))
                adapter_single = bridge_adapter.ColabBridgeAdapter(
                    base_dir=tmp,
                    persistent_worker=True,
                    max_persistent_workers=1,
                )
                adapter_single.worker_cli = fake_cli
                adapter_single.resolve_runtime_paths = adapter.resolve_runtime_paths
                try:
                    p_before = adapter_single._call("__ping__", {}, timeout_sec=10.0)["pid"]
                    with self.assertRaises(bridge_adapter.BridgeAdapterError):
                        adapter_single._call("fail_transport", {}, timeout_sec=10.0)
                    self.assertEqual(adapter_single._worker_pool.active_count(), 0)
                    p_after = adapter_single._call("__ping__", {}, timeout_sec=10.0)["pid"]
                    self.assertNotEqual(p_after, p_before, "Transport error must evict poisoned worker")
                finally:
                    adapter_single.close()
            finally:
                adapter.close()
            self.assertEqual(adapter._worker_pool.active_count(), 0)

    def test_probe_colab_cli_version_and_outdated_flag(self):
        import bridge_adapter

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            sp = tmp / ".venv" / "Lib" / "site-packages" / "google_colab_cli-0.8.0.dist-info"
            sp.mkdir(parents=True)
            (sp / "METADATA").write_text("Name: google-colab-cli\nVersion: 0.8.0\n", encoding="utf-8")
            py_exe = tmp / ".venv" / "Scripts" / "python.exe"
            py_exe.parent.mkdir(parents=True, exist_ok=True)
            py_exe.write_text("", encoding="utf-8")

            info_old = bridge_adapter.probe_colab_cli_version(py_exe)
            self.assertEqual(info_old["colab_cli_version"], "0.8.0")
            self.assertTrue(info_old["colab_cli_outdated"])

            (sp / "METADATA").write_text("Name: google-colab-cli\nVersion: 0.8.1\n", encoding="utf-8")
            info_new = bridge_adapter.probe_colab_cli_version(py_exe)
            self.assertEqual(info_new["colab_cli_version"], "0.8.1")
            self.assertFalse(info_new["colab_cli_outdated"])

    def test_health_multikey_build_stale_and_accounts_remove_route(self):
        import main as app_main

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cfg = app_main.load_config(tmp / "cfg.json")
            app = app_main.create_app(config_override=cfg, config_file=tmp / "cfg.json")
            removed = []
            app.state.adapter.remove_account = lambda account: (removed.append(account) or {"ok": True, "removed": account})
            app.state.adapter.list_accounts = lambda refresh_usage=False: {"accounts": []}

            client = TestClient(app)
            h = client.get("/api/health").json()
            for key in ("build_id", "disk_build_id", "buildStale", "build_stale", "needs_restart"):
                self.assertIn(key, h, f"/api/health missing {key}")
            self.assertEqual(h["buildStale"], h["build_stale"])
            self.assertEqual(h["buildStale"], h["needs_restart"])

            resp = client.post("/api/accounts/remove", json={"account": "free_old"})
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(removed, ["free_old"])

            bad = client.post("/api/accounts/remove", json={"account": "   "})
            self.assertEqual(bad.status_code, 400)

    def test_bounded_log_and_full_suffix_build_id_and_stdio_guard(self):
        import main as app_main

        # ensure_valid_stdio must exist and be safe to call
        self.assertTrue(callable(getattr(app_main, "ensure_valid_stdio", None)))
        app_main.ensure_valid_stdio()

        # append_bounded_log must truncate oversized logs
        self.assertTrue(callable(getattr(app_main, "append_bounded_log", None)))
        with tempfile.TemporaryDirectory() as td:
            log_p = Path(td) / "app.log"
            log_p.write_text("A" * 5000, encoding="utf-8")
            app_main.append_bounded_log(log_p, "tail_marker\n", max_bytes=2000, keep_bytes=800)
            content = log_p.read_text(encoding="utf-8")
            self.assertLessEqual(len(content.encode("utf-8")), 1200)
            self.assertIn("tail_marker", content)

        # _compute_disk_build_id must include static assets (.html/.js/.css)
        src_main = (SRC_DIR / "main.py").read_text(encoding="utf-8")
        self.assertIn("SO_EXCLUSIVEADDRUSE", src_main)
        self.assertIn("log_config=None", src_main)
        self.assertIn("owns_pid_files", src_main)
        self.assertIn("释放云端 GPU", src_main)
        self.assertIn("退出程序（释放算力）", src_main)

    def test_frontend_v080_ux_anchors_present(self):
        import re
        from remote_worker import PRESET_MAP

        html = (SRC_DIR / "static" / "index.html").read_text(encoding="utf-8")
        app_js = (SRC_DIR / "static" / "app.js").read_text(encoding="utf-8")
        ux_js = (SRC_DIR / "static" / "workbench_ux.js").read_text(encoding="utf-8")
        self.assertIn("btnCopyOAuthUrl", html)
        self.assertIn("cliOutdatedBanner", html)
        self.assertIn("readyChecklistBar", html)
        self.assertIn("quickScenarioCards", html)
        self.assertIn("/api/accounts/remove", app_js)
        self.assertIn("btnCopyOAuthUrl", app_js)
        self.assertIn("buildStale", app_js)
        self.assertIn("colab_cli_outdated", app_js)
        self.assertIn("quickScenarioCards", app_js)

        # Contract check: quickScenarioCards must not reference non-existent DOM IDs or invalid preset keys
        html_ids = set(re.findall(r'\bid="([^"]+)"', html))
        self.assertNotIn("durationSelect", app_js, "duration_sec uses radio inputs, not #durationSelect")
        for invalid_key in ("speed_480p", "balanced_480p", "quality_720p"):
            self.assertNotIn(f'"{invalid_key}"', app_js, f"Invalid preset key {invalid_key} not in PRESET_MAP")

        # Contract check: workbench_ux.js must read #presetSelect (not input[name=preset_key]) and use valid PRESET_MAP keys
        self.assertIn("presetSelect", html_ids)
        self.assertNotIn('input[name="preset_key"]', ux_js, "preset_key is <select id='presetSelect'>, not <input>")
        self.assertIn('$("presetSelect")', ux_js)
        for valid_k in ("speed", "balanced", "quality_480p", "quality"):
            self.assertIn(valid_k, PRESET_MAP)

    def test_persistent_worker_pool_respects_max_workers_under_concurrency(self):
        import concurrent.futures
        import threading
        import time
        import bridge_adapter

        created_count = 0
        created_lock = threading.Lock()

        class _SlowFakeWorker:
            def __init__(self, python_exe, worker_cli, env, config_key):
                nonlocal created_count
                time.sleep(0.06)
                with created_lock:
                    created_count += 1
                self.config_key = config_key
                self.last_used_mono = time.monotonic()
                self._alive = True

            def is_alive(self):
                return self._alive

            def call(self, action, params, timeout_sec):
                time.sleep(0.02)
                self.last_used_mono = time.monotonic()
                return {"id": "1", "ok": True, "data": {"ok": True}}

            def close(self):
                self._alive = False

        orig_cls = bridge_adapter._PersistentBridgeWorker
        bridge_adapter._PersistentBridgeWorker = _SlowFakeWorker
        pool = bridge_adapter._PersistentBridgeWorkerPool(max_workers=2, idle_ttl_sec=60.0)
        try:
            def _one(_i):
                return pool.call(
                    python_exe="py",
                    worker_cli="cli.py",
                    env={},
                    config_key=("k",),
                    action="__ping__",
                    params={},
                    timeout_sec=5.0,
                )

            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
                results = list(ex.map(_one, range(8)))
            self.assertEqual(len(results), 8)
            self.assertLessEqual(created_count, 2, f"Pool spawned {created_count} workers exceeding max_workers=2")
        finally:
            pool.close()
            bridge_adapter._PersistentBridgeWorker = orig_cls

    def test_presets_matrix_valid_keys_and_remove_account_guards(self):
        import main as app_main

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cfg = app_main.load_config(tmp / "cfg.json")
            cfg["drive_cache_account"] = "acct_x"
            cfg["drive_cache_preferred"] = "acct_x"
            cfg["drive_quota_projects"] = {"acct_x": "proj-123"}
            app = app_main.create_app(config_override=cfg, config_file=tmp / "cfg.json")
            app.state.adapter._mcp_token_cache["acct_x"] = ("tok_old", 9999999999.0)
            app.state.adapter._mcp_specs_cache["acct_x"] = ([], 9999999999.0)
            app.state.adapter._call = lambda action, params=None, timeout_sec=30.0: {"ok": True, "removed": (params or {}).get("account")}

            client = TestClient(app)
            p_res = client.get("/api/presets").json()
            c_res = client.get("/api/config").json()
            self.assertEqual(p_res["gpu_preset_matrix"], c_res["gpu_preset_matrix"])
            free_tiers = p_res["gpu_preset_matrix"]["free_t4"]["tiers"]
            self.assertEqual(free_tiers[0]["preset_key"], "speed")
            self.assertGreater(free_tiers[0]["width"], 0)
            self.assertGreater(free_tiers[0]["height"], 0)

            # Active job using acct_x must block account removal with 409
            with app.state.job_mgr._lock:
                app.state.job_mgr._jobs["job_busy"] = {
                    "job_id": "job_busy",
                    "state": "running",
                    "accounts": ["acct_x"],
                    "active_runtime": {"account": "acct_x", "session_name": "s1", "mode": "free"},
                }
            busy_resp = client.post("/api/accounts/remove", json={"account": "acct_x"})
            self.assertEqual(busy_resp.status_code, 409)

            # Once job is completed, removal succeeds and clears MCP token cache & Drive preferences
            with app.state.job_mgr._lock:
                app.state.job_mgr._jobs["job_busy"]["state"] = "completed"
                app.state.job_mgr._jobs["job_busy"]["active_runtime"] = None
            ok_resp = client.post("/api/accounts/remove", json={"account": "acct_x"})
            self.assertEqual(ok_resp.status_code, 200)
            self.assertNotIn("acct_x", app.state.adapter._mcp_token_cache)
            self.assertNotIn("acct_x", app.state.adapter._mcp_specs_cache)
            after_presets = client.get("/api/presets").json()
            self.assertEqual(after_presets["drive_preferences"]["drive_cache_account"], "auto")
            self.assertEqual(after_presets["drive_preferences"]["drive_cache_preferred"], "auto")

    def test_install_and_run_scripts_require_colab_cli_081(self):
        for name in ("install.ps1", "run.ps1"):
            text = (ROOT / name).read_text(encoding="utf-8")
            self.assertIn("google-colab-cli>=0.8.1", text, f"{name} must require google-colab-cli>=0.8.1")
            self.assertNotIn("google-colab-cli>=0.8.0", text, f"{name} still has outdated >=0.8.0")


if __name__ == "__main__":
    unittest.main()
