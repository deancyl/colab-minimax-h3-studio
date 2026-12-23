"""P0 self-audit regression tests: .gitignore hygiene, MCP stop_runtime error surfacing, subprocess timeouts & binary decode."""

from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path
from unittest import mock

TOOL_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = TOOL_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from bridge_adapter import BridgeAdapterError, ColabBridgeAdapter  # noqa: E402


class TestSelfAuditP0(unittest.TestCase):
    def test_gitignore_covers_sensitive_config_and_secrets(self) -> None:
        gi = (TOOL_ROOT / ".gitignore").read_text(encoding="utf-8-sig")
        lines = {ln.strip() for ln in gi.splitlines() if ln.strip() and not ln.strip().startswith("#")}
        self.assertTrue("config/" in lines or "config/*" in lines, ".gitignore missing config/ or config/*")
        for required in (".env", "credentials.json", "*.key", "*.pem", "secrets/"):
            self.assertIn(required, lines, f".gitignore missing required entry: {required}")

    def test_mcp_stop_all_surfaces_list_runtimes_error(self) -> None:
        fake_client = mock.Mock()
        fake_client.list_runtimes.side_effect = RuntimeError("upstream 500 boom")
        fake_client.delete_runtime.return_value = None
        adapter = ColabBridgeAdapter(
            base_dir=TOOL_ROOT,
            colab_backend="official_mcp",
            colab_mcp_quota_project="gcp-proj-test",
            mcp_client_factory=lambda acc, qp: fake_client,
        )
        with self.assertRaises(BridgeAdapterError) as ctx:
            adapter.stop_runtime(account="acct-a", stop_all_for_account=True)
        self.assertEqual(ctx.exception.code, "MCP_STOP_ALL_INCOMPLETE")

    def test_mcp_stop_all_falls_back_when_list_runtimes_permission_denied(self) -> None:
        from colab_mcp_client import ColabMCPError

        fake_client = mock.Mock()
        fake_client.list_runtimes.side_effect = ColabMCPError(
            "colaboratory.googleapis.com has not been used in project",
            code="PERMISSION_DENIED",
        )
        adapter = ColabBridgeAdapter(
            base_dir=TOOL_ROOT,
            colab_backend="official_mcp",
            colab_mcp_quota_project="gcp-proj-test",
            mcp_client_factory=lambda acc, qp: fake_client,
        )
        adapter._call = mock.Mock(return_value={"ok": True, "backend": "bridge"})  # type: ignore[method-assign]
        res = adapter.stop_runtime(account="acct-a", stop_all_for_account=True)
        self.assertEqual(res.get("backend"), "bridge")
        adapter._call.assert_called_once()

    def test_remote_worker_and_bench_subprocess_calls_have_timeouts(self) -> None:
        targets = [
            TOOL_ROOT / "src" / "remote_worker.py",
            TOOL_ROOT / "scripts" / "bench_attention_ab.py",
        ]
        missing: list[str] = []
        for path in targets:
            tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                fn = ast.unparse(node.func)
                kw_names = {k.arg for k in node.keywords if k.arg is not None}
                if fn in ("subprocess.run", "subprocess.check_call", "subprocess.check_output", "subprocess.call"):
                    if "timeout" not in kw_names:
                        missing.append(f"{path.name}:L{node.lineno} {fn}")
                elif fn == "proc.wait" and "timeout" not in kw_names and not node.args:
                    missing.append(f"{path.name}:L{node.lineno} proc.wait()")
        self.assertEqual(missing, [], f"Subprocess calls missing timeout: {missing}")

    def test_remote_worker_avoids_subprocess_text_true(self) -> None:
        rw_path = TOOL_ROOT / "src" / "remote_worker.py"
        tree = ast.parse(rw_path.read_text(encoding="utf-8-sig"), filename=str(rw_path))
        hits: list[str] = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn = ast.unparse(node.func)
            if fn.startswith("subprocess."):
                for kw in node.keywords:
                    if kw.arg == "text" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                        hits.append(f"L{node.lineno} {fn}(text=True)")
        self.assertEqual(hits, [], f"remote_worker.py uses text=True: {hits}")

    def test_remote_worker_director_drive_upload_records_errors(self) -> None:
        rw_src = (TOOL_ROOT / "src" / "remote_worker.py").read_text(encoding="utf-8-sig")
        self.assertIn("drive_upload_errors", rw_src)


if __name__ == "__main__":
    unittest.main()
