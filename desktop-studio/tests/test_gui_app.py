from __future__ import annotations

import json
import py_compile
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

from bridge_adapter import BridgeAdapterError, ColabBridgeAdapter  # noqa: E402
from job_manager import H3JobManager, safe_read_json, validate_mode_and_accounts  # noqa: E402
from main import create_app  # noqa: E402
from remote_worker import (  # noqa: E402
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
from video_media import (  # noqa: E402
    CREATE_NO_WINDOW,
    convert_audio_to_wav32k,
    extract_last_frame,
    extract_preview_frames,
    find_ffmpeg_binaries,
    merge_acts_seamless,
    probe_media,
    slice_audio_wav,
)


def _make_sample_mp4(dst: Path, color: str = "blue", duration_sec: float = 2.0) -> Path:
    ff = find_ffmpeg_binaries()
    if not ff["ok"]:
        raise RuntimeError("FFmpeg required for media test")
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ff["ffmpeg"], "-y",
        "-f", "lavfi", "-i", f"color=c={color}:s=320x180:r=24:d={duration_sec}",
        "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=32000:duration={duration_sec}",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
        str(dst),
    ]
    subprocess.run(cmd, check=True, capture_output=True, creationflags=CREATE_NO_WINDOW)
    return dst


def _make_sample_wav(dst: Path, duration_sec: float = 4.0) -> Path:
    ff = find_ffmpeg_binaries()
    if not ff["ok"]:
        raise RuntimeError("FFmpeg required for media test")
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ff["ffmpeg"], "-y",
        "-f", "lavfi", "-i", f"sine=frequency=523:sample_rate=44100:duration={duration_sec}",
        "-ac", "2", "-ar", "44100",
        str(dst),
    ]
    subprocess.run(cmd, check=True, capture_output=True, creationflags=CREATE_NO_WINDOW)
    return dst


def _make_sample_png_bytes() -> bytes:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "ref.png"
        Image.new("RGB", (320, 180), color=(230, 120, 60)).save(p, format="PNG")
        return p.read_bytes()


class FakeAdapter:
    """In-memory mock of ColabBridgeAdapter writing real synthetic MP4 bytes."""

    def __init__(
        self,
        *,
        sample_mp4_bytes: bytes,
        accounts: Optional[List[Dict[str, Any]]] = None,
        fail_account_on_step: Optional[Dict[str, str]] = None,
    ) -> None:
        self.sample_mp4_bytes = sample_mp4_bytes
        self._accounts = accounts or [
            {"account": "free1@gmail.com", "tier": "free", "ccu_balance": 0.0},
            {"account": "free2@gmail.com", "tier": "free", "ccu_balance": 0.0},
            {"account": "pro1@gmail.com", "tier": "pro", "ccu_balance": 100.0},
        ]
        self.fail_account_on_step = fail_account_on_step or {}
        self.lock = threading.Lock()
        self.keepalive_calls: List[str] = []
        self.stop_calls: List[Dict[str, Any]] = []
        self.uploaded: Dict[str, bytes] = {}
        self.exec_specs: List[Dict[str, Any]] = []

    def health_check(self) -> Dict[str, Any]:
        return {"ok": True, "mode": "fake_test", "bridge_home": "/fake"}

    def list_accounts(self, refresh_usage: bool = False) -> Dict[str, Any]:
        return {"accounts": self._accounts, "default_account": self._accounts[0]["account"]}

    def list_runtimes(self, account: Optional[str] = None, sync_remote: bool = True) -> Dict[str, Any]:
        return {"runtimes": []}

    def login_start(self, account_hint: Optional[str] = None, label: Optional[str] = None) -> Dict[str, Any]:
        return {"flow_id": "flow_1", "auth_url": "https://accounts.google.com/o/oauth2/auth"}

    def login_finish(self, *, flow_id: str, code: str, account: Optional[str] = None, label: Optional[str] = None) -> Dict[str, Any]:
        return {"account": account or "new_acc", "tier": "free"}

    def exec_code(
        self,
        *,
        account: str,
        session_name: str,
        code: str,
        gpu: Optional[str] = None,
        high_mem: bool = False,
        auto_create: bool = True,
        timeout_sec: float = 180.0,
    ) -> Dict[str, Any]:
        if "/content/h3_ka" in code:
            with self.lock:
                self.keepalive_calls.append(account)
            return {"stdout": "ka_ok\n"}

        if "status.json" in code and "pid_alive" in code:
            for remote_k, target_acct in self.fail_account_on_step.items():
                if remote_k in code and account == target_acct:
                    raise BridgeAdapterError("503 Service Unavailable", code="503")
            return {"stdout": json.dumps({"stage": "done", "message": "done_ok", "pid_alive": True}) + "\n"}

        if "subprocess.Popen" in code:
            for remote_k, target_acct in self.fail_account_on_step.items():
                if remote_k in code and account == target_acct:
                    raise BridgeAdapterError("503 TooManyAssignments", code="503")
            return {"stdout": json.dumps({"pid": 12345, "poll": None}) + "\n"}

        return {"stdout": "ready\n"}

    def upload_file(self, *, account: str, session_name: str, local_path: str, remote_path: str) -> Dict[str, Any]:
        raw = Path(local_path).read_bytes()
        with self.lock:
            self.uploaded[f"{account}:{remote_path}"] = raw
            if remote_path.endswith("/spec.json"):
                self.exec_specs.append(json.loads(raw.decode("utf-8")))
        return {"ok": True}

    def download_file(self, *, account: str, session_name: str, remote_path: str, local_path: str) -> Dict[str, Any]:
        out = Path(local_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(self.sample_mp4_bytes)
        return {"ok": True}

    def stop_runtime(
        self,
        *,
        account: str,
        session_name: Optional[str] = None,
        stop_all_for_account: bool = False,
    ) -> Dict[str, Any]:
        with self.lock:
            self.stop_calls.append({
                "account": account,
                "session_name": session_name,
                "stop_all_for_account": stop_all_for_account,
            })
        return {"ok": True}


class ColabMiniMaxH3GuiTests(unittest.TestCase):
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

    def test_vbs_pure_ascii_and_python_compile(self) -> None:
        vbs_bytes = (TOOL_ROOT / "run-gui.vbs").read_bytes()
        self.assertFalse(vbs_bytes.startswith(b"\xef\xbb\xbf"), "run-gui.vbs must not contain UTF-8 BOM")
        self.assertTrue(all(b < 128 for b in vbs_bytes), "run-gui.vbs must be pure ASCII")
        for py_file in (TOOL_ROOT / "src").glob("*.py"):
            py_compile.compile(str(py_file), doraise=True)

    def test_bridge_adapter_dual_mode_resolution(self) -> None:
        cur = ColabBridgeAdapter(base_dir=TOOL_ROOT).resolve_runtime_paths()
        self.assertTrue(cur["ok"])
        self.assertIn(cur["mode"], {"workspace_shared", "portable_standalone"})

        with tempfile.TemporaryDirectory() as td:
            ws_root = Path(td) / "ws"
            ws_app = ws_root / "colab-minimax-h3-gui"
            ws_bridge = ws_root / "colab-bridge"
            ws_bridge_src = ws_bridge / "src"
            ws_app.mkdir(parents=True, exist_ok=True)
            ws_bridge_src.mkdir(parents=True, exist_ok=True)
            for rel_py in (".venv/Scripts/python.exe", ".venv/bin/python"):
                p_py = ws_bridge / rel_py
                p_py.parent.mkdir(parents=True, exist_ok=True)
                p_py.write_text("", encoding="utf-8")
            shared = ColabBridgeAdapter(base_dir=ws_app).resolve_runtime_paths()
            self.assertTrue(shared["ok"])
            self.assertEqual(shared["mode"], "workspace_shared")
            self.assertEqual(shared["src_dir"], ws_bridge_src.resolve())

            portable_root = Path(td) / "nest" / "h3-portable"
            vendor_src = portable_root / "vendor" / "colab-bridge" / "src"
            vendor_src.mkdir(parents=True, exist_ok=True)
            resolved = ColabBridgeAdapter(base_dir=portable_root).resolve_runtime_paths()
            self.assertTrue(resolved["ok"])
            self.assertEqual(resolved["mode"], "portable_standalone")
            self.assertEqual(resolved["src_dir"], vendor_src.resolve())
            self.assertEqual(resolved["home_dir"], (portable_root / "data" / "standalone-bridge").resolve())

    def test_resolve_hardware_profile_matrix(self) -> None:
        t4_free = resolve_hardware_profile("Tesla T4", 15360, 12.7, 7)
        self.assertTrue(t4_free["supported"])
        self.assertEqual(t4_free["profile"], 5)
        self.assertEqual(t4_free["precision"], "fp16")

        t4_hm = resolve_hardware_profile("Tesla T4", 15360, 51.0, 7)
        self.assertEqual(t4_hm["profile"], 4)
        self.assertEqual(t4_hm["preload_mb"], 6000)

        l4 = resolve_hardware_profile("NVIDIA L4", 23040, 53.0, 8)
        self.assertEqual(l4["profile"], 4)
        self.assertEqual(l4["preload_mb"], 12000)
        self.assertEqual(l4["precision"], "bf16")

        a100 = resolve_hardware_profile("NVIDIA A100-SXM4-40GB", 40960, 83.0, 8)
        self.assertEqual(a100["profile"], 3)
        self.assertEqual(a100["preload_mb"], 24000)

        h100 = resolve_hardware_profile("NVIDIA H100 80GB HBM3", 81559, 160.0, 9)
        self.assertEqual(h100["profile"], 1)
        self.assertEqual(h100["preload_mb"], 0)

        g4 = resolve_hardware_profile("NVIDIA RTX PRO 6000 Blackwell", 97000, 120.0, 10)
        self.assertEqual(g4["profile"], 1)

        cpu = resolve_hardware_profile("", 0, 12.0, has_tpu=False)
        self.assertFalse(cpu["supported"])
        tpu = resolve_hardware_profile("", 0, 330.0, has_tpu=True)
        self.assertFalse(tpu["supported"])

        guarded, hit = guard_prompt_text("少女骑马驰骋")
        self.assertTrue(hit)
        self.assertIn("solo human subject only", guarded)

    def test_free_vs_pro_strict_isolation(self) -> None:
        tiers = {"free1": "free", "pro1": "pro"}
        ok_free = validate_mode_and_accounts(
            mode="free", accounts=["free1"], account_tiers=tiers, gpu="H100", high_mem=True
        )
        self.assertEqual(ok_free["gpu"], "T4")
        self.assertFalse(ok_free["high_mem"])

        with self.assertRaises(ValueError):
            validate_mode_and_accounts(mode="free", accounts=["pro1"], account_tiers=tiers, gpu="T4")
        with self.assertRaises(ValueError):
            validate_mode_and_accounts(mode="pro", accounts=["free1"], account_tiers=tiers, gpu="L4")
        with self.assertRaises(ValueError):
            validate_mode_and_accounts(mode="pro", accounts=["pro1"], account_tiers=tiers, gpu="TPU")

    def test_ffmpeg_media_pipeline_and_zero_locks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            c1 = root / "c1.mp4"
            c2 = root / "c2.mp4"
            _make_sample_mp4(c1, color="red", duration_sec=2.0)
            _make_sample_mp4(c2, color="blue", duration_sec=2.0)

            frames = extract_preview_frames(c1, root / "prev", count=4)
            self.assertEqual(len(frames), 4)
            for f in frames:
                self.assertTrue(Path(f["path"]).is_file())

            last_png = extract_last_frame(c1, root / "last.png")
            self.assertTrue(last_png.is_file())

            wav32 = convert_audio_to_wav32k(self.sample_wav, root / "bgm32.wav")
            sliced = slice_audio_wav(wav32, root / "slice.wav", 0.0, 2.5)
            self.assertTrue(sliced.is_file())

            merged_nat = merge_acts_seamless([c1, c2], root / "merged_nat.mp4", target_seconds=4)
            merged_bgm = merge_acts_seamless([c1, c2], root / "merged_bgm.mp4", target_seconds=4, full_bgm_wav=wav32)
            self.assertTrue(probe_media(merged_nat)["ok"])
            self.assertTrue(probe_media(merged_bgm)["ok"])

            # Verify Windows file handles are fully released immediately after operations
            c1.unlink()
            c2.unlink()

    def _wait_until(self, pred, timeout: float = 15.0) -> Any:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            val = pred()
            if val:
                return val
            time.sleep(0.05)
        raise AssertionError("Timed out waiting for async job state")

    def test_two_phase_free_keepalive_and_failover(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            adapter = FakeAdapter(
                sample_mp4_bytes=self.sample_mp4_bytes,
                fail_account_on_step={"act_02": "free1@gmail.com"},
            )
            mgr = H3JobManager(
                adapter=adapter,
                jobs_dir=Path(td) / "jobs",
                heartbeat_interval_sec=0.06,
                free_wait_keepalive_max_sec=5.0,
            )
            try:
                job = mgr.create_and_start_job(
                    mode="free",
                    accounts=["free1@gmail.com", "free2@gmail.com"],
                    account_tiers={"free1@gmail.com": "free", "free2@gmail.com": "free"},
                    gpu="T4",
                    high_mem=False,
                    duration_sec=30,
                    preset_key="speed",
                    scene_lock="现代动漫赛璐璐少女在舞台中央",
                    acts=["第1幕抬手", "第2幕转身", "第3幕", "第4幕"],
                    skip_audition=False,
                )
                jid = job["job_id"]
                st_wait = self._wait_until(lambda: mgr.get_job(jid)["state"] == "awaiting_anchor")
                self.assertTrue(st_wait)
                # Let Free 150s keepalive ping fire at least once
                self._wait_until(lambda: len(adapter.keepalive_calls) >= 1)

                mgr.continue_production(jid, anchor_choice="cand_2")
                done_job = self._wait_until(
                    lambda: (j := mgr.get_job(jid)) if mgr.get_job(jid)["state"] == "completed" else None
                )
                self.assertEqual(done_job["acts"][0]["account"], "free1@gmail.com")
                self.assertEqual(done_job["acts"][1]["account"], "free2@gmail.com")
                self.assertTrue(Path(done_job["final_output"]["path"]).is_file())
            finally:
                mgr.shutdown()

    def test_pro_idle_autostop_and_production_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            adapter = FakeAdapter(sample_mp4_bytes=self.sample_mp4_bytes)
            mgr = H3JobManager(
                adapter=adapter,
                jobs_dir=Path(td) / "jobs",
                heartbeat_interval_sec=0.05,
                pro_audition_idle_stop_sec=0.22,
            )
            try:
                job = mgr.create_and_start_job(
                    mode="pro",
                    accounts=["pro1@gmail.com"],
                    account_tiers={"pro1@gmail.com": "pro"},
                    gpu="L4",
                    high_mem=True,
                    duration_sec=15,
                    preset_key="balanced",
                    scene_lock="少女站在阳光咖啡馆窗前",
                    acts=["轻抿咖啡"],
                    skip_audition=False,
                )
                jid = job["job_id"]
                self._wait_until(lambda: mgr.get_job(jid)["state"] == "awaiting_anchor")
                # Wait for 3-minute (shortened 0.22s) Pro auto-stop to fire
                self._wait_until(lambda: len(adapter.stop_calls) >= 1)

                mgr.continue_production(jid, anchor_choice="cand_1")
                self._wait_until(lambda: mgr.get_job(jid)["state"] == "completed")
                self.assertGreaterEqual(len(adapter.stop_calls), 2)
            finally:
                mgr.shutdown()

    def test_skip_audition_with_user_ref_and_checkpoint_resume(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            adapter = FakeAdapter(sample_mp4_bytes=self.sample_mp4_bytes)
            mgr = H3JobManager(
                adapter=adapter,
                jobs_dir=Path(td) / "jobs",
                heartbeat_interval_sec=0.05,
            )
            try:
                ref_bytes = _make_sample_png_bytes()
                job = mgr.create_and_start_job(
                    mode="free",
                    accounts=["free1@gmail.com"],
                    account_tiers={"free1@gmail.com": "free"},
                    gpu="T4",
                    high_mem=False,
                    duration_sec=15,
                    preset_key="speed",
                    scene_lock="穿红裙的少女在花海微笑",
                    acts=["张开双臂转圈"],
                    skip_audition=True,
                    user_ref=("hero.png", ref_bytes),
                )
                jid = job["job_id"]
                done_job = self._wait_until(lambda: (j := mgr.get_job(jid)) if mgr.get_job(jid)["state"] == "completed" else None)
                self.assertEqual(done_job["phase"], "production")
                self.assertEqual(done_job["anchor_choice"], "user_ref")

                # Test checkpoint resume preserves act_01 and finishes remaining act_02 without re-running act_01
                paused_id = "20261202_resume01"
                paused_dir = Path(td) / "jobs" / paused_id
                for sub in ("input", "audition", "acts/speed", "acts_previews", "output"):
                    (paused_dir / sub).mkdir(parents=True, exist_ok=True)
                anc = paused_dir / "input" / "anchor_ref.png"
                anc.write_bytes(ref_bytes)
                act1 = paused_dir / "acts" / "speed" / "act_01.mp4"
                act1.write_bytes(self.sample_mp4_bytes)
                (paused_dir / "job.json").write_text(
                    json.dumps({
                        "job_id": paused_id,
                        "title": "resume_test",
                        "created_at": "2026-12-02 09:00:00",
                        "updated_at": "2026-12-02 09:00:00",
                        "phase": "production",
                        "state": "running",
                        "progress_pct": 50.0,
                        "status_text": "paused",
                        "mode": "free",
                        "accounts": ["free1@gmail.com"],
                        "account_tiers": {"free1@gmail.com": "free"},
                        "gpu": "T4",
                        "high_mem": False,
                        "duration_sec": 30,
                        "num_acts": 2,
                        "frames_per_act": 360,
                        "preset_key": "speed",
                        "preset_label": "快速",
                        "scene_lock": "测试场景",
                        "acts_prompt": ["动作1", "动作2", "动作3", "动作4"],
                        "soundscape": "",
                        "seed": 42,
                        "skip_audition": True,
                        "user_ref_path": str(anc),
                        "bgm_wav_path": "",
                        "anchor_ref_path": str(anc),
                        "anchor_choice": "user_ref",
                        "audition": {},
                        "acts": [
                            {"act_index": 1, "status": "completed", "account": "free1@gmail.com", "duration_sec": 2.0, "mp4_path": str(act1), "previews": [], "message": "ok"},
                            {"act_index": 2, "status": "pending", "account": "", "duration_sec": 0.0, "mp4_path": "", "previews": [], "message": ""},
                        ],
                        "final_output": None,
                        "active_runtime": None,
                        "touched_sessions": {},
                        "keepalive": {"active": False, "count": 0, "last_at": ""},
                        "pro_countdown_sec": 0,
                        "logs": [],
                        "error": None,
                    }),
                    encoding="utf-8",
                )
            finally:
                mgr.shutdown()

            # Reload from disk into fresh manager -> should detect state=="running" and flip to "paused"
            mgr2 = H3JobManager(adapter=adapter, jobs_dir=Path(td) / "jobs", heartbeat_interval_sec=0.05)
            try:
                loaded = mgr2.get_job(paused_id)
                self.assertEqual(loaded["state"], "paused")
                mgr2.resume_job(paused_id)
                resumed = self._wait_until(lambda: (j := mgr2.get_job(paused_id)) if mgr2.get_job(paused_id)["state"] == "completed" else None)
                self.assertTrue(Path(resumed["final_output"]["path"]).is_file())
                self.assertTrue(any("自动跳过" in line for line in resumed.get("logs", [])), resumed.get("logs"))
            finally:
                mgr2.shutdown()

    def test_corrupted_job_json_backup_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            jf = Path(td) / "job.json"
            jf.write_text("{broken json", encoding="utf-8")
            res = safe_read_json(jf)
            self.assertIsNone(res)
            backups = list(Path(td).glob("job.json.corrupted.*"))
            self.assertEqual(len(backups), 1)

    def test_fastapi_routes_and_security_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            adapter = FakeAdapter(sample_mp4_bytes=self.sample_mp4_bytes)
            app = create_app(
                config_override={"jobs_dir": str(Path(td) / "jobs"), "heartbeat_interval_sec": 0.05},
                adapter_override=adapter,
            )
            with TestClient(app) as client:
                h = client.get("/api/health").json()
                self.assertTrue(h["ok"])
                self.assertEqual(h["app"], "colab-minimax-h3-gui")

                presets = client.get("/api/presets").json()
                self.assertIn("balanced", presets["presets"])
                self.assertIn("H100", presets["pro_gpus"])
                self.assertIn("balanced_15m", presets["wait_policies"])

                self.assertEqual(client.post("/api/jobs/nonexistent_id/retry-now").status_code, 404)

                acc = client.get("/api/accounts?refresh=true").json()
                self.assertEqual(len(acc["accounts"]), 3)
                self.assertTrue(acc.get("refreshed_at"))

                orig_rt = adapter.list_runtimes
                adapter.list_runtimes = lambda *a, **kw: (_ for _ in ()).throw(BridgeAdapterError("rt sync timeout"))
                try:
                    degraded = client.get("/api/accounts?refresh=true").json()
                    self.assertTrue(degraded["ok"])
                    self.assertIn("rt sync timeout", degraded["warning"])
                    self.assertEqual(len(degraded["accounts"]), 3)
                finally:
                    adapter.list_runtimes = orig_rt

                # Reject mixing Pro account into Free mode
                bad_tier = client.post(
                    "/api/jobs",
                    data={
                        "mode": "free",
                        "accounts_json": json.dumps(["pro1@gmail.com"]),
                        "account_tiers_json": json.dumps({"pro1@gmail.com": "pro"}),
                        "gpu": "T4",
                        "duration_sec": "15",
                        "preset_key": "balanced",
                        "scene_lock": "测试角色",
                        "acts_json": json.dumps(["动作1"]),
                    },
                )
                self.assertEqual(bad_tier.status_code, 400)

                # Reject skip_audition without uploaded ref image
                bad_skip = client.post(
                    "/api/jobs",
                    data={
                        "mode": "free",
                        "accounts_json": json.dumps(["free1@gmail.com"]),
                        "account_tiers_json": json.dumps({"free1@gmail.com": "free"}),
                        "gpu": "T4",
                        "duration_sec": "15",
                        "preset_key": "balanced",
                        "scene_lock": "测试角色",
                        "acts_json": json.dumps(["动作1"]),
                        "skip_audition": "true",
                    },
                )
                self.assertEqual(bad_skip.status_code, 400)

                # Valid job submission -> audition wait -> path traversal block check
                ok_res = client.post(
                    "/api/jobs",
                    data={
                        "mode": "free",
                        "accounts_json": json.dumps(["free1@gmail.com"]),
                        "account_tiers_json": json.dumps({"free1@gmail.com": "free"}),
                        "gpu": "T4",
                        "duration_sec": "5",
                        "preset_key": "speed",
                        "scene_lock": "橙色双马尾动漫少女在舞台中央",
                        "acts_json": json.dumps(["热身挥手"]),
                    },
                )
                self.assertEqual(ok_res.status_code, 200)
                jid = ok_res.json()["job"]["job_id"]

                trav = client.get(f"/api/jobs/{jid}/files/output/..%2F..%2Fjob.json")
                self.assertEqual(trav.status_code, 404)

                self.assertEqual(client.post(f"/api/jobs/{jid}/retry-now").status_code, 200)
                client.post(f"/api/jobs/{jid}/cancel")
            app.state.job_mgr.shutdown()

    def test_free_t4_multi_round_preemption_and_quota_cooldown(self) -> None:
        class _PreemptAdapter(FakeAdapter):
            def __init__(self, sample_mp4_bytes: bytes) -> None:
                super().__init__(sample_mp4_bytes=sample_mp4_bytes)
                self.assign_calls: List[str] = []

            def exec_code(self, *, account: str, session_name: str, code: str, gpu=None, high_mem=False, auto_create=True, timeout_sec=180.0):
                if auto_create and "pathlib.Path('/content/h3_bin').mkdir" in code:
                    with self.lock:
                        self.assign_calls.append(account)
                        n_free1 = sum(1 for a in self.assign_calls if a == "free1@gmail.com")
                    if account == "free1@gmail.com" and n_free1 == 1:
                        raise BridgeAdapterError("503 Service Unavailable", code="503")
                    if account == "free2@gmail.com":
                        raise BridgeAdapterError("429 Usage limit exceeded", code="QUOTA_EXCEEDED")
                    return {"stdout": "ready\n"}
                return super().exec_code(
                    account=account, session_name=session_name, code=code,
                    gpu=gpu, high_mem=high_mem, auto_create=auto_create, timeout_sec=timeout_sec,
                )

        with tempfile.TemporaryDirectory() as td:
            adapter = _PreemptAdapter(self.sample_mp4_bytes)
            mgr = H3JobManager(
                adapter=adapter,
                jobs_dir=Path(td) / "jobs",
                heartbeat_interval_sec=0.05,
                t4_retry_schedule_sec=(0.25, 0.25),
                t4_stagger_sec=0.02,
                t4_quota_cooldown_sec=30.0,
            )
            try:
                job = mgr.create_and_start_job(
                    mode="free",
                    accounts=["free1@gmail.com", "free2@gmail.com"],
                    account_tiers={"free1@gmail.com": "free", "free2@gmail.com": "free"},
                    gpu="T4",
                    high_mem=False,
                    duration_sec=5,
                    preset_key="speed",
                    scene_lock="舞台动漫少女",
                    acts=["热身挥手"],
                    wait_policy="balanced_15m",
                )
                jid = job["job_id"]
                self._wait_until(lambda: mgr.get_job(jid)["state"] == "waiting_gpu")
                mgr.trigger_retry_now(jid)
                waited = self._wait_until(lambda: mgr.get_job(jid)["state"] == "awaiting_anchor")
                self.assertTrue(waited)
                # free2 was put on long quota cooldown after round 1 and not spammed in round 2
                self.assertEqual(adapter.assign_calls.count("free2@gmail.com"), 1)
                self.assertGreaterEqual(adapter.assign_calls.count("free1@gmail.com"), 2)
            finally:
                mgr.shutdown()

    def test_free_t4_race_loser_refund_and_warm_reuse(self) -> None:
        class _DualWinAdapter(FakeAdapter):
            def __init__(self, sample_mp4_bytes: bytes) -> None:
                super().__init__(sample_mp4_bytes=sample_mp4_bytes)
                self.both_barrier = threading.Barrier(2, timeout=2.0)

            def exec_code(self, *, account: str, session_name: str, code: str, gpu=None, high_mem=False, auto_create=True, timeout_sec=180.0):
                if auto_create and "pathlib.Path('/content/h3_bin').mkdir" in code:
                    with self.lock:
                        pass
                    self.both_barrier.wait()
                    return {"stdout": "ready\n"}
                return super().exec_code(
                    account=account, session_name=session_name, code=code,
                    gpu=gpu, high_mem=high_mem, auto_create=auto_create, timeout_sec=timeout_sec,
                )

        with tempfile.TemporaryDirectory() as td:
            adapter = _DualWinAdapter(self.sample_mp4_bytes)
            mgr = H3JobManager(
                adapter=adapter,
                jobs_dir=Path(td) / "jobs",
                heartbeat_interval_sec=0.05,
                t4_stagger_sec=0.0,
            )
            try:
                job = mgr.create_and_start_job(
                    mode="free",
                    accounts=["free1@gmail.com", "free2@gmail.com"],
                    account_tiers={"free1@gmail.com": "free", "free2@gmail.com": "free"},
                    gpu="T4",
                    high_mem=False,
                    duration_sec=5,
                    preset_key="speed",
                    scene_lock="舞台动漫少女",
                    acts=["热身挥手"],
                )
                self._wait_until(lambda: mgr.get_job(job["job_id"])["state"] == "awaiting_anchor")
                self._wait_until(lambda: len(adapter.stop_calls) == 1)
            finally:
                mgr.shutdown()

        # Verify warm T4 runtime discovered via list_runtimes bypasses auto_create assign completely
        class _WarmReuseAdapter(FakeAdapter):
            def __init__(self, sample_mp4_bytes: bytes) -> None:
                super().__init__(sample_mp4_bytes=sample_mp4_bytes)
                self.auto_creates = 0

            def list_runtimes(self, account: Optional[str] = None, sync_remote: bool = True) -> Dict[str, Any]:
                return {
                    "runtimes": [{
                        "account": "free2@gmail.com",
                        "session_name": "h3-warm-existing",
                        "hardware": "T4",
                    }]
                }

            def exec_code(self, *, account: str, session_name: str, code: str, gpu=None, high_mem=False, auto_create=True, timeout_sec=180.0):
                if auto_create:
                    self.auto_creates += 1
                return super().exec_code(
                    account=account, session_name=session_name, code=code,
                    gpu=gpu, high_mem=high_mem, auto_create=auto_create, timeout_sec=timeout_sec,
                )

        with tempfile.TemporaryDirectory() as td:
            warm_adapter = _WarmReuseAdapter(self.sample_mp4_bytes)
            mgr2 = H3JobManager(adapter=warm_adapter, jobs_dir=Path(td) / "jobs", heartbeat_interval_sec=0.05)
            try:
                job2 = mgr2.create_and_start_job(
                    mode="free",
                    accounts=["free1@gmail.com", "free2@gmail.com"],
                    account_tiers={"free1@gmail.com": "free", "free2@gmail.com": "free"},
                    gpu="T4",
                    high_mem=False,
                    duration_sec=5,
                    preset_key="speed",
                    scene_lock="舞台动漫少女",
                    acts=["热身挥手"],
                )
                self._wait_until(lambda: mgr2.get_job(job2["job_id"])["state"] == "awaiting_anchor")
                self.assertEqual(warm_adapter.auto_creates, 0)
            finally:
                mgr2.shutdown()

    def test_account_conflict_409_prompt_and_force_interrupt_handoff(self) -> None:
        class _ConflictAdapter(FakeAdapter):
            def __init__(self, sample_mp4_bytes: bytes) -> None:
                super().__init__(sample_mp4_bytes=sample_mp4_bytes)
                self.auto_creates = 0
                self.external_unmanaged = False
                self.cleanup_pings = 0

            def list_runtimes(self, account: Optional[str] = None, sync_remote: bool = True) -> Dict[str, Any]:
                if self.external_unmanaged:
                    return {
                        "runtimes": [{
                            "account": "free1@gmail.com",
                            "session_name": None,
                            "managed": False,
                            "hardware": "T4",
                        }]
                    }
                return {"runtimes": []}

            def exec_code(self, *, account: str, session_name: str, code: str, gpu=None, high_mem=False, auto_create=True, timeout_sec=180.0):
                if auto_create and "pathlib.Path('/content/h3_bin').mkdir" in code:
                    self.auto_creates += 1
                if not auto_create and "remote_worker.py" in code and "signal.SIGKILL" in code:
                    self.cleanup_pings += 1
                    return {"stdout": "ready\n"}
                return super().exec_code(
                    account=account, session_name=session_name, code=code,
                    gpu=gpu, high_mem=high_mem, auto_create=auto_create, timeout_sec=timeout_sec,
                )

        with tempfile.TemporaryDirectory() as td:
            adapter = _ConflictAdapter(self.sample_mp4_bytes)
            app = create_app(
                config_override={"jobs_dir": str(Path(td) / "jobs"), "heartbeat_interval_sec": 0.05},
                adapter_override=adapter,
            )
            try:
                with TestClient(app) as client:
                    form_base = {
                        "mode": "free",
                        "accounts_json": json.dumps(["free1@gmail.com"]),
                        "account_tiers_json": json.dumps({"free1@gmail.com": "free"}),
                        "gpu": "T4",
                        "duration_sec": "5",
                        "preset_key": "speed",
                        "scene_lock": "动漫少女在舞台中央",
                        "acts_json": json.dumps(["热身"]),
                    }
                    r1 = client.post("/api/jobs", data=form_base)
                    self.assertEqual(r1.status_code, 200)
                    jid1 = r1.json()["job"]["job_id"]
                    self._wait_until(lambda: app.state.job_mgr.get_job(jid1)["state"] == "awaiting_anchor")
                    self.assertEqual(adapter.auto_creates, 1)

                    # Second job on same account without force_interrupt -> 409 ACCOUNT_BUSY
                    r2 = client.post("/api/jobs", data=form_base)
                    self.assertEqual(r2.status_code, 409)
                    body2 = r2.json()
                    self.assertEqual(body2["code"], "ACCOUNT_BUSY")
                    self.assertEqual(body2["conflicts"][0]["job_id"], jid1)
                    self.assertEqual(app.state.job_mgr.get_job(jid1)["state"], "awaiting_anchor")

                    # Confirm force_interrupt -> cancels jid1 cleanly & hands off warm T4 without second assign
                    r3 = client.post("/api/jobs", data={**form_base, "force_interrupt": "true"})
                    self.assertEqual(r3.status_code, 200)
                    jid2 = r3.json()["job"]["job_id"]
                    self.assertEqual(app.state.job_mgr.get_job(jid1)["state"], "cancelled")
                    self._wait_until(lambda: app.state.job_mgr.get_job(jid2)["state"] == "awaiting_anchor")
                    self.assertEqual(adapter.cleanup_pings, 1)
                    self.assertEqual(adapter.auto_creates, 1)

                    client.post(f"/api/jobs/{jid2}/cancel")

                    # External unmanaged Colab runtime also triggers 409 and gets stopped cleanly on force_interrupt
                    adapter.external_unmanaged = True
                    r4 = client.post("/api/jobs", data=form_base)
                    self.assertEqual(r4.status_code, 409)
                    r5 = client.post("/api/jobs", data={**form_base, "force_interrupt": "true"})
                    self.assertEqual(r5.status_code, 200)
                    self.assertTrue(any(c.get("stop_all_for_account") for c in adapter.stop_calls))
                    client.post(f"/api/jobs/{r5.json()['job']['job_id']}/cancel")
            finally:
                app.state.job_mgr.shutdown()

    def test_ckpt_download_progress_summary(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ckpts = Path(td) / "ckpts"
            dl_dir = ckpts / ".cache" / "huggingface" / "download" / "P-H3-Qwen3"
            dl_dir.mkdir(parents=True, exist_ok=True)
            (ckpts / "model.safetensors").write_bytes(b"0" * (4 * 1024 * 1024))
            inc = dl_dir / "part.incomplete"
            inc.write_bytes(b"0" * (2 * 1024 * 1024))

            summary, total_b = _summarize_ckpt_download(ckpts, prev_bytes=2 * 1024 * 1024, dt=2.0)
            self.assertIsNotNone(summary)
            assert summary is not None
            self.assertEqual(total_b, 6 * 1024 * 1024)
            self.assertIn("下载", summary)
            self.assertIn("2 MB", summary)

            inc.unlink()
            summary2, _ = _summarize_ckpt_download(ckpts, prev_bytes=0, dt=2.0)
            self.assertIsNone(summary2)

            p1 = _parse_stage_pct("", 10.0, 5 * 1024**3, has_incomplete=True)
            p2 = _parse_stage_pct("Loading model...", p1, 22 * 1024**3)
            p_enc = _parse_stage_pct("Encoding Text Prompt: 100%|██████████| 36/36", p2, 22 * 1024**3)
            self.assertLess(p_enc, 43.0)
            p3 = _parse_stage_pct("[2/6] Denoising | 3m 05s / 8m 31s", p_enc, 22 * 1024**3)
            p3b = _parse_stage_pct("H3 denoising: 50%|#####     | 3/6 [04:03<04:02]", p3, 22 * 1024**3)
            p4 = _parse_stage_pct("[24/84] VAE Decoding | 9m 01s / 10m 09s", p3b, 22 * 1024**3)
            p5 = _parse_stage_pct("[0/1] Decoding H3 Stereo Audio", p4, 22 * 1024**3)
            self.assertGreater(p2, p1)
            self.assertGreater(p3, p_enc)
            self.assertGreater(p3b, p3)
            self.assertGreater(p4, p3b)
            self.assertGreater(p5, p4)

    def test_live_preview_cooldown_order_and_audition_reuse(self) -> None:
        import base64
        from datetime import datetime, timedelta, timezone

        self.assertIn("quality_480p", PRESET_MAP)
        self.assertEqual(PRESET_MAP["quality_480p"]["steps"], 8)

        tiny_jpeg_b64 = base64.b64encode(b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xd9").decode("ascii")
        future_long = (datetime.now(timezone.utc) + timedelta(hours=3)).isoformat()
        future_short = (datetime.now(timezone.utc) + timedelta(minutes=20)).isoformat()

        class _PreviewCooldownAdapter(FakeAdapter):
            def __init__(self, mp4_bytes: bytes) -> None:
                super().__init__(sample_mp4_bytes=mp4_bytes)
                self.poll_ticks = 0
                self.launch_count = 0

            def list_accounts(self, *, refresh_usage: bool = False):
                return {
                    "accounts": [
                        {"account": "free_cool_long", "tier": "free", "cooldowns": {"T4": future_long}},
                        {"account": "free_cool_short", "tier": "free", "cooldowns": {"T4": future_short}},
                        {"account": "free_ready", "tier": "free", "cooldowns": {}},
                    ]
                }

            def exec_code(self, *, account: str, session_name: str, code: str, gpu=None, high_mem=False, auto_create=True, timeout_sec=180.0):
                if "remote_worker.py" in code and "--spec" in code:
                    self.launch_count += 1
                    return {"stdout": json.dumps({"pid": 123, "poll": None})}
                if "preview_b64" in code and "pid_alive" in code:
                    self.poll_ticks += 1
                    if self.poll_ticks == 1:
                        return {
                            "stdout": json.dumps({
                                "stage": "running",
                                "message": "去噪中 50%",
                                "step_pct": 50.0,
                                "pid_alive": True,
                                "preview_b64": tiny_jpeg_b64,
                                "preview_mtime": 1700000100.0,
                            })
                        }
                    return {"stdout": json.dumps({"stage": "done", "message": "done", "step_pct": 100.0, "pid_alive": False})}
                if "base64.b64encode(p.read_bytes())" in code:
                    return {"stdout": json.dumps({"b64": tiny_jpeg_b64, "mtime": 1700000200.0})}
                return super().exec_code(
                    account=account, session_name=session_name, code=code,
                    gpu=gpu, high_mem=high_mem, auto_create=auto_create, timeout_sec=timeout_sec,
                )

        with tempfile.TemporaryDirectory() as td:
            adapter = _PreviewCooldownAdapter(self.sample_mp4_bytes)
            app = create_app(
                config_override={"jobs_dir": str(Path(td) / "jobs"), "heartbeat_interval_sec": 0.05},
                adapter_override=adapter,
            )
            try:
                with TestClient(app) as client:
                    # 1. Health includes API version & build IDs
                    h = client.get("/api/health").json()
                    self.assertEqual(h["api_version"], 2)
                    self.assertTrue(h["build_id"])
                    self.assertEqual(h["build_id"], h["disk_build_id"])

                    # 2. Cooldown-aware account ordering: ready -> short cooldown -> long cooldown
                    ordered = app.state.job_mgr._ordered_accounts({
                        "accounts": ["free_cool_long", "free_cool_short", "free_ready"],
                        "active_runtime": None,
                    })
                    self.assertEqual(ordered, ["free_ready", "free_cool_short", "free_cool_long"])

                    # 3. Passive preview + 5s balanced audition reused on 5s balanced production
                    r = client.post(
                        "/api/jobs",
                        data={
                            "mode": "free",
                            "accounts_json": json.dumps(["free_ready"]),
                            "account_tiers_json": json.dumps({"free_ready": "free"}),
                            "gpu": "T4",
                            "duration_sec": "5",
                            "preset_key": "balanced",
                            "audition_preset": "balanced",
                            "auto_preview": "true",
                            "scene_lock": "动漫少女舞台",
                            "acts_json": json.dumps(["热身"]),
                        },
                    )
                    self.assertEqual(r.status_code, 200)
                    jid = r.json()["job"]["job_id"]
                    self._wait_until(lambda: app.state.job_mgr.get_job(jid)["state"] == "awaiting_anchor")
                    job = app.state.job_mgr.get_job(jid)
                    self.assertIn("/files/live/live_preview.jpg", job["live_preview_url"])
                    img_resp = client.get(f"/api/jobs/{jid}/files/live/live_preview.jpg")
                    self.assertEqual(img_resp.status_code, 200)
                    self.assertEqual(img_resp.content[:2], b"\xff\xd8")

                    # Toggle preview mode + active preview-now rate-limit test
                    pm = client.post(f"/api/jobs/{jid}/preview-mode", json={"auto_preview": False})
                    self.assertEqual(pm.status_code, 200)
                    self.assertFalse(app.state.job_mgr.get_job(jid)["auto_preview"])

                    with app.state.job_mgr._lock:
                        app.state.job_mgr._jobs[jid]["state"] = "running"
                    p_now1 = client.post(f"/api/jobs/{jid}/preview-now").json()
                    self.assertTrue(p_now1["ok"])
                    p_now2 = client.post(f"/api/jobs/{jid}/preview-now").json()
                    self.assertFalse(p_now2["ok"])
                    self.assertTrue(p_now2.get("rate_limited"))
                    with app.state.job_mgr._lock:
                        app.state.job_mgr._jobs[jid]["state"] = "awaiting_anchor"

                    # Continue 5s balanced -> should reuse audition MP4 without launching a 2nd remote clip
                    launches_before = adapter.launch_count
                    c_resp = client.post(f"/api/jobs/{jid}/continue", json={"anchor_choice": "cand_2"})
                    self.assertEqual(c_resp.status_code, 200)
                    self._wait_until(lambda: app.state.job_mgr.get_job(jid)["state"] == "completed")
                    self.assertEqual(adapter.launch_count, launches_before)
            finally:
                app.state.job_mgr.shutdown()

    def test_http_412_wait_prompt_and_force_interrupt_retry(self) -> None:
        class _Http412Adapter(FakeAdapter):
            def __init__(self, mp4_bytes: bytes) -> None:
                super().__init__(sample_mp4_bytes=mp4_bytes)
                self.cleared = False

            def exec_code(self, *, account: str, session_name: str, code: str, gpu=None, high_mem=False, auto_create=True, timeout_sec=180.0):
                if auto_create and not self.cleared:
                    raise BridgeAdapterError(
                        f"Account '{account}' has reached the maximum number of active Colab runtimes (HTTP 412).",
                        code="TOO_MANY_ASSIGNMENTS",
                    )
                return super().exec_code(
                    account=account, session_name=session_name, code=code,
                    gpu=gpu, high_mem=high_mem, auto_create=auto_create, timeout_sec=timeout_sec,
                )

            def stop_runtime(self, *, account: str, session_name: Optional[str] = None, stop_all_for_account: bool = False):
                if stop_all_for_account:
                    self.cleared = True
                return super().stop_runtime(account=account, session_name=session_name, stop_all_for_account=stop_all_for_account)

        with tempfile.TemporaryDirectory() as td:
            adapter = _Http412Adapter(self.sample_mp4_bytes)
            app = create_app(
                config_override={"jobs_dir": str(Path(td) / "jobs"), "heartbeat_interval_sec": 0.05},
                adapter_override=adapter,
            )
            app.state.job_mgr.t4_retry_schedule_sec = (10.0,)
            app.state.job_mgr.t4_stagger_sec = 0.0
            try:
                with TestClient(app) as client:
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
                            "scene_lock": "动漫少女舞台",
                            "acts_json": json.dumps(["热身"]),
                        },
                    )
                    self.assertEqual(r.status_code, 200)
                    jid = r.json()["job"]["job_id"]
                    self._wait_until(
                        lambda: app.state.job_mgr.get_job(jid)["state"] == "waiting_gpu"
                        and "free1@gmail.com" in (app.state.job_mgr.get_job(jid).get("gpu_wait") or {}).get("blocked_412_accounts", [])
                    )
                    retry_r = client.post(f"/api/jobs/{jid}/retry-now", json={"force_interrupt_412": True})
                    self.assertEqual(retry_r.status_code, 200)
                    self.assertEqual(retry_r.json()["stopped_accounts"], ["free1@gmail.com"])
                    self._wait_until(lambda: app.state.job_mgr.get_job(jid)["state"] == "awaiting_anchor")
                    self.assertTrue(any(c.get("stop_all_for_account") for c in adapter.stop_calls))
                    client.post(f"/api/jobs/{jid}/cancel")
            finally:
                app.state.job_mgr.shutdown()

    def test_timeout_assign_adopts_pending_t4_without_second_assign(self) -> None:
        class _TimeoutAdoptAdapter(FakeAdapter):
            def __init__(self, mp4_bytes: bytes) -> None:
                super().__init__(sample_mp4_bytes=mp4_bytes)
                self.assign_calls = 0
                self.adopt_calls = 0

            def exec_code(self, *, account: str, session_name: str, code: str, gpu=None, high_mem=False, auto_create=True, timeout_sec=180.0):
                if auto_create:
                    self.assign_calls += 1
                    if self.assign_calls == 1:
                        raise BridgeAdapterError(
                            "HTTPSConnectionPool(host='colab.research.google.com', port=443): Read timed out.",
                            code="RPC_TIMEOUT",
                        )
                    raise AssertionError("Should adopt timed-out T4 instead of firing a second assign!")
                return super().exec_code(
                    account=account, session_name=session_name, code=code,
                    gpu=gpu, high_mem=high_mem, auto_create=auto_create, timeout_sec=timeout_sec,
                )

            def adopt_runtime(self, *, account: str, session_name: str, gpu: str = "T4") -> Dict[str, Any]:
                self.adopt_calls += 1
                return {"ok": True, "adopted": True, "account": account, "session_name": session_name, "hardware": "T4"}

        with tempfile.TemporaryDirectory() as td:
            adapter = _TimeoutAdoptAdapter(self.sample_mp4_bytes)
            app = create_app(
                config_override={"jobs_dir": str(Path(td) / "jobs"), "heartbeat_interval_sec": 0.05},
                adapter_override=adapter,
            )
            app.state.job_mgr.t4_retry_schedule_sec = (0.05,)
            app.state.job_mgr.t4_stagger_sec = 0.0
            try:
                with TestClient(app) as client:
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
                            "scene_lock": "动漫少女舞台",
                            "acts_json": json.dumps(["热身"]),
                        },
                    )
                    self.assertEqual(r.status_code, 200)
                    jid = r.json()["job"]["job_id"]
                    self._wait_until(lambda: app.state.job_mgr.get_job(jid)["state"] == "awaiting_anchor")
                    self.assertEqual(adapter.assign_calls, 1)
                    self.assertGreaterEqual(adapter.adopt_calls, 1)
                    client.post(f"/api/jobs/{jid}/cancel")
            finally:
                app.state.job_mgr.shutdown()

    def test_poll_connection_lost_retries_without_relaunch(self) -> None:
        class _FlakyPollAdapter(FakeAdapter):
            def __init__(self, mp4_bytes: bytes) -> None:
                super().__init__(sample_mp4_bytes=mp4_bytes)
                self.launch_calls = 0
                self.poll_calls = 0

            def exec_code(self, *, account: str, session_name: str, code: str, gpu=None, high_mem=False, auto_create=True, timeout_sec=180.0):
                if "remote_worker.py" in code and "--spec" in code:
                    self.launch_calls += 1
                    if "reattached" not in code or "alive_pid" not in code:
                        raise AssertionError("launch_code must be idempotent with alive_pid reattach guard")
                    return {"stdout": json.dumps({"pid": 999, "poll": None, "reattached": False})}
                if "pid_alive" in code and "stat_p" in code:
                    self.poll_calls += 1
                    if self.poll_calls <= 3:
                        raise BridgeAdapterError("Connection was lost.", code="CONNECTION_LOST")
                    return {"stdout": json.dumps({"stage": "done", "message": "done", "step_pct": 100.0, "pid_alive": False})}
                return super().exec_code(
                    account=account, session_name=session_name, code=code,
                    gpu=gpu, high_mem=high_mem, auto_create=auto_create, timeout_sec=timeout_sec,
                )

        with tempfile.TemporaryDirectory() as td:
            adapter = _FlakyPollAdapter(self.sample_mp4_bytes)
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
                            "duration_sec": "5",
                            "preset_key": "speed",
                            "audition_preset": "speed",
                            "scene_lock": "动漫少女舞台",
                            "acts_json": json.dumps(["热身"]),
                        },
                    )
                    self.assertEqual(r.status_code, 200)
                    jid = r.json()["job"]["job_id"]
                    self._wait_until(lambda: app.state.job_mgr.get_job(jid)["state"] == "awaiting_anchor")
                    self.assertEqual(adapter.launch_calls, 1)
                    self.assertGreaterEqual(adapter.poll_calls, 4)
                    client.post(f"/api/jobs/{jid}/cancel")
            finally:
                app.state.job_mgr.shutdown()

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
                    # Simulate a hung Colab assign call; fast sibling must NOT block waiting for this!
                    self.hung_release.wait(timeout=3.0)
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

            # Session 1: user selects explicit Drive account "drive_alt", toggles check_updates=False, then safely exits
            adapter1 = _StickyDriveAdapter(self.sample_mp4_bytes)
            app1 = create_app(adapter_override=adapter1, config_file=cfg_file)
            try:
                with TestClient(app1) as c1:
                    r_pref = c1.post(
                        "/api/drive/preferences",
                        json={
                            "drive_cache_enabled": True,
                            "drive_cache_account": "drive_alt",
                            "drive_check_updates": False,
                        },
                    )
                    self.assertEqual(r_pref.status_code, 200)
                    self.assertEqual(r_pref.json()["drive_preferences"]["drive_cache_account"], "drive_alt")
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
                    self.assertEqual(dp.get("drive_cache_account"), "drive_alt")
                    self.assertEqual(dp.get("drive_cache_preferred"), "drive_alt")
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

                    # Verify L2 fallback to previously resolved account ("drive_main") even when UI asks "drive_alt"
                    out_mp4 = jobs_dir / jid / "acts" / "act_01.mp4"
                    ok_dl = app3.state.job_mgr._try_resume_clip_from_drive(
                        job_id=jid,
                        step_tag="act_01",
                        local_out_mp4=out_mp4,
                        cache_account="drive_alt",
                        fallback_accounts=["drive_main"],
                    )
                    self.assertTrue(ok_dl)
                    self.assertEqual(
                        [a for a, _ in adapter3.download_calls],
                        ["drive_alt", "drive_main"],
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


if __name__ == "__main__":
    unittest.main()
