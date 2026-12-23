from __future__ import annotations

import json
import py_compile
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
    subprocess.run(cmd, check=True, capture_output=True, creationflags=CREATE_NO_WINDOW, timeout=60)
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
    subprocess.run(cmd, check=True, capture_output=True, creationflags=CREATE_NO_WINDOW, timeout=60)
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
        shared = ColabBridgeAdapter(base_dir=TOOL_ROOT).resolve_runtime_paths()
        self.assertTrue(shared["ok"])
        if (TOOL_ROOT.parent / "colab-bridge" / "src").is_dir() and (
            (TOOL_ROOT.parent / "colab-bridge" / ".venv" / "Scripts" / "python.exe").is_file()
            or (TOOL_ROOT.parent / "colab-bridge" / ".venv" / "bin" / "python").is_file()
        ):
            self.assertEqual(shared["mode"], "workspace_shared")
        else:
            self.assertEqual(shared["mode"], "portable_standalone")

        with tempfile.TemporaryDirectory() as td:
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
        self.assertEqual(l4["device_tier"], "l4_24g")
        self.assertEqual(l4["profile"], 4)
        self.assertEqual(l4["preload_mb"], 0)
        self.assertEqual(l4["preload_mode"], "dynamic")
        self.assertEqual(l4["precision"], "bf16")

        a100_40g = resolve_hardware_profile("NVIDIA A100-SXM4-40GB", 40960, 83.0, 8)
        self.assertEqual(a100_40g["device_tier"], "a100_40g")
        self.assertEqual(a100_40g["profile"], 3)
        self.assertEqual(a100_40g["preload_mb"], 0)
        self.assertEqual(a100_40g["preload_mode"], "dynamic")
        self.assertEqual(a100_40g["precision"], "bf16")

        a100_80g = resolve_hardware_profile("NVIDIA A100-SXM4-80GB", 81920, 167.0, 8)
        self.assertEqual(a100_80g["device_tier"], "a100_80g")
        self.assertEqual(a100_80g["profile"], 1)
        self.assertEqual(a100_80g["preload_mb"], 0)
        self.assertEqual(a100_80g["preload_mode"], "dynamic")
        self.assertEqual(a100_80g["precision"], "bf16")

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
                pro_post_idle_stop_sec=0.15,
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
                self._wait_until(lambda: len(adapter.stop_calls) >= 2)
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
        class _SerialGrabAdapter(FakeAdapter):
            def __init__(self, sample_mp4_bytes: bytes) -> None:
                super().__init__(sample_mp4_bytes=sample_mp4_bytes)
                self.in_flight = 0
                self.max_in_flight = 0
                self.assign_order: List[str] = []

            def exec_code(self, *, account: str, session_name: str, code: str, gpu=None, high_mem=False, auto_create=True, timeout_sec=180.0):
                if auto_create and "pathlib.Path('/content/h3_bin').mkdir" in code:
                    with self.lock:
                        self.assign_order.append(account)
                        self.in_flight += 1
                        self.max_in_flight = max(self.max_in_flight, self.in_flight)
                    try:
                        time.sleep(0.05)
                        if account == "free1@gmail.com":
                            raise BridgeAdapterError("503 Service Unavailable", code="GPU_UNAVAILABLE")
                        return {"stdout": "ready\n"}
                    finally:
                        with self.lock:
                            self.in_flight -= 1
                return super().exec_code(
                    account=account, session_name=session_name, code=code,
                    gpu=gpu, high_mem=high_mem, auto_create=auto_create, timeout_sec=timeout_sec,
                )

        with tempfile.TemporaryDirectory() as td:
            adapter = _SerialGrabAdapter(self.sample_mp4_bytes)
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
                self.assertLessEqual(adapter.max_in_flight, 3, "Free T4 race must stay bounded (<=3)")
                self.assertEqual(set(adapter.assign_order), {"free1@gmail.com", "free2@gmail.com"})
                self.assertEqual(len(adapter.stop_calls), 0)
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


if __name__ == "__main__":
    unittest.main()
