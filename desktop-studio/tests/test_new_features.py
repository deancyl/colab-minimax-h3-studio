from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import job_manager as jm_mod
import main as main_mod
import remote_worker as rw_mod
import video_media as vm_mod


def _make_png_bytes(color: Tuple[int, int, int] = (200, 80, 40)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color).save(buf, format="PNG")
    return buf.getvalue()


class FakeAdapter:
    def __init__(self, accounts: Optional[List[Dict[str, Any]]] = None, runtimes: Optional[List[Dict[str, Any]]] = None):
        self.accounts = accounts or [
            {"account": "free_idle", "tier": "free"},
            {"account": "free_busy", "tier": "free"},
            {"account": "pro_main", "tier": "pro"},
        ]
        self.runtimes = list(runtimes or [])
        self.exec_calls: List[Dict[str, Any]] = []
        self.stop_calls: List[Dict[str, Any]] = []
        self.upload_calls: List[Dict[str, Any]] = []
        self.prewarm_poll_count = 0

    def health_check(self) -> Dict[str, Any]:
        return {"ok": True}

    def list_accounts(self, refresh_usage: bool = False) -> Dict[str, Any]:
        return {"accounts": list(self.accounts)}

    def list_runtimes(self, account: Optional[str] = None, sync_remote: bool = False) -> Dict[str, Any]:
        rts = list(self.runtimes)
        if account:
            rts = [r for r in rts if r.get("account") == account]
        return {"runtimes": rts}

    def prepare_drive_cache(self, **kwargs: Any) -> Dict[str, Any]:
        return {
            "ok": True,
            "enabled": True,
            "account": "drive_main",
            "access_token": "tok_fake",
            "ckpts_folder_id": "fld_ckpts",
            "allow_ckpt_cache": True,
            "storage_free_gb": 4800.0,
        }

    def upload_file(
        self,
        *,
        account: str,
        session_name: str,
        local_path: str,
        remote_path: str,
    ) -> Dict[str, Any]:
        self.upload_calls.append(
            {
                "account": account,
                "session_name": session_name,
                "local_path": local_path,
                "remote_path": remote_path,
            }
        )
        return {"ok": True}

    def exec_code(self, **kwargs: Any) -> Dict[str, Any]:
        self.exec_calls.append(dict(kwargs))
        code = str(kwargs.get("code") or "")
        if "LAUNCHED:" in code:
            return {"stdout": "LAUNCHED:4242\n"}
        if "prewarm_status.json" in code and "alive" in code:
            self.prewarm_poll_count += 1
            return {
                "stdout": json.dumps({
                    "alive": False,
                    "status": {
                        "stage": "done",
                        "step_pct": 85.0,
                        "message": "done",
                        "result": {"ok": True, "downloaded": ["a.safetensors"], "skipped": ["b.safetensors"]},
                    },
                })
            }
        if "drive_upload_status.json" in code and "alive" in code:
            return {
                "stdout": json.dumps({
                    "alive": False,
                    "status": {
                        "state": "done",
                        "result": {"ok": True, "uploaded": ["a.safetensors"], "skipped": 1, "bytes_uploaded": 1024, "avg_mbps": 50.0},
                    },
                })
            }
        return {"stdout": "ready\n"}

    def stop_runtime(self, **kwargs: Any) -> Dict[str, Any]:
        self.stop_calls.append(dict(kwargs))
        acct = kwargs.get("account")
        sess = kwargs.get("session_name")
        self.runtimes = [
            r for r in self.runtimes
            if not (r.get("account") == acct and (sess is None or r.get("session_name") == sess))
        ]
        return {"ok": True}


def _wait_for_state(mgr: jm_mod.H3JobManager, job_id: str, states: set, timeout: float = 5.0) -> Dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        j = mgr.get_job(job_id)
        if j and j.get("state") in states:
            return j
        time.sleep(0.03)
    return mgr.get_job(job_id) or {}


def test_pro_warm_lease_grace_period_and_auto_stop(tmp_path: Path):
    adapter = FakeAdapter()
    mgr = jm_mod.H3JobManager(
        adapter=adapter,
        jobs_dir=tmp_path / "jobs",
        pro_post_idle_stop_sec=0.35,
    )

    def _fake_clip(self, *, job_id, step_tag, spec, local_out_mp4, uploads, cancel_ev, progress_span=(0.0, 24.5)):
        local_out_mp4.parent.mkdir(parents=True, exist_ok=True)
        local_out_mp4.write_bytes(b"fake_mp4_data" * 100)
        self._record_touched_session(job_id, "pro_main", "h3-pro-warm01", "pro")
        return "pro_main", "h3-pro-warm01"

    def _fake_merge(act_paths, out_mp4, **kwargs):
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        out_mp4.write_bytes(b"merged_mp4" * 100)
        return out_mp4

    with (
        patch.object(jm_mod.H3JobManager, "_run_remote_single_clip", _fake_clip),
        patch.object(jm_mod, "merge_acts_seamless", _fake_merge),
        patch.object(jm_mod, "probe_media", return_value={"duration": 5.0, "width": 832, "height": 480}),
        patch.object(jm_mod, "extract_preview_frames", return_value=[]),
    ):
        job = mgr.create_and_start_job(
            mode="pro",
            accounts=["pro_main"],
            account_tiers={"pro_main": "pro"},
            gpu="A100",
            high_mem=True,
            duration_sec=5,
            preset_key="quality_480p",
            scene_lock="hero in neon city",
            acts=["walks forward"],
            skip_audition=True,
            drive_cache=False,
            user_ref=("hero.png", _make_png_bytes()),
        )
        done = _wait_for_state(mgr, job["job_id"], {"completed", "failed"})
        assert done["state"] == "completed"
        assert done["warm_lease"]["active"] is True
        assert done["warm_lease"]["account"] == "pro_main"
        assert done["warm_lease"]["session_name"] == "h3-pro-warm01"
        assert done["warm_lease"]["gpu"] == "A100"
        assert done["warm_lease"]["high_mem"] is True
        assert len(adapter.stop_calls) == 0

        time.sleep(0.65)
        after = mgr.get_job(job["job_id"])
        assert after["warm_lease"]["active"] is False
        assert after["warm_lease"]["remaining_sec"] == 0
        assert len(adapter.stop_calls) == 1
        assert adapter.stop_calls[0]["session_name"] == "h3-pro-warm01"
    mgr.shutdown()


def test_pro_warm_lease_reuse_handoff_and_manual_release(tmp_path: Path):
    adapter = FakeAdapter(
        runtimes=[{"account": "pro_main", "session_name": "h3-pro-warm02", "managed": True, "hardware": "A100"}]
    )
    mgr = jm_mod.H3JobManager(
        adapter=adapter,
        jobs_dir=tmp_path / "jobs",
        pro_post_idle_stop_sec=30.0,
    )

    seen_sessions: List[str] = []

    def _fake_clip(self, *, job_id, step_tag, spec, local_out_mp4, uploads, cancel_ev, progress_span=(0.0, 24.5)):
        j_cur = self.get_job(job_id) or {}
        rt = j_cur.get("active_runtime") or {}
        sess = str(rt.get("session_name") or "h3-pro-warm02")
        seen_sessions.append(sess)
        local_out_mp4.parent.mkdir(parents=True, exist_ok=True)
        local_out_mp4.write_bytes(b"fake_mp4_data" * 100)
        self._record_touched_session(job_id, "pro_main", sess, "pro")
        return "pro_main", sess

    def _fake_merge(act_paths, out_mp4, **kwargs):
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        out_mp4.write_bytes(b"merged_mp4" * 100)
        return out_mp4

    with (
        patch.object(jm_mod.H3JobManager, "_run_remote_single_clip", _fake_clip),
        patch.object(jm_mod, "merge_acts_seamless", _fake_merge),
        patch.object(jm_mod, "probe_media", return_value={"duration": 5.0, "width": 832, "height": 480}),
        patch.object(jm_mod, "extract_preview_frames", return_value=[]),
    ):
        j1 = mgr.create_and_start_job(
            mode="pro",
            accounts=["pro_main"],
            account_tiers={"pro_main": "pro"},
            gpu="A100",
            high_mem=False,
            duration_sec=5,
            preset_key="balanced",
            scene_lock="hero 1",
            acts=["dance"],
            skip_audition=True,
            drive_cache=False,
            force_interrupt=True,
            user_ref=("h1.png", _make_png_bytes()),
        )
        d1 = _wait_for_state(mgr, j1["job_id"], {"completed", "failed"})
        assert d1["state"] == "completed"
        assert d1["warm_lease"]["active"] is True

        adapter.runtimes = [{"account": "pro_main", "session_name": "h3-pro-warm02", "managed": True, "hardware": "A100"}]

        j2 = mgr.create_and_start_job(
            mode="pro",
            accounts=["pro_main"],
            account_tiers={"pro_main": "pro"},
            gpu="A100",
            high_mem=False,
            duration_sec=5,
            preset_key="balanced",
            scene_lock="hero 2",
            acts=["wave"],
            skip_audition=True,
            drive_cache=False,
            reuse_warm_job_id=j1["job_id"],
            user_ref=("h2.png", _make_png_bytes()),
        )
        d2 = _wait_for_state(mgr, j2["job_id"], {"completed", "failed"})
        assert d2["state"] == "completed"
        assert seen_sessions == ["h3-pro-warm02", "h3-pro-warm02"]

        d1_after = mgr.get_job(j1["job_id"])
        assert d1_after["warm_lease"]["active"] is False
        assert d1_after["warm_lease"]["handed_off_to"] == j2["job_id"]
        assert d2["warm_lease"]["active"] is True

        rel = mgr.release_job_runtime(j2["job_id"])
        assert rel["ok"] is True
        assert len(rel["stopped"]) == 1
        d2_rel = mgr.get_job(j2["job_id"])
        assert d2_rel["warm_lease"]["active"] is False
        assert d2_rel["active_runtime"] is None
    mgr.shutdown()


def test_resolve_prewarm_ckpt_targets_presets():
    a100_40g = rw_mod.resolve_prewarm_ckpt_targets("quality_480p", "A100", high_mem=False)
    rels_40 = [x["rel_path"] for x in a100_40g["items"]]
    assert "MiniMax-H3-Ref2VA-pruned_rank8_int8_convrot.safetensors" in rels_40
    assert "loras/minimax_h3_ref2va_pdd_8step_lora_bf16.safetensors" in rels_40
    assert "Qwen3-VL-32B-Instruct/qwen3vl-32B-MiniMax-H3-Q4_K_M.gguf" in rels_40
    assert "minimax_h3/MiniMax-H3-X2-Detail-v1_int8_convrot.safetensors" in rels_40
    assert "MiniMax-H3-audio_vae_fp32.safetensors" in rels_40

    a100_80g = rw_mod.resolve_prewarm_ckpt_targets("quality_480p", "A100", high_mem=True)
    rels_80 = [x["rel_path"] for x in a100_80g["items"]]
    assert "minimax_h3/MiniMax-H3-X2-Detail-v1.safetensors" in rels_80

    l4_q480 = rw_mod.resolve_prewarm_ckpt_targets("quality_480p", "L4", high_mem=False)
    rels_l4 = [x["rel_path"] for x in l4_q480["items"]]
    assert "MiniMax-H3-Ref2VA-HyperFlow-Flash-14B_int8_convrot.safetensors" in rels_l4
    assert "minimax_h3/MiniMax-H3-X2-Detail-v1_int8_convrot.safetensors" in rels_l4

    t4_base = rw_mod.resolve_prewarm_ckpt_targets("balanced", "T4", high_mem=False)
    rels_t4 = [x["rel_path"] for x in t4_base["items"]]
    assert "MiniMax-H3-FL2VA-HyperFlow-Flash-14B_int8_convrot.safetensors" in rels_t4
    assert "P-H3-Image-Qwen3-VL-4B/P-H3-Image-Qwen3-VL-4B_int8_convrot.safetensors" in rels_t4
    assert all(x["hf_url"].startswith("https://huggingface.co/DeepBeepMeep/MiniMax-H3/resolve/main/") for x in t4_base["items"])
    assert rw_mod._should_restore_for_task(
        "P-H3-Image-Qwen3-VL-4B/P-H3-Image-Qwen3-VL-4B_int8_convrot.safetensors",
        {"model_type": "minimax_h3_ref2va_hyperflow", "config": "distilled_4b,lower_ram,sol_int8"},
    ) is True


def test_start_drive_prewarm_job_uses_free_cpu_zero_ccu_and_stops(tmp_path: Path):
    adapter = FakeAdapter(
        runtimes=[{"account": "free_busy", "session_name": "other", "managed": True}]
    )
    app = main_mod.create_app(
        config_override={"jobs_dir": str(tmp_path / "jobs"), "pro_post_idle_stop_sec": 180},
        adapter_override=adapter,
    )
    app.state.job_mgr.drive_upload_poll_sec = 0.02
    client = TestClient(app)

    try:
        bad_resp = client.post("/api/drive/prewarm", json={"target_preset": "quality_480p", "target_gpu": "A100", "free_account": "pro_main"})
        assert bad_resp.status_code == 400

        resp = client.post("/api/drive/prewarm", json={"target_preset": "quality_480p", "target_gpu": "A100", "high_mem": False})
        assert resp.status_code == 200
        body = resp.json()
        assert body["ok"] is True
        job_id = body["job"]["job_id"]
        assert body["job"]["accounts"] == ["free_idle"]
        assert body["job"]["gpu"] == "CPU"
        assert body["job"]["high_mem"] is False

        done = _wait_for_state(app.state.job_mgr, job_id, {"completed", "failed"})
        assert done["state"] == "completed"
        app.state.job_mgr.shutdown()
        assert any(c.get("account") == "free_idle" and c.get("gpu") is None and c.get("high_mem") is False for c in adapter.exec_calls)
        assert any(c.get("account") == "free_idle" for c in adapter.stop_calls)
    finally:
        app.state.job_mgr.shutdown()


def test_extract_bridge_keyframes_and_wgp_image_end(tmp_path: Path):
    vid = tmp_path / "source.mp4"
    vid.write_bytes(b"fake_video")
    out_dir = tmp_path / "kfs"

    def _fake_cmd(cmd: List[str], timeout_sec: float = 180.0) -> str:
        Path(cmd[-1]).write_bytes(_make_png_bytes((30, 120, 210)))
        return ""

    with (
        patch.object(vm_mod, "_require_bins", return_value=("ffmpeg", "ffprobe")),
        patch.object(vm_mod, "probe_media", return_value={"duration": 10.0, "width": 1280, "height": 720}),
        patch.object(vm_mod, "_run_media_cmd", side_effect=_fake_cmd),
    ):
        res = vm_mod.extract_bridge_keyframes(vid, out_dir, count=3)
    assert res["duration_sec"] == 10.0
    assert res["count"] == 3
    assert [f["timestamp"] for f in res["frames"]] == [1.0, 5.0, 9.0]
    for f in res["frames"]:
        assert Path(f["path"]).is_file()

    hw_l4 = rw_mod.resolve_hardware_profile("NVIDIA L4", 23034, 53.0)
    task_bridge = rw_mod.build_wan2gp_task(
        scene_lock="cyberpunk street",
        action_text="hero walks across bridge",
        preset_key="balanced",
        num_frames=124,
        seed=2028,
        image_start="/content/kf1.png",
        image_end="/content/kf2.png",
        image_refs=["/content/kf1.png"],
        compute_mode="pro",
        hw=hw_l4,
    )
    assert task_bridge["image_start"] == "/content/kf1.png"
    assert task_bridge["image_end"] == "/content/kf2.png"
    assert task_bridge["image_refs"] == ["/content/kf1.png"]
    assert task_bridge["image_prompt_type"] == "SE"
    assert "fl2va" in task_bridge["model_type"]

    task_std = rw_mod.build_wan2gp_task(
        scene_lock="cyberpunk street",
        action_text="hero walks",
        preset_key="balanced",
        num_frames=124,
        seed=2028,
        image_start="/content/kf1.png",
        image_refs=["/content/kf1.png"],
        compute_mode="pro",
        hw=hw_l4,
    )
    assert "image_end" not in task_std
    assert task_std["image_prompt_type"] == "S"
    assert "ref2va" in task_std["model_type"]


def test_remix_api_extract_and_two_bridge_segments(tmp_path: Path):
    adapter = FakeAdapter()
    app = main_mod.create_app(
        config_override={"jobs_dir": str(tmp_path / "jobs"), "pro_post_idle_stop_sec": 0},
        adapter_override=adapter,
    )
    client = TestClient(app)

    def _fake_extract(src_path: Path, out_dir: Path, count: int = 3, **kwargs):
        frames = []
        for i in range(1, count + 1):
            p = out_dir / f"bridge_kf_{i}.png"
            p.write_bytes(_make_png_bytes((20 * i, 80, 140)))
            frames.append({"index": i, "filename": p.name, "path": str(p), "timestamp": float(i * 2)})
        return {"duration_sec": 8.0, "width": 1280, "height": 720, "count": count, "frames": frames}

    with patch.object(main_mod, "extract_bridge_keyframes", side_effect=_fake_extract):
        r_ext = client.post(
            "/api/remix/extract-frames",
            files={"source_video": ("clip.mp4", b"fake_mp4_bytes", "video/mp4")},
            data={"count": "3"},
        )
    assert r_ext.status_code == 200
    ext = r_ext.json()
    assert ext["ok"] is True
    assert len(ext["frames"]) == 3
    staging_id = ext["staging_id"]

    r_img = client.get(ext["frames"][0]["url"])
    assert r_img.status_code == 200

    captured_specs: List[Dict[str, Any]] = []

    def _fake_clip(self, *, job_id, step_tag, spec, local_out_mp4, uploads, cancel_ev, progress_span=(0.0, 24.5)):
        captured_specs.append(dict(spec))
        local_out_mp4.parent.mkdir(parents=True, exist_ok=True)
        local_out_mp4.write_bytes(b"bridge_mp4" * 100)
        return "free_idle", "h3-free-rmx"

    def _fake_merge(act_paths, out_mp4, **kwargs):
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        out_mp4.write_bytes(b"merged_remix" * 100)
        return out_mp4

    with (
        patch.object(jm_mod.H3JobManager, "_run_remote_single_clip", _fake_clip),
        patch.object(jm_mod, "merge_acts_seamless", _fake_merge),
        patch.object(jm_mod, "probe_media", return_value={"duration": 5.0, "width": 832, "height": 480}),
        patch.object(jm_mod, "extract_preview_frames", return_value=[]),
    ):
        r_job = client.post(
            "/api/jobs",
            data={
                "job_type": "remix",
                "remix_staging_id": staging_id,
                "mode": "free",
                "accounts_json": json.dumps(["free_idle"]),
                "account_tiers_json": json.dumps({"free_idle": "free"}),
                "gpu": "T4",
                "duration_sec": "15",
                "preset_key": "balanced",
                "scene_lock": "new anime hero in same street",
                "acts_json": json.dumps(["bridge 1 motion", "bridge 2 motion"]),
                "soundscape": "cinematic stereo footsteps and wind",
                "skip_audition": "true",
                "drive_cache": "false",
            },
            files={
                "remix_frame_2": ("hero_mid.png", _make_png_bytes((240, 200, 10)), "image/png"),
            },
        )
        assert r_job.status_code == 200
        j_data = r_job.json()["job"]
        assert j_data["job_type"] == "remix"
        assert j_data["num_acts"] == 2

        done = _wait_for_state(app.state.job_mgr, j_data["job_id"], {"completed", "failed"})
    assert done["state"] == "completed"
    assert len(captured_specs) == 2
    assert captured_specs[0]["image_start"].endswith("remix_bridge_01_start.png")
    assert captured_specs[0]["image_end"].endswith("remix_bridge_01_end.png")
    assert captured_specs[1]["image_start"].endswith("remix_bridge_02_start.png")
    assert captured_specs[1]["image_end"].endswith("remix_bridge_02_end.png")
    assert captured_specs[0]["soundscape"] == "cinematic stereo footsteps and wind"
    app.state.job_mgr.shutdown()


import tempfile
import unittest


class NewFeaturesTests(unittest.TestCase):
    def test_pro_warm_lease_grace_period_and_auto_stop(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            test_pro_warm_lease_grace_period_and_auto_stop(Path(td))

    def test_pro_warm_lease_reuse_handoff_and_manual_release(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            test_pro_warm_lease_reuse_handoff_and_manual_release(Path(td))

    def test_resolve_prewarm_ckpt_targets_presets(self) -> None:
        test_resolve_prewarm_ckpt_targets_presets()

    def test_start_drive_prewarm_job_uses_free_cpu_zero_ccu_and_stops(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            test_start_drive_prewarm_job_uses_free_cpu_zero_ccu_and_stops(Path(td))

    def test_extract_bridge_keyframes_and_wgp_image_end(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            test_extract_bridge_keyframes_and_wgp_image_end(Path(td))

    def test_remix_api_extract_and_two_bridge_segments(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            test_remix_api_extract_and_two_bridge_segments(Path(td))

    def test_free_t4_cooldown_preserved_and_error_suffix_kept(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            adapter = FakeAdapter(
                accounts=[
                    {"account": "free_403", "tier": "free"},
                    {"account": "free_503", "tier": "free"},
                ]
            )
            assign_calls: List[str] = []

            def _probe(acct: str, gpu: str = "T4") -> Dict[str, Any]:
                return {"ok": True, "account": acct, "gpu": gpu, "gpu_eligible": True, "assignments_count": 0}

            def _exec(**kwargs: Any) -> Dict[str, Any]:
                acct = str(kwargs.get("account") or "")
                assign_calls.append(acct)
                if acct == "free_403":
                    raise RuntimeError("403 Forbidden: proxy expired")
                if len([a for a in assign_calls if a == "free_503"]) >= 2:
                    return {"stdout": "ready\n"}
                raise RuntimeError(
                    "Failed to issue request POST https://colab.research.google.com/tun/m/assign"
                    "?nbh=925c7663_aa17_49ba_ac81_e73001e04819abcdef&variant=GPU&accelerator=T4: Service Unavailable"
                )

            adapter.probe_account_eligibility = _probe  # type: ignore[attr-defined]
            adapter.exec_code = _exec  # type: ignore[attr-defined]
            mgr = jm_mod.H3JobManager(adapter=adapter, jobs_dir=tmp_path / "jobs")
            mgr.t4_retry_schedule_sec = (2.5, 2.5)
            mgr.t4_quota_cooldown_sec = 30.0
            try:
                job_id = "job_cd_test"
                mgr._jobs[job_id] = {
                    "job_id": job_id,
                    "mode": "free",
                    "accounts": ["free_403", "free_503"],
                    "goal_mode": False,
                    "logs": [],
                    "status_text": "",
                    "gpu_wait": {},
                    "acts": [],
                }
                with patch.object(mgr, "_execute_on_session", return_value=("free_503", "sess")):
                    mgr._run_free_with_t4_preemption(
                        job_id=job_id,
                        step_tag="audition",
                        spec={"mode": "free", "preset_key": "speed"},
                        local_out_mp4=tmp_path / "out.mp4",
                        uploads=[],
                        cancel_ev=__import__("threading").Event(),
                        progress_span=(0.0, 100.0),
                    )
                j_after = mgr.get_job(job_id)
                logs_text = "\n".join((j_after or {}).get("logs") or [])
                self.assertEqual(assign_calls.count("free_403"), 1)
                self.assertIn("Service Unavailable", logs_text)
            finally:
                mgr.shutdown()

    def test_remote_worker_has_contextlib_and_prewarm_failure_marks_failed_stage(self) -> None:
        self.assertTrue(hasattr(rw_mod, "contextlib"), "remote_worker.py must import contextlib")
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            auth_p = tmp_path / "auth.json"
            auth_p.write_text(
                json.dumps(
                    {
                        "access_token": "tok",
                        "root_folder_id": "fld_root",
                        "ckpts_folder_id": "fld",
                        "allow_ckpt_cache": True,
                    }
                ),
                encoding="utf-8",
            )
            status_p = tmp_path / "prewarm_status.json"
            with patch.object(rw_mod._DriveRestHelper, "load_manifest", return_value=({"files": {}}, "")), \
                 patch.object(rw_mod, "_probe_hf_head", return_value=("", 0)), \
                 patch.object(rw_mod, "_download_hf_file_to_ckpt", side_effect=RuntimeError("boom")):
                res = rw_mod.run_drive_prewarm(
                    target_preset="quality_480p",
                    target_gpu="L4",
                    high_mem=False,
                    drive_auth_path=auth_p,
                    ckpts_dir=tmp_path / "ckpts",
                    status_path=status_p,
                    check_updates=False,
                )
            self.assertFalse(res["ok"])
            st = json.loads(status_p.read_text(encoding="utf-8"))
            self.assertEqual(st.get("stage"), "failed")
            self.assertIn("boom", str(st.get("error") or ""))

    def test_sync_drive_cache_upload_retries_transient_poll_and_adopts_active_pid(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            adapter = FakeAdapter()
            mgr = jm_mod.H3JobManager(adapter=adapter, jobs_dir=tmp_path / "jobs", drive_upload_poll_sec=0.02)
            try:
                # 1) Transient poll errors ("Connection was lost.") retry and succeed without skipping upload
                job_id = "job_drive_retry"
                mgr._jobs[job_id] = {
                    "job_id": job_id,
                    "logs": [],
                    "status_text": "",
                    "acts": [],
                }
                poll_attempts = {"n": 0}
                launch_codes: List[str] = []

                def _exec_retry(**kwargs: Any) -> Dict[str, Any]:
                    code = str(kwargs.get("code") or "")
                    if "LAUNCHED:" in code:
                        launch_codes.append(code)
                        return {"stdout": "LAUNCHED:5151\n"}
                    poll_attempts["n"] += 1
                    if poll_attempts["n"] <= 2:
                        raise RuntimeError("Connection was lost.")
                    return {
                        "stdout": json.dumps({
                            "alive": False,
                            "status": {
                                "state": "done",
                                "result": {
                                    "ok": True,
                                    "uploaded": ["model.safetensors"],
                                    "skipped": 2,
                                    "bytes_uploaded": 1073741824,
                                    "avg_mbps": 45.0,
                                },
                            },
                        })
                    }

                adapter.exec_code = _exec_retry  # type: ignore[attr-defined]
                mgr._sync_drive_cache_upload(
                    job_id=job_id,
                    acct="pro_main",
                    sess="sess_1",
                    remote_base="content/h3_jobs/job_drive_retry/act_01",
                    step_tag="act_01",
                    cache_account="auto",
                    local_scratch_dir=tmp_path / "scratch1",
                    cancel_ev=__import__("threading").Event(),
                )
                self.assertEqual(len(launch_codes), 1)
                self.assertIn("drive_upload.pid", launch_codes[0])
                self.assertIn("--sync-drive-upload", launch_codes[0])
                self.assertIn("ADOPTED:", launch_codes[0])
                self.assertEqual(poll_attempts["n"], 3)
                logs_retry = "\n".join((mgr.get_job(job_id) or {}).get("logs") or [])
                self.assertIn("重试中", logs_retry)
                self.assertIn("Google Drive 模型缓存已更新", logs_retry)
                self.assertNotIn("Drive 缓存回写跳过", logs_retry)

                # 2) Re-entrant call adopts active remote PID (including cross-act status path) instead of spawning a second Popen
                job_id_adopt = "job_drive_adopt"
                mgr._jobs[job_id_adopt] = {
                    "job_id": job_id_adopt,
                    "logs": [],
                    "status_text": "",
                    "acts": [],
                }
                adopted_poll_codes: List[str] = []

                def _exec_adopt(**kwargs: Any) -> Dict[str, Any]:
                    code = str(kwargs.get("code") or "")
                    if "ADOPTED:" in code:
                        return {"stdout": "ADOPTED:6262:/content/h3_jobs/job_drive_adopt/act_01/drive_upload_status.json\n"}
                    adopted_poll_codes.append(code)
                    return {
                        "stdout": json.dumps({
                            "alive": False,
                            "status": {
                                "state": "done",
                                "result": {"ok": True, "uploaded": [], "skipped": 3},
                            },
                        })
                    }

                adapter.exec_code = _exec_adopt  # type: ignore[attr-defined]
                mgr._sync_drive_cache_upload(
                    job_id=job_id_adopt,
                    acct="pro_main",
                    sess="sess_1",
                    remote_base="content/h3_jobs/job_drive_adopt/act_02",
                    step_tag="act_02",
                    cache_account="auto",
                    local_scratch_dir=tmp_path / "scratch2",
                    cancel_ev=__import__("threading").Event(),
                )
                self.assertEqual(len(adopted_poll_codes), 1)
                self.assertIn("os.kill(6262, 0)", adopted_poll_codes[0])
                self.assertIn("/content/h3_jobs/job_drive_adopt/act_01/drive_upload_status.json", adopted_poll_codes[0])
                logs_adopt = "\n".join((mgr.get_job(job_id_adopt) or {}).get("logs") or [])
                self.assertIn("PID=6262", logs_adopt)
                self.assertIn("Google Drive 模型缓存已是最新", logs_adopt)

                # 3) Cancel exits immediately during transient poll error retry
                job_id_cancel = "job_drive_cancel"
                mgr._jobs[job_id_cancel] = {
                    "job_id": job_id_cancel,
                    "logs": [],
                    "status_text": "",
                    "acts": [],
                }
                cancel_ev = __import__("threading").Event()
                cancel_polls = {"n": 0}

                def _exec_cancel(**kwargs: Any) -> Dict[str, Any]:
                    code = str(kwargs.get("code") or "")
                    if "LAUNCHED:" in code:
                        return {"stdout": "LAUNCHED:7373\n"}
                    cancel_polls["n"] += 1
                    cancel_ev.set()
                    raise RuntimeError("Connection was lost.")

                adapter.exec_code = _exec_cancel  # type: ignore[attr-defined]
                mgr._sync_drive_cache_upload(
                    job_id=job_id_cancel,
                    acct="pro_main",
                    sess="sess_1",
                    remote_base="content/h3_jobs/job_drive_cancel/act_01",
                    step_tag="act_01",
                    cache_account="auto",
                    local_scratch_dir=tmp_path / "scratch3",
                    cancel_ev=cancel_ev,
                )
                self.assertEqual(cancel_polls["n"], 1)
            finally:
                mgr.shutdown()

    def test_act_done_updates_message_for_audition_reuse_resume_skip_and_normal_completion(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            adapter = FakeAdapter()
            mgr = jm_mod.H3JobManager(adapter=adapter, jobs_dir=tmp_path / "jobs")
            try:
                # Case A: 5s audition reuse
                job_reuse = "job_act_reuse"
                reuse_dir = mgr.jobs_dir / job_reuse
                (reuse_dir / "input").mkdir(parents=True, exist_ok=True)
                (reuse_dir / "output").mkdir(parents=True, exist_ok=True)
                anchor_p = reuse_dir / "input" / "anchor_ref.png"
                anchor_p.write_bytes(_make_png_bytes())
                aud_mp4 = reuse_dir / "audition" / "audition.mp4"
                aud_mp4.parent.mkdir(parents=True, exist_ok=True)
                aud_mp4.write_bytes(b"fake_mp4")
                mgr._jobs[job_reuse] = {
                    "job_id": job_reuse,
                    "title": "reuse_demo",
                    "mode": "free",
                    "preset_key": "speed",
                    "audition_preset": "speed",
                    "anchor_choice": "audition_frame",
                    "duration_sec": 5,
                    "num_acts": 1,
                    "frames_per_act": 121,
                    "anchor_ref_path": str(anchor_p),
                    "audition": {"mp4_path": str(aud_mp4)},
                    "drive_cache": False,
                    "scene_lock": "scene",
                    "soundscape": "sound",
                    "seed": 42,
                    "logs": [],
                    "status_text": "",
                    "acts": [{"act_index": 1, "status": "pending", "account": "", "duration_sec": 0.0, "mp4_path": "", "previews": [], "message": "等待排期"}],
                }
                with (
                    patch.object(jm_mod, "probe_media", return_value={"duration": 5.0}),
                    patch.object(jm_mod, "merge_acts_seamless", return_value=None),
                    patch.object(mgr, "_sync_job_manifest_to_drive", return_value=None),
                ):
                    mgr._run_production_worker(job_reuse)
                saved_reuse = json.loads((reuse_dir / "job.json").read_text(encoding="utf-8"))
                self.assertEqual(saved_reuse["acts"][0]["status"], "done")
                self.assertNotEqual(saved_reuse["acts"][0]["message"], "等待排期")
                self.assertIn("复用试镜成片", saved_reuse["acts"][0]["message"])

                # Case B: 2-act job covering resume skip (act 1) and normal completion (act 2)
                job_two = "job_act_two"
                two_dir = mgr.jobs_dir / job_two
                (two_dir / "input").mkdir(parents=True, exist_ok=True)
                (two_dir / "output").mkdir(parents=True, exist_ok=True)
                anchor_p2 = two_dir / "input" / "anchor_ref.png"
                anchor_p2.write_bytes(_make_png_bytes())
                mgr._jobs[job_two] = {
                    "job_id": job_two,
                    "title": "two_acts_demo",
                    "mode": "free",
                    "preset_key": "speed",
                    "audition_preset": "speed",
                    "anchor_choice": "audition_frame",
                    "duration_sec": 10,
                    "num_acts": 2,
                    "frames_per_act": 121,
                    "anchor_ref_path": str(anchor_p2),
                    "audition": {},
                    "drive_cache": False,
                    "scene_lock": "scene",
                    "soundscape": "sound",
                    "seed": 42,
                    "acts_prompt": ["act1", "act2"],
                    "logs": [],
                    "status_text": "",
                    "acts": [
                        {"act_index": 1, "status": "pending", "account": "", "duration_sec": 0.0, "mp4_path": "", "previews": [], "message": "等待排期"},
                        {"act_index": 2, "status": "pending", "account": "", "duration_sec": 0.0, "mp4_path": "", "previews": [], "message": "等待排期"},
                    ],
                }

                def _fake_validate(mp4_p: Path, _png: Path) -> Tuple[bool, Dict[str, Any]]:
                    if mp4_p.name == "act_01.mp4":
                        return True, {"duration": 5.0}
                    return False, {}

                with (
                    patch.object(mgr, "_validate_clip_integrity", side_effect=_fake_validate),
                    patch.object(mgr, "_run_remote_single_clip", return_value=("free_idle", "sess_2")),
                    patch.object(jm_mod, "extract_best_tail_frame", return_value=(two_dir / "input" / "act_01_last.png", 4.9)),
                    patch.object(jm_mod, "extract_mid_reference_frame", return_value=None),
                    patch.object(jm_mod, "extract_preview_frames", return_value=[]),
                    patch.object(jm_mod, "probe_media", return_value={"duration": 5.1}),
                    patch.object(jm_mod, "merge_acts_seamless", return_value=None),
                    patch.object(mgr, "_sync_job_manifest_to_drive", return_value=None),
                ):
                    mgr._run_production_worker(job_two)
                saved_two = json.loads((two_dir / "job.json").read_text(encoding="utf-8"))
                self.assertEqual(saved_two["acts"][0]["status"], "done")
                self.assertNotEqual(saved_two["acts"][0]["message"], "等待排期")
                self.assertIn("恢复", saved_two["acts"][0]["message"])
                self.assertEqual(saved_two["acts"][1]["status"], "done")
                self.assertNotEqual(saved_two["acts"][1]["message"], "等待排期")
                self.assertIn("free_idle", saved_two["acts"][1]["message"])
            finally:
                mgr.shutdown()

    def test_pw_sliding_window_syntax_zero_blank_lines_and_fg_compat(self) -> None:
        # 1. FG backward compatibility: num_frames <= 124 must stay FG and have NO '\n\n'
        fg_task = rw_mod.build_wan2gp_task(
            scene_lock="modern anime girl on stage",
            action_text="line one action\n\nline two action\nline three",
            preset_key="balanced",
            num_frames=124,
            seed=42,
            image_refs=["/anchor.png"],
        )
        self.assertEqual(fg_task["multi_prompts_gen_type"], "FG")
        self.assertNotIn("\n\n", fg_task["prompt"])
        self.assertNotIn("sliding_window_size", fg_task)

        # 2. PW 15s (360f) -> 4 windows separated by exact '\n\n', zero blank lines inside each window (Ref2VA path)
        pw_360 = rw_mod.build_wan2gp_task(
            scene_lock="modern anime girl on stage",
            action_text="she dances energetically across the spotlight stage",
            preset_key="balanced",
            num_frames=360,
            seed=100,
            image_start="/start.png",
            image_refs=["/anchor.png", "/prev_mid.png"],
            lock_single_model=False,
        )
        self.assertEqual(pw_360["multi_prompts_gen_type"], "PW")
        self.assertEqual(pw_360["sliding_window_size"], 124)
        self.assertEqual(pw_360["sliding_window_overlap"], 18)
        windows = pw_360["prompt"].split("\n\n")
        self.assertEqual(len(windows), 4)
        detailed_lines = []
        for idx, w in enumerate(windows, start=1):
            lines = w.split("\n")
            self.assertTrue(all(ln.strip() != "" for ln in lines), f"Window {idx} has blank line")
            self.assertEqual(lines[0], f"# WINDOW {idx:02d}")
            self.assertEqual(lines[1], "[/duration=4s,/overlap=18]")
            self.assertIn("subject_definitions:", lines)
            self.assertIn("summary:", lines)
            self.assertIn("retention_analysis:", lines)
            self.assertIn("detailed_description:", lines)
            det_idx = lines.index("detailed_description:")
            det_line = lines[det_idx + 1]
            self.assertTrue(det_line.startswith("[Shot 1] "))
            detailed_lines.append(det_line)
        # All 4 windows must have strictly distinct detailed_description
        self.assertEqual(len(set(detailed_lines)), 4)

        # 3. PW 10s (240f, film_6) -> 2 windows
        pw_240 = rw_mod.build_wan2gp_task(
            scene_lock="cinematic cafe scene",
            action_text="she sips coffee and smiles toward the window",
            preset_key="balanced",
            num_frames=240,
            seed=101,
            image_refs=["/anchor.png"],
        )
        self.assertEqual(pw_240["multi_prompts_gen_type"], "PW")
        self.assertEqual(len(pw_240["prompt"].split("\n\n")), 2)

    def test_pw_picture_n_mapping_window1_vs_window2_plus(self) -> None:
        # Case A: image_start + image_refs=[anchor, prev_mid] -> W1 & W2+ both map Pic1=start/cont, Pic2=anchor, Pic3=prev_mid
        t_with_start = rw_mod.build_wan2gp_task(
            scene_lock="cyberpunk street",
            action_text="beat1 || beat2 || beat3 || beat4",
            preset_key="balanced",
            num_frames=360,
            seed=7,
            image_start="/act1_last.png",
            image_refs=["/anchor.png", "/prev_mid.png"],
            lock_single_model=False,
        )
        ws_a = t_with_start["prompt"].split("\n\n")
        self.assertEqual(len(ws_a), 4)
        for idx, w in enumerate(ws_a, start=1):
            self.assertIn("<Picture 1>", w)
            self.assertIn("in <Picture 2>", w, f"W{idx} anchor must be <Picture 2>")
            self.assertIn("<Picture 3> is the immediate previous-act", w, f"W{idx} prev_mid must be <Picture 3>")
            if idx == 1:
                self.assertIn("opening continuity frame", w)
            else:
                self.assertIn("continued frame from the previous sliding window", w)

        # Case B: NO image_start + image_refs=[a, b] on 360f (compat with test_long_video_consistency...)
        # W1 uses <Picture 1>/<Picture 2> (no <Picture 3>); W2+ uses <Picture 1>(continued)/<Picture 2>/<Picture 3>
        t_no_start = rw_mod.build_wan2gp_task(
            scene_lock="cyberpunk street",
            action_text="beat1 || beat2 || beat3 || beat4",
            preset_key="balanced",
            num_frames=360,
            seed=8,
            image_refs=["/anchor.png", "/prev_mid.png"],
            lock_single_model=False,
        )
        ws_b = t_no_start["prompt"].split("\n\n")
        self.assertEqual(len(ws_b), 4)
        self.assertIn("in <Picture 1>", ws_b[0])
        self.assertIn("<Picture 2> is the immediate previous-act", ws_b[0])
        self.assertNotIn("<Picture 3>", ws_b[0])
        for idx in range(1, 4):
            self.assertIn("continued frame from the previous sliding window", ws_b[idx])
            self.assertIn("in <Picture 2>", ws_b[idx])
            self.assertIn("<Picture 3> is the immediate previous-act", ws_b[idx])

        # Case C: FG (124f) without image_start uses <Picture 1>/<Picture 2>; with image_start uses <Picture 1>/<Picture 2>/<Picture 3>
        t_fg_no = rw_mod.build_wan2gp_task(
            scene_lock="studio",
            action_text="wave",
            preset_key="balanced",
            num_frames=124,
            seed=9,
            image_refs=["/anchor.png", "/prev_mid.png"],
            lock_single_model=False,
        )
        self.assertIn("in <Picture 1>", t_fg_no["prompt"])
        self.assertNotIn("<Picture 3>", t_fg_no["prompt"])

        t_fg_yes = rw_mod.build_wan2gp_task(
            scene_lock="studio",
            action_text="wave",
            preset_key="balanced",
            num_frames=124,
            seed=10,
            image_start="/start.png",
            image_refs=["/anchor.png", "/prev_mid.png"],
            lock_single_model=False,
        )
        self.assertIn("opening continuity frame", t_fg_yes["prompt"])
        self.assertIn("in <Picture 2>", t_fg_yes["prompt"])
        self.assertIn("<Picture 3>", t_fg_yes["prompt"])

    def test_split_action_into_beats_all_formats(self) -> None:
        # 1. '||' explicit delimiter
        b_pipe = rw_mod.split_action_into_beats("起手 || 推进 || 高潮 || 定格", 4)
        self.assertEqual(b_pipe, ["起手", "推进", "高潮", "定格"])

        # 2. Newline explicit delimiter
        b_nl = rw_mod.split_action_into_beats("第一拍起势\n第二拍加速\n第三拍特写\n第四拍收尾", 4)
        self.assertEqual(len(b_nl), 4)
        self.assertEqual(b_nl[0], "第一拍起势")
        self.assertEqual(b_nl[3], "第四拍收尾")

        # 3. [拍k] markers
        b_pai = rw_mod.split_action_into_beats("[拍1]抬头微笑 [拍2]挥手转身 [拍3]镜头推近 [拍4]定格致意", 4)
        self.assertEqual(len(b_pai), 4)
        self.assertIn("抬头微笑", b_pai[0])
        self.assertIn("定格致意", b_pai[3])

        # 4. [0-4s] time-range markers
        b_time = rw_mod.split_action_into_beats("[0-4s] 起步 [4-8s] 加速 [8-12s] 特写 [12-15s] 远景定格", 4)
        self.assertEqual(len(b_time), 4)
        self.assertIn("起步", b_time[0])
        self.assertIn("远景定格", b_time[3])

        # 5. Single general sentence auto-decomposition -> 4 distinct progressive stages
        b_auto = rw_mod.split_action_into_beats("少女在舞台中央跳舞", 4)
        self.assertEqual(len(b_auto), 4)
        self.assertEqual(len(set(b_auto)), 4)
        self.assertIn("Opening Setup", b_auto[0])
        self.assertIn("Action Progression", b_auto[1])
        self.assertIn("Close-Up Climax", b_auto[2])
        self.assertIn("Pull-Back", b_auto[3])

    def test_pacing_modes_plan_job_creation_and_api_compat(self) -> None:
        # Verify _resolve_act_plan matrix across 60s / 30s / 15s / 5s & Free T4 protection
        resolve = jm_mod.H3JobManager._resolve_act_plan
        d60 = rw_mod.DURATION_MAP["60"]
        d30 = rw_mod.DURATION_MAP["30"]
        d15 = rw_mod.DURATION_MAP["15"]
        d5 = rw_mod.DURATION_MAP["5"]

        self.assertEqual(resolve("pro", "balanced", d60), (4, 360, False))  # default narrative
        self.assertEqual(resolve("pro", "balanced", d60, "narrative"), (4, 360, False))
        self.assertEqual(resolve("pro", "balanced", d60, "film_6"), (6, 240, False))
        self.assertEqual(resolve("pro", "balanced", d60, "fast_cut"), (12, 124, False))

        self.assertEqual(resolve("pro", "balanced", d30, "narrative"), (2, 360, False))
        self.assertEqual(resolve("pro", "balanced", d30, "film_6"), (3, 240, False))
        self.assertEqual(resolve("pro", "balanced", d30, "fast_cut"), (6, 124, False))

        for pm in ("narrative", "film_6"):
            self.assertEqual(resolve("pro", "balanced", d15, pm), (1, 360, False))
            self.assertEqual(resolve("pro", "balanced", d5, pm), (1, 124, False))
        self.assertEqual(resolve("pro", "balanced", d15, "fast_cut"), (3, 124, False))
        self.assertEqual(resolve("pro", "balanced", d5, "fast_cut"), (1, 124, False))

        # Free T4 heavy preset (>5s) preserves 5s micro-act protection
        self.assertEqual(resolve("free", "quality", d60, "narrative"), (12, 124, True))
        self.assertEqual(resolve("free", "quality_480p", d30, "film_6"), (6, 124, True))

        # _build_micro_act_action splits explicit beats cleanly when micro-sliced
        act_a, m1, s1, st1 = jm_mod._build_micro_act_action(["第一拍 || 第二拍 || 第三拍"], 1, 3)
        act_b, m2, s2, st2 = jm_mod._build_micro_act_action(["第一拍 || 第二拍 || 第三拍"], 3, 3)
        self.assertEqual((m1, s1, st1), (1, 1, 3))
        self.assertEqual(act_a, "第一拍")
        self.assertEqual(act_b, "第三拍")

        # Full API test: /api/config returns pacing_modes, POST /api/jobs accepts pacing_mode & up to 12 acts
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            adapter = FakeAdapter()
            app = main_mod.create_app(config_override={"jobs_dir": str(tmp_path / "jobs"), "pro_post_idle_stop_sec": 0}, adapter_override=adapter)
            client = TestClient(app)
            try:
                r_cfg = client.get("/api/config")
                self.assertEqual(r_cfg.status_code, 200)
                cfg_data = r_cfg.json()
                self.assertIn("pacing_modes", cfg_data)
                self.assertIn("narrative", cfg_data["pacing_modes"])
                self.assertIn("film_6", cfg_data["pacing_modes"])
                self.assertIn("fast_cut", cfg_data["pacing_modes"])

                r_pre = client.get("/api/presets")
                self.assertEqual(r_pre.status_code, 200)
                self.assertIn("pacing_modes", r_pre.json())

                twelve_acts = [f"shot {i} unique motion" for i in range(1, 13)]
                with patch.object(app.state.job_mgr, "_launch_phase_thread", return_value=None):
                    r_fast = client.post(
                        "/api/jobs",
                        data={
                            "mode": "pro",
                            "accounts_json": json.dumps(["pro_main"]),
                            "account_tiers_json": json.dumps({"pro_main": "pro"}),
                            "gpu": "L4",
                            "duration_sec": "60",
                            "pacing_mode": "fast_cut",
                            "preset_key": "balanced",
                            "scene_lock": "anime dancer on neon stage",
                            "acts_json": json.dumps(twelve_acts),
                            "drive_cache": "false",
                        },
                    )
                    self.assertEqual(r_fast.status_code, 200)
                    j_fast = r_fast.json()["job"]
                    self.assertEqual(j_fast["pacing_mode"], "fast_cut")
                    self.assertEqual(j_fast["num_acts"], 12)
                    self.assertEqual(j_fast["frames_per_act"], 124)
                    self.assertEqual(len(j_fast["acts_prompt"]), 12)
                    self.assertEqual(j_fast["acts_prompt"][11], "shot 12 unique motion")
                    # Verify job.json persisted pacing_mode
                    saved_json = json.loads((app.state.job_mgr.jobs_dir / j_fast["job_id"] / "job.json").read_text(encoding="utf-8"))
                    self.assertEqual(saved_json["pacing_mode"], "fast_cut")

                    # film_6 on 60s -> 6 acts x 240f
                    r_film = client.post(
                        "/api/jobs",
                        data={
                            "mode": "pro",
                            "accounts_json": json.dumps(["pro_main"]),
                            "account_tiers_json": json.dumps({"pro_main": "pro"}),
                            "gpu": "L4",
                            "duration_sec": "60",
                            "pacing_mode": "film_6",
                            "preset_key": "balanced",
                            "scene_lock": "anime dancer on neon stage",
                            "acts_json": json.dumps([f"scene {i}" for i in range(1, 7)]),
                            "force_interrupt": "true",
                            "drive_cache": "false",
                        },
                    )
                    self.assertEqual(r_film.status_code, 200)
                    j_film = r_film.json()["job"]
                    self.assertEqual(j_film["pacing_mode"], "film_6")
                    self.assertEqual(j_film["num_acts"], 6)
                    self.assertEqual(j_film["frames_per_act"], 240)
                    self.assertEqual(len(j_film["acts_prompt"]), 6)

                    # Omitting pacing_mode defaults to 'narrative' (backward compat)
                    r_def = client.post(
                        "/api/jobs",
                        data={
                            "mode": "pro",
                            "accounts_json": json.dumps(["pro_main"]),
                            "account_tiers_json": json.dumps({"pro_main": "pro"}),
                            "gpu": "L4",
                            "duration_sec": "60",
                            "preset_key": "balanced",
                            "scene_lock": "anime dancer on neon stage",
                            "acts_json": json.dumps(["a1", "a2", "a3", "a4"]),
                            "force_interrupt": "true",
                            "drive_cache": "false",
                        },
                    )
                    self.assertEqual(r_def.status_code, 200)
                    j_def = r_def.json()["job"]
                    self.assertEqual(j_def["pacing_mode"], "narrative")
                    self.assertEqual(j_def["num_acts"], 4)
                    self.assertEqual(j_def["frames_per_act"], 360)
            finally:
                app.state.job_mgr.shutdown()

    def test_director_messages_parse_json_and_run_suggest_mock_llama(self) -> None:
        self.assertEqual(
            len(rw_mod._DIRECTOR_BEAT_MARKER_RE.findall("[0-4s] 起手 [4-8s] 推进")),
            2,
        )
        self.assertEqual(
            len(rw_mod._DIRECTOR_BEAT_MARKER_RE.findall("[拍1] 起手 [拍2] 推进")),
            2,
        )
        msgs_multi = rw_mod.build_director_messages(
            idea="雨夜霓虹天台机甲少女迎战无人机",
            duration_sec=30,
            pacing_mode="narrative",
            num_acts=2,
            beats_per_act=4,
            existing_scene_lock="赛博朋克雨夜霓虹天台，16:9宽银幕",
        )
        self.assertEqual(len(msgs_multi), 2)
        self.assertIn("120~250", msgs_multi[0]["content"])
        self.assertIn("||", msgs_multi[0]["content"])
        self.assertIn("一直", msgs_multi[0]["content"])
        self.assertIn("赛博朋克雨夜霓虹天台", msgs_multi[1]["content"])

        msgs_fast = rw_mod.build_director_messages(
            idea="街头极限滑板快切",
            duration_sec=30,
            pacing_mode="fast_cut",
            num_acts=6,
            beats_per_act=1,
        )
        self.assertIn("fast_cut", msgs_fast[0]["content"])

        fenced_raw = (
            "以下是为您生成的分镜：\n```json\n"
            + json.dumps(
                {
                    "scene_lock": "9:16 竖屏现代赛博动漫风格，银发机甲少女立于雨夜霓虹天台，冷蓝与品红逆光交错。",
                    "acts": [
                        "[0-4s] 远景拉开天台雨幕 || [4-8s] 中景少女拔刀起势 || [8-12s] 近景刀光劈开无人机 || [12-15s] 仰拍跃起定格",
                        "[0-4s] 俯拍翻滚落地缓冲 || [4-8s] 侧跟拍高速冲刺 || [8-12s] 特写收刀眼神凌厉 || [12-15s] 拉远霓虹都市全景收尾",
                    ],
                    "soundscape": "Heavy rain on metal rooftop, neon synth bass, crisp metallic blade slash.",
                },
                ensure_ascii=False,
            )
            + "\n```\n祝拍摄顺利"
        )
        parsed = rw_mod.parse_director_json(fenced_raw, num_acts=2, beats_per_act=4)
        self.assertEqual(len(parsed["acts"]), 2)
        self.assertIn("||", parsed["acts"][0])
        self.assertIn("Heavy rain", parsed["soundscape"])

        # Also verify explicit [0-4s]...[4-8s] without '||' is preserved without re-splitting
        marker_only_raw = json.dumps(
            {
                "scene_lock": "16:9 现代都市霓虹夜景，黑衣少女立于天桥之上。",
                "acts": ["[0-4s] 远景起势 [4-8s] 中景转身 [8-12s] 近景特写 [12-15s] 拉远定格"],
                "soundscape": "City wind and distant traffic hum.",
            },
            ensure_ascii=False,
        )
        parsed_marker = rw_mod.parse_director_json(marker_only_raw, num_acts=1, beats_per_act=4)
        self.assertEqual(len(parsed_marker["acts"]), 1)
        self.assertIn("[0-4s] 远景起势 [4-8s] 中景转身", parsed_marker["acts"][0])

        # Mock llama_cpp.Llama & local GGUF file to verify run_director_suggest end-to-end
        llama_init_kwargs: Dict[str, Any] = {}
        chat_kwargs: Dict[str, Any] = {}

        class _FakeLlama:
            def __init__(self, **kwargs: Any) -> None:
                llama_init_kwargs.update(kwargs)

            def create_chat_completion(self, **kwargs: Any) -> Dict[str, Any]:
                chat_kwargs.update(kwargs)
                return {"choices": [{"message": {"content": fenced_raw}}]}

        import types

        fake_llama_mod = types.ModuleType("llama_cpp")
        fake_llama_mod.Llama = _FakeLlama  # type: ignore[attr-defined]

        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            d_dir = tmp_path / "director_models"
            d_dir.mkdir(parents=True, exist_ok=True)
            gguf_name = rw_mod.DIRECTOR_MODELS["qwen3_4b_abliterated"]["filename"]
            (d_dir / gguf_name).write_bytes(b"FAKE_GGUF_WEIGHTS")
            st_path = tmp_path / "director_status.json"
            out_path = tmp_path / "director_output.json"

            with patch.dict(sys.modules, {"llama_cpp": fake_llama_mod}):
                res = rw_mod.run_director_suggest(
                    idea="雨夜霓虹天台机甲少女",
                    duration_sec=30,
                    pacing_mode="narrative",
                    num_acts=2,
                    beats_per_act=4,
                    model_key="qwen3_4b_abliterated",
                    director_dir=d_dir,
                    status_path=st_path,
                    output_path=out_path,
                )

            self.assertTrue(res["ok"])
            self.assertEqual(llama_init_kwargs["n_ctx"], 6144)
            self.assertEqual(llama_init_kwargs["n_batch"], 512)
            self.assertFalse(llama_init_kwargs["verbose"])
            self.assertEqual(chat_kwargs["max_tokens"], 1600)
            self.assertTrue(out_path.is_file())
            self.assertTrue(st_path.is_file())
            out_data = json.loads(out_path.read_text(encoding="utf-8"))
            st_data = json.loads(st_path.read_text(encoding="utf-8"))
            self.assertEqual(len(out_data["acts"]), 2)
            self.assertEqual(st_data["stage"], "done")

    def test_director_suggest_api_zero_ccu_drive_cache_stop_and_reject_pro(self) -> None:
        # 1. Verify Drive cache uses isolated director_gguf/ folder (never Wan2GP ckpts)
        ensure_calls: List[Tuple[str, str]] = []
        upload_calls: List[Tuple[str, str]] = []

        class _FakeDriveHelper:
            def __init__(self, auth_ctx: Dict[str, Any]) -> None:
                self.root_folder_id = str(auth_ctx["root_folder_id"])
                self.ckpts_folder_id = str(auth_ctx["ckpts_folder_id"])

            def ensure_folder(self, name: str, parent_id: str) -> str:
                ensure_calls.append((name, parent_id))
                return "fld_director_gguf"

            def find_child(self, name: str, parent_id: str, *, folder_only: bool = False) -> Optional[Dict[str, Any]]:
                return None

            def upload_file_resumable(self, local_path: Path, remote_name: str, *, parent_id: str, **kwargs: Any) -> Dict[str, Any]:
                upload_calls.append((remote_name, parent_id))
                return {"id": "fid_gguf_1"}

        import types

        fake_llama_mod = types.ModuleType("llama_cpp")

        class _MiniLlama:
            def __init__(self, **kwargs: Any) -> None:
                pass

            def create_chat_completion(self, **kwargs: Any) -> Dict[str, Any]:
                return {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "scene_lock": "16:9 电影写实光影，黑衣剑客立于竹林石阶。",
                                        "acts": ["[0-4s] 远景竹叶飘落 || [4-8s] 中景出鞘迎风 || [8-12s] 近景横斩破竹 || [12-15s] 拉远收剑定格"],
                                        "soundscape": "Rustling bamboo forest wind and crisp steel unsheathing.",
                                    },
                                    ensure_ascii=False,
                                )
                            }
                        }
                    ]
                }

        fake_llama_mod.Llama = _MiniLlama  # type: ignore[attr-defined]

        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            auth_file = tmp_path / "drive_auth.json"
            auth_file.write_text(
                json.dumps(
                    {
                        "access_token": "tok_fake",
                        "root_folder_id": "fld_root",
                        "ckpts_folder_id": "fld_ckpts",
                        "allow_ckpt_cache": True,
                    }
                ),
                encoding="utf-8",
            )
            d_dir = tmp_path / "h3_director"

            def _fake_hf_dl(hf_url: str, dst_path: Path, progress_cb=None) -> int:
                dst_path.parent.mkdir(parents=True, exist_ok=True)
                dst_path.write_bytes(b"GGUF_FROM_HF")
                return 12

            with patch.dict(sys.modules, {"llama_cpp": fake_llama_mod}), \
                 patch.object(rw_mod, "_DriveRestHelper", _FakeDriveHelper), \
                 patch.object(rw_mod, "_download_hf_file_to_ckpt", side_effect=_fake_hf_dl):
                res_drv = rw_mod.run_director_suggest(
                    idea="竹林剑客",
                    duration_sec=15,
                    pacing_mode="narrative",
                    num_acts=1,
                    beats_per_act=4,
                    model_key="qwen25_3b_abliterated",
                    drive_auth_path=auth_file,
                    director_dir=d_dir,
                )

            self.assertTrue(res_drv["ok"])
            self.assertEqual(ensure_calls, [("director_gguf", "fld_root")])
            self.assertEqual(len(upload_calls), 1)
            self.assertEqual(upload_calls[0][1], "fld_director_gguf")
            self.assertNotEqual(upload_calls[0][1], "fld_ckpts")
            self.assertEqual(res_drv["drive_cache_path"], f"director_gguf/{rw_mod.DIRECTOR_MODELS['qwen25_3b_abliterated']['filename']}")

            # Verify pip wheel index URL is plain HTTP URL without markdown syntax
            rw_src = Path(rw_mod.__file__).read_text(encoding="utf-8-sig")
            self.assertIn('"https://abetlen.github.io/llama-cpp-python/whl/cpu"', rw_src)
            self.assertNotIn("[https://abetlen.github.io/llama-cpp-python/whl/cpu]", rw_src)

            # 2. Verify FastAPI endpoints, 0-CCU Free CPU execution, finally stop_runtime, and Pro rejection (400)
            class _DirectorAdapter(FakeAdapter):
                def exec_code(self, **kwargs: Any) -> Dict[str, Any]:
                    self.exec_calls.append(dict(kwargs))
                    code = str(kwargs.get("code") or "")
                    if "LAUNCHED:" in code:
                        return {"stdout": "LAUNCHED:5151\n"}
                    if "director_status.json" in code and "alive" in code:
                        return {
                            "stdout": json.dumps(
                                {
                                    "alive": False,
                                    "status": {"stage": "done", "step_pct": 100.0, "message": "done"},
                                    "output": {
                                        "scene_lock": "9:16 动漫赛璐璐风格，红衣少女站于霓虹街头。",
                                        "acts": ["[0-4s] 远景亮灯 || [4-8s] 中景跨步 || [8-12s] 近景回眸 || [12-15s] 拉远定格"],
                                        "soundscape": "Vibrant neon city ambience and rhythmic footsteps.",
                                        "model_key": "qwen3_4b_abliterated",
                                        "model_label": rw_mod.DIRECTOR_MODELS["qwen3_4b_abliterated"]["label"],
                                        "elapsed_sec": 3.2,
                                    },
                                },
                                ensure_ascii=False,
                            )
                        }
                    return {"stdout": "cpu_ready\n"}

            adapter = _DirectorAdapter()
            app = main_mod.create_app(
                config_override={"jobs_dir": str(tmp_path / "jobs"), "pro_post_idle_stop_sec": 0},
                adapter_override=adapter,
            )
            client = TestClient(app)
            try:
                r_models = client.get("/api/director/models")
                self.assertEqual(r_models.status_code, 200)
                self.assertIn("qwen3_4b_abliterated", r_models.json()["director_models"])
                self.assertIn("qwen25_3b_abliterated", r_models.json()["director_models"])
                self.assertIn("director_models", client.get("/api/presets").json())
                self.assertIn("director_models", client.get("/api/config").json())

                # Reject Pro account with 400
                r_pro = client.post(
                    "/api/director/suggest",
                    json={"idea": "禁止Pro测试", "free_account": "pro_main"},
                )
                self.assertEqual(r_pro.status_code, 400)

                # Valid 0-CCU Free CPU run
                r_ok = client.post(
                    "/api/director/suggest",
                    json={
                        "idea": "霓虹街头漫步",
                        "duration_sec": 15,
                        "pacing_mode": "narrative",
                        "model_key": "qwen3_4b_abliterated",
                        "free_account": "auto",
                        "drive_cache": True,
                    },
                )
                self.assertEqual(r_ok.status_code, 200)
                job_id = r_ok.json()["job"]["job_id"]
                done_job = _wait_for_state(app.state.job_mgr, job_id, {"completed", "failed"}, timeout=5.0)
                self.assertEqual(done_job["state"], "completed")
                self.assertEqual(done_job["mode"], "free")
                self.assertEqual(done_job["gpu"], "CPU")
                self.assertIsInstance(done_job["director_result"], dict)
                self.assertEqual(len(done_job["director_result"]["acts"]), 1)

                # All exec_code calls strictly 0-CCU CPU (gpu=None, high_mem=False)
                self.assertTrue(len(adapter.exec_calls) >= 2)
                for call in adapter.exec_calls:
                    self.assertIsNone(call.get("gpu"))
                    self.assertFalse(call.get("high_mem"))

                # finally block MUST call stop_runtime with stop_all_for_account=False
                self.assertTrue(len(adapter.stop_calls) >= 1)
                self.assertEqual(adapter.stop_calls[-1]["account"], "free_idle")
                self.assertFalse(adapter.stop_calls[-1]["stop_all_for_account"])

                # Persisted to job.json
                saved = json.loads((app.state.job_mgr.jobs_dir / job_id / "job.json").read_text(encoding="utf-8"))
                self.assertEqual(saved["director_result"]["model_key"], "qwen3_4b_abliterated")
            finally:
                app.state.job_mgr.shutdown()

    def test_director_idle_free_account_selection_and_beat_alignment(self) -> None:
        # 1. Verify idle Free account selection skips busy-job, active-runtime, cooldown, and 412 accounts
        from datetime import datetime, timedelta, timezone

        future_iso = (datetime.now(timezone.utc) + timedelta(minutes=30)).isoformat()
        adapter = FakeAdapter(
            accounts=[
                {"account": "free_rt_busy", "tier": "free"},
                {"account": "free_job_busy", "tier": "free"},
                {"account": "free_cooldown", "tier": "free", "cooldowns": {"T4": future_iso}},
                {"account": "free_412", "tier": "free"},
                {"account": "free_truly_idle", "tier": "free"},
                {"account": "pro_main", "tier": "pro"},
            ],
            runtimes=[{"account": "free_rt_busy", "session_name": "existing-sess", "gpu": "T4"}],
        )
        with tempfile.TemporaryDirectory() as td:
            mgr = jm_mod.H3JobManager(adapter=adapter, jobs_dir=Path(td) / "jobs", pro_post_idle_stop_sec=0)
            try:
                with mgr._lock:
                    mgr._jobs["busy_1"] = {
                        "job_id": "busy_1",
                        "state": "running",
                        "accounts": ["free_job_busy"],
                        "gpu_wait": {"blocked_412_accounts": ["free_412"]},
                    }
                chosen = mgr._select_idle_free_account("auto")
                self.assertEqual(chosen, "free_truly_idle")
            finally:
                mgr.shutdown()

        # 2. Verify parse_director_json aligns acts length (truncate & pad) and splits single-sentence beats
        raw_short = json.dumps(
            {
                "scene_lock": "16:9 电影写实风格，海边夕阳下的白色灯塔与少女。",
                "acts": ["她在海堤上奔跑并挥舞丝巾迎接夕阳"],
                "soundscape": "Ocean waves crashing gently with sea breeze.",
            },
            ensure_ascii=False,
        )
        aligned_pad = rw_mod.parse_director_json(raw_short, num_acts=3, beats_per_act=4)
        self.assertEqual(len(aligned_pad["acts"]), 3)
        for act_str in aligned_pad["acts"]:
            self.assertEqual(len([p for p in act_str.split("||") if p.strip()]), 4)

        raw_long = json.dumps(
            {
                "scene_lock": "9:16 快切街头滑板",
                "acts": [f"第 {i} 镜独立动作" for i in range(1, 9)],
                "soundscape": "Skateboard wheels on concrete, energetic hip-hop beat.",
            },
            ensure_ascii=False,
        )
        aligned_trim = rw_mod.parse_director_json(raw_long, num_acts=4, beats_per_act=1)
        self.assertEqual(len(aligned_trim["acts"]), 4)
        self.assertEqual(aligned_trim["acts"][3], "第 4 镜独立动作")

    def test_prewarm_covers_audition_fl2va_and_production_ref2va_vaes_and_no_fake_mp4(self) -> None:
        a100_40g = rw_mod.resolve_prewarm_ckpt_targets("quality_480p", "A100", high_mem=False, audition_preset="balanced")
        rels_40 = [x["rel_path"] for x in a100_40g["items"]]
        self.assertIn("MiniMax-H3-FL2VA-pruned_rank8_int8_convrot.safetensors", rels_40)
        self.assertIn("MiniMax-H3-Ref2VA-pruned_rank8_int8_convrot.safetensors", rels_40)
        self.assertIn("minimax_h3/minimax_h3_sol_vae_int8_convrot.safetensors", rels_40)
        self.assertIn("minimax_h3/MiniMax-H3-X2-Detail-v1_int8_convrot.safetensors", rels_40)

        l4_q480 = rw_mod.resolve_prewarm_ckpt_targets("quality_480p", "L4", high_mem=False, audition_preset="balanced")
        rels_l4 = [x["rel_path"] for x in l4_q480["items"]]
        self.assertIn("MiniMax-H3-FL2VA-HyperFlow-Flash-14B_int8_convrot.safetensors", rels_l4)
        self.assertIn("MiniMax-H3-Ref2VA-HyperFlow-Flash-14B_int8_convrot.safetensors", rels_l4)
        self.assertIn("minimax_h3/minimax_h3_sol_vae_int8_convrot.safetensors", rels_l4)
        self.assertIn("minimax_h3/MiniMax-H3-X2-Detail-v1_int8_convrot.safetensors", rels_l4)

        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            adapter = FakeAdapter()
            mgr = jm_mod.H3JobManager(adapter=adapter, jobs_dir=tmp_path / "jobs", pro_post_idle_stop_sec=0)
            mgr.drive_upload_poll_sec = 0.01
            try:
                job_id = "prewarm_status_check"
                mgr._jobs[job_id] = {
                    "job_id": job_id,
                    "job_type": "drive_prewarm",
                    "status_text": "",
                    "logs": [],
                }
                seen_status: List[str] = []
                orig_save = mgr._save_job_locked

                def _spy_save(j: Dict[str, Any]) -> None:
                    seen_status.append(str(j.get("status_text") or ""))
                    orig_save(j)

                mgr._save_job_locked = _spy_save  # type: ignore[method-assign]
                ok = mgr._sync_drive_cache_upload(
                    job_id=job_id,
                    acct="free_idle",
                    sess="h3-prewarm-test",
                    remote_base=f"content/h3_jobs/{job_id}/prewarm",
                    step_tag="prewarm",
                    cache_account="auto",
                    local_scratch_dir=tmp_path,
                    cancel_ev=__import__("threading").Event(),
                )
                self.assertTrue(ok)
                self.assertFalse(any("prewarm.mp4" in s for s in seen_status))
                launch_calls = [str(c.get("code") or "") for c in adapter.exec_calls if "--sync-drive-upload" in str(c.get("code") or "")]
                self.assertTrue(len(launch_calls) >= 1)
                self.assertNotIn("/prewarm/output.mp4", launch_calls[0])
            finally:
                mgr.shutdown()

    def test_cpu_aux_workers_stop_runtime_on_connect_disconnect_and_director_reentrancy(self) -> None:
        class _DisconnectOnCreateAdapter(FakeAdapter):
            def exec_code(self, **kwargs: Any) -> Dict[str, Any]:
                self.exec_calls.append(dict(kwargs))
                if kwargs.get("auto_create"):
                    raise RuntimeError("Connection was lost.")
                return {"stdout": "ready\n"}

        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            adapter_d = _DisconnectOnCreateAdapter()
            mgr_d = jm_mod.H3JobManager(adapter=adapter_d, jobs_dir=tmp_path / "jobs_d", pro_post_idle_stop_sec=0)
            try:
                j_dir = mgr_d.start_director_suggest_job(idea="赛博雨夜测试", duration_sec=15, pacing_mode="narrative")
                done_d = _wait_for_state(mgr_d, j_dir["job_id"], {"failed", "completed"}, timeout=5.0)
                self.assertEqual(done_d["state"], "failed")
                self.assertTrue(len(adapter_d.stop_calls) >= 1)
                self.assertEqual(adapter_d.stop_calls[-1]["stop_all_for_account"], False)
            finally:
                mgr_d.shutdown()

            adapter_p = _DisconnectOnCreateAdapter()
            mgr_p = jm_mod.H3JobManager(adapter=adapter_p, jobs_dir=tmp_path / "jobs_p", pro_post_idle_stop_sec=0)
            try:
                j_pw = mgr_p.start_drive_prewarm_job(target_preset="quality_480p", target_gpu="A100")
                done_p = _wait_for_state(mgr_p, j_pw["job_id"], {"failed", "completed"}, timeout=5.0)
                self.assertEqual(done_p["state"], "failed")
                self.assertTrue(len(adapter_p.stop_calls) >= 1)
                self.assertEqual(adapter_p.stop_calls[-1]["stop_all_for_account"], False)
            finally:
                mgr_p.shutdown()

            # Re-entrancy guard: reject second director job while one is active
            mgr_re = jm_mod.H3JobManager(adapter=FakeAdapter(), jobs_dir=tmp_path / "jobs_re", pro_post_idle_stop_sec=0)
            try:
                with mgr_re._lock:
                    mgr_re._jobs["dir_active_1"] = {
                        "job_id": "dir_active_1",
                        "job_type": "director_suggest",
                        "state": "running",
                        "accounts": ["free_idle"],
                    }
                with self.assertRaises(ValueError):
                    mgr_re.start_director_suggest_job(idea="重复点击测试")
            finally:
                mgr_re.shutdown()

    def test_director_drive_cache_remnant_validation_and_upload_failure_isolation(self) -> None:
        import types

        fake_llama_mod = types.ModuleType("llama_cpp")

        class _OkLlama:
            def __init__(self, **kwargs: Any) -> None:
                pass

            def create_chat_completion(self, **kwargs: Any) -> Dict[str, Any]:
                return {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "scene_lock": "16:9 电影写实光影，黑衣剑客立于雨夜长街。",
                                        "acts": ["[0-4s] 远景拉近 || [4-8s] 中景出鞘 || [8-12s] 近景格挡 || [12-15s] 拉远定格"],
                                        "soundscape": "Steady rain on cobblestones and distant thunder.",
                                    },
                                    ensure_ascii=False,
                                )
                            }
                        }
                    ]
                }

        fake_llama_mod.Llama = _OkLlama  # type: ignore[attr-defined]
        upload_kwargs_seen: List[Dict[str, Any]] = []
        fail_upload = {"flag": False}

        class _RemnantDriveHelper:
            def __init__(self, auth_ctx: Dict[str, Any]) -> None:
                self.root_folder_id = str(auth_ctx["root_folder_id"])
                self.ckpts_folder_id = str(auth_ctx["ckpts_folder_id"])

            def ensure_folder(self, name: str, parent_id: str) -> str:
                return "fld_director_gguf"

            def find_child(self, name: str, parent_id: str, *, folder_only: bool = False) -> Optional[Dict[str, Any]]:
                return {"id": "fid_old_remnant", "name": name, "size": "10"}

            def download_file_parallel(self, *args: Any, **kwargs: Any) -> None:
                raise AssertionError("Should not download truncated remnant when HF size mismatches")

            def upload_file_resumable(self, local_path: Path, remote_name: str, *, parent_id: str, **kwargs: Any) -> Dict[str, Any]:
                upload_kwargs_seen.append({"remote_name": remote_name, "parent_id": parent_id, **kwargs})
                if fail_upload["flag"]:
                    raise RuntimeError("Drive upload 503")
                return {"id": "fid_old_remnant"}

        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            auth_file = tmp_path / "auth_full.json"
            auth_file.write_text(
                json.dumps({"access_token": "tok", "root_folder_id": "r1", "ckpts_folder_id": "c1", "allow_ckpt_cache": True}),
                encoding="utf-8",
            )

            def _fake_hf_dl(hf_url: str, dst_path: Path, progress_cb=None) -> int:
                dst_path.parent.mkdir(parents=True, exist_ok=True)
                dst_path.write_bytes(b"FULL_VALID_GGUF_BYTES_999")
                return 25

            with patch.dict(sys.modules, {"llama_cpp": fake_llama_mod}), \
                 patch.object(rw_mod, "_DriveRestHelper", _RemnantDriveHelper), \
                 patch.object(rw_mod, "_probe_hf_head", return_value=("etag_new", 25)), \
                 patch.object(rw_mod, "_download_hf_file_to_ckpt", side_effect=_fake_hf_dl):
                res_ok = rw_mod.run_director_suggest(
                    idea="雨夜长街",
                    duration_sec=15,
                    pacing_mode="narrative",
                    num_acts=1,
                    beats_per_act=4,
                    model_key="qwen25_3b_abliterated",
                    drive_auth_path=auth_file,
                    director_dir=tmp_path / "d1",
                    check_updates=True,
                )
            self.assertTrue(res_ok["ok"])
            self.assertTrue(res_ok.get("drive_uploaded"))
            self.assertEqual(upload_kwargs_seen[0].get("existing_file_id"), "fid_old_remnant")
            self.assertIn("director_gguf/", res_ok["drive_cache_path"])

            # Upload failure must NOT break storyboard result and must clear drive_cache_path
            fail_upload["flag"] = True
            auth_file2 = tmp_path / "auth_full2.json"
            auth_file2.write_text(
                json.dumps({"access_token": "tok", "root_folder_id": "r1", "ckpts_folder_id": "c1", "allow_ckpt_cache": True}),
                encoding="utf-8",
            )
            with patch.dict(sys.modules, {"llama_cpp": fake_llama_mod}), \
                 patch.object(rw_mod, "_DriveRestHelper", _RemnantDriveHelper), \
                 patch.object(rw_mod, "_probe_hf_head", return_value=("etag_new", 25)), \
                 patch.object(rw_mod, "_download_hf_file_to_ckpt", side_effect=_fake_hf_dl):
                res_fail_up = rw_mod.run_director_suggest(
                    idea="雨夜长街",
                    duration_sec=15,
                    pacing_mode="narrative",
                    num_acts=1,
                    beats_per_act=4,
                    model_key="qwen25_3b_abliterated",
                    drive_auth_path=auth_file2,
                    director_dir=tmp_path / "d2",
                    check_updates=True,
                )
            self.assertTrue(res_fail_up["ok"])
            self.assertFalse(res_fail_up.get("drive_uploaded"))
            self.assertEqual(res_fail_up["drive_cache_path"], "")

    def test_humanize_status_body_and_frontend_isolation_contracts(self) -> None:
        import shutil
        import subprocess

        html_txt = (SRC_DIR / "static" / "index.html").read_text(encoding="utf-8")
        js_txt = (SRC_DIR / "static" / "app.js").read_text(encoding="utf-8")
        self.assertIn('id="btnCancelDirector"', html_txt)
        self.assertIn("submitRemixJob", js_txt)
        self.assertIn('mode: "remix"', js_txt)

        node_bin = shutil.which("node")
        if node_bin:
            start_idx = js_txt.index("function formatMmSsZh(")
            end_idx = js_txt.index("function humanizeLogLine(")
            snippet = js_txt[start_idx:end_idx]
            probe_js = (
                snippet
                + "\nconst cases = {\n"
                + '  dl: humanizeStatusBody("Downloading model.safetensors: 45%|====|"),\n'
                + '  dlPrefix: humanizeStatusBody("[WanGP] Downloading model.safetensors: 80%|"),\n'
                + '  swStart: humanizeStatusBody("Sliding Window 1/4 - Starting"),\n'
                + '  swDenoise: humanizeStatusBody("Sliding Window 2/4 - Denoising - Starting"),\n'
                + '  swUp: humanizeStatusBody("Sliding Window 2/4 - Upsampling - Starting"),\n'
                + '  prepMod: humanizeStatusBody("Preparing _modulate_attn weights"),\n'
                + '  qDone: humanizeStatusBody("Queue completed"),\n'
                + '  connLost: humanizeStatusBody("轮询异常: Connection was lost."),\n'
                + "};\n"
                + "console.log(JSON.stringify(cases));\n"
            )
            with tempfile.TemporaryDirectory() as td:
                probe_file = Path(td) / "probe_humanize.js"
                probe_file.write_text(probe_js, encoding="utf-8")
                proc = subprocess.run([node_bin, str(probe_file)], capture_output=True, check=True, timeout=60)
                out = json.loads(proc.stdout.decode("utf-8"))
                self.assertIn("正在下载云端模型权重", out["dl"])
                self.assertNotIn("搬进显卡", out["dl"])
                self.assertIn("正在下载云端模型权重", out["dlPrefix"])
                self.assertIn("准备开始绘制", out["swStart"])
                self.assertIn("第 2/4 段", out["swDenoise"])
                self.assertIn("去噪绘制", out["swDenoise"])
                self.assertIn("高清放大", out["swUp"])
                self.assertIn("编译显卡加速算子", out["prepMod"])
                self.assertIn("封装成片", out["qDone"])
                self.assertIn("瞬断/超时", out["connLost"])

    def test_acts_prompt_fidelity_no_4x_clone_and_micro_act_progression(self) -> None:
        # 1) _build_micro_act_action generates strictly distinct progressive cues for 1 act without || when num_acts > 1
        src_single = ["机甲少女在雨夜天台缓缓拔出光刃"]
        cues_4 = [jm_mod._build_micro_act_action(src_single, i, 4)[0] for i in range(1, 5)]
        self.assertEqual(len(set(cues_4)), 4)
        self.assertEqual(src_single, ["机甲少女在雨夜天台缓缓拔出光刃"])
        self.assertIn("Stage 1/4 - Entry", cues_4[0])
        self.assertIn("Stage 2/4 - Action Progression", cues_4[1])
        self.assertIn("Stage 3/4 - Dynamic Peak", cues_4[2])
        self.assertIn("Stage 4/4 - Flowing Transition", cues_4[3])

        cues_gap = [jm_mod._build_micro_act_action(["第1幕动作", "", "第3幕收尾"], i, 3)[0] for i in range(1, 4)]
        self.assertTrue(all(c.strip() for c in cues_gap))
        self.assertEqual(len(set(cues_gap)), 3)

        # 2) create_job preserves exact user acts without cloning 4x into job['acts_prompt']
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            adapter = FakeAdapter()
            mgr = jm_mod.H3JobManager(adapter=adapter, jobs_dir=tmp_path / "jobs", pro_post_idle_stop_sec=0)
            try:
                with patch.object(mgr, "_launch_phase_thread", return_value=None):
                    j15 = mgr.create_and_start_job(
                        mode="free",
                        accounts=["free_1"],
                        account_tiers={"free_1": "free"},
                        gpu="T4",
                        high_mem=False,
                        duration_sec=15,
                        preset_key="balanced",
                        scene_lock="anime girl in neon rain",
                        acts=["第1幕唯一动作", "", "", ""],
                        soundscape="rain ambience",
                        seed=2028,
                        title="short15",
                        skip_audition=False,
                        drive_cache=False,
                    )
                    self.assertEqual(j15["acts_prompt"], ["第1幕唯一动作"])

                    j_gap = mgr.create_and_start_job(
                        mode="pro",
                        accounts=["pro_1"],
                        account_tiers={"pro_1": "pro"},
                        gpu="L4",
                        high_mem=False,
                        duration_sec=60,
                        preset_key="balanced",
                        scene_lock="anime girl in neon rain",
                        acts=["第1幕起手", "", "第3幕推进", ""],
                        soundscape="rain ambience",
                        seed=2028,
                        title="gap60",
                        skip_audition=False,
                        force_interrupt=True,
                        drive_cache=False,
                    )
                    self.assertEqual(j_gap["acts_prompt"], ["第1幕起手", "", "第3幕推进"])

                    j_empty = mgr.create_and_start_job(
                        mode="free",
                        accounts=["free_1"],
                        account_tiers={"free_1": "free"},
                        gpu="T4",
                        high_mem=False,
                        duration_sec=5,
                        preset_key="speed",
                        scene_lock="anime girl in neon rain",
                        acts=["", "   "],
                        soundscape="",
                        seed=2028,
                        title="empty5",
                        skip_audition=False,
                        force_interrupt=True,
                        drive_cache=False,
                    )
                    self.assertEqual(len(j_empty["acts_prompt"]), 1)
                    self.assertTrue(j_empty["acts_prompt"][0].strip())
            finally:
                mgr.shutdown()

    def test_workbench_tabs_visual_beat_timeline_and_js_contracts(self) -> None:
        import shutil
        import subprocess

        html_txt = (SRC_DIR / "static" / "index.html").read_text(encoding="utf-8")
        js_txt = (SRC_DIR / "static" / "app.js").read_text(encoding="utf-8")

        self.assertRegex(html_txt, r'/static/styles\.css\?v=\d+')
        self.assertRegex(html_txt, r'/static/app\.js\?v=\d+')
        self.assertIn('role="tablist"', html_txt)
        self.assertNotIn("innerHTML", js_txt)
        self.assertIn("humanizeStatusBody", js_txt)
        self.assertIn("submitRemixJob", js_txt)
        self.assertIn("maybeBackfillTemplateActsOnExpand", js_txt)

        tab_and_editor_ids = [
            "tabBtnScript", "tabBtnDirector", "tabBtnRemix",
            "tabPanelScript", "tabPanelDirector", "tabPanelRemix",
            "directorPanel", "directorIdeaInput", "directorModelSelect",
            "btnDirectorSuggest", "btnCancelDirector", "btnApplyDirectorResult", "directorHint",
            "btnDirectorApplyAndEdit", "directorPreviewCard",
            "sceneLockInput", "actsGrid", "act1Input", "act2Input", "act3Input", "act4Input",
            "btnSplitBeats", "promptLintWarn", "hallucinationWarn",
            "soundscapeInput", "titleInput", "seedInput",
            "remixPanel", "remixVideoInput", "btnRemixExtract", "remixExtractStatus",
            "remixFramesGrid", "remixSubmitRow", "btnStartRemix",
            "btnStartAudition", "btnSkipAudition", "refImageInput", "bgmAudioInput",
        ]
        for dom_id in tab_and_editor_ids:
            self.assertIn(f'id="{dom_id}"', html_txt, f"Missing workbench DOM id: {dom_id}")

        node_bin = shutil.which("node")
        if node_bin:
            subprocess.run([node_bin, "--check", str(SRC_DIR / "static" / "app.js")], check=True, timeout=60)
            s_idx = js_txt.index("function getBeatTimeTags(")
            e_idx = js_txt.index("function renderBeatTimelineForAct(")
            beat_snippet = js_txt[s_idx:e_idx]
            probe_js = (
                beat_snippet
                + "\nconst parsed4 = parseActToBeats('[0-4s] 起手 || [4-8s] 推进 || [8-12s] 特写 || [12-15s] 定格', 4);\n"
                + "const sparse4 = parseActToBeats('[0-4s] 起手 || [8-12s] 特写', 4);\n"
                + "const reassembled = assembleBeatsToAct(parsed4, 4);\n"
                + "const single = parseActToBeats('单句无分隔动作', 4);\n"
                + "console.log(JSON.stringify({ parsed4, sparse4, reassembled, single }));\n"
            )
            with tempfile.TemporaryDirectory() as td:
                pf = Path(td) / "probe_beats.js"
                pf.write_text(probe_js, encoding="utf-8")
                proc = subprocess.run([node_bin, str(pf)], capture_output=True, check=True, timeout=60)
                out = json.loads(proc.stdout.decode("utf-8"))
                self.assertEqual(out["parsed4"], ["起手", "推进", "特写", "定格"])
                self.assertEqual(out["sparse4"], ["起手", "", "特写", ""])
                self.assertEqual(out["reassembled"], "[0-4s] 起手 || [4-8s] 推进 || [8-12s] 特写 || [12-15s] 定格")
                self.assertEqual(out["single"], ["单句无分隔动作", "", "", ""])

    def test_sidebar_compact_accounts_goal_drive_dom_contracts(self) -> None:
        html_txt = (SRC_DIR / "static" / "index.html").read_text(encoding="utf-8")
        css_txt = (SRC_DIR / "static" / "styles.css").read_text(encoding="utf-8")
        js_txt = (SRC_DIR / "static" / "app.js").read_text(encoding="utf-8")

        sidebar_ids = [
            "modeFree", "modePro", "modeNotice", "accountList", "btnPoolRefresh",
            "waitPolicySelect", "waitPolicyLinkHint", "gpuSelect", "highMemCheck",
            "dur5", "dur15", "dur30", "dur60", "pacingModeSelect",
            "auditionPresetSelect", "presetSelect", "etaBadge",
            "goalModeCheck", "goalModeOptions", "goalAutoAnchorCheck",
            "goalMaxHoursSelect", "goalMinCcuInput",
            "driveCacheCheck", "driveCacheOptions", "driveCacheAccountSelect",
            "driveCheckUpdatesCheck", "driveCacheStatusHint", "btnDrivePrewarm",
            "btnDriveSettingsToggle", "drivePrewarmStatus", "driveActionBox",
            "btnDriveOpenUrl", "btnDriveEnableUrl", "btnDriveRecheck",
            "btnBannerShutdown", "livePreviewBox",
        ]
        for dom_id in sidebar_ids:
            self.assertIn(f'id="{dom_id}"', html_txt, f"Missing sidebar DOM id: {dom_id}")

        self.assertIn("grid-template-columns: repeat(2, minmax(0, 1fr))", css_txt)
        self.assertIn("syncGoalWaitPolicyLink", js_txt)

    def test_winerror5_transient_classification_and_adapter_retry(self) -> None:
        import subprocess
        import tempfile
        from unittest.mock import patch

        import bridge_adapter as ba_mod
        import bridge_worker_cli as bw_mod

        self.assertTrue(jm_mod._is_failover_error("[WinError 5] 拒绝访问。"))
        self.assertTrue(jm_mod._is_failover_error("PermissionError: [WinError 32] 另一个程序正在使用此文件"))
        self.assertEqual(jm_mod._classify_acquire_error("[WinError 5] 拒绝访问。", "EXECUTION_ERROR"), "transient")
        self.assertEqual(jm_mod._classify_acquire_error("[WinError 5] 拒绝访问。", "PermissionError"), "transient")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            adapter = ba_mod.ColabBridgeAdapter(root)
            calls = {"n": 0}

            def _flaky_run(*args, **kwargs):
                calls["n"] += 1
                if calls["n"] < 3:
                    raise PermissionError(13, "拒绝访问。", None, 5)
                return subprocess.CompletedProcess(
                    args=args[0],
                    returncode=0,
                    stdout=json.dumps({"ok": True, "data": {"accounts": [{"account": "a1"}]}}).encode("utf-8"),
                    stderr=b"",
                )

            with (
                patch.object(
                    adapter,
                    "resolve_runtime_paths",
                    return_value={
                        "ok": True,
                        "mode": "workspace_shared",
                        "python": root / "python.exe",
                        "src_dir": root,
                        "home_dir": root,
                    },
                ),
                patch.object(ba_mod.time, "sleep"),
                patch.object(ba_mod.subprocess, "run", side_effect=_flaky_run),
            ):
                adapter.worker_cli = root / "worker.py"
                adapter.worker_cli.write_text("# stub", encoding="utf-8")
                out = adapter._call("list_accounts", {"refresh_usage": False})
                self.assertEqual(out, {"accounts": [{"account": "a1"}]})
                self.assertEqual(calls["n"], 3)

            # Idempotent read RPC returning JSON PermissionError envelope should also retry cleanly.
            rpc_calls = {"n": 0}

            def _flaky_rpc(*args, **kwargs):
                rpc_calls["n"] += 1
                if rpc_calls["n"] == 1:
                    return subprocess.CompletedProcess(
                        args=args[0],
                        returncode=1,
                        stdout=json.dumps(
                            {"ok": False, "error": "[WinError 5] 拒绝访问。", "code": "PermissionError"}
                        ).encode("utf-8"),
                        stderr=b"",
                    )
                return subprocess.CompletedProcess(
                    args=args[0],
                    returncode=0,
                    stdout=json.dumps({"ok": True, "data": {"ok": True, "gpu_eligible": True}}).encode("utf-8"),
                    stderr=b"",
                )

            with (
                patch.object(
                    adapter,
                    "resolve_runtime_paths",
                    return_value={
                        "ok": True,
                        "mode": "workspace_shared",
                        "python": root / "python.exe",
                        "src_dir": root,
                        "home_dir": root,
                    },
                ),
                patch.object(ba_mod.time, "sleep"),
                patch.object(ba_mod.subprocess, "run", side_effect=_flaky_rpc),
            ):
                out2 = adapter._call("probe_account_eligibility", {"account": "a1", "gpu": "T4"})
                self.assertTrue(out2.get("gpu_eligible"))
                self.assertEqual(rpc_calls["n"], 2)

            # Mutating exec_code(auto_create=True) RPC error envelope must NOT blindly double-assign inside _call.
            create_calls = {"n": 0}

            def _fail_create_rpc(*args, **kwargs):
                create_calls["n"] += 1
                return subprocess.CompletedProcess(
                    args=args[0],
                    returncode=1,
                    stdout=json.dumps(
                        {"ok": False, "error": "[WinError 5] 拒绝访问。", "code": "EXECUTION_ERROR"}
                    ).encode("utf-8"),
                    stderr=b"",
                )

            with (
                patch.object(
                    adapter,
                    "resolve_runtime_paths",
                    return_value={
                        "ok": True,
                        "mode": "workspace_shared",
                        "python": root / "python.exe",
                        "src_dir": root,
                        "home_dir": root,
                    },
                ),
                patch.object(ba_mod.time, "sleep"),
                patch.object(ba_mod.subprocess, "run", side_effect=_fail_create_rpc),
            ):
                with self.assertRaises(ba_mod.BridgeAdapterError):
                    adapter._call("exec_code", {"account": "a1", "code": "print(1)", "auto_create": True})
                self.assertEqual(create_calls["n"], 1)

            # In-process patch on storage.atomic_write_bytes should retry WinError 5 on os.replace.
            fake_storage = type("FakeStorage", (), {})()
            attempts_st = {"n": 0}

            def _orig_awb(p: Path, payload: bytes) -> None:
                attempts_st["n"] += 1
                if attempts_st["n"] < 3:
                    raise PermissionError(13, "拒绝访问。", None, 5)
                Path(p).write_bytes(payload)

            fake_storage.atomic_write_bytes = _orig_awb
            bw_mod._patch_bridge_storage_retries(fake_storage)
            target_f = root / "state.json"
            with patch.object(bw_mod.time, "sleep"):
                fake_storage.atomic_write_bytes(target_f, b"{}")
            self.assertEqual(attempts_st["n"], 3)
            self.assertEqual(target_f.read_bytes(), b"{}")

    def test_winerror5_poll_reconnect_and_preemption_resilience(self) -> None:
        import tempfile
        import threading
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as td:
            jobs_dir = Path(td) / "jobs"
            fake_vid = Path(td) / "dummy.mp4"
            fake_vid.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 2048)

            poll_hits = {"n": 0}
            assign_hits = {"n": 0}

            class _FlakyWinAdapter:
                def list_accounts(self, refresh_usage: bool = False) -> Dict[str, Any]:
                    return {"accounts": [{"account": "free1", "tier": "free"}]}

                def list_runtimes(self, account: Optional[str] = None, sync_remote: bool = False) -> Dict[str, Any]:
                    return {"runtimes": []}

                def probe_account_eligibility(self, account: str, gpu: str = "T4") -> Dict[str, Any]:
                    return {"ok": True, "gpu_eligible": True, "assignments_count": 0}

                def adopt_runtime(self, account: str, session_name: str, gpu: str = "T4") -> Dict[str, Any]:
                    return {"ok": True, "adopted": False}

                def upload_file(self, **kwargs) -> Dict[str, Any]:
                    return {"ok": True}

                def exec_code(self, **kwargs) -> Dict[str, Any]:
                    code = str(kwargs.get("code") or "")
                    if kwargs.get("auto_create"):
                        assign_hits["n"] += 1
                        if assign_hits["n"] == 1:
                            raise PermissionError(13, "拒绝访问。", None, 5)
                        return {"ok": True, "stdout": "ready\n"}
                    if "pid_alive" in code:
                        poll_hits["n"] += 1
                        if poll_hits["n"] == 1:
                            raise PermissionError(13, "拒绝访问。", None, 5)
                        return {"ok": True, "stdout": json.dumps({"stage": "done", "step_pct": 100, "message": "ok"}) + "\n"}
                    return {"ok": True, "stdout": json.dumps({"started": True, "pid": 1234}) + "\n"}

                def download_file(self, **kwargs) -> Dict[str, Any]:
                    Path(kwargs["local_path"]).write_bytes(fake_vid.read_bytes())
                    return {"ok": True}

                def stop_runtime(self, **kwargs) -> Dict[str, Any]:
                    return {"ok": True}

            mgr = jm_mod.H3JobManager(
                adapter=_FlakyWinAdapter(),
                jobs_dir=jobs_dir,
                heartbeat_interval_sec=0.05,
                t4_retry_schedule_sec=(0.05, 0.05),
                t4_stagger_sec=0.01,
            )
            try:
                job_id = "20261203_999999_win5"
                with mgr._lock:
                    mgr._jobs[job_id] = {
                        "job_id": job_id,
                        "mode": "free",
                        "accounts": ["free1"],
                        "account_tiers": {"free1": "free"},
                        "gpu": "T4",
                        "high_mem": False,
                        "wait_policy": "balanced_15m",
                        "goal_mode": True,
                        "goal_max_hours": 1.0,
                        "drive_cache": False,
                        "state": "running",
                        "logs": [],
                        "goal_stats": {},
                        "gpu_wait": {},
                    }
                    mgr._save_job_locked(mgr._jobs[job_id])

                with patch.object(jm_mod.time, "sleep"):
                    out_mp4 = Path(td) / "out.mp4"
                    acct, sess = mgr._run_free_with_t4_preemption(
                        job_id=job_id,
                        step_tag="audition",
                        spec={"task_type": "audition"},
                        local_out_mp4=out_mp4,
                        uploads=[],
                        cancel_ev=threading.Event(),
                    )
                self.assertEqual(acct, "free1")
                self.assertEqual(assign_hits["n"], 2)
                self.assertGreaterEqual(poll_hits["n"], 2)
                self.assertTrue(out_mp4.is_file())
                j_done = mgr.get_job(job_id) or {}
                self.assertTrue(any("原地重连" in ln for ln in j_done.get("logs") or []))
            finally:
                mgr.shutdown()

    def test_vision_director_t4_7b_backend_and_fallback(self) -> None:
        self.assertIn("cpu_3b", rw_mod.VISION_DIRECTOR_MODELS)
        self.assertIn("gpu_t4_7b", rw_mod.VISION_DIRECTOR_MODELS)
        m7 = rw_mod.VISION_DIRECTOR_MODELS["gpu_t4_7b"]
        self.assertEqual(m7["key"], "qwen25_vl_7b")
        self.assertEqual(m7["filename"], "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf")
        self.assertEqual(m7["mmproj_filename"], "mmproj-Qwen2.5-VL-7B-Instruct-Q8_0.gguf")
        self.assertTrue(m7["use_gpu"])
        self.assertEqual(rw_mod.VISION_DIRECTOR_MODEL["key"], "qwen25_vl_3b")

        with tempfile.TemporaryDirectory() as td:
            jobs_dir = Path(td) / "jobs"
            seen_gpus: List[Any] = []

            class _FallbackT4Adapter:
                def list_accounts(self, refresh_usage: bool = False) -> Dict[str, Any]:
                    return {"accounts": [{"account": "free1", "tier": "free", "active_runtimes": [], "cooldowns": {}}]}

                def list_runtimes(self, sync_remote: bool = False) -> Dict[str, Any]:
                    return {"runtimes": []}

                def upload_file(self, **kwargs) -> Dict[str, Any]:
                    return {"ok": True}

                def exec_code(self, **kwargs) -> Dict[str, Any]:
                    code = str(kwargs.get("code") or "")
                    gpu_val = kwargs.get("gpu")
                    if kwargs.get("auto_create"):
                        seen_gpus.append(gpu_val)
                        if gpu_val == "T4":
                            raise RuntimeError("T4 quota exhausted")
                        return {"ok": True, "stdout": "cpu_fallback_ready\n"}
                    if "LAUNCHED:" in code:
                        return {"ok": True, "stdout": "LAUNCHED:4321\n"}
                    return {
                        "ok": True,
                        "stdout": json.dumps(
                            {
                                "alive": False,
                                "status": {"stage": "done", "step_pct": 100.0, "message": "done"},
                                "output": {
                                    "scene_lock": "anime hero in neon rain",
                                    "acts": [f"shot {i} motion" for i in range(1, 13)],
                                    "act_envs": ["" for _ in range(12)],
                                    "soundscape": "rain",
                                    "vision_backend": "cpu_3b",
                                    "gpu_offload": False,
                                    "elapsed_sec": 12.3,
                                },
                            },
                            ensure_ascii=False,
                        )
                        + "\n",
                    }

                def stop_runtime(self, **kwargs) -> Dict[str, Any]:
                    return {"ok": True}

            mgr = jm_mod.H3JobManager(adapter=_FallbackT4Adapter(), jobs_dir=jobs_dir, drive_upload_poll_sec=0.05)
            try:
                k3 = mgr._build_vision_director_cache_key(
                    images_sha256="abc", image_count=1, multi_ref_mode="single",
                    num_acts=12, beats_per_act=1, duration_sec=60,
                    pacing_mode="fast_cut", compute_mode="free", user_hint="hi",
                    model_key="qwen25_vl_3b",
                )
                k7 = mgr._build_vision_director_cache_key(
                    images_sha256="abc", image_count=1, multi_ref_mode="single",
                    num_acts=12, beats_per_act=1, duration_sec=60,
                    pacing_mode="fast_cut", compute_mode="free", user_hint="hi",
                    model_key="qwen25_vl_7b",
                )
                self.assertNotEqual(k3, k7)

                from PIL import Image
                buf = io.BytesIO()
                Image.new("RGB", (64, 64), (80, 90, 120)).save(buf, format="JPEG")
                job = mgr.start_vision_director_job(
                    ref_images=[("test.jpg", buf.getvalue())],
                    duration_sec=60,
                    pacing_mode="fast_cut",
                    vision_backend="gpu_t4_7b",
                    bypass_cache=True,
                    drive_cache=False,
                )
                jid = job["job_id"]
                deadline = time.time() + 10.0
                while time.time() < deadline:
                    cur = mgr.get_job(jid) or {}
                    if cur.get("state") in {"completed", "failed"}:
                        break
                    time.sleep(0.05)
                cur = mgr.get_job(jid) or {}
                self.assertEqual(cur.get("state"), "completed", cur.get("error"))
                self.assertEqual(seen_gpus, ["T4", None])
                self.assertEqual(cur.get("vision_backend"), "cpu_3b")
                self.assertEqual(len((cur.get("director_result") or {}).get("acts") or []), 12)
            finally:
                mgr.shutdown()

        repo_root = Path(__file__).resolve().parent.parent
        ux_js = (repo_root / "src" / "static" / "workbench_ux.js").read_text(encoding="utf-8")
        self.assertIn("visionBackendSelect", ux_js)
        self.assertIn("gpu_t4_7b", ux_js)
        self.assertIn("_startVisionDirector(ideaInput)", ux_js)
        app_js = (repo_root / "src" / "static" / "app.js").read_text(encoding="utf-8")
        self.assertIn("tStart}–${tEnd}s", app_js)

    def test_t4_multimodal_highres_custom_gguf_and_config_isolation(self) -> None:
        from PIL import Image

        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            # 1) High-res single image & native multi-image (2-6) & 2-sheet (14) on GPU
            big_buf = io.BytesIO()
            Image.new("RGB", (1920, 1080), (40, 80, 120)).save(big_buf, format="JPEG")
            big_raw = big_buf.getvalue()

            n1, sha1, paths1 = jm_mod.H3JobManager._prepare_vision_inputs(
                [("hero.jpg", big_raw)], tmp_path / "g1", use_gpu=True
            )
            self.assertEqual(n1, 1)
            self.assertEqual(len(paths1), 1)
            with Image.open(paths1[0]) as im1:
                self.assertGreater(max(im1.size), 448)
                self.assertLessEqual(max(im1.size), 1008)
                self.assertLessEqual(im1.size[0] * im1.size[1], 650_000)

            n4, _, paths4 = jm_mod.H3JobManager._prepare_vision_inputs(
                [(f"f{i}.jpg", big_raw) for i in range(4)], tmp_path / "g4", use_gpu=True
            )
            self.assertEqual(n4, 4)
            self.assertEqual(len(paths4), 4)
            with Image.open(paths4[0]) as im4:
                self.assertLessEqual(max(im4.size), 560)

            n14, _, paths14 = jm_mod.H3JobManager._prepare_vision_inputs(
                [(f"s{i}.jpg", big_raw) for i in range(14)], tmp_path / "g14", use_gpu=True
            )
            self.assertEqual(n14, 14)
            self.assertEqual(len(paths14), 2)

            # 2) Native multi-image prompt messages
            msgs = rw_mod.build_vision_director_messages(
                image_data_uris=["data:image/jpeg;base64,AAA", "data:image/jpeg;base64,BBB"],
                image_count=2,
                multi_ref_mode="chain",
                num_acts=1,
            )
            user_parts = msgs[1]["content"]
            img_parts = [p for p in user_parts if isinstance(p, dict) and p.get("type") == "image_url"]
            self.assertEqual(len(img_parts), 2)
            self.assertTrue(any(isinstance(p, dict) and "Panel #1" in str(p.get("text") or "") for p in user_parts))

            # 3) Custom GGUF + mmproj API validation & /api/config exposure
            adapter = FakeAdapter()
            app = main_mod.create_app(
                config_override={"jobs_dir": str(tmp_path / "jobs"), "pro_post_idle_stop_sec": 0},
                adapter_override=adapter,
            )
            client = TestClient(app)
            try:
                # Reject unsafe/non-gguf URLs
                r_bad1 = client.post(
                    "/api/director/vision-custom",
                    json={
                        "enabled": True,
                        "label": "BadLocal",
                        "device": "gpu_t4",
                        "handler_type": "qwen25_vl",
                        "gguf_url": "http://127.0.0.1/model.gguf",
                        "mmproj_url": "https://huggingface.co/a/b/resolve/main/mmproj.gguf",
                    },
                )
                self.assertEqual(r_bad1.status_code, 400)

                r_bad2 = client.post(
                    "/api/director/vision-custom",
                    json={
                        "enabled": True,
                        "label": "BadExt",
                        "device": "gpu_t4",
                        "handler_type": "qwen25_vl",
                        "gguf_url": "https://huggingface.co/a/b/resolve/main/model.safetensors",
                        "mmproj_url": "https://huggingface.co/a/b/resolve/main/mmproj.gguf",
                    },
                )
                self.assertEqual(r_bad2.status_code, 400)

                # Accept valid HTTPS .gguf pair
                r_ok = client.post(
                    "/api/director/vision-custom",
                    json={
                        "enabled": True,
                        "label": "Custom VL 7B",
                        "device": "gpu_t4",
                        "handler_type": "qwen25_vl",
                        "gguf_url": "https://huggingface.co/example-org/vl-7b/resolve/main/model-q4.gguf",
                        "mmproj_url": "https://huggingface.co/example-org/vl-7b/resolve/main/mmproj-q8.gguf",
                    },
                )
                self.assertEqual(r_ok.status_code, 200, r_ok.text)
                models = r_ok.json().get("vision_director_models") or {}
                self.assertIn("custom_local", models)
                self.assertTrue(models["custom_local"]["use_gpu"])

                r_cfg = client.get("/api/config")
                self.assertEqual(r_cfg.status_code, 200)
                self.assertIn("custom_local", r_cfg.json().get("vision_director_models") or {})
            finally:
                app.state.job_mgr.shutdown()

        # 4) Frontend hygiene: zero innerHTML + persistence + custom UI
        repo_root = Path(__file__).resolve().parent.parent
        ux_js = (repo_root / "src" / "static" / "workbench_ux.js").read_text(encoding="utf-8")
        self.assertNotIn("innerHTML", ux_js)
        self.assertIn("h3_vision_backend", ux_js)
        self.assertIn("btnSaveVisionCustom", ux_js)
        self.assertIn("story_transitions", ux_js)

        # 5) 4 images + 60s fast_cut => 12 acts (NOT truncated to 3) + multi-act story_transitions prompt & parser
        msgs_4x12 = rw_mod.build_vision_director_messages(
            image_data_uris=[f"data:image/jpeg;base64,IMG{i}" for i in range(4)],
            image_count=4,
            multi_ref_mode="chain",
            num_acts=12,
            beats_per_act=1,
            duration_sec=60,
            pacing_mode="fast_cut",
        )
        sys_txt = msgs_4x12[0]["content"]
        usr_txt = "\n".join(str(p.get("text") or "") for p in msgs_4x12[1]["content"] if isinstance(p, dict))
        self.assertIn("story_transitions", sys_txt)
        self.assertIn("Acts 1-4: progressive story & transition bridging #1->#2", usr_txt)
        self.assertIn("Acts 5-8: progressive story & transition bridging #2->#3", usr_txt)
        self.assertIn("Acts 9-12: progressive story & transition bridging #3->#4", usr_txt)

        parsed_tr = rw_mod.parse_director_json(
            json.dumps({
                "scene_lock": "anime 16:9 hero",
                "story_transitions": ["#1->#2: tracking forward", "#2->#3: dolly right"],
                "acts": [f"act {i}" for i in range(1, 13)],
                "act_envs": [f"env {i}" for i in range(1, 13)],
                "soundscape": "wind",
            }),
            num_acts=12,
            beats_per_act=1,
        )
        self.assertEqual(len(parsed_tr["story_transitions"]), 2)
        self.assertEqual(len(parsed_tr["acts"]), 12)

        with tempfile.TemporaryDirectory() as td2:
            mgr2 = jm_mod.H3JobManager(adapter=FakeAdapter(), jobs_dir=Path(td2) / "jobs")
            try:
                with patch.object(mgr2, "_run_vision_director_worker", return_value=None):
                    j60 = mgr2.start_vision_director_job(
                        ref_images=[(f"p{i}.jpg", big_raw) for i in range(4)],
                        multi_ref_mode="chain",
                        duration_sec=60,
                        pacing_mode="fast_cut",
                        vision_backend="gpu_t4_7b",
                        bypass_cache=True,
                        drive_cache=False,
                    )
                self.assertEqual(j60["duration_sec"], 60)
                self.assertEqual(j60["num_acts"], 12)
                self.assertEqual(j60["pacing_mode"], "fast_cut")
            finally:
                mgr2.shutdown()

        # 6) Multi-slot local custom models (GGUF + transformers_4bit NF4/FP16/SDPA)
        self.assertIn("qwen3_vl", rw_mod.VISION_HANDLER_MAP)
        self.assertTrue(callable(getattr(rw_mod, "_run_vision_transformers_4bit", None)))
        with tempfile.TemporaryDirectory() as td3:
            tmp3 = Path(td3)
            app3 = main_mod.create_app(
                config_override={"jobs_dir": str(tmp3 / "jobs"), "pro_post_idle_stop_sec": 0},
                adapter_override=FakeAdapter(),
            )
            client3 = TestClient(app3)
            try:
                r_bad_repo = client3.post(
                    "/api/director/vision-custom-models",
                    json={"action": "upsert", "slot": {"engine": "transformers_4bit", "hf_repo_id": "../evil/repo"}},
                )
                self.assertEqual(r_bad_repo.status_code, 400)

                r_add_hf = client3.post(
                    "/api/director/vision-custom-models",
                    json={
                        "action": "upsert",
                        "slot": {
                            "id": "qwen3_8b",
                            "label": "Qwen3-VL-8B",
                            "engine": "transformers_4bit",
                            "hf_repo_id": "Qwen/Qwen3-VL-8B-Instruct",
                            "arch_family": "qwen3_vl",
                            "max_pixels": 602112,
                        },
                    },
                )
                self.assertEqual(r_add_hf.status_code, 200, r_add_hf.text)
                self.assertIn("custom_qwen3_8b", r_add_hf.json()["vision_director_models"])
                self.assertEqual(r_add_hf.json()["vision_director_models"]["custom_qwen3_8b"]["engine"], "transformers_4bit")

                r_del = client3.post(
                    "/api/director/vision-custom-models",
                    json={"action": "delete", "id": "qwen3_8b"},
                )
                self.assertEqual(r_del.status_code, 200)
                self.assertNotIn("custom_qwen3_8b", r_del.json()["vision_director_models"])

                # 7) 5 built-in tiers + <think> tag stripping + thinking_mode slot persistence
                r_cfg5 = client3.get("/api/config")
                self.assertEqual(r_cfg5.status_code, 200)
                vm5 = r_cfg5.json()["vision_director_models"]
                for k in ("cpu_3b", "gpu_t4_7b", "gpu_t4_qwen3_8b", "gpu_t4_qwen3_8b_thinking", "gpu_t4_minicpm_v45"):
                    self.assertIn(k, vm5)
                self.assertTrue(vm5["gpu_t4_qwen3_8b_thinking"]["thinking_mode"])

                think_raw = (
                    "<think>Let me analyze {panel: 1 -> 2} carefully before JSON.</think>\n"
                    + json.dumps({
                        "scene_lock": "2D anime 16:9",
                        "acts": ["act1 continuous walk", "act2 smooth turn"],
                        "act_envs": ["night street", "neon alley"],
                        "soundscape": "footsteps",
                    })
                )
                parsed_thk = rw_mod.parse_director_json(think_raw, num_acts=2, beats_per_act=1)
                self.assertEqual(parsed_thk["scene_lock"], "2D anime 16:9")
                self.assertEqual(parsed_thk["acts"], ["act1 continuous walk", "act2 smooth turn"])

                r_thk_slot = client3.post(
                    "/api/director/vision-custom-models",
                    json={
                        "action": "upsert",
                        "slot": {
                            "id": "my_think",
                            "label": "My Thinking VL",
                            "engine": "transformers_4bit",
                            "hf_repo_id": "Qwen/Qwen3-VL-8B-Thinking",
                            "arch_family": "qwen3_vl",
                            "max_pixels": 602112,
                            "thinking_mode": True,
                        },
                    },
                )
                self.assertEqual(r_thk_slot.status_code, 200)
                self.assertTrue(r_thk_slot.json()["vision_director_models"]["custom_my_think"]["thinking_mode"])
            finally:
                app3.state.job_mgr.shutdown()

        ux_js2 = (repo_root / "src" / "static" / "workbench_ux.js").read_text(encoding="utf-8")
        self.assertIn("optgroup", ux_js2)
        self.assertIn("_applyVisionCustomTemplate", ux_js2)
        self.assertNotIn("innerHTML", ux_js2)
