import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from prompt_engine import (
    H3_BLUEPRINTS,
    auto_fix_prompts,
    build_byo_chat_pack,
    compile_structured_shots,
    import_byo_chat_json,
    lint_prompts,
)
from remote_worker import PRESET_MAP, TEMPLATES, build_director_messages, build_wan2gp_task, resolve_runtime_plan
from jm_pipeline import _build_storyboard_kf_prompts
import video_media
from video_media import parse_freezedetect_stderr


class TestFreezeDetectAndPromptEngine(unittest.TestCase):
    def test_parse_freezedetect_stderr_segments_and_trailing_eof(self):
        stderr = (
            "[freezedetect @ 0x1] lavfi.freezedetect.freeze_start: 10.125\n"
            "[freezedetect @ 0x1] lavfi.freezedetect.freeze_end: 18.000\n"
            "[freezedetect @ 0x1] lavfi.freezedetect.freeze_duration: 7.875\n"
            "[freezedetect @ 0x1] lavfi.freezedetect.freeze_start: 30.500\n"
        )
        rep = parse_freezedetect_stderr(stderr, total_duration=33.5, min_duration_sec=2.5)
        self.assertTrue(rep["ok"])
        self.assertEqual(rep["freeze_count"], 2)
        self.assertTrue(rep["has_long_freeze"])
        self.assertAlmostEqual(rep["max_freeze_sec"], 7.875, places=3)
        self.assertAlmostEqual(rep["segments"][1]["duration"], 3.0, places=2)

    def test_parse_freezedetect_stderr_clean(self):
        rep = parse_freezedetect_stderr("frame=120 fps=24\n", total_duration=5.0, min_duration_sec=2.5)
        self.assertTrue(rep["ok"])
        self.assertEqual(rep["freeze_count"], 0)
        self.assertFalse(rep["has_long_freeze"])

    def test_lint_flags_freeze_antigravity_and_pw_speed(self):
        res = lint_prompts(
            "哥特教堂，两人静止对峙",
            ["广角中景，她腾空旋身下劈后收力停住定格，切近景再拉全景平稳收尾"],
            pacing_mode="narrative",
            preset_key="speed",
        )
        codes = {it["code"] for it in res["issues"]}
        self.assertFalse(res["ok"])
        self.assertIn("FREEZE_TRIGGER", codes)
        self.assertIn("ANTIGRAVITY_RISK", codes)
        self.assertIn("PW_SHOT_CONFLICT", codes)
        self.assertIn("PW_SPEED_FREEZE_RISK", codes)

    def test_autofix_scrubs_freeze_and_antigravity(self):
        fixed = auto_fix_prompts(
            "两人对峙片刻",
            ["她腾空旋身下劈后收力停住并平稳收尾"],
            pacing_mode="fast_cut",
            preset_key="balanced",
        )
        self.assertTrue(fixed["lint"]["ok"])
        self.assertEqual(fixed["lint"]["errors"], 0)
        self.assertNotIn("定格", fixed["acts"][0])
        self.assertNotIn("腾空", fixed["acts"][0])

    def test_all_curated_blueprints_pass_lint_cleanly(self):
        for key, bp in H3_BLUEPRINTS.items():
            rep = lint_prompts(
                bp["scene_lock"],
                bp["acts"],
                pacing_mode=bp["pacing_mode"],
                preset_key=bp["preset_key"],
            )
            self.assertTrue(rep["ok"], f"Blueprint {key} failed lint: {rep['issues']}")
            self.assertEqual(rep["errors"], 0, f"Blueprint {key} has errors: {rep['issues']}")

    def test_compile_structured_shots_zero_ai(self):
        out = compile_structured_shots(
            {
                "style": "Dark gothic 35mm cinema",
                "aspect_ratio": "16:9",
                "subject_anchor": "Two agile fighters in gothic attire",
                "environment_lighting": "Candlelit stone cathedral nave",
                "pacing_mode": "fast_cut",
                "preset_key": "balanced",
                "shots": [
                    {
                        "shot_size": "medium_full",
                        "camera_motion": "track_follow",
                        "subject_action": "Fighter A steps forward delivering a grounded kick while Fighter B blocks",
                        "env_reaction": "Dust swirls across sunlit tiles",
                    }
                ],
            }
        )
        self.assertTrue(out["lint"]["ok"])
        self.assertEqual(len(out["acts"]), 1)
        self.assertIn("Medium full shot", out["acts"][0])
        self.assertIn("camera tracks", out["acts"][0].lower())

    def test_byo_chat_pack_and_import_roundtrip(self):
        pack = build_byo_chat_pack("双修女教堂对决", duration_sec=30, pacing_mode="fast_cut", num_acts=6, beats_per_act=1)
        self.assertIn("严禁出现任何静止/冻结诱发词", pack)
        self.assertIn("One dominant action per shot", pack)
        raw_reply = (
            "```json\n"
            '{"scene_lock": "Dark gothic cathedral, 16:9 widescreen.", '
            '"acts": ["Shot 1 grounded forward step.", "Shot 2 rapid forearm block."], '
            '"soundscape": "Echoing footsteps and cloth whooshes."}\n'
            "```"
        )
        imported = import_byo_chat_json(raw_reply, num_acts=2, beats_per_act=1, pacing_mode="fast_cut", preset_key="balanced")
        self.assertTrue(imported["lint"]["ok"])
        self.assertEqual(len(imported["acts"]), 2)

    def test_director_prompt_and_templates_free_of_freeze_bias(self):
        msgs = build_director_messages("教堂打斗", 30, "fast_cut", 6, 1)
        self.assertNotIn("定格收尾", msgs[0]["content"])
        self.assertIn("One dominant action per shot", msgs[0]["content"])
        for tkey, tpl in TEMPLATES.items():
            for act in tpl.get("acts") or []:
                self.assertNotIn("定格", act, f"Template {tkey} still contains freeze word 定格")

    def test_app_js_uses_h3_blueprints_from_presets_without_state_config(self):
        js_txt = (SRC / "static" / "app.js").read_text(encoding="utf-8")
        self.assertIn("state.h3Blueprints", js_txt)
        self.assertNotIn("state.config", js_txt)

    def test_extract_best_tail_frame_returns_cut_end_when_pulling_back_before_freeze(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            mp4 = tmp / "clip.mp4"
            mp4.write_bytes(b"\x00" * 1024)
            out_png = tmp / "tail.png"

            def fake_run_media(cmd, timeout_sec=180.0):
                if "-count_frames" in cmd:
                    return "360"
                # Create 8 dummy extracted frames where the last one (rel_i=7) has highest score
                out_pat = Path(cmd[-1])
                for i in range(1, 9):
                    (out_pat.parent / f"f_{i:03d}.png").write_bytes(b"PNG" + bytes([i]) * 20)
                return ""

            with mock.patch.object(video_media, "_require_bins", return_value=("ffmpeg", "ffprobe")), mock.patch.object(
                video_media, "probe_media", return_value={"ok": True, "duration": 15.0, "fps": 24.0}
            ), mock.patch.object(
                video_media,
                "detect_freeze_segments",
                return_value={"ok": True, "segments": [{"start": 10.0, "end": 15.0, "duration": 5.0}], "has_long_freeze": True},
            ), mock.patch.object(
                video_media, "_run_media_cmd", side_effect=fake_run_media
            ), mock.patch.object(
                video_media, "score_frame_quality", side_effect=lambda p: {"score": float(int(p.stem.split("_")[1]) * 10)}
            ):
                dst, cut_end = video_media.extract_best_tail_frame(mp4, out_png, window_frames=8, avoid_frozen_tail=True)
                self.assertTrue(dst.is_file())
                self.assertIsNotNone(cut_end, "Must return pre-freeze cut_end_sec even when chosen_abs_idx == end_idx")
                self.assertLess(cut_end, 10.5)

    def test_wan2gp_task_sets_image_prompt_type_s_and_multi_subject_still(self):
        t_i2va = build_wan2gp_task(
            scene_lock="Dark gothic cathedral",
            action_text="Grounded kick exchange",
            preset_key="balanced",
            num_frames=360,
            seed=42,
            image_start="/content/start.png",
            image_end="",
            image_refs=[],
        )
        self.assertEqual(t_i2va.get("image_prompt_type"), "S")
        self.assertNotIn("image_end", t_i2va)

        t_still = build_wan2gp_task(
            scene_lock="Two fighters in cathedral",
            action_text="Wide dynamic action pose",
            preset_key="speed",
            num_frames=1,
            seed=42,
            image_refs=["/content/anchor.png"],
            image_mode=1,
            lock_single_model=False,
        )
        self.assertNotIn("is the main character", t_still["prompt"])
        self.assertIn("all recurring character(s)", t_still["prompt"])

    def test_frontend_guide_and_default_storyboard_no_freeze_trap(self):
        html_txt = (SRC / "static" / "index.html").read_text(encoding="utf-8")
        js_txt = (SRC / "static" / "app.js").read_text(encoding="utf-8")
        self.assertNotIn("[12-15s] 定格收尾", html_txt)
        self.assertNotIn("平稳定格收尾", js_txt)
        self.assertNotIn("稳稳定格", js_txt)
        self.assertIn('<input type="checkbox" id="useStoryboardCheck" name="use_storyboard">', html_txt)

    def test_staggered_race_releases_fast_winner_without_waiting_for_slow_loser(self):
        import time
        from job_manager import H3JobManager

        class _SlowLoserAdapter:
            def probe_account_eligibility(self, acct, gpu="T4"):
                return {"ok": True, "gpu_eligible": True, "assignments_count": 0}

            def list_runtimes(self, sync_remote=False):
                return {"runtimes": []}

            def exec_code(self, *, account, session_name, code, gpu=None, high_mem=False, auto_create=False, timeout_sec=55.0):
                if account == "slow_b":
                    time.sleep(2.0)
                    return {"ok": True, "stdout": "ready"}
                return {"ok": True, "stdout": "ready"}

            def stop_runtime(self, **kwargs):
                return {"ok": True}

        with tempfile.TemporaryDirectory() as td:
            mgr = H3JobManager(
                adapter=_SlowLoserAdapter(),
                jobs_dir=Path(td) / "jobs",
            )
            mgr.free_race_stagger_sec = (0.0, 0.0)
            try:
                jid = "race_fast_01"
                mgr._jobs[jid] = {
                    "job_id": jid,
                    "mode": "free",
                    "accounts": ["fast_a", "slow_b"],
                    "gpu": "T4",
                    "high_mem": False,
                    "wait_policy": "fast_3m",
                    "state": "running",
                    "logs": [],
                }
                t0 = time.monotonic()
                with mock.patch.object(mgr, "_execute_on_session", return_value=("fast_a", "h3-free-ast_01")), mock.patch.object(
                    mgr, "_find_warm_free_t4", return_value=None
                ):
                    acct, _ = mgr._run_remote_single_clip(
                        job_id=jid,
                        step_tag="act_01",
                        spec={},
                        local_out_mp4=Path(td) / "a.mp4",
                        uploads=[],
                        cancel_ev=__import__("threading").Event(),
                    )
                elapsed = time.monotonic() - t0
                self.assertEqual(acct, "fast_a")
                self.assertLess(elapsed, 1.0, f"Winner was blocked by slow loser for {elapsed:.2f}s!")
            finally:
                mgr.shutdown()

    def test_t4_audition_reuses_target_preset_vae_config(self):
        t4_hw = {"device_type": "t4_free", "device_tier": "t4_16g", "profile": 5, "preload_mb": 0}
        plan = resolve_runtime_plan(
            t4_hw,
            "speed",
            compute_mode="free",
            is_audition=True,
            target_preset_key="balanced",
        )
        self.assertEqual(plan["steps"], 4)
        self.assertEqual(plan["config"], PRESET_MAP["balanced"]["config"])

    def test_storyboard_kf_prompts_adapt_english_and_bound_length(self):
        long_en_1 = (
            "Medium full shot keeping feet grounded. Fighter A in black-and-gold surges forward across the sunlit stone aisle, "
            "delivering a crisp grounded roundhouse kick while Fighter B raises both forearms to block, robes whipping outward. "
            "The camera tracks right alongside them at fast speed."
        )
        long_en_2 = (
            "Over-the-shoulder dynamic shot. Fighter B pivots off her front foot, deflecting Fighter A's wrist and driving "
            "a rapid palm thrust toward Fighter A's shoulder as dust bursts from the stone floor. "
            "Handheld tracking camera pushes in with small amplitude at fast speed."
        )
        kfs = _build_storyboard_kf_prompts("Dark gothic cathedral", [long_en_1, long_en_2], num_acts=2)
        self.assertEqual(len(kfs), 3)
        for item in kfs:
            p = item["prompt"]
            self.assertNotIn(".。", p)
            self.assertNotIn("第 1 幕", p)
            self.assertNotIn("承接第", p)
            self.assertLessEqual(len(p), 460)

    def test_poll_error_threshold_suppresses_single_idle_disconnect_noise(self):
        src_txt = (SRC / "jm_remote_exec.py").read_text(encoding="utf-8")
        self.assertIn('log_steps = (2, 4) if is_idle_drop else (1, 3)', src_txt)
        self.assertIn('"connection was lost"', src_txt)


if __name__ == "__main__":
    unittest.main()
