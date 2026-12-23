import unittest
from pathlib import Path

from src.prompt_engine import H3_BLUEPRINTS, lint_prompts
from src.remote_worker import build_wan2gp_task, resolve_hardware_profile


T4_HW = resolve_hardware_profile("Tesla T4", 15360, 12.7)
A100_HW = resolve_hardware_profile("NVIDIA A100-SXM4-40GB", 40960, 83.0)


class TestTrackAFixes(unittest.TestCase):
    def test_a1_free_t4_still_never_sends_ref2va_prompt_or_image_refs(self):
        task = build_wan2gp_task(
            scene_lock="Anime knight in cathedral",
            action_text="stands ready with sword",
            preset_key="balanced",
            num_frames=1,
            seed=42,
            image_refs=["/content/h3_jobs/j1/anchor_ref.png"],
            compute_mode="free",
            hw=T4_HW,
            image_mode=1,
        )
        self.assertEqual(task["model_type"], "minimax_h3_fl2va_hyperflow")
        self.assertNotIn("<Picture 1>", task["prompt"])
        self.assertNotIn("subject_definitions:", task["prompt"])
        self.assertNotIn("image_refs", task)
        self.assertNotIn("video_prompt_type", task)

    def test_a1_pro_a100_still_preserves_ref2va_prompt_and_image_refs(self):
        task = build_wan2gp_task(
            scene_lock="Anime knight in cathedral",
            action_text="stands ready with sword",
            preset_key="balanced",
            num_frames=1,
            seed=42,
            image_refs=["/content/h3_jobs/j1/anchor_ref.png"],
            compute_mode="pro",
            hw=A100_HW,
            image_mode=1,
        )
        self.assertEqual(task["model_type"], "minimax_h3_ref2va_hyperflow")
        self.assertIn("<Picture 1>", task["prompt"])
        self.assertEqual(task["video_prompt_type"], "I")
        self.assertEqual(task["image_refs"], ["/content/h3_jobs/j1/anchor_ref.png"])

    def test_a3_optional_act_env_merges_and_stays_backward_compatible(self):
        task_with_env = build_wan2gp_task(
            scene_lock="Silver-haired heroine in white cloak",
            act_env="Endless white void with soft diffuse fog",
            action_text="walks steadily forward while camera tracks beside her",
            preset_key="balanced",
            num_frames=124,
            seed=100,
            image_start="/content/a.png",
            compute_mode="free",
            hw=T4_HW,
        )
        self.assertIn("Silver-haired heroine in white cloak. Endless white void with soft diffuse fog", task_with_env["prompt"])

        task_legacy = build_wan2gp_task(
            scene_lock="Silver-haired heroine in white cloak",
            action_text="walks steadily forward while camera tracks beside her",
            preset_key="balanced",
            num_frames=124,
            seed=100,
            image_start="/content/a.png",
            compute_mode="free",
            hw=T4_HW,
        )
        self.assertIn("Silver-haired heroine in white cloak. walks steadily forward", task_legacy["prompt"])

    def test_a4_lint_soft_warnings_and_blueprint_tags(self):
        for key, bp in H3_BLUEPRINTS.items():
            self.assertEqual(bp.get("recommended_mode"), "director_cut_or_storyboard", f"missing tag on {key}")

        res = lint_prompts(
            "Gothic cathedral at night",
            [
                "Wide shot. She raises her cross.",
                "Tight close-up. She opens her eyes.",
            ],
            pacing_mode="fast_cut",
            preset_key="balanced",
            seam_mode="continuous",
            skip_audition=True,
            use_storyboard=False,
        )
        codes = {item["code"] for item in res["issues"]}
        self.assertTrue(res["ok"])
        self.assertIn("W_CONT_SHOT_JUMP", codes)
        self.assertIn("W_SHORT_VERB", codes)
        self.assertIn("W_AUDITION_RISK", codes)

        # Continuous motion cues suppress W_SHORT_VERB
        res_clean = lint_prompts(
            "Gothic cathedral at night",
            [
                "Medium full shot. She raises her cross while walking steadily forward as the camera tracks beside her.",
                "Medium full shot. She strides forward down the aisle as the camera tracks smoothly.",
            ],
            pacing_mode="fast_cut",
            preset_key="balanced",
            seam_mode="continuous",
            skip_audition=False,
            use_storyboard=False,
        )
        clean_codes = {item["code"] for item in res_clean["issues"]}
        self.assertNotIn("W_SHORT_VERB", clean_codes)
        self.assertNotIn("W_CONT_SHOT_JUMP", clean_codes)
        self.assertNotIn("W_AUDITION_RISK", clean_codes)

    def test_a2_and_a5_source_guards_present(self):
        pipeline_src = Path("src/jm_pipeline.py").read_text(encoding="utf-8")
        self.assertIn("is_free_single_model", pipeline_src)
        self.assertIn("尾帧衔接（Free 单模型 FL2VA）", pipeline_src)
        self.assertIn('"act_env": act_env_val', pipeline_src)

        exec_src = Path("src/jm_remote_exec.py").read_text(encoding="utf-8")
        self.assertIn("幕前准备耗时:", exec_src)
        self.assertIn("drive_auth=", exec_src)

    def test_free_workflow_guide_and_js_lint_contracts(self):
        html_src = Path("src/static/index.html").read_text(encoding="utf-8")
        js_src = Path("src/static/app.js").read_text(encoding="utf-8")
        self.assertIn('id="freeWorkflowBanner"', html_src)
        self.assertIn('id="freeGuideDetails"', html_src)
        self.assertIn('id="freeRefTip"', html_src)
        self.assertIn("FL2VA-14B", html_src)
        self.assertIn("freeWorkflowBanner", js_src)
        self.assertIn("freeRefTip", js_src)
        self.assertIn("shortVerbRe", js_src)
        self.assertIn("Free 尾帧连拍模式下", js_src)

    def test_director_optimize_prompt_and_section3_four_step_flow(self):
        from src.remote_worker import build_director_messages

        msgs = build_director_messages(
            idea="优化雨夜天台动作",
            duration_sec=15,
            pacing_mode="fast_cut",
            num_acts=3,
            beats_per_act=1,
            existing_scene_lock="Cyberpunk rooftop runner",
            existing_acts=["Wide shot. She raises her hand.", "Close-up. She nods."],
            lint_issues=["W_CONT_SHOT_JUMP: wide -> closeup"],
            compute_mode="free",
            use_storyboard=False,
            director_mode="optimize",
        )
        sys_txt = msgs[0]["content"]
        usr_txt = msgs[1]["content"]
        self.assertIn("Free T4 单模型（FL2VA-14B）尾帧连拍模式", sys_txt)
        self.assertIn("优化润色已有剧本", usr_txt)
        self.assertIn("第 1 幕草稿：Wide shot. She raises her hand.", usr_txt)
        self.assertIn("W_CONT_SHOT_JUMP: wide -> closeup", usr_txt)

        html_src = Path("src/static/index.html").read_text(encoding="utf-8")
        wb_js = Path("src/static/workbench_ux.js").read_text(encoding="utf-8")
        for marker in (
            'id="stepAssetsCard"',
            'id="stepKickoffCard"',
            'id="stepEditorCard"',
            'id="stepLaunchCard"',
            'id="btnCpuOptimizeScript"',
            'id="directorBypassCacheCheck"',
            'class="act-env-input pro-only-control"',
            '/static/workbench_ux.js',
        ):
            self.assertIn(marker, html_src)
        self.assertIn("H3WorkbenchUx", wb_js)
        self.assertIn("/api/director/suggest", wb_js)

    def test_red_team_p0_fixes_and_2tab_compact_ux(self):
        from src.remote_worker import _extract_json_object

        parsed = _extract_json_object(
            '<think>maybe {"draft": broken</think>\n{"scene_lock": "cathedral", "acts": ["walk"], "soundscape": "wind"}'
        )
        self.assertEqual(parsed["scene_lock"], "cathedral")
        self.assertEqual(parsed["acts"], ["walk"])

        aux_src = "\n".join(
            Path(f"src/{fn}").read_text(encoding="utf-8")
            for fn in ("jm_aux_jobs.py", "jm_prewarm.py", "jm_director.py")
        )
        self.assertIn("awaiting_storyboard", aux_src)
        self.assertIn('"issues": [str(x or "").strip() for x in (lint_issues or [])]', aux_src)
        self.assertIn("连接 Free CPU 运行时", aux_src)
        self.assertIn('j_rt["active_runtime"]', aux_src)

        pipe_src = Path("src/jm_pipeline.py").read_text(encoding="utf-8")
        self.assertIn("except (InterruptedError, FreePoolCooldownPauseError):", pipe_src)
        self.assertIn("t2i_act_env_0", pipe_src)
        self.assertIn("aud_act_env_0", pipe_src)

        jm_src = Path("src/job_manager.py").read_text(encoding="utf-8")
        self.assertIn('act_envs=list(src_job.get("act_envs") or [])', jm_src)

        drv_src = Path("src/jm_drive.py").read_text(encoding="utf-8")
        self.assertIn('"act_envs": job.get("act_envs") or []', drv_src)

        main_src = Path("src/main.py").read_text(encoding="utf-8")
        self.assertIn("def _is_loopback_request", main_src)
        self.assertIn('"is_local_client": _is_loopback_request(request)', main_src)
        self.assertIn("局域网远程访问禁止关闭服务", main_src)

        html_src = Path("src/static/index.html").read_text(encoding="utf-8")
        wb_js = Path("src/static/workbench_ux.js").read_text(encoding="utf-8")
        app_js = Path("src/static/app.js").read_text(encoding="utf-8")
        self.assertIn('id="refImageChip"', html_src)
        self.assertIn('id="bgmAudioChip"', html_src)
        self.assertIn('id="aiDirectorDrawer"', html_src)
        self.assertIn('id="btnToggleAiDrawer"', html_src)
        self.assertIn("applyActsAndSyncTimeline", app_js)
        self.assertIn("__H3_INLINE_DIRECTOR_JOB_ID", app_js)
        self.assertIn("act-env-input pro-only-control", app_js)
        self.assertIn('classList.contains("ui-simple")', wb_js)
        self.assertIn('classList.contains("warn")', wb_js)

    def test_multi_image_upload_chain_and_pairs_auto_skip_and_aspect_pad(self):
        import io
        import tempfile
        from PIL import Image
        from src.job_manager import H3JobManager

        class _DummyAdapter:
            def list_runtimes(self, sync_remote=False):
                return {"runtimes": []}

        def _make_png(w: int, h: int, color: tuple) -> bytes:
            buf = io.BytesIO()
            Image.new("RGB", (w, h), color=color).save(buf, format="PNG")
            return buf.getvalue()

        img_land = ("a.png", _make_png(640, 360, (220, 40, 40)))
        img_port1 = ("b.png", _make_png(300, 500, (40, 200, 60)))
        img_port2 = ("c.png", _make_png(300, 500, (40, 80, 220)))
        img_port3 = ("d.png", _make_png(300, 500, (220, 200, 40)))

        with tempfile.TemporaryDirectory() as td:
            mgr = H3JobManager(adapter=_DummyAdapter(), jobs_dir=Path(td) / "jobs", pro_post_idle_stop_sec=0)
            try:
                j_chain = mgr.create_and_start_job(
                    mode="free",
                    accounts=["free1"],
                    account_tiers={"free1": "free"},
                    gpu="T4",
                    high_mem=False,
                    duration_sec=15,
                    preset_key="balanced",
                    scene_lock="Anime scene",
                    acts=[],
                    user_refs=[img_land, img_port1, img_port2],
                    multi_ref_mode="chain",
                    multi_ref_aspect="16:9",
                    auto_start=False,
                )
                self.assertEqual(j_chain["phase"], "production")
                self.assertEqual(j_chain["num_acts"], 2)
                self.assertEqual(j_chain["duration_sec"], 10)
                self.assertEqual(j_chain["pacing_mode"], "fast_cut")
                self.assertFalse(j_chain["use_storyboard"])
                self.assertEqual(j_chain["multi_ref_mode"], "chain")
                self.assertEqual(j_chain["multi_ref_aspect"], "832x480")
                in_dir = Path(td) / "jobs" / j_chain["job_id"] / "input"
                for fname in ("act_01_start.png", "act_01_end.png", "act_02_start.png", "act_02_end.png"):
                    p = in_dir / fname
                    self.assertTrue(p.is_file(), f"missing {fname}")
                    with Image.open(p) as im:
                        self.assertEqual(im.size, (832, 480))

                j_pairs = mgr.create_and_start_job(
                    mode="free",
                    accounts=["free1"],
                    account_tiers={"free1": "free"},
                    gpu="T4",
                    high_mem=False,
                    duration_sec=15,
                    preset_key="balanced",
                    scene_lock="Anime portrait",
                    acts=[],
                    user_refs=[img_land, img_port1, img_port2, img_port3],
                    multi_ref_mode="pairs",
                    multi_ref_aspect="9:16",
                    auto_start=False,
                )
                self.assertEqual(j_pairs["num_acts"], 2)
                self.assertEqual(j_pairs["multi_ref_mode"], "pairs")
                self.assertEqual(j_pairs["multi_ref_aspect"], "480x800")
                p_end = Path(td) / "jobs" / j_pairs["job_id"] / "input" / "act_02_end.png"
                with Image.open(p_end) as im2:
                    self.assertEqual(im2.size, (480, 800))
            finally:
                mgr.shutdown()

        html_src = Path("src/static/index.html").read_text(encoding="utf-8")
        self.assertIn('id="multiRefBar"', html_src)
        self.assertIn('id="multiRefModeSelect"', html_src)
        self.assertIn('id="multiRefAspectSelect"', html_src)
        self.assertIn('accept="image/png,image/jpeg,image/webp" multiple', html_src)

    def test_vision_director_contact_sheet_cache_and_api(self):
        import io
        import tempfile
        from fastapi.testclient import TestClient
        from PIL import Image
        from src.job_manager import H3JobManager
        from src.main import create_app
        from src.remote_worker import build_vision_director_messages, parse_director_json

        def _make_jpg(w: int, h: int, color: tuple) -> bytes:
            buf = io.BytesIO()
            Image.new("RGB", (w, h), color=color).save(buf, format="JPEG", quality=85)
            return buf.getvalue()

        img1 = ("p1.jpg", _make_jpg(900, 600, (220, 60, 60)))
        img2 = ("p2.jpg", _make_jpg(600, 900, (60, 180, 70)))
        img3 = ("p3.jpg", _make_jpg(800, 450, (50, 90, 210)))
        img4 = ("p4.jpg", _make_jpg(800, 450, (230, 190, 40)))

        # 1. Message builder + parse_director_json with act_envs
        msgs_chain = build_vision_director_messages(
            image_data_uri="data:image/jpeg;base64,AA==",
            image_count=4,
            multi_ref_mode="chain",
            num_acts=3,
            beats_per_act=1,
            duration_sec=15,
            user_hint="cinematic pacing",
        )
        self.assertEqual(len(msgs_chain), 2)
        self.assertIn("#1->#2", msgs_chain[1]["content"][1]["text"])
        self.assertIn("cinematic pacing", msgs_chain[1]["content"][1]["text"])

        parsed = parse_director_json(
            '{"scene_lock": "Anime lighthouse scene", "acts": ["Sailboat glides toward pier.", "Camera tracks past red lighthouse."], "act_envs": ["Sunset coast", "Dusk harbor"], "soundscape": "Ocean waves."}',
            num_acts=2,
            beats_per_act=1,
        )
        self.assertEqual(parsed["act_envs"], ["Sunset coast", "Dusk harbor"])

        # 2. Contact sheet builder + instant local cache hit
        class _DummyAdapter:
            def list_accounts(self, refresh_usage=False):
                return {"accounts": [{"account": "free1", "tier": "free"}]}

            def list_runtimes(self, sync_remote=False):
                return {"runtimes": []}

        with tempfile.TemporaryDirectory() as td:
            out_single = Path(td) / "single.jpg"
            n1, sha1 = H3JobManager._prepare_vision_input_image([img1], out_single)
            self.assertEqual(n1, 1)
            with Image.open(out_single) as im_s:
                self.assertLessEqual(max(im_s.size), 448)

            out_sheet = Path(td) / "sheet.jpg"
            n4, sha4 = H3JobManager._prepare_vision_input_image([img1, img2, img3, img4], out_sheet)
            self.assertEqual(n4, 4)
            with Image.open(out_sheet) as im_m:
                self.assertLessEqual(max(im_m.size), 768)

            mgr = H3JobManager(adapter=_DummyAdapter(), jobs_dir=Path(td) / "jobs", pro_post_idle_stop_sec=0)
            try:
                ck = mgr._build_vision_director_cache_key(
                    images_sha256=sha4,
                    image_count=4,
                    multi_ref_mode="chain",
                    num_acts=3,
                    beats_per_act=1,
                    duration_sec=15,
                    pacing_mode="fast_cut",
                    compute_mode="free",
                    user_hint="test hint",
                )
                mgr._write_director_cache(
                    ck,
                    {
                        "scene_lock": "Cached anime lock",
                        "acts": ["Act 1 motion", "Act 2 motion", "Act 3 motion"],
                        "act_envs": ["Env 1", "Env 2", "Env 3"],
                        "soundscape": "Soft wind.",
                        "director_mode": "vision",
                    },
                )
                hit_job = mgr.start_vision_director_job(
                    ref_images=[img1, img2, img3, img4],
                    multi_ref_mode="chain",
                    user_hint="test hint",
                )
                self.assertEqual(hit_job["state"], "completed")
                self.assertEqual(hit_job["gpu"], "CACHE")
                self.assertTrue(hit_job["director_result"]["cached"])
                self.assertEqual(hit_job["director_result"]["act_envs"], ["Env 1", "Env 2", "Env 3"])
            finally:
                mgr.shutdown()

            # 3. FastAPI endpoint validation
            app = create_app(
                config_override={"jobs_dir": str(Path(td) / "api_jobs")},
                adapter_override=_DummyAdapter(),
            )
            client = TestClient(app)
            r_empty = client.post("/api/director/vision-suggest", data={"multi_ref_mode": "chain"})
            self.assertEqual(r_empty.status_code, 400)

        html_src = Path("src/static/index.html").read_text(encoding="utf-8")
        wb_js = Path("src/static/workbench_ux.js").read_text(encoding="utf-8")
        app_js = Path("src/static/app.js").read_text(encoding="utf-8")
        self.assertIn('id="visionDirectorBar"', html_src)
        self.assertIn('id="btnVisionSuggest"', html_src)
        self.assertIn('id="visionDirectorHint"', html_src)
        self.assertIn("/api/director/vision-suggest", wb_js)
        self.assertIn("applyActsAndSyncTimeline(actsArr, actEnvsArr, metaObj)", app_js)
        self.assertIn('id="quickDurationBar"', html_src)
        parsed_deg = parse_director_json(
            '{"scene_lock": "Anime 60s", "acts": ["Act 1 only"], "soundscape": "Wind."}',
            num_acts=3,
            beats_per_act=1,
        )
        self.assertEqual(parsed_deg["degraded_acts"], [2, 3])
        rw_src = Path("src/remote_worker.py").read_text(encoding="utf-8")
        self.assertIn("n_ctx=6144", rw_src)

    def test_cleanup_jobs_and_two_column_ux_contracts(self):
        import tempfile
        from fastapi.testclient import TestClient
        from src.job_manager import H3JobManager
        from src.main import create_app

        class _DummyAdapter:
            def list_runtimes(self, sync_remote=False):
                return {"runtimes": []}

        with tempfile.TemporaryDirectory() as td:
            jobs_dir = Path(td) / "jobs"
            mgr = H3JobManager(adapter=_DummyAdapter(), jobs_dir=jobs_dir, pro_post_idle_stop_sec=0)
            try:
                sample_jobs = [
                    {"job_id": "vid_done_01", "job_type": "standard", "state": "completed", "created_at": "2026-12-06 10:00:00"},
                    {"job_id": "vid_paused_02", "job_type": "standard", "state": "paused", "created_at": "2026-12-06 10:01:00"},
                    {"job_id": "vid_running_03", "job_type": "standard", "state": "running", "created_at": "2026-12-06 10:02:00"},
                    {"job_id": "vid_failed_04", "job_type": "standard", "state": "failed", "created_at": "2026-12-06 10:03:00"},
                    {"job_id": "aux_dir_05", "job_type": "director_suggest", "state": "completed", "created_at": "2026-12-06 10:04:00"},
                    {"job_id": "aux_run_06", "job_type": "director_suggest", "state": "running", "created_at": "2026-12-06 10:05:00"},
                ]
                with mgr._lock:
                    for sj in sample_jobs:
                        (jobs_dir / sj["job_id"]).mkdir(parents=True, exist_ok=True)
                        mgr._jobs[sj["job_id"]] = sj
                        mgr._save_job_locked(sj)

                res = mgr.cleanup_jobs(scope="failed_and_aux")
                self.assertEqual(res["deleted"], 2)
                self.assertEqual(set(res["deleted_ids"]), {"vid_failed_04", "aux_dir_05"})
                self.assertIsNotNone(mgr.get_job("vid_done_01"))
                self.assertIsNotNone(mgr.get_job("vid_paused_02"))
                self.assertIsNotNone(mgr.get_job("vid_running_03"))
                self.assertIsNotNone(mgr.get_job("aux_run_06"))
                self.assertFalse((jobs_dir / "vid_failed_04").exists())
                self.assertFalse((jobs_dir / "aux_dir_05").exists())
            finally:
                mgr.shutdown()

            app = create_app(config_override={"jobs_dir": str(jobs_dir)}, adapter_override=_DummyAdapter())
            client = TestClient(app)
            r = client.post("/api/jobs/cleanup", json={"scope": "failed_and_aux"})
            self.assertEqual(r.status_code, 200)
            self.assertTrue(r.json()["ok"])

        html_src = Path("src/static/index.html").read_text(encoding="utf-8")
        css_src = Path("src/static/styles.css").read_text(encoding="utf-8")
        wb_js = Path("src/static/workbench_ux.js").read_text(encoding="utf-8")
        self.assertIn('id="simpleConfigBar"', html_src)
        self.assertIn('id="btnToggleSimpleConfig"', html_src)
        self.assertIn('class="studio-columns"', html_src)
        self.assertIn('id="histTabVideo"', html_src)
        self.assertIn('id="histTabAux"', html_src)
        self.assertIn('id="btnCleanupJobs"', html_src)
        self.assertIn(".studio-columns", css_src)
        self.assertIn("/api/jobs/cleanup", wb_js)


if __name__ == "__main__":
    unittest.main()
