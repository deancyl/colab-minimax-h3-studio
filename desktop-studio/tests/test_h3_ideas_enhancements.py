import sys
import unittest
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import prompt_engine
import remote_worker


class H3IdeasEnhancementsTests(unittest.TestCase):
    def test_normalize_h3_ref_tags_basic_and_idempotent(self):
        raw = (
            "主体参考<图片1>和<图 02>及<图像3>，动作参考<视频01>，"
            "配音参考<音频 2>，全角＜图片4＞，合法标签<Picture 5> <Video 2> <Audio 1>保持不变。"
        )
        out, count = prompt_engine.normalize_h3_ref_tags(raw)
        self.assertEqual(count, 6)
        self.assertIn("<Picture 1>", out)
        self.assertIn("<Picture 2>", out)
        self.assertIn("<Picture 3>", out)
        self.assertIn("<Picture 4>", out)
        self.assertIn("<Video 1>", out)
        self.assertIn("<Audio 2>", out)
        self.assertIn("<Picture 5>", out)
        self.assertIn("<Video 2>", out)
        self.assertIn("<Audio 1>", out)
        # Idempotent second pass
        out2, count2 = prompt_engine.normalize_h3_ref_tags(out)
        self.assertEqual(out2, out)
        self.assertEqual(count2, 0)

        # Standalone remote_worker copy matches identically
        rw_out, rw_cnt = remote_worker.normalize_h3_ref_tags(raw)
        self.assertEqual(rw_out, out)
        self.assertEqual(rw_cnt, count)

    def test_lint_and_autofix_cn_ref_tags(self):
        rep = prompt_engine.lint_prompts(
            "参考<图片1>人物特征，anime style",
            ["<图2>角色参考<视频1>稳步向前走，the camera tracks smoothly."],
            pacing_mode="fast_cut",
            preset_key="balanced",
        )
        codes = [x["code"] for x in rep["issues"]]
        self.assertIn("W_CN_REF_TAG", codes)

        fixed = prompt_engine.auto_fix_prompts(
            "参考<图片1>人物特征，anime style",
            ["<图2>角色参考<视频1>稳步向前走，the camera tracks smoothly."],
            pacing_mode="fast_cut",
            preset_key="balanced",
        )
        self.assertIn("<Picture 1>", fixed["scene_lock"])
        self.assertIn("<Picture 2>", fixed["acts"][0])
        self.assertIn("<Video 1>", fixed["acts"][0])
        fixed_codes = [x["code"] for x in fixed["lint"]["issues"]]
        self.assertNotIn("W_CN_REF_TAG", fixed_codes)

    def test_align_h3_frames_and_overlap(self):
        # Default ceil matches Wan2GP frame_scheduler.py
        self.assertEqual(remote_worker.align_h3_frames(1), 5)
        self.assertEqual(remote_worker.align_h3_frames(5), 5)
        self.assertEqual(remote_worker.align_h3_frames(6), 22)
        self.assertEqual(remote_worker.align_h3_frames(121), 124)
        self.assertEqual(remote_worker.align_h3_frames(124), 124)
        self.assertEqual(remote_worker.align_h3_frames(240), 243)
        self.assertEqual(remote_worker.align_h3_frames(360), 362)
        self.assertEqual(remote_worker.align_h3_frames(362), 362)

        # floor & nearest modes
        self.assertEqual(remote_worker.align_h3_frames(240, rounding="floor"), 226)
        self.assertEqual(remote_worker.align_h3_frames(240, rounding="nearest"), 243)
        self.assertEqual(remote_worker.align_h3_frames(360, rounding="floor"), 345)
        self.assertEqual(remote_worker.align_h3_frames(360, rounding="nearest"), 362)

        # 17k+1 overlap pattern
        self.assertEqual(remote_worker.align_h3_overlap(0), 0)
        self.assertEqual(remote_worker.align_h3_overlap(1), 1)
        self.assertEqual(remote_worker.align_h3_overlap(17), 18)
        self.assertEqual(remote_worker.align_h3_overlap(18), 18)
        self.assertEqual(remote_worker.align_h3_overlap(35), 35)

    def test_build_wan2gp_task_normalizes_tags_and_aligns_frames(self):
        hw_l4 = {"device_tier": "l4_24g", "device_type": "l4_gpu", "vram_gb": 22.5}
        task = remote_worker.build_wan2gp_task(
            scene_lock="角色来自<图片1>，电影感动漫",
            action_text="角色参考<视频1>和<音频2>向前走",
            preset_key="balanced",
            num_frames=360,
            seed=42,
            compute_mode="pro",
            hw=hw_l4,
            image_refs=["/content/ref.png"],
        )
        self.assertEqual(task["video_length"], 362)
        self.assertEqual((task["video_length"] - 5) % 17, 0)
        self.assertEqual(task["sliding_window_size"], 124)
        self.assertEqual(task["sliding_window_overlap"], 18)
        self.assertNotIn("<图片1>", task["prompt"])
        self.assertNotIn("<视频1>", task["prompt"])
        self.assertNotIn("<音频2>", task["prompt"])
        self.assertIn("<Picture 1>", task["prompt"])
        self.assertIn("<Video 1>", task["prompt"])
        self.assertIn("<Audio 2>", task["prompt"])

        # Still image mode stays video_length=1
        still = remote_worker.build_wan2gp_task(
            scene_lock="角色来自<图1>",
            action_text="全身站姿",
            preset_key="balanced",
            num_frames=1,
            seed=7,
            compute_mode="pro",
            hw=hw_l4,
            image_mode=1,
            image_refs=["/content/ref.png"],
        )
        self.assertEqual(still["video_length"], 1)
        self.assertIn("<Picture 1>", still["prompt"])

    def test_first_block_cache_guards(self):
        hw_a100_80 = {"device_tier": "a100_80g", "device_type": "high_vram_gpu", "vram_gb": 80.0}
        hw_t4 = {"device_tier": "t4_16g", "device_type": "gpu", "vram_gb": 15.0}
        hw_l4 = {"device_tier": "l4_24g", "device_type": "l4_gpu", "vram_gb": 22.5}

        # Non-distilled A100 80G 18-step quality final accepts valid threshold
        t_ok = remote_worker.build_wan2gp_task(
            scene_lock="anime girl",
            action_text="walks forward steadily",
            preset_key="quality",
            num_frames=124,
            seed=11,
            compute_mode="pro",
            hw=hw_a100_80,
            first_block_cache_threshold=0.08,
        )
        self.assertEqual(t_ok.get("skip_steps_cache_type"), "first_block")
        self.assertEqual(t_ok.get("skip_steps_multiplier"), 0.08)
        self.assertEqual(t_ok.get("skip_steps_start_step_perc"), 20)

        # Default off leaves task untouched
        t_off = remote_worker.build_wan2gp_task(
            scene_lock="anime girl",
            action_text="walks forward steadily",
            preset_key="quality",
            num_frames=124,
            seed=11,
            compute_mode="pro",
            hw=hw_a100_80,
        )
        self.assertNotIn("skip_steps_cache_type", t_off)

        # Invalid threshold ignored safely
        t_bad = remote_worker.build_wan2gp_task(
            scene_lock="anime girl",
            action_text="walks forward steadily",
            preset_key="quality",
            num_frames=124,
            seed=11,
            compute_mode="pro",
            hw=hw_a100_80,
            first_block_cache_threshold=0.5,
        )
        self.assertNotIn("skip_steps_cache_type", t_bad)

        # Distilled L4 & Free T4 reject first_block_cache even with valid threshold
        t_l4 = remote_worker.build_wan2gp_task(
            scene_lock="anime girl",
            action_text="walks forward steadily",
            preset_key="balanced",
            num_frames=124,
            seed=11,
            compute_mode="pro",
            hw=hw_l4,
            first_block_cache_threshold=0.08,
        )
        self.assertNotIn("skip_steps_cache_type", t_l4)

        t_t4 = remote_worker.build_wan2gp_task(
            scene_lock="anime girl",
            action_text="walks forward steadily",
            preset_key="balanced",
            num_frames=124,
            seed=11,
            compute_mode="free",
            hw=hw_t4,
            first_block_cache_threshold=0.08,
        )
        self.assertNotIn("skip_steps_cache_type", t_t4)

    def test_ref_compression_guards(self):
        hw_l4 = {"device_tier": "l4_24g", "device_type": "l4_gpu", "vram_gb": 22.5}

        # Ref2VA with image_refs ("I") enables custom_settings.h3_reference_compression
        t_on = remote_worker.build_wan2gp_task(
            scene_lock="anime girl",
            action_text="walks forward steadily",
            preset_key="balanced",
            num_frames=124,
            seed=99,
            compute_mode="pro",
            hw=hw_l4,
            image_refs=["/content/ref.png"],
            ref_compression="on",
        )
        self.assertIn("I", t_on.get("video_prompt_type", ""))
        self.assertEqual(t_on["custom_settings"]["h3_reference_compression"], "on")

        t_strong = remote_worker.build_wan2gp_task(
            scene_lock="anime girl",
            action_text="walks forward steadily",
            preset_key="balanced",
            num_frames=124,
            seed=99,
            compute_mode="pro",
            hw=hw_l4,
            image_refs=["/content/ref.png"],
            ref_compression="strong",
        )
        self.assertEqual(t_strong["custom_settings"]["h3_reference_compression"], "strong")

        # Default "off" omits custom_settings
        t_off = remote_worker.build_wan2gp_task(
            scene_lock="anime girl",
            action_text="walks forward steadily",
            preset_key="balanced",
            num_frames=124,
            seed=99,
            compute_mode="pro",
            hw=hw_l4,
            image_refs=["/content/ref.png"],
            ref_compression="off",
        )
        self.assertNotIn("custom_settings", t_off)

        # Without image_refs (no "I"/"V"), ref_compression is ignored
        t_no_ref = remote_worker.build_wan2gp_task(
            scene_lock="anime girl",
            action_text="walks forward steadily",
            preset_key="balanced",
            num_frames=124,
            seed=99,
            compute_mode="pro",
            hw=hw_l4,
            ref_compression="on",
        )
        self.assertNotIn("custom_settings", t_no_ref)

        # T4 (sm_75 / 15 GiB) MUST reject h3_reference_compression to avoid Wan2GP v22.02
        # attention_kit.py:1934 NotImplementedError (lora_rows / linear_rows_supported).
        hw_t4 = {"device_tier": "t4_16g", "device_type": "t4_free", "vram_gb": 15.0, "sm_major": 7}
        t_t4_pro = remote_worker.build_wan2gp_task(
            scene_lock="anime girl",
            action_text="walks forward steadily",
            preset_key="balanced",
            num_frames=124,
            seed=99,
            compute_mode="pro",
            hw=hw_t4,
            image_refs=["/content/ref.png"],
            ref_compression="on",
            lock_single_model=False,
        )
        self.assertNotIn("custom_settings", t_t4_pro)

    def test_jm_aux_jobs_default_frames_aligned(self):
        aux_src = "\n".join(
            (SRC_DIR / fn).read_text(encoding="utf-8")
            for fn in ("jm_aux_jobs.py", "jm_prewarm.py", "jm_director.py")
        )
        self.assertNotIn('"frames_per_act": 121 if beats_per_act == 1 else 360', aux_src)
        self.assertIn('"frames_per_act": 124 if beats_per_act == 1 else 360', aux_src)


if __name__ == "__main__":
    unittest.main()
