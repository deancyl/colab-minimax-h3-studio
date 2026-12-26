"""Multi-account MiniMax-H3 video job orchestrator: 5s audition, Free keepalive, Pro 3m auto-stop, Ref2VA failover & FFmpeg merge."""

from __future__ import annotations

import contextlib
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image

try:
    from .bridge_adapter import BridgeAdapterError
    from .remote_worker import DIRECTOR_MODELS, DURATION_MAP, PACING_MODES, PRESET_MAP, TEMPLATES, align_h3_frames, guard_prompt_text, split_action_into_beats
    from .video_media import (
        convert_audio_to_wav32k,
        detect_freeze_segments,
        extract_best_tail_frame,
        extract_bridge_keyframes,
        extract_last_frame,
        extract_mid_reference_frame,
        extract_preview_frames,
        merge_acts_seamless,
        probe_media,
        select_best_anchor_frame,
        slice_audio_wav,
    )
except (ImportError, ValueError):
    from bridge_adapter import BridgeAdapterError
    from remote_worker import DIRECTOR_MODELS, DURATION_MAP, PACING_MODES, PRESET_MAP, TEMPLATES, align_h3_frames, guard_prompt_text, split_action_into_beats
    from video_media import (
        convert_audio_to_wav32k,
        detect_freeze_segments,
        extract_best_tail_frame,
        extract_bridge_keyframes,
        extract_last_frame,
        extract_mid_reference_frame,
        extract_preview_frames,
        merge_acts_seamless,
        probe_media,
        select_best_anchor_frame,
        slice_audio_wav,
    )
import sys

try:
    from .jm_common import (
        AUX_JOB_TYPES,
        AccountConflictError,
        FreePoolCooldownPauseError,
        VALID_PRO_GPUS,
        WAIT_POLICY_MAP,
        _GPU_READY_PROBE_CODE,
        _atomic_replace_with_retry,
        _build_micro_act_action,
        _classify_acquire_error,
        _is_failover_error,
        _is_non_retryable_remote_error,
        _probe_result_has_gpu,
        _summarize_acquire_error,
        atomic_write_json,
        safe_read_json,
        sanitize_filename,
        validate_mode_and_accounts,
    )
except ImportError:
    from jm_common import (
        AUX_JOB_TYPES,
        AccountConflictError,
        FreePoolCooldownPauseError,
        VALID_PRO_GPUS,
        WAIT_POLICY_MAP,
        _GPU_READY_PROBE_CODE,
        _atomic_replace_with_retry,
        _build_micro_act_action,
        _classify_acquire_error,
        _is_failover_error,
        _is_non_retryable_remote_error,
        _probe_result_has_gpu,
        _summarize_acquire_error,
        atomic_write_json,
        safe_read_json,
        sanitize_filename,
        validate_mode_and_accounts,
    )

def _jm_fn(name: str, default: Any) -> Any:
    mod = sys.modules.get("job_manager")
    if mod is None and __package__:
        mod = sys.modules.get(f"{__package__}.job_manager")
    return getattr(mod, name, default) if mod is not None else default



def _build_storyboard_kf_prompts(
    scene_lock: str,
    acts_prompt: Sequence[str],
    num_acts: int,
) -> List[Dict[str, str]]:
    """Build N+1 chained Start/End keyframe prompts for N acts (KF_i = Act i End / Act i+1 Start)."""
    n = max(1, int(num_acts))
    prompts = [str(p or "").strip() for p in (acts_prompt or []) if str(p or "").strip()]
    if not prompts:
        prompts = ["自然流畅地完成镜头表演"]

    def _act_beats(act_idx_1: int) -> Tuple[str, str]:
        resolved, _, _, _ = _build_micro_act_action(prompts, act_idx_1, n)
        lines = [ln.strip() for ln in resolved.splitlines() if ln.strip()]
        if not lines:
            return resolved, resolved
        return lines[0], lines[-1]

    def _is_mostly_english(txt: str) -> bool:
        s = str(txt or "")
        ascii_letters = sum(1 for ch in s if ("a" <= ch <= "z") or ("A" <= ch <= "Z"))
        non_space = sum(1 for ch in s if not ch.isspace())
        return non_space > 0 and (ascii_letters / non_space) >= 0.55

    def _trim_beat(txt: str, max_len: int = 200) -> str:
        clean = re.sub(r"\s+", " ", str(txt or "")).strip().rstrip(".。;；,，")
        if len(clean) <= max_len:
            return clean
        cut = clean[:max_len]
        for sep in (". ", "。", "; ", "；", ", ", "，", " "):
            pos = cut.rfind(sep)
            if pos >= int(max_len * 0.55):
                return cut[:pos].rstrip(".。;；,，")
        return cut.rstrip(".。;；,，")

    items: List[Dict[str, str]] = []
    for k in range(n + 1):
        if k == 0:
            open_b, _ = _act_beats(1)
            open_c = _trim_beat(open_b, 220)
            label = "第 1 幕 · 起始帧"
            if _is_mostly_english(open_c):
                prompt = f"Opening keyframe: {open_c}. Crisp cinematic composition with clear forward motion energy."
            else:
                prompt = f"第 1 幕开场起始构图：{open_c}。画面锐利清晰，人物姿态充满行进势能，适合作为首帧起势。"
        elif k == n:
            _, close_b = _act_beats(n)
            close_c = _trim_beat(close_b, 220)
            label = f"第 {n} 幕 · 结束帧"
            if _is_mostly_english(close_c):
                prompt = f"Closing keyframe: {close_c}. Balanced composition with natural fabric and lighting flow."
            else:
                prompt = f"第 {n} 幕终幕尾声构图：{close_c}。构图完整，衣摆与光线富有自然动态张力。"
        else:
            _, prev_close = _act_beats(k)
            next_open, _ = _act_beats(k + 1)
            prev_c = _trim_beat(prev_close, 160)
            next_c = _trim_beat(next_open, 160)
            label = f"第 {k} 幕尾 / 第 {k + 1} 幕首"
            if _is_mostly_english(prev_c + " " + next_c):
                prompt = (
                    f"Transition keyframe bridging act {k} ({prev_c}) into act {k + 1} ({next_c}), "
                    "preserving consistent character appearances, outfits, and lighting."
                )
            else:
                prompt = f"承接第 {k} 幕尾声（{prev_c}）并过渡到第 {k + 1} 幕开场（{next_c}）的连贯动作关键帧，人物外观与场景一致。"
        items.append({"index": k, "label": label, "prompt": prompt})
    return items


def _is_valid_image_file(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size <= 64:
        return False
    try:
        with Image.open(path) as im:
            im.verify()
        return True
    except Exception:
        return False


def _attach_optional_inference_opts(spec: Dict[str, Any], job: Dict[str, Any]) -> Dict[str, Any]:
    """Forward optional advanced inference overrides only when explicitly set (None => worker auto)."""
    if job.get("first_block_cache_threshold") is not None:
        spec["first_block_cache_threshold"] = float(job["first_block_cache_threshold"])
    if job.get("h3_reference_compression"):
        rc_val = str(job["h3_reference_compression"]).strip().lower()
        if rc_val in {"off", "on", "strong"}:
            spec["ref_compression"] = rc_val
    if job.get("use_32b_te") is not None:
        spec["use_32b_te"] = bool(job["use_32b_te"])
    if job.get("lock_single_model") is not None:
        spec["lock_single_model"] = bool(job["lock_single_model"])
    return spec


class ProductionPipelineMixin:
    def _run_audition_worker(self, job_id: str) -> None:
        job = self.get_job(job_id)
        if not job:
            return
        if str(job.get("audition_mode") or "video_5s").strip().lower() == "t2i":
            self._run_t2i_audition_worker(job_id)
            return
        cancel_ev = self._cancel_events.get(job_id) or threading.Event()
        job_dir = self.jobs_dir / job_id
        aud_mp4 = job_dir / "audition" / "audition_5s.mp4"
        uploads: List[Tuple[Path, str]] = []

        image_start = ""
        image_refs: List[str] = []
        if job.get("user_ref_path") and Path(str(job["user_ref_path"])).is_file():
            up_p = Path(str(job["user_ref_path"]))
            r_ref = f"content/h3_jobs/{job_id}/audition/{up_p.name}"
            uploads.append((up_p, r_ref))
            image_start = f"/{r_ref}"
            image_refs = [f"/{r_ref}"]

        audio_guide = ""
        if job.get("bgm_wav_path") and Path(str(job["bgm_wav_path"])).is_file():
            aud_wav = job_dir / "audition" / "audition_bgm.wav"
            _jm_fn('slice_audio_wav', slice_audio_wav)(Path(str(job["bgm_wav_path"])), aud_wav, 0.0, 6.0)
            r_wav = f"content/h3_jobs/{job_id}/audition/audition_bgm.wav"
            uploads.append((aud_wav, r_wav))
            audio_guide = f"/{r_wav}"

        aud_preset = str(job.get("audition_preset") or "balanced")
        if aud_preset not in PRESET_MAP:
            aud_preset = "balanced"
        first_valid_act = next(
            (str(a).strip() for a in (job.get("acts_prompt") or []) if str(a).strip()),
            "自然流畅地完成表演动作",
        )
        aud_act_envs = list(job.get("act_envs") or [])
        aud_act_env_0 = str(aud_act_envs[0] or "").strip() if aud_act_envs else ""
        spec = {
            "scene_lock": job["scene_lock"],
            "act_env": aud_act_env_0,
            "action_text": first_valid_act,
            "preset_key": aud_preset,
            "target_preset_key": str(job.get("preset_key") or aud_preset),
            "target_gpu": str(job.get("gpu") or "T4"),
            "is_audition": True,
            "compute_mode": str(job.get("mode") or "free"),
            "num_frames": 124,
            "seed": int(job["seed"]),
            "soundscape": job["soundscape"],
            "image_start": image_start,
            "image_refs": image_refs,
            "audio_guide": audio_guide,
            "drive_check_updates": bool(job.get("drive_check_updates", True)),
        }
        _attach_optional_inference_opts(spec, job)
        try:
            aud_probe_png = job_dir / "audition" / ".audition_verify_last.png"
            aud_valid, _ = self._validate_clip_integrity(aud_mp4, aud_probe_png)
            resumed_aud_src = "本地断点"
            if not aud_valid and job.get("drive_cache"):
                if aud_mp4.is_file():
                    with contextlib.suppress(OSError):
                        aud_mp4.unlink()
                if self._try_resume_clip_from_drive(
                    job_id=job_id,
                    step_tag="audition",
                    local_out_mp4=aud_mp4,
                    cache_account=str(job.get("drive_cache_account") or "auto"),
                    fallback_accounts=[str(job.get("drive_cache_resolved_account") or "")],
                ):
                    aud_valid, _ = self._validate_clip_integrity(aud_mp4, aud_probe_png)
                    resumed_aud_src = "Google Drive 云端断点"
            with contextlib.suppress(OSError):
                if aud_probe_png.exists():
                    aud_probe_png.unlink()

            if aud_valid:
                acct, sess = "checkpoint", "resumed"
                self._log(job_id, f"⏭️ 5 秒试镜已从{resumed_aud_src}恢复，跳过重复拍摄！")
            else:
                aud_goal_mode = bool(job.get("goal_mode"))
                aud_attempt = 0
                while True:
                    aud_attempt += 1
                    try:
                        acct, sess = self._run_remote_single_clip(
                            job_id=job_id,
                            step_tag="audition",
                            spec=spec,
                            local_out_mp4=aud_mp4,
                            uploads=uploads,
                            cancel_ev=cancel_ev,
                            progress_span=(0.0, 24.5),
                        )
                        break
                    except (InterruptedError, FreePoolCooldownPauseError):
                        raise
                    except Exception as aud_exc:
                        msg_aud = str(aud_exc)
                        is_fatal_aud = _is_non_retryable_remote_error(msg_aud) or (not _is_failover_error(msg_aud) and "确定性错误" in msg_aud)
                        if (not aud_goal_mode) or is_fatal_aud or aud_attempt >= 8:
                            raise
                        with contextlib.suppress(OSError):
                            if aud_mp4.is_file():
                                aud_mp4.unlink()
                        with self._lock:
                            j_ag = self._jobs.get(job_id)
                            if j_ag:
                                gs_a = j_ag.setdefault("goal_stats", {})
                                gs_a["recoveries"] = int(gs_a.get("recoveries") or 0) + 1
                                gs_a["last_interrupt_reason"] = msg_aud[:120]
                                self._save_job_locked(j_ag)
                        self._log(
                            job_id,
                            f"🔄 [挂机自愈] 5 秒试镜遭遇异常（{msg_aud[:100]}），已清理残片并自动重试（第 {aud_attempt + 1} 次）...",
                        )
                        retry_wait = self.goal_retry_delays_sec[min(aud_attempt - 1, len(self.goal_retry_delays_sec) - 1)]
                        if cancel_ev.wait(retry_wait):
                            raise InterruptedError("任务已取消")
            if job.get("drive_cache"):
                self._sync_local_file_to_drive(
                    job_id=job_id,
                    filename="audition.mp4",
                    local_path=aud_mp4,
                    cache_account=str(job.get("drive_cache_account") or "auto"),
                    fallback_accounts=[str(job.get("drive_cache_resolved_account") or "")],
                )
            frames = _jm_fn('extract_preview_frames', extract_preview_frames)(aud_mp4, job_dir / "audition", count=4)
            info = _jm_fn('probe_media', probe_media)(aud_mp4)
            self._sync_job_manifest_to_drive(job_id)
            with self._lock:
                j = self._jobs[job_id]
                j["state"] = "awaiting_anchor"
                j["progress_pct"] = 25.0
                j["status_text"] = "✅ 5 秒试镜已完成，请点选满意定妆帧并开启全片连拍"
                j["audition"] = {
                    "mp4_path": str(aud_mp4),
                    "video_url": f"/api/jobs/{job_id}/files/audition/{aud_mp4.name}",
                    "duration_sec": info.get("duration", 0.0),
                    "frames": [
                        {
                            "index": f["index"],
                            "key": f"cand_{f['index']}",
                            "timestamp": f["timestamp"],
                            "url": f"/api/jobs/{job_id}/files/audition/{f['filename']}",
                        }
                        for f in frames
                    ],
                }
                self._save_job_locked(j)
            self._log(job_id, f"✅ [{acct}] 5 秒试镜完成，已提取 4 张候选帧（会话 {sess}）。")

            if bool(job.get("goal_mode")) and bool(job.get("goal_auto_anchor", True)) and frames:
                cand_paths = [Path(str(f["path"])) for f in frames if f.get("path")]
                best_idx, best_path, best_score = _jm_fn('select_best_anchor_frame', select_best_anchor_frame)(cand_paths)
                anchor_dst = job_dir / "input" / "anchor_ref.png"
                anchor_dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(best_path, anchor_dst)
                with self._lock:
                    j = self._jobs[job_id]
                    j["anchor_ref_path"] = str(anchor_dst)
                    j["anchor_choice"] = f"cand_{best_idx}"
                    j["phase"] = "production"
                    j["state"] = "running"
                    j["status_text"] = f"🎯 挂机模式已自动优选第 {best_idx} 帧为定妆锚点，无缝进入全片连拍..."
                    self._save_job_locked(j)
                self._log(
                    job_id,
                    f"🎯 [挂机自动选帧] 已按清晰度与曝光评分自动锁定第 {best_idx} 帧（评分 {best_score:.1f}），复用当前热机直奔全片连拍！",
                )
                self._run_production_worker(job_id)
                return

            self._start_anchor_watcher(job_id)
        except FreePoolCooldownPauseError as cd_exc:
            self._log(job_id, f"⏸️ {cd_exc}")
            with self._lock:
                j = self._jobs.get(job_id)
                if j:
                    j["state"] = "paused"
                    j["error"] = ""
                    j["active_runtime"] = None
                    j["status_text"] = f"⏸️ {cd_exc}"
                    self._save_job_locked(j)
        except InterruptedError:
            self._log(job_id, "🛑 5 秒试镜已取消。")
            if job["mode"] == "pro":
                self._stop_all_pro_sessions_for_job(job_id)
        except Exception as exc:
            self._log(job_id, f"❌ 5 秒试镜失败：{exc}")
            with self._lock:
                j = self._jobs.get(job_id)
                if j:
                    j["state"] = "failed"
                    j["error"] = str(exc)
                    j["active_runtime"] = None
                    j["status_text"] = f"试镜失败：{exc}"
                    self._save_job_locked(j)
            if job["mode"] == "pro":
                self._stop_all_pro_sessions_for_job(job_id)



    def _run_t2i_audition_worker(self, job_id: str) -> None:
        """Stage 1 (T2I): Generate 4 crisp static character & element anchor candidates via MiniMax-H3 image_mode=1."""
        job = self.get_job(job_id)
        if not job:
            return
        cancel_ev = self._cancel_events.get(job_id) or threading.Event()
        job_dir = self.jobs_dir / job_id
        aud_dir = job_dir / "audition"
        aud_dir.mkdir(parents=True, exist_ok=True)
        uploads: List[Tuple[Path, str]] = []
        image_refs: List[str] = []
        if job.get("user_ref_path") and Path(str(job["user_ref_path"])).is_file():
            up_p = Path(str(job["user_ref_path"]))
            r_ref = f"content/h3_jobs/{job_id}/audition/{up_p.name}"
            uploads.append((up_p, r_ref))
            image_refs = [f"/{r_ref}"]

        aud_preset = str(job.get("audition_preset") or "balanced")
        if aud_preset not in PRESET_MAP:
            aud_preset = "balanced"
        aud_cands = max(1, min(4, int(job.get("audition_candidates") or 4)))
        t2i_act_envs = list(job.get("act_envs") or [])
        t2i_act_env_0 = str(t2i_act_envs[0] or "").strip() if t2i_act_envs else ""
        spec = {
            "scene_lock": job["scene_lock"],
            "act_env": t2i_act_env_0,
            "action_text": "清晰正面或四分之三身角色与核心场景要素定妆照，人物面部五官、发型、服饰与核心道具完整锐利，无运动模糊，构图干净。",
            "preset_key": aud_preset,
            "target_preset_key": str(job.get("preset_key") or aud_preset),
            "target_gpu": str(job.get("gpu") or "T4"),
            "is_audition": True,
            "compute_mode": str(job.get("mode") or "free"),
            "num_frames": 1,
            "image_mode": 1,
            "batch_size": aud_cands,
            "seed": int(job["seed"]),
            "soundscape": "",
            "image_start": "",
            "image_end": "",
            "image_refs": image_refs,
            "audio_guide": "",
            "drive_check_updates": bool(job.get("drive_check_updates", True)),
        }
        _attach_optional_inference_opts(spec, job)
        try:
            primary_png = aud_dir / "still_00.png"
            acct, sess = self._run_remote_single_clip(
                job_id=job_id,
                step_tag="audition_t2i",
                spec=spec,
                local_out_mp4=primary_png,
                uploads=uploads,
                cancel_ev=cancel_ev,
                progress_span=(0.0, 24.5),
            )
            frames_meta: List[Dict[str, Any]] = []
            cand_paths: List[Path] = []
            ts_int = int(time.time())
            for idx in range(aud_cands):
                src_p = aud_dir / f"still_{idx:02d}.png"
                if src_p.is_file() and src_p.stat().st_size > 64:
                    cand_p = aud_dir / f"cand_{idx + 1}.png"
                    shutil.copyfile(src_p, cand_p)
                    cand_paths.append(cand_p)
                    frames_meta.append(
                        {
                            "index": idx + 1,
                            "key": f"cand_{idx + 1}",
                            "timestamp": f"定妆方案 #{idx + 1}",
                            "url": f"/api/jobs/{job_id}/files/audition/{cand_p.name}?t={ts_int}",
                        }
                    )
            if not frames_meta:
                raise RuntimeError("文生图定妆未生成有效候选图片")

            self._sync_job_manifest_to_drive(job_id)
            with self._lock:
                j = self._jobs[job_id]
                j["state"] = "awaiting_anchor"
                j["progress_pct"] = 25.0
                j["status_text"] = "✅ 角色定妆照已生成，请挑选最满意的 1 张进入分镜关键帧或直接连拍"
                j["audition"] = {
                    "mode": "t2i",
                    "mp4_path": "",
                    "video_url": "",
                    "duration_sec": 0.0,
                    "frames": frames_meta,
                }
                self._save_job_locked(j)
            self._log(job_id, f"✅ [{acct}] 文生图角色定妆完成，已生成 {len(frames_meta)} 张高清候选图（会话 {sess}）。")

            if bool(job.get("goal_mode")) and bool(job.get("goal_auto_anchor", True)) and cand_paths:
                best_idx, best_path, best_score = _jm_fn('select_best_anchor_frame', select_best_anchor_frame)(cand_paths)
                anchor_dst = job_dir / "input" / "anchor_ref.png"
                anchor_dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(best_path, anchor_dst)
                with self._lock:
                    j = self._jobs[job_id]
                    j["anchor_ref_path"] = str(anchor_dst)
                    j["anchor_choice"] = f"cand_{best_idx}"
                    j["phase"] = "storyboard" if bool(j.get("use_storyboard", False)) else "production"
                    j["state"] = "running"
                    j["status_text"] = f"🎯 挂机模式已自动锁定定妆图 #{best_idx}，继续推进流程..."
                    self._save_job_locked(j)
                if bool(job.get("use_storyboard", False)):
                    self._run_storyboard_worker(job_id, auto_confirm=True)
                else:
                    self._run_production_worker(job_id)
                return

            self._start_anchor_watcher(job_id)
        except FreePoolCooldownPauseError as cd_exc:
            self._log(job_id, f"⏸️ {cd_exc}")
            with self._lock:
                j = self._jobs.get(job_id)
                if j:
                    j["state"] = "paused"
                    j["error"] = ""
                    j["active_runtime"] = None
                    j["status_text"] = f"⏸️ {cd_exc}"
                    self._save_job_locked(j)
        except InterruptedError:
            self._log(job_id, "🛑 文生图角色定妆已取消。")
            if job["mode"] == "pro":
                self._stop_all_pro_sessions_for_job(job_id)
        except Exception as exc:
            self._log(job_id, f"❌ 文生图角色定妆失败：{exc}")
            with self._lock:
                j = self._jobs.get(job_id)
                if j:
                    j["state"] = "failed"
                    j["error"] = str(exc)
                    j["active_runtime"] = None
                    j["status_text"] = f"角色定妆失败：{exc}"
                    self._save_job_locked(j)
            if job["mode"] == "pro":
                self._stop_all_pro_sessions_for_job(job_id)

    def _run_storyboard_worker(self, job_id: str, *, auto_confirm: bool = False) -> None:
        """Stage 2: Generate N+1 chained Start/End storyboard keyframes via batched single-process H3 Ref2Img (image_mode=1)."""
        job = self.get_job(job_id)
        if not job:
            return
        cancel_ev = self._cancel_events.get(job_id) or threading.Event()
        job_dir = self.jobs_dir / job_id
        sb_dir = job_dir / "storyboard"
        sb_dir.mkdir(parents=True, exist_ok=True)
        num_acts = int(job["num_acts"])
        anchor_local = Path(str(job.get("anchor_ref_path") or ""))

        kf_specs = _build_storyboard_kf_prompts(
            job["scene_lock"],
            list(job.get("acts_prompt") or []),
            num_acts,
        )
        existing_kfs = {
            int(item["index"]): dict(item)
            for item in (job.get("storyboard", {}).get("keyframes") or [])
            if isinstance(item, dict) and "index" in item
        }
        total_kf = len(kf_specs)
        aud_preset = str(job.get("audition_preset") or "balanced")
        if aud_preset not in PRESET_MAP:
            aud_preset = "balanced"

        try:
            if not anchor_local.is_file() and job.get("drive_cache") and str(job.get("anchor_ref_path") or "").strip():
                anchor_local.parent.mkdir(parents=True, exist_ok=True)
                if self._try_resume_file_from_drive(
                    job_id=job_id,
                    filename="anchor_ref.png",
                    local_path=anchor_local,
                    cache_account=str(job.get("drive_cache_account") or "auto"),
                    fallback_accounts=[str(job.get("drive_cache_resolved_account") or "")],
                ):
                    self._log(job_id, "☁️ 本地定妆锚点图缺失，已自动从 Google Drive 恢复以继续生成分镜！")
            if not anchor_local.is_file():
                raise RuntimeError("未找到已锁定的角色定妆图，无法生成分镜关键帧。")

            # 1. Checkpoint resume: reuse any valid local or Drive-backed storyboard keyframes
            keyframes_by_idx: Dict[int, Dict[str, Any]] = {}
            pending_items: List[Dict[str, Any]] = []
            ts_int = int(time.time())
            for k_item in kf_specs:
                if cancel_ev.is_set() or self._shutting_down:
                    raise InterruptedError("任务已取消")
                k_idx = int(k_item["index"])
                kf_png = sb_dir / f"kf_{k_idx:02d}.png"
                custom_prompt = str(existing_kfs.get(k_idx, {}).get("prompt") or k_item["prompt"]).strip()
                kf_seed = int(existing_kfs.get(k_idx, {}).get("seed") or (int(job["seed"]) + 100 + k_idx * 7))

                resumed_src = ""
                if _is_valid_image_file(kf_png):
                    resumed_src = "本地断点"
                elif job.get("drive_cache"):
                    if kf_png.is_file():
                        with contextlib.suppress(OSError):
                            kf_png.unlink()
                    if self._try_resume_file_from_drive(
                        job_id=job_id,
                        filename=f"storyboard_kf_{k_idx:02d}.png",
                        local_path=kf_png,
                        cache_account=str(job.get("drive_cache_account") or "auto"),
                        fallback_accounts=[str(job.get("drive_cache_resolved_account") or "")],
                    ) and _is_valid_image_file(kf_png):
                        resumed_src = "Google Drive 云端断点"

                if resumed_src:
                    self._log(job_id, f"⏭️ 分镜关键帧 {k_idx + 1}/{total_kf}（{k_item['label']}）已从{resumed_src}恢复，自动跳过！")
                    keyframes_by_idx[k_idx] = {
                        "index": k_idx,
                        "label": k_item["label"],
                        "prompt": custom_prompt,
                        "seed": kf_seed,
                        "path": str(kf_png),
                        "url": f"/api/jobs/{job_id}/files/storyboard/{kf_png.name}?t={ts_int}",
                        "status": "done",
                    }
                else:
                    pending_items.append(
                        {
                            "index": k_idx,
                            "label": k_item["label"],
                            "prompt": custom_prompt,
                            "seed": kf_seed,
                            "kf_png": kf_png,
                        }
                    )

            # 2. Single-process batched Wan2GP generation for all pending storyboard keyframes
            if pending_items:
                r_anchor = f"content/h3_jobs/{job_id}/storyboard_anchor.png"
                uploads: List[Tuple[Path, str]] = [(anchor_local, r_anchor)]
                uploaded_remote_paths = {r_anchor}
                batch_tasks: List[Dict[str, Any]] = []
                for p_item in pending_items:
                    k_idx = int(p_item["index"])
                    sub_refs = [f"/{r_anchor}"]
                    if k_idx > 0:
                        prev_kf_p = sb_dir / f"kf_{k_idx - 1:02d}.png"
                        if _is_valid_image_file(prev_kf_p):
                            r_prev = f"content/h3_jobs/{job_id}/storyboard_prev_{k_idx - 1:02d}.png"
                            if r_prev not in uploaded_remote_paths:
                                uploads.append((prev_kf_p, r_prev))
                                uploaded_remote_paths.add(r_prev)
                            sub_refs.append(f"/{r_prev}")
                    batch_tasks.append(
                        {
                            "action_text": p_item["prompt"],
                            "seed": int(p_item["seed"]),
                            "image_refs": sub_refs,
                            "image_mode": 1,
                            "batch_size": 1,
                            "num_frames": 1,
                        }
                    )

                with self._lock:
                    j = self._jobs[job_id]
                    j["status_text"] = f"🎨 正在单进程批量生成 {len(pending_items)}/{total_kf} 张串联分镜关键帧..."
                    self._save_job_locked(j)

                first_p = pending_items[0]
                spec = {
                    "scene_lock": job["scene_lock"],
                    "action_text": first_p["prompt"],
                    "preset_key": aud_preset,
                    "target_preset_key": str(job.get("preset_key") or aud_preset),
                    "target_gpu": str(job.get("gpu") or "T4"),
                    "is_audition": True,
                    "compute_mode": str(job.get("mode") or "free"),
                    "num_frames": 1,
                    "image_mode": 1,
                    "batch_size": len(pending_items),
                    "batch_tasks": batch_tasks,
                    "seed": int(first_p["seed"]),
                    "soundscape": "",
                    "image_start": "",
                    "image_end": "",
                    "image_refs": batch_tasks[0]["image_refs"],
                    "audio_guide": "",
                    "drive_check_updates": bool(job.get("drive_check_updates", True)),
                }
                _attach_optional_inference_opts(spec, job)

                batch_work_dir = sb_dir / "batch_work"
                batch_work_dir.mkdir(parents=True, exist_ok=True)
                for old_still in batch_work_dir.glob("still_*.png"):
                    with contextlib.suppress(OSError):
                        old_still.unlink()
                batch_tmp_out = batch_work_dir / "still_00.png"

                sb_goal_mode = bool(job.get("goal_mode"))
                sb_attempt = 0
                while True:
                    sb_attempt += 1
                    try:
                        acct, _ = self._run_remote_single_clip(
                            job_id=job_id,
                            step_tag=f"sb_batch_{len(pending_items)}",
                            spec=spec,
                            local_out_mp4=batch_tmp_out,
                            uploads=uploads,
                            cancel_ev=cancel_ev,
                            progress_span=(25.0, 35.0),
                        )
                        break
                    except InterruptedError:
                        raise
                    except Exception as sb_exc:
                        msg_sb = str(sb_exc)
                        is_fatal_sb = _is_non_retryable_remote_error(msg_sb) or "确定性错误" in msg_sb
                        if (not sb_goal_mode) or is_fatal_sb or sb_attempt >= 8:
                            raise
                        with self._lock:
                            j_g = self._jobs.get(job_id)
                            if j_g:
                                gs = j_g.setdefault("goal_stats", {})
                                gs["recoveries"] = int(gs.get("recoveries") or 0) + 1
                                gs["last_interrupt_reason"] = msg_sb[:120]
                                self._save_job_locked(j_g)
                        self._log(
                            job_id,
                            f"🔄 [挂机自愈] 分镜批量生成中断（{msg_sb[:100]}），自动重试（第 {sb_attempt + 1} 次）...",
                        )
                        retry_wait = self.goal_retry_delays_sec[min(sb_attempt - 1, len(self.goal_retry_delays_sec) - 1)]
                        if cancel_ev.wait(retry_wait):
                            raise InterruptedError("任务已取消")

                ts_done = int(time.time())
                for out_i, p_item in enumerate(pending_items):
                    src_still = batch_work_dir / f"still_{out_i:02d}.png"
                    if not _is_valid_image_file(src_still):
                        raise RuntimeError(f"分镜关键帧 #{int(p_item['index']) + 1} 生成失败（未输出有效图片）")
                    kf_png = p_item["kf_png"]
                    shutil.copyfile(src_still, kf_png)
                    k_idx = int(p_item["index"])
                    if job.get("drive_cache"):
                        self._sync_local_file_to_drive(
                            job_id=job_id,
                            filename=f"storyboard_kf_{k_idx:02d}.png",
                            local_path=kf_png,
                            cache_account=str(job.get("drive_cache_account") or "auto"),
                            fallback_accounts=[str(job.get("drive_cache_resolved_account") or "")],
                        )
                    keyframes_by_idx[k_idx] = {
                        "index": k_idx,
                        "label": p_item["label"],
                        "prompt": p_item["prompt"],
                        "seed": int(p_item["seed"]),
                        "path": str(kf_png),
                        "url": f"/api/jobs/{job_id}/files/storyboard/{kf_png.name}?t={ts_done}",
                        "status": "done",
                    }
                    self._log(job_id, f"🖼️ [{acct}] 分镜关键帧 {k_idx + 1}/{total_kf}（{p_item['label']}）已就绪。")

            keyframes_out = [keyframes_by_idx[int(it["index"])] for it in kf_specs]
            if job.get("drive_cache"):
                self._sync_job_manifest_to_drive(job_id)

            with self._lock:
                j = self._jobs[job_id]
                j["storyboard"] = {"keyframes": keyframes_out, "confirmed": bool(auto_confirm)}
                j["state"] = "running" if auto_confirm else "awaiting_storyboard"
                j["phase"] = "production" if auto_confirm else "storyboard"
                j["progress_pct"] = 35.0
                j["status_text"] = (
                    "🎯 挂机分镜全部就绪，立即启动 FL2VA 首尾帧连拍..."
                    if auto_confirm
                    else f"✅ {total_kf} 张串联分镜关键帧已就绪，可逐张重抽/替换，确认后启动 FL2VA 首尾帧连拍"
                )
                self._save_job_locked(j)

            if auto_confirm:
                self._run_production_worker(job_id)
                return
            self._start_anchor_watcher(job_id)
        except FreePoolCooldownPauseError as cd_exc:
            self._log(job_id, f"⏸️ {cd_exc}")
            with self._lock:
                j = self._jobs.get(job_id)
                if j:
                    j["state"] = "paused"
                    j["error"] = ""
                    j["active_runtime"] = None
                    j["status_text"] = f"⏸️ {cd_exc}"
                    self._save_job_locked(j)
        except InterruptedError:
            self._log(job_id, "🛑 分镜关键帧生成已取消。")
            if job["mode"] == "pro":
                self._stop_all_pro_sessions_for_job(job_id)
        except Exception as exc:
            self._log(job_id, f"❌ 分镜关键帧生成失败：{exc}")
            with self._lock:
                j = self._jobs.get(job_id)
                if j:
                    j["state"] = "failed"
                    j["error"] = str(exc)
                    j["active_runtime"] = None
                    j["status_text"] = f"分镜关键帧生成失败：{exc}"
                    self._save_job_locked(j)
            if job["mode"] == "pro":
                self._stop_all_pro_sessions_for_job(job_id)

    def _run_storyboard_regen_worker(self, job_id: str) -> None:
        """Regenerate a single storyboard keyframe in-place and return to awaiting_storyboard."""
        job = self.get_job(job_id)
        if not job:
            return
        cancel_ev = self._cancel_events.get(job_id) or threading.Event()
        req = dict(job.get("_pending_kf_regen") or {})
        k_idx = int(req.get("index", 0))
        job_dir = self.jobs_dir / job_id
        sb_dir = job_dir / "storyboard"
        sb_dir.mkdir(parents=True, exist_ok=True)
        anchor_local = Path(str(job.get("anchor_ref_path") or ""))
        aud_preset = str(job.get("audition_preset") or "balanced")
        if aud_preset not in PRESET_MAP:
            aud_preset = "balanced"
        prompt_text = str(req.get("prompt") or "").strip()
        kf_seed = int(req.get("seed") or (int(job["seed"]) + 200 + k_idx * 13 + int(time.time()) % 97))
        try:
            if not anchor_local.is_file():
                raise RuntimeError("未找到角色定妆图，无法重抽分镜帧。")
            r_anchor = f"content/h3_jobs/{job_id}/storyboard_anchor.png"
            uploads: List[Tuple[Path, str]] = [(anchor_local, r_anchor)]
            image_refs = [f"/{r_anchor}"]
            if k_idx > 0:
                prev_kf = sb_dir / f"kf_{k_idx - 1:02d}.png"
                if _is_valid_image_file(prev_kf):
                    r_prev = f"content/h3_jobs/{job_id}/storyboard_prev_{k_idx - 1:02d}.png"
                    uploads.append((prev_kf, r_prev))
                    image_refs.append(f"/{r_prev}")
            spec = {
                "scene_lock": job["scene_lock"],
                "action_text": prompt_text,
                "preset_key": aud_preset,
                "target_preset_key": str(job.get("preset_key") or aud_preset),
                "target_gpu": str(job.get("gpu") or "T4"),
                "is_audition": True,
                "compute_mode": str(job.get("mode") or "free"),
                "num_frames": 1,
                "image_mode": 1,
                "batch_size": 1,
                "seed": kf_seed,
                "soundscape": "",
                "image_start": "",
                "image_end": "",
                "image_refs": image_refs,
                "audio_guide": "",
                "drive_check_updates": bool(job.get("drive_check_updates", True)),
            }
            _attach_optional_inference_opts(spec, job)
            kf_work_dir = sb_dir / f"kf_{k_idx:02d}_work"
            kf_work_dir.mkdir(parents=True, exist_ok=True)
            kf_tmp_out = kf_work_dir / "still_00.png"
            acct, _ = self._run_remote_single_clip(
                job_id=job_id,
                step_tag=f"sb_kf_{k_idx:02d}_r{kf_seed % 1000}",
                spec=spec,
                local_out_mp4=kf_tmp_out,
                uploads=uploads,
                cancel_ev=cancel_ev,
                progress_span=(30.0, 35.0),
            )
            if not _is_valid_image_file(kf_tmp_out):
                raise RuntimeError(f"分镜关键帧 #{k_idx + 1} 重抽未输出有效图片")
            kf_png = sb_dir / f"kf_{k_idx:02d}.png"
            shutil.copyfile(kf_tmp_out, kf_png)
            if job.get("drive_cache"):
                self._sync_local_file_to_drive(
                    job_id=job_id,
                    filename=f"storyboard_kf_{k_idx:02d}.png",
                    local_path=kf_png,
                    cache_account=str(job.get("drive_cache_account") or "auto"),
                    fallback_accounts=[str(job.get("drive_cache_resolved_account") or "")],
                )
            ts_int = int(time.time())
            with self._lock:
                j = self._jobs[job_id]
                kfs = list(j.get("storyboard", {}).get("keyframes") or [])
                for item in kfs:
                    if int(item.get("index", -1)) == k_idx:
                        item["prompt"] = prompt_text
                        item["seed"] = kf_seed
                        item["path"] = str(kf_png)
                        item["url"] = f"/api/jobs/{job_id}/files/storyboard/{kf_png.name}?t={ts_int}"
                        item["status"] = "done"
                j["storyboard"] = {"keyframes": kfs, "confirmed": False}
                j.pop("_pending_kf_regen", None)
                j["state"] = "awaiting_storyboard"
                j["phase"] = "storyboard"
                j["status_text"] = f"✅ 分镜关键帧 #{k_idx + 1} 已重抽更新，确认无误后可启动 FL2VA 首尾帧连拍"
                self._save_job_locked(j)
            self._log(job_id, f"🔄 [{acct}] 分镜关键帧 #{k_idx + 1} 重抽完成（Seed {kf_seed}）。")
            self._start_anchor_watcher(job_id)
        except InterruptedError:
            self._log(job_id, f"🛑 分镜关键帧 #{k_idx + 1} 重抽已取消。")
            with self._lock:
                j = self._jobs.get(job_id)
                if j:
                    j.pop("_pending_kf_regen", None)
                    if j.get("state") == "running":
                        j["state"] = "cancelled"
                        j["status_text"] = "任务已取消"
                    self._save_job_locked(j)
            if job["mode"] == "pro":
                self._stop_all_pro_sessions_for_job(job_id)
        except Exception as exc:
            self._log(job_id, f"❌ 分镜关键帧 #{k_idx + 1} 重抽失败：{exc}")
            with self._lock:
                j = self._jobs.get(job_id)
                if j:
                    j.pop("_pending_kf_regen", None)
                    j["state"] = "awaiting_storyboard"
                    j["phase"] = "storyboard"
                    j["error"] = str(exc)
                    j["status_text"] = f"分镜帧 #{k_idx + 1} 重抽失败：{exc}"
                    self._save_job_locked(j)
            self._start_anchor_watcher(job_id)

    def _run_production_worker(self, job_id: str) -> None:
        job = self.get_job(job_id)
        if not job:
            return
        cancel_ev = self._cancel_events.get(job_id) or threading.Event()
        job_dir = self.jobs_dir / job_id
        preset_key = str(job["preset_key"])
        num_acts = int(job["num_acts"])
        frames_per_act = int(job["frames_per_act"])
        target_sec = int(job["duration_sec"])
        acts_dir = job_dir / "acts" / preset_key
        acts_dir.mkdir(parents=True, exist_ok=True)
        anchor_local = Path(str(job["anchor_ref_path"]))
        bgm_wav = Path(str(job["bgm_wav_path"])) if job.get("bgm_wav_path") and Path(str(job["bgm_wav_path"])).is_file() else None
        keep_warm_lease = False

        try:
            # Complementary anchor_ref.png protection: recover from Drive if missing locally, or back up if present
            if not anchor_local.is_file() and job.get("drive_cache"):
                anchor_local.parent.mkdir(parents=True, exist_ok=True)
                if self._try_resume_file_from_drive(
                    job_id=job_id,
                    filename="anchor_ref.png",
                    local_path=anchor_local,
                    cache_account=str(job.get("drive_cache_account") or "auto"),
                    fallback_accounts=[str(job.get("drive_cache_resolved_account") or "")],
                ):
                    self._log(job_id, "☁️ 本地定妆锚点图缺失，已自动从 Google Drive 云端断点恢复！")
            if anchor_local.is_file() and job.get("drive_cache"):
                self._sync_local_file_to_drive(
                    job_id=job_id,
                    filename="anchor_ref.png",
                    local_path=anchor_local,
                    cache_account=str(job.get("drive_cache_account") or "auto"),
                    fallback_accounts=[str(job.get("drive_cache_resolved_account") or "")],
                )
                self._sync_job_manifest_to_drive(job_id)

            act_files: List[Path] = []
            act_cut_ends: List[Optional[float]] = []
            is_director_cut = preset_key == "director_cut"
            seam_modes: List[str] = []
            aud_mp4 = Path(str(job.get("audition", {}).get("mp4_path") or ""))
            aud_preset_used = str(job.get("audition_preset") or "speed")
            aud_dur = (
                float(_jm_fn('probe_media', probe_media)(aud_mp4).get("duration") or 0.0)
                if aud_mp4.is_file()
                else 0.0
            )
            can_reuse_audition = (
                target_sec == 5
                and preset_key == aud_preset_used
                and job.get("anchor_choice") != "user_ref"
                and aud_dur > 2.0
            )
            if can_reuse_audition:
                self._log(job_id, f"⚡ 5 秒成片档位（{PRESET_MAP[preset_key]['label']}）与试镜一致，直接复用试镜成片无需重复等待！")
                act_files = [aud_mp4]
                seam_modes = ["continuous"]
                with self._lock:
                    j = self._jobs[job_id]
                    j["acts"][0]["status"] = "done"
                    j["acts"][0]["mp4_path"] = str(aud_mp4)
                    j["acts"][0]["duration_sec"] = aud_dur
                    j["acts"][0]["seam_mode"] = "continuous"
                    j["acts"][0]["message"] = f"已复用试镜成片（{aud_dur:.1f}s）"
                    self._save_job_locked(j)
            else:
                for idx in range(1, num_acts + 1):
                    if cancel_ev.is_set() or self._shutting_down:
                        raise InterruptedError("任务已取消")

                    act_mp4 = acts_dir / f"act_{idx:02d}.mp4"
                    verify_png = job_dir / "input" / f"act_{idx:02d}_last.png"
                    ok_local, existing = self._validate_clip_integrity(act_mp4, verify_png)
                    resumed_src = "本地断点"
                    if not ok_local and job.get("drive_cache"):
                        if act_mp4.is_file():
                            self._log(job_id, f"⚠️ 检测到本地第 {idx} 幕断点文件损坏/截断，自动从 Google Drive 拉取健康副本自愈...")
                            with contextlib.suppress(OSError):
                                act_mp4.unlink()
                        if self._try_resume_clip_from_drive(
                            job_id=job_id,
                            step_tag=f"act_{idx:02d}",
                            local_out_mp4=act_mp4,
                            cache_account=str(job.get("drive_cache_account") or "auto"),
                            fallback_accounts=[str(job.get("drive_cache_resolved_account") or "")],
                        ):
                            ok_local, existing = self._validate_clip_integrity(act_mp4, verify_png)
                            resumed_src = "Google Drive 云端断点"
                    if ok_local:
                        self._log(job_id, f"⏭️ 第 {idx}/{num_acts} 幕已从{resumed_src}通过完整性校验并恢复（{existing['duration']:.1f}s），自动跳过！")
                        if resumed_src == "本地断点" and job.get("drive_cache"):
                            self._sync_local_file_to_drive(
                                job_id=job_id,
                                filename=f"act_{idx:02d}.mp4",
                                local_path=act_mp4,
                                cache_account=str(job.get("drive_cache_account") or "auto"),
                                fallback_accounts=[str(job.get("drive_cache_resolved_account") or "")],
                            )
                        act_files.append(act_mp4)
                        act_seam_mode = "hard_cut" if (is_director_cut and idx >= 2) else "continuous"
                        with self._lock:
                            j = self._jobs[job_id]
                            saved_cut_end = j["acts"][idx - 1].get("cut_end_sec")
                            saved_seam_mode = str(j["acts"][idx - 1].get("seam_mode") or act_seam_mode)
                            j["acts"][idx - 1]["status"] = "done"
                            j["acts"][idx - 1]["mp4_path"] = str(act_mp4)
                            j["acts"][idx - 1]["duration_sec"] = existing["duration"]
                            j["acts"][idx - 1]["seam_mode"] = saved_seam_mode
                            j["acts"][idx - 1]["message"] = f"已从{resumed_src}恢复（{existing['duration']:.1f}s）"
                            j["progress_pct"] = round(25.0 + 70.0 * (idx / num_acts), 1)
                            self._save_job_locked(j)
                        act_cut_ends.append(saved_cut_end)
                        seam_modes.append(saved_seam_mode)
                        continue

                    uploads: List[Tuple[Path, str]] = []
                    image_refs_remote: List[str] = []
                    r_end = ""
                    remix_kfs = list(job.get("remix_keyframes") or [])
                    is_remix_bridge = (job.get("job_type") == "remix") and (len(remix_kfs) >= idx + 1)
                    sb_data = job.get("storyboard") if isinstance(job.get("storyboard"), dict) else {}
                    sb_kfs = list(sb_data.get("keyframes") or [])
                    is_storyboard_fl2va = (
                        (not is_remix_bridge)
                        and bool(sb_data.get("confirmed"))
                        and len(sb_kfs) >= idx + 1
                        and Path(str(sb_kfs[idx - 1].get("path") or "")).is_file()
                        and Path(str(sb_kfs[idx].get("path") or "")).is_file()
                    )

                    custom_act_start = job_dir / "input" / f"act_{idx:02d}_start.png"
                    custom_act_end = job_dir / "input" / f"act_{idx:02d}_end.png"
                    used_custom_act_start = (
                        (not is_remix_bridge)
                        and (not is_storyboard_fl2va)
                        and custom_act_start.is_file()
                        and custom_act_start.stat().st_size > 0
                    )
                    if used_custom_act_start:
                        r_start = f"content/h3_jobs/{job_id}/act_{idx:02d}_start.png"
                        uploads.append((custom_act_start, r_start))
                        if custom_act_end.is_file() and custom_act_end.stat().st_size > 0:
                            r_end = f"content/h3_jobs/{job_id}/act_{idx:02d}_end.png"
                            uploads.append((custom_act_end, r_end))
                    elif is_remix_bridge:
                        kf_start_p = Path(str(remix_kfs[idx - 1]))
                        kf_end_p = Path(str(remix_kfs[idx]))
                        r_start = f"content/h3_jobs/{job_id}/remix_bridge_{idx:02d}_start.png"
                        uploads.append((kf_start_p, r_start))
                        if frames_per_act <= 124:
                            r_end = f"content/h3_jobs/{job_id}/remix_bridge_{idx:02d}_end.png"
                            uploads.append((kf_end_p, r_end))
                        else:
                            r_end = ""
                    elif is_storyboard_fl2va:
                        kf_start_p = Path(str(sb_kfs[idx - 1]["path"]))
                        kf_end_p = Path(str(sb_kfs[idx]["path"]))
                        # Strict FL2VA (image_start + image_end) is only valid for single-window acts (<=124 frames, e.g. fast_cut 5s/shot).
                        # In PW multi-window mode (frames_per_act > 124), Wan2GP binds image_end to Window 1 and conflicts with sliding_window_overlap=18,
                        # causing severe tail freezes. Disable image_end in PW mode and chain Act N+1 from Act N's live-motion tail frame.
                        if frames_per_act <= 124:
                            r_end = f"content/h3_jobs/{job_id}/sb_act_{idx:02d}_end.png"
                            uploads.append((kf_end_p, r_end))
                        else:
                            r_end = ""
                        used_tail_handoff = False
                        if frames_per_act > 124 and idx > 1 and act_files and Path(act_files[-1]).is_file():
                            last_png = job_dir / "input" / f"sb_act_{idx - 1:02d}_last.png"
                            try:
                                _, prev_cut_end = _jm_fn('extract_best_tail_frame', extract_best_tail_frame)(
                                    act_files[-1], last_png, window_frames=8
                                )
                                if last_png.is_file() and last_png.stat().st_size > 64:
                                    if len(act_cut_ends) >= idx - 1:
                                        act_cut_ends[idx - 2] = prev_cut_end
                                    if idx >= 2:
                                        with self._lock:
                                            j = self._jobs[job_id]
                                            if len(j.get("acts") or []) >= idx - 1:
                                                j["acts"][idx - 2]["cut_end_sec"] = prev_cut_end
                                                self._save_job_locked(j)
                                    r_start = f"content/h3_jobs/{job_id}/sb_act_{idx - 1:02d}_last.png"
                                    uploads.append((last_png, r_start))
                                    used_tail_handoff = True
                            except Exception:
                                used_tail_handoff = False
                        if not used_tail_handoff:
                            r_start = f"content/h3_jobs/{job_id}/sb_act_{idx:02d}_start.png"
                            uploads.append((kf_start_p, r_start))
                    elif idx == 1 or is_director_cut:
                        r_anchor = f"content/h3_jobs/{job_id}/anchor_ref.png"
                        uploads.append((anchor_local, r_anchor))
                        r_start = r_anchor
                    else:
                        is_free_single_model = str(job.get("mode") or "free").strip().lower() == "free"
                        last_png = job_dir / "input" / f"act_{idx - 1:02d}_last.png"
                        _, prev_cut_end = _jm_fn('extract_best_tail_frame', extract_best_tail_frame)(act_files[-1], last_png, window_frames=8)
                        if len(act_cut_ends) >= idx - 1:
                            act_cut_ends[idx - 2] = prev_cut_end
                        if idx >= 2:
                            with self._lock:
                                j = self._jobs[job_id]
                                if len(j.get("acts") or []) >= idx - 1:
                                    j["acts"][idx - 2]["cut_end_sec"] = prev_cut_end
                                    self._save_job_locked(j)
                        r_start = f"content/h3_jobs/{job_id}/act_{idx - 1:02d}_last.png"
                        uploads.append((last_png, r_start))
                        if not is_free_single_model:
                            r_anchor = f"content/h3_jobs/{job_id}/anchor_ref.png"
                            uploads.append((anchor_local, r_anchor))
                            image_refs_remote = [f"/{r_anchor}"]
                            prev_mid_png = job_dir / "input" / f"act_{idx - 1:02d}_mid_ref.png"
                            if _jm_fn('extract_mid_reference_frame', extract_mid_reference_frame)(act_files[-1], prev_mid_png) is not None:
                                r_prev_mid = f"content/h3_jobs/{job_id}/act_{idx - 1:02d}_mid_ref.png"
                                uploads.append((prev_mid_png, r_prev_mid))
                                image_refs_remote.append(f"/{r_prev_mid}")

                    r_audio = ""
                    if bgm_wav is not None:
                        aligned_frames = align_h3_frames(frames_per_act)
                        act_step_sec = max(4.8, round((aligned_frames / 24.0) - 0.15, 2))
                        slice_start = (idx - 1) * act_step_sec
                        slice_dur = max(6.0, aligned_frames / 24.0 + 1.5)
                        local_slice = job_dir / "input" / f"bgm_act_{idx:02d}.wav"
                        _jm_fn('slice_audio_wav', slice_audio_wav)(bgm_wav, local_slice, slice_start, slice_dur)
                        r_audio = f"content/h3_jobs/{job_id}/bgm_act_{idx:02d}.wav"
                        uploads.append((local_slice, r_audio))

                    multi_ref_mode = str(job.get("multi_ref_mode") or "").strip().lower()
                    if used_custom_act_start and idx >= 2:
                        act_seam_mode = "continuous" if multi_ref_mode == "chain" else "hard_cut"
                    elif is_director_cut and idx >= 2:
                        act_seam_mode = "hard_cut"
                    else:
                        act_seam_mode = "continuous"
                    mode_tag = (
                        (
                            "FL2VA 多图串联连拍"
                            if multi_ref_mode == "chain"
                            else ("FL2VA 多图成对切镜" if multi_ref_mode == "pairs" else "FL2VA 分段锚点切镜")
                        )
                        if used_custom_act_start
                        else (
                            "FL2VA 首尾分镜连拍"
                            if is_storyboard_fl2va
                            else (
                                "FL2VA 桥接二创"
                                if is_remix_bridge
                                else (
                                    "导演正反打切机位"
                                    if (is_director_cut and idx >= 2)
                                    else (
                                        "FL2VA 首帧启动"
                                        if idx == 1
                                        else (
                                            "尾帧衔接（Free 单模型 FL2VA）"
                                            if str(job.get("mode") or "free").strip().lower() == "free"
                                            else "尾帧衔接 + 角色锁脸"
                                        )
                                    )
                                )
                            )
                        )
                    )
                    with self._lock:
                        j = self._jobs[job_id]
                        j["acts"][idx - 1]["status"] = "running"
                        j["acts"][idx - 1]["seam_mode"] = act_seam_mode
                        j["status_text"] = f"正在拍摄第 {idx}/{num_acts} 幕（{mode_tag}）..."
                        self._save_job_locked(j)

                    prompts_list = list(job.get("acts_prompt") or ["自然流畅地完成表演动作"])
                    action_text_resolved, m_act, s_act, s_tot = _build_micro_act_action(
                        prompts_list,
                        idx,
                        num_acts,
                        director_cut=(is_director_cut or used_custom_act_start),
                    )
                    act_envs_list = list(job.get("act_envs") or [])
                    env_idx = (m_act - 1) if (m_act >= 1 and m_act - 1 < len(act_envs_list)) else (idx - 1)
                    act_env_val = str(act_envs_list[env_idx] or "").strip() if 0 <= env_idx < len(act_envs_list) else ""
                    spec = {
                        "scene_lock": job["scene_lock"],
                        "act_env": act_env_val,
                        "action_text": action_text_resolved,
                        "preset_key": preset_key,
                        "target_preset_key": preset_key,
                        "target_gpu": str(job.get("gpu") or "T4"),
                        "is_audition": False,
                        "compute_mode": str(job.get("mode") or "free"),
                        "num_frames": frames_per_act,
                        "seed": int(job["seed"]) + idx * (17 if s_tot > 1 else 1),
                        "soundscape": job["soundscape"],
                        "image_start": f"/{r_start}",
                        "image_end": f"/{r_end}" if r_end else "",
                        "image_refs": image_refs_remote,
                        "audio_guide": f"/{r_audio}" if r_audio else "",
                        "drive_check_updates": bool(job.get("drive_check_updates", True)),
                    }
                    _attach_optional_inference_opts(spec, job)
                    span_lo = round(25.0 + 70.0 * ((idx - 1) / num_acts), 1)
                    span_hi = round(25.0 + 70.0 * (idx / num_acts), 1)
                    act_goal_mode = bool(job.get("goal_mode"))
                    act_attempt = 0
                    while True:
                        act_attempt += 1
                        try:
                            acct, _ = self._run_remote_single_clip(
                                job_id=job_id,
                                step_tag=f"act_{idx:02d}",
                                spec=spec,
                                local_out_mp4=act_mp4,
                                uploads=uploads,
                                cancel_ev=cancel_ev,
                                progress_span=(span_lo, span_hi),
                            )
                            break
                        except (InterruptedError, FreePoolCooldownPauseError):
                            raise
                        except Exception as act_exc:
                            msg_a = str(act_exc)
                            is_fatal_stop = _is_non_retryable_remote_error(msg_a) or "确定性错误" in msg_a
                            if (not act_goal_mode) or is_fatal_stop or act_attempt >= 8:
                                raise
                            with contextlib.suppress(OSError):
                                if act_mp4.is_file():
                                    act_mp4.unlink()
                            with self._lock:
                                j_g = self._jobs.get(job_id)
                                if j_g:
                                    gs = j_g.setdefault("goal_stats", {})
                                    gs["recoveries"] = int(gs.get("recoveries") or 0) + 1
                                    gs["last_interrupt_reason"] = msg_a[:120]
                                    self._save_job_locked(j_g)
                            self._log(
                                job_id,
                                f"🔄 [挂机自愈] 第 {idx}/{num_acts} 幕中断（{msg_a[:100]}），已清理残片并自动重试（第 {act_attempt + 1} 次）...",
                            )
                            retry_wait = self.goal_retry_delays_sec[min(act_attempt - 1, len(self.goal_retry_delays_sec) - 1)]
                            if cancel_ev.wait(retry_wait):
                                raise InterruptedError("任务已取消")
                    act_info = _jm_fn('probe_media', probe_media)(act_mp4)
                    act_freeze = _jm_fn('detect_freeze_segments', detect_freeze_segments)(act_mp4, min_duration_sec=2.5)
                    if job.get("drive_cache"):
                        self._sync_local_file_to_drive(
                            job_id=job_id,
                            filename=f"act_{idx:02d}.mp4",
                            local_path=act_mp4,
                            cache_account=str(job.get("drive_cache_account") or "auto"),
                            fallback_accounts=[str(job.get("drive_cache_resolved_account") or "")],
                        )
                    prev_dir = job_dir / "acts_previews" / f"act_prev_{idx:02d}"
                    prev_frames = _jm_fn('extract_preview_frames', extract_preview_frames)(act_mp4, prev_dir, count=4)
                    act_files.append(act_mp4)
                    act_cut_ends.append(None)
                    seam_modes.append(act_seam_mode)
                    freeze_tag = (
                        f" · ⚠️ 静止 {act_freeze.get('max_freeze_sec', 0.0):.1f}s"
                        if act_freeze.get("has_long_freeze")
                        else " · ✅ 动态流畅"
                    )
                    with self._lock:
                        j = self._jobs[job_id]
                        j["acts"][idx - 1].update({
                            "status": "done",
                            "account": acct,
                            "mp4_path": str(act_mp4),
                            "duration_sec": act_info.get("duration", 0.0),
                            "freeze_report": act_freeze,
                            "message": f"已完成（{acct} · {act_info.get('duration', 0.0):.1f}s{freeze_tag}）",
                            "previews": [
                                f"/api/jobs/{job_id}/files/act_prev_{idx:02d}/{f['filename']}"
                                for f in prev_frames
                            ],
                        })
                        j["progress_pct"] = round(25.0 + 70.0 * (idx / num_acts), 1)
                        self._save_job_locked(j)
                    self._sync_job_manifest_to_drive(job_id)
                    if act_freeze.get("has_long_freeze"):
                        self._log(
                            job_id,
                            f"⚠️ 第 {idx}/{num_acts} 幕动态质检预警：检测到最长 {act_freeze.get('max_freeze_sec', 0.0):.1f}s 静止段（共 {act_freeze.get('freeze_count', 0)} 处），建议检查提示词是否含静止词或切至 fast_cut + balanced。",
                        )
                    else:
                        self._log(job_id, f"✅ 第 {idx}/{num_acts} 幕完成（{acct} · {act_info.get('duration', 0):.1f}s · 动态质检通过）。")

            final_name = f"{job['title']}_{target_sec}s_final.mp4"
            final_mp4 = job_dir / "output" / final_name
            self._log(job_id, "🧩 正在无缝去重拼接全片（精准尾帧衔接 + 音频平滑交叉淡化）并封装 faststart...")
            _jm_fn('merge_acts_seamless', merge_acts_seamless)(
                act_files,
                final_mp4,
                target_seconds=target_sec,
                full_bgm_wav=bgm_wav,
                act_cut_ends=act_cut_ends,
                seam_modes=seam_modes,
            )
            final_info = _jm_fn('probe_media', probe_media)(final_mp4)
            final_freeze = _jm_fn('detect_freeze_segments', detect_freeze_segments)(final_mp4, min_duration_sec=2.5)

            warm_lease_obj: Optional[Dict[str, Any]] = None
            if (
                job["mode"] == "pro"
                and (not bool(job.get("goal_mode")))
                and (not cancel_ev.is_set())
                and (not self._shutting_down)
                and self.pro_post_idle_stop_sec > 0.0
            ):
                with self._lock:
                    j_cur = self._jobs.get(job_id) or {}
                    cur_rt = j_cur.get("active_runtime") if isinstance(j_cur.get("active_runtime"), dict) else None
                    touched = list(j_cur.get("touched_pro_sessions") or [])
                keep_acct = str((cur_rt or {}).get("account") or "")
                keep_sess = str((cur_rt or {}).get("session_name") or "")
                if (not keep_acct or not keep_sess) and touched:
                    keep_acct = str(touched[-1].get("account") or "")
                    keep_sess = str(touched[-1].get("session_name") or "")
                if keep_acct and keep_sess:
                    for pair in touched:
                        p_a, p_s = str(pair.get("account") or ""), str(pair.get("session_name") or "")
                        if p_a and p_s and (p_a, p_s) != (keep_acct, keep_sess):
                            with contextlib.suppress(Exception):
                                self.adapter.stop_runtime(account=p_a, session_name=p_s, stop_all_for_account=False)
                    keep_warm_lease = True
                    warm_lease_obj = {
                        "active": True,
                        "account": keep_acct,
                        "session_name": keep_sess,
                        "gpu": str(job.get("gpu") or "L4"),
                        "high_mem": bool(job.get("high_mem", False)),
                        "expires_at": round(time.time() + self.pro_post_idle_stop_sec, 1),
                        "remaining_sec": int(round(self.pro_post_idle_stop_sec)),
                    }
            if job["mode"] == "pro" and not keep_warm_lease:
                self._stop_all_pro_sessions_for_job(job_id)
            elif job["mode"] == "free":
                # Comply with Google Colab TOS/FAQ: release idle Free GPU immediately upon completion.
                with self._lock:
                    cur_rt = (self._jobs.get(job_id) or {}).get("active_runtime")
                if isinstance(cur_rt, dict) and cur_rt.get("account") and cur_rt.get("session_name"):
                    f_acct = str(cur_rt["account"])
                    f_sess = str(cur_rt["session_name"])
                    try:
                        self.adapter.stop_runtime(
                            account=f_acct,
                            session_name=f_sess,
                            stop_all_for_account=False,
                        )
                        self._log(job_id, f"🧹 已自动释放免费 T4 实例（{f_acct} / {f_sess}），节约账号每日配额。")
                    except Exception as rel_exc:
                        self._log(job_id, f"⚠️ 自动释放免费 T4 实例失败（{rel_exc}），可点击按钮手动释放。")
                    with self._lock:
                        if job_id in self._jobs:
                            self._jobs[job_id]["active_runtime"] = None

            with self._lock:
                j = self._jobs[job_id]
                j["state"] = "completed"
                j["progress_pct"] = 100.0
                j["status_text"] = f"🎉 完成！{final_info.get('duration', target_sec):.2f}s 成片已保存"
                j["final_output"] = {
                    "filename": final_name,
                    "path": str(final_mp4),
                    "url": f"/api/jobs/{job_id}/files/output/{final_name}",
                    "duration_sec": final_info.get("duration", 0.0),
                    "bytes": final_mp4.stat().st_size if final_mp4.is_file() else 0,
                    "freeze_report": final_freeze,
                }
                if warm_lease_obj is not None:
                    j["warm_lease"] = warm_lease_obj
                    j["active_runtime"] = {
                        "account": warm_lease_obj["account"],
                        "session_name": warm_lease_obj["session_name"],
                        "mode": "pro",
                    }
                    j["touched_pro_sessions"] = [
                        {"account": warm_lease_obj["account"], "session_name": warm_lease_obj["session_name"]}
                    ]
                self._save_job_locked(j)
            self._log(job_id, f"🎉 完整成品已保存至：{final_mp4}")
            if keep_warm_lease and warm_lease_obj is not None:
                self._log(
                    job_id,
                    f"🔥 Pro 热机宽限期已开启（{int(round(self.pro_post_idle_stop_sec))}s · {warm_lease_obj['account']} / {warm_lease_obj['gpu']}），可直接复拍下一条或点击立即释放止损。",
                )
                self._start_pro_warm_lease_watcher(job_id)
        except FreePoolCooldownPauseError as cd_exc:
            keep_warm_lease = False
            self._log(job_id, f"⏸️ {cd_exc}")
            with self._lock:
                j = self._jobs.get(job_id)
                if j:
                    j["state"] = "paused"
                    j["error"] = ""
                    j["active_runtime"] = None
                    j["status_text"] = f"⏸️ {cd_exc}"
                    self._save_job_locked(j)
        except InterruptedError:
            keep_warm_lease = False
            self._log(job_id, "🛑 连拍任务已取消。")
        except Exception as exc:
            keep_warm_lease = False
            self._log(job_id, f"❌ 连拍中断：{exc}")
            with self._lock:
                j = self._jobs.get(job_id)
                if j:
                    j["state"] = "failed"
                    j["error"] = str(exc)
                    j["active_runtime"] = None
                    j["status_text"] = f"中断：{exc}（已拍完分幕已保留，点击恢复可断点续拍）"
                    self._save_job_locked(j)
        finally:
            if job["mode"] == "pro" and not keep_warm_lease:
                self._stop_all_pro_sessions_for_job(job_id)
