"""Local FFmpeg / FFprobe helpers for Windows/POSIX audio slicing, frame extraction, and seamless merging."""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0


def _safe_decode(raw: bytes) -> str:
    if not raw:
        return ""
    for enc in ("utf-8-sig", "utf-8", "gbk"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def find_ffmpeg_binaries(custom_bin_dir: str = "") -> Dict[str, Any]:
    """Locate ffmpeg and ffprobe safely without assuming PATH contains Winget binaries."""
    candidates: List[Path] = []
    if custom_bin_dir:
        candidates.append(Path(custom_bin_dir))

    which_ff = shutil.which("ffmpeg")
    if which_ff:
        candidates.append(Path(which_ff).resolve().parent)

    if os.name == "nt":
        local_app = os.environ.get("LOCALAPPDATA", "")
        if local_app:
            winget_root = Path(local_app) / "Microsoft" / "WinGet" / "Packages"
            if winget_root.is_dir():
                for pkg_dir in sorted(winget_root.glob("Gyan.FFmpeg*"), reverse=True):
                    for exe in sorted(pkg_dir.rglob("ffmpeg.exe"), reverse=True):
                        candidates.append(exe.parent)
                        break
        for common in (Path(r"C:\ffmpeg\bin"), Path(r"C:\Program Files\ffmpeg\bin")):
            candidates.append(common)

    ffmpeg_exe = ""
    ffprobe_exe = ""
    seen = set()
    for folder in candidates:
        resolved = folder.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        ff = resolved / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
        fp = resolved / ("ffprobe.exe" if os.name == "nt" else "ffprobe")
        if ff.is_file() and fp.is_file():
            ffmpeg_exe = str(ff)
            ffprobe_exe = str(fp)
            break

    return {
        "ok": bool(ffmpeg_exe and ffprobe_exe),
        "ffmpeg": ffmpeg_exe,
        "ffprobe": ffprobe_exe,
    }


def _require_bins(ffmpeg_bin: str = "", ffprobe_bin: str = "") -> Tuple[str, str]:
    if ffmpeg_bin and ffprobe_bin:
        return ffmpeg_bin, ffprobe_bin
    info = find_ffmpeg_binaries()
    if not info["ok"]:
        raise FileNotFoundError(
            "未检测到 ffmpeg / ffprobe。请运行 winget install Gyan.FFmpeg 或运行 install.ps1。"
        )
    return info["ffmpeg"], info["ffprobe"]


def _run_media_cmd(cmd: List[str], timeout_sec: float = 180.0) -> str:
    proc = subprocess.run(
        cmd,
        capture_output=True,
        timeout=timeout_sec,
        creationflags=CREATE_NO_WINDOW,
    )
    if proc.returncode != 0:
        err = _safe_decode(proc.stderr or proc.stdout).strip()
        raise RuntimeError(f"媒体处理失败 ({Path(cmd[0]).name}, rc={proc.returncode}): {err[-600:]}")
    return _safe_decode(proc.stdout)


def _parse_frame_rate(raw: Any) -> float:
    """Parse ffprobe frame rate strings such as '30000/1001', '24/1', or '30.0'. Returns 0.0 on invalid input."""
    if raw is None:
        return 0.0
    if isinstance(raw, (int, float)):
        val = float(raw)
        return round(val, 4) if (math.isfinite(val) and 0.0 < val <= 240.0) else 0.0
    s = str(raw).strip()
    if not s:
        return 0.0
    try:
        if "/" in s:
            num_s, den_s = s.split("/", 1)
            num = float(num_s.strip())
            den = float(den_s.strip())
            if den == 0.0:
                return 0.0
            val = num / den
        else:
            val = float(s)
        if not math.isfinite(val) or val <= 0.0 or val > 240.0:
            return 0.0
        return round(val, 4)
    except (ValueError, TypeError, ZeroDivisionError):
        return 0.0


def probe_media(media_path: Path, ffprobe_bin: str = "") -> Dict[str, Any]:
    src = Path(media_path).resolve()
    if not src.is_file() or src.stat().st_size < 256:
        return {"ok": False, "duration": 0.0, "width": 0, "height": 0, "has_audio": False, "frames": 0, "fps": 0.0}
    try:
        _, fp = _require_bins(ffprobe_bin=ffprobe_bin)
        out = _run_media_cmd(
            [
                fp, "-v", "error",
                "-show_entries", "format=duration:stream=codec_type,width,height,r_frame_rate,avg_frame_rate,nb_read_frames",
                "-count_frames",
                "-of", "json",
                str(src),
            ],
            timeout_sec=30.0,
        )
        data = json.loads(out)
        fmt = data.get("format") if isinstance(data.get("format"), dict) else {}
        dur = float(fmt.get("duration") or 0.0)
        width = 0
        height = 0
        frames = 0
        fps = 0.0
        has_audio = False
        for s in data.get("streams") or []:
            if not isinstance(s, dict):
                continue
            if s.get("codec_type") == "video":
                width = int(s.get("width") or 0)
                height = int(s.get("height") or 0)
                if s.get("nb_read_frames"):
                    frames = int(s["nb_read_frames"])
                fps = _parse_frame_rate(s.get("r_frame_rate")) or _parse_frame_rate(s.get("avg_frame_rate"))
            elif s.get("codec_type") == "audio":
                has_audio = True
        return {
            "ok": dur > 0.0,
            "duration": dur,
            "width": width,
            "height": height,
            "has_audio": has_audio,
            "frames": frames,
            "fps": fps,
        }
    except Exception:
        return {"ok": False, "duration": 0.0, "width": 0, "height": 0, "has_audio": False, "frames": 0, "fps": 0.0}


def extract_last_frame(mp4_path: Path, out_png: Path, *, ffmpeg_bin: str = "", ffprobe_bin: str = "") -> Path:
    ff, fp = _require_bins(ffmpeg_bin, ffprobe_bin)
    src = Path(mp4_path).resolve()
    dst = Path(out_png).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    cnt_out = _run_media_cmd(
        [
            fp, "-v", "error", "-count_frames",
            "-select_streams", "v:0",
            "-show_entries", "stream=nb_read_frames",
            "-of", "default=nokey=1:noprint_wrappers=1",
            str(src),
        ],
        timeout_sec=30.0,
    ).strip()
    idx = max(0, int(cnt_out) - 1)
    tmp = dst.with_name(f".{dst.stem}.{uuid.uuid4().hex[:6]}.tmp.png")
    try:
        _run_media_cmd(
            [ff, "-y", "-i", str(src), "-vf", f"select=eq(n\\,{idx})", "-vframes", "1", str(tmp)],
            timeout_sec=45.0,
        )
        os.replace(tmp, dst)
    finally:
        with contextlib.suppress(OSError):
            if tmp.exists():
                tmp.unlink()
    return dst


def score_frame_quality(png_path: Path) -> Dict[str, float]:
    """Compute lightweight sharpness (Laplacian edge variance) and exposure score without heavy deps."""
    p = Path(png_path)
    if not p.is_file():
        return {"score": 0.0, "sharpness": 0.0, "brightness": 0.0}
    try:
        from PIL import Image, ImageFilter, ImageStat

        with Image.open(p) as im:
            gray = im.convert("L")
            if max(gray.size) > 480:
                gray.thumbnail((480, 480))
            stat_lum = ImageStat.Stat(gray)
            mean_lum = float(stat_lum.mean[0]) if stat_lum.mean else 128.0
            edges = gray.filter(ImageFilter.Kernel((3, 3), [0, 1, 0, 1, -4, 1, 0, 1, 0], scale=1, offset=128))
            stat_edge = ImageStat.Stat(edges)
            sharpness = float(stat_edge.var[0]) if stat_edge.var else 0.0
            # Penalize near-black or overexposed blown-out frames
            if mean_lum < 18.0 or mean_lum > 242.0:
                exposure_factor = 0.25
            elif mean_lum < 32.0 or mean_lum > 225.0:
                exposure_factor = 0.7
            else:
                exposure_factor = 1.0
            score = sharpness * exposure_factor
            return {
                "score": round(score, 2),
                "sharpness": round(sharpness, 2),
                "brightness": round(mean_lum, 1),
            }
    except Exception:
        sz = float(p.stat().st_size) if p.is_file() else 0.0
        return {"score": sz, "sharpness": sz, "brightness": 128.0}


def select_best_anchor_frame(frame_paths: List[Path]) -> Tuple[int, Path, float]:
    """Pick the sharpest, best-exposed frame (1-based index) from candidate audition frames."""
    if not frame_paths:
        raise ValueError("没有可供评分的候选帧。")
    best_idx = 1
    best_path = frame_paths[0]
    best_score = -1.0
    for idx, fp in enumerate(frame_paths, start=1):
        q = score_frame_quality(fp)
        sc = float(q.get("score") or 0.0)
        if sc > best_score:
            best_score = sc
            best_idx = idx
            best_path = fp
    return best_idx, best_path, round(max(0.0, best_score), 2)


_FREEZE_START_RE = re.compile(r"freeze_start:\s*([0-9]+(?:\.[0-9]+)?)")
_FREEZE_END_RE = re.compile(r"freeze_end:\s*([0-9]+(?:\.[0-9]+)?)")
_FREEZE_DUR_RE = re.compile(r"freeze_duration:\s*([0-9]+(?:\.[0-9]+)?)")


def parse_freezedetect_stderr(stderr_text: str, total_duration: float = 0.0, min_duration_sec: float = 2.0) -> Dict[str, Any]:
    """Parse FFmpeg freezedetect stderr lines into structured freeze segments."""
    segments: List[Dict[str, float]] = []
    cur_start: Optional[float] = None
    for line in (stderr_text or "").splitlines():
        m_start = _FREEZE_START_RE.search(line)
        if m_start:
            cur_start = float(m_start.group(1))
            continue
        m_end = _FREEZE_END_RE.search(line)
        if m_end and cur_start is not None:
            end_val = float(m_end.group(1))
            dur_val = max(0.0, round(end_val - cur_start, 3))
            segments.append({"start": round(cur_start, 3), "end": round(end_val, 3), "duration": dur_val})
            cur_start = None
            continue
        m_dur = _FREEZE_DUR_RE.search(line)
        if m_dur and segments:
            segments[-1]["duration"] = round(float(m_dur.group(1)), 3)

    if cur_start is not None and total_duration > cur_start:
        dur_tail = round(max(0.0, total_duration - cur_start), 3)
        if dur_tail >= max(0.2, min_duration_sec * 0.5):
            segments.append({"start": round(cur_start, 3), "end": round(total_duration, 3), "duration": dur_tail})

    max_freeze = max((s["duration"] for s in segments), default=0.0)
    total_freeze = round(sum(s["duration"] for s in segments), 3)
    return {
        "ok": True,
        "segments": segments,
        "freeze_count": len(segments),
        "max_freeze_sec": round(max_freeze, 3),
        "total_freeze_sec": total_freeze,
        "has_long_freeze": bool(max_freeze >= float(min_duration_sec)),
    }


def detect_freeze_segments(
    mp4_path: Path,
    *,
    noise: float = 0.055,
    min_duration_sec: float = 2.0,
    ffmpeg_bin: str = "",
    ffprobe_bin: str = "",
) -> Dict[str, Any]:
    """Run lightweight FFmpeg freezedetect to flag PPT-like static segments in a video."""
    src = Path(mp4_path).resolve()
    if not src.is_file() or src.stat().st_size < 256:
        return {
            "ok": False,
            "segments": [],
            "freeze_count": 0,
            "max_freeze_sec": 0.0,
            "total_freeze_sec": 0.0,
            "has_long_freeze": False,
        }
    try:
        ff, fp = _require_bins(ffmpeg_bin, ffprobe_bin)
        info = probe_media(src, ffprobe_bin=fp)
        dur = float(info.get("duration") or 0.0)
        proc = subprocess.run(
            [
                ff,
                "-hide_banner",
                "-i",
                str(src),
                "-vf",
                f"freezedetect=n={noise}:d={max(0.5, float(min_duration_sec))}",
                "-map",
                "0:v:0",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            timeout=60.0,
            creationflags=CREATE_NO_WINDOW,
        )
        stderr_txt = _safe_decode(proc.stderr)
        return parse_freezedetect_stderr(stderr_txt, total_duration=dur, min_duration_sec=min_duration_sec)
    except Exception:
        return {
            "ok": False,
            "segments": [],
            "freeze_count": 0,
            "max_freeze_sec": 0.0,
            "total_freeze_sec": 0.0,
            "has_long_freeze": False,
        }


def extract_best_tail_frame(
    mp4_path: Path,
    out_png: Path,
    *,
    window_frames: int = 8,
    avoid_frozen_tail: bool = True,
    ffmpeg_bin: str = "",
    ffprobe_bin: str = "",
) -> Tuple[Path, Optional[float]]:
    """Select the sharpest frame in the last N frames to avoid blurry/blink or frozen-tail handoff, returning (png_path, cut_end_sec)."""
    ff, fp = _require_bins(ffmpeg_bin, ffprobe_bin)
    src = Path(mp4_path).resolve()
    dst = Path(out_png).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    info = probe_media(src, ffprobe_bin=fp)
    dur = float(info.get("duration") or 0.0)
    fps = float(info.get("fps") or 24.0)
    if fps <= 1.0 or fps > 120.0:
        fps = 24.0

    cnt_out = _run_media_cmd(
        [
            fp, "-v", "error", "-count_frames",
            "-select_streams", "v:0",
            "-show_entries", "stream=nb_read_frames",
            "-of", "default=nokey=1:noprint_wrappers=1",
            str(src),
        ],
        timeout_sec=30.0,
    ).strip()
    total_frames = max(1, int(cnt_out)) if cnt_out.isdigit() else max(1, int(round(dur * fps)))
    win = max(1, min(int(window_frames), total_frames))
    if win <= 1:
        extract_last_frame(src, dst, ffmpeg_bin=ff, ffprobe_bin=fp)
        return dst, None

    end_idx = total_frames - 1
    if avoid_frozen_tail and dur >= 3.0:
        f_rep = detect_freeze_segments(src, min_duration_sec=1.6, ffmpeg_bin=ff, ffprobe_bin=fp)
        segs = f_rep.get("segments") or []
        if segs:
            last_seg = segs[-1]
            # If the clip ends in a static freeze (>=1.6s), pull handoff back before the freeze starts
            if float(last_seg.get("end", 0.0)) >= dur - 0.45 and float(last_seg.get("start", 0.0)) >= 1.0:
                pre_freeze_idx = int(max(1, round((float(last_seg["start"]) - 0.12) * fps)))
                if pre_freeze_idx < end_idx:
                    end_idx = pre_freeze_idx
    start_idx = max(0, end_idx - win + 1)
    tmp_dir = dst.parent / f".tail_scan_{uuid.uuid4().hex[:6]}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        _run_media_cmd(
            [
                ff, "-y", "-i", str(src),
                "-vf", f"select=between(n\\,{start_idx}\\,{end_idx})",
                "-fps_mode", "passthrough",
                str(tmp_dir / "f_%03d.png"),
            ],
            timeout_sec=45.0,
        )
        extracted = sorted(tmp_dir.glob("f_*.png"))
        if not extracted:
            extract_last_frame(src, dst, ffmpeg_bin=ff, ffprobe_bin=fp)
            return dst, None
        best_rel_idx = len(extracted) - 1
        best_weighted = -1.0
        for rel_i, cand in enumerate(extracted):
            q = score_frame_quality(cand)
            # Slight recency preference (0.90..1.00) so ties favor the latest frame
            recency = 0.90 + 0.10 * (rel_i / max(1, len(extracted) - 1))
            weighted = float(q.get("score") or 0.0) * recency
            if weighted > best_weighted:
                best_weighted = weighted
                best_rel_idx = rel_i
        chosen = extracted[best_rel_idx]
        tmp_out = dst.with_name(f".{dst.stem}.{uuid.uuid4().hex[:6]}.tmp.png")
        try:
            tmp_out.write_bytes(chosen.read_bytes())
            os.replace(tmp_out, dst)
        finally:
            with contextlib.suppress(OSError):
                if tmp_out.exists():
                    tmp_out.unlink()
        chosen_abs_idx = start_idx + best_rel_idx
        if chosen_abs_idx >= (total_frames - 1):
            return dst, None
        cut_end_sec = round(max(0.2, (chosen_abs_idx + 1) / fps), 3)
        return dst, cut_end_sec
    except Exception:
        extract_last_frame(src, dst, ffmpeg_bin=ff, ffprobe_bin=fp)
        return dst, None
    finally:
        for f in tmp_dir.glob("*"):
            with contextlib.suppress(OSError):
                f.unlink()
        with contextlib.suppress(OSError):
            tmp_dir.rmdir()


def extract_mid_reference_frame(mp4_path: Path, out_png: Path, *, ffmpeg_bin: str = "", ffprobe_bin: str = "") -> Optional[Path]:
    """Extract a sharp mid-clip frame (~55%) as secondary Ref2VA continuity reference."""
    ff, fp = _require_bins(ffmpeg_bin, ffprobe_bin)
    src = Path(mp4_path).resolve()
    dst = Path(out_png).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    info = probe_media(src, ffprobe_bin=fp)
    dur = float(info.get("duration") or 0.0)
    if dur <= 0.5:
        return None
    ts = round(max(0.2, dur * 0.55), 2)
    tmp = dst.with_name(f".{dst.stem}.{uuid.uuid4().hex[:6]}.tmp.png")
    try:
        _run_media_cmd(
            [ff, "-y", "-ss", str(ts), "-i", str(src), "-frames:v", "1", str(tmp)],
            timeout_sec=30.0,
        )
        if tmp.is_file() and tmp.stat().st_size > 100:
            os.replace(tmp, dst)
            return dst
        return None
    finally:
        with contextlib.suppress(OSError):
            if tmp.exists():
                tmp.unlink()


def extract_preview_frames(
    mp4_path: Path,
    out_dir: Path,
    count: int = 4,
    *,
    ffmpeg_bin: str = "",
    ffprobe_bin: str = "",
) -> List[Dict[str, Any]]:
    ff, fp = _require_bins(ffmpeg_bin, ffprobe_bin)
    src = Path(mp4_path).resolve()
    target_dir = Path(out_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    for old in target_dir.glob("cand_*.png"):
        with contextlib.suppress(OSError):
            old.unlink()

    info = probe_media(src, ffprobe_bin=fp)
    dur = max(1.0, float(info.get("duration") or 1.0))
    ratios = [0.15, 0.40, 0.65, 0.88] if count == 4 else [(i + 0.5) / max(1, count) for i in range(count)]
    results: List[Dict[str, Any]] = []
    for idx, r in enumerate(ratios[:count], 1):
        ts = round(min(dur - 0.08, max(0.05, dur * r)), 2)
        png = target_dir / f"cand_{idx}.png"
        tmp = png.with_name(f".cand_{idx}.{uuid.uuid4().hex[:6]}.tmp.png")
        try:
            _run_media_cmd(
                [ff, "-y", "-ss", str(ts), "-i", str(src), "-frames:v", "1", str(tmp)],
                timeout_sec=30.0,
            )
            os.replace(tmp, png)
        finally:
            with contextlib.suppress(OSError):
                if tmp.exists():
                    tmp.unlink()
        results.append({"index": idx, "filename": png.name, "path": str(png), "timestamp": ts})
    return results


def extract_bridge_keyframes(
    video_path: Path,
    out_dir: Path,
    count: int = 3,
    *,
    ffmpeg_bin: str = "",
    ffprobe_bin: str = "",
) -> Dict[str, Any]:
    """Extract N (default 3) representative bridge keyframes (10%, 50%, 90%) + duration for Remix mode."""
    ff, fp = _require_bins(ffmpeg_bin, ffprobe_bin)
    src = Path(video_path).resolve()
    target_dir = Path(out_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    for old in target_dir.glob("bridge_kf_*.png"):
        with contextlib.suppress(OSError):
            old.unlink()

    info = probe_media(src, ffprobe_bin=fp)
    dur = max(0.5, float(info.get("duration") or 0.5))
    n = max(2, int(count or 3))
    if n == 3:
        ratios = [0.10, 0.50, 0.90]
    else:
        ratios = [0.10 + (0.80 * i) / (n - 1) for i in range(n)]

    frames: List[Dict[str, Any]] = []
    for idx, r in enumerate(ratios, 1):
        ts = round(min(max(0.05, dur - 0.08), max(0.05, dur * r)), 2)
        png = target_dir / f"bridge_kf_{idx}.png"
        tmp = png.with_name(f".bridge_kf_{idx}.{uuid.uuid4().hex[:6]}.tmp.png")
        try:
            _run_media_cmd(
                [ff, "-y", "-ss", str(ts), "-i", str(src), "-frames:v", "1", str(tmp)],
                timeout_sec=30.0,
            )
            os.replace(tmp, png)
        finally:
            with contextlib.suppress(OSError):
                if tmp.exists():
                    tmp.unlink()
        frames.append({"index": idx, "filename": png.name, "path": str(png), "timestamp": ts})

    return {
        "duration_sec": round(dur, 3),
        "width": int(info.get("width") or 0),
        "height": int(info.get("height") or 0),
        "count": len(frames),
        "frames": frames,
    }


def convert_audio_to_wav32k(src_audio: Path, dst_wav: Path, *, ffmpeg_bin: str = "") -> Path:
    ff, _ = _require_bins(ffmpeg_bin=ffmpeg_bin)
    src = Path(src_audio).resolve()
    dst = Path(dst_wav).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.stem}.{uuid.uuid4().hex[:6]}.tmp.wav")
    try:
        _run_media_cmd(
            [ff, "-y", "-i", str(src), "-ac", "2", "-ar", "32000", "-c:a", "pcm_s16le", str(tmp)],
            timeout_sec=60.0,
        )
        os.replace(tmp, dst)
    finally:
        with contextlib.suppress(OSError):
            if tmp.exists():
                tmp.unlink()
    return dst


def slice_audio_wav(
    src_wav: Path,
    dst_wav: Path,
    start_sec: float,
    duration_sec: float,
    *,
    ffmpeg_bin: str = "",
    ffprobe_bin: str = "",
) -> Path:
    ff, fp = _require_bins(ffmpeg_bin=ffmpeg_bin, ffprobe_bin=ffprobe_bin)
    src = Path(src_wav).resolve()
    dst = Path(dst_wav).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    eff_start = max(0.0, float(start_sec))
    info = probe_media(src, ffprobe_bin=fp)
    dur = float(info.get("duration") or 0.0)
    if dur > 0.0 and eff_start >= dur:
        eff_start = eff_start % dur
    tmp = dst.with_name(f".{dst.stem}.{uuid.uuid4().hex[:6]}.tmp.wav")
    try:
        _run_media_cmd(
            [
                ff, "-y", "-stream_loop", "-1",
                "-ss", f"{eff_start:.3f}",
                "-i", str(src),
                "-t", f"{max(2.0, float(duration_sec)):.3f}",
                "-ac", "2", "-ar", "32000", "-c:a", "pcm_s16le",
                str(tmp),
            ],
            timeout_sec=60.0,
        )
        os.replace(tmp, dst)
    finally:
        with contextlib.suppress(OSError):
            if tmp.exists():
                tmp.unlink()
    return dst


_SEAM_GRAY_W = 64
_SEAM_GRAY_H = 64
_SEAM_GRAY_BYTES = _SEAM_GRAY_W * _SEAM_GRAY_H


def _compute_gray_mad(frame_a: bytes, frame_b: bytes) -> float:
    """Compute grayscale Mean Absolute Difference (0..255) between two equal-sized raw gray frames."""
    n = min(len(frame_a), len(frame_b))
    if n <= 0:
        return 255.0
    return sum(abs(a - b) for a, b in zip(frame_a[:n], frame_b[:n])) / float(n)


def detect_duplicate_leading_frames(
    prev_mp4: Path,
    next_mp4: Path,
    *,
    prev_cut_end: Optional[float] = None,
    prev_fps: float = 24.0,
    max_frames: int = 4,
    mad_threshold: float = 1.0,
    similar_first_threshold: float = 3.5,
    ffmpeg_bin: str = "",
) -> Tuple[int, List[float]]:
    """Detect 0..max_frames consecutive leading frames in next_mp4 duplicating prev_mp4's tail frame via grayscale MAD."""
    limit = max(1, min(4, int(max_frames or 4)))
    prev_src = Path(prev_mp4).resolve()
    next_src = Path(next_mp4).resolve()
    if not prev_src.is_file() or not next_src.is_file():
        return 1, []
    try:
        ff = ffmpeg_bin or _require_bins()[0]
        fps_safe = prev_fps if (1.0 < float(prev_fps or 0.0) <= 120.0) else 24.0
        scale_vf = f"scale={_SEAM_GRAY_W}:{_SEAM_GRAY_H},format=gray"

        if prev_cut_end is not None and float(prev_cut_end) > 0.25:
            prev_ts = max(0.0, float(prev_cut_end) - (1.0 / fps_safe))
            cmd_prev = [
                ff, "-v", "error", "-ss", f"{prev_ts:.4f}", "-i", str(prev_src),
                "-vf", scale_vf, "-frames:v", "1", "-f", "rawvideo", "-",
            ]
        else:
            cmd_prev = [
                ff, "-v", "error", "-sseof", "-0.25", "-i", str(prev_src),
                "-vf", scale_vf, "-f", "rawvideo", "-",
            ]
        p_prev = subprocess.run(cmd_prev, capture_output=True, timeout=20.0, creationflags=CREATE_NO_WINDOW)
        if p_prev.returncode != 0 or len(p_prev.stdout) < _SEAM_GRAY_BYTES:
            return 1, []
        prev_tail = p_prev.stdout[-_SEAM_GRAY_BYTES:]

        cmd_next = [
            ff, "-v", "error", "-i", str(next_src),
            "-vf", scale_vf, "-frames:v", str(limit), "-f", "rawvideo", "-",
        ]
        p_next = subprocess.run(cmd_next, capture_output=True, timeout=20.0, creationflags=CREATE_NO_WINDOW)
        if p_next.returncode != 0 or len(p_next.stdout) < _SEAM_GRAY_BYTES:
            return 1, []

        raw_next = p_next.stdout
        avail = min(limit, len(raw_next) // _SEAM_GRAY_BYTES)
        mads: List[float] = []
        for fi in range(avail):
            offset = fi * _SEAM_GRAY_BYTES
            cand = raw_next[offset : offset + _SEAM_GRAY_BYTES]
            mads.append(round(_compute_gray_mad(prev_tail, cand), 4))

        dup_count = 0
        for m in mads:
            if m < float(mad_threshold):
                dup_count += 1
            else:
                break
        if dup_count == 0 and mads and mads[0] < float(similar_first_threshold):
            dup_count = 1
        return min(limit, dup_count), mads
    except Exception as exc:
        import logging as _logging

        _logging.getLogger(__name__).warning("detect_duplicate_leading_frames fallback to 1 frame: %s", exc)
        return 1, []


def merge_acts_seamless(
    act_paths: List[Path],
    out_mp4: Path,
    *,
    target_seconds: Optional[int] = None,
    strict_trim: bool = False,
    full_bgm_wav: Optional[Path] = None,
    act_cut_ends: Optional[List[Optional[float]]] = None,
    audio_crossfade_sec: float = 0.06,
    seam_modes: Optional[List[str]] = None,
    ffmpeg_bin: str = "",
    ffprobe_bin: str = "",
) -> Path:
    if not act_paths:
        raise ValueError("没有可拼接的视频片段。")
    ff, fp = _require_bins(ffmpeg_bin, ffprobe_bin)
    dst = Path(out_mp4).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.stem}.{uuid.uuid4().hex[:6]}.tmp.mp4")

    use_external_bgm = bool(full_bgm_wav and Path(full_bgm_wav).is_file())
    cut_ends = list(act_cut_ends or [])
    seams = list(seam_modes or [])
    probes = [probe_media(Path(clip), ffprobe_bin=fp) for clip in act_paths]
    dims = {
        (int(p.get("width") or 0), int(p.get("height") or 0))
        for p in probes
        if int(p.get("width") or 0) > 0 and int(p.get("height") or 0) > 0
    }
    need_scale = len(dims) > 1
    target_w, target_h = max(dims, key=lambda wh: (wh[0] * wh[1], wh[0], wh[1])) if need_scale else (0, 0)

    inputs: List[str] = []
    filter_parts: List[str] = []
    seg_durs: List[float] = []
    seg_meta: List[Tuple[int, List[str], float, bool]] = []
    for idx, clip in enumerate(act_paths):
        inputs.extend(["-i", str(Path(clip).resolve())])
        cut_end = cut_ends[idx] if idx < len(cut_ends) else None
        info = probes[idx]
        raw_dur = float(info.get("duration") or 0.0)
        fps = float(info.get("fps") or 24.0)
        if fps <= 1.0 or fps > 120.0:
            fps = 24.0

        start_trim = 0.0
        if idx > 0:
            seam_mode = str(seams[idx - 1] if (idx - 1) < len(seams) else "continuous").strip().lower()
            if seam_mode == "hard_cut":
                start_trim = 0.0
            else:
                prev_cut = cut_ends[idx - 1] if (idx - 1) < len(cut_ends) else None
                prev_fps = float(probes[idx - 1].get("fps") or 24.0)
                dup_frames, _ = detect_duplicate_leading_frames(
                    Path(act_paths[idx - 1]),
                    Path(clip),
                    prev_cut_end=prev_cut,
                    prev_fps=prev_fps,
                    max_frames=4,
                    mad_threshold=1.0,
                    ffmpeg_bin=ff,
                )
                if dup_frames > 0:
                    start_trim = round(dup_frames / fps, 4)
                    if raw_dur > 0.0 and start_trim >= max(0.05, raw_dur - 0.1):
                        start_trim = round(1.0 / fps, 4)

        has_cut_end = bool(cut_end is not None and float(cut_end) > 0.25 and idx < len(act_paths) - 1)
        end_trim = float(cut_end) if has_cut_end else raw_dur
        if raw_dur > 0.0:
            eff_end = min(raw_dur, end_trim) if end_trim > start_trim + 0.04 else raw_dur
            seg_dur = max(0.05, round(eff_end - start_trim, 4))
        else:
            eff_end = end_trim if end_trim > start_trim + 0.04 else 0.0
            seg_dur = max(0.05, round(eff_end - start_trim, 4)) if eff_end > start_trim else 0.0
        seg_durs.append(seg_dur)

        v_trim_opts: List[str] = []
        a_trim_opts: List[str] = []
        if start_trim > 0.0:
            v_trim_opts.append(f"start={start_trim:.4f}")
            a_trim_opts.append(f"start={start_trim:.4f}")
        if eff_end > 0.0 and (has_cut_end or raw_dur > 0.0):
            v_trim_opts.append(f"end={eff_end:.4f}")
            a_trim_opts.append(f"end={eff_end:.4f}")
        v_filter = f"trim={':'.join(v_trim_opts)},setpts=PTS-STARTPTS" if v_trim_opts else "setpts=PTS-STARTPTS"
        if need_scale:
            v_filter += (
                f",scale={target_w}:{target_h}:force_original_aspect_ratio=decrease,"
                f"pad={target_w}:{target_h}:(ow-iw)/2:(oh-ih)/2,setsar=1"
            )
        filter_parts.append(f"[{idx}:v]{v_filter}[v{idx}];")
        has_audio = bool(info.get("has_audio")) if info.get("ok") else True
        seg_meta.append((idx, a_trim_opts, seg_dur, has_audio))

    cmd: List[str] = [ff, "-y", *inputs]
    n_clips = len(act_paths)
    use_acrossfade = (not use_external_bgm) and n_clips >= 2 and float(audio_crossfade_sec or 0.0) > 0.0
    cf_d_list: List[float] = []
    if use_acrossfade:
        req_cf = float(audio_crossfade_sec)
        for i in range(1, n_clips):
            d_prev = seg_durs[i - 1]
            d_cur = seg_durs[i]
            cf_d = min(req_cf, min(d_prev, d_cur) * 0.25) if (d_prev > 0.0 and d_cur > 0.0) else req_cf
            cf_d_list.append(round(max(0.01, cf_d), 4))

    if not use_external_bgm:
        for idx, a_trim_opts, seg_dur, has_audio in seg_meta:
            pad_cf = cf_d_list[idx] if (use_acrossfade and idx < n_clips - 1) else 0.0
            a_target_dur = round(seg_dur + pad_cf, 4) if seg_dur > 0.0 else 0.0
            if has_audio:
                a_filter = f"atrim={':'.join(a_trim_opts)},asetpts=PTS-STARTPTS" if a_trim_opts else "asetpts=PTS-STARTPTS"
                a_filter += ",aresample=44100,aformat=channel_layouts=stereo"
                if a_target_dur > 0.0:
                    a_filter += f",apad,atrim=duration={a_target_dur:.4f},asetpts=PTS-STARTPTS"
                filter_parts.append(f"[{idx}:a]{a_filter}[a{idx}];")
            else:
                sil_dur = a_target_dur if a_target_dur > 0.0 else 0.1
                filter_parts.append(
                    f"anullsrc=channel_layout=stereo:sample_rate=44100,"
                    f"atrim=duration={sil_dur:.4f},asetpts=PTS-STARTPTS[a{idx}];"
                )

    if use_external_bgm:
        concat_v = "".join(f"[v{i}]" for i in range(n_clips))
        filter_complex = "".join(filter_parts) + f"{concat_v}concat=n={n_clips}:v=1:a=0[vcat]"
        bgm_idx = n_clips
        cmd.extend(["-stream_loop", "-1", "-i", str(Path(full_bgm_wav).resolve())])  # type: ignore[arg-type]
        cmd.extend(["-filter_complex", filter_complex, "-map", "[vcat]", "-map", f"{bgm_idx}:a", "-shortest"])
    elif use_acrossfade:
        concat_v = "".join(f"[v{i}]" for i in range(n_clips))
        filter_parts.append(f"{concat_v}concat=n={n_clips}:v=1:a=0[vcat];")
        prev_lbl = "[a0]"
        for i in range(1, n_clips):
            out_lbl = "[acat]" if i == n_clips - 1 else f"[amix{i}]"
            cf_d = cf_d_list[i - 1]
            sep = "" if i == n_clips - 1 else ";"
            filter_parts.append(f"{prev_lbl}[a{i}]acrossfade=d={cf_d:.4f}:c1=tri:c2=tri{out_lbl}{sep}")
            prev_lbl = out_lbl
        filter_complex = "".join(filter_parts)
        cmd.extend(["-filter_complex", filter_complex, "-map", "[vcat]", "-map", "[acat]", "-shortest"])
    else:
        concat_va = "".join(f"[v{i}][a{i}]" for i in range(n_clips))
        filter_complex = "".join(filter_parts) + f"{concat_va}concat=n={n_clips}:v=1:a=1[vcat][acat]"
        cmd.extend(["-filter_complex", filter_complex, "-map", "[vcat]", "-map", "[acat]", "-shortest"])

    if target_seconds and int(target_seconds) > 0:
        if strict_trim:
            cmd.extend(["-t", f"{float(target_seconds):.2f}"])
        else:
            # Preserve the natural ending of the final act (avoid chopping off the finale
            # pose/audio when 17n+1 sliding-window rounding yields e.g. 16.97s per 15s act),
            # while still enforcing a generous ceiling (+25%) against runaway outputs.
            max_natural_sec = max(float(target_seconds) + 2.0, float(target_seconds) * 1.25)
            cmd.extend(["-t", f"{max_natural_sec:.2f}"])

    cmd.extend([
        "-c:v", "libx264", "-crf", "17", "-preset", "medium", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
        str(tmp),
    ])

    try:
        _run_media_cmd(cmd, timeout_sec=180.0)
        os.replace(tmp, dst)
    finally:
        with contextlib.suppress(OSError):
            if tmp.exists():
                tmp.unlink()
    return dst
