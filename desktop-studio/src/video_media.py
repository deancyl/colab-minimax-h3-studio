"""Local FFmpeg / FFprobe helpers for Windows/POSIX audio slicing, frame extraction, and seamless merging."""

from __future__ import annotations

import contextlib
import json
import math
import os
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


def extract_best_tail_frame(
    mp4_path: Path,
    out_png: Path,
    *,
    window_frames: int = 8,
    ffmpeg_bin: str = "",
    ffprobe_bin: str = "",
) -> Tuple[Path, Optional[float]]:
    """Select the sharpest frame in the last N frames to avoid blurry/blink handoff, returning (png_path, cut_end_sec)."""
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

    start_idx = max(0, total_frames - win)
    end_idx = total_frames - 1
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
        if chosen_abs_idx >= end_idx:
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
) -> Path:
    ff, _ = _require_bins(ffmpeg_bin=ffmpeg_bin)
    src = Path(src_wav).resolve()
    dst = Path(dst_wav).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.stem}.{uuid.uuid4().hex[:6]}.tmp.wav")
    try:
        _run_media_cmd(
            [
                ff, "-y", "-stream_loop", "-1",
                "-ss", f"{max(0.0, float(start_sec)):.3f}",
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


def merge_acts_seamless(
    act_paths: List[Path],
    out_mp4: Path,
    *,
    target_seconds: Optional[int] = None,
    full_bgm_wav: Optional[Path] = None,
    act_cut_ends: Optional[List[Optional[float]]] = None,
    audio_crossfade_sec: float = 0.06,
    ffmpeg_bin: str = "",
    ffprobe_bin: str = "",
) -> Path:
    if not act_paths:
        raise ValueError("没有可拼接的视频片段。")
    ff, _ = _require_bins(ffmpeg_bin, ffprobe_bin)
    dst = Path(out_mp4).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.stem}.{uuid.uuid4().hex[:6]}.tmp.mp4")

    use_external_bgm = bool(full_bgm_wav and Path(full_bgm_wav).is_file())
    cut_ends = list(act_cut_ends or [])
    inputs: List[str] = []
    filter_parts: List[str] = []
    for idx, clip in enumerate(act_paths):
        inputs.extend(["-i", str(Path(clip).resolve())])
        cut_end = cut_ends[idx] if idx < len(cut_ends) else None
        v_trim_opts: List[str] = []
        a_trim_opts: List[str] = []
        if idx > 0:
            v_trim_opts.append("start=0.042")
            a_trim_opts.append("start=0.042")
        if cut_end is not None and float(cut_end) > 0.25 and idx < len(act_paths) - 1:
            v_trim_opts.append(f"end={float(cut_end):.3f}")
            a_trim_opts.append(f"end={float(cut_end):.3f}")
        v_filter = f"trim={':'.join(v_trim_opts)},setpts=PTS-STARTPTS" if v_trim_opts else "setpts=PTS-STARTPTS"
        filter_parts.append(f"[{idx}:v]{v_filter}[v{idx}];")
        if not use_external_bgm:
            a_filter = f"atrim={':'.join(a_trim_opts)},asetpts=PTS-STARTPTS" if a_trim_opts else "asetpts=PTS-STARTPTS"
            filter_parts.append(f"[{idx}:a]{a_filter}[a{idx}];")

    cmd: List[str] = [ff, "-y", *inputs]
    if use_external_bgm:
        concat_v = "".join(f"[v{i}]" for i in range(len(act_paths)))
        filter_complex = "".join(filter_parts) + f"{concat_v}concat=n={len(act_paths)}:v=1:a=0[vcat]"
        bgm_idx = len(act_paths)
        cmd.extend(["-stream_loop", "-1", "-i", str(Path(full_bgm_wav).resolve())])  # type: ignore[arg-type]
        cmd.extend(["-filter_complex", filter_complex, "-map", "[vcat]", "-map", f"{bgm_idx}:a"])
    else:
        concat_v = "".join(f"[v{i}]" for i in range(len(act_paths)))
        xfade_d = max(0.0, min(0.15, float(audio_crossfade_sec)))
        if len(act_paths) > 1 and xfade_d >= 0.01:
            audio_chain = []
            prev_lbl = "[a0]"
            for i in range(1, len(act_paths)):
                out_lbl = "[acat]" if i == len(act_paths) - 1 else f"[ax{i}]"
                audio_chain.append(f"{prev_lbl}[a{i}]acrossfade=d={xfade_d:.3f}:c1=tri:c2=tri{out_lbl};")
                prev_lbl = out_lbl
            filter_complex = (
                "".join(filter_parts)
                + f"{concat_v}concat=n={len(act_paths)}:v=1:a=0[vcat];"
                + "".join(audio_chain).rstrip(";")
            )
        else:
            concat_va = "".join(f"[v{i}][a{i}]" for i in range(len(act_paths)))
            filter_complex = "".join(filter_parts) + f"{concat_va}concat=n={len(act_paths)}:v=1:a=1[vcat][acat]"
        cmd.extend(["-filter_complex", filter_complex, "-map", "[vcat]", "-map", "[acat]"])

    if target_seconds and int(target_seconds) > 0:
        cmd.extend(["-t", f"{float(target_seconds):.2f}"])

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
