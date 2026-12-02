"""Local FFmpeg / FFprobe helpers for Windows/POSIX audio slicing, frame extraction, and seamless merging."""

from __future__ import annotations

import contextlib
import json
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


def probe_media(media_path: Path, ffprobe_bin: str = "") -> Dict[str, Any]:
    src = Path(media_path).resolve()
    if not src.is_file() or src.stat().st_size < 256:
        return {"ok": False, "duration": 0.0, "width": 0, "height": 0, "has_audio": False, "frames": 0}
    try:
        _, fp = _require_bins(ffprobe_bin=ffprobe_bin)
        out = _run_media_cmd(
            [
                fp, "-v", "error",
                "-show_entries", "format=duration:stream=codec_type,width,height,r_frame_rate,nb_read_frames",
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
        has_audio = False
        for s in data.get("streams") or []:
            if not isinstance(s, dict):
                continue
            if s.get("codec_type") == "video":
                width = int(s.get("width") or 0)
                height = int(s.get("height") or 0)
                if s.get("nb_read_frames"):
                    frames = int(s["nb_read_frames"])
            elif s.get("codec_type") == "audio":
                has_audio = True
        return {
            "ok": dur > 0.0,
            "duration": dur,
            "width": width,
            "height": height,
            "has_audio": has_audio,
            "frames": frames,
        }
    except Exception:
        return {"ok": False, "duration": 0.0, "width": 0, "height": 0, "has_audio": False, "frames": 0}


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
    inputs: List[str] = []
    filter_parts: List[str] = []
    for idx, clip in enumerate(act_paths):
        inputs.extend(["-i", str(Path(clip).resolve())])
        if idx > 0:
            filter_parts.append(f"[{idx}:v]trim=start=0.042,setpts=PTS-STARTPTS[v{idx}];")
            if not use_external_bgm:
                filter_parts.append(f"[{idx}:a]atrim=start=0.042,asetpts=PTS-STARTPTS[a{idx}];")
        else:
            filter_parts.append(f"[{idx}:v]setpts=PTS-STARTPTS[v{idx}];")
            if not use_external_bgm:
                filter_parts.append(f"[{idx}:a]asetpts=PTS-STARTPTS[a{idx}];")

    cmd: List[str] = [ff, "-y", *inputs]
    if use_external_bgm:
        concat_v = "".join(f"[v{i}]" for i in range(len(act_paths)))
        filter_complex = "".join(filter_parts) + f"{concat_v}concat=n={len(act_paths)}:v=1:a=0[vcat]"
        bgm_idx = len(act_paths)
        cmd.extend(["-stream_loop", "-1", "-i", str(Path(full_bgm_wav).resolve())])  # type: ignore[arg-type]
        cmd.extend(["-filter_complex", filter_complex, "-map", "[vcat]", "-map", f"{bgm_idx}:a"])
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
