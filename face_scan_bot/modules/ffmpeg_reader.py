import json
import os
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Generator, Optional, Tuple
from urllib.parse import urlparse

import numpy as np

from .utils import ensure_dir


@dataclass
class MediaProbe:
    width: int
    height: int
    duration: Optional[float]


class FFProbeError(RuntimeError):
    pass


class FFmpegDecodeError(RuntimeError):
    pass


def _is_url(path: str) -> bool:
    parsed = urlparse(path)
    return parsed.scheme in {"http", "https", "file"}


def _normalize_input(path: str) -> str:
    if path.startswith("file://"):
        return path[len("file://") :]
    return path


def probe_media(path: str) -> MediaProbe:
    target = path
    if path.startswith("file://"):
        target = _normalize_input(path)
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_streams",
        "-show_format",
        target,
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    except subprocess.CalledProcessError as exc:
        raise FFProbeError(f"ffprobe 실패: {exc.stderr.strip() or exc}")
    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise FFProbeError(f"ffprobe JSON 파싱 실패: {exc}")
    video_stream = None
    for stream in data.get("streams", []):
        if stream.get("codec_type") == "video":
            video_stream = stream
            break
    if not video_stream:
        raise FFProbeError("비디오 스트림을 찾지 못했습니다.")
    width = int(video_stream.get("width", 0))
    height = int(video_stream.get("height", 0))
    duration = None
    fmt = data.get("format", {})
    if "duration" in fmt:
        try:
            duration = float(fmt["duration"])
        except (TypeError, ValueError):
            duration = None
    if width <= 0 or height <= 0:
        raise FFProbeError("유효한 해상도를 가져올 수 없습니다.")
    return MediaProbe(width=width, height=height, duration=duration)


def iter_frames(
    path: str,
    fps: float,
    tmp_dir: str | Path | None = None,
) -> Generator[Tuple[np.ndarray, float], None, None]:
    probe = probe_media(path)
    width, height = probe.width, probe.height
    target = path
    extra_protocols: list[str] = []
    parsed = urlparse(path)
    if parsed.scheme in {"http", "https"}:
        extra_protocols = [
            "-protocol_whitelist",
            "file,http,https,tcp,tls,crypto",
        ]
    if path.startswith("file://"):
        target = _normalize_input(path)
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        target,
        "-vf",
        f"fps={fps}",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
    ]
    if extra_protocols:
        cmd[4:4] = extra_protocols
    cmd.append("pipe:1")

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.stdout is None:
        proc.kill()
        raise FFmpegDecodeError("ffmpeg stdout 초기화 실패")
    frame_size = width * height * 3
    idx = 0
    try:
        while True:
            raw = proc.stdout.read(frame_size)
            if not raw or len(raw) < frame_size:
                break
            frame = np.frombuffer(raw, np.uint8).reshape((height, width, 3))
            ts = idx / fps
            idx += 1
            yield frame, ts
    finally:
        proc.stdout.close()
        stderr = None
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        if proc.stderr:
            stderr = proc.stderr.read().decode("utf-8", errors="ignore").strip()
            proc.stderr.close()
        if proc.returncode not in (0, None):
            raise FFmpegDecodeError(
                f"ffmpeg 디코딩 실패 (코드 {proc.returncode}): {stderr or '알 수 없는 오류'}"
            )
