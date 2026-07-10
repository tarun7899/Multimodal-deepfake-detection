"""Utility helpers for handling uploaded files."""
from __future__ import annotations

import os
import subprocess
import uuid
from pathlib import Path
from typing import Iterable

from werkzeug.utils import secure_filename

try:
    from moviepy.editor import VideoFileClip

    HAS_MOVIEPY = True
except ImportError:
    try:
        from moviepy import VideoFileClip

        HAS_MOVIEPY = True
    except ImportError:
        HAS_MOVIEPY = False


def _resolve_ffmpeg_executable() -> str:
    """Return an ffmpeg binary path, preferring PATH then imageio's bundled build."""
    from shutil import which

    ffmpeg = which("ffmpeg")
    if ffmpeg:
        return ffmpeg

    try:
        import imageio_ffmpeg

        bundled = imageio_ffmpeg.get_ffmpeg_exe()
        if bundled and Path(bundled).is_file():
            return bundled
    except ImportError:
        pass

    raise FileNotFoundError(
        "ffmpeg was not found. Install ffmpeg and add it to PATH, or install moviepy/imageio-ffmpeg."
    )


def allowed_file(filename: str, allowed_extensions: Iterable[str]) -> bool:
    if "." not in filename:
        return False
    extension = filename.rsplit(".", 1)[1].lower()
    return extension in {ext.lower() for ext in allowed_extensions}


def save_uploaded_file(file_storage, upload_folder: str | Path) -> Path:
    upload_dir = Path(upload_folder)
    upload_dir.mkdir(parents=True, exist_ok=True)

    filename = secure_filename(file_storage.filename or "uploaded.file")
    
    # Ensure we have a valid extension
    if "." not in filename:
        # Try to get extension from content type or default
        ext = ".mp4"  # Default for video, but this shouldn't happen with proper validation
        filename = f"uploaded{ext}"
    
    name, ext = os.path.splitext(filename)
    unique_name = f"{name}_{uuid.uuid4().hex[:8]}{ext}"
    destination = upload_dir / unique_name
    file_storage.save(str(destination))
    return destination


def extract_audio_from_video(video_path: str | Path, output_folder: str | Path) -> Path:
    """Extract mono 16 kHz WAV audio from a video file for AASIST inference."""
    video = Path(video_path)
    if not video.is_file():
        raise FileNotFoundError(f"Video file not found: {video}")

    output_dir = Path(output_folder)
    output_dir.mkdir(parents=True, exist_ok=True)
    audio_path = output_dir / f"{video.stem}_audio_{uuid.uuid4().hex[:8]}.wav"

    if HAS_MOVIEPY:
        clip = VideoFileClip(str(video))
        try:
            if clip.audio is None:
                raise ValueError("Video file has no audio track.")
            write_kwargs = {
                "fps": 16000,
                "nbytes": 2,
                "codec": "pcm_s16le",
                "logger": None,
            }
            try:
                clip.audio.write_audiofile(str(audio_path), verbose=False, **write_kwargs)
            except TypeError:
                clip.audio.write_audiofile(str(audio_path), **write_kwargs)
        finally:
            clip.close()

        if audio_path.is_file():
            return audio_path

    ffmpeg_executable = _resolve_ffmpeg_executable()
    cmd = [
        ffmpeg_executable,
        "-y",
        "-i",
        str(video),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "16000",
        "-ac",
        "1",
        str(audio_path),
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except FileNotFoundError as exc:
        raise RuntimeError(
            "Failed to extract audio from video because ffmpeg is not installed or not on PATH."
        ) from exc
    if result.returncode != 0:
        stderr = result.stderr.strip() or "Unknown ffmpeg error"
        raise RuntimeError(
            "Failed to extract audio from video. Install ffmpeg or moviepy. "
            f"Details: {stderr}"
        )

    if not audio_path.is_file():
        raise RuntimeError("Audio extraction completed but output file was not created.")

    return audio_path
