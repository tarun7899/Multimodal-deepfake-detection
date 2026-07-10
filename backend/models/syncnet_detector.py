"""Lip synchronization detector using pretrained SyncNet weights."""

from __future__ import annotations

import contextlib
import importlib.util
import logging
import os
import glob
import shutil
import subprocess
import sys
import uuid
from argparse import Namespace
from pathlib import Path
from typing import Dict, Iterator

import cv2
import numpy as np
import torch

from utils.file_handler import _resolve_ffmpeg_executable
from utils.opencv_utils import load_face_cascade

try:
    import dlib

    HAS_DLIB = True
except ImportError:
    dlib = None
    HAS_DLIB = False

logger = logging.getLogger(__name__)

# SyncNet default paths (relative)
DEFAULT_SYNCNET_ROOT = None  # Will be set relative to project root
DEFAULT_MODEL_PATH = None  # Will be set relative to repo_path

# SyncNet confidence above this threshold is treated as synchronized.
SYNC_CONF_THRESHOLD = 5.0
MAX_SYNC_CONF = 15.0
PIPELINE_TIMEOUT_SECONDS = 300
S3FD_WEIGHT_RELATIVE_PATH = Path("detectors") / "s3fd" / "weights" / "sfd_face.pth"


@contextlib.contextmanager
def _patched_ffmpeg_subprocess(ffmpeg_executable: str) -> Iterator[None]:
    """Route SyncNet's hardcoded `ffmpeg` calls to a resolved binary on Windows."""
    original_run = subprocess.run

    def patched_run(cmd, *args, **kwargs):
        if isinstance(cmd, (list, tuple)) and cmd and cmd[0] == "ffmpeg":
            cmd = [ffmpeg_executable, *cmd[1:]]
        return original_run(cmd, *args, **kwargs)

    subprocess.run = patched_run  # type: ignore[assignment]
    try:
        yield
    finally:
        subprocess.run = original_run  # type: ignore[assignment]


class SyncNetDetector:
    """Wraps SyncNet for audio-visual lip synchronization scoring."""

    def __init__(
        self,
        repo_path: str | Path | None = None,
        model_path: str | Path | None = None,
        tmp_dir: str | Path | None = None,
        confidence_threshold: float = 0.5,
        sync_threshold: float = SYNC_CONF_THRESHOLD,
        batch_size: int = 20,
        vshift: int = 15,
        min_track: int = 25,
    ) -> None:
        # Priority: 1) Constructor parameter, 2) Environment variable, 3) Relative path
        env_repo_path = os.environ.get("SYNCNET_REPO_PATH")
        env_model_path = os.environ.get("SYNCNET_MODEL_PATH")
        
        if repo_path:
            self.repo_path = Path(repo_path)
        elif env_repo_path:
            self.repo_path = Path(env_repo_path)
        else:
            # Relative path for GitHub users (models/SyncNet/syncnet_python-master)
            project_root = Path(__file__).parent.parent.parent
            self.repo_path = project_root / "models" / "SyncNet" / "syncnet_python-master"
        
        if model_path:
            self.model_path = Path(model_path)
        elif env_model_path:
            self.model_path = Path(env_model_path)
        else:
            # Default model path based on repo_path
            self.model_path = self.repo_path / "data" / "syncnet_v2.model"
        self.tmp_dir = Path(tmp_dir) if tmp_dir else self.repo_path / "data" / "work" / "pytmp"
        self.confidence_threshold = confidence_threshold
        self.sync_threshold = sync_threshold
        self.batch_size = batch_size
        self.vshift = vshift
        self.min_track = min_track
        self.use_pipeline = os.environ.get("SYNCNET_USE_PIPELINE", "").lower() in {"1", "true", "yes"}
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.ffmpeg_executable = _resolve_ffmpeg_executable()
        self.ffmpeg_shim_dir = self.tmp_dir / "bin"

        if not self.repo_path.exists():
            raise FileNotFoundError(
                f"SyncNet repository not found at {self.repo_path}. "
                "Set SYNCNET_REPO_PATH to the syncnet_python-master directory."
            )
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"SyncNet model weights not found at {self.model_path}. "
                "Download syncnet_v2.model (see syncnet_python-master/download_model.sh) "
                "or set SYNCNET_MODEL_PATH."
            )

        self._validate_pipeline_dependencies()
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        self._instance = self._load_syncnet()

    def _validate_pipeline_dependencies(self) -> None:
        if not self.use_pipeline:
            return

        required = ("scenedetect", "scipy", "python_speech_features")
        missing = [
            module_name
            for module_name in required
            if importlib.util.find_spec(module_name) is None
        ]
        if missing:
            packages = ", ".join(missing)
            raise ModuleNotFoundError(
                f"Missing SyncNet pipeline dependency: {packages}. "
                "Install backend requirements with `pip install -r backend/requirements.txt` "
                "or disable pipeline mode."
            )

    def _load_syncnet(self):
        repo_path_str = str(self.repo_path.resolve())
        if repo_path_str in sys.path:
            sys.path.remove(repo_path_str)
        sys.path.insert(0, repo_path_str)

        from SyncNetInstance import SyncNetInstance  # type: ignore[import]

        instance = SyncNetInstance(device=self.device)
        self._load_parameters(instance, self.model_path)
        return instance

    @staticmethod
    def _load_parameters(instance, model_path: Path) -> None:
        """Load SyncNet weights, supporting both old and new torch.load signatures."""
        try:
            instance.loadParameters(str(model_path))
        except TypeError:
            loaded_state = torch.load(str(model_path), map_location="cpu")
            state_dict = instance._SyncNetInstance__S__.state_dict()  # noqa: SLF001
            for name, param in loaded_state.items():
                state_dict[name].copy_(param)

    def _build_options(self, data_dir: Path, reference: str) -> Namespace:
        return Namespace(
            data_dir=str(data_dir),
            avi_dir=str(data_dir / "pyavi"),
            tmp_dir=str(data_dir / "pytmp"),
            work_dir=str(data_dir / "pywork"),
            crop_dir=str(data_dir / "pycrop"),
            reference=reference,
            batch_size=self.batch_size,
            vshift=self.vshift,
        )

    def _build_direct_options(self, reference: str) -> Namespace:
        """Options for SyncNet demo-style evaluation on the full video."""
        return Namespace(
            tmp_dir=str(self.tmp_dir),
            reference=reference,
            batch_size=self.batch_size,
            vshift=self.vshift,
        )

    def _ensure_ffmpeg_shim(self) -> Path:
        source = Path(self.ffmpeg_executable).resolve()
        if source.name.lower() == "ffmpeg.exe":
            return source.parent

        self.ffmpeg_shim_dir.mkdir(parents=True, exist_ok=True)
        shim = self.ffmpeg_shim_dir / "ffmpeg.exe"
        if not shim.is_file() or shim.stat().st_size != source.stat().st_size:
            shutil.copy2(source, shim)
        return self.ffmpeg_shim_dir

    def _pipeline_env(self) -> dict[str, str]:
        env = os.environ.copy()
        ffmpeg_dir = str(self._ensure_ffmpeg_shim())
        env["PATH"] = ffmpeg_dir + os.pathsep + env.get("PATH", "")
        return env

    def _run_pipeline(self, video_path: Path, data_dir: Path, reference: str) -> list[Path]:
        s3fd_weight_path = self.repo_path / S3FD_WEIGHT_RELATIVE_PATH
        if not s3fd_weight_path.is_file():
            logger.warning("SyncNet S3FD weights missing at %s; using OpenCV crop fallback.", s3fd_weight_path)
            return [self._create_opencv_face_crop(video_path, data_dir, reference)]

        command = [
            sys.executable,
            str(self.repo_path / "run_pipeline.py"),
            "--videofile",
            str(video_path.resolve()),
            "--reference",
            reference,
            "--data_dir",
            str(data_dir),
            "--min_track",
            str(self.min_track),
            "--overwrite",
        ]

        logger.info("Running SyncNet preprocessing pipeline for %s", video_path.name)
        try:
            subprocess.run(
                command,
                cwd=str(self.repo_path),
                env=self._pipeline_env(),
                check=True,
                capture_output=True,
                text=True,
                timeout=PIPELINE_TIMEOUT_SECONDS,
            )
        except subprocess.CalledProcessError as exc:
            details = (exc.stderr or exc.stdout or str(exc)).strip()
            raise RuntimeError(f"SyncNet preprocessing failed: {details}") from exc
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"SyncNet preprocessing timed out after {PIPELINE_TIMEOUT_SECONDS} seconds."
            ) from exc

        crop_pattern = str(data_dir / "pycrop" / reference / "0*.avi")
        crop_files = [Path(path) for path in sorted(glob.glob(crop_pattern))]
        if not crop_files:
            raise RuntimeError(
                "SyncNet could not find a usable face track in the video. "
                "Use a video with a clear, front-facing talking face."
            )
        return crop_files

    def _run_ffmpeg(self, command: list[str], error_context: str) -> None:
        try:
            subprocess.run(
                command,
                check=True,
                capture_output=True,
                text=True,
                timeout=PIPELINE_TIMEOUT_SECONDS,
            )
        except subprocess.CalledProcessError as exc:
            details = (exc.stderr or exc.stdout or str(exc)).strip()
            raise RuntimeError(f"{error_context}: {details}") from exc
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"{error_context}: timed out after {PIPELINE_TIMEOUT_SECONDS} seconds."
            ) from exc

    def _prepare_syncnet_input(self, video_path: Path, reference: str) -> Path:
        """Normalize mobile videos to 25fps with aligned audio before SyncNet evaluation."""
        work_dir = self.tmp_dir / reference
        work_dir.mkdir(parents=True, exist_ok=True)
        prepared = work_dir / "prepared.avi"
        max_seconds = int(os.environ.get("SYNCNET_MAX_SECONDS", "12"))
        ffmpeg = str(Path(self.ffmpeg_executable).resolve())

        self._run_ffmpeg(
            [
                ffmpeg,
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(video_path.resolve()),
                "-t",
                str(max_seconds),
                "-r",
                "25",
                "-vsync",
                "cfr",
                "-async",
                "1",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-acodec",
                "pcm_s16le",
                "-qscale:v",
                "2",
                "-shortest",
                str(prepared),
            ],
            "Failed to prepare video for SyncNet",
        )
        return prepared

    def _create_opencv_face_crop(self, video_path: Path, data_dir: Path, reference: str) -> Path:
        """Create a SyncNet-compatible 224x224 face crop when S3FD weights are unavailable."""
        avi_dir = data_dir / "pyavi" / reference
        crop_dir = data_dir / "pycrop" / reference
        avi_dir.mkdir(parents=True, exist_ok=True)
        crop_dir.mkdir(parents=True, exist_ok=True)

        converted_video = avi_dir / "video.avi"
        extracted_audio = avi_dir / "audio.wav"
        temp_crop = crop_dir / "00000_tmp.avi"
        crop_file = crop_dir / "00000.avi"

        ffmpeg = str(Path(self.ffmpeg_executable).resolve())
        self._run_ffmpeg(
            [
                ffmpeg,
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(video_path.resolve()),
                "-qscale:v",
                "2",
                "-async",
                "1",
                "-r",
                "25",
                str(converted_video),
            ],
            "SyncNet OpenCV fallback failed to convert video to 25fps",
        )
        self._run_ffmpeg(
            [
                ffmpeg,
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(converted_video),
                "-ac",
                "1",
                "-vn",
                "-acodec",
                "pcm_s16le",
                "-ar",
                "16000",
                str(extracted_audio),
            ],
            "SyncNet OpenCV fallback failed to extract audio",
        )

        face_detector = self._load_fallback_face_detector()

        cap = cv2.VideoCapture(str(converted_video))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        writer = cv2.VideoWriter(
            str(temp_crop),
            cv2.VideoWriter_fourcc(*"XVID"),
            fps,
            (224, 224),
        )

        last_box: tuple[int, int, int, int] | None = None
        detected_frames = 0
        total_frames = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                total_frames += 1
                faces = self._detect_faces(frame, face_detector)

                if len(faces) > 0:
                    x, y, w, h = max(faces, key=lambda box: box[2] * box[3])
                    last_box = (int(x), int(y), int(w), int(h))
                    detected_frames += 1

                if last_box is None:
                    continue

                crop = self._crop_face_frame(frame, last_box)
                writer.write(crop)
        finally:
            cap.release()
            writer.release()

        if total_frames == 0:
            raise RuntimeError("SyncNet OpenCV fallback could not read frames from the video.")
        if detected_frames < self.min_track or not temp_crop.is_file():
            raise RuntimeError(
                "SyncNet could not find a stable face track. "
                f"Detected faces in {detected_frames}/{total_frames} frames; "
                "use a clearer front-facing talking-face video."
            )

        self._run_ffmpeg(
            [
                ffmpeg,
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(temp_crop),
                "-i",
                str(extracted_audio),
                "-c:v",
                "copy",
                "-c:a",
                "copy",
                "-shortest",
                str(crop_file),
            ],
            "SyncNet OpenCV fallback failed to merge cropped video and audio",
        )
        temp_crop.unlink(missing_ok=True)
        return crop_file

    @staticmethod
    def _load_fallback_face_detector():
        if HAS_DLIB:
            return ("dlib", dlib.get_frontal_face_detector())

        cascade_path = load_face_cascade()
        if cascade_path is not None:
            return ("opencv", cascade_path)

        raise RuntimeError(
            "No fallback face detector is available. Install dlib or install an OpenCV package "
            "that includes haarcascade_frontalface_default.xml."
        )

    @staticmethod
    def _detect_faces(frame: np.ndarray, face_detector) -> list[tuple[int, int, int, int]]:
        detector_type, detector = face_detector
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if detector_type == "dlib":
            rectangles = detector(gray, 1)
            return [
                (
                    max(0, rect.left()),
                    max(0, rect.top()),
                    max(1, rect.right() - rect.left()),
                    max(1, rect.bottom() - rect.top()),
                )
                for rect in rectangles
            ]

        faces = detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(60, 60),
        )
        return [(int(x), int(y), int(w), int(h)) for x, y, w, h in faces]

    @staticmethod
    def _crop_face_frame(frame: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
        x, y, w, h = box
        frame_h, frame_w = frame.shape[:2]
        center_x = x + w / 2
        center_y = y + h / 2
        half_size = max(w, h) * 0.9

        x1 = int(round(center_x - half_size))
        x2 = int(round(center_x + half_size))
        y1 = int(round(center_y - half_size))
        y2 = int(round(center_y + half_size))

        pad_left = max(0, -x1)
        pad_top = max(0, -y1)
        pad_right = max(0, x2 - frame_w)
        pad_bottom = max(0, y2 - frame_h)

        if any((pad_left, pad_top, pad_right, pad_bottom)):
            frame = cv2.copyMakeBorder(
                frame,
                pad_top,
                pad_bottom,
                pad_left,
                pad_right,
                cv2.BORDER_CONSTANT,
                value=(110, 110, 110),
            )
            x1 += pad_left
            x2 += pad_left
            y1 += pad_top
            y2 += pad_top

        crop = frame[y1:y2, x1:x2]
        return cv2.resize(crop, (224, 224))

    def _cleanup_reference(self, data_dir: Path, reference: str) -> None:
        for dirname in ("pyavi", "pytmp", "pywork", "pycrop", "pyframes"):
            shutil.rmtree(data_dir / dirname / reference, ignore_errors=True)

    @staticmethod
    def _sync_confidence_to_scores(sync_conf: float, sync_threshold: float) -> Dict[str, float | str]:
        """Map raw SyncNet confidence to sync quality score, assessment tier, and fusion weight."""
        del sync_threshold  # tiers are based on normalized score, not a binary threshold
        sync_score = min(max(sync_conf / MAX_SYNC_CONF, 0.0), 1.0)
        sync_percent = sync_score * 100.0

        if sync_percent >= 80.0:
            assessment = "High Synchronization"
        elif sync_percent >= 50.0:
            assessment = "Moderate Synchronization"
        else:
            assessment = "Low Synchronization"

        return {
            "sync_score": sync_score,
            "assessment": assessment,
            "fake_prob": 1.0 - sync_score,
        }

    def _evaluate_direct(self, video_path: Path, reference: str) -> tuple[float, float, int]:
        """Run SyncNet on a normalized 25fps clip to avoid WhatsApp A/V length mismatches."""
        prepared_path = self._prepare_syncnet_input(video_path, reference)
        opt = self._build_direct_options(reference)
        with _patched_ffmpeg_subprocess(self.ffmpeg_executable):
            offset, sync_conf, _dists = self._instance.evaluate(opt, str(prepared_path.resolve()))
        return float(sync_conf), float(offset), 1

    def _evaluate_with_pipeline(self, video_path: Path, reference: str) -> tuple[float, float, int]:
        data_dir = self.tmp_dir
        opt = self._build_options(data_dir, reference)
        crop_files = self._run_pipeline(video_path, data_dir, reference)
        evaluations: list[tuple[float, float, Path]] = []
        with _patched_ffmpeg_subprocess(self.ffmpeg_executable):
            for crop_file in crop_files:
                offset, sync_conf, _dists = self._instance.evaluate(opt, str(crop_file.resolve()))
                evaluations.append((float(sync_conf), float(offset), crop_file))
        if not evaluations:
            raise RuntimeError("SyncNet did not return any crop evaluation results.")
        sync_conf, offset, selected_crop = max(evaluations, key=lambda item: item[0])
        logger.info("Selected SyncNet crop %s from %d candidates.", selected_crop.name, len(evaluations))
        return sync_conf, offset, len(evaluations)

    def predict(self, video_path: str | Path) -> Dict[str, float | str | int]:
        path = Path(video_path)
        if not path.is_file():
            raise FileNotFoundError(f"Video file not found: {path}")

        reference = f"syncnet_{uuid.uuid4().hex[:8]}"
        sync_conf = 0.0
        offset = 0.0
        crop_count = 0

        try:
            if self.use_pipeline:
                sync_conf, offset, crop_count = self._evaluate_with_pipeline(path, reference)
            else:
                try:
                    sync_conf, offset, crop_count = self._evaluate_direct(path, reference)
                except Exception as direct_exc:  # pylint: disable=broad-except
                    logger.warning(
                        "Direct SyncNet evaluation failed for %s (%s); trying face-crop fallback.",
                        path.name,
                        direct_exc,
                    )
                    sync_conf, offset, crop_count = self._evaluate_with_pipeline(path, reference)
        finally:
            self._cleanup_reference(self.tmp_dir, reference)

        scores = self._sync_confidence_to_scores(sync_conf, self.sync_threshold)
        fake_prob = float(scores["fake_prob"])
        label = "Fake" if fake_prob >= self.confidence_threshold else "Real"

        logger.info(
            "SyncNet result for %s: offset=%s conf=%.3f assessment=%s score=%.1f%%",
            path.name,
            offset,
            sync_conf,
            scores["assessment"],
            float(scores["sync_score"]) * 100.0,
        )

        return {
            "label": label,
            "confidence": fake_prob,
            "assessment": str(scores["assessment"]),
            "sync_score": float(scores["sync_score"]),
            "raw_sync_confidence": sync_conf,
            "av_offset": float(offset),
            "crop_count": crop_count,
        }
