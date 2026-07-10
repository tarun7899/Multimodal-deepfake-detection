"""Flask application wiring together the detectors and file handling."""
from __future__ import annotations

import os
import time
from pathlib import Path

from flask import Flask, jsonify, request
from flask_cors import CORS

from utils.mmcv_compat import apply_mmcv_compat

apply_mmcv_compat()

from models.audio_detector import AudioDetector
from models.fusion_detector import FusionDetector
from models.syncnet_detector import SyncNetDetector
from models.video_detector import VideoDetector
from utils.file_handler import allowed_file, extract_audio_from_video, save_uploaded_file

app = Flask(__name__)
CORS(app)

UPLOAD_FOLDER = Path(__file__).resolve().parent / "uploads"
UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

AUDIO_EXTENSIONS = {"wav", "mp3", "m4a", "flac"}
VIDEO_EXTENSIONS = {"mp4", "avi", "mov", "mkv"}

# Lazy initialization of detectors
audio_detector = None
video_detector = None
syncnet_detector = None
fusion_detector = None
_audio_loaded = False
_video_loaded = False
_syncnet_loaded = False
_fusion_loaded = False
_audio_error = None
_video_error = None
_syncnet_error = None
_fusion_error = None


def _initialize_audio():
    """Initialize audio detector lazily on first use."""
    global audio_detector, _audio_loaded, _audio_error
    
    if _audio_loaded:
        return
    
    try:
        audio_detector = AudioDetector()
        _audio_loaded = True
        _audio_error = None
    except Exception as exc:
        _audio_error = str(exc)
        print(f"Warning: Failed to load audio model: {_audio_error}")


def _initialize_video(model_type: str | None = None):
    """Initialize video detector lazily on first use.
    
    Args:
        model_type: Optional model type. For FakeFormer, this is ignored.
    """
    global video_detector, _video_loaded, _video_error
    
    if _video_loaded and model_type is None:
        return
    
    try:
        # Get FakeFormer repository path from environment or use default
        # Repository: D:\pre trained models\fake_former\FakeFormer-main
        # Models: D:\pre trained models\fake_former
        repo_path = os.environ.get("FAKEFORMER_REPO_PATH", r"D:\pre trained models\fake_former\FakeFormer-main")
        model_path = os.environ.get("FAKEFORMER_MODEL_PATH", None)
        
        video_detector = VideoDetector(
            repo_path=repo_path,
            model_path=model_path,
            model_type=model_type
        )
        _video_loaded = True
        _video_error = None
        print(f"Video model loaded: {video_detector.model_type} ({video_detector.model_path.name})")
    except Exception as exc:
        _video_error = str(exc)
        print(f"Warning: Failed to load video model: {_video_error}")


def _initialize_syncnet():
    """Initialize SyncNet detector lazily on first use."""
    global syncnet_detector, _syncnet_loaded, _syncnet_error

    if _syncnet_loaded:
        return

    try:
        repo_path = os.environ.get("SYNCNET_REPO_PATH", r"D:\models\syncnet_python-master")
        model_path = os.environ.get("SYNCNET_MODEL_PATH", None)

        syncnet_detector = SyncNetDetector(
            repo_path=repo_path,
            model_path=model_path,
            tmp_dir=UPLOAD_FOLDER / "syncnet_tmp",
            min_track=int(os.environ.get("SYNCNET_MIN_TRACK", "25")),
        )
        _syncnet_loaded = True
        _syncnet_error = None
        print("SyncNet model loaded successfully.")
    except Exception as exc:
        _syncnet_error = str(exc)
        print(f"Warning: Failed to load SyncNet model: {_syncnet_error}")


def _initialize_fusion():
    """Initialize fusion detector lazily on first use."""
    global fusion_detector, _fusion_loaded, _fusion_error, audio_detector, video_detector, syncnet_detector

    if _fusion_loaded:
        return

    try:
        _initialize_audio()
        _initialize_video()
        _initialize_syncnet()

        errors = []
        if _audio_error:
            errors.append(f"Audio: {_audio_error}")
        if _video_error:
            errors.append(f"Video: {_video_error}")
        if errors:
            raise Exception(f"Cannot initialize fusion detector: {'; '.join(errors)}")

        fusion_detector = FusionDetector(
            audio_detector=audio_detector,
            video_detector=video_detector,
            syncnet_detector=syncnet_detector,
            syncnet_error=_syncnet_error,
        )
        _fusion_loaded = True
        _fusion_error = None
    except Exception as exc:
        _fusion_error = str(exc)
        print(f"Warning: Failed to load fusion model: {_fusion_error}")


def _cleanup(paths):
    for path in paths:
        try:
            Path(path).unlink(missing_ok=True)
        except OSError:
            pass


@app.route("/predict/audio", methods=["POST"])
def predict_audio():
    try:
        _initialize_audio()
        if _audio_error:
            return jsonify({"error": f"Models not available: {_audio_error}"}), 503
        
        start = time.perf_counter()
        if "file" not in request.files:
            return jsonify({"error": "No audio file provided."}), 400
        file = request.files["file"]
        if file.filename == "":
            return jsonify({"error": "Audio file has no name."}), 400
        if not allowed_file(file.filename, AUDIO_EXTENSIONS):
            return jsonify({"error": "Unsupported audio format."}), 400

        temp_path = save_uploaded_file(file, UPLOAD_FOLDER)
        try:
            result = audio_detector.predict(temp_path)
            elapsed = time.perf_counter() - start
            return jsonify(
                {
                    "label": result["label"],
                    "confidence_score": float(result["confidence"]),
                    "processing_time": elapsed,
                    "model_type": "audio",
                }
            )
        finally:
            _cleanup([temp_path])
    except Exception as exc:  # pylint: disable=broad-except
        return jsonify({"error": str(exc)}), 500


@app.route("/predict/video", methods=["POST"])
def predict_video():
    try:
        # Allow model selection via query parameter or form data
        model_type = request.args.get("model_type") or request.form.get("model_type")
        _initialize_video(model_type=model_type)
        if _video_error:
            # Provide helpful error message with solutions
            error_msg = str(_video_error)
            if "weight file" in error_msg.lower() or "genconvit" in error_msg.lower():
                return jsonify({
                    "error": f"Video model not available: {error_msg}",
                    "solutions": [
                        "1. Download GenConViT weights and place in the 'weight' folder",
                        "2. Run: python backend/check_genconvit_setup.py to check setup",
                        "3. Run: python backend/download_genconvit_weights.py for help",
                        "4. Check GenConViT repository README for weight download links"
                    ]
                }), 503
            return jsonify({"error": f"Models not available: {error_msg}"}), 503
        
        start = time.perf_counter()
        if "file" not in request.files:
            return jsonify({"error": "No video file provided."}), 400
        file = request.files["file"]
        if file.filename == "":
            return jsonify({"error": "Video file has no name."}), 400
        if not allowed_file(file.filename, VIDEO_EXTENSIONS):
            return jsonify({
                "error": f"Unsupported video format. Allowed formats: {', '.join(VIDEO_EXTENSIONS)}"
            }), 400

        temp_path = save_uploaded_file(file, UPLOAD_FOLDER)
        try:
            result = video_detector.predict(temp_path)
            elapsed = time.perf_counter() - start
            payload = {
                "label": result["label"],
                "confidence_score": float(result["confidence"]),
                "processing_time": elapsed,
                "model_type": "video",
            }
            if "key_frames" in result:
                payload["key_frames"] = result["key_frames"]
            return jsonify(payload)
        finally:
            _cleanup([temp_path])
    except Exception as exc:  # pylint: disable=broad-except
        return jsonify({"error": str(exc)}), 500


@app.route("/predict/lipsync", methods=["POST"])
def predict_lipsync():
    try:
        _initialize_syncnet()
        if _syncnet_error:
            return jsonify({"error": f"SyncNet not available: {_syncnet_error}"}), 503

        start = time.perf_counter()
        file = request.files.get("video") or request.files.get("file")
        if file is None:
            return jsonify({"error": "Video file is required."}), 400
        if file.filename == "":
            return jsonify({"error": "Video file must have a name."}), 400
        if not allowed_file(file.filename, VIDEO_EXTENSIONS):
            return jsonify({"error": "Unsupported video format."}), 400

        video_path = save_uploaded_file(file, UPLOAD_FOLDER)
        try:
            result = syncnet_detector.predict(video_path)
            elapsed = time.perf_counter() - start
            return jsonify(
                {
                    "label": result["label"],
                    "confidence_score": float(result["confidence"]),
                    "processing_time": elapsed,
                    "model_type": "lipsync",
                    "assessment": result["assessment"],
                    "sync_score": float(result["sync_score"]),
                    "raw_sync_confidence": float(result["raw_sync_confidence"]),
                    "av_offset": float(result["av_offset"]),
                    "crop_count": int(result["crop_count"]),
                }
            )
        finally:
            _cleanup([video_path])
    except Exception as exc:  # pylint: disable=broad-except
        return jsonify({"error": str(exc)}), 500


@app.route("/predict/fusion", methods=["POST"])
def predict_fusion():
    try:
        _initialize_fusion()
        if _fusion_error:
            return jsonify({"error": f"Models not available: {_fusion_error}"}), 503
        
        start = time.perf_counter()
        if "video" not in request.files:
            return jsonify({"error": "Video file is required."}), 400

        video_file = request.files["video"]

        if video_file.filename == "":
            return jsonify({"error": "Video file must have a name."}), 400

        if not allowed_file(video_file.filename, VIDEO_EXTENSIONS):
            return jsonify({"error": "Unsupported video format."}), 400

        video_path = save_uploaded_file(video_file, UPLOAD_FOLDER)
        audio_path = None
        
        try:
            audio_path = extract_audio_from_video(video_path, UPLOAD_FOLDER)
            result = fusion_detector.predict(audio_path, video_path)
            elapsed = time.perf_counter() - start
            payload = {
                "label": result["label"],
                "confidence_score": float(result["confidence"]),
                "processing_time": elapsed,
                "model_type": "fusion",
            }
            if "scenario" in result:
                payload["scenario"] = result["scenario"]
            if "key_frames" in result:
                payload["key_frames"] = result["key_frames"]
            return jsonify(payload)
        finally:
            cleanup_paths = [video_path]
            if audio_path:
                cleanup_paths.append(audio_path)
            _cleanup(cleanup_paths)
    except Exception as exc:  # pylint: disable=broad-except
        return jsonify({"error": str(exc)}), 500


@app.get("/health")
def health_check():
    # Try to initialize all models to check their status
    _initialize_audio()
    _initialize_video()
    _initialize_syncnet()
    _initialize_fusion()

    return jsonify({
        "status": "healthy",
        "audio_loaded": _audio_loaded,
        "audio_error": _audio_error if _audio_error else None,
        "video_loaded": _video_loaded,
        "video_error": _video_error if _video_error else None,
        "syncnet_loaded": _syncnet_loaded,
        "syncnet_error": _syncnet_error if _syncnet_error else None,
        "fusion_loaded": _fusion_loaded,
        "fusion_error": _fusion_error if _fusion_error else None
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
