"""Fusion detector combining AASIST, FakeFormer, and SyncNet via decision-level fusion."""
from __future__ import annotations

from pathlib import Path
from typing import Dict

from .audio_detector import AudioDetector
from .syncnet_detector import SyncNetDetector
from .video_detector import VideoDetector


class FusionDetector:
    """Multimodal fusion detector using decision-level averaging across three models."""

    def __init__(
        self,
        audio_detector: AudioDetector | None = None,
        video_detector: VideoDetector | None = None,
        syncnet_detector: SyncNetDetector | None = None,
        syncnet_error: str | None = None,
        confidence_threshold: float = 0.5,
    ) -> None:
        self.audio_detector = audio_detector or AudioDetector()
        self.video_detector = video_detector or VideoDetector()
        self.syncnet_detector = syncnet_detector
        self.syncnet_error = syncnet_error
        self.confidence_threshold = confidence_threshold

    def predict(self, audio_path: str | Path, video_path: str | Path) -> Dict[str, object]:
        """Run audio, video, and lip-sync detection, then fuse via average of fake probabilities."""
        audio_result = self.audio_detector.predict(audio_path)
        video_result = self.video_detector.predict(video_path)
        audio_fake = float(audio_result["confidence"])
        video_fake = float(video_result["confidence"])

        syncnet_result: Dict[str, object] | None = None
        syncnet_error = self.syncnet_error
        if self.syncnet_detector is not None:
            try:
                syncnet_result = self.syncnet_detector.predict(video_path)
                syncnet_error = None
            except Exception as exc:  # pylint: disable=broad-except
                syncnet_error = str(exc)

        fake_scores = [audio_fake, video_fake]
        if syncnet_result is not None:
            fake_scores.append(float(syncnet_result["confidence"]))
        fused_fake = sum(fake_scores) / len(fake_scores)

        label = "Fake" if fused_fake >= self.confidence_threshold else "Real"

        result: Dict[str, object] = {
            "label": label,
            "confidence": fused_fake,
            "scenario": {
                "audio_label": audio_result["label"],
                "audio_confidence": audio_fake,
                "video_label": video_result["label"],
                "video_confidence": video_fake,
                "lipsync_assessment": syncnet_result["assessment"] if syncnet_result else "Unavailable",
                "lipsync_score": float(syncnet_result["sync_score"]) if syncnet_result else None,
                "lipsync_fake_score": float(syncnet_result["confidence"]) if syncnet_result else None,
                "lipsync_error": syncnet_error,
                "fused_fake_score": fused_fake,
                "description": (
                    "Decision-level fusion: average of available detector fake probabilities."
                ),
            },
        }

        if "key_frames" in video_result:
            result["key_frames"] = video_result["key_frames"]

        return result
