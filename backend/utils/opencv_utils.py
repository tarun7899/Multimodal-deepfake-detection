"""OpenCV helpers that work with opencv-python builds missing cv2.data."""

from __future__ import annotations

from pathlib import Path

import cv2

BACKEND_ROOT = Path(__file__).resolve().parents[1]
BUNDLED_HAAR_CASCADE = BACKEND_ROOT / "utils" / "cascades" / "haarcascade_frontalface_default.xml"


def find_haarcascade(name: str = "haarcascade_frontalface_default.xml") -> Path | None:
    """Locate a Haar cascade XML without relying on cv2.data."""
    candidates: list[Path] = [BUNDLED_HAAR_CASCADE]

    cv2_data = getattr(cv2, "data", None)
    haarcascades = getattr(cv2_data, "haarcascades", None)
    if haarcascades:
        candidates.append(Path(haarcascades) / name)

    cv2_file = getattr(cv2, "__file__", None)
    if cv2_file:
        cv2_dir = Path(cv2_file).resolve().parent
        candidates.extend(
            [
                cv2_dir / "data" / name,
                cv2_dir / "haarcascades" / name,
                cv2_dir.parent / "etc" / "haarcascades" / name,
            ]
        )

    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def load_face_cascade(name: str = "haarcascade_frontalface_default.xml") -> cv2.CascadeClassifier | None:
    """Return an OpenCV face cascade classifier when available."""
    cascade_path = find_haarcascade(name)
    if cascade_path is None:
        return None

    cascade = cv2.CascadeClassifier(str(cascade_path))
    if cascade.empty():
        return None
    return cascade
