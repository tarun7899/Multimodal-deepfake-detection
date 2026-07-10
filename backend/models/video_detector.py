"""Video detector using FakeFormer model for deepfake detection."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, List

from utils.mmcv_compat import apply_mmcv_compat

apply_mmcv_compat()

import base64
import cv2
import torch
import numpy as np
from PIL import Image

from utils.opencv_utils import load_face_cascade

# Try to import dlib, fallback to OpenCV if not available
try:
    import dlib
    HAS_DLIB = True
except ImportError:
    HAS_DLIB = False
    face_cascade = load_face_cascade()


class VideoDetector:
    """Video detector using FakeFormer model for deepfake detection."""

    def __init__(
        self,
        device: str | None = None,
        confidence_threshold: float = 0.5,
        repo_path: str | Path | None = None,
        model_path: str | Path | None = None,
        model_type: str | None = None,
        max_frames: int = 40,
    ) -> None:
        self.confidence_threshold = confidence_threshold
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_frames = min(int(os.environ.get("VIDEO_MAX_FRAMES", max_frames)), 40)
        
        # Default FakeFormer repository path
        # Priority: 1) Environment variable, 2) Constructor parameter, 3) Relative path
        env_repo_path = os.environ.get("FAKEFORMER_REPO_PATH")
        
        if repo_path:
            self.repo_path = Path(repo_path)
        elif env_repo_path:
            self.repo_path = Path(env_repo_path)
        else:
            # Relative path for GitHub users (models/FakeFormer/FakeFormer-main)
            project_root = Path(__file__).parent.parent.parent
            self.repo_path = project_root / "models" / "FakeFormer" / "FakeFormer-main"
        
        if not self.repo_path.exists():
            raise FileNotFoundError(
                f"FakeFormer repository not found at {self.repo_path}. "
                "Please ensure the FakeFormer repository is extracted at the specified path."
            )
        
        # Add FakeFormer repository to Python path (must be first to take precedence)
        # Remove it first if it exists to avoid duplicates
        if str(self.repo_path) in sys.path:
            sys.path.remove(str(self.repo_path))
        sys.path.insert(0, str(self.repo_path))
        
        # Find model checkpoint file
        env_model_path = os.environ.get("FAKEFORMER_MODEL_PATH")
        
        if model_path:
            self.model_path = Path(model_path)
        elif env_model_path:
            self.model_path = Path(env_model_path)
        else:
            # Model checkpoints are in the parent directory of the repository
            # i.e., D:\pre trained models\fake_former (where .pth files are located)
            repo_root = self.repo_path.parent
            checkpoint_files = list(repo_root.glob("TopDownDetector_*.pth"))
            if checkpoint_files:
                # Prefer ViTSmall112 model as it's smaller and faster
                vit_small = [f for f in checkpoint_files if "ViTSmall112" in f.name]
                if vit_small:
                    self.model_path = vit_small[0]
                else:
                    self.model_path = checkpoint_files[0]
            else:
                raise FileNotFoundError(
                    f"No FakeFormer checkpoint found in {repo_root}. "
                    "Please specify model_path or ensure checkpoint files are present."
                )
        
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model checkpoint not found at {self.model_path}")
        
        self.model_type = model_type or "fakeformer"
        self.model = None
        self.face_detector = self._load_face_detector()
        self.transforms = None
        
        # Load FakeFormer model
        self._load_fakeformer_model()

    # ------------------------------------------------------------------ #
    # Public API

    def predict(self, video_path: str | Path) -> Dict[str, float | str | List[Dict[str, float | int]]]:
        """Return Fake/Real prediction with confidence plus per-frame metadata."""
        path = Path(video_path)
        if not path.is_file():
            raise FileNotFoundError(f"Video file not found: {path}")
        
        if self.model is None:
            raise RuntimeError("FakeFormer model is not loaded. Cannot perform prediction.")
        
        # Extract and process frames
        frames_data = self._process_video_frames(path)
        
        if not frames_data:
            raise RuntimeError("No frames extracted from video.")
        
        # Run inference on frames
        predictions = []
        all_confidences = []
        
        self.model.eval()
        with torch.no_grad():
            for frame_data in frames_data:
                frame_tensor = frame_data["tensor"]
                if isinstance(frame_tensor, torch.Tensor):
                    frame_tensor = frame_tensor.to(self.device)
                    if frame_tensor.dtype != torch.float64:
                        frame_tensor = frame_tensor.to(torch.float64)
                
                # Run inference
                outputs = self.model(frame_tensor)
                
                # Extract classification output
                if isinstance(outputs, list):
                    outputs = outputs[0]
                if isinstance(outputs, dict):
                    cls_outputs = outputs.get('cls', None)
                    if cls_outputs is not None:
                        cls_outputs = torch.sigmoid(cls_outputs)
                        confidence = float(cls_outputs.cpu().numpy()[0][-1])
                    else:
                        # Fallback if structure is different
                        confidence = 0.5
                else:
                    confidence = 0.5
                
                all_confidences.append(confidence)
                predictions.append({
                    "frame_number": frame_data["frame_number"],
                    "confidence": confidence,
                    "frame_image": frame_data.get("frame_image", ""),
                })
        
        # Aggregate predictions (average confidence across frames)
        avg_confidence = np.mean(all_confidences) if all_confidences else 0.5
        label = "Fake" if avg_confidence > self.confidence_threshold else "Real"
        
        # Select up to 4 key frames that have preview images attached during extraction
        key_frames = [frame for frame in predictions if frame.get("frame_image")][:4]
        if not key_frames:
            for i in range(0, len(predictions), max(1, len(predictions) // 4)):
                if len(key_frames) >= 4:
                    break
                key_frames.append(predictions[i])
        
        return {
            "label": label,
            "confidence": float(avg_confidence),
            "frame_predictions": predictions,
            "key_frames": key_frames,
        }

    # ------------------------------------------------------------------ #
    # Internal helpers (frame extraction etc.)
    # ------------------------------------------------------------------ #

    def _load_face_detector(self):
        """Load face detector (dlib if available, otherwise OpenCV)."""
        global HAS_DLIB, face_cascade
        
        if HAS_DLIB:
            try:
                return dlib.get_frontal_face_detector()
            except Exception as e:
                print(f"Warning: Failed to load dlib face detector: {e}. Using OpenCV fallback.")
                HAS_DLIB = False
        
        # Fallback to OpenCV
        if face_cascade is not None:
            return face_cascade
        else:
            # Return None - will use entire frame if no face detector
            print("Warning: No face detector available. Will use entire frame for detection.")
            return None

    def _load_fakeformer_model(self):
        """Load FakeFormer model from repository."""
        # Save current state
        original_cwd = os.getcwd()
        original_path = sys.path.copy()
        
        # Get backend directory to temporarily remove
        backend_dir = Path(__file__).parent.parent.resolve()
        backend_dir_str = str(backend_dir)
        
        try:
            # Remove backend from path temporarily to avoid conflicts
            if backend_dir_str in sys.path:
                sys.path.remove(backend_dir_str)
            
            # Add FakeFormer repo to path (must be first)
            repo_path_str = str(self.repo_path)
            if repo_path_str not in sys.path:
                sys.path.insert(0, repo_path_str)
            
            # Change to FakeFormer directory
            os.chdir(str(self.repo_path))
            
            # Clear any cached 'models' module to avoid conflicts
            modules_to_remove = [key for key in sys.modules.keys() if key.startswith('models.') or key == 'models']
            for mod in modules_to_remove:
                del sys.modules[mod]
            
            # Now import FakeFormer modules (they can use relative imports)
            from configs.get_config import load_config  # type: ignore[import]
            from models import build_model, MODELS, load_pretrained  # type: ignore[import]
            from package_utils.transform import final_transform, get_center_scale, get_affine_transform  # type: ignore[import]
            
            # Determine config file based on model checkpoint name
            config_path = self._get_config_path()
            
            if not config_path or not config_path.exists():
                # Use a default config for ViTSmall112
                config_path = self.repo_path / "configs" / "spatial" / "vit_sbi_small.yaml"
            
            # Load config
            cfg = load_config(str(config_path))
            
            # Update config for inference
            cfg.TRAIN = False
            cfg.DATASET.TRAIN = False
            
            # Disable pretrained backbone if file doesn't exist (for inference only)
            if hasattr(cfg.MODEL, 'backbone') and hasattr(cfg.MODEL.backbone, 'pretrained'):
                pretrained_path = cfg.MODEL.backbone.pretrained
                if pretrained_path and not Path(pretrained_path).exists():
                    # Check if it's a relative path from repo
                    full_path = self.repo_path / pretrained_path
                    if not full_path.exists():
                        print(f"Warning: Pretrained backbone not found at {pretrained_path}. Continuing without it.")
                        cfg.MODEL.backbone.pretrained = None
            
            # Build model
            self.model = build_model(cfg.MODEL, MODELS).to(torch.float64)
            
            # Load pretrained weights
            # The load_pretrained function handles state_dict extraction
            # But we need to handle map_location for CPU loading
            # Load checkpoint manually to handle device mapping
            checkpoint = torch.load(str(self.model_path), map_location=self.device)
            if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
                # Remove 'module.' prefix if present (from DataParallel)
                new_state_dict = {}
                for k, v in state_dict.items():
                    if k.startswith('module.'):
                        new_state_dict[k[7:]] = v
                    else:
                        new_state_dict[k] = v
                self.model.load_state_dict(new_state_dict, strict=True)
            else:
                # Fallback to load_pretrained
                self.model = load_pretrained(self.model, str(self.model_path))
            
            # Move model to device
            self.model = self.model.to(self.device)
            self.model.eval()
            
            # Setup transforms
            self.transforms = final_transform(cfg.DATASET)
            self.image_size = cfg.DATASET.IMAGE_SIZE
            self.aspect_ratio = cfg.DATASET.IMAGE_SIZE[1] * 1.0 / cfg.DATASET.IMAGE_SIZE[0]
            self.pixel_std = 200
            
            # Store transform functions
            self.get_center_scale = get_center_scale
            self.get_affine_transform = get_affine_transform
            
            print(f"FakeFormer model loaded successfully from {self.model_path}")
            print(f"Model type: {self.model_type}, Device: {self.device}")
            
        except ImportError as e:
            raise RuntimeError(
                f"Failed to import FakeFormer modules. Ensure FakeFormer repository is properly set up. Error: {e}"
            ) from e
        except Exception as e:
            raise RuntimeError(
                f"Failed to load FakeFormer model from {self.model_path}. Error: {e}"
            ) from e
        finally:
            # Restore original directory
            os.chdir(original_cwd)
    
    def _get_config_path(self) -> Path | None:
        """Determine config file path based on checkpoint name."""
        checkpoint_name = self.model_path.name
        
        # Map checkpoint names to config files
        if "ViTSmall112" in checkpoint_name:
            if "SBI" in checkpoint_name:
                return self.repo_path / "configs" / "spatial" / "vit_sbi_small.yaml"
            else:
                return self.repo_path / "configs" / "spatial" / "vit_bi_small.yaml"
        elif "ViTBase224" in checkpoint_name:
            if "SBI" in checkpoint_name:
                return self.repo_path / "configs" / "spatial" / "vit_sbi_base.yaml"
            else:
                return self.repo_path / "configs" / "spatial" / "vit_bi_base.yaml"
        elif "SwinSmall224" in checkpoint_name:
            if "SBI" in checkpoint_name:
                return self.repo_path / "configs" / "spatial" / "swin_sbi_small.yaml"
            else:
                return self.repo_path / "configs" / "spatial" / "swin_bi_small.yaml"
        elif "SwinBase224" in checkpoint_name:
            if "SBI" in checkpoint_name:
                return self.repo_path / "configs" / "spatial" / "swin_sbi_base.yaml"
            else:
                return self.repo_path / "configs" / "spatial" / "swin_bi_base.yaml"
        
        return None

    def _get_boundingbox(self, face, width: int, height: int, scale: float = 1.3, minsize: int | None = None):
        """Get bounding box from dlib face detection."""
        x1, y1 = face.left(), face.top()
        x2, y2 = face.right(), face.bottom()
        size_bb = int(max(x2 - x1, y2 - y1) * scale)
        if minsize and size_bb < minsize:
            size_bb = minsize
        
        center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2
        x1 = max(int(center_x - size_bb // 2), 0)
        y1 = max(int(center_y - size_bb // 2), 0)
        size_bb = min(width - x1, size_bb)
        size_bb = min(height - y1, size_bb)
        
        return x1, y1, size_bb

    @staticmethod
    def _select_target_frame_indices(total_frames: int, max_frames: int) -> list[int]:
        if total_frames <= 0:
            return list(range(max_frames))
        if total_frames <= max_frames:
            return list(range(total_frames))
        return np.linspace(0, total_frames - 1, max_frames, dtype=int).tolist()

    @staticmethod
    def _key_frame_sample_positions(count: int, max_key: int = 4) -> set[int]:
        if count <= 0:
            return set()
        if count <= max_key:
            return set(range(count))
        step = max(1, (count - 1) // (max_key - 1))
        return {min(i * step, count - 1) for i in range(max_key)}

    def _process_video_frames(self, video_path: Path) -> List[Dict[str, object]]:
        """Extract and preprocess up to 40 evenly sampled frames from the video."""
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open video: {video_path}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        target_indices = self._select_target_frame_indices(total_frames, self.max_frames)
        preview_positions = self._key_frame_sample_positions(len(target_indices))
        frames_data: List[Dict[str, object]] = []

        try:
            for sample_idx, frame_idx in enumerate(target_indices):
                if total_frames > 0:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                success, frame_bgr = cap.read()
                if not success:
                    continue

                height, width = frame_bgr.shape[:2]
                
                # Detect face
                if self.face_detector is None:
                    # No face detector available, use entire frame
                    cropped_face = frame_bgr
                elif HAS_DLIB and hasattr(self.face_detector, '__call__') and not isinstance(self.face_detector, cv2.CascadeClassifier):
                    # Use dlib face detector
                    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
                    faces = self.face_detector(gray, 1)
                    
                    if len(faces) == 0:
                        cropped_face = frame_bgr
                    else:
                        # Use largest face
                        face = max(faces, key=lambda f: (f.right() - f.left()) * (f.bottom() - f.top()))
                        x, y, size = self._get_boundingbox(face, width, height)
                        cropped_face = frame_bgr[y:y+size, x:x+size]
                else:
                    # Use OpenCV face detector
                    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
                    faces = self.face_detector.detectMultiScale(gray, 1.1, 4)
                    
                    if len(faces) == 0:
                        cropped_face = frame_bgr
                    else:
                        # Use largest face
                        face = max(faces, key=lambda f: f[2] * f[3])  # width * height
                        x, y, w, h = face
                        size = max(w, h)
                        center_x, center_y = x + w // 2, y + h // 2
                        x = max(int(center_x - size // 2), 0)
                        y = max(int(center_y - size // 2), 0)
                        size = min(width - x, size)
                        size = min(height - y, size)
                        cropped_face = frame_bgr[y:y+size, x:x+size]
                
                # Convert to RGB
                frame_rgb = cv2.cvtColor(cropped_face, cv2.COLOR_BGR2RGB)
                
                # Resize and crop similar to FakeFormer preprocessing
                # FakeFormer uses specific preprocessing: resize to 317x317, then crop to 281x281
                img_resized = cv2.resize(frame_rgb, (317, 317))
                img_cropped = img_resized[18:(317-18), 18:(317-18), :]
                
                # Apply affine transform (similar to FakeFormer test.py)
                c, s = self.get_center_scale(img_cropped.shape[:2], self.aspect_ratio, self.pixel_std)
                trans = self.get_affine_transform(c, s, 0, self.image_size)
                input_img = cv2.warpAffine(
                    img_cropped,
                    trans,
                    (int(self.image_size[0]), int(self.image_size[1])),
                    flags=cv2.INTER_LINEAR,
                )
                
                # Apply transforms and normalize
                input_tensor = self.transforms(input_img / 255.0).to(torch.float64)
                input_tensor = torch.unsqueeze(input_tensor, 0)

                frame_image_base64 = ""
                if sample_idx in preview_positions:
                    face_img_resized = cv2.resize(cropped_face, (150, 150))
                    _, buffer = cv2.imencode('.jpg', face_img_resized, [cv2.IMWRITE_JPEG_QUALITY, 85])
                    frame_image_base64 = base64.b64encode(buffer).decode('utf-8')

                frames_data.append({
                    "frame_number": sample_idx + 1,
                    "tensor": input_tensor,
                    "frame_image": frame_image_base64,
                })

        finally:
            cap.release()

        return frames_data


# ---------------------------------------------------------------------- #
# Optional: Example usage
# ---------------------------------------------------------------------- #
if __name__ == "__main__":
    detector = VideoDetector()
    print(detector.predict("test.mp4"))
