"""Audio detector using pretrained AASIST weights (robust import & path handling)."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from importlib.util import spec_from_file_location, module_from_spec
from pathlib import Path
from typing import Dict, Iterable

import librosa
import numpy as np
import torch
import torch.nn.functional as F

# AASIST pretrained model repository path
# Priority: 1) Environment variable, 2) Relative path
ENV_ROOT = os.getenv("AASIST_ROOT")
ENV_CONFIG = os.getenv("AASIST_CONFIG")

if ENV_ROOT:
    AASIST_ROOT = Path(ENV_ROOT).expanduser()
else:
    # Relative path for GitHub users (models/AASIST/aasist-main)
    project_root = Path(__file__).parent.parent.parent
    AASIST_ROOT = project_root / "models" / "AASIST" / "aasist-main"
DEFAULT_MAX_SAMPLES = 64600


class AudioDetector:
    """Wraps the pretrained AASIST model for inference.

    Usage:
        detector = AudioDetector(device="cpu", confidence_threshold=0.5)
        result = detector.predict("path/to/audio.wav")
    """

    def __init__(self, device: str | None = None, confidence_threshold: float = 0.5) -> None:
        if not AASIST_ROOT.exists():
            raise FileNotFoundError(
                f"AASIST repository not found at {AASIST_ROOT}. Update the path or set AASIST_ROOT env var."
            )

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.confidence_threshold = float(confidence_threshold)

        self.config_path = self._resolve_config_path()
        self.config = self._load_config(self.config_path)
        self.max_samples = int(self.config.get("model_config", {}).get("nb_samp", DEFAULT_MAX_SAMPLES))
        self.model = self._load_model()

    def _resolve_config_path(self) -> Path:
        """Locate the AASIST config file, allowing environment overrides."""
        if ENV_CONFIG:
            env_path = Path(ENV_CONFIG).expanduser()
            if env_path.is_file():
                return env_path
            raise FileNotFoundError(f"AASIST config file specified via AASIST_CONFIG not found: {env_path}")

        candidates = self._config_candidates(
            AASIST_ROOT,
            (
                ("config", "AASIST.conf"),
                ("models", "weights", "config", "AASIST.conf"),
                ("AASIST.conf",),
                ("config", "AASIST.json"),
                ("AASIST.json",),
            ),
        )

        for candidate in candidates:
            if candidate.is_file():
                return candidate

        searched = "\n  - ".join(str(path) for path in candidates)
        raise FileNotFoundError(
            "Unable to locate AASIST config file. Searched:\n"
            f"  - {searched}\n"
            "Set the AASIST_CONFIG environment variable or update AASIST_ROOT."
        )

    @staticmethod
    def _config_candidates(root: Path, relative_paths: Iterable[tuple[str, ...]]) -> list[Path]:
        return [root.joinpath(*segments) for segments in relative_paths]

    def _load_config(self, config_path: Path) -> Dict:
        if not config_path.exists():
            raise FileNotFoundError(f"AASIST config file not found: {config_path}")
        with open(config_path, "r", encoding="utf-8") as handle:
            try:
                return json.load(handle)
            except json.JSONDecodeError:
                # allow non-json config if original repo used other format; re-raise with context
                raise ValueError(f"Failed to parse JSON config at {config_path}")

    def _import_aasist_model(self):
        """Robust import for the AASIST model module.

        Tries multiple module names with find_spec and falls back to importing by file path.
        Returns the imported module object.
        """
        aasist_root = Path(AASIST_ROOT).expanduser()
        aasist_root_str = str(aasist_root)
        # Ensure repo root is at front of sys.path
        if aasist_root_str in sys.path:
            sys.path.remove(aasist_root_str)
        sys.path.insert(0, aasist_root_str)

        tried = []

        # Try common module names (case-sensitive)
        candidate_module_names = [
            "models.AASIST",
            "models.aasist",
            "AASIST",
            "aasist",
        ]
        for mod_name in candidate_module_names:
            tried.append(f"find_spec('{mod_name}')")
            spec = importlib.util.find_spec(mod_name)
            if spec is not None:
                module = importlib.util.module_from_spec(spec)
                loader = spec.loader
                if loader is None:
                    continue
                loader.exec_module(module)
                return module

        # Try some likely directories/files under the repo root
        file_candidates = [
            aasist_root / "models" / "AASIST.py",
            aasist_root / "models" / "aasist.py",
            aasist_root / "AASIST.py",
            aasist_root / "src" / "models" / "AASIST.py",
            aasist_root / "src" / "models" / "aasist.py",
            aasist_root / "models" / "AASIST" / "__init__.py",
            aasist_root / "models" / "aasist" / "__init__.py",
        ]

        last_exc = None
        for fc in file_candidates:
            tried.append(str(fc))
            if fc.is_file():
                try:
                    spec = spec_from_file_location("aasist_model", str(fc))
                    module = module_from_spec(spec)
                    spec.loader.exec_module(module)  # type: ignore
                    return module
                except Exception as e:
                    last_exc = e
                    # continue trying other candidates

        # Build helpful diagnostic message and raise
        models_dir = aasist_root / "models"
        models_list = []
        if models_dir.exists() and models_dir.is_dir():
            for p in sorted(models_dir.iterdir()):
                models_list.append(p.name)

        msg_lines = [
            "Unable to import AASIST model from repository.",
            f"AASIST_ROOT = {aasist_root}",
            "Tried:",
        ]
        msg_lines += [f"  - {t}" for t in tried]
        if models_list:
            msg_lines.append("models/ contains:")
            msg_lines += [f"  - {n}" for n in models_list]
        else:
            msg_lines.append("No models/ directory found under AASIST_ROOT.")

        if last_exc is not None:
            msg_lines.append(f"Last error while attempting file import: {last_exc!r}")

        raise ImportError("\n".join(msg_lines))

    def _resolve_weights_path(self, cfg_path_value: str | None) -> Path:
        """Resolve weights path from config value or common candidates."""
        cfg_path = Path(cfg_path_value or "")
        # If config provided an absolute path use it; if it's relative, join with AASIST_ROOT
        if cfg_path_value:
            weights_path = cfg_path if cfg_path.is_absolute() else (AASIST_ROOT / cfg_path)
            weights_path = weights_path.expanduser()
            if weights_path.is_file():
                return weights_path

        # If config didn't contain a usable path, search common filenames under models/
        common_names = ("best.ckpt", "model.pth", "weights.pth", "AASIST.pth", "checkpoint.pth")
        for cand in common_names:
            candidate = AASIST_ROOT / "models" / cand
            if candidate.is_file():
                return candidate

        # also check directly in repo root
        for cand in common_names:
            candidate = AASIST_ROOT / cand
            if candidate.is_file():
                return candidate

        # If nothing found, return the attempted path (may be non-existent) for informative error
        return weights_path if 'weights_path' in locals() else (AASIST_ROOT / cfg_path)

    def _load_model(self) -> torch.nn.Module:
        """Import model class from the AASIST repository, instantiate it, and load weights."""
        module = self._import_aasist_model()

        # The repository might expose class names differently. Commonly it is `Model` inside models.AASIST.
        ModelClass = getattr(module, "Model", None)
        if ModelClass is None:
            # If Model doesn't exist, attempt alternatives
            for alt in ("AASIST", "AASISTModel", "Aasist", "model"):
                if hasattr(module, alt):
                    ModelClass = getattr(module, alt)
                    break

        if ModelClass is None:
            raise ImportError(
                "Imported AASIST module does not expose a 'Model' class. "
                "Inspect the module to find the correct class name."
            )

        # instantiate
        model_cfg = self.config.get("model_config", {})
        model = ModelClass(model_cfg).to(self.device)

        # Resolve weights path robustly
        cfg_path_value = self.config.get("model_path", "")
        weights_path = self._resolve_weights_path(cfg_path_value)
        if not weights_path.is_file():
            raise FileNotFoundError(
                f"AASIST weights not found at {weights_path}. Ensure the pretrained checkpoint exists "
                "or set 'model_path' correctly in the config or adjust AASIST_ROOT."
            )

        # Load state dict (supports map_location)
        state_dict = torch.load(weights_path, map_location=self.device)
        # If the checkpoint is a dict with 'state_dict' key (common for some frameworks), extract it
        if isinstance(state_dict, dict) and "state_dict" in state_dict and isinstance(state_dict["state_dict"], dict):
            state_dict = state_dict["state_dict"]

        model.load_state_dict(state_dict)
        model.eval()
        return model

    def _prepare_audio(self, audio_path: Path) -> torch.Tensor:
        waveform, _ = librosa.load(str(audio_path), sr=16000, mono=True)
        if waveform.size == 0:
            raise ValueError("Empty audio file provided.")

        if waveform.shape[0] >= self.max_samples:
            waveform = waveform[: self.max_samples]
        else:
            repeats = int(np.ceil(self.max_samples / waveform.shape[0]))
            waveform = np.tile(waveform, repeats)[: self.max_samples]

        tensor = torch.from_numpy(waveform).float()
        tensor = tensor.unsqueeze(0)  # add batch dimension
        return tensor

    def predict(self, audio_path: str | Path) -> Dict[str, float | str]:
        path = Path(audio_path)
        if not path.is_file():
            raise FileNotFoundError(f"Audio file not found: {path}")

        audio_tensor = self._prepare_audio(path).to(self.device)
        with torch.no_grad():
            # Expecting the model to return (features, logits) or (logits,) depending on implementation
            out = self.model(audio_tensor)
            # Handle multiple return shapes gracefully:
            if isinstance(out, tuple) or isinstance(out, list):
                # assume logits is last entry
                logits = out[-1]
            else:
                logits = out

            # logits may be a tensor or a dict; we assume tensor with shape (B, C)
            if isinstance(logits, dict):
                # user-specific: try common keys
                for k in ("logits", "pred", "scores"):
                    if k in logits:
                        logits = logits[k]
                        break

            if not torch.is_tensor(logits):
                raise ValueError("Model output does not contain logits tensor.")

            probabilities = F.softmax(logits, dim=1).cpu().numpy()[0]
            # assume class 1 is 'fake'
            fake_prob = float(probabilities[1]) if probabilities.shape[0] > 1 else float(probabilities[0])
            label = "Fake" if fake_prob >= self.confidence_threshold else "Real"

        return {"label": label, "confidence": fake_prob}
