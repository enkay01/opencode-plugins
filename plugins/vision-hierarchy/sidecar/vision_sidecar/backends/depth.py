from __future__ import annotations

import os

import numpy as np
import torch
from PIL import Image

from .encoder import select_device

DEFAULT_DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"


class DepthAnythingBackend:
    """Monocular relative depth estimator (0.0 = nearest, 1.0 = farthest)."""

    def __init__(self, model_id: str | None = None) -> None:
        self.model_id = model_id or os.environ.get(
            "VISION_DEPTH_MODEL", DEFAULT_DEPTH_MODEL
        )
        self._device = select_device()
        self._processor = None
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self._processor = AutoImageProcessor.from_pretrained(self.model_id)
        self._model = AutoModelForDepthEstimation.from_pretrained(self.model_id).to(
            self._device
        )
        self._model.eval()

    def estimate_grid(
        self, image: Image.Image, grid_h: int, grid_w: int
    ) -> np.ndarray:
        """Return a (grid_h, grid_w) float32 map where 0.0=nearest and 1.0=farthest."""
        self._ensure_loaded()
        assert self._processor is not None and self._model is not None

        rgb = image.convert("RGB")
        inputs = self._processor(images=rgb, return_tensors="pt")
        inputs = {k: v.to(self._device) for k, v in inputs.items()}

        with torch.inference_mode():
            predicted = self._model(**inputs).predicted_depth  # (1, H, W)

        resized = torch.nn.functional.interpolate(
            predicted.unsqueeze(1),
            size=(grid_h, grid_w),
            mode="bilinear",
            align_corners=False,
        )[0, 0]

        arr = resized.cpu().numpy().astype(np.float32)
        d_min = float(arr.min())
        d_max = float(arr.max())
        if d_max - d_min < 1e-6:
            return np.full((grid_h, grid_w), 0.5, dtype=np.float32)

        # Depth Anything V2 predicts inverse depth (higher = closer).
        # Invert so 0.0 is closest to the camera and 1.0 is farthest.
        return 1.0 - (arr - d_min) / (d_max - d_min)
