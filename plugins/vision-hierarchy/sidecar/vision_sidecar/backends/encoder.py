from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch
from PIL import Image


DEFAULT_PREFERRED_ENCODER = "facebook/dinov3-vits16-pretrain-lvd1689m"
DEFAULT_FALLBACK_ENCODER = "facebook/dinov2-with-registers-small"


def resolve_default_encoder() -> str:
    """Pick the default encoder without triggering a gated-model failure on cold start."""
    explicit = os.environ.get("VISION_ENCODER_MODEL")
    if explicit:
        return explicit
    if os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"):
        return DEFAULT_PREFERRED_ENCODER
    return DEFAULT_FALLBACK_ENCODER


@dataclass(frozen=True)
class PatchGridResult:
    """Dense, L2-normalized patch embeddings on a 2D spatial grid."""

    embeddings: np.ndarray  # shape: (grid_h, grid_w, dim), float32, unit-norm
    grid_h: int
    grid_w: int
    model_id: str


class PatchEncoderBackend(Protocol):
    """Protocol for any dense patch encoder (DINOv3, DINOv2, or HiT)."""

    model_id: str

    def encode(self, image: Image.Image) -> PatchGridResult: ...


def select_device() -> torch.device:
    override = os.environ.get("VISION_DEVICE")
    if override:
        return torch.device(override)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class DinoPatchEncoder:
    """Dense patch encoder supporting DINOv3 with automatic fallback to ungated DINOv2."""

    def __init__(
        self,
        model_id: str | None = None,
        fallback_model_id: str = DEFAULT_FALLBACK_ENCODER,
        input_size: int = 512,
    ) -> None:
        self._requested_model_id = model_id or resolve_default_encoder()
        self._fallback_model_id = fallback_model_id
        self._input_size = input_size
        self._device = select_device()
        self.model_id = self._requested_model_id
        self._processor = None
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoImageProcessor, AutoModel

        candidates = [self._requested_model_id]
        if self._fallback_model_id and self._fallback_model_id not in candidates:
            candidates.append(self._fallback_model_id)

        last_err: Exception | None = None
        for candidate in candidates:
            try:
                processor = AutoImageProcessor.from_pretrained(candidate)
                model = AutoModel.from_pretrained(candidate).to(self._device)
                model.eval()
                self._processor = processor
                self._model = model
                self.model_id = candidate
                return
            except Exception as exc:  # noqa: BLE001
                last_err = exc
        raise RuntimeError(f"Failed to load any patch encoder: {last_err}") from last_err

    def encode(self, image: Image.Image) -> PatchGridResult:
        self._ensure_loaded()
        assert self._processor is not None and self._model is not None

        rgb = image.convert("RGB")
        patch_size = int(getattr(self._model.config, "patch_size", 16))
        target = (self._input_size // patch_size) * patch_size

        inputs = self._processor(
            images=rgb,
            size={"height": target, "width": target},
            do_center_crop=False,
            return_tensors="pt",
        )
        pixel_values = inputs["pixel_values"].to(self._device)

        with torch.inference_mode():
            outputs = self._model(pixel_values=pixel_values)

        hidden = outputs.last_hidden_state[0]  # (seq_len, dim)
        num_registers = int(getattr(self._model.config, "num_register_tokens", 0))
        grid_h = pixel_values.shape[-2] // patch_size
        grid_w = pixel_values.shape[-1] // patch_size
        expected_patches = grid_h * grid_w

        # Sequence layout: [CLS, reg_1..reg_R, patch_1..patch_N]
        start_idx = 1 + num_registers
        patches = hidden[start_idx : start_idx + expected_patches]
        if patches.shape[0] != expected_patches:
            # Fallback if a checkpoint omits registers or orders them differently
            patches = hidden[-expected_patches:]

        patches = torch.nn.functional.normalize(patches.float(), p=2, dim=-1)
        emb = patches.cpu().numpy().reshape(grid_h, grid_w, -1).astype(np.float32)

        return PatchGridResult(
            embeddings=emb,
            grid_h=grid_h,
            grid_w=grid_w,
            model_id=self.model_id,
        )
