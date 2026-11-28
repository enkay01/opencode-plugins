from __future__ import annotations

import os
from dataclasses import dataclass

import torch
from PIL import Image

from .encoder import select_device

DEFAULT_GROUNDING_MODEL = "IDEA-Research/grounding-dino-tiny"


@dataclass(frozen=True)
class Detection:
    label: str
    score: float
    bbox_norm: tuple[float, float, float, float]  # x1, y1, x2, y2 in [0, 1]


def _normalize_query(query: str) -> str:
    parts = [p.strip().lower() for p in query.replace(",", ".").split(".") if p.strip()]
    if not parts:
        return ""
    return ". ".join(parts) + "."


class GroundingDinoBackend:
    """Zero-shot text-to-region grounding using Hugging Face Grounding DINO."""

    def __init__(self, model_id: str | None = None) -> None:
        self.model_id = model_id or os.environ.get(
            "VISION_GROUNDING_MODEL", DEFAULT_GROUNDING_MODEL
        )
        # GroundingDINO deformable attention can hit unsupported MPS ops on some
        # PyTorch builds; run on MPS when supported and fall back to CPU cleanly.
        self._device = select_device()
        self._processor = None
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self._processor = AutoProcessor.from_pretrained(self.model_id)
        try:
            self._model = AutoModelForZeroShotObjectDetection.from_pretrained(
                self.model_id
            ).to(self._device)
        except Exception:  # noqa: BLE001
            self._device = torch.device("cpu")
            self._model = AutoModelForZeroShotObjectDetection.from_pretrained(
                self.model_id
            ).to(self._device)
        self._model.eval()

    def detect(
        self,
        image: Image.Image,
        query: str,
        box_threshold: float = 0.28,
        text_threshold: float = 0.25,
    ) -> list[Detection]:
        text = _normalize_query(query)
        if not text:
            return []
        self._ensure_loaded()
        assert self._processor is not None and self._model is not None

        rgb = image.convert("RGB")
        width, height = rgb.size
        inputs = self._processor(images=rgb, text=text, return_tensors="pt")
        inputs = {k: v.to(self._device) for k, v in inputs.items()}

        try:
            with torch.inference_mode():
                outputs = self._model(**inputs)
        except NotImplementedError:
            # Transparent fallback to CPU if an MPS op is missing
            self._device = torch.device("cpu")
            self._model = self._model.to(self._device)
            inputs = {k: v.to(self._device) for k, v in inputs.items()}
            with torch.inference_mode():
                outputs = self._model(**inputs)

        processed = self._processor.post_process_grounded_object_detection(
            outputs,
            inputs["input_ids"],
            threshold=box_threshold,
            text_threshold=text_threshold,
            target_sizes=[(height, width)],
        )[0]

        detections: list[Detection] = []
        boxes = processed["boxes"].cpu().tolist()
        scores = processed["scores"].cpu().tolist()
        labels = processed.get("text_labels") or processed.get("labels") or []

        for box, score, label in zip(boxes, scores, labels):
            x1, y1, x2, y2 = box
            detections.append(
                Detection(
                    label=str(label).strip(),
                    score=round(float(score), 3),
                    bbox_norm=(
                        max(0.0, min(1.0, x1 / width)),
                        max(0.0, min(1.0, y1 / height)),
                        max(0.0, min(1.0, x2 / width)),
                        max(0.0, min(1.0, y2 / height)),
                    ),
                )
            )
        detections.sort(key=lambda d: d.score, reverse=True)
        return detections
