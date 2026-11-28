from __future__ import annotations

import base64
import io
from pathlib import Path

import numpy as np
from PIL import Image

from vision_sidecar.backends.encoder import PatchGridResult
from vision_sidecar.backends.grounding import Detection
from vision_sidecar.hierarchy import build_linkage, cut_hierarchy, match_views
from vision_sidecar.server import VisionSidecarService


class FakeEncoder:
    model_id = "fake-encoder-16x16"

    def __init__(self, mode: str = "occlusion") -> None:
        self.mode = mode

    def encode(self, image: Image.Image) -> PatchGridResult:
        # 16x16 grid with 8-dim orthogonal unit embeddings per region
        h, w, d = 16, 16, 8
        emb = np.zeros((h, w, d), dtype=np.float32)
        emb[:, :, 0] = 1.0  # background

        if self.mode == "occlusion":
            # Split horizontal table (dim 1) interrupted by vertical pillar (dim 2)
            emb[6:10, 1:6, :] = 0.0
            emb[6:10, 1:6, 1] = 1.0
            emb[6:10, 10:15, :] = 0.0
            emb[6:10, 10:15, 1] = 1.0
            emb[2:14, 6:10, :] = 0.0
            emb[2:14, 6:10, 2] = 1.0
        elif self.mode == "multiview_a":
            emb[4:10, 2:6, :] = 0.0
            emb[4:10, 2:6, 3] = 1.0  # Obj A on left
            emb[6:12, 10:14, :] = 0.0
            emb[6:12, 10:14, 4] = 1.0  # Obj B on right
        elif self.mode == "multiview_b":
            emb[4:10, 10:14, :] = 0.0
            emb[4:10, 10:14, 3] = 1.0  # Obj A moved right
            emb[6:12, 2:6, :] = 0.0
            emb[6:12, 2:6, 4] = 1.0  # Obj B moved left

        return PatchGridResult(embeddings=emb, grid_h=h, grid_w=w, model_id=self.model_id)


class FakeGrounding:
    def detect(self, image: Image.Image, query: str) -> list[Detection]:
        return [Detection(label=query, score=0.91, bbox_norm=(0.35, 0.1, 0.65, 0.9))]


class FakeDepth:
    def estimate_grid(self, image: Image.Image, grid_h: int, grid_w: int) -> np.ndarray:
        depth = np.full((grid_h, grid_w), 0.9, dtype=np.float32)
        depth[6:10, 1:6] = 0.55
        depth[6:10, 10:15] = 0.55
        depth[2:14, 6:10] = 0.20  # pillar is closer
        return depth


def _save_dummy_image(path: Path) -> Path:
    img = Image.new("RGB", (256, 256), color=(220, 220, 225))
    img.save(path)
    return path


def test_inspect_regroup_crop_and_occlusion(tmp_path: Path) -> None:
    img_path = _save_dummy_image(tmp_path / "room.png")
    svc = VisionSidecarService(
        encoder=FakeEncoder("occlusion"),
        grounding=FakeGrounding(),
        depth=FakeDepth(),
    )

    res = svc.inspect(
        {
            "path": str(img_path),
            "query": "pillar",
            "granularity": "medium",
            "include_depth": True,
            "max_crops": 1,
        }
    )

    summary = res["summary"]
    assert summary["group_count"] == 3
    assert len(summary["occlusion_hints"]) == 1
    assert summary["spotlight_ids"], "Expected pillar group to be spotlighted"
    assert len(res["crops"]) == 1

    # Verify overlay is a valid compact JPEG
    raw_jpg = base64.b64decode(res["overlay_b64"])
    decoded = Image.open(io.BytesIO(raw_jpg))
    assert decoded.format == "JPEG"
    assert decoded.size == (256, 256)

    # Verify depth was aggregated per group
    depths = [g["depth_rel"] for g in summary["groups"]]
    assert min(depths) < 0.3

    # Instant CPU regroup
    regrouped = svc.regroup({"path": str(img_path), "granularity": "fine"})
    assert regrouped["gpu_rerun"] is False
    assert regrouped["summary"]["group_count"] == 3

    # Crop by specific group ID
    first_gid = summary["groups"][0]["id"]
    cropped = svc.crop({"path": str(img_path), "group_id": first_gid})
    assert cropped["id"] == first_gid
    assert len(cropped["data_b64"]) > 100


def test_cross_view_matching(tmp_path: Path) -> None:
    p1 = _save_dummy_image(tmp_path / "v1.png")
    p2 = _save_dummy_image(tmp_path / "v2.png")

    enc_a = FakeEncoder("multiview_a").encode(Image.open(p1))
    enc_b = FakeEncoder("multiview_b").encode(Image.open(p2))

    from vision_sidecar.hierarchy import CachedEncoding

    c1 = CachedEncoding(
        str(p1), 256, 256, 16, 16, enc_a.embeddings, build_linkage(enc_a.embeddings), enc_a.model_id
    )
    c2 = CachedEncoding(
        str(p2), 256, 256, 16, 16, enc_b.embeddings, build_linkage(enc_b.embeddings), enc_b.model_id
    )
    a1 = cut_hierarchy(c1)
    a2 = cut_hierarchy(c2)

    matched = match_views([a1, a2], similarity_threshold=0.8)
    assert matched["matched_object_count"] == 2
    # Each object should appear in view 1 and view 2 on opposite sides
    for obj in matched["objects"]:
        positions = {v["view"]: v["position"] for v in obj["views"]}
        assert set(positions.keys()) == {1, 2}
        assert positions[1] != positions[2]


def test_default_encoder_selection(monkeypatch) -> None:
    from vision_sidecar.backends.encoder import (
        DEFAULT_FALLBACK_ENCODER,
        DEFAULT_PREFERRED_ENCODER,
        resolve_default_encoder,
    )

    monkeypatch.delenv("VISION_ENCODER_MODEL", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    assert resolve_default_encoder() == DEFAULT_FALLBACK_ENCODER

    monkeypatch.setenv("HF_TOKEN", "hf_test_token")
    assert resolve_default_encoder() == DEFAULT_PREFERRED_ENCODER

    monkeypatch.setenv("VISION_ENCODER_MODEL", "custom/encoder")
    assert resolve_default_encoder() == "custom/encoder"
