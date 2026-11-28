from __future__ import annotations

import json
import sys
import traceback
from collections import OrderedDict
from pathlib import Path
from typing import Any

from PIL import Image

from .backends.depth import DepthAnythingBackend
from .backends.encoder import DinoPatchEncoder, PatchEncoderBackend
from .backends.grounding import GroundingDinoBackend
from .hierarchy import (
    CachedEncoding,
    HierarchyAnalysis,
    build_linkage,
    cut_hierarchy,
    match_views,
)
from .renderer import crop_by_id, render_overlay, slice_auto_crops


class VisionSidecarService:
    """Stateful local vision perception engine with in-memory dendrogram cache."""

    def __init__(
        self,
        encoder: PatchEncoderBackend | None = None,
        grounding: GroundingDinoBackend | None = None,
        depth: DepthAnythingBackend | None = None,
        max_cache_items: int = 16,
    ) -> None:
        self._encoder: PatchEncoderBackend = encoder or DinoPatchEncoder()
        self._grounding = grounding or GroundingDinoBackend()
        self._depth = depth or DepthAnythingBackend()
        self._max_cache_items = max_cache_items
        self._encodings: OrderedDict[str, CachedEncoding] = OrderedDict()
        self._analyses: dict[str, HierarchyAnalysis] = {}

    def _resolve_path(self, path_str: str) -> Path:
        p = Path(path_str).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Image file not found: {p}")
        return p

    def _get_or_encode(
        self, path: Path, include_depth: bool = False
    ) -> tuple[Image.Image, CachedEncoding]:
        key = str(path)
        img = Image.open(path)
        cached = self._encodings.get(key)

        if cached is None:
            grid = self._encoder.encode(img)
            tree = build_linkage(grid.embeddings)
            cached = CachedEncoding(
                image_path=key,
                width=img.width,
                height=img.height,
                grid_h=grid.grid_h,
                grid_w=grid.grid_w,
                embeddings=grid.embeddings,
                linkage_matrix=tree,
                model_id=grid.model_id,
            )
            self._encodings[key] = cached
            if len(self._encodings) > self._max_cache_items:
                old_key, _ = self._encodings.popitem(last=False)
                self._analyses.pop(old_key, None)
        else:
            self._encodings.move_to_end(key)

        if include_depth and cached.depth_grid is None:
            cached.depth_grid = self._depth.estimate_grid(
                img, cached.grid_h, cached.grid_w
            )

        return img, cached

    def inspect(self, params: dict[str, Any]) -> dict[str, Any]:
        path = self._resolve_path(str(params["path"]))
        query = params.get("query")
        granularity = str(params.get("granularity", "medium"))
        tau = params.get("tau")
        include_depth = bool(params.get("include_depth", False))
        max_crops = int(params.get("max_crops", 2))

        img, cached = self._get_or_encode(path, include_depth=include_depth)
        detections = (
            self._grounding.detect(img, str(query))
            if query and str(query).strip()
            else []
        )

        analysis = cut_hierarchy(
            cached,
            granularity=granularity,
            tau=float(tau) if tau is not None else None,
            detections=detections,
        )
        self._analyses[str(path)] = analysis

        overlay_b64 = render_overlay(img, analysis)
        crops = slice_auto_crops(img, analysis, max_crops=max_crops)

        return {
            "summary": analysis.to_summary_dict(),
            "overlay_b64": overlay_b64,
            "crops": crops,
            "cached": True,
        }

    def regroup(self, params: dict[str, Any]) -> dict[str, Any]:
        path = self._resolve_path(str(params["path"]))
        granularity = str(params.get("granularity", "fine"))
        tau = params.get("tau")

        img, cached = self._get_or_encode(path, include_depth=False)
        prev = self._analyses.get(str(path))
        detections = prev.detections if prev is not None else []

        analysis = cut_hierarchy(
            cached,
            granularity=granularity,
            tau=float(tau) if tau is not None else None,
            detections=detections,
        )
        self._analyses[str(path)] = analysis
        overlay_b64 = render_overlay(img, analysis)

        return {
            "summary": analysis.to_summary_dict(),
            "overlay_b64": overlay_b64,
            "gpu_rerun": False,
        }

    def crop(self, params: dict[str, Any]) -> dict[str, Any]:
        path = self._resolve_path(str(params["path"]))
        group_id = str(params["group_id"])

        analysis = self._analyses.get(str(path))
        if analysis is None:
            img, cached = self._get_or_encode(path, include_depth=False)
            analysis = cut_hierarchy(cached)
            self._analyses[str(path)] = analysis
        else:
            img = Image.open(path)

        return crop_by_id(img, analysis, group_id)

    def match_views(self, params: dict[str, Any]) -> dict[str, Any]:
        raw_paths = params.get("paths") or []
        if len(raw_paths) < 2:
            raise ValueError("match_views requires at least 2 image paths")
        granularity = str(params.get("granularity", "medium"))
        sim_thresh = float(params.get("similarity_threshold", 0.68))

        images: list[Image.Image] = []
        analyses: list[HierarchyAnalysis] = []
        for rp in raw_paths:
            p = self._resolve_path(str(rp))
            img, cached = self._get_or_encode(p, include_depth=False)
            ana = cut_hierarchy(cached, granularity=granularity)
            self._analyses[str(p)] = ana
            images.append(img)
            analyses.append(ana)

        matched = match_views(analyses, similarity_threshold=sim_thresh)
        obj_color_map = {
            obj["object_id"]: idx for idx, obj in enumerate(matched["objects"])
        }

        overlays: list[dict[str, Any]] = []
        for idx, (img, ana, assign) in enumerate(
            zip(images, analyses, matched["view_assignments"])
        ):
            color_override = {
                gid: obj_color_map[oid]
                for gid, oid in assign.items()
                if oid in obj_color_map
            }
            overlays.append(
                {
                    "view": idx + 1,
                    "filename": f"view_{idx + 1}_matched.jpg",
                    "data_b64": render_overlay(
                        img,
                        ana,
                        label_override=assign if assign else None,
                        color_index_override=color_override if color_override else None,
                    ),
                }
            )

        return {
            "summary": {
                "view_count": matched["view_count"],
                "matched_object_count": matched["matched_object_count"],
                "objects": matched["objects"],
            },
            "overlays": overlays,
        }


def main() -> None:
    service = VisionSidecarService()
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req_id = None
        try:
            req = json.loads(line)
            req_id = req.get("id")
            method = req.get("method")
            params = req.get("params") or {}

            if method == "ping":
                result: Any = {"status": "ok", "encoder": service._encoder.model_id}
            elif method == "inspect":
                result = service.inspect(params)
            elif method == "regroup":
                result = service.regroup(params)
            elif method == "crop":
                result = service.crop(params)
            elif method == "match_views":
                result = service.match_views(params)
            else:
                raise ValueError(f"Unknown method: {method}")

            resp = {"id": req_id, "ok": True, "result": result}
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc(file=sys.stderr)
            resp = {"id": req_id, "ok": False, "error": str(exc)}

        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
