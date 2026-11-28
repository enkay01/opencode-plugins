from __future__ import annotations

import base64
import io
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .hierarchy import GroupInfo, HierarchyAnalysis

# High-contrast, readable categorical palette (RGB)
PALETTE: list[tuple[int, int, int]] = [
    (59, 130, 246),   # blue
    (16, 185, 129),   # emerald
    (245, 158, 11),   # amber
    (239, 68, 68),    # red
    (14, 165, 233),   # sky
    (236, 72, 153),   # pink
    (132, 204, 22),   # lime
    (249, 115, 22),   # orange
    (20, 184, 166),   # teal
    (99, 102, 241),   # indigo
    (234, 179, 8),    # yellow
    (244, 63, 94),    # rose
]


def _encode_jpeg_b64(image: Image.Image, quality: int = 82) -> str:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=quality, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _fit_display_size(image: Image.Image, max_side: int = 640) -> Image.Image:
    w, h = image.size
    if max(w, h) <= max_side:
        return image.convert("RGBA")
    scale = max_side / float(max(w, h))
    return image.resize(
        (max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS
    ).convert("RGBA")


def _draw_badge(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    color: tuple[int, int, int],
    img_w: int,
    img_h: int,
) -> None:
    font = ImageFont.load_default()
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    pad_x, pad_y = 5, 3
    bw = tw + pad_x * 2
    bh = th + pad_y * 2

    bx = max(2, min(img_w - bw - 2, x - bw // 2))
    by = max(2, min(img_h - bh - 2, y - bh // 2))
    draw.rounded_rectangle(
        [bx, by, bx + bw, by + bh],
        radius=4,
        fill=(color[0], color[1], color[2], 235),
        outline=(15, 23, 42, 235),
        width=1,
    )
    # Choose dark or white label text by perceived luminance
    lum = 0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2]
    fg = (15, 23, 42, 255) if lum > 155 else (255, 255, 255, 255)
    draw.text((bx + pad_x, by + pad_y), text, fill=fg, font=font)


def render_overlay(
    image: Image.Image,
    analysis: HierarchyAnalysis,
    label_override: dict[str, str] | None = None,
    color_index_override: dict[str, int] | None = None,
) -> str:
    """Render Set-of-Mark group overlay (with optional query spotlighting) as base64 JPEG."""
    base = _fit_display_size(image, max_side=640)
    w, h = base.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    has_spotlight = bool(analysis.spotlight_ids) and label_override is None
    if has_spotlight:
        # Gently dim the scene so spotlighted query groups pop
        draw.rectangle([0, 0, w, h], fill=(10, 15, 25, 115))

    cell_w = w / analysis.grid_w
    cell_h = h / analysis.grid_h

    for idx, g in enumerate(analysis.groups):
        if label_override is not None and g.group_id not in label_override:
            continue
        is_spot = (not has_spotlight) or (g.group_id in analysis.spotlight_ids)
        c_idx = (
            color_index_override[g.group_id]
            if color_index_override and g.group_id in color_index_override
            else idx
        )
        color = PALETTE[c_idx % len(PALETTE)]
        fill_alpha = 64 if (has_spotlight and is_spot) else (36 if is_spot else 10)
        border_alpha = 235 if is_spot else 65

        # Paint patch tint and outer boundary edges
        ys, xs = np.nonzero(g.mask)
        for gy, gx in zip(ys.tolist(), xs.tolist()):
            x1 = int(round(gx * cell_w))
            y1 = int(round(gy * cell_h))
            x2 = int(round((gx + 1) * cell_w))
            y2 = int(round((gy + 1) * cell_h))
            draw.rectangle([x1, y1, x2, y2], fill=(color[0], color[1], color[2], fill_alpha))

            # Draw edges where neighbor belongs to a different group
            if gy == 0 or not g.mask[gy - 1, gx]:
                draw.line([x1, y1, x2, y1], fill=(color[0], color[1], color[2], border_alpha), width=2)
            if gy == analysis.grid_h - 1 or not g.mask[gy + 1, gx]:
                draw.line([x1, y2, x2, y2], fill=(color[0], color[1], color[2], border_alpha), width=2)
            if gx == 0 or not g.mask[gy, gx - 1]:
                draw.line([x1, y1, x1, y2], fill=(color[0], color[1], color[2], border_alpha), width=2)
            if gx == analysis.grid_w - 1 or not g.mask[gy, gx + 1]:
                draw.line([x2, y1, x2, y2], fill=(color[0], color[1], color[2], border_alpha), width=2)

    # Draw ground-truth detection boxes if present
    for det in analysis.detections:
        x1, y1, x2, y2 = det.bbox_norm
        draw.rectangle(
            [int(x1 * w), int(y1 * h), int(x2 * w), int(y2 * h)],
            outline=(250, 204, 21, 240),
            width=2,
        )

    # Draw ID badges on top so borders never obscure text
    for idx, g in enumerate(analysis.groups):
        if label_override is not None and g.group_id not in label_override:
            continue
        is_spot = (not has_spotlight) or (g.group_id in analysis.spotlight_ids)
        if not is_spot:
            continue
        c_idx = (
            color_index_override[g.group_id]
            if color_index_override and g.group_id in color_index_override
            else idx
        )
        color = PALETTE[c_idx % len(PALETTE)]
        for comp in g.components:
            lbl = (
                label_override[g.group_id]
                if label_override is not None
                else comp.comp_id
            )
            cx = int(comp.centroid_norm[0] * w)
            cy = int(comp.centroid_norm[1] * h)
            _draw_badge(draw, cx, cy, lbl, color, w, h)

    composed = Image.alpha_composite(base, overlay).convert("RGB")
    return _encode_jpeg_b64(composed)


def _crop_bbox(
    image: Image.Image,
    bbox_norm: tuple[float, float, float, float],
    pad: float = 0.06,
    max_side: int = 448,
) -> str:
    w, h = image.size
    x1, y1, x2, y2 = bbox_norm
    px1 = max(0, int((x1 - pad) * w))
    py1 = max(0, int((y1 - pad) * h))
    px2 = min(w, int((x2 + pad) * w))
    py2 = min(h, int((y2 + pad) * h))
    if px2 <= px1 or py2 <= py1:
        px1, py1, px2, py2 = 0, 0, w, h

    crop = image.crop((px1, py1, px2, py2)).convert("RGB")
    if max(crop.size) > max_side:
        scale = max_side / float(max(crop.size))
        crop = crop.resize(
            (max(1, int(crop.width * scale)), max(1, int(crop.height * scale))),
            Image.Resampling.LANCZOS,
        )
    return _encode_jpeg_b64(crop)


def slice_auto_crops(
    image: Image.Image, analysis: HierarchyAnalysis, max_crops: int = 2
) -> list[dict[str, Any]]:
    """Slice high-resolution native crops for query matches or dense small groups."""
    if max_crops <= 0:
        return []

    crops: list[dict[str, Any]] = []
    if analysis.detections:
        for idx, det in enumerate(analysis.detections[:max_crops]):
            crops.append(
                {
                    "filename": f"crop_{idx + 1}_{det.label.replace(' ', '_')}.jpg",
                    "reason": f"query match: {det.label} ({det.score:.2f})",
                    "bbox_norm": [round(v, 3) for v in det.bbox_norm],
                    "data_b64": _crop_bbox(image, det.bbox_norm),
                }
            )
        return crops

    # Without a query, zoom into small-to-medium compact foreground groups (1%..20% area)
    candidates: list[GroupInfo] = [
        g for g in analysis.groups if 1.0 <= g.area_pct <= 22.0 and g.spatial_variance < 0.08
    ]
    candidates.sort(key=lambda g: g.spatial_variance)
    for g in candidates[:max_crops]:
        crops.append(
            {
                "filename": f"crop_{g.group_id}.jpg",
                "reason": f"high-detail region {g.group_id} ({g.area_pct:.1f}% area)",
                "bbox_norm": [round(v, 3) for v in g.bbox_norm],
                "data_b64": _crop_bbox(image, g.bbox_norm),
            }
        )
    return crops


def crop_by_id(
    image: Image.Image, analysis: HierarchyAnalysis, target_id: str
) -> dict[str, Any]:
    """Slice a native full-resolution crop for a specific group or component ID."""
    norm_id = target_id.strip().upper()
    for g in analysis.groups:
        if g.group_id.upper() == norm_id:
            return {
                "id": g.group_id,
                "filename": f"crop_{g.group_id}.jpg",
                "bbox_norm": [round(v, 3) for v in g.bbox_norm],
                "data_b64": _crop_bbox(image, g.bbox_norm),
            }
        for c in g.components:
            if c.comp_id.upper() == norm_id:
                return {
                    "id": c.comp_id,
                    "filename": f"crop_{c.comp_id}.jpg",
                    "bbox_norm": [round(v, 3) for v in c.bbox_norm],
                    "data_b64": _crop_bbox(image, c.bbox_norm),
                }
    raise KeyError(f"Group or component '{target_id}' not found in cached analysis")
