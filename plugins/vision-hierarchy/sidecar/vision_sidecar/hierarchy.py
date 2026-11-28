from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.ndimage import label as connected_components
from scipy.spatial.distance import pdist

from .backends.grounding import Detection

GRANULARITY_DISTANCE: dict[str, float] = {
    "coarse": 0.46,
    "medium": 0.34,
    "fine": 0.23,
}


@dataclass
class CachedEncoding:
    image_path: str
    width: int
    height: int
    grid_h: int
    grid_w: int
    embeddings: np.ndarray  # (grid_h, grid_w, dim), float32 unit-norm
    linkage_matrix: np.ndarray  # scipy average-linkage merge tree
    model_id: str
    depth_grid: np.ndarray | None = None


@dataclass
class ComponentInfo:
    comp_id: str
    bbox_norm: tuple[float, float, float, float]
    centroid_norm: tuple[float, float]
    patch_count: int
    mask: np.ndarray  # bool (grid_h, grid_w)


@dataclass
class GroupInfo:
    group_id: str
    raw_label: int
    patch_count: int
    area_pct: float
    bbox_norm: tuple[float, float, float, float]
    centroid_norm: tuple[float, float]
    spatial_variance: float
    components: list[ComponentInfo]
    mask: np.ndarray  # bool (grid_h, grid_w)
    pooled_embedding: np.ndarray  # float32 unit-norm (dim,)
    children: list[str] = field(default_factory=list)
    matched_queries: list[str] = field(default_factory=list)
    depth_median: float | None = None
    depth_spread: float | None = None


@dataclass
class OcclusionHint:
    occluder_id: str
    occluded_group_id: str
    split_parts: tuple[str, str]
    reason: str


@dataclass
class HierarchyAnalysis:
    image_path: str
    width: int
    height: int
    grid_h: int
    grid_w: int
    encoder_model: str
    granularity: str
    distance_threshold: float
    groups: list[GroupInfo]
    occlusion_hints: list[OcclusionHint]
    detections: list[Detection]
    group_map: np.ndarray  # int32 (grid_h, grid_w) indexing into groups (0..K-1) or -1
    spotlight_ids: list[str] = field(default_factory=list)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "image_path": self.image_path,
            "resolution": [self.width, self.height],
            "patch_grid": [self.grid_w, self.grid_h],
            "encoder_model": self.encoder_model,
            "granularity": self.granularity,
            "group_count": len(self.groups),
            "spotlight_ids": self.spotlight_ids,
            "groups": [
                {
                    "id": g.group_id,
                    "area_pct": round(g.area_pct, 1),
                    "patches": g.patch_count,
                    "bbox_norm": [round(v, 3) for v in g.bbox_norm],
                    "centroid_norm": [round(v, 3) for v in g.centroid_norm],
                    "spatial_variance": round(g.spatial_variance, 4),
                    **(
                        {"parts": [c.comp_id for c in g.components]}
                        if len(g.components) > 1
                        else {}
                    ),
                    **({"children": g.children} if g.children else {}),
                    **({"matches": g.matched_queries} if g.matched_queries else {}),
                    **(
                        {
                            "depth_rel": round(g.depth_median, 3),
                            "depth_spread": round(g.depth_spread or 0.0, 3),
                        }
                        if g.depth_median is not None
                        else {}
                    ),
                }
                for g in self.groups
            ],
            "occlusion_hints": [
                {
                    "occluder": h.occluder_id,
                    "occluded": h.occluded_group_id,
                    "split_parts": list(h.split_parts),
                    "note": h.reason,
                }
                for h in self.occlusion_hints
            ],
            "detections": [
                {
                    "label": d.label,
                    "score": d.score,
                    "bbox_norm": [round(v, 3) for v in d.bbox_norm],
                }
                for d in self.detections
            ],
        }


def build_linkage(embeddings: np.ndarray) -> np.ndarray:
    """Build HiT-style average-linkage merge tree over cosine affinity."""
    flat = embeddings.reshape(-1, embeddings.shape[-1]).astype(np.float32)
    # Cosine distance = 1 - cosine_similarity, clipped to >= 0 for numerical stability
    dists = np.clip(pdist(flat, metric="cosine"), 0.0, 2.0)
    return linkage(dists, method="average")


def _mask_bbox_and_stats(
    mask: np.ndarray,
) -> tuple[tuple[float, float, float, float], tuple[float, float], float]:
    grid_h, grid_w = mask.shape
    ys, xs = np.nonzero(mask)
    x1 = float(xs.min()) / grid_w
    y1 = float(ys.min()) / grid_h
    x2 = float(xs.max() + 1) / grid_w
    y2 = float(ys.max() + 1) / grid_h

    cx = float(xs.mean() + 0.5) / grid_w
    cy = float(ys.mean() + 0.5) / grid_h
    var = float(((xs / grid_w - cx) ** 2 + (ys / grid_h - cy) ** 2).mean())
    return (x1, y1, x2, y2), (cx, cy), var


def _extract_components(
    group_id: str, mask: np.ndarray, min_comp_patches: int = 2
) -> list[ComponentInfo]:
    labeled, num = connected_components(mask)
    raw_comps: list[tuple[int, np.ndarray]] = []
    for cid in range(1, num + 1):
        cmask = labeled == cid
        count = int(cmask.sum())
        if count >= min_comp_patches:
            raw_comps.append((count, cmask))
    if not raw_comps:
        raw_comps.append((int(mask.sum()), mask))

    raw_comps.sort(key=lambda item: item[0], reverse=True)
    suffixes = "abcdefghijklmnopqrstuvwxyz"
    result: list[ComponentInfo] = []
    for idx, (count, cmask) in enumerate(raw_comps):
        bbox, centroid, _ = _mask_bbox_and_stats(cmask)
        comp_id = (
            group_id
            if len(raw_comps) == 1
            else f"{group_id}{suffixes[idx % len(suffixes)]}"
        )
        result.append(
            ComponentInfo(
                comp_id=comp_id,
                bbox_norm=bbox,
                centroid_norm=centroid,
                patch_count=count,
                mask=cmask,
            )
        )
    return result


def _detect_occlusions(
    groups: list[GroupInfo], group_map: np.ndarray
) -> list[OcclusionHint]:
    """Detect when a compact group interrupts the bridge between two split parts."""
    grid_h, grid_w = group_map.shape
    hints: list[OcclusionHint] = []
    seen: set[tuple[str, str]] = set()

    for g in groups:
        if len(g.components) < 2:
            continue
        # Inspect pairs of the top 3 largest components
        top_comps = g.components[:3]
        for i in range(len(top_comps)):
            for j in range(i + 1, len(top_comps)):
                c1, c2 = top_comps[i], top_comps[j]
                x1, y1 = c1.centroid_norm
                x2, y2 = c2.centroid_norm
                # Sample 16 points along the connecting segment
                ts = np.linspace(0.15, 0.85, 16)
                counts: dict[int, int] = {}
                for t in ts:
                    gx = min(grid_w - 1, max(0, int((x1 + t * (x2 - x1)) * grid_w)))
                    gy = min(grid_h - 1, max(0, int((y1 + t * (y2 - y1)) * grid_h)))
                    hit = int(group_map[gy, gx])
                    if hit >= 0 and groups[hit].group_id != g.group_id:
                        counts[hit] = counts.get(hit, 0) + 1
                if not counts:
                    continue
                best_idx, hit_count = max(counts.items(), key=lambda kv: kv[1])
                if hit_count < 4:
                    continue
                occluder = groups[best_idx]
                # Skip huge background spans as occluders
                if occluder.area_pct > 45.0:
                    continue
                key = (occluder.group_id, g.group_id)
                if key in seen:
                    continue
                seen.add(key)
                hints.append(
                    OcclusionHint(
                        occluder_id=occluder.group_id,
                        occluded_group_id=g.group_id,
                        split_parts=(c1.comp_id, c2.comp_id),
                        reason=(
                            f"{occluder.group_id} lies directly between "
                            f"{c1.comp_id} and {c2.comp_id}"
                        ),
                    )
                )
    return hints


def _box_overlap_ratio(
    mask: np.ndarray, bbox_norm: tuple[float, float, float, float]
) -> float:
    grid_h, grid_w = mask.shape
    x1, y1, x2, y2 = bbox_norm
    gx1 = max(0, int(np.floor(x1 * grid_w)))
    gy1 = max(0, int(np.floor(y1 * grid_h)))
    gx2 = min(grid_w, int(np.ceil(x2 * grid_w)))
    gy2 = min(grid_h, int(np.ceil(y2 * grid_h)))
    if gx2 <= gx1 or gy2 <= gy1:
        return 0.0
    sub = mask[gy1:gy2, gx1:gx2]
    inter = float(sub.sum())
    box_area = float((gx2 - gx1) * (gy2 - gy1))
    mask_area = float(mask.sum())
    if inter <= 0.0:
        return 0.0
    return max(inter / max(box_area, 1.0), inter / max(mask_area, 1.0))


def cut_hierarchy(
    cached: CachedEncoding,
    granularity: str = "medium",
    tau: float | None = None,
    detections: list[Detection] | None = None,
    max_groups: int = 24,
) -> HierarchyAnalysis:
    """Cut the cached average-linkage dendrogram at a granularity or affinity tau."""
    dist_thresh = (
        float(np.clip(1.0 - tau, 0.05, 0.95))
        if tau is not None
        else GRANULARITY_DISTANCE.get(granularity, GRANULARITY_DISTANCE["medium"])
    )
    labels_flat = fcluster(cached.linkage_matrix, t=dist_thresh, criterion="distance")
    label_grid = labels_flat.reshape(cached.grid_h, cached.grid_w)

    # Also compute a finer cut for parent->child reporting when not already fine
    child_grid: np.ndarray | None = None
    if dist_thresh > 0.25:
        fine_flat = fcluster(
            cached.linkage_matrix, t=max(0.18, dist_thresh - 0.12), criterion="distance"
        )
        child_grid = fine_flat.reshape(cached.grid_h, cached.grid_w)

    total_patches = cached.grid_h * cached.grid_w
    unique_labels, counts = np.unique(label_grid, return_counts=True)
    order = np.argsort(-counts)

    # Keep significant groups up to max_groups (drop 1-patch specks unless tiny image)
    min_patches = 2 if total_patches >= 64 else 1
    kept_labels = [
        int(unique_labels[i])
        for i in order
        if int(counts[i]) >= min_patches
    ][:max_groups]

    groups: list[GroupInfo] = []
    group_map = np.full((cached.grid_h, cached.grid_w), -1, dtype=np.int32)

    for idx, raw_lbl in enumerate(kept_labels):
        mask = label_grid == raw_lbl
        group_map[mask] = idx
        gid = f"G{idx + 1}"
        patch_count = int(mask.sum())
        area_pct = 100.0 * patch_count / total_patches
        bbox, centroid, var = _mask_bbox_and_stats(mask)
        comps = _extract_components(gid, mask)

        # Pooled unit-normalized feature vector (used for cross-view matching)
        vec = cached.embeddings[mask].mean(axis=0)
        norm = float(np.linalg.norm(vec))
        pooled = (vec / norm).astype(np.float32) if norm > 1e-6 else vec.astype(np.float32)

        children: list[str] = []
        if child_grid is not None:
            sub_vals, sub_counts = np.unique(child_grid[mask], return_counts=True)
            sig_subs = [int(v) for v, c in zip(sub_vals, sub_counts) if int(c) >= 2]
            if len(sig_subs) > 1:
                children = [f"{gid}.{k + 1}" for k in range(min(len(sig_subs), 6))]

        depth_median: float | None = None
        depth_spread: float | None = None
        if cached.depth_grid is not None:
            dvals = cached.depth_grid[mask]
            depth_median = float(np.median(dvals))
            q75, q25 = np.percentile(dvals, [75, 25])
            depth_spread = float(q75 - q25)

        groups.append(
            GroupInfo(
                group_id=gid,
                raw_label=raw_lbl,
                patch_count=patch_count,
                area_pct=area_pct,
                bbox_norm=bbox,
                centroid_norm=centroid,
                spatial_variance=var,
                components=comps,
                mask=mask,
                pooled_embedding=pooled,
                children=children,
                depth_median=depth_median,
                depth_spread=depth_spread,
            )
        )

    det_list = detections or []
    spotlight_ids: list[str] = []
    for det in det_list:
        for g in groups:
            overlap = _box_overlap_ratio(g.mask, det.bbox_norm)
            if overlap >= 0.35:
                tag = f"{det.label} ({det.score:.2f})"
                if tag not in g.matched_queries:
                    g.matched_queries.append(tag)
                if g.group_id not in spotlight_ids:
                    spotlight_ids.append(g.group_id)

    occlusions = _detect_occlusions(groups, group_map)

    return HierarchyAnalysis(
        image_path=cached.image_path,
        width=cached.width,
        height=cached.height,
        grid_h=cached.grid_h,
        grid_w=cached.grid_w,
        encoder_model=cached.model_id,
        granularity=granularity if tau is None else f"tau={tau:.2f}",
        distance_threshold=dist_thresh,
        groups=groups,
        occlusion_hints=occlusions,
        detections=det_list,
        group_map=group_map,
        spotlight_ids=spotlight_ids,
    )


def match_views(
    analyses: list[HierarchyAnalysis],
    similarity_threshold: float = 0.68,
) -> dict[str, Any]:
    """Match Stage-2 groups across camera views via cosine affinity of pooled vectors."""
    # Collect all candidate groups across views (skip giant >50% uniform backgrounds)
    entries: list[tuple[int, GroupInfo]] = []
    for v_idx, ana in enumerate(analyses):
        for g in ana.groups:
            if g.area_pct <= 55.0:
                entries.append((v_idx, g))

    if len(entries) < 2:
        return {"objects": [], "view_assignments": [{} for _ in analyses]}

    vecs = np.stack([g.pooled_embedding for _, g in entries], axis=0)
    sim_matrix = vecs @ vecs.T  # symmetric cosine affinity S_uv

    # Greedy cross-view grouping so each cluster merges matching objects across views
    assigned_cluster = [-1] * len(entries)
    clusters: list[list[int]] = []

    for i in range(len(entries)):
        if assigned_cluster[i] != -1:
            continue
        v_i, _ = entries[i]
        cluster = [i]
        used_views = {v_i}
        assigned_cluster[i] = len(clusters)

        # Find best match in every other view above similarity_threshold
        best_per_view: dict[int, tuple[float, int]] = {}
        for j in range(i + 1, len(entries)):
            if assigned_cluster[j] != -1:
                continue
            v_j, _ = entries[j]
            if v_j in used_views:
                continue
            score = float(sim_matrix[i, j])
            if score >= similarity_threshold:
                prev = best_per_view.get(v_j)
                if prev is None or score > prev[0]:
                    best_per_view[v_j] = (score, j)

        for v_j, (_, j) in best_per_view.items():
            cluster.append(j)
            used_views.add(v_j)
            assigned_cluster[j] = len(clusters)

        if len(cluster) >= 2:
            clusters.append(cluster)

    # Build consistent Obj-K assignments per view
    view_assignments: list[dict[str, str]] = [{} for _ in analyses]
    objects_summary: list[dict[str, Any]] = []

    for obj_idx, members in enumerate(clusters):
        obj_id = f"Obj-{obj_idx + 1}"
        views_seen: list[dict[str, Any]] = []
        sims: list[float] = []
        for idx_a in range(len(members)):
            for idx_b in range(idx_a + 1, len(members)):
                sims.append(float(sim_matrix[members[idx_a], members[idx_b]]))

        for m in members:
            v_idx, g = entries[m]
            view_assignments[v_idx][g.group_id] = obj_id
            cx, cy = g.centroid_norm
            horiz = "left" if cx < 0.35 else ("right" if cx > 0.65 else "center")
            views_seen.append(
                {
                    "view": v_idx + 1,
                    "group_id": g.group_id,
                    "position": horiz,
                    "centroid_norm": [round(cx, 3), round(cy, 3)],
                    "area_pct": round(g.area_pct, 1),
                }
            )
        objects_summary.append(
            {
                "object_id": obj_id,
                "mean_similarity": round(float(np.mean(sims)), 3) if sims else 1.0,
                "views": sorted(views_seen, key=lambda x: x["view"]),
            }
        )

    return {
        "view_count": len(analyses),
        "matched_object_count": len(objects_summary),
        "objects": objects_summary,
        "view_assignments": view_assignments,
    }
