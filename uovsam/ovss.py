"""UOVSBench region voting, local crop completion and contextual fusion."""

import math

import numpy as np
import torch
from pycocotools import mask as mask_utils
from torch.nn import functional as F

from .regions import region_views


def normalize_evidence(values):
    """Normalize over classes; zero evidence is uniform, never background/ignore."""
    values = values.float().clamp_min(0)
    total = values.sum(0, keepdim=True)
    return torch.where(
        total > 1e-12,
        values / total.clamp_min(1e-12),
        torch.full_like(values, 1 / values.shape[0]),
    )


def local_rectangles(width, height, grids, expansion):
    rectangles = []
    for size in grids:
        for y in range(size):
            for x in range(size):
                cx, cy = (x + 0.5) * width / size, (y + 0.5) * height / size
                rx, ry = expansion * width / size / 2, expansion * height / size / 2
                rectangles.append(
                    (
                        max(0, math.floor(cx - rx)),
                        max(0, math.floor(cy - ry)),
                        min(width, math.ceil(cx + rx)),
                        min(height, math.ceil(cy + ry)),
                    )
                )
    return rectangles


def local_evidence(probabilities, rectangles, height, width, side):
    """Tent-weighted overlapping local classifications, without whole-image GT."""
    device = probabilities.device
    yy = (torch.arange(side, device=device) + 0.5) * height / side
    xx = (torch.arange(side, device=device) + 0.5) * width / side
    result = torch.zeros((probabilities.shape[1], side, side), device=device)
    count = torch.zeros((side, side), device=device)
    for scores, (left, top, right, bottom) in zip(probabilities, rectangles):
        wx = (
            1 - (xx - (left + right) / 2).abs() / max((right - left) / 2, 0.5)
        ).clamp_min(0)
        wy = (
            1 - (yy - (top + bottom) / 2).abs() / max((bottom - top) / 2, 0.5)
        ).clamp_min(0)
        weight = wy[:, None] * wx[None, :]
        result += scores[:, None, None] * weight
        count += weight
    return normalize_evidence(result / count.clamp_min(1e-8))


def sample_mask_rows(logits, height, width, top, bottom):
    """Equivalent to interpolate(logits, original_size, align_corners=False).

    Treat regions as channels, sample only a stripe, and sigmoid AFTER resizing.
    Avoid allocating an N x C x H x W intermediate or all full-size masks.
    """
    dtype, device = torch.float32, logits.device
    y = (torch.arange(top, bottom, device=device, dtype=dtype) + 0.5) * (2 / height) - 1
    x = (torch.arange(width, device=device, dtype=dtype) + 0.5) * (2 / width) - 1
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    grid = torch.stack((xx, yy), -1)[None]
    return F.grid_sample(
        logits.float()[None],
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    )[0].sigmoid()


def select_candidates(rles, native, cfg, priority=None):
    """Filter by native score and area, then apply class-agnostic mask NMS."""
    areas = mask_utils.area(rles)
    order = np.argsort(-(native if priority is None else priority), kind="stable")
    kept = []
    for i in order.tolist():
        if native[i] < cfg.threshold or not areas[i]:
            continue
        if kept:
            iou = mask_utils.iou([rles[i]], [rles[j] for j in kept], [0] * len(kept))
            if iou.max() >= cfg.candidate_iou:
                continue
        kept.append(i)
        if len(kept) == cfg.candidate_limit:
            break
    return kept


def region_distribution(masks, native, probabilities, fallback):
    if not len(masks):
        return fallback
    weights = masks * (masks > 0.5) * native[:, None]
    region = normalize_evidence(probabilities.T @ weights)
    return torch.where((weights.sum(0) > 1e-8)[None], region, fallback)


def fuse(region, dense, weight):
    if weight == 0:
        return region
    d = dense.clamp_min(1e-6).log()
    r = region.clamp_min(1e-6).log()
    return (weight * d + (1 - weight) * r).softmax(0)


def probabilities(features, siglip, temperature):
    return ((features.float() @ siglip.text.T) * siglip.scale / temperature).softmax(-1)


def recognize(image, pool, siglip, cfg):
    rles = pool["rles"]
    native = pool["scores"].cpu().numpy()
    kept = select_candidates(rles, native, cfg)
    cache = {}

    def encode(indices):
        # All masks here share a canvas, so the RLE counts identify identical crops.
        unique = {}
        for i in indices:
            key = rles[i]["counts"]
            if key not in cache:
                unique.setdefault(key, rles[i])
        if not unique:
            return
        crops = []
        for mask in unique.values():
            views, _ = region_views(
                image, {"segmentation": mask}, cfg.crop_expansion, cfg.crop_min_side
            )
            crops.extend(views)
        features = siglip.encode(crops).cuda().reshape(len(unique), 2, -1)
        rgb = probabilities(features[:, 0], siglip, cfg.temperature)
        masked = probabilities(features[:, 1], siglip, cfg.temperature)
        cache.update(zip(unique, (rgb + masked) / 2, strict=True))

    encode(kept)
    if cfg.rank == "siglip":
        # DUT-USEG reranks the full pool, including previously suppressed regions.
        encode(np.flatnonzero(mask_utils.area(rles)))
        peaks = {k: float(v.max()) for k, v in cache.items()}
        priority = np.array([peaks.get(m["counts"], 0.0) for m in rles])
        kept = select_candidates(rles, native, cfg, priority)
    p = torch.stack([cache[rles[i]["counts"]] for i in kept]) if kept else None
    return kept, p


@torch.inference_mode()
def predict(image, sam, siglip, cfg):
    pool, dense = sam(image)
    w, h = image.size
    rects = local_rectangles(w, h, cfg.grid_sizes, cfg.grid_window_expansion)
    # The global crop preserves the reference batch layout. Only local crops vote.
    features = siglip.encode([image, *[image.crop(box) for box in rects]])[1:].cuda()
    local = local_evidence(
        probabilities(features, siglip, cfg.temperature),
        rects,
        h,
        w,
        cfg.local_map_side,
    )
    kept, p = recognize(image, pool, siglip, cfg)
    local = F.interpolate(local[None], (h, w), mode="bilinear", align_corners=False)[
        0
    ].cpu()
    output = np.empty((h, w), np.uint8)
    for top in range(0, h, cfg.tile_rows):
        bottom = min(h, top + cfg.tile_rows)
        masks = sample_mask_rows(pool["masks"], h, w, top, bottom).flatten(1)[kept]
        fallback = normalize_evidence(local[:, top:bottom].flatten(1).cuda())
        region = region_distribution(masks, pool["scores"][kept], p, fallback)
        pixel = (
            normalize_evidence(dense[:, top:bottom].flatten(1))
            if dense is not None
            else None
        )
        values = fuse(region, pixel, cfg.dense_weight)
        output[top:bottom] = values.argmax(0).reshape(bottom - top, w).cpu().numpy()
    return output
