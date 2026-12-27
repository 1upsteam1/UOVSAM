"""MARIS instance relabeling, joint scoring and same-class priority decay."""

import numpy as np
import torch
from pycocotools import mask as mask_utils

from .regions import choose_regions, region_views


def soft_duplicate_scores(scores, categories, overlaps, threshold=0.85, decay=0.5):
    result = scores.clone()
    active = torch.ones(len(scores), device=scores.device, dtype=torch.bool)
    for _ in range(len(scores)):
        best = int(result.masked_fill(~active, -1).argmax())
        active[best] = False
        duplicates = (
            active & (categories == categories[best]) & (overlaps[best] >= threshold)
        )
        result[duplicates] *= decay
    return result


@torch.inference_mode()
def predict(image, image_id, sam, siglip, cfg):
    from sam3.model.box_ops import box_cxcywh_to_xyxy

    pool, _ = sam(image)
    n = cfg.candidate_budget
    rles = pool["rles"][:n]
    native = pool["scores"][:n].cpu().double()
    overlaps = torch.from_numpy(
        np.asarray(mask_utils.iou(rles, rles, [0] * len(rles)), dtype=np.float32)
    )
    reps, assigned = choose_regions(overlaps, native, 1.0)
    crops = []
    for i in reps.tolist():
        views, _ = region_views(
            image, {"segmentation": rles[i]}, cfg.crop_expansion, cfg.crop_min_side
        )
        crops.extend(views)
    # Preserve the paired batch layout. Only the RGB logits enter OVIS.
    logits = siglip.logits(siglip.encode(crops)).reshape(-1, 2, len(cfg.category_ids))[
        assigned, 0
    ]
    labels = torch.tensor(cfg.category_ids)[logits.argmax(-1)]
    peak = logits.softmax(-1).max(-1).values.double()
    scores = soft_duplicate_scores(
        native * peak, labels, overlaps, cfg.duplicate_iou, cfg.duplicate_decay
    )
    boxes = box_cxcywh_to_xyxy(pool["boxes"][:n].float()).cpu() * torch.tensor(
        [image.width, image.height] * 2
    )
    boxes[:, 2:] -= boxes[:, :2]
    return [
        dict(
            image_id=image_id,
            category_id=int(label),
            bbox=box.tolist(),
            segmentation=rle,
            score=float(score),
        )
        for box, rle, label, score in zip(boxes, rles, labels, scores, strict=True)
    ]
