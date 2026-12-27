"""Shared SAM3 image encoding, batched grounding and dense responses."""

import numpy as np
import torch
from pycocotools import mask as mask_utils
from torch.nn import functional as F


def joint_scores(output):
    return (
        output["pred_logits"].float().squeeze(-1).sigmoid()
        * output["presence_logit_dec"].float().reshape(-1, 1).sigmoid()
    )


def encode_masks(masks, height, width, chunk_size=8):
    rles = []
    for start in range(0, len(masks), chunk_size):
        logits = F.interpolate(
            masks[start : start + chunk_size, None],
            (height, width),
            mode="bilinear",
            align_corners=False,
        )[:, 0]
        binary = (logits > 0).permute(1, 2, 0).cpu().numpy().astype(np.uint8)
        rles.extend(mask_utils.encode(np.asfortranarray(binary)))
    return [
        {"size": row["size"], "counts": row["counts"].decode("utf-8")} for row in rles
    ]


def segearth_maps(outputs, height, width, confidence_threshold=0.5, mask_chunk=8):
    """SegEarth-OV3 response construction, preserving score semantics.

    q = sigmoid(object_logit) * sigmoid(presence_logit)
    instance = max_i(q_i * sigmoid(resize(mask_logit_i))), q_i > 0.5
    final = max(instance, sigmoid(resize(semantic_logit))) * presence

    The released processor's object_score is already presence-weighted. The
    additional final presence factor is intentional code fidelity, not a fix.
    Resize precedes sigmoid, and max follows resize (neither commutes).
    """
    object_prob = outputs["pred_logits"].sigmoid().squeeze(-1)
    presence = outputs["presence_logit_dec"].sigmoid().reshape(-1)
    joint = object_prob * presence[:, None]
    maps = []
    for category in range(len(joint)):
        semantic = F.interpolate(
            outputs["semantic_seg"][category : category + 1],
            (height, width),
            mode="bilinear",
            align_corners=False,
        ).sigmoid()[0, 0]
        keep = joint[category] > confidence_threshold
        masks, scores = outputs["pred_masks"][category][keep], joint[category][keep]
        instance = torch.zeros(
            (height, width), device=masks.device, dtype=torch.float32
        )
        for start in range(0, len(scores), mask_chunk):
            resized = F.interpolate(
                masks[start : start + mask_chunk, None],
                (height, width),
                mode="bilinear",
                align_corners=False,
            ).sigmoid()[:, 0]
            weighted = resized * scores[start : start + mask_chunk, None, None]
            instance = torch.maximum(instance, weighted.amax(0))
        maps.append(torch.maximum(instance, semantic) * presence[category])

    result = torch.stack(maps)
    if not torch.isfinite(result).all() or (result < 0).any() or (result > 1).any():
        raise ValueError("Invalid SegEarth probability map")
    return result


class SAM3:
    """Encode each image once and process its vocabulary in query batches."""

    def __init__(self, checkpoint, bpe, vocabulary, cfg):
        from sam3.model_builder import build_sam3_image_model

        self.cfg = cfg
        self.model = (
            build_sam3_image_model(
                checkpoint_path=str(checkpoint),
                bpe_path=str(bpe),
                device="cpu",
                eval_mode=True,
                load_from_HF=False,
            )
            .requires_grad_(False)
            .cuda()
            .eval()
        )
        self.groups = []
        self.classes = len(vocabulary["names"])
        # Padding depends on the batch. Keep official names and aliases separate.
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for group in vocabulary["query_groups"]:
                text = self.model.backbone.forward_text(
                    [q["query"] for q in group], device="cuda"
                )
                self.groups.append((text, [q["index"] for q in group]))

    def _ground(self, visual, text, start, count, pool, dense, labels, image):
        from sam3.model.data_misc import FindStage

        find = FindStage(
            img_ids=torch.zeros(count, device="cuda", dtype=torch.long),
            text_ids=torch.arange(start, start + count, device="cuda"),
            input_boxes=None,
            input_boxes_mask=None,
            input_boxes_label=None,
            input_points=None,
            input_points_mask=None,
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = self.model.forward_grounding(
                {**visual, **text}, find, None, self.model._get_dummy_prompt(count)
            )
        # Dense fusion sees the full query response before proposal filtering.
        if dense is not None:
            maps = segearth_maps(
                out,
                image.height,
                image.width,
                self.cfg.dense_threshold,
                self.cfg.mask_chunk,
            )
            for i, label in enumerate(labels[start : start + count]):
                torch.maximum(dense[label], maps[i], out=dense[label])

        scores = joint_scores(out).flatten()
        ids = torch.argsort(scores, descending=True, stable=True)[
            : self.cfg.native_pool
        ]
        part = {"scores": scores[ids], "masks": out["pred_masks"].flatten(0, 1)[ids]}
        if self.cfg.task == "ovis":
            part["boxes"] = out["pred_boxes"].flatten(0, 1)[ids]
        if pool is not None:
            part = {k: torch.cat((pool[k], v)) for k, v in part.items()}
        keep = torch.argsort(part["scores"], descending=True, stable=True)[
            : self.cfg.native_pool
        ]
        return {k: v[keep] for k, v in part.items()}

    @torch.inference_mode()
    def __call__(self, image):
        from torchvision.transforms import functional as TF

        cfg = self.cfg
        value = TF.normalize(
            TF.to_tensor(TF.resize(image, [cfg.resolution] * 2)), [0.5] * 3, [0.5] * 3
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            visual = self.model.backbone.forward_image(value.cuda()[None])
        dense = None
        if cfg.task == "ovss" and cfg.dense_weight > 0:
            dense = torch.zeros(
                (self.classes, image.height, image.width), device="cuda"
            )
        pool = None
        for text, labels in self.groups:
            for start in range(0, len(labels), cfg.query_chunk):
                count = min(cfg.query_chunk, len(labels) - start)
                pool = self._ground(
                    visual, text, start, count, pool, dense, labels, image
                )
        pool["rles"] = encode_masks(
            pool["masks"], image.height, image.width, cfg.mask_chunk
        )
        return pool, dense
