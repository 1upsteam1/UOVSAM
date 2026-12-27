"""Frozen SigLIP2 recognition on prediction-derived RGB/masked crops."""

from __future__ import annotations

import math

import numpy as np
import torch
from PIL import Image
from pycocotools import mask as mask_utils
from torch.nn import functional as F


def choose_regions(overlaps, scores, threshold):
    """Reuse a representative only at direct high IoU, without transitive merging."""
    overlaps, scores = torch.as_tensor(overlaps).float(), torch.as_tensor(scores)
    if overlaps.shape != (len(scores), len(scores)) or not 0 < threshold <= 1:
        raise ValueError("invalid predicted-mask overlap matrix or threshold")
    assigned = torch.full((len(scores),), -1, dtype=torch.long)
    representatives = []
    for index in torch.argsort(scores, descending=True, stable=True).tolist():
        if assigned[index] >= 0:
            continue
        group = len(representatives)
        representatives.append(index)
        assigned[(assigned < 0) & (overlaps[index] >= threshold)] = group
        assigned[index] = group
    return torch.tensor(representatives, dtype=torch.long), assigned


def crop_rectangle(box, width, height, expansion=1.15, minimum=24):
    x, y, w, h = map(float, box)
    if not all(math.isfinite(v) for v in (x, y, w, h)) or w < 0 or h < 0:
        raise ValueError("invalid prediction box")
    cx, cy = x + w / 2, y + h / 2
    half_w, half_h = max(w * expansion, minimum) / 2, max(h * expansion, minimum) / 2
    left = max(0, min(width - 1, math.floor(cx - half_w)))
    top = max(0, min(height - 1, math.floor(cy - half_h)))
    right = min(width, max(left + 1, math.ceil(cx + half_w)))
    bottom = min(height, max(top + 1, math.ceil(cy + half_h)))
    return left, top, right, bottom


def region_views(image, record, expansion=1.15, minimum=24):
    """Natural context and masked foreground views; never use GT geometry."""
    binary = mask_utils.decode(record["segmentation"])
    if binary.shape != (image.height, image.width):
        raise ValueError("prediction mask does not match RGB dimensions")
    # Derive the crop from the actual predicted mask, not an unrelated detector box.
    box = mask_utils.toBbox(record["segmentation"])
    rectangle = crop_rectangle(box, image.width, image.height, expansion, minimum)
    natural = image.crop(rectangle)
    left, top, right, bottom = rectangle
    foreground = Image.fromarray(binary[top:bottom, left:right].astype(np.uint8) * 255)
    masked = Image.composite(
        natural, Image.new("RGB", natural.size, (128, 128, 128)), foreground
    )
    return (natural, masked), rectangle


class FrozenSiglip2:
    def __init__(self, model_dir, prompts, crop_batch):
        from transformers import AutoModel, AutoProcessor

        self.model = (
            AutoModel.from_pretrained(
                model_dir,
                local_files_only=True,
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
                trust_remote_code=False,
            )
            .cuda()
            .eval()
            .requires_grad_(False)
        )
        self.processor = AutoProcessor.from_pretrained(
            model_dir, local_files_only=True, use_fast=False
        )
        self.prompts = prompts
        flattened = [prompt for group in self.prompts for prompt in group]
        lengths = self.processor.tokenizer(flattened, padding=False, truncation=False)[
            "input_ids"
        ]
        if max(map(len, lengths)) > 64:
            raise ValueError("a semantic prompt exceeds SigLIP's 64-token context")
        self.max_prompt_tokens = max(map(len, lengths))
        parts = []
        with torch.inference_mode():
            for start in range(0, len(flattened), 64):
                inputs = self.processor(
                    text=flattened[start : start + 64],
                    padding="max_length",
                    max_length=64,
                    truncation=True,
                    return_tensors="pt",
                ).to("cuda")
                parts.append(
                    F.normalize(self.model.get_text_features(**inputs).float(), dim=-1)
                )
        text = torch.cat(parts).reshape(len(prompts), 3, -1)
        # Preserve the pretrained embedding space; no random feature projection.
        self.text = F.normalize(text.mean(1), dim=-1)
        self.scale = self.model.logit_scale.exp().float()
        self.bias = self.model.logit_bias.float()
        self.crop_batch = crop_batch

    @torch.inference_mode()
    def encode(self, crops):
        if not crops:
            raise ValueError("no region crops")
        parts, start = [], 0
        while start < len(crops):
            size = min(self.crop_batch, len(crops) - start)
            try:
                inputs = self.processor(
                    images=crops[start : start + size], return_tensors="pt"
                )
                pixels = inputs["pixel_values"].to("cuda", dtype=torch.bfloat16)
                features = F.normalize(
                    self.model.get_image_features(pixel_values=pixels).float(), dim=-1
                )
                parts.append(features.cpu())
                start += size
                del pixels, features, inputs
            except torch.OutOfMemoryError:
                if size == 1:
                    raise
                self.crop_batch = max(1, size // 2)
                torch.cuda.empty_cache()
        return torch.cat(parts)

    @torch.inference_mode()
    def logits(self, features):
        return (features.float().cuda() @ self.text.T * self.scale + self.bias).cpu()
