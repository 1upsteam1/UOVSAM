"""CPU checks using tiny synthetic inputs. No weights or datasets required."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from uovsam.benchmarks import DATASETS, configure
from uovsam.evaluation import confusion_matrix, load_label, metrics
from uovsam.ovis import soft_duplicate_scores
from uovsam.ovss import (
    fuse,
    local_evidence,
    local_rectangles,
    region_distribution,
    sample_mask_rows,
    select_candidates,
)
from uovsam.proposals import encode_masks, joint_scores, segearth_maps


class PipelineTests(unittest.TestCase):
    def test_main_table_vocabulary(self):
        sizes = {
            "MARIS": (115, 115),
            "DUT-USEG": (4, 12),
            "MAS3K": (37, 91),
            "SUIM": (7, 57),
            "USIS10K": (7, 24),
            "USIS16K": (158, 447),
            "AquaOV255": (254, 720),
        }
        self.assertEqual(set(DATASETS), set(sizes) - {"MARIS"})
        for dataset, expected in sizes.items():
            cfg, v = configure(dataset)
            self.assertEqual(
                (len(v["names"]), sum(map(len, v["query_groups"]))), expected
            )
            self.assertTrue(all(len(a) == 3 and all(a) for a in v["anchors"]))
            if cfg.task == "ovis":
                self.assertEqual(len(set(cfg.category_ids)), 115)

    def test_same_class_decay(self):
        scores = torch.tensor([1.0, 0.8, 0.7, 0.6])
        overlaps = torch.tensor(
            [
                [1.0, 0.85, 0.9, 0.84],
                [0.85, 1.0, 0.1, 0.1],
                [0.9, 0.1, 1.0, 0.1],
                [0.84, 0.1, 0.1, 1.0],
            ]
        )
        result = soft_duplicate_scores(scores, torch.tensor([1, 1, 2, 1]), overlaps)
        torch.testing.assert_close(result, torch.tensor([1.0, 0.4, 0.7, 0.6]))

    def test_dense_presence(self):
        output = {
            "pred_logits": torch.zeros(1, 1, 1),
            "presence_logit_dec": torch.zeros(1),
            "semantic_seg": torch.zeros(1, 1, 1, 1),
            "pred_masks": torch.ones(1, 1, 1, 1),
        }
        torch.testing.assert_close(joint_scores(output), torch.tensor([[0.25]]))
        torch.testing.assert_close(
            segearth_maps(output, 2, 2), torch.full((1, 2, 2), 0.25)
        )

    def test_candidates(self):
        cfg, _ = configure("DUT-USEG")
        masks = torch.tensor(
            [[[1.0, -1.0]], [[1.0, -1.0]], [[-1.0, 1.0]], [[-1.0, -1.0]]]
        )
        rles = encode_masks(masks, 1, 2)
        native = np.array([0.8, 0.7, 0.2, 0.9])
        self.assertEqual(select_candidates(rles, native, cfg), [0])
        self.assertEqual(
            select_candidates(rles, native, cfg, np.array([0.1, 0.2, 0.9, 0.7])), [1]
        )

    def test_pixel_voting_and_fallback(self):
        m = torch.tensor([[1.0, 0.5], [0.75, 0.1]])
        fallback = torch.tensor([[0.8, 0.9], [0.2, 0.1]])
        output = region_distribution(
            m, torch.tensor([0.75, 1.0]), torch.eye(2), fallback
        )
        torch.testing.assert_close(output, torch.tensor([[0.5, 0.9], [0.5, 0.1]]))
        torch.testing.assert_close(fuse(output, None, 0.0), output)
        torch.testing.assert_close(
            fuse(output, 1 - output, 0.5), torch.full_like(output, 0.5)
        )

    def test_local_grid_and_stripes(self):
        rects = local_rectangles(60, 40, [3, 6], 2.0)
        self.assertEqual(len(rects), 45)
        p = local_evidence(torch.tensor([[0.6, 0.4]]).repeat(45, 1), rects, 40, 60, 12)
        torch.testing.assert_close(p[0], torch.full_like(p[0], 0.6))
        logits = torch.linspace(-1, 1, 24).reshape(2, 3, 4)
        expected = F.interpolate(
            logits[None], (7, 9), mode="bilinear", align_corners=False
        )[0].sigmoid()
        actual = torch.cat(
            [sample_mask_rows(logits, 7, 9, i, j) for i, j in [(0, 4), (4, 7)]], dim=1
        )
        torch.testing.assert_close(actual, expected)

    def test_ignore_and_correction(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "Lanternfish_002.png"
            Image.fromarray(np.array([[254, 65535]], dtype=np.uint16)).save(path)
            label = load_label(path, 254, "AquaOV255")
            np.testing.assert_array_equal(label, [[206, 255]])
            with Image.open(path) as image:
                self.assertEqual(image.getpixel((0, 0)), 254)
        matrix = confusion_matrix(np.array([[0, 1, 0]]), np.array([[0, 0, 255]]), 2)
        result = metrics(matrix, ["a", "b"])
        self.assertEqual(result["mIoU"], 25.0)
        self.assertEqual(result["valid_pixels"], 2)
