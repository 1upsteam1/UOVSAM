"""MARIS mask AP and dataset-level semantic confusion matrices."""

import contextlib
import io

import numpy as np
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

GROUPS = ("Intersection", "Open-Vocabulary", "Overall")


def mean_valid(values):
    valid = values[values >= 0]
    return float(valid.mean() * 100) if len(valid) else None


def summarize(evaluator, indices):
    precision = np.take(evaluator.eval["precision"], indices, axis=2)
    recall = np.take(evaluator.eval["recall"], indices, axis=1)
    return {
        "mAP": mean_valid(precision[:, :, :, 0, -1]),
        "AP50": mean_valid(precision[0, :, :, 0, -1]),
        "AP75": mean_valid(precision[5, :, :, 0, -1]),
        **{
            key: mean_valid(precision[:, :, :, area, -1])
            for key, area in (("APs", 1), ("APm", 2), ("APl", 3))
        },
        **{
            f"AR@{limit}": mean_valid(recall[:, :, 0, index])
            for index, limit in enumerate(evaluator.params.maxDets)
        },
        **{
            key: mean_valid(recall[:, :, area, -1])
            for key, area in (("ARs", 1), ("ARm", 2), ("ARl", 3))
        },
        "Recall50@100": mean_valid(recall[0, :, 0, -1]),
        "Recall75@100": mean_valid(recall[5, :, 0, -1]),
    }


def evaluate_records(gt, records, image_ids, train_names):
    with contextlib.redirect_stdout(io.StringIO()):
        if records:
            detections = gt.loadRes(records)
        else:
            detections = COCO()
            detections.dataset = {
                "images": list(gt.imgs.values()),
                "categories": list(gt.cats.values()),
                "annotations": [],
            }
            detections.createIndex()
        evaluator = COCOeval(gt, detections, "segm")
        evaluator.params.imgIds = sorted(image_ids)
        evaluator.params.catIds = sorted(gt.cats)
        evaluator.evaluate()
        evaluator.accumulate()
    categories = [gt.cats[int(category)] for category in evaluator.params.catIds]
    groups = {
        "Intersection": [
            index
            for index, category in enumerate(categories)
            if category["name"] in train_names
        ],
        "Open-Vocabulary": [
            index
            for index, category in enumerate(categories)
            if category["name"] not in train_names
        ],
        "Overall": list(range(len(categories))),
    }
    if tuple(len(groups[name]) for name in GROUPS) != (41, 74, 115):
        raise ValueError("expected the official MARIS 41/74/115 split")
    classes = [
        {
            "category_id": int(category["id"]),
            "name": category["name"],
            **summarize(evaluator, [index]),
        }
        for index, category in enumerate(categories)
    ]
    return {
        "metrics": {
            name: summarize(evaluator, indices) for name, indices in groups.items()
        },
        "classes": classes,
        "prediction_count": len(records),
        "evaluated_images": len(image_ids),
    }


def load_label(path, classes, dataset):
    with Image.open(path) as image:
        label = np.array(image).astype(np.int64)
    if label.ndim != 2:
        raise ValueError(f"Not a single-channel semantic mask: {path}")
    # Apply the published AquaOV255 corrections in memory.
    if dataset == "AquaOV255" and path.stem in {
        "Lanternfish_001",
        "Lanternfish_002",
        "Lanternfish_003",
    }:
        label[label == 254] = 206
    label[label == 65535] = 255
    if np.any((label != 255) & ((label < 0) | (label >= classes))):
        raise ValueError(f"Invalid semantic class IDs: {path}")
    return label


def confusion_matrix(prediction, target, classes):
    prediction, target = np.asarray(prediction), np.asarray(target)
    if prediction.shape != target.shape or target.ndim != 2:
        raise ValueError("Prediction and GT dimensions differ")
    # Even at ignored GT pixels, predictions must be actual vocabulary labels.
    if np.any((prediction < 0) | (prediction >= classes)):
        raise ValueError("Invalid prediction: abstention/ignore is not permitted")
    valid = target != 255
    if np.any((target[valid] < 0) | (target[valid] >= classes)):
        raise ValueError("Invalid target IDs")
    keys = target[valid].astype(np.int64) * classes + prediction[valid]
    return np.bincount(keys, minlength=classes * classes).reshape(classes, classes)


def metrics(matrix, names):
    matrix = np.asarray(matrix, dtype=np.int64)
    tp = np.diag(matrix).astype(np.float64)
    gt, pred = matrix.sum(1), matrix.sum(0)
    union = gt + pred - tp
    iou = np.divide(tp, union, out=np.full(len(names), np.nan), where=union > 0)
    acc = np.divide(tp, gt, out=np.full(len(names), np.nan), where=gt > 0)

    def finite(value):
        return float(value * 100) if np.isfinite(value) else None

    return {
        "mIoU": finite(np.nanmean(iou)) if np.isfinite(iou).any() else None,
        "mAcc": finite(np.nanmean(acc)) if np.isfinite(acc).any() else None,
        "aAcc": float(tp.sum() / gt.sum() * 100) if gt.sum() else None,
        "valid_pixels": int(gt.sum()),
        "per_class": [
            {
                "id": i,
                "name": name,
                "IoU": finite(iou[i]),
                "accuracy": finite(acc[i]),
                "gt_pixels": int(gt[i]),
                "pred_pixels": int(pred[i]),
            }
            for i, name in enumerate(names)
        ],
    }
