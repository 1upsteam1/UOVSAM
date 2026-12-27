"""Dataset lists, prediction storage and evaluation. No model imports."""

import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import ijson
import numpy as np
from PIL import Image
from pycocotools.coco import COCO

from .evaluation import confusion_matrix, evaluate_records, load_label, metrics

ROOT = Path(__file__).parent
SETTINGS = json.loads((ROOT / "settings.json").read_text())
DATASETS = tuple(SETTINGS["datasets"])


def configure(dataset):
    task = "ovis" if dataset == "MARIS" else "ovss"
    cfg = SimpleNamespace(
        task=task,
        dataset=dataset,
        **SETTINGS["shared"],
        **SETTINGS[task],
        **SETTINGS["datasets"].get(dataset, {}),
    )
    vocab = json.loads(
        (ROOT / "prompts" / f"{dataset}.json").read_text(encoding="utf-8")
    )
    n = len(vocab["names"])
    indices = {q["index"] for group in vocab["query_groups"] for q in group}
    if (
        indices != set(range(n))
        or len(vocab["anchors"]) != n
        or any(len(a) != 3 for a in vocab["anchors"])
    ):
        raise ValueError(f"Inconsistent vocabulary for {dataset}")
    return cfg, vocab


def rows(root, cfg, names, limit):
    """Return (output key, image path, expected size or mask path)."""
    if cfg.task == "ovis":
        root = root / "MARIS"
        path = root / "annotations/instances_val.json"
        with path.open("rb") as stream:
            categories = {
                int(c["id"]): c["name"] for c in ijson.items(stream, "categories.item")
            }
        if categories != dict(zip(cfg.category_ids, names, strict=True)):
            raise ValueError(
                "MARIS category mapping differs from the published vocabulary"
            )
        with path.open("rb") as stream:
            items = sorted(ijson.items(stream, "images.item"), key=lambda r: r["id"])
        pairs = [
            (int(x["id"]), root / "val" / x["file_name"], (x["width"], x["height"]))
            for x in items
        ]
    else:
        root = root / "UOVSBench"
        files = sorted((root / cfg.image_dir).glob("*" + cfg.image_suffix))
        pairs = [
            (x.stem, x, root / cfg.mask_dir / (x.stem + ".png"))
            for x in files
            if not (cfg.dataset == "AquaOV255" and x.stem == "Catfish_112")
        ]
    if len({row[0] for row in pairs}) != len(pairs):
        raise ValueError("Duplicate sample IDs")
    if limit is None and len(pairs) != cfg.images:
        raise ValueError(
            f"{cfg.dataset} expects {cfg.images} images, found {len(pairs)} in {root}"
        )
    if not pairs:
        raise FileNotFoundError(f"No images found in {root} for {cfg.dataset}")
    return pairs[:limit]


def prediction_path(folder, cfg, key):
    return folder / (f"{key:08d}.json.gz" if cfg.task == "ovis" else f"{key}.png")


def save_prediction(path, prediction):
    temporary = path.with_name(path.name + ".tmp")
    if path.suffix == ".gz":
        with gzip.open(temporary, "wt", compresslevel=3) as f:
            json.dump(prediction, f, allow_nan=False)
    else:
        Image.fromarray(prediction).save(temporary, format="PNG")
    temporary.replace(path)


def evaluate(root, folder, cfg, names, samples):
    if cfg.task == "ovss":
        n = len(names)
        matrix = np.zeros((n, n), dtype=np.int64)
        for key, _, target in samples:
            with Image.open(prediction_path(folder, cfg, key)) as image:
                matrix += confusion_matrix(
                    np.asarray(image), load_label(target, n, cfg.dataset), n
                )
        return dict(evaluated_images=len(samples), **metrics(matrix, names))

    annotations = root / "MARIS/annotations"
    with (annotations / "instances_train.json").open("rb") as f:
        train_names = {c["name"] for c in ijson.items(f, "categories.item")}
    # The official JSON can use strings for category IDs. Normalize in memory.
    gt = COCO()
    gt.dataset = json.loads((annotations / "instances_val.json").read_text())
    for cat in gt.dataset["categories"]:
        cat["id"] = int(cat["id"])
    for obj in gt.dataset["annotations"]:
        obj["category_id"] = int(obj["category_id"])
    gt.createIndex()
    records = []
    ids = []
    for key, _, _ in samples:
        ids.append(key)
        with gzip.open(prediction_path(folder, cfg, key), "rt") as f:
            rows = json.load(f)
        if any(r["image_id"] != key for r in rows):
            raise ValueError(f"Wrong image ID for {key}")
        records.extend(rows)
    return evaluate_records(gt, records, ids, train_names)
