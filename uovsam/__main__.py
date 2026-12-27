"""Run either main-table experiment with local datasets and frozen models."""

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from .benchmarks import (
    DATASETS,
    configure,
    evaluate,
    prediction_path,
    rows,
    save_prediction,
)


def infer(args, cfg, vocab, folder, samples):
    import sam3
    import torch

    from . import ovis, ovss
    from .proposals import SAM3
    from .regions import FrozenSiglip2

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError(
            "The reference configuration requires a BF16-capable CUDA GPU"
        )
    torch.manual_seed(cfg.seed)
    # Keep the TF32 policy enabled by the reference SAM3 builder on Ampere.
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    bpe = args.bpe or Path(sam3.__file__).parent / "assets/bpe_simple_vocab_16e6.txt.gz"
    sam = SAM3(args.models / "sam3/sam3.pt", bpe, vocab, cfg)
    siglip = FrozenSiglip2(
        args.models / "siglip2-so400m-patch14-384", vocab["anchors"], cfg.crop_batch
    )
    for key, path, target in tqdm(samples, desc=cfg.dataset):
        output = prediction_path(folder, cfg, key)
        if output.exists():
            continue
        with Image.open(path) as source:
            image = source.convert("RGB")
        if cfg.task == "ovis":
            if image.size != target:
                raise ValueError(f"Unexpected image size for {path}")
            result = ovis.predict(image, key, sam, siglip, cfg)
        else:
            result = ovss.predict(image, sam, siglip, cfg)
        save_prediction(output, result)


def run(args, dataset):
    cfg, vocab = configure(dataset)
    if args.query_chunk:
        cfg.query_chunk = args.query_chunk
    if args.crop_batch:
        cfg.crop_batch = args.crop_batch
    samples = rows(args.data_root, cfg, vocab["names"], args.limit)
    out = args.output / dataset
    folder = out / "predictions"
    metadata = out / "run.json"

    def digest(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()

    spec = {
        "settings": vars(cfg),
        "samples": len(samples),
        "sample_ids_sha256": digest([r[0] for r in samples]),
        "vocabulary_sha256": digest(vocab),
    }
    if metadata.exists():
        if json.loads(metadata.read_text()) != spec:
            raise ValueError(
                f"Run settings have changed. Choose a fresh --output directory for {dataset}."
            )
        if not (args.resume or args.evaluate_only):
            raise FileExistsError(
                f"{out} already exists. Use --resume or a fresh --output directory."
            )
    elif args.evaluate_only:
        raise FileNotFoundError(metadata)
    else:
        folder.mkdir(parents=True, exist_ok=False)
        metadata.write_text(json.dumps(spec, indent=2) + "\n")
    if not args.evaluate_only:
        infer(args, cfg, vocab, folder, samples)
    if args.predict_only:
        return
    report = evaluate(args.data_root, folder, cfg, vocab["names"], samples)
    (out / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    if cfg.task == "ovis":
        summary = {
            split: {key: values[key] for key in ("mAP", "AP50", "AP75")}
            for split, values in report["metrics"].items()
        }
    else:
        summary = {k: report[k] for k in ("mIoU", "mAcc", "aAcc")}
    print(dataset, len(samples), "images", summary, flush=True)
    return report.get("mIoU")


def main():
    parser = argparse.ArgumentParser(prog="python -m uovsam", description=__doc__)
    parser.add_argument("task", choices=["ovis", "ovss"])
    parser.add_argument(
        "--dataset", choices=DATASETS, help="OVSS subset (default: all six)"
    )
    parser.add_argument("--data-root", type=Path, default=Path("datasets"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument(
        "--bpe", type=Path, help="Override the SAM3 tokenizer vocabulary"
    )
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--limit", type=int, help="First N images per dataset for a smoke test"
    )
    parser.add_argument(
        "--query-chunk", type=int, help="SAM3 queries per batch (default: 32)"
    )
    parser.add_argument(
        "--crop-batch", type=int, help="SigLIP2 crops per batch (default: 32)"
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse completed predictions for the same run",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--predict-only", action="store_true")
    mode.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    if args.task == "ovis" and args.dataset:
        parser.error("--dataset applies only to ovss")
    if any(
        x is not None and x < 1 for x in (args.limit, args.query_chunk, args.crop_batch)
    ):
        parser.error("Batch sizes and image limits must be positive")
    datasets = (
        ["MARIS"]
        if args.task == "ovis"
        else ([args.dataset] if args.dataset else DATASETS)
    )
    scores = {name: run(args, name) for name in datasets}
    if len(scores) == 6 and all(x is not None for x in scores.values()):
        scores["mean_mIoU"] = sum(scores.values()) / 6
        (args.output / "ovss.json").write_text(json.dumps(scores, indent=2) + "\n")
        print(scores)


if __name__ == "__main__":
    main()
