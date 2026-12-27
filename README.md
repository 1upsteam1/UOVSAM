# UOVSAM

**Unifying Training-Free Underwater Open-Vocabulary Segmentation with SAM3**

UOVSAM takes an underwater image and a list of category names as input. It can identify individual objects with labeled masks or assign a category to every pixel. Both tasks use frozen SAM3 and SigLIP2 models without additional training.

> **Code availability**  
> We will release the implementation in this repository.

## How it works

A text prompt can help SAM3 trace an object's outline even when the prompt names the wrong species. UOVSAM separates finding a region from deciding what it contains. For each candidate mask, SigLIP2 compares the image crop with descriptions of **every category in the vocabulary**. This lets UOVSAM revise the label while preserving the mask.

The two tasks use the same regional predictions in different ways.

- **Instance segmentation** assigns each mask its most likely category and ranks it using both SAM3 confidence and the category probability. After selecting a mask, UOVSAM lowers the scores of highly overlapping masks with the same predicted label to reduce duplicate detections.
- **Semantic segmentation** lets overlapping regions vote on each pixel using their full category distributions. Local image crops supply predictions for uncovered pixels. The method can also incorporate pixel predictions from SAM3.

## Evaluation

| Task | Benchmark | Primary metric |
| --- | --- | --- |
| Open-vocabulary instance segmentation (OVIS) | MARIS | Mask mAP |
| Open-vocabulary semantic segmentation (OVSS) | UOVSBench | Mean IoU |

The six UOVSBench datasets are DUT-USEG, MAS3K, SUIM, USIS10K, USIS16K, and AquaOV255.
