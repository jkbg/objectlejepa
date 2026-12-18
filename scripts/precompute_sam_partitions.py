"""Precompute SAM 2 partition masks for COCO images.

The main Object-LeJEPA config uses a single SAM partition from a 16x16 grid of
prompt points. Writes one .npy per COCO image_id at the *original* image
resolution:
    {out_dir}_lev{pps}/{split}/{image_id:012d}.npy
Shape (H, W) uint16. Pixel value = segment id (1..K), 0 = uncovered; overlapping
SAM masks are flattened largest-first so smaller, more salient regions win.

Existing files are skipped (nothing is overwritten) unless --overwrite is passed.
Passing several `--points-per-side` values writes an independent partition per
value to its own `_lev{pps}` directory, so the levels never overwrite each other.

Weights are pulled from the Hugging Face Hub on first use and cached under
~/.cache/huggingface/. Override the model via --model-id.

Example (single GPU, the paper's 16x16 grid — writes sam_partitions_lev16/):
    python -m scripts.precompute_sam_partitions \\
        --split train2017 \\
        --coco-root /path/to/COCO \\
        --points-per-side 16 \\
        --out-dir /path/to/sam_partitions

Sharding across N GPUs: launch N processes with --num-shards N --shard-idx 0..N-1.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pycocotools.coco import COCO
from tqdm import tqdm

from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator


import os

DEFAULT_COCO_ROOT = os.environ.get("COCO_ROOT", "/path/to/COCO")
DEFAULT_MODEL_ID = "facebook/sam2.1-hiera-large"
DEFAULT_OUT_DIR = os.environ.get("SAM_OUT_DIR", "/path/to/sam_partitions")


def flatten_masks(masks, h, w):
    """Flatten SAM AMG masks into a single uint16 id map.

    Paint largest area first so smaller masks overwrite. Uncovered pixels = 0.
    """
    out = np.zeros((h, w), dtype=np.uint16)
    ordered = sorted(masks, key=lambda m: int(m["area"]), reverse=True)
    if len(ordered) > 65534:
        raise RuntimeError(f"too many masks ({len(ordered)}) for uint16")
    for i, m in enumerate(ordered, start=1):
        seg = m["segmentation"]
        out[seg] = i
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="train2017", choices=["train2017", "val2017", "unlabeled2017"])
    p.add_argument("--coco-root", default=DEFAULT_COCO_ROOT)
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    p.add_argument("--model-id", default=DEFAULT_MODEL_ID,
                   help="HF Hub model id; weights downloaded + cached on first use")
    p.add_argument("--device", default="cuda")
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--points-per-side", type=int, nargs="+", default=[16],
                   help="SAM prompt-point grid density (low=broad, high=fine). "
                        "The paper uses a single 16x16 grid (default). Passing "
                        "several values writes one partition per value.")
    p.add_argument("--pred-iou-thresh", type=float, default=0.8)
    p.add_argument("--stability-score-thresh", type=float, default=0.92)
    p.add_argument("--min-mask-region-area", type=int, default=0)
    p.add_argument("--points-per-batch", type=int, default=256,
                   help="SAM decoder batch size; 256 fits A6000/A100 48GB+ comfortably")
    args = p.parse_args()

    assert 0 <= args.shard_idx < args.num_shards

    coco_root = Path(args.coco_root)
    ann_file = coco_root / "annotations" / f"instances_{args.split}.json"
    if not ann_file.exists():
        # Unlabeled splits ship only image_info_*.json (image list, no annotations).
        ann_file = coco_root / "annotations" / f"image_info_{args.split}.json"
    img_dir = coco_root / args.split
    out_base = Path(args.out_dir)
    level_dirs = [
        out_base.with_name(f"{out_base.name}_lev{pps}") / args.split
        for pps in args.points_per_side
    ]
    for d in level_dirs:
        d.mkdir(parents=True, exist_ok=True)

    coco = COCO(str(ann_file))
    img_ids = sorted(coco.getImgIds())
    shard_ids = img_ids[args.shard_idx::args.num_shards]
    print(f"[shard {args.shard_idx}/{args.num_shards}] {len(shard_ids)} images, "
          f"{len(args.points_per_side)} levels (pps={args.points_per_side})")

    # Build one AMG per level. The first call loads SAM2 from HF; subsequent
    # AMGs share the same backbone to avoid duplicating weights on the GPU.
    first_amg = SAM2AutomaticMaskGenerator.from_pretrained(
        args.model_id,
        device=args.device,
        points_per_side=args.points_per_side[0],
        points_per_batch=args.points_per_batch,
        pred_iou_thresh=args.pred_iou_thresh,
        stability_score_thresh=args.stability_score_thresh,
        min_mask_region_area=args.min_mask_region_area,
    )
    sam_model = first_amg.predictor.model
    amgs = [first_amg] + [
        SAM2AutomaticMaskGenerator(
            sam_model,
            points_per_side=pps,
            points_per_batch=args.points_per_batch,
            pred_iou_thresh=args.pred_iou_thresh,
            stability_score_thresh=args.stability_score_thresh,
            min_mask_region_area=args.min_mask_region_area,
        )
        for pps in args.points_per_side[1:]
    ]

    autocast_dtype = torch.bfloat16 if args.device.startswith("cuda") else torch.float32
    autocast_ctx = (
        torch.autocast(device_type="cuda", dtype=autocast_dtype)
        if args.device.startswith("cuda")
        else torch.autocast(device_type="cpu", enabled=False)
    )

    with torch.inference_mode(), autocast_ctx:
        for img_id in tqdm(shard_ids):
            out_paths = [d / f"{img_id:012d}.npy" for d in level_dirs]
            if not args.overwrite and all(p.exists() for p in out_paths):
                continue

            info = coco.loadImgs([img_id])[0]
            img_path = img_dir / info["file_name"]
            image = np.array(Image.open(img_path).convert("RGB"))  # H, W, 3 uint8
            h, w = image.shape[:2]

            for amg, out_path in zip(amgs, out_paths):
                if out_path.exists() and not args.overwrite:
                    continue
                level = flatten_masks(amg.generate(image), h, w)  # (H, W) uint16
                tmp_path = out_path.with_suffix(".npy.tmp")
                with open(tmp_path, "wb") as f:
                    np.save(f, level)
                tmp_path.replace(out_path)


if __name__ == "__main__":
    main()
