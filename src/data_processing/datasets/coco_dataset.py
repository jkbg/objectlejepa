from pathlib import Path
from typing import Optional, Tuple, List, Sequence, Union

import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np
import torchvision.transforms.functional as TF
from torchvision import tv_tensors
from src.utils.grid_utils import make_base_grid
from torchvision.transforms import v2

# pip install pycocotools
from pycocotools.coco import COCO


DEFAULT_COCO_ROOT = Path("/path/to/COCO")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def coco_eval_transform_pairs(image_size: int = 512) -> List[Tuple[v2.Compose, v2.Compose]]:
    """`(geometric, photometric)` pairs for eval-mode `COCOSegmentationDataset`.

    One pair == one view set (`n_views=[1]`). The geometric transform jointly
    square-resizes the (float [0,1]) image and its tv_tensors.Mask; the
    photometric transform only ImageNet-normalizes the image. `image_size`
    must be divisible by the patch size (16) so the feature grid is integral.
    """
    if image_size % 16 != 0:
        raise ValueError(f"image_size={image_size} must be divisible by 16.")
    geometric = v2.Compose([v2.Resize((image_size, image_size), antialias=True)])
    photometric = v2.Compose([
        v2.Normalize(mean=list(IMAGENET_MEAN), std=list(IMAGENET_STD)),
    ])
    return [(geometric, photometric)]


def make_coco_eval_dataset(
    root: Union[str, Path] = DEFAULT_COCO_ROOT,
    split: str = "val2017",
    image_size: int = 512,
    max_data_points: Optional[int] = None,
    subset_seed: int = 0,
) -> "COCOSegmentationDataset":
    """Eval-mode `COCOSegmentationDataset` returning the training dict shape.

    Pins the eval configuration: single resize-only view (`n_views=[1]`),
    `include_crowd=False` (COCO benchmark convention), `output_instance_meta=True`
    (class labels travel in `instance_meta`), and no coords. `split` is the COCO
    folder name (`train2017` / `val2017`).
    """
    return COCOSegmentationDataset(
        root=root,
        split=split,
        transforms=coco_eval_transform_pairs(image_size),
        n_views=[1],
        include_crowd=False,
        output_instance_meta=True,
        output_coords=False,
        max_data_points=max_data_points,
        subset_seed=subset_seed,
    )


class COCOSegmentationDataset(Dataset):
    """
    COCO segmentation dataset that returns:
        {"image": FloatTensor [3,H,W], "segmentation": LongTensor [H,W]}

    Args:
        root: Path to COCO root (expects standard layout, e.g., coco/
              annotations/*.json, train2017/*.jpg, val2017/*.jpg)
        split: "train2017" or "val2017" (or any folder name under root with images)
        transforms: list of (geometric, photometric) transform pairs to apply for each view set. Geometric transforms are applied jointly to image and segmentation, photometric only to image.
        include_crowd: mark instances that are part of a crowd
        filter_empty: if True, drops images without any annotations (after crowd filtering).
    """
    def __init__(
        self,
        root: str,
        transforms: Sequence[Tuple[v2.Compose, v2.Compose]],
        split: str = "train2017",
        include_crowd: bool = True,
        filter_empty: bool = False,
        max_data_points: Optional[int] = None,
        subset_seed: int = 0,
        n_views: Optional[List[int]] = None,
        output_coords: bool = True,
        output_instance_meta: bool = False,
        max_instances: Optional[int] = None,
        partition_mode: Optional[str] = None,
        partition_sam_dir: Optional[str] = None,
        partition_max_k: Optional[int] = None,
        defer_photometric: bool = False,
    ):
        self.root = Path(root)
        self.split = split
        self.include_crowd = include_crowd
        self.filter_empty = filter_empty
        self.transforms = transforms
        self.n_views = n_views
        self.max_instances = max_instances
        if self.n_views is None:
            self.n_views = [1] * len(self.transforms)
        assert len(self.n_views) == len(self.transforms), "n_views and transforms should be the same length."
        self.output_coords = output_coords
        # With copy-paste the photometric stage runs in collate_batch instead, once over the
        # finished composite, so images leave __getitem__ in [0, 1] and un-normalized.
        self.defer_photometric = defer_photometric

        ann_file = self.root / "annotations" / f"instances_{split}.json"
        if not ann_file.exists():
            # Unlabeled splits (e.g. unlabeled2017) ship only image_info_*.json:
            # image entries only, no per-object annotations and no 'categories'.
            alt_ann_file = self.root / "annotations" / f"image_info_{split}.json"
            if not alt_ann_file.exists():
                raise FileNotFoundError(
                    f"No annotation file for split '{split}': tried {ann_file} and {alt_ann_file}."
                )
            ann_file = alt_ann_file
        self.coco = COCO(str(ann_file))
        # image_info_*.json splits have no 'categories' key, so getCatIds() would
        # raise KeyError; treat a missing categories field as an empty category set.
        cat_ids = self.coco.getCatIds() if "categories" in self.coco.dataset else []
        self._cat_info = {c["id"]: c for c in self.coco.loadCats(cat_ids)}
        supercats = sorted({c["supercategory"] for c in self._cat_info.values()})
        self._supercat_to_id = {name: i + 1 for i, name in enumerate(supercats)}  # 0 reserved for background
        self._supercat_to_id["background"] = 0
        # image_info_*.json splits have no annotations, so there are no per-object
        # class labels to probe on. Used by get_classification_tasks to opt out.
        self.has_labels = len(self.coco.anns) > 0

        # Collect image ids and (optionally) filter empties
        self.img_ids: List[int] = self.coco.getImgIds()
        if self.filter_empty:
            keep = []
            for i in self.img_ids:
                ann_ids = self.coco.getAnnIds(imgIds=[i], iscrowd=None)
                anns = self.coco.loadAnns(ann_ids)
                if not self.include_crowd:
                    anns = [a for a in anns if a.get("iscrowd", 0) == 0]
                if len(anns) > 0:
                    keep.append(i)
            self.img_ids = keep

        if max_data_points is not None and max_data_points < len(self.img_ids):
            rng = np.random.default_rng(subset_seed)
            idx = rng.permutation(len(self.img_ids))[:max_data_points]
            idx.sort()
            self.img_ids = [self.img_ids[i] for i in idx]

        # Image directory
        self.img_dir = self.root / split

        self.add_instance_meta = output_instance_meta

        self.partition_mode = partition_mode
        self.partition_sam_dir = Path(partition_sam_dir) if partition_sam_dir is not None else None
        self.partition_max_k = partition_max_k
        if self.partition_mode == "sam" and self.partition_sam_dir is None:
            raise ValueError("partition_mode='sam' requires partition_sam_dir.")

    def get_classification_tasks(self):
        # No probing without per-object labels (unlabeled splits) or when
        # instance_meta isn't emitted to the batch — probing self-disables.
        if not self.has_labels or not self.add_instance_meta:
            return {}
        max_cat_id = max(self._cat_info.keys())
        num_cat_classes = max_cat_id + 1  # +1 for background (id 0)
        num_supercat_classes = len(self._supercat_to_id)  # 12 + background = 13

        return {
            "category": num_cat_classes,
            "supercategory": num_supercat_classes,
        }

    def __len__(self):
        return len(self.img_ids)

    def _load_image(self, img_info):
        path = self.img_dir / img_info["file_name"]
        img = Image.open(path).convert("RGB")
        return img

    def _rasterize_instance(self, anns, height, width):
        """
        Build an instance mask (unique instance id per pixel).
        - Background is 0
        - Returns mask and a parallel list mapping instance_id -> category_id
        """
        inst_mask = np.zeros((height, width), dtype=np.int64)
        instance_meta = []  # index aligned with instance ids (1..K): dict(category_id=...)

        # Filter crowd if needed
        if not self.include_crowd:
            anns = [a for a in anns if int(a.get("iscrowd", 0)) == 0]

        # Sort by area ascending (later instances overwrite smaller ones)
        anns_sorted = sorted(anns, key=lambda a: a.get("area", 0), reverse=True)

        cur_id = 0
        for a in anns_sorted:
            m = self.coco.annToMask(a)  # uint8 {0,1}
            if m.max() == 0:
                continue
            cur_id += 1
            inst_mask[m == 1] = cur_id
            cat_id = int(a["category_id"])
            cat_info = self._cat_info[cat_id]
            instance_meta.append({
                "category": cat_id,
                "category_info": cat_info["name"],
                "supercategory_info": cat_info["supercategory"],
                "supercategory": self._supercat_to_id[cat_info["supercategory"]],
            })

        return inst_mask, instance_meta

    def __getitem__(self, idx):
        img_id = self.img_ids[idx]
        img_info = self.coco.loadImgs([img_id])[0]
        image = self._load_image(img_info)

        # The image id travels with the sample so collate_batch can seed the copy-paste from
        # the batch's own content.
        out_dict = {"image_id": int(img_id)}

        # Load annotations
        ann_ids = self.coco.getAnnIds(imgIds=[img_id], iscrowd=None)
        anns = self.coco.loadAnns(ann_ids)

        H, W = img_info["height"], img_info["width"]

        # ---- Rasterize instances ----
        inst_mask, instance_meta = self._rasterize_instance(anns, H, W)
        mask = inst_mask  # just keep numeric instance ids
        unique_labels, mask = np.unique(mask, return_inverse=True)
        mask = mask.reshape(H, W)
        bg_entry = {"category": 0, "category_info": "background",
                    "supercategory_info": "background", "supercategory": 0}
        if unique_labels[0] == 0:
            instance_meta = [bg_entry] + [instance_meta[orig_id - 1] for orig_id in unique_labels[1:]]
        else:
            instance_meta = [instance_meta[orig_id - 1] for orig_id in unique_labels]

        if self.max_instances is not None:
            has_bg = bool(unique_labels[0] == 0)
            first_inst_idx = 1 if has_bg else 0
            num_instances = len(instance_meta) - first_inst_idx
            if num_instances > self.max_instances:
                inst_ids = np.arange(first_inst_idx, len(instance_meta))
                keep = np.random.choice(inst_ids, size=self.max_instances, replace=False)
                keep_set = set(keep.tolist())
                remap = np.zeros(len(instance_meta), dtype=np.int64)
                new_meta = [bg_entry]
                next_id = 1
                for old_id in range(first_inst_idx, len(instance_meta)):
                    if old_id in keep_set:
                        remap[old_id] = next_id
                        new_meta.append(instance_meta[old_id])
                        next_id += 1
                mask = remap[mask]
                instance_meta = new_meta

        # ---- Convert to tensors ----
        image_pil = image
        image = TF.to_tensor(image)                    # [3,H,W]
        mask = torch.from_numpy(mask).long()           # [H,W]

        # Per-instance pixel area in the original image (background included as
        # entry 0 when present). Used together with `crop_area_orig_<vsi>` to
        # derive per-view per-object coverage in the model.
        H_orig, W_orig = mask.shape
        area_full_counts = torch.bincount(
            mask.flatten(), minlength=len(instance_meta)
        )
        for inst_id, entry in enumerate(instance_meta):
            entry["area_full_pixels"] = int(area_full_counts[inst_id].item())
        if self.partition_mode is None:
            seg = tv_tensors.Mask(mask)                              # (H, W), as before
        else:
            H_img, W_img = mask.shape
            sam_path = self.partition_sam_dir / self.split / f"{img_id:012d}.npy"
            if not sam_path.exists():
                raise FileNotFoundError(
                    f"SAM partition not found for image_id={img_id} at {sam_path}. "
                    "Precompute with scripts/precompute_sam_partitions.py."
                )
            s = np.load(sam_path)  # (H, W) uint16
            if s.shape != (H_img, W_img):
                raise ValueError(
                    f"SAM partition at {sam_path} has shape {s.shape}, "
                    f"expected ({H_img}, {W_img})."
                )
            partition_mask = torch.from_numpy(s.astype(np.int64))
            # SAM ids are assigned largest-area-first (id 1 = biggest), so capping drops
            # the smallest partitions into background (0). Bounds K per image: the model
            # derives num_partitions from the per-batch max id, so one busy image
            # otherwise inflates K (and the (B, h, K, N) cross-attention tensors) for the
            # whole batch.
            partition_mask[partition_mask > self.partition_max_k] = 0
            # GT and partition are stacked so one geometric transform moves both.
            seg = tv_tensors.Mask(torch.stack([mask, partition_mask], dim=0))   # (2, H, W)

        if self.output_coords:
            coords = make_base_grid(image.shape[1], image.shape[2], device=image.device)  # H, W, 2
            coords = coords.permute(2,0,1)  # 2, H, W

        for view_set_index in range(len(self.n_views)):
            n_views = self.n_views[view_set_index]
            geometric_transform, photometric_transform = self.transforms[view_set_index]
            views, segmentations, partitions = [], [], []
            crop_area_origs = []
            if self.output_coords:
                aug_coords = []
                stacked = torch.cat([image, coords], dim=0)
            else:
                stacked = image
            for view_index in range(n_views):
                geom_transformed, seg_transformed = geometric_transform(stacked, seg)
                if self.partition_mode is None:
                    segmentations.append(seg_transformed)
                else:
                    segmentations.append(seg_transformed[0])
                    partitions.append(seg_transformed[1])

                if self.output_coords:
                    geom_x = geom_transformed[:3, :, :]
                    geom_coords = geom_transformed[3:, :, :]
                    aug_coords.append(geom_coords)
                    # Recover crop extent in original-image pixels from the
                    # canonical [-1, 1] coords channel. The canonical bbox of
                    # the view's coords gives the crop's fractional size.
                    cx = geom_coords[0]
                    cy = geom_coords[1]
                    cw = (cx.amax() - cx.amin()).abs()
                    ch = (cy.amax() - cy.amin()).abs()
                    crop_area_origs.append(cw * ch * H_orig * W_orig / 4.0)
                else:
                    geom_x = geom_transformed

                photo_x = geom_x if self.defer_photometric else photometric_transform(geom_x)
                views.append(photo_x)
            view_set = torch.stack(views, dim=0)  # [n_views, 3, H, W]
            out_dict[f"image_{view_set_index}"] = view_set
            seg_set = torch.stack(segmentations, dim=0)
            out_dict[f"segmentation_{view_set_index}"] = seg_set
            if self.partition_mode is not None:
                out_dict[f"partition_{view_set_index}"] = torch.stack(partitions, dim=0)
            if self.output_coords:
                aug_coords = torch.stack(aug_coords, dim=0)
                out_dict[f"coords_{view_set_index}"] = aug_coords
                out_dict[f"crop_area_orig_{view_set_index}"] = torch.stack(crop_area_origs).float()
        if self.add_instance_meta:
            out_dict["instance_meta"] = instance_meta
        return out_dict
