import os
from functools import partial

import torch
from torch.utils.data import DataLoader, DistributedSampler
from src.data_processing.datasets.coco_dataset import COCOSegmentationDataset
from src.data_processing.copy_paste import paste_one_instance_per_host
from torch.utils.data._utils.collate import default_collate


def get_datasets(config, defer_photometric=False):
    dataset = config.train_config["dataset"]
    train_transform = config.train_transform
    val_transform = config.test_transform
    n_views = config.train_config.get("n_views", None)
    max_train_data_points = config.train_config.get("max_train_data_points", None)
    subset_seed = config.train_config.get("subset_seed", 0)
    max_val_data_points = config.train_config.get("max_val_data_points", None)

    if dataset != "COCO":
        raise ValueError(
            f"This release ships the COCO training pipeline only; got dataset={dataset!r}."
        )

    # Obtain dataset root path from config
    if dataset in config.path_config:
        dataset_root = config.path_config[dataset]
    else:
        raise ValueError(f"Dataset root path for {dataset} not found in path_config.")

    # Verify that the dataset root path exists
    if not os.path.exists(dataset_root):
        raise FileNotFoundError(f"Dataset root path {dataset_root} does not exist. Please check the path.")

    # Cap on GT instances per image (foreground ids 1..max_instances; background is id 0).
    # On a SAM run `partition_max_k` is the same cap for the ids the model consumes, and the
    # GT is only what the linear probes are scored on.
    max_instances = config.train_config["max_instances"]
    partition_mode = config.train_config["partition_mode"]
    if partition_mode is None:
        partition_sam_dir, partition_max_k = None, None
    else:
        partition_sam_dir = config.train_config["partition_sam_dir"]
        partition_max_k = config.train_config["partition_max_k"]
    train_ds = COCOSegmentationDataset(root=dataset_root, split="train2017", transforms=train_transform, max_data_points=max_train_data_points, subset_seed=subset_seed, n_views=n_views, output_instance_meta=True, max_instances=max_instances, partition_mode=partition_mode, partition_sam_dir=partition_sam_dir, partition_max_k=partition_max_k, defer_photometric=defer_photometric)
    val_ds = COCOSegmentationDataset(root=dataset_root, split="val2017", transforms=val_transform, max_data_points=max_val_data_points, output_instance_meta=True)

    return train_ds, val_ds

INSTANCE_PAD_INT = -1


INSTANCE_FIELD_PREFIX = "instance_"


def collate_batch(batch, copy_paste=None, paste_id=None, photometric=None):
    """
    Dict-batch collate. Uses default_collate for all keys except "instance_meta".

    `copy_paste` is the `train_config["copy_paste"]` block, or None. When set, one whole
    object is transplanted from one batch sample into another *after* collation: the donor
    has to be a batch peer so its slots come free, and by collate time the views are already
    cropped, which is what makes host and donor views compatible to paste between. `paste_id`
    is the id the pasted object gets, one past the host's own ids. See
    `copy_paste.paste_one_instance_per_host`.

    `photometric` is the per-view-set list of photometric Composes, supplied only when the
    dataset was built with `defer_photometric=True`. Applying it here, after the paste, gives
    the composite one draw over host and pasted region together; otherwise the paste boundary
    is readable from the colour/blur mismatch alone, and the host-side pasted pixels are
    byte-identical to the donor-side pixels the alignment loss pairs them against.

    "instance_meta" is a per-sample list[dict] (each dict shares the same keys).
    It is unpacked into one batch entry per dict key, padded to max_K across the
    batch: integer fields become (B, max_K) LongTensors padded with
    INSTANCE_PAD_INT (-1), non-numeric fields become list-of-lists padded with
    None. The original "instance_meta" key is dropped from the output.

    Each unpacked field is namespaced with `INSTANCE_FIELD_PREFIX` (so
    `category` -> `instance_category`). That prefix is how the linear probes in
    train.py pick out their label field by name. `num_partitions` (the per-batch
    object count the model reads) is *not* a per-object field, so it is left
    unprefixed.
    """
    if len(batch) == 0:
        return {}

    has_instance_meta = "instance_meta" in batch[0]

    base = [{k: v for k, v in sample.items() if k != "instance_meta"} for sample in batch]
    out = default_collate(base)

    if copy_paste is not None:
        # Seeded from the batch's own image ids, so the pairing and the pasted regions depend
        # only on which images are in the batch.
        ids = out["image_id"]
        seed = copy_paste["seed"] ^ ((int(ids[0]) * 1_000_003 + int(ids.sum())) & 0x7FFF_FFFF)
        # A GT run carries no partition, and `segmentation_<v>` is both the model's mask input
        # and the probe's label source. So paste into a clone published as `partition_<v>`:
        # train.py routes that to the model, and the untouched GT stays behind for the probe.
        # A SAM run already has the two maps.
        if not any(k.startswith("partition_") for k in out):
            for key in [k for k in out if k.startswith("segmentation_")]:
                out[f"partition_{key.rsplit('_', 1)[1]}"] = out[key].clone()
        donor_idx, donor_slot = paste_one_instance_per_host(
            out,
            frac=copy_paste["frac"],
            min_area_frac=copy_paste["min_area_frac"],
            max_area_frac=copy_paste["max_area_frac"],
            flip_p=copy_paste["flip_p"],
            rotation_deg=copy_paste["rotation_deg"],
            scale_range=copy_paste["scale_range"],
            max_native_iou=copy_paste["max_native_iou"],
            min_kept_area_frac=copy_paste["min_kept_area_frac"],
            paste_id=paste_id,
            seed=seed,
        )
        # The correspondence `gt_mask_align_l2` merges on: host slot `paste_slot` is the same
        # object as slot `paste_donor_slot[n]` of sample `paste_donor_idx[n]`.
        out["paste_donor_idx"] = donor_idx
        out["paste_donor_slot"] = donor_slot
        out["paste_slot"] = paste_id

    if photometric is not None:
        # One Compose call per (sample, view) -- exactly the B*V the dataset used to do, in the
        # same worker process. Looping is required, not incidental: a v2 Compose draws one
        # parameter set per __call__, so a single call over (B*V, 3, H, W) would give every view
        # of every sample the same jitter and collapse the view diversity the objective runs on.
        for key in [k for k in out if k.startswith("image_") and k.rsplit("_", 1)[1].isdigit()]:
            view_set_index = int(key.rsplit("_", 1)[1])
            x = out[key]                            # (B, V, 3, H, W) float in [0, 1]
            # A view of the contiguous default_collate output, so the writes land in `x`.
            flat = x.reshape(-1, *x.shape[-3:])
            for i in range(flat.shape[0]):
                flat[i] = photometric[view_set_index](flat[i])

    if not has_instance_meta:
        return out

    metas = [sample["instance_meta"] for sample in batch]
    max_K = max(len(m) for m in metas)
    out["num_partitions"] = max_K

    keys = next((list(m[0].keys()) for m in metas if len(m) > 0), [])

    for key in keys:
        out_key = f"{INSTANCE_FIELD_PREFIX}{key}"
        sample_val = next(m[0][key] for m in metas if len(m) > 0)
        is_numeric = isinstance(sample_val, (int, float)) and not isinstance(sample_val, bool)

        if is_numeric:
            tensor = torch.full((len(metas), max_K), INSTANCE_PAD_INT, dtype=torch.long)
            for b, m in enumerate(metas):
                for k_idx, entry in enumerate(m):
                    tensor[b, k_idx] = entry[key]
            out[out_key] = tensor
        else:
            out[out_key] = [[entry[key] for entry in m] + [None] * (max_K - len(m)) for m in metas]

    return out



def make_dataloaders(config, distributed=False):
    batch_size = config.train_config["train_batch_size"]
    val_batch_size = config.train_config["val_batch_size"]
    num_workers = config.train_config["num_workers"]
    copy_paste = config.train_config.get("copy_paste", None)

    train_ds, val_ds = get_datasets(config, defer_photometric=copy_paste is not None)

    if copy_paste is None:
        train_collate = collate_batch
    else:
        # One past the largest id a host can carry, so the pasted object never collides with
        # an object of the image it lands in.
        paste_id = (train_ds.partition_max_k or train_ds.max_instances) + 1
        train_collate = partial(collate_batch, copy_paste=copy_paste, paste_id=paste_id,
                                photometric=[p for _, p in config.train_transform])

    if distributed:
        train_sampler = DistributedSampler(train_ds, shuffle=True)
    else:
        train_sampler = None
    
    return (
        DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=(train_sampler is None),
            sampler=train_sampler,
            pin_memory=True,
            num_workers=num_workers,
            drop_last=True,
            collate_fn=train_collate,
        ),
        DataLoader(
            val_ds,
            batch_size=val_batch_size,
            shuffle=False,
            pin_memory=True,
            num_workers=num_workers,
            drop_last=True,
            collate_fn=collate_batch,
        )
    )