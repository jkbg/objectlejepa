import os
import torch.nn as nn
import math
from src.utils.config_utils import WarnDict
from torchvision.transforms import v2

# Directory of precomputed SAM partitions (per-image {id:012d}.npy uint16 masks under
# <dir>/train2017). Generate these first with scripts/precompute_sam_partitions.py.
# Override via the SAM_PARTITION_DIR env var.
SAM_PARTITION_DIR = os.environ.get("SAM_PARTITION_DIR", "/path/to/sam_partitions_lev16")

model_config = WarnDict({
    "model_architecture": "maskvit",
    "vit_architecture" : "vit_base_patch16_224",
    "slot_proj_dim": 64,
    "freeze_encoder": False,
    "drop_path_rate": 0.1,
    "slot_proj_norm_layer": nn.SyncBatchNorm,
    "use_cross_attn": True,
    "norm_slots": True,
    "use_cross_attn_bias": True,
    "require_min_mask_size": True,
    "use_prepool_proj": True,
    "use_infonce_proj": True,
    # Presence gate, in patch-equivalents of the resized view: a slot is present iff its
    # downsampled mask sums to strictly more than this many 16x16 patches.
    "mask_min_size": 1,
    # Explicit defaults (unchanged behaviour), listed so the run prints no missing-key warnings.
    "grad_checkpointing": False,
    "prepool_proj_hidden": 2048,
    "infonce_proj_hidden": 2048,
    "use_cross_attn_residual": True,
    "zero_init_cross_attn_residual": True,
})

train_config = WarnDict({
    "seed": 0,
    "learning_rate": 5e-4,
    "train_batch_size": 64,
    "val_batch_size": 64,
    "max_val_data_points": 200,
    "dataset": "COCO",
    "num_workers": 8,
    "num_epochs": 300,
    "log_step_interval": 50,
    "val_epoch_interval": 1,
    "save_checkpoint_interval": 1,
    "warmup_steps": 462,
    "optimizer": "AdamW",
    "loss_type": [("naive_sigreg_slot_proj_no_bg", 0.05), ("gt_mask_align_l2", 1.0), ("patch_infonce", 1.0)],
    "use_amp": True,
    "grad_clip": 1.0,
    "n_views": [2,8],
    "weight_decay": 5e-2,
    "min_lr_ratio": 0.05,
    "init_weights": None,          # no pretrained initialisation; the encoder trains from scratch
    "enable_probing": True,        # online linear probes on detached slots (monitoring only)
    "max_train_data_points": None, # full train2017
    "subset_seed": 0,              # which subset, when max_train_data_points is set
    # Objects come from precomputed SAM partitions rather than the COCO instance
    # annotations. See configs/objectlejepa_main.py for the same run over GT masks.
    "partition_mode": "sam",
    "partition_sam_dir": SAM_PARTITION_DIR,
    "partition_max_k": 64,  # cap SAM partitions/image; bounds per-batch K and the (B,h,K,N) attn memory spike
    "max_instances": 29,    # cap GT instances/image; the GT is what the linear probes are scored on
    # Copy-paste augmentation: one whole partition region is transplanted from one sample of the batch
    # into another, in collate_batch, after the views are cut. The donor is a batch peer that
    # was going to be encoded anyway, so this costs zero extra forwards. `gt_mask_align_l2`
    # then treats the host-side and donor-side views as one object, which is where the model
    # sees the same object in two different scenes.
    "copy_paste": {
        "frac": 0.5,                 # share of the batch that becomes composites
        # Area window in the donor's view-0 frame. The floor keeps slivers out -- presence
        # needs more than `mask_min_size` patches of coverage -- and the ceiling stops a
        # paste that would erase the host.
        "min_area_frac": 0.05,
        "max_area_frac": 0.5,
        # Placement. Without it the paste lands on the donor's own coordinates, so the pasted
        # patches keep their positional embedding and their cross-attention region bias, and
        # the two views the alignment loss has to match differ only in context.
        "flip_p": 0.5,
        "rotation_deg": 25.0,
        "scale_range": (0.7, 1.3),
        "max_native_iou": 0.1,       # placement must clear the region's own position
        "min_kept_area_frac": 0.01,  # below this the slot cannot clear mask_min_size
        "seed": 0,
    },
})


global_geometric_train_transform = v2.Compose(
    [
        v2.RandomHorizontalFlip(p=0.5),
        v2.RandomResizedCrop(256, scale=(0.3, 1.0))
    ]
)

local_geometric_train_transform = v2.Compose(
    [
        v2.RandomHorizontalFlip(p=0.5),
        v2.RandomResizedCrop(128, scale=(0.05, 0.3)),
    ]
)

photometric_train_transform = v2.Compose(
    [
        v2.RandomApply([v2.GaussianNoise(0.0, 0.05)], 0.1),
        v2.RandomApply([v2.ColorJitter(0.4, 0.4, 0.2, 0.1)], p=0.8),
        v2.RandomGrayscale(p=0.2),
        v2.RandomApply([v2.GaussianBlur(kernel_size=7, sigma=(0.1, 2.0))], p=0.5),
        v2.RandomSolarize(threshold=0.5, p=0.2),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)

train_transform = [(global_geometric_train_transform, photometric_train_transform), (local_geometric_train_transform, photometric_train_transform)]

test_transform = [
    (v2.Compose([
        v2.RandomResizedCrop(512, scale=(1.0, 1.0))
    ]),
    v2.Compose([
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]))
]

def lr_lambda(step, train_config):
    if step < train_config["warmup_steps"]:
        return float(step + 1) / float(train_config["warmup_steps"])
    decay_steps = step - train_config["warmup_steps"]
    total_decay = train_config["total_steps"] - train_config["warmup_steps"]
    progress = min(decay_steps / total_decay, 1.0)
    min_lr_ratio = train_config.get("min_lr_ratio", 0.05)
    return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress))
