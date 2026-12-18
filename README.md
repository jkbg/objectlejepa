# Object-LeJEPA

Reference implementation for the main Object-LeJEPA model, trained on COCO.

## Method overview

A ViT encoder (`vit_base_patch16_224`) is trained with a masked cross-attention
slot module under a combination of two objectives (see `loss_type` in the
config):

- Object-centric LeJEPA, composed of `naive_sigreg_slot_proj_no_bg` and `gt_mask_align_l2`
- An instance-level contrastive loss, `patch_infonce`

Objects are read from the COCO instance annotations. Each batch is additionally
augmented by copy-paste: one whole object is transplanted from one sample of the
batch into another, and `gt_mask_align_l2` treats the host-side and donor-side
views as one object, so the model sees the same object in two different scenes.

`configs/objectlejepa_sam.py` is the same run with objects coming from partitions
precomputed offline with SAM 2 instead of from the COCO annotations.

## Repository layout

```
configs/
  objectlejepa_main.py     # the model/training configuration (GT objects)
  objectlejepa_sam.py      # the same, over precomputed SAM 2 partitions
  standard_config.py       # dataset + output paths (edit or use env vars)
src/
  train.py                 # training entry point (python -m src.train)
  models/                  # MaskViT model + ViT encoder
  data_processing/         # COCO dataset, copy-paste, dataloaders
  utils/                   # losses, optimizer, config, grid, seed helpers
scripts/
  precompute_sam_partitions.py  # generate SAM 2 partitions (objectlejepa_sam.py only)
  precompute_sam_slurm.sh       # SLURM array template for the above
  train.sh                      # multi-GPU training launcher
data/
  datascale_subsets/            # image IDs and object counts of the data-scale subsets
environment.yml              # training environment (conda)
environment_sam.yml          # separate environment for SAM 2 preprocessing
```

## Setup

Training environment:

```bash
conda env create -f environment.yml
conda activate lejepa
```

Set the dataset and output locations either by editing
[`configs/standard_config.py`](configs/standard_config.py) or via environment
variables:

```bash
export COCO_ROOT=/path/to/COCO              # contains train2017/, val2017/, annotations/
# optional, default to ./outputs/...
export GLOBAL_RESULTS_DIR=/path/to/results  # checkpoints
export GLOBAL_LOG_DIR=/path/to/logs         # W&B logs
```

## Train

```bash
conda activate lejepa
# Single node, 4 GPUs (SLURM):
sbatch scripts/train.sh

# Or directly with torchrun (set COCO_ROOT first):
torchrun --nproc_per_node=4 -m src.train --config configs/objectlejepa_main.py
```

Pass `--nowandb` to `src.train` to disable Weights & Biases logging, or
`--resume` to continue from `latest_checkpoint.pth` in the experiment directory.
Without `--resume`, launching into an experiment directory that already exists is
an error, so that a finished run is never overwritten by accident.

Images with more than `max_instances` (29) annotated instances contribute a random
subset of 29 per step; this bounds the number of slots per batch and the memory of
the masked cross-attention.

## SAM partitions (for `configs/objectlejepa_sam.py`)

That config loads partition masks from disk; nothing in the training loop runs
SAM. Generate them first in the separate SAM environment:

```bash
conda env create -f environment_sam.yml
conda activate sam

export COCO_ROOT=/path/to/COCO
export SAM_OUT_DIR=/path/to/sam_partitions   # script appends _lev{pps}

# Standard run uses points-per-side 16 -> writes sam_partitions_lev16/
python scripts/precompute_sam_partitions.py --split train2017 --points-per-side 16
```

This writes one `{image_id:012d}.npy` (uint16, shape `(H, W)`) per image under
`<SAM_OUT_DIR>_lev16/<split>/`. Point `SAM_PARTITION_DIR` at that `_lev16`
directory. See `scripts/precompute_sam_slurm.sh` for a sharded multi-GPU
template. SAM 2 weights are fetched from the Hugging Face Hub on first use.
Then train:

```bash
conda activate lejepa
sbatch scripts/train.sh configs/objectlejepa_sam.py
```

## Data-scale subsets

The 256/512/1024-image runs use `configs/objectlejepa_main.py` with
`max_train_data_points` set to the subset size, `num_epochs` to 15000/7500/3750
(15k steps each) and `subset_seed` to 0, 1 or 2. Within a seed the subsets are nested
(256 ⊂ 512 ⊂ 1024). `data/datascale_subsets/` lists them:

- `subset_ids.json`: COCO train2017 image IDs, `{"seed<s>": {"<n>": [ids]}}`
- `subset_counts.csv`: images, instances and categories per subset
- `subset_category_counts.csv`: instances and images per category per subset

Counts exclude crowd annotations. The training code draws exactly these IDs.

## Notes

- Checkpoints are written to
  `<GLOBAL_RESULTS_DIR>/COCO/{config_name}_gpu_{N}/`, where N is the number of GPUs used for training.
- The number of GPUs is part of the objective: the SIGReg term is summed across
  ranks and the slot projector uses `nn.SyncBatchNorm`, so training with a
  different world size than 4 changes the loss, not just the throughput.
