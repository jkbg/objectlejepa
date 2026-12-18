#!/bin/bash
# Multi-GPU training launcher for the main Object-LeJEPA config.
# Defaults below assume 4 GPUs on a single node via SLURM; adjust the SBATCH
# directives, conda path, and paths for your environment. To run without SLURM,
# set WORLD_SIZE / MASTER_ADDR / MASTER_PORT yourself and replace `srun` with a
# launcher such as `torchrun --nproc_per_node=4`.
#SBATCH --job-name=objectlejepa
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4
#SBATCH --time=2-00:00:00
#SBATCH --output=slurm_logs/%j.out
#SBATCH --cpus-per-task=10
#SBATCH --mem-per-gpu=80G

export WORLD_SIZE=${SLURM_NTASKS:-1}
export MASTER_ADDR=$(hostname -i | head -n1)
export MASTER_PORT=29588
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "WORLD_SIZE=$WORLD_SIZE  MASTER_ADDR=$MASTER_ADDR  MASTER_PORT=$MASTER_PORT"

# --- environment (edit for your setup) ---
# source /path/to/conda/etc/profile.d/conda.sh
conda activate lejepa   # env from environment.yml

# Dataset / SAM-partition locations (or set these in your shell / standard_config.py).
export COCO_ROOT=${COCO_ROOT:-/path/to/COCO}
export SAM_PARTITION_DIR=${SAM_PARTITION_DIR:-/path/to/sam_partitions_lev16}

# Run from the repository root. Pass a config as the first argument to train the SAM
# variant instead: sbatch scripts/train.sh configs/objectlejepa_sam.py
srun --cpu-bind=cores python -u -m src.train \
    --config ${1:-configs/objectlejepa_main.py}
