#!/bin/bash
# SLURM array template for precomputing SAM 2 partitions, sharded across GPUs.
# Adjust the SBATCH directives, conda path, and paths below for your cluster.
# Only train2017 is needed: validation runs on the COCO instance annotations.
#SBATCH --job-name=sam_partitions
#SBATCH --array=0-3
#SBATCH --gres=gpu:1
#SBATCH --time=2-00:00:00
#SBATCH --output=slurm_logs/%A_%a.out
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G

# --- environment (edit for your setup) ---
# source /path/to/conda/etc/profile.d/conda.sh
conda activate sam   # env from environment_sam.yml

# Run from the repository root.
export COCO_ROOT=${COCO_ROOT:-/path/to/COCO}
export SAM_OUT_DIR=${SAM_OUT_DIR:-/path/to/sam_partitions}

python scripts/precompute_sam_partitions.py \
    --split train2017 \
    --points-per-side 16 \
    --num-shards 4 \
    --shard-idx "${SLURM_ARRAY_TASK_ID:-0}" \
    --points-per-batch 256
