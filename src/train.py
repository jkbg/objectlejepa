from pathlib import Path
from datetime import timedelta
import numpy as np
import argparse
import os

from src.data_processing.dataloaders import make_dataloaders, INSTANCE_PAD_INT, INSTANCE_FIELD_PREFIX
from src.models.build_model import build_model
from src.utils.seed_utils import set_seed
from src.utils.config_utils import load_config
from src.utils.losses import loss_func_dict
from src.utils.optimizer_utils import initialize_optimizer

import wandb
import torch
from tqdm import tqdm
from torch.nn import functional as F
from torch import nn

import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP


def route_partitions(input_dict):
    """The model's view of a batch that carries partitions (SAM regions, or a copy-paste
    composite): `partition_<v>` replaces `segmentation_<v>` as the mask input, and
    `num_partitions` is dropped so the model re-derives K from the partition ids. The
    original dict keeps the clean GT the linear probe is scored against."""
    if not any(k.startswith("partition_") for k in input_dict):
        return input_dict
    out = input_dict.copy()
    out.pop("num_partitions", None)
    for key in input_dict:
        if key.startswith("partition_"):
            out[f"segmentation_{key.split('_')[1]}"] = input_dict[key]
    return out


def train(config, name, log_wandb=True, local_logging=True, resume=True):
    # torchrun sets RANK/LOCAL_RANK; srun (scripts/train.sh) sets SLURM_PROCID.
    rank = int(os.environ.get("RANK", os.environ.get("SLURM_PROCID", 0)))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    distributed = world_size > 1

    name = f"{name}_gpu_{world_size}"

    if distributed:
        local_rank = int(os.environ.get("LOCAL_RANK", rank % torch.cuda.device_count()))
        torch.cuda.set_device(local_rank)
        dist.init_process_group("nccl", rank=rank, world_size=world_size, timeout=timedelta(hours=1))
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    is_main = rank == 0
    local_logging = local_logging and is_main
    log_wandb = log_wandb and is_main

    if local_logging:
        print("Model config:", config.model_config)
        print("Train config:", config.train_config)

    # Determine logging directory and detect resumable checkpoint
    log_dir = Path(config.path_config["global_results_dir"]) / config.train_config["dataset"] / name
    checkpoint_path = log_dir / "latest_checkpoint.pth"
    resuming = resume and checkpoint_path.exists()
    if resume and not resuming and local_logging:
        print(f"Warning: --resume requested but no checkpoint found at {checkpoint_path}. Starting fresh in existing directory.")
    if not resume and is_main and log_dir.exists():
        raise ValueError(f"Logging directory {log_dir} already exists. Please choose a different experiment name to avoid overwriting or delete the existing directory with \n\nrm -rf {log_dir}\n\n")

    # Init wandb (resume the same wandb run if a saved id exists)
    if log_wandb:
        wandb_id_file = log_dir / "wandb_run_id.txt"
        wandb_id = wandb_id_file.read_text().strip() if (resuming and wandb_id_file.exists()) else None
        wandb.init(
            project="lejepa",
            config={"model": dict(config.model_config), "train": dict(config.train_config), "train_transform": str(config.train_transform), "val_transform": str(config.test_transform)},
            name=name,
            dir=config.path_config["global_log_dir"],
            id=wandb_id,
            resume="allow" if wandb_id else None,
        )
        if local_logging:
            print("WandB initialized with run:", name, "(resumed)" if wandb_id else "")

    # Setup local logging directory
    if local_logging:
        if not log_dir.exists():
            log_dir.mkdir(parents=True)
            print("Logging directory created at:", log_dir)
        else:
            print("Logging directory exists at:", log_dir)
        # Save config file to logging directory (skip if already present from a prior run)
        config_save_path = log_dir / "config.py"
        if not config_save_path.exists():
            with open(config_save_path, "w") as f:
                f.write(open(config.__file__).read())
            print("Config file saved to logging directory.")
        # Persist wandb run id so future resumes continue the same wandb run
        if log_wandb:
            wandb_id_path = log_dir / "wandb_run_id.txt"
            current_id = wandb_id_path.read_text().strip() if wandb_id_path.exists() else None
            if current_id != wandb.run.id:
                wandb_id_path.write_text(wandb.run.id)

    # Set random seed
    set_seed(config.train_config["seed"])
    if local_logging:
        print("Random seed set to:", config.train_config["seed"])

    # Set device
    if local_logging:
        print("Using device:", device)

    # Initialize model
    model = build_model(config.model_config)
    if not resuming and config.train_config.get("init_weights", None) is not None:
        weight_path = Path(config.path_config["global_results_dir"]) / Path(config.train_config["init_weights"])
        weights = torch.load(weight_path, map_location=device)
        missing, unexpected = model.load_state_dict(weights, strict=False)
        if local_logging:
            print("Missing:", missing)
            print("Unexpected:", unexpected)
    model.to(device)
    if local_logging:
        print("Model initialized.")

    # Create DataLoaders
    train_dataloader, val_dataloader = make_dataloaders(config, distributed=distributed)
    world_size = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
    effective_batch_size = train_dataloader.batch_size * world_size
    steps_per_epoch = len(train_dataloader.dataset) // effective_batch_size
    config.train_config["total_steps"] = steps_per_epoch * config.train_config["num_epochs"]
    config.train_config["steps_per_epoch"] = steps_per_epoch
    if local_logging:
        print("DataLoaders created from dataset:", config.train_config["dataset"], "with", len(train_dataloader.dataset), "train samples and", len(val_dataloader.dataset), "val samples.")

    # Structure that allows for temperature scheduling if applicable
    if hasattr(config, "get_input_dict"):
        get_input_dict = config.get_input_dict
    else:
        def get_input_dict(step):
            return dict()
        
    use_amp = bool(config.train_config["use_amp"])
    grad_clip = config.train_config["grad_clip"]
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp and torch.cuda.is_available())

    # Run one forward/backward on a real batch to detect parameters that
    # receive no gradient, then freeze them before wrapping in DDP.
    model.train()
    sample_batch = next(iter(train_dataloader))
    sample_input = get_input_dict(0)
    for key in sample_batch:
        if isinstance(sample_batch[key], torch.Tensor):
            sample_input[key] = sample_batch[key].to(device)
        else:
            sample_input[key] = sample_batch[key]
    sample_input["global_step"] = 0
    sample_input = route_partitions(sample_input)
    with torch.amp.autocast(device.type, enabled=use_amp and torch.cuda.is_available()):
        sample_out = model(sample_input)
        sample_out["global_step"] = 0
        dummy_loss = sum(
            factor * loss_func_dict[loss_type](sample_out)
            for loss_type, factor in config.train_config["loss_type"]
        )
    dummy_loss.backward()

    for _pname, _p in model.named_parameters():
        if _p.grad is None:
            _p.requires_grad = False
    model.zero_grad(set_to_none=True)
    del sample_batch, sample_input, sample_out, dummy_loss

    if distributed:
        model = DDP(model, device_ids=[local_rank])

    # Online linear probe for object classification. NOTE: the probe is purely a
    # monitoring tool — it has no effect on backbone training. It is always fed
    # detached slots (`slots.detach()`), so its gradients train only the probe's
    # own LayerNorm+Linear and never flow back into the encoder or slot module.
    enable_probing = config.train_config.get("enable_probing", True)
    classification_dict = train_dataloader.dataset.get_classification_tasks()
    probe_dict = {}
    if enable_probing:
        slot_dim = model.module.slot_dim if hasattr(model, "module") else model.slot_dim
        for classification_task, num_classes in classification_dict.items():
            probe = nn.Sequential(nn.LayerNorm(slot_dim), nn.Linear(slot_dim, num_classes))
            probe.to(device)
            probe_dict[classification_task] = probe

    # Setup optimizer and learning rate scheduler
    raw_model = model.module if distributed else model
    param_group_dict = raw_model.get_parameter_groups()
    optimizer = initialize_optimizer(config.train_config, param_group_dict, probe_dict=probe_dict)
    if local_logging:
        print("Optimizer set up.")

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda x: config.lr_lambda(x, config.train_config))

    loss_list = config.train_config["loss_type"]

    start_epoch = 1
    global_step = 0
    if resuming:
        checkpoint = torch.load(checkpoint_path, map_location=device)
        raw_model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        if checkpoint.get("scaler_state_dict") is not None:
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
        for probe_name, probe_state in checkpoint.get("probe_state_dicts", {}).items():
            if probe_name in probe_dict:
                probe_dict[probe_name].load_state_dict(probe_state)
        start_epoch = checkpoint["epoch"] + 1
        global_step = checkpoint["global_step"]
        if local_logging:
            print(f"Resumed from {checkpoint_path} — continuing at epoch {start_epoch}, global_step {global_step}.")

    if local_logging:
        print(f"Starting training for {config.train_config['num_epochs']} epochs (from epoch {start_epoch}).")
    for epoch in range(start_epoch, config.train_config["num_epochs"]+1):
        if distributed:
            train_dataloader.sampler.set_epoch(epoch)
        model.train()
        cumulative_loss_dict = {loss_type: 0.0 for loss_type, _ in loss_list}
        cumulative_loss_dict.update({f"probe_{probe_name}": 0.0 for probe_name in probe_dict})
        cumulative_loss_dict['total'] = 0.0
        pbar = tqdm(train_dataloader, total=len(train_dataloader), desc=f"Epoch {epoch} Training", unit="batch", disable=not is_main)
        optimizer.zero_grad(set_to_none=True)
        for batch_idx, batch in enumerate(pbar):
            input_dict = get_input_dict(global_step)
            for key in batch:
                if isinstance(batch[key], torch.Tensor):
                    input_dict[key] = batch[key].to(device)
                else:
                    input_dict[key] = batch[key]

            has_partition = any(k.startswith("partition_") for k in input_dict)
            train_input_dict = route_partitions(input_dict)

            with torch.amp.autocast(device.type, enabled=use_amp and torch.cuda.is_available()):
                result_dict = model(train_input_dict)
                            
                result_dict["global_step"] = global_step
                total_loss = 0.0
                loss_dict = {}
                for loss_type, factor in loss_list:
                    loss_dict[loss_type] = loss_func_dict[loss_type](result_dict)
                    total_loss += factor * loss_dict[loss_type]
                    cumulative_loss_dict[loss_type] += loss_dict[loss_type].item()
                    assert not torch.isnan(loss_dict[loss_type]), f"NaN detected in loss '{loss_type}'"

                
                if probe_dict:
                    if has_partition:
                        # Partition training perturbs the model's segmentation input, so the
                        # probe needs a second (no-grad) forward pass on the original input.
                        probe_input_dict = dict(input_dict)
                        for key in result_dict:
                            if key.startswith("feature_maps_") or key.startswith("cls_token_"):
                                probe_input_dict[key] = result_dict[key]
                        raw_model.eval()
                        with torch.no_grad():
                            probe_result = raw_model(probe_input_dict)
                        raw_model.train()
                        slots = probe_result.get("slots", None)
                        instance_idx = probe_result.get("instance_idx", None)
                    else:
                        slots = result_dict.get("slots", None)
                        instance_idx = result_dict.get("instance_idx", None)

                    if slots is not None and instance_idx is not None:
                        for probe_name, probe in probe_dict.items():
                            probe_logits = probe(slots.detach())
                            N, V, K, C = probe_logits.shape
                            labels = input_dict[f"{INSTANCE_FIELD_PREFIX}{probe_name}"]
                            gather_idx = instance_idx.clamp(min=0)
                            target = torch.gather(labels.unsqueeze(1).expand(N, V, -1), dim=-1, index=gather_idx)
                            target = target.masked_fill(instance_idx == INSTANCE_PAD_INT, INSTANCE_PAD_INT)
                            classification_loss = F.cross_entropy(probe_logits.reshape(N * V * K, C), target.reshape(N * V * K), ignore_index=INSTANCE_PAD_INT)
                            loss_dict[f"probe_{probe_name}"] = classification_loss
                            total_loss += classification_loss
                            cumulative_loss_dict[f"probe_{probe_name}"] += classification_loss.item()
                            assert not torch.isnan(classification_loss), f"NaN detected in probe loss for probe '{probe_name}'"


            if scaler.is_enabled():
                scaler.scale(total_loss).backward()
            else:
                total_loss.backward()

            if grad_clip and grad_clip > 0:
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(grad_clip))

            if scaler.is_enabled():
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            global_step += 1

            cumulative_loss_dict["total"]  += total_loss.item()
            loss_dict["total"] = total_loss

            if global_step % config.train_config["log_step_interval"] == 0:
                if log_wandb:
                    log_dict = {f"train/batch_{k}": v.item() for k, v in loss_dict.items()}
                    log_dict["train/lr"] = scheduler.get_last_lr()[0]
                    if "sa_sigma_mean" in result_dict:
                        log_dict["train/sa_sigma_mean"] = result_dict["sa_sigma_mean"].item()
                    if "slot_presence" in result_dict:
                        log_dict["train/slot_presence_mean"] = result_dict["slot_presence"].mean().item()
                    for input_key, input_value in input_dict.items():
                        if isinstance(input_value, (float, int)):
                            log_dict[f"train/input_{input_key}"] = input_value
                    wandb.log(log_dict, step=global_step)
                if local_logging:
                    pbar.set_postfix({k: f"{v.item():.4f}" for k, v in loss_dict.items()})
                    #print(f"Global Step {global_step} -", ", ".join([f"{k}: {v.item():.4f}" for k, v in loss_dict.items()]))

            del result_dict, input_dict

        #Log Epoch stats
        avg_loss_dict = {k: v / len(train_dataloader) for k, v in cumulative_loss_dict.items()}
        log_dict = {f"train/epoch_{k}": v for k, v in avg_loss_dict.items()}
        if log_wandb:
            wandb.log(log_dict, step=global_step)
        if local_logging:
            print(f"Epoch {epoch} -", ", ".join([f"{k}: {v:.6f}" for k, v in avg_loss_dict.items()]))

        if local_logging and (epoch % config.train_config["save_checkpoint_interval"] == 0):
            # Per-epoch model-only weights (kept for cross-experiment init_weights use)
            model_weights_path = log_dir / f"model_epoch_{epoch}.pth"
            torch.save(raw_model.state_dict(), model_weights_path)
            print(f"Model checkpoint saved at: {model_weights_path}")

            prev_epoch = epoch - config.train_config["save_checkpoint_interval"]
            if prev_epoch > 0 and prev_epoch % 10 != 0:
                prev_weights_path = log_dir / f"model_epoch_{prev_epoch}.pth"
                if prev_weights_path.exists():
                    prev_weights_path.unlink()
                    print(f"Deleted previous model checkpoint: {prev_weights_path}")


            # Full training state for resume — atomic write via rename
            full_checkpoint = {
                "epoch": epoch,
                "global_step": global_step,
                "model_state_dict": raw_model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict() if use_amp else None,
                "probe_state_dicts": {n: p.state_dict() for n, p in probe_dict.items()},
            }
            tmp_path = log_dir / "latest_checkpoint.pth.tmp"
            torch.save(full_checkpoint, tmp_path)
            os.replace(tmp_path, checkpoint_path)
            print(f"Resume checkpoint saved at: {checkpoint_path}")

        # Validation (rank 0 only — others wait at the barrier below)
        if is_main and epoch % config.train_config["val_epoch_interval"] == 0:
            raw_model.eval()
            performances = []
            with torch.no_grad():
                with torch.amp.autocast(device.type, enabled=use_amp and torch.cuda.is_available()):
                    pbar = tqdm(val_dataloader, total=len(val_dataloader), desc=f"Epoch {epoch} Validation", unit="batch")
                    for batch_idx, batch in enumerate(pbar):
                        input_dict = get_input_dict(global_step)
                        for key in batch:
                            if isinstance(batch[key], torch.Tensor):
                                input_dict[key] = batch[key].to(device)
                            else:
                                input_dict[key] = batch[key]
                        result_dict = raw_model(input_dict)

                        performance_dict = {}
                        slots = result_dict.get("slots", None)
                        instance_idx = result_dict.get("instance_idx", None)
                        if slots is not None and instance_idx is not None:
                            for probe_name, probe in probe_dict.items():
                                probe_logits = probe(slots)
                                N, V, K, C = probe_logits.shape
                                labels = input_dict[f"{INSTANCE_FIELD_PREFIX}{probe_name}"]
                                gather_idx = instance_idx.clamp(min=0)
                                target = torch.gather(labels.unsqueeze(1).expand(N, V, -1), dim=-1, index=gather_idx)
                                target = target.masked_fill(instance_idx == INSTANCE_PAD_INT, INSTANCE_PAD_INT)
                                classification_loss = F.cross_entropy(probe_logits.reshape(N * V * K, C), target.reshape(N * V * K), ignore_index=INSTANCE_PAD_INT)
                                performance_dict[f"probe_{probe_name}_val_loss"] = classification_loss.item()
                                valid_mask = target != INSTANCE_PAD_INT
                                correct = (probe_logits.argmax(dim=-1) == target) & valid_mask
                                accuracy = (correct.sum().float() / valid_mask.sum().clamp(min=1).float()).item()
                                performance_dict[f"probe_{probe_name}_val_acc"] = accuracy

                        performances.append(performance_dict)
                        del result_dict, input_dict

            aggregated = {}
            for perf in performances:
                for k, v in perf.items():
                    aggregated.setdefault(k, []).append(v)
            aggregated = {k: float(np.mean(v)) for k, v in aggregated.items() if v}
            val_log_dict = {f"val/{k}": v for k, v in aggregated.items()}
            if log_wandb:
                wandb.log(val_log_dict, step=global_step)
            if local_logging:
                print(f"Epoch {epoch} Validation -", ", ".join([f"{k}: {v:.6f}" for k, v in aggregated.items()]))
        if local_logging:
            print("+++")
        if distributed:
            dist.barrier()
    if distributed:
        dist.destroy_process_group()



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to the config.py file"
    )
    parser.add_argument(
        "--nowandb",
        dest="log_wandb",
        action="store_false",                    # when present -> False
        help="Disable Weights & Biases logging",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from latest_checkpoint.pth in the experiment's log directory",
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    config = load_config(config_path)
    name = config_path.stem

    train(config, name, log_wandb=args.log_wandb, local_logging=True, resume=args.resume)

    
    

    
