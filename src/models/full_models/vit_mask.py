import math
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from src.models.encoders.vit import ViTEncoder


class MaskedCrossAttentionPool(nn.Module):
    """Single masked cross-attention block that pools patch features into slots.

    - Query for each slot = masked mean-pool of the feature map within its region
      (also the residual identity / warm start).
    - KV = the full feature map.
    - Optional per-slot attention bias restricts attention to within the region.

    Output: (slots, attn_map, avg_pooled) with shapes
    (B, K, D), (B, num_heads, K, H, W), (B, K, D).
    """

    def __init__(self, dim, num_heads=8, mlp_ratio=4.0, use_attention_bias=True,
                 use_residual=True, zero_init_residual=True):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.use_residual = use_residual
        self.use_attention_bias = use_attention_bias
        if zero_init_residual and not use_residual:
            warnings.warn(
                "zero_init_residual=True with use_residual=False makes the slot output zero at init."
            )

        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim)

        self.norm_mlp = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

        if zero_init_residual:
            # At init, output = q_init = mean-pool: a warm start that strictly
            # dominates mean-pool and can only improve.
            nn.init.zeros_(self.out_proj.weight)
            nn.init.zeros_(self.out_proj.bias)
            nn.init.zeros_(self.mlp[-1].weight)
            nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, feat, mask, present=None):
        """
        feat:    (B, D, H, W)   feature map
        mask:    (B, K, H, W)   non-negative per-slot weights, >0 in-region
        present: (B, K) bool, optional. Inferred from mask if not given.
        returns: slot (B, K, D), attn_map (B, num_heads, K, H, W), avg_pooled (B, K, D)
        """
        B, D, H, W = feat.shape
        K = mask.shape[1]
        N = H * W

        feat_seq = feat.flatten(2).transpose(1, 2)         # (B, N, D)
        mask_seq = mask.flatten(2)                          # (B, K, N)

        if present is None:
            present = mask_seq.sum(-1) > 0                  # (B, K)

        # Masked mean: residual identity (warm start) and the attention query.
        normed = mask_seq / (mask_seq.sum(-1, keepdim=True) + 1e-8)
        mean_pooled = torch.einsum("bkn,bnd->bkd", normed, feat_seq)  # (B, K, D)
        q_init = mean_pooled

        q_n = self.norm_q(q_init)
        kv_n = self.norm_kv(feat_seq)
        q = self.q_proj(q_n).reshape(B, K, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kv_n).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_n).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        # Per-slot bias: -inf outside the region, 0 inside. Broadcasts over heads.
        bias = torch.zeros(B, 1, K, N, device=feat.device, dtype=q.dtype)
        bias = bias.masked_fill(mask_seq.unsqueeze(1) == 0, float("-inf"))

        # Empty slots would have an all-(-inf) row -> softmax NaN. Zero their bias;
        # their output is zeroed below via `present`.
        empty = ~present
        if empty.any():
            empty_mask = empty.view(B, 1, K, 1).expand_as(bias)
            bias = torch.where(empty_mask, torch.zeros_like(bias), bias)

        scale = 1.0 / math.sqrt(self.head_dim)
        attn_logits = torch.matmul(q, k.transpose(-2, -1)) * scale  # (B, h, K, N)
        if self.use_attention_bias:
            attn_logits = attn_logits + bias
        attn_weights = F.softmax(attn_logits, dim=-1)               # (B, h, K, N)
        out = torch.matmul(attn_weights, v)                         # (B, h, K, head_dim)
        out = out.transpose(1, 2).reshape(B, K, D)                  # (B, K, D)

        attn_contrib = self.out_proj(out)
        slot = (q_init + attn_contrib) if self.use_residual else attn_contrib
        slot = slot + self.mlp(self.norm_mlp(slot))

        slot = slot * present.unsqueeze(-1).to(slot.dtype)

        attn_map = attn_weights.reshape(B, self.num_heads, K, H, W)
        avg_pooled = mean_pooled * present.unsqueeze(-1).to(mean_pooled.dtype)
        return slot, attn_map, avg_pooled


class MaskViT(nn.Module):
    def __init__(self, model_config):
        super().__init__()
        self.encoder = ViTEncoder(
            model=model_config.get("vit_architecture", "vit_small_patch8_224"),
            drop_path_rate=model_config["drop_path_rate"],
            grad_checkpointing=model_config.get("grad_checkpointing", False),
        )
        self.freeze_encoder = model_config.get("freeze_encoder", False)
        if self.freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False
            self.encoder.eval()
        self.slot_dim = self.encoder.embed_dim
        self.slot_proj_dim = model_config["slot_proj_dim"]

        # Shared LeJEPA projection head: projects both the cls/image rep and the
        # pooled slots into the slot_proj_dim space the SIGReg / L2 losses live in.
        self.lejepa_projector = torchvision.ops.MLP(
            self.slot_dim, [2048, 2048, self.slot_proj_dim],
            norm_layer=model_config.get("slot_proj_norm_layer", None),
        )

        # Optional per-patch nonlinear projection applied *before* pooling patch
        # features into slots (in generate_slots). This makes a slot mean(MLP(x))
        # rather than MLP(mean(x)): the projector can absorb intra-object variance
        # into an object-identity code. Input is the LayerNorm'd
        # `normed_feature_maps`; the head ends in a LayerNorm so its output stays
        # in that normalized regime. D -> D so the slot path shape is unchanged.
        self.use_prepool_proj = model_config.get("use_prepool_proj", False)
        if self.use_prepool_proj:
            prepool_hidden = model_config.get("prepool_proj_hidden", 2048)
            self.prepool_proj = nn.Sequential(
                nn.Linear(self.slot_dim, prepool_hidden),
                nn.GELU(),
                nn.Linear(prepool_hidden, self.slot_dim),
                nn.LayerNorm(self.slot_dim),
            )

        # Dedicated per-patch projection head for the within-view patch InfoNCE
        # loss (patch_infonce); its own embedding space so it doesn't fight the
        # other heads' geometry. D -> slot_proj_dim with a trailing LayerNorm;
        # the loss L2-normalizes.
        self.use_infonce_proj = model_config.get("use_infonce_proj", False)
        if self.use_infonce_proj:
            infonce_hidden = model_config.get("infonce_proj_hidden", 2048)
            self.infonce_proj = nn.Sequential(
                nn.Linear(self.slot_dim, infonce_hidden),
                nn.GELU(),
                nn.Linear(infonce_hidden, self.slot_proj_dim),
                nn.LayerNorm(self.slot_proj_dim),
            )

        self.feature_map_norm = nn.LayerNorm(self.slot_dim)
        # Learned-slot pooler. `use_learned_slots` gates everything that
        # distinguishes object-LeJEPA from a mean-pool baseline.
        self.use_cross_attention = model_config.get("use_cross_attn", False)
        self.use_learned_slots = self.use_cross_attention
        if self.use_cross_attention:
            self.cross_attn_pool = MaskedCrossAttentionPool(
                self.slot_dim,
                num_heads=8,
                use_attention_bias=model_config.get("use_cross_attn_bias", True),
                use_residual=model_config.get("use_cross_attn_residual", True),
                zero_init_residual=model_config.get("zero_init_cross_attn_residual", True),
            )

        self.norm_slots = model_config.get("norm_slots", False)
        if self.norm_slots:
            self.slot_out_norm = nn.LayerNorm(self.slot_dim)

        self.require_min_mask_size = model_config.get("require_min_mask_size", False)
        self.mask_min_size = model_config.get("mask_min_size", 1)

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        return self

    def forward(self, input_dict):
        """Forward pass."""
        output_dict = dict(input_dict)

        view_indices = sorted({
            key.split("_", 1)[1]
            for key in input_dict
            if key.startswith("image_") and f"segmentation_{key.split('_', 1)[1]}" in input_dict
        })
        assert len(view_indices) > 0, (
            "MaskViT requires at least one view with both image_<idx> and "
            "segmentation_<idx> present in the input dict."
        )

        num_partitions = input_dict.get("num_partitions", None)
        if num_partitions is None:
            num_partitions = 0
            for idx in view_indices:
                segmentation = input_dict[f"segmentation_{idx}"]
                if segmentation.dim() == 5:
                    num_partitions = max(num_partitions, segmentation.shape[2])
                else:
                    num_partitions = max(num_partitions, int(segmentation.max().item()) + 1)
        else:
            num_partitions = int(num_partitions)

        for idx in view_indices:
            image = input_dict[f"image_{idx}"]
            segmentation = input_dict[f"segmentation_{idx}"]

            N, V, C, H, W = image.shape
            H_enc = H // self.encoder.patch_size
            W_enc = W // self.encoder.patch_size
            D = self.encoder.embed_dim

            cached_feature_maps = input_dict.get(f"feature_maps_{idx}", None)
            cached_cls = input_dict.get(f"cls_token_{idx}", None)
            if cached_feature_maps is not None and cached_cls is not None:
                feature_maps = cached_feature_maps
                cls = cached_cls
            else:
                vit_dict = self.encoder(image.reshape(N * V, C, H, W))
                feature_maps = vit_dict["feature_map"].reshape(N, V, D, H_enc, W_enc)
                cls = vit_dict["cls"].reshape(N, V, D)
            projected_cls = self.lejepa_projector(cls.reshape(N * V, D)).reshape(N, V, self.slot_proj_dim)

            normed_feature_maps = self.feature_map_norm(feature_maps.permute(0, 1, 3, 4, 2)).permute(0, 1, 4, 2, 3)

            p_h = H // H_enc
            p_w = W // W_enc

            if segmentation.dim() == 5:
                # Soft mask: (N, V, K, H, W) with non-negative per-slot weights.
                K_seg = segmentation.shape[2]
                seg_down = F.avg_pool2d(
                    segmentation.reshape(N * V * K_seg, 1, H, W).float(),
                    kernel_size=(p_h, p_w),
                    stride=(p_h, p_w),
                ).reshape(N, V, K_seg, H_enc, W_enc)
            else:
                seg_patches = (segmentation.view(N * V, H_enc, p_h, W_enc, p_w)
                            .permute(0, 1, 3, 2, 4)
                            .reshape(N * V * H_enc * W_enc, p_h * p_w))

                counts = torch.zeros(seg_patches.shape[0], num_partitions,
                                    device=image.device, dtype=torch.float32)
                counts.scatter_add_(1, seg_patches.long(),
                                    torch.ones_like(seg_patches, dtype=torch.float32))
                counts /= (p_h * p_w)

                seg_down = (counts.reshape(N, V, H_enc, W_enc, num_partitions)
                            .permute(0, 1, 4, 2, 3))

            if self.require_min_mask_size:
                present = (seg_down.sum(dim=(-1, -2)) > self.mask_min_size)    # (N, V, K)
            else:
                present = (seg_down.sum(dim=(-1, -2)) > 0)

            K = seg_down.shape[2]

            slot_outputs = self.generate_slots(normed_feature_maps, seg_down, present, feature_maps)
            slots = slot_outputs["slots"]
            attention_maps = slot_outputs["attention_maps"]
            avg_pooled = slot_outputs["avg_pooled"]
            prepool_proj_feature_maps = slot_outputs["prepool_proj_feature_maps"]
            slots = slots * present.unsqueeze(-1).to(slots.dtype)

            if self.norm_slots:
                slots_for_proj = self.slot_out_norm(slots)
            else:
                slots_for_proj = slots

            flat_slots = slots_for_proj.reshape(N * V * K, D)
            present_flat_slots = flat_slots[present.view(-1)]
            present_projected_slots = self.lejepa_projector(present_flat_slots)
            projected_slots = torch.zeros(N * V * K, self.slot_proj_dim,
                                          device=present_projected_slots.device,
                                          dtype=present_projected_slots.dtype)
            projected_slots[present.view(-1)] = present_projected_slots
            projected_slots = projected_slots.reshape(N, V, K, self.slot_proj_dim)

            # Per-patch contrastive embedding for the within-view patch InfoNCE
            # loss, into its own head so the contrastive geometry stays separate.
            # Train-only.
            if self.use_infonce_proj:
                flat_for_infonce = feature_maps.permute(0, 1, 3, 4, 2).reshape(N * V * H_enc * W_enc, D)
                infonce_proj_feature_maps = self.infonce_proj(flat_for_infonce).reshape(N, V, H_enc, W_enc, self.slot_proj_dim).permute(0, 1, 4, 2, 3)

            instance_arange = (
                torch.arange(num_partitions, device=image.device)
                .view(1, 1, num_partitions)
                .expand(N, V, num_partitions)
            )
            instance_idx = torch.where(
                present, instance_arange, torch.full_like(instance_arange, -1)
            )

            area_full_pixels = input_dict.get("area_full_pixels", None)
            crop_area_orig = input_dict.get(f"crop_area_orig_{idx}", None)
            # Only compute slot_coverage when the segmentation K matches the
            # instance_meta K (per-object coverage is undefined otherwise).
            if (
                area_full_pixels is not None
                and crop_area_orig is not None
                and area_full_pixels.shape[-1] == seg_down.shape[2]
            ):
                area_v_frac_of_view = seg_down.sum(dim=(-1, -2)) / (H_enc * W_enc)
                area_full_f = area_full_pixels.to(area_v_frac_of_view.dtype)
                valid_k = (area_full_f > 0).to(area_v_frac_of_view.dtype)
                denom = area_full_f.clamp(min=1)
                slot_coverage = (
                    area_v_frac_of_view * crop_area_orig.unsqueeze(-1)
                    / denom.unsqueeze(1)
                )
                slot_coverage = (slot_coverage * valid_k.unsqueeze(1)).clamp(min=0.0, max=1.0)
                output_dict[f"slot_coverage_{idx}"] = slot_coverage

            output_dict[f"instance_idx_{idx}"] = instance_idx

            output_dict[f"feature_maps_{idx}"] = feature_maps
            if self.use_infonce_proj:
                output_dict[f"infonce_proj_feature_maps_{idx}"] = infonce_proj_feature_maps
            output_dict[f"normed_feature_maps_{idx}"] = normed_feature_maps
            if prepool_proj_feature_maps is not None:
                output_dict[f"prepool_proj_feature_maps_{idx}"] = prepool_proj_feature_maps
            output_dict[f"cls_token_{idx}"] = cls
            output_dict[f"proj_cls_{idx}"] = projected_cls
            output_dict[f"seg_down_{idx}"] = seg_down

            output_dict[f"attention_maps_{idx}"] = attention_maps
            output_dict[f"avg_pooled_{idx}"] = avg_pooled
            output_dict[f"slots_{idx}"] = slots
            output_dict[f"proj_slots_{idx}"] = projected_slots
            output_dict[f"slot_presence_{idx}"] = present.float()

        output_dict["proj_slots"] = torch.cat([output_dict[f"proj_slots_{idx}"] for idx in view_indices], dim=1)
        output_dict["slots"] = torch.cat([output_dict[f"slots_{idx}"] for idx in view_indices], dim=1)
        output_dict["slot_presence"] = torch.cat([output_dict[f"slot_presence_{idx}"] for idx in view_indices], dim=1)
        output_dict["cls"] = torch.cat([output_dict[f"cls_token_{idx}"] for idx in view_indices], dim=1)
        output_dict["proj_cls"] = torch.cat([output_dict[f"proj_cls_{idx}"] for idx in view_indices], dim=1)
        output_dict["instance_idx"] = torch.cat([output_dict[f"instance_idx_{idx}"] for idx in view_indices], dim=1)
        if all(f"slot_coverage_{idx}" in output_dict for idx in view_indices):
            output_dict["slot_coverage"] = torch.cat(
                [output_dict[f"slot_coverage_{idx}"] for idx in view_indices], dim=1
            )
        return output_dict

    def generate_slots(self, normed_feature_maps, seg_down, present=None, feature_maps=None):
        N, V, num_partitions, H_enc, W_enc = seg_down.shape
        _, _, D, _, _ = normed_feature_maps.shape

        # avg_pooled is a fixed reference: the *raw* encoder feature maps masked-
        # mean-pooled over the segmentation, identical regardless of the slot
        # aggregation (mean / cross-attn) so they stay comparable.
        # Falls back to normed features only if the raw maps were not provided.
        norm_seg_down = seg_down / (seg_down.sum(dim=(-1, -2), keepdim=True) + 1e-8)
        avg_src = feature_maps if feature_maps is not None else normed_feature_maps
        avg_pooled = torch.einsum("nvdhw,nvkhw->nvkd", avg_src, norm_seg_down)

        prepool_proj_feature_maps = None
        if self.use_prepool_proj:
            # Project each patch (D -> D) before it is pooled into a slot, so the
            # slot is mean(MLP(x)) rather than MLP(mean(x)). Local to this method;
            # the caller's normed_feature_maps is left untouched.
            normed_feature_maps = self.prepool_proj(
                normed_feature_maps.permute(0, 1, 3, 4, 2)
            ).permute(0, 1, 4, 2, 3)
            prepool_proj_feature_maps = normed_feature_maps

        reshaped_present = None
        if present is not None:
            reshaped_present = present.reshape(N * V, num_partitions)

        if self.use_cross_attention:
            slots, attn_map, _ = self.cross_attn_pool(
                normed_feature_maps.reshape(N * V, D, H_enc, W_enc),
                seg_down.reshape(N * V, num_partitions, H_enc, W_enc),
                reshaped_present,
            )
            slots = slots.reshape(N, V, num_partitions, D)
            attention_maps = attn_map.reshape(N, V, self.cross_attn_pool.num_heads, num_partitions, H_enc, W_enc)
        else:
            slots = torch.einsum("nvdhw,nvkhw->nvkd", normed_feature_maps, norm_seg_down)
            attention_maps = seg_down
        return {
            "slots": slots,
            "attention_maps": attention_maps,
            "avg_pooled": avg_pooled,
            "prepool_proj_feature_maps": prepool_proj_feature_maps,
        }

    def get_parameter_groups(self):
        param_groups = {}
        for name, module in self.named_children():
            if all(not p.requires_grad for p in module.parameters()):
                continue
            param_groups[name] = list(module.parameters())
        return param_groups
