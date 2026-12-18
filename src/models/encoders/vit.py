import torch
from torch import nn
import timm


class ViTEncoder(nn.Module):
    def __init__(self, model="vit_small_patch16_224", in_chans=3, drop_path_rate=0.1, grad_checkpointing=False):
        super().__init__()
        self.backbone = timm.create_model(
            model,
            pretrained=False,
            in_chans=in_chans,
            drop_path_rate=drop_path_rate,
            dynamic_img_size=True,
        )

        # Activation checkpointing trades recompute for memory: transformer
        # block activations are freed after forward and recomputed in backward.
        # Big win when many views are encoded per step (the dominant memory cost).
        if grad_checkpointing and hasattr(self.backbone, "set_grad_checkpointing"):
            self.backbone.set_grad_checkpointing(True)

        self.embed_dim = self.backbone.embed_dim
        self.patch_size = self.backbone.patch_embed.patch_size[0]
        self.num_prefix_tokens = self.backbone.num_prefix_tokens

    def forward(self, x):
        B, _, H, W = x.shape
        out = self.backbone.forward_features(x)
        if isinstance(out, dict):
            cls = out["x_norm_clstoken"]
            patches = out["x_norm_patchtokens"]
        else:
            cls = out[:, 0]
            patches = out[:, self.num_prefix_tokens:]
        H_enc, W_enc = H // self.patch_size, W // self.patch_size
        feature_map = patches.reshape(B, H_enc, W_enc, self.embed_dim).permute(0, 3, 1, 2)
        return {"cls": cls, "feature_map": feature_map}
