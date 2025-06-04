# models_vit.py

from functools import partial
import torch
import torch.nn as nn
import timm
import timm.models.vision_transformer as vit_mod


class VisionTransformer(vit_mod.VisionTransformer):
    """Vision Transformer with optional global average pooling on patch tokens."""
    def __init__(self, global_pool=False, **kwargs):
        super().__init__(**kwargs)
        self.global_pool = global_pool
        if self.global_pool:
            # create an extra norm for the pooled output
            norm_layer = kwargs.get('norm_layer', nn.LayerNorm)
            embed_dim  = kwargs['embed_dim']
            self.fc_norm = norm_layer(embed_dim)
            # drop the original class-token norm
            del self.norm

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        B = x.size(0)
        x = self.patch_embed(x)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        x = self.pos_drop(x)

        for blk in self.blocks:
            x = blk(x)

        if self.global_pool:
            # mean-pool *excluding* the cls token
            x = x[:, 1:].mean(dim=1, keepdim=True)
            x = self.fc_norm(x)
            return x.view(B, -1)   # shape (B, embed_dim)
        else:
            x = self.norm(x)
            return x[:, 0]          # shape (B, embed_dim)


def load_retfound_mae(checkpoint_path: str, global_pool: bool = True) -> VisionTransformer:
    """Load the RETFound-MAE ViT-L/16 pretrained checkpoint."""
    model = VisionTransformer(
        patch_size=16, embed_dim=1024, depth=24, num_heads=16,
        mlp_ratio=4, qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        global_pool=global_pool,
    )
    ckpt = torch.load(checkpoint_path, map_location='cpu')
    missing, unexpected = model.load_state_dict(ckpt['model'], strict=False)
    print(f"MAE loaded. Missing keys: {missing}, Unexpected: {unexpected}")
    return model


def load_retfound_dinov2(checkpoint_path: str = None, global_pool: bool = True) -> VisionTransformer:
    """
    Load the ViT-L/14 DINOv2 model.
    If `checkpoint_path` is None, you get the official pretrained weights from timm.
    Otherwise we load your local .pth (expects a 'teacher' key).
    """
    # timm’s model is also a VisionTransformer under the hood, so we can swap in our subclass 🌟
    model = VisionTransformer(
        global_pool=global_pool,
        **timm.create_model(
            'vit_large_patch14_dinov2.lvd142m',
            pretrained=(checkpoint_path is None),
            img_size=224,
            num_classes=0,       # we only need features
        ).state_dict()         # unpack timm’s default init into ours
    )

    if checkpoint_path:
        ckpt = torch.load(checkpoint_path, map_location='cpu')
        missing, unexpected = model.load_state_dict(ckpt['teacher'], strict=False)
        print(f"DINOv2 loaded. Missing keys: {missing}, Unexpected: {unexpected}")

    return model
