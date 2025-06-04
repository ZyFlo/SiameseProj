import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
import warnings
from tqdm import tqdm
import pandas as pd
import numpy as np
from models_vit import RETFound_mae  # from rmaphoh/RETFound_MAE repo

warnings.filterwarnings("ignore")

class EmbeddingNet(nn.Module):
    def __init__(self,
                 embedding_dim=128,
                 backbone_name="vgg16",
                 pretrained=True,
                 freeze_backbone=True,
                 use_neck=False,
                 neck_hidden_dim=256,
                 p_dropout=0.3,
                 # RETFound‑specific args:
                 img_size=224,
                 drop_path_rate=0.1):
        super().__init__()
        self.backbone_name = backbone_name.lower()
        self.pretrained     = pretrained
        self.freeze_backbone= freeze_backbone
        self.use_neck       = use_neck

        # —— RETFound branch ——
        if self.backbone_name == "retfound":
            # load VisionTransformer with MAE weights, global_pool → (B, 1024)
            backbone = RETFound_mae(
                img_size=img_size,
                num_classes=0,          # disable head
                drop_path_rate=drop_path_rate,
                global_pool=True
            )  # :contentReference[oaicite:10]{index=10}
            backbone_out_feats = backbone.embed_dim  # 1024 :contentReference[oaicite:11]{index=11}
            self.features    = backbone.forward_features
            self.global_pool = nn.Identity()

        # —— ResNet18 branch ——
        elif self.backbone_name == "resnet18":
            res = models.resnet18(
                weights=models.ResNet18_Weights.DEFAULT if pretrained else None
            )  # :contentReference[oaicite:12]{index=12}
            backbone_out_feats = res.fc.in_features
            self.features    = nn.Sequential(*list(res.children())[:-2])
            self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        # —— ResNet50 branch ——
        elif self.backbone_name == "resnet50":
            res = models.resnet50(
                weights=models.ResNet50_Weights.DEFAULT if pretrained else None
            )  # :contentReference[oaicite:13]{index=13}
            backbone_out_feats = res.fc.in_features
            self.features    = nn.Sequential(*list(res.children())[:-2])
            self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        # —— EfficientNet‑B0 branch ——
        elif self.backbone_name == "efficientnet_b0":
            eff = models.efficientnet_b0(
                weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            )  # :contentReference[oaicite:14]{index=14}
            backbone_out_feats = eff.classifier[1].in_features
            self.features    = eff.features
            self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        # —— MobileNet‑V3 branch ——
        elif self.backbone_name == "mobilenet_v3":
            mob = models.mobilenet_v3_large(
                weights=models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
            )  # :contentReference[oaicite:15]{index=15}
            backbone_out_feats = mob.classifier[0].in_features
            self.features    = mob.features
            self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        # —— VGG16 branch ——
        elif self.backbone_name == "vgg16":
            vgg = models.vgg16(
                weights=models.VGG16_Weights.DEFAULT if pretrained else None
            )  # :contentReference[oaicite:16]{index=16}
            backbone_out_feats = 512
            self.features    = vgg.features
            self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        else:
            raise ValueError(f"Unsupported backbone: {self.backbone_name}")

        # —— Freeze backbone if requested ——
        if freeze_backbone:
            for p in self.features.parameters():
                p.requires_grad = False  # :contentReference[oaicite:17]{index=17}

        # —— Neck definition ——
        if use_neck:
            self.neck = nn.Sequential(
                nn.Linear(backbone_out_feats, neck_hidden_dim),
                nn.BatchNorm1d(neck_hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(p_dropout),
                nn.Linear(neck_hidden_dim, embedding_dim),
            )  # :contentReference[oaicite:18]{index=18}
        else:
            self.neck = nn.Linear(backbone_out_feats, embedding_dim)

    def forward(self, x):
        feats = self.features(x)
        # if any 4D feature map remains, pool it
        if feats.dim() == 4:
            feats = self.global_pool(feats).flatten(1)
        emb = self.neck(feats)
        return F.normalize(emb, p=2, dim=1)

class SiameseNetwork(nn.Module):  #! CHANGE DETECTION
    def __init__(self,
                 embedding_dim=128,
                 backbone_name="resnet18",
                 pretrained=True,
                 freeze_backbone=True,
                 use_neck=True,
                 neck_hidden_dim=256,
                 p_dropout=0.3,
                 # RETFound or other precomputed flags unused here:
                 use_precomputed_backbone=False):
        """
        Siamese Network with shared EmbeddingNet backbone.
        Returns embeddings, contrastive distance, and a BCE logit.
        """
        super().__init__()
        # shared embedding subnetwork
        self.embedding_net = EmbeddingNet(
            embedding_dim=embedding_dim,
            backbone_name=backbone_name,
            pretrained=pretrained,
            freeze_backbone=freeze_backbone,
            use_neck=use_neck,
            neck_hidden_dim=neck_hidden_dim,
            p_dropout=p_dropout,
            use_precomputed_backbone=use_precomputed_backbone,
        )

        # classification head: cat(embed1, embed2) → logit
        self.classifier = nn.Sequential(
            nn.Linear(2 * embedding_dim, neck_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p_dropout),
            nn.Linear(neck_hidden_dim, 1)
        )

    def forward(self, x1: torch.Tensor, x2: torch.Tensor):
        """
        Args:
            x1, x2: image tensors of shape (B, C, H, W)
        Returns:
            emb1, emb2 : (B, embedding_dim) L2-normalized feature vectors
            dist       : (B,)   Euclidean distance = ||emb1 - emb2||₂
            logit      : (B,)   raw score for BCEWithLogitsLoss
        """
        # 1) compute embeddings for each branch
        emb1 = self.embedding_net(x1)
        emb2 = self.embedding_net(x2)

        # 2) contrastive distance
        dist = F.pairwise_distance(emb1, emb2, keepdim=False)  # ℓ₂ distance :contentReference[oaicite:2]{index=2}

        # 3) classification logit via concatenation
        cat_feats = torch.cat([emb1, emb2], dim=1)              # [B, 2*D] :contentReference[oaicite:3]{index=3}
        logit     = self.classifier(cat_feats).squeeze(1)       # [B]

        return emb1, emb2, dist, logit
