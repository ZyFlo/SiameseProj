import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import warnings

warnings.filterwarnings("ignore")


class GeMPooling(nn.Module):
    """
    Generalized Mean Pooling (GeM).
    Instead of plain AvgPool, pools with exponent p (learnable or fixed).
    Formula:  (1 / hw) * sum_i (x_i^p))^(1/p)
    """
    def __init__(self, p: float = 3.0, eps: float = 1e-6, learn_p: bool = False):
        super().__init__()
        self.eps = eps
        if learn_p:
            self.p = nn.Parameter(torch.ones(1) * p)
        else:
            self.p = torch.tensor(p)
        self.learn_p = learn_p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (B, C, H, W)
        p = torch.clamp(self.p, min=self.eps)
        x = x.clamp(min=self.eps).pow(p)
        # Do average pooling over H, W
        x = F.adaptive_avg_pool2d(x, (1, 1))
        return x.pow(1.0 / p)

class ResidualNeck(nn.Module):
    def __init__(self, out_feats, embedding_dim, hidden_dim=512, dropout=0.3):
        super().__init__()
        self.input_proj = nn.Linear(out_feats, hidden_dim, bias=False)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        
        self.block = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim, bias=False),
            nn.BatchNorm1d(hidden_dim),
        )
        
        self.output_proj = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embedding_dim, bias=False),
            nn.BatchNorm1d(embedding_dim),
        )
        
    def forward(self, x):
        x = self.bn1(self.input_proj(x))
        identity = x
        x = self.block(x)
        x = x + identity
        x = self.output_proj(x)
        return x


class MultiScaleNeck(nn.Module):
    def __init__(self, out_feats, embedding_dim, dropout=0.3):
        super().__init__()
        branch_dim = embedding_dim // 3
        remainder = embedding_dim - (branch_dim * 3)
        
        self.branch1 = nn.Sequential(
            nn.Linear(out_feats, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, branch_dim, bias=False),
        )
        
        self.branch2 = nn.Sequential(
            nn.Linear(out_feats, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, branch_dim, bias=False),
        )
        
        self.branch3 = nn.Sequential(
            nn.Linear(out_feats, 1024, bias=False),
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(1024, branch_dim + remainder, bias=False),
        )
        
        self.final_bn = nn.BatchNorm1d(embedding_dim)
        
    def forward(self, x):
        out1 = self.branch1(x)
        out2 = self.branch2(x)
        out3 = self.branch3(x)
        out = torch.cat([out1, out2, out3], dim=1)
        return self.final_bn(out)


class GatedNeck(nn.Module):
    def __init__(self, out_feats, embedding_dim, hidden_dim=512, dropout=0.3):
        super().__init__()
        self.transform = nn.Sequential(
            nn.Linear(out_feats, hidden_dim, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.Tanh(),
        )
        
        self.gate = nn.Sequential(
            nn.Linear(out_feats, hidden_dim, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.Sigmoid(),
        )
        
        self.output = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embedding_dim, bias=False),
            nn.BatchNorm1d(embedding_dim),
        )
        
    def forward(self, x):
        h = self.transform(x)
        g = self.gate(x)
        gated = h * g
        return self.output(gated)


def build_neck(neck_type, out_feats, embedding_dim, hidden_dim=512, dropout=0.3, bottleneck_dim=256):
    """
    Factory function to build different neck architectures.
    
    Args:
        neck_type: str, one of ['minimal', 'single', 'deep_narrow', 'wide_shallow',
                                 'bottleneck', 'residual', 'prelu', 'multiscale', 
                                 'gated', 'layernorm']
        out_feats: int, backbone output features
        embedding_dim: int, final embedding dimension
        hidden_dim: int, hidden layer dimension
        dropout: float, dropout probability
        bottleneck_dim: int, dimension for bottleneck architecture
    """
    neck_type = neck_type.lower()
    
    if neck_type == 'minimal':
        return nn.Sequential(
            nn.Linear(out_feats, embedding_dim, bias=False),
            nn.BatchNorm1d(embedding_dim),
        )
    
    elif neck_type == 'single':
        return nn.Sequential(
            nn.Linear(out_feats, hidden_dim, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embedding_dim, bias=False),
            nn.BatchNorm1d(embedding_dim),
        )
    
    elif neck_type == 'deep_narrow':
        hidden1 = max(512, out_feats // 2)
        hidden2 = max(256, embedding_dim * 2)
        return nn.Sequential(
            nn.Linear(out_feats, hidden1, bias=False),
            nn.BatchNorm1d(hidden1),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.67),
            nn.Linear(hidden1, hidden2, bias=False),
            nn.BatchNorm1d(hidden2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.67),
            nn.Linear(hidden2, embedding_dim, bias=False),
            nn.BatchNorm1d(embedding_dim),
        )
    
    elif neck_type == 'wide_shallow':
        wide_hidden = max(1024, out_feats * 2)
        return nn.Sequential(
            nn.Linear(out_feats, wide_hidden, bias=False),
            nn.BatchNorm1d(wide_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout + 0.1),
            nn.Linear(wide_hidden, embedding_dim, bias=False),
            nn.BatchNorm1d(embedding_dim),
        )
    
    elif neck_type == 'bottleneck':
        return nn.Sequential(
            nn.Linear(out_feats, bottleneck_dim, bias=False),
            nn.BatchNorm1d(bottleneck_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(bottleneck_dim, bottleneck_dim * 2, bias=False),
            nn.BatchNorm1d(bottleneck_dim * 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(bottleneck_dim * 2, embedding_dim, bias=False),
            nn.BatchNorm1d(embedding_dim),
        )
    
    elif neck_type == 'residual':
        return ResidualNeck(out_feats, embedding_dim, hidden_dim, dropout)
    
    elif neck_type == 'prelu':
        return nn.Sequential(
            nn.Linear(out_feats, hidden_dim, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.PReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embedding_dim, bias=False),
            nn.BatchNorm1d(embedding_dim),
        )
    
    elif neck_type == 'multiscale':
        return MultiScaleNeck(out_feats, embedding_dim, dropout)
    
    elif neck_type == 'gated':
        return GatedNeck(out_feats, embedding_dim, hidden_dim, dropout)
    
    elif neck_type == 'layernorm':
        return nn.Sequential(
            nn.Linear(out_feats, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
        )
    
    else:
        raise ValueError(f"Unknown neck_type: {neck_type}. Choose from: "
                        "minimal, single, deep_narrow, wide_shallow, bottleneck, "
                        "residual, prelu, multiscale, gated, layernorm")

class EmbeddingNet(nn.Module):
    def __init__(
        self,
        embedding_dim: int = 128,
        backbone_name: str = "resnet50",
        pretrained: bool = True,
        freeze_backbone: bool = False,
        neck_type: str = "single",  # options: see build_neck
        use_neck: bool = True,
        neck_hidden_dim: int = 512,
        neck_bottleneck_dim: int = 256,
        p_dropout: float = 0.3,
        pooling_type: str = "gem",  # options: "avg", "gem"
        gem_p: float = 3.0,
        gem_learn_p: bool = False,
    ):
        """
        EmbeddingNet produces a fixed-length embedding from an input image.
        - Supports several backbones (resnet18/34/50, efficientnet_b0, mobilenet_v3, vgg16).
        - After feature extractor, applies either AvgPool or GeMPool, then projects through a small 'neck'.
        """
        super().__init__()
        self.backbone_name = backbone_name.lower()
        self.use_neck = use_neck

        # ---- Backbone selection ----
        if self.backbone_name == "resnet18":
            backbone = models.resnet18(
                weights=models.ResNet18_Weights.DEFAULT if pretrained else None
            )
            out_feats = backbone.fc.in_features
            self.features = nn.Sequential(*list(backbone.children())[:-2])  # up to last conv block
        elif self.backbone_name == "resnet34":
            backbone = models.resnet34(
                weights=models.ResNet34_Weights.DEFAULT if pretrained else None
            )
            out_feats = backbone.fc.in_features
            self.features = nn.Sequential(*list(backbone.children())[:-2])
        elif self.backbone_name == "resnet50":
            backbone = models.resnet50(
                weights=models.ResNet50_Weights.DEFAULT if pretrained else None
            )
            out_feats = backbone.fc.in_features
            self.features = nn.Sequential(*list(backbone.children())[:-2])
        elif self.backbone_name == "efficientnet_b0":
            eff = models.efficientnet_b0(
                weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            )
            # EfficientNet-B0’s classifier is [Dropout, Linear], so the in_features is eff.classifier[1].in_features
            out_feats = eff.classifier[1].in_features
            self.features = eff.features  # no classifier
        elif self.backbone_name == "mobilenet_v3":
            mob = models.mobilenet_v3_large(
                weights=models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
            )
            # mobilenet_v3 classifier is [Linear(in_feats->1024), Hardswish, Dropout, Linear(1024->out_classes)]
            out_feats = mob.classifier[0].in_features
            self.features = mob.features
        elif self.backbone_name == "vgg16":
            vgg = models.vgg16(
                weights=models.VGG16_Weights.DEFAULT if pretrained else None
            )
            out_feats = 512  # VGG16 conv output channels before pooling
            self.features = vgg.features
        else:
            raise ValueError(f"Unsupported backbone: {self.backbone_name}")

        # ---- Freeze backbone if requested ----
        if freeze_backbone:
            for param in self.features.parameters():
                param.requires_grad = False

        # ---- Pooling layer ----
        if pooling_type == "gem":
            self.pool = GeMPooling(p=gem_p, learn_p=gem_learn_p)
        else:
            self.pool = nn.AdaptiveAvgPool2d((1, 1))

        # ---- Neck / Projection head ----
        #if self.use_neck:
        self.neck = nn.Sequential(
            nn.Linear(out_feats, neck_hidden_dim, bias=False),
            nn.BatchNorm1d(neck_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p_dropout),
            nn.Linear(neck_hidden_dim, embedding_dim, bias=False),
            nn.BatchNorm1d(embedding_dim),
        )
        # else:
        #     # if no neck, directly map to embedding_dim
        #     self.neck = nn.Sequential(
        #         nn.Linear(out_feats, embedding_dim, bias=False),
        #         nn.BatchNorm1d(embedding_dim),
        #     )

        # initialize neck layers
        self._initialize_neck()

    def _initialize_neck(self):
        for m in self.neck.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm1d, nn.LayerNorm)):
                if hasattr(m, 'weight') and m.weight is not None:
                    nn.init.ones_(m.weight)
                if hasattr(m, 'bias') and m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 1) extract features (B, C, H, W)
        feats = self.features(x)

        # 2) pooling → (B, C, 1, 1) → flatten to (B, C)
        feats = self.pool(feats).view(feats.size(0), -1)

        # 3) projection (neck) → (B, embedding_dim)
        emb = self.neck(feats)

        # 4) L2 normalization
        emb = F.normalize(emb, p=2, dim=1)
        return emb

    def freeze_backbone_layers(self, layer_names=None):
        """
        Freeze specific named layers in the backbone.  
        If layer_names is None, freeze the entire backbone.
        layer_names: list of strings to match in parameter names (e.g., ['layer4', 'layer3'])
        """
        if layer_names is None:
            for param in self.features.parameters():
                param.requires_grad = False
        else:
            for name, param in self.features.named_parameters():
                if any(layer_name in name for layer_name in layer_names):
                    param.requires_grad = False

    def unfreeze_backbone_layers(self, layer_names=None):
        """
        Unfreeze specific named layers in the backbone.
        If layer_names is None, unfreeze the entire backbone.
        """
        if layer_names is None:
            for param in self.features.parameters():
                param.requires_grad = True
        else:
            for name, param in self.features.named_parameters():
                if any(layer_name in name for layer_name in layer_names):
                    param.requires_grad = True


class SiameseNetwork(nn.Module):
    def __init__(
        self,
        embedding_dim: int = 128,
        backbone_name: str = "resnet50",
        pretrained: bool = True,
        freeze_backbone: bool = False,
        neck_type: str = "single",  # options: see build_neck
        use_neck: bool = True,
        neck_hidden_dim: int = 512,
        neck_bottleneck_dim: int = 256,
        p_dropout: float = 0.3,
        classifier_hidden_dim: int = 512,
        classification_dropout: float = 0.4,
        distance_metric: str = "cosine",  # options: "cosine", "euclidean"
    ):
        """
        SiameseNetwork wraps two EmbeddingNets (shared weights) and a classifier head.
        Forward returns: emb1, emb2, dist (similarity or distance), logit (for BCEWithLogitsLoss).
        """
        super().__init__()
        self.embedding_net = EmbeddingNet(
            embedding_dim=embedding_dim,
            backbone_name=backbone_name,
            pretrained=pretrained,
            freeze_backbone=freeze_backbone,
            neck_type=neck_type,
            use_neck=use_neck,
            neck_hidden_dim=neck_hidden_dim,
            neck_bottleneck_dim=neck_bottleneck_dim,
            p_dropout=p_dropout,
        )

        self.distance_metric = distance_metric.lower()
        if self.distance_metric not in ("cosine", "euclidean"):
            raise ValueError("distance_metric must be either 'cosine' or 'euclidean'")

        # classifier: input is [|emb1 - emb2|, emb1 * emb2] → two dense layers → logit
        self.classifier = nn.Sequential(
            nn.Linear(2 * embedding_dim, classifier_hidden_dim, bias=False),
            nn.BatchNorm1d(classifier_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(classification_dropout),
            nn.Linear(classifier_hidden_dim, 1, bias=True),
        )

        self._initialize_classifier()

    def _initialize_classifier(self):
        for m in self.classifier:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor):
        """
        Args:
            x1, x2: image tensors (B, C, H, W).
        Returns:
            emb1, emb2 : (B, embedding_dim) L2-normalized embeddings
            dist       : (B,) similarity or distance depending on `distance_metric`
            logit      : (B,) raw score (for BCEWithLogitsLoss)
        """
        # 1) shared embedding
        emb1 = self.embedding_net(x1)  # (B, D)
        emb2 = self.embedding_net(x2)  # (B, D)

        # 2) distance or similarity
        if self.distance_metric == "cosine":
            dist = F.cosine_similarity(emb1, emb2, dim=1)  # in [-1, 1]
        else:
            # Euclidean distance → non-negative
            dist = torch.norm(emb1 - emb2, p=2, dim=1)

        # 3) build classifier features
        diff_feats = torch.abs(emb1 - emb2)   # (B, D)
        prod_feats = emb1 * emb2             # (B, D)
        cat_feats = torch.cat([diff_feats, prod_feats], dim=1)  # (B, 2D)

        # 4) classifier logit
        logit = self.classifier(cat_feats).squeeze(1)  # (B,)
        return emb1, emb2, dist, logit

    def freeze_backbone(self):
        """Freeze all backbone parameters."""
        for param in self.embedding_net.features.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self):
        """Unfreeze all backbone parameters."""
        for param in self.embedding_net.features.parameters():
            param.requires_grad = True

    def freeze_backbone_layers(self, layer_names=None):
        """Proxy to EmbeddingNet.freeze_backbone_layers."""
        self.embedding_net.freeze_backbone_layers(layer_names=layer_names)

    def unfreeze_backbone_layers(self, layer_names=None):
        """Proxy to EmbeddingNet.unfreeze_backbone_layers."""
        self.embedding_net.unfreeze_backbone_layers(layer_names=layer_names)
