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


class EmbeddingNet(nn.Module):
    def __init__(
        self,
        embedding_dim: int = 128,
        backbone_name: str = "resnet50",
        pretrained: bool = True,
        freeze_backbone: bool = False,
        use_neck: bool = True,
        neck_hidden_dim: int = 512,
        p_dropout: float = 0.3,
        pooling_type: str = "gem",  # options: "avg", "gem"
        gem_p: float = 3.0,
        gem_learn_p: bool = False,
        custom_backbone_path: str = None,  # NEW: Path to saved model
        custom_backbone_feature_key: str = "embedding_net.backbone",  # NEW
        custom_backbone_out_feats: int = None,  # NEW: Output features
        custom_backbone_type: str = "auto",  # NEW: "cnn", "vit", or "auto"
    ):
        """
        EmbeddingNet produces a fixed-length embedding from an input image.
        - Supports CNN backbones (resnet18/34/50, efficientnet_b0, mobilenet_v3, vgg16)
        - Supports ViT backbones (loaded from checkpoint)
        - After feature extractor, applies pooling (for CNN) or uses CLS token (for ViT)
        """
        super().__init__()
        self.backbone_name = backbone_name.lower()
        self.use_neck = use_neck
        self.backbone_type = custom_backbone_type  # Will be set during loading

        # ---- Custom Backbone Loading (NEW) ----
        if custom_backbone_path is not None:
            out_feats = self._load_custom_backbone(
                custom_backbone_path, 
                custom_backbone_feature_key,
                custom_backbone_out_feats,
                custom_backbone_type
            )
        # ---- Standard CNN Backbone selection ----
        elif self.backbone_name == "resnet18":
            self.backbone_type = "cnn"
            backbone = models.resnet18(
                weights=models.ResNet18_Weights.DEFAULT if pretrained else None
            )
            out_feats = backbone.fc.in_features
            self.features = nn.Sequential(*list(backbone.children())[:-2])
        elif self.backbone_name == "resnet34":
            self.backbone_type = "cnn"
            backbone = models.resnet34(
                weights=models.ResNet34_Weights.DEFAULT if pretrained else None
            )
            out_feats = backbone.fc.in_features
            self.features = nn.Sequential(*list(backbone.children())[:-2])
        elif self.backbone_name == "resnet50":
            self.backbone_type = "cnn"
            backbone = models.resnet50(
                weights=models.ResNet50_Weights.DEFAULT if pretrained else None
            )
            out_feats = backbone.fc.in_features
            self.features = nn.Sequential(*list(backbone.children())[:-2])
        elif self.backbone_name == "efficientnet_b0":
            self.backbone_type = "cnn"
            eff = models.efficientnet_b0(
                weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            )
            out_feats = eff.classifier[1].in_features
            self.features = eff.features
        elif self.backbone_name == "mobilenet_v3":
            self.backbone_type = "cnn"
            mob = models.mobilenet_v3_large(
                weights=models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
            )
            out_feats = mob.classifier[0].in_features
            self.features = mob.features
        elif self.backbone_name == "vgg16":
            self.backbone_type = "cnn"
            vgg = models.vgg16(
                weights=models.VGG16_Weights.DEFAULT if pretrained else None
            )
            out_feats = 512
            self.features = vgg.features
        else:
            raise ValueError(f"Unsupported backbone: {self.backbone_name}")

        # ---- Freeze backbone if requested ----
        if freeze_backbone:
            for param in self.features.parameters():
                param.requires_grad = False

        # ---- Pooling layer (only for CNN) ----
        if self.backbone_type == "cnn":
            if pooling_type == "gem":
                self.pool = GeMPooling(p=gem_p, learn_p=gem_learn_p)
            else:
                self.pool = nn.AdaptiveAvgPool2d((1, 1))
        else:
            self.pool = None  # ViT doesn't need pooling

        # ---- Neck / Projection head ----
        if self.use_neck:
            self.neck = nn.Sequential(
                nn.Linear(out_feats, neck_hidden_dim, bias=False),
                nn.BatchNorm1d(neck_hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(p_dropout),
                nn.Linear(neck_hidden_dim, embedding_dim, bias=False),
                nn.BatchNorm1d(embedding_dim),
            )
        else:
            self.neck = nn.Sequential(
                nn.Linear(out_feats, embedding_dim, bias=False),
                nn.BatchNorm1d(embedding_dim),
            )

        # initialize neck layers
        self._initialize_neck()

    def _load_custom_backbone(
        self, 
        model_path: str, 
        feature_key: str = "embedding_net.backbone",
        out_feats: int = None,
        backbone_type: str = "auto"
    ) -> int:
        """
        Load a custom saved model as the backbone.
        Supports both CNN and ViT architectures.
        """
        print(f"Loading custom backbone from: {model_path}")
        
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
        
        # Handle different checkpoint formats
        if isinstance(checkpoint, dict):
            if 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
            elif 'model' in checkpoint:
                state_dict = checkpoint['model']
            elif 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
            else:
                state_dict = checkpoint
        else:
            state_dict = checkpoint
        
        # Extract only the backbone part
        backbone_state_dict = {}
        prefix = feature_key + "." if feature_key else ""
        
        for key, value in state_dict.items():
            if prefix and key.startswith(prefix):
                new_key = key[len(prefix):]
                backbone_state_dict[new_key] = value
            elif not prefix:
                backbone_state_dict[key] = value
        
        if not backbone_state_dict:
            raise ValueError(
                f"No parameters found with key '{feature_key}'. "
                f"Available keys: {list(state_dict.keys())[:5]}..."
            )
        
        print(f"Extracted {len(backbone_state_dict)} parameters for backbone")
        
        # Auto-detect backbone type if needed
        if backbone_type == "auto":
            # Check for ViT-specific layers
            has_patch_embed = any("patch_embed" in k for k in backbone_state_dict.keys())
            has_cls_token = any("cls_token" in k for k in backbone_state_dict.keys())
            has_pos_embed = any("pos_embed" in k for k in backbone_state_dict.keys())
            
            if has_patch_embed or has_cls_token or has_pos_embed:
                self.backbone_type = "vit"
                print("Detected Vision Transformer (ViT) architecture")
            else:
                self.backbone_type = "cnn"
                print("Detected CNN architecture")
        else:
            self.backbone_type = backbone_type
        
        # Load into proper architecture based on backbone type
        if self.backbone_type == "vit":
            print("Loading into Vision Transformer architecture...")
            try:
                import timm
            except ImportError:
                raise ImportError(
                    "timm library required for ViT backbone. Install with: pip install timm"
                )
            
            # Try to detect which ViT variant based on parameter shapes
            # Check embedding dimension from pos_embed or cls_token
            embed_dim = None
            for key, value in backbone_state_dict.items():
                if 'pos_embed' in key and len(value.shape) == 3:
                    embed_dim = value.shape[2]  # (1, num_patches, embed_dim)
                    break
                elif 'cls_token' in key and len(value.shape) == 3:
                    embed_dim = value.shape[2]
                    break
            
            # Determine model variant
            if embed_dim == 768:
                model_name = 'vit_base_patch16_224'
                print("Detected ViT-Base (embed_dim=768)")
            elif embed_dim == 1024:
                model_name = 'vit_large_patch16_224'
                print("Detected ViT-Large (embed_dim=1024)")
            else:
                model_name = 'vit_base_patch16_224'  # default
                print(f"Using default ViT-Base (detected embed_dim={embed_dim})")
            
            # Create the model without classification head
            self.features = timm.create_model(model_name, pretrained=False, num_classes=0)
            
            # Load the weights
            missing, unexpected = self.features.load_state_dict(backbone_state_dict, strict=False)
            if missing:
                print(f"Warning: {len(missing)} missing keys (expected for num_classes=0)")
            if unexpected:
                print(f"Warning: {len(unexpected)} unexpected keys")
            
            print("Successfully loaded ViT backbone with timm")
            
        else:
            # For CNN backbones, create a generic container
            from collections import OrderedDict
            
            class BackboneContainer(nn.Module):
                def __init__(self, state_dict):
                    super().__init__()
                    self._state_dict = state_dict
                
                def forward(self, x):
                    raise NotImplementedError(
                        "CNN backbone loaded as weights only. "
                        "Please provide the original model architecture."
                    )
            
            self.features = BackboneContainer(backbone_state_dict)
            try:
                self.features.load_state_dict(backbone_state_dict, strict=False)
                print("Loaded CNN backbone weights (forward pass may not work)")
            except Exception as e:
                print(f"Warning: Could not load state dict: {e}")
        
        # Determine output features
        if out_feats is None:
            if self.backbone_type == "vit":
                # For ViT, look for hidden dimension (usually in norm or attention layers)
                for key, value in backbone_state_dict.items():
                    if 'norm' in key and 'weight' in key and len(value.shape) == 1:
                        out_feats = value.shape[0]
                        print(f"Inferred ViT hidden dim from '{key}': {out_feats}")
                        break
            else:
                # For CNN, find last conv layer
                conv_layers = [(k, v) for k, v in backbone_state_dict.items() 
                              if 'weight' in k and len(v.shape) == 4]
                if conv_layers:
                    last_conv_name, last_conv_param = conv_layers[-1]
                    out_feats = last_conv_param.shape[0]
                    print(f"Inferred output features from '{last_conv_name}': {out_feats}")
            
            if out_feats is None:
                raise ValueError(
                    "Cannot automatically determine output features. "
                    "Please provide 'custom_backbone_out_feats' parameter."
                )
        
        print(f"Custom backbone loaded. Type: {self.backbone_type}, Output features: {out_feats}")
        return out_feats

    def _initialize_neck(self):
        for m in self.neck:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass handles both CNN and ViT backbones.
        """
        # 1) Extract features
        feats = self.features(x)
        
        # 2) Handle different backbone types
        if self.backbone_type == "vit":
            # ViT outputs sequence of tokens: (B, num_patches+1, hidden_dim)
            # Use CLS token (first token) as the representation
            if len(feats.shape) == 3:  # (B, N, D)
                feats = feats[:, 0, :]  # Take CLS token: (B, D)
            else:
                # If already (B, D), keep as is
                pass
        else:
            # CNN outputs spatial features: (B, C, H, W)
            # Apply pooling → (B, C, 1, 1) → flatten to (B, C)
            feats = self.pool(feats).view(feats.size(0), -1)
        
        # 3) Projection (neck) → (B, embedding_dim)
        emb = self.neck(feats)
        
        # 4) L2 normalization
        emb = F.normalize(emb, p=2, dim=1)
        return emb

    def freeze_backbone_layers(self, layer_names=None):
        """Freeze specific named layers in the backbone."""
        if layer_names is None:
            for param in self.features.parameters():
                param.requires_grad = False
        else:
            for name, param in self.features.named_parameters():
                if any(layer_name in name for layer_name in layer_names):
                    param.requires_grad = False

    def unfreeze_backbone_layers(self, layer_names=None):
        """Unfreeze specific named layers in the backbone."""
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
        use_neck: bool = True,
        neck_hidden_dim: int = 512,
        p_dropout: float = 0.3,
        classifier_hidden_dim: int = 512,
        classification_dropout: float = 0.4,
        distance_metric: str = "cosine",
        custom_backbone_path: str = None,
        custom_backbone_feature_key: str = "embedding_net.backbone",
        custom_backbone_out_feats: int = None,
        custom_backbone_type: str = "auto",
    ):
        """
        SiameseNetwork wraps two EmbeddingNets (shared weights) and a classifier head.
        Supports both CNN and ViT backbones.
        """
        super().__init__()
        self.embedding_net = EmbeddingNet(
            embedding_dim=embedding_dim,
            backbone_name=backbone_name,
            pretrained=pretrained,
            freeze_backbone=freeze_backbone,
            use_neck=use_neck,
            neck_hidden_dim=neck_hidden_dim,
            p_dropout=p_dropout,
            custom_backbone_path=custom_backbone_path,
            custom_backbone_feature_key=custom_backbone_feature_key,
            custom_backbone_out_feats=custom_backbone_out_feats,
            custom_backbone_type=custom_backbone_type,
        )

        self.distance_metric = distance_metric.lower()
        if self.distance_metric not in ("cosine", "euclidean"):
            raise ValueError("distance_metric must be either 'cosine' or 'euclidean'")

        # classifier: input is [|emb1 - emb2|, emb1 * emb2] → logit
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
            dist       : (B,) similarity or distance
            logit      : (B,) raw score for classification
        """
        # 1) shared embedding
        emb1 = self.embedding_net(x1)
        emb2 = self.embedding_net(x2)

        # 2) distance or similarity
        if self.distance_metric == "cosine":
            dist = F.cosine_similarity(emb1, emb2, dim=1)
        else:
            dist = torch.norm(emb1 - emb2, p=2, dim=1)

        # 3) classifier features
        diff_feats = torch.abs(emb1 - emb2)
        prod_feats = emb1 * emb2
        cat_feats = torch.cat([diff_feats, prod_feats], dim=1)

        # 4) classifier logit
        logit = self.classifier(cat_feats).squeeze(1)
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