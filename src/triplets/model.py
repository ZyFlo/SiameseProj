import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
import warnings
from tqdm import tqdm
import pandas as pd
import numpy as np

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
                 use_precomputed_backbone=False,
                 precomputed_dim=1024):
        """
        Embedding network with an option to use precomputed (frozen) backbone embeddings.
        
        Args:
            embedding_dim (int): Size of the final embedding.
            backbone_name (str): Backbone architecture (e.g., 'resnet18', 'vgg16'). Ignored if use_precomputed_backbone is True.
            pretrained (bool): Whether to load pretrained weights (ignored if use_precomputed_backbone is True).
            freeze_backbone (bool): If True, freezes the backbone weights.
            use_neck (bool): Whether to add an extra neck (MLP with BN & dropout) before the final embedding.
            neck_hidden_dim (int): Hidden size in the neck block.
            p_dropout (float): Dropout probability (only used if use_neck=True).
            use_precomputed_backbone (bool): If True, the network expects precomputed feature vectors as input.
            precomputed_dim (int): Dimensionality of the precomputed embeddings.
        """
        super().__init__()
        self.use_precomputed_backbone = use_precomputed_backbone
        self.freeze_backbone = freeze_backbone
        self.use_neck = use_neck
        self.neck_hidden_dim = neck_hidden_dim
        self.p_dropout = p_dropout

        self.backbone_name = backbone_name.lower()
        self.pretrained = pretrained
        if self.backbone_name == "retfound" or self.use_precomputed_backbone == True:
            self.use_precomputed_backbone = True
            self.backbone_name = "retfound"
            backbone_out_feats = precomputed_dim
            self.features = nn.Identity()
            self.global_pool = nn.Identity()    
        elif self.backbone_name == "resnet18":
            backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
            backbone_out_feats = backbone.fc.in_features
            self.features = nn.Sequential(*list(backbone.children())[:-2])
        elif self.backbone_name == "resnet50":
            backbone = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
            backbone_out_feats = backbone.fc.in_features
            self.features = nn.Sequential(*list(backbone.children())[:-2])
        elif self.backbone_name == "efficientnet_b0":
            backbone = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
            backbone_out_feats = backbone.classifier[1].in_features
            self.features = backbone.features
        elif self.backbone_name == "mobilenet_v3":
            backbone = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None)
            backbone_out_feats = backbone.classifier[0].in_features
            self.features = backbone.features
        elif self.backbone_name == "vgg16":
            backbone = models.vgg16(weights=models.VGG16_Weights.DEFAULT if pretrained else None)
            backbone_out_feats = 512  # VGG16 convolutional output channels
            self.features = backbone.features
        else:
            raise ValueError(f"Unsupported backbone: {self.backbone_name}")

        if self.freeze_backbone:
            for param in self.features.parameters():
                param.requires_grad = False

        # Adaptive pooling to ensure a consistent output shape.
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        # Define the neck (final mapping) layer.
        if self.use_neck:
            self.neck = nn.Sequential(
                nn.Linear(backbone_out_feats, neck_hidden_dim),
                nn.BatchNorm1d(neck_hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(p=self.p_dropout),
                nn.Linear(neck_hidden_dim, embedding_dim)
            )
        else:
            self.neck = nn.Linear(backbone_out_feats, embedding_dim)

    def forward(self, x):
        """
        Forward pass.
          - If using a precomputed backbone, x is expected to be a feature vector of shape (B, precomputed_dim).
          - Otherwise, x is an image tensor of shape (B, C, H, W).
        Returns:
          - L2-normalized embedding vector.
        """
        if self.use_precomputed_backbone:
            # x is assumed to already be the precomputed feature vector.
            out = self.neck(x)
        else:
            x = self.features(x)              # (B, out_feats, H', W')
            x = self.global_pool(x)           # (B, out_feats, 1, 1)
            x = x.view(x.size(0), -1)         # (B, out_feats)
            out = self.neck(x)
        out = F.normalize(out, p=2, dim=1)    # L2 normalization
        return out


class SiameseNetwork(nn.Module):
    def __init__(self,
                 embedding_dim=128,
                 backbone_name="resnet18",
                 pretrained=True,
                 freeze_backbone=True,
                 use_neck=True,
                 neck_hidden_dim=256,
                 p_dropout=0.3,
                 use_precomputed_backbone=False,
                 precomputed_dim=1024):
        """
        Siamese Network using a shared EmbeddingNet. It supports:
         - Pairwise (2-input) usage
         - Triplet (3-input) usage
         
        When using precomputed embeddings (set use_precomputed_backbone=True), the network expects
        that each sample already contains a precomputed feature vector (e.g. via the dataloader key "embeddings").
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
            use_precomputed_backbone=use_precomputed_backbone,
            precomputed_dim=precomputed_dim
        )

    def forward_once(self, x):
        """
        For pairwise usage: process a single image or precomputed feature vector to produce an embedding.
        """
        return self.embedding_net(x)

    def forward_siamese(self, x1, x2):
        """
        Pairwise forward pass that returns a tuple: (embedding1, embedding2)
        """
        out1 = self.embedding_net(x1)
        out2 = self.embedding_net(x2)
        return out1, out2

    def forward_triplet(self, anchor, positive, negative):
        """
        Triplet forward pass that returns a tuple: (anchor_emb, positive_emb, negative_emb)
        """
        out_anchor = self.embedding_net(anchor)
        out_positive = self.embedding_net(positive)
        out_negative = self.embedding_net(negative)
        return out_anchor, out_positive, out_negative

    def forward(self, *inputs):
        """
        Overloaded forward method to handle either pairwise (2 inputs) or triplet (3 inputs) cases.
        """
        if len(inputs) == 2:
            return self.forward_siamese(inputs[0], inputs[1])
        elif len(inputs) == 3:
            return self.forward_triplet(inputs[0], inputs[1], inputs[2])
        else:
            raise ValueError("SiameseNetwork.forward() expects 2 or 3 inputs.")

    def get_backbone_embedding(self, data_list, batch_size=64):
        """
        Extracts embeddings for a list of data samples.
        
        When the network is configured to use precomputed embeddings (i.e. use_precomputed_backbone=True),
        this function expects each dictionary in data_list to contain an "embeddings" key (with a 1024-dimensional
        feature vector). It simply loads those and returns a numpy array.
        
        Otherwise, it processes images from the "path" key as before.
        """
        device = next(self.parameters()).device

        if self.embedding_net.use_precomputed_backbone:
            embeddings_list = []
            for sample in data_list:
                embedding = sample.get("embeddings", None)
                if embedding is None:
                    raise ValueError("Data sample is missing the 'embeddings' key.")
                # Convert the embedding to a tensor if it isn't one already.
                if not torch.is_tensor(embedding):
                    embedding = torch.tensor(embedding, dtype=torch.float32)
                embeddings_list.append(embedding)
            all_embeddings = torch.stack(embeddings_list, dim=0)
            return all_embeddings.cpu().numpy()
        else:
            preprocess = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])
            ])
            embeddings_list = []
            for i in tqdm(range(0, len(data_list), batch_size), desc="Extracting Embeddings"):
                batch_samples = data_list[i:i+batch_size]
                image_tensors = []
                for sample in batch_samples:
                    image_path = sample['path']
                    image = Image.open(image_path).convert("RGB")
                    tensor = preprocess(image)
                    image_tensors.append(tensor)
                input_tensor = torch.stack(image_tensors, dim=0).to(device)
                with torch.no_grad():
                    features = self.embedding_net.features(input_tensor)
                    pooled = self.embedding_net.global_pool(features)
                    flat_features = pooled.view(pooled.size(0), -1)
                    backbone_embeddings = F.normalize(flat_features, p=2, dim=1)
                embeddings_list.append(backbone_embeddings.cpu())
            all_embeddings = torch.cat(embeddings_list, dim=0)
            return all_embeddings.numpy()
