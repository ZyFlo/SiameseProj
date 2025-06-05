import torch
import torch.nn as nn
import torch.nn.functional as F
import math

###############################################################################
# Existing Losses
###############################################################################

###############################################################################
# TripletMarginWithDistanceLoss
###############################################################################
class TripletDistanceLoss(nn.Module):
    """
    Reversed Triplet Loss:
    Encourages anchor to be *distant* from positive,
    and *close* to negative (opposite of regular triplet loss).
    """
    def __init__(self, margin=1.0, distance_type='cosine'):
        super().__init__()

        if distance_type == 'cosine':
            # Cosine similarity (1 = similar, 0 = orthogonal, -1 = opposite)
            distance_fn = lambda x, y: 1.0 - F.cosine_similarity(x, y, dim=1)
        elif distance_type == 'euclidean':
            distance_fn = lambda x, y: F.pairwise_distance(x, y, p=2)
        else:
            raise ValueError(f"Unsupported distance_type: {distance_type}")

        self.distance_fn = distance_fn
        self.margin = margin

    def forward(self, anchor, positive, negative):
        d_pos = self.distance_fn(anchor, positive)  # should be large
        d_neg = self.distance_fn(anchor, negative)  # should be small

        # Opposite of standard triplet: push positives away, pull negatives close
        loss = torch.clamp(d_neg - d_pos + self.margin, min=0.0)
        return loss.mean()
