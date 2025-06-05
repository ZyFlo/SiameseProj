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
"""
PyTorch provides TripletMarginWithDistanceLoss, allowing a custom distance function, e.g.:
distance_function=lambda x, y: 1.0 - F.cosine_similarity(x,y)
Below is a convenience wrapper if you want to define your own forward method.
"""

class TripletDistanceLoss(nn.Module):
    """
    A simple wrapper around PyTorch's TripletMarginWithDistanceLoss
    that uses a configurable margin and distance function.
    """
    def __init__(self, margin=1.0, distance_type='cosine'):
        super(TripletDistanceLoss, self).__init__()
        if distance_type == 'cosine':
            # For cosine, we want high similarity => small "distance"
            # So we define distance = 1 - cos_sim
            distance_fn = lambda x, y: 1.0 - F.cosine_similarity(x, y, dim=1)
        elif distance_type == 'euclidean':
            distance_fn = lambda x, y: F.pairwise_distance(x, y, p=2)
        else:
            raise ValueError(f"Unsupported distance_type: {distance_type}")

        self.loss_fn = nn.TripletMarginWithDistanceLoss(
            distance_function=distance_fn,
            margin=margin,
            reduction='mean'
        )

    def forward(self, anchor, positive, negative):
        """
        anchor, positive, negative => (B, D) embeddings
        """
        return self.loss_fn(anchor, positive, negative)
