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

class TripletBCELoss(nn.Module):
    """
    Combines the reversed triplet‐distance loss (TripletDistanceLoss) with
    a binary cross‐entropy term on pairwise distances:

    - For (anchor, positive): label = 1  (similar)
    - For (anchor, negative): label = 0  (dissimilar)

    Total loss = triplet_loss + bce_weight * bce_loss
    where bce_loss = 0.5 * (BCE(pos_logit, 1) + BCE(neg_logit, 0)).

    We convert a raw distance d -> logit via logit = -d, so that:
      - small distance ⇒ large positive logit ⇒ sigmoid(logit) ≈ 1
      - large distance ⇒ large negative logit ⇒ sigmoid(logit) ≈ 0
    """
    def __init__(self, margin=1.0, distance_type='cosine', bce_weight=0.5, triplet_weight=1.0):
        super().__init__()

        # Reuse the existing TripletDistanceLoss
        self.triplet_loss_fn = TripletDistanceLoss(margin=margin, distance_type=distance_type)
        self.bce_weight = bce_weight
        self.triplet_weight = triplet_weight

        # BCEWithLogitsLoss for the two pairwise terms
        self.bce_criterion = nn.BCEWithLogitsLoss()

        # We need the same distance function for BCE
        if distance_type == 'cosine':
            self.distance_fn = lambda x, y: 1.0 - F.cosine_similarity(x, y, dim=1)
        else:  # 'euclidean'
            self.distance_fn = lambda x, y: F.pairwise_distance(x, y, p=2)

    def forward(self, anchor, positive, negative):
        # 1) Triplet component (reversed)
        triplet_loss = self.triplet_loss_fn(anchor, positive, negative)

        # 2) Compute distances for BCE
        d_pos = self.distance_fn(anchor, positive)  # shape: (batch_size,)
        d_neg = self.distance_fn(anchor, negative)  # shape: (batch_size,)

        logit_pos = d_pos
        logit_neg = d_neg

        # Build labels: positives → 1, negatives → 0
        label_pos = torch.ones_like(logit_pos, device=logit_pos.device)
        label_neg = torch.zeros_like(logit_neg, device=logit_neg.device)

        # Compute BCE losses for positive and negative pairs
        bce_pos_loss = self.bce_criterion(logit_pos, label_pos)
        bce_neg_loss = self.bce_criterion(logit_neg, label_neg)
        bce_loss = 0.5 * (bce_pos_loss + bce_neg_loss)

        # 3) Combine
        total_loss = triplet_loss * self.triplet_weight + self.bce_weight * bce_loss
        return total_loss