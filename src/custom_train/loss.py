import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class ImageRegressionLoss(nn.Module):
    """
    A flexible loss wrapper for image regression tasks.
    Supports 'l2' (MSE), 'l1' (MAE), and 'smooth_l1' (Huber) losses.
    """
    def __init__(self, loss_type='l2', beta=1.0):
        super(ImageRegressionLoss, self).__init__()
        self.loss_type = loss_type
        if loss_type == 'l2':
            self.loss_fn = nn.MSELoss(reduction='mean')
        elif loss_type == 'l1':
            self.loss_fn = nn.L1Loss(reduction='mean')
        elif loss_type == 'smooth_l1':
            self.loss_fn = nn.SmoothL1Loss(beta=beta, reduction='mean')
        else:
            raise ValueError(f"Unsupported loss_type: {loss_type}")

    def forward(self, prediction, target):
        """
        prediction and target are expected to be image tensors.
        """
        return self.loss_fn(prediction, target)
