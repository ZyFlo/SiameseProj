import torch
from sklearn.metrics import roc_auc_score, average_precision_score
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

###############################################################################
# 1) EarlyStopping
###############################################################################
class EarlyStopping:
    """
    Early stops the training if a chosen validation metric doesn't improve after a given patience.
    mode='min' or 'max' depending on if you want to minimize or maximize the metric.
    """
    def __init__(self, patience=10, min_delta=0.0, mode='min', verbose=False):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.verbose = verbose

        self.best_metric = None
        self.num_bad_epochs = 0
        self.early_stop = False

        if self.mode not in ['min', 'max']:
            raise ValueError("mode must be either 'min' or 'max'")

    def __call__(self, current_metric):
        if self.best_metric is None:
            self.best_metric = current_metric
            return

        if self.mode == 'min':
            if (self.best_metric - current_metric) > self.min_delta:
                self.best_metric = current_metric
                self.num_bad_epochs = 0
            else:
                self.num_bad_epochs += 1
        else:
            if (current_metric - self.best_metric) > self.min_delta:
                self.best_metric = current_metric
                self.num_bad_epochs = 0
            else:
                self.num_bad_epochs += 1

        if self.num_bad_epochs >= self.patience:
            if self.verbose:
                print(f"EarlyStopping triggered! No improvement after {self.patience} epochs.")
            self.early_stop = True

    def should_stop(self):
        return self.early_stop


###############################################################################
# 2) ReduceLROnPlateau
###############################################################################
class ReduceLROnPlateau:
    """
    Reduces the learning rate by a factor when a chosen metric has stopped improving.
    """
    def __init__(self, optimizer, mode='min', factor=0.1, patience=10, min_lr=0.0, verbose=False):
        self.optimizer = optimizer
        self.mode = mode
        self.factor = factor
        self.patience = patience
        self.min_lr = min_lr
        self.verbose = verbose

        self.best_metric = None
        self.num_bad_epochs = 0

    def step(self, current_metric):
        if self.best_metric is None:
            self.best_metric = current_metric
            return

        improved = (current_metric < self.best_metric) if self.mode == 'min' else (current_metric > self.best_metric)

        if improved:
            self.best_metric = current_metric
            self.num_bad_epochs = 0
        else:
            self.num_bad_epochs += 1
            if self.num_bad_epochs >= self.patience:
                self._reduce_lr()
                self.num_bad_epochs = 0

    def _reduce_lr(self):
        for param_group in self.optimizer.param_groups:
            old_lr = param_group['lr']
            new_lr = max(old_lr * self.factor, self.min_lr)
            param_group['lr'] = new_lr
            if self.verbose:
                print(f"ReduceLROnPlateau: LR reduced from {old_lr:.6f} to {new_lr:.6f}")


###############################################################################
# 3) Binary Classification & Contrastive Loss Metrics
###############################################################################
def binary_accuracy(preds: torch.Tensor, targs: torch.Tensor, threshold: float = 0.5):
    """
    Computes the accuracy for binary classification.
    """
    predicted = (preds >= threshold).float()
    correct = (predicted == targs).float().sum()
    return correct / targs.numel()

def precision_fn(preds: torch.Tensor, targs: torch.Tensor, threshold: float = 0.5):
    """
    Computes the precision for binary classification.
    """
    predicted = (preds >= threshold).float()
    tp = ((predicted == 1) & (targs == 1)).sum().float()
    fp = ((predicted == 1) & (targs == 0)).sum().float()
    return tp / (tp + fp + 1e-8)

def recall_fn(preds: torch.Tensor, targs: torch.Tensor, threshold: float = 0.5):
    """
    Computes the recall for binary classification.
    """
    predicted = (preds >= threshold).float()
    tp = ((predicted == 1) & (targs == 1)).sum().float()
    fn = ((predicted == 0) & (targs == 1)).sum().float()
    return tp / (tp + fn + 1e-8)

def f1_fn(preds: torch.Tensor, targs: torch.Tensor, threshold: float = 0.5):
    """
    Computes the F1-score for binary classification.
    """
    prec = precision_fn(preds, targs, threshold)
    rec = recall_fn(preds, targs, threshold)
    return 2 * prec * rec / (prec + rec + 1e-8)

def auc_fn(preds: torch.Tensor, targs: torch.Tensor):
    """
    Computes the Area Under the Receiver Operating Characteristic Curve (AUC)
    for binary classification.
    """
    preds_np = preds.detach().cpu().numpy()
    targs_np = targs.detach().cpu().numpy()
    return roc_auc_score(targs_np, preds_np)

def prc_fn(preds: torch.Tensor, targs: torch.Tensor):
    """
    Computes the area under the Precision-Recall Curve (PRC) for binary classification.
    Uses the average precision score.
    """
    preds_np = preds.detach().cpu().numpy()
    targs_np = targs.detach().cpu().numpy()
    return average_precision_score(targs_np, preds_np)


###############################################################################
# 4) MetricsCallback (extended to include contrastive‐loss tracking)
###############################################################################
class MetricsCallback:
    """
    A callback that, after each epoch, computes:
      - Accuracy
      - Precision
      - Recall
      - F1 score
      - ROC AUC score
      - Average precision (PRC) score
      - Average contrastive loss (per batch; margin default=1.0)
    Assumes the model returns (emb1, emb2, dist, logit) when called on a pair (x1, x2).
    """
    def __init__(self, threshold: float = 0.5, margin: float = 1.0, verbose: bool = False):
        """
        Args:
            threshold: threshold for converting logits into binary predictions
            margin: margin used in the contrastive‐loss calculation
            verbose: whether to print all metrics or not
        """
        self.threshold = threshold
        self.margin = margin
        self.verbose = verbose
        # BCEWithLogitsLoss is used for the classification head:
        self.bce_loss_fn = nn.BCEWithLogitsLoss()

    def _contrastive_loss(self, dist: torch.Tensor, targets: torch.Tensor):
        """
        Simple contrastive‐loss:
          L = y * dist^2 + (1 - y) * max(margin - dist, 0)^2
        where y ∈ {0,1}. If y=1 → pull embeddings together; if y=0 → push apart.
        """
        # dist: (B,), targets: (B,)
        pos_mask = (targets == 1).float()
        neg_mask = (targets == 0).float()

        square_dist = dist.pow(2)
        hinge = F.relu(self.margin - dist).pow(2)

        loss_pos = pos_mask * square_dist
        loss_neg = neg_mask * hinge

        loss = loss_pos + loss_neg  # (B,)
        return loss.mean()

    def on_epoch_end(self, model, loader, device):
        """
        Should be called at validation time. Iterates over loader, assuming each batch yields:
          (x1, x2), targets
        where:
          - x1: (B, C, H, W)
          - x2: (B, C, H, W)
          - targets: (B,) with values 0 or 1
        """
        model.eval()
        preds_all, targs_all = [], []
        contrastive_losses = []
        bce_losses = []

        with torch.no_grad():
            for batch in loader:
                # Unpack a Siamese batch → x1, x2, y
                (x1, x2), targets = batch
                x1 = x1.to(device)
                x2 = x2.to(device)
                targets = targets.to(device).float()

                # Forward pass: get emb1, emb2, dist, logit
                emb1, emb2, dist, logit = model(x1, x2)

                # 1) Collect BCE‐loss on the logit
                bce_loss = self.bce_loss_fn(logit, targets)
                bce_losses.append(bce_loss.item())

                # 2) Compute and collect contrastive loss
                cont_loss = self._contrastive_loss(dist, targets)
                contrastive_losses.append(cont_loss.item())

                # 3) Collect classification metrics
                preds_all.append(torch.sigmoid(logit).cpu())  # convert to probability
                targs_all.append(targets.cpu())

        # Concatenate predictions and targets
        preds_tensor = torch.cat(preds_all, dim=0).view(-1)
        targs_tensor = torch.cat(targs_all, dim=0).view(-1)

        # Binary classification metrics
        acc = binary_accuracy(preds_tensor, targs_tensor, self.threshold).item()
        prec = precision_fn(preds_tensor, targs_tensor, self.threshold).item()
        rec = recall_fn(preds_tensor, targs_tensor, self.threshold).item()
        f1 = f1_fn(preds_tensor, targs_tensor, self.threshold).item()
        auc_score = auc_fn(preds_tensor, targs_tensor)
        prc_score = prc_fn(preds_tensor, targs_tensor)

        # Average losses over all batches
        avg_bce_loss = float(np.mean(bce_losses)) if len(bce_losses) > 0 else 0.0
        avg_contrastive_loss = float(np.mean(contrastive_losses)) if len(contrastive_losses) > 0 else 0.0

        if self.verbose:
            print(
                f"Binary Metrics: "
                f"Acc={acc:.4f}, Prec={prec:.4f}, Rec={rec:.4f}, F1={f1:.4f}, "
                f"AUC={auc_score:.4f}, PRC={prc_score:.4f}"
            )
            print(f"Losses: Avg BCE={avg_bce_loss:.4f}, Avg Contrastive={avg_contrastive_loss:.4f}")

        model.train()

        # Return a dictionary of all metrics if you want to log them elsewhere
        return {
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "auc": auc_score,
            "prc": prc_score,
            "loss_bce": avg_bce_loss,
            "loss_contrastive": avg_contrastive_loss
        }
