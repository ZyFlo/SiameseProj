import torch
import torch.nn as nn
import torch.nn.functional as F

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
# 3) Regression Metrics
###############################################################################
def jensen_shannon(preds: torch.Tensor, targs: torch.Tensor, bins: int = 20):
    """
    Computes the Jensen-Shannon divergence between two 1-D distributions.
    """
    # both preds and targs should already be 1-D when called from the callback
    mn, mx = targs.min().item(), targs.max().item()
    P = torch.histc(preds, bins=bins, min=mn, max=mx)
    Q = torch.histc(targs, bins=bins, min=mn, max=mx)

    eps = 1e-8
    P = P + eps
    Q = Q + eps

    P, Q = P / P.sum(), Q / Q.sum()
    M = 0.5 * (P + Q)

    return 0.5 * (F.kl_div(P.log(), M, reduction='sum') +
                  F.kl_div(Q.log(), M, reduction='sum'))

def r2_fn(preds: torch.Tensor, targs: torch.Tensor):
    """
    Computes the R^2 coefficient of determination.
    """
    ss_res = ((targs - preds) ** 2).sum()
    ss_tot = ((targs - targs.mean()) ** 2).sum()
    return 1 - ss_res / ss_tot

def pearsonr_fn(preds: torch.Tensor, targs: torch.Tensor):
    """
    Computes the Pearson correlation coefficient.
    """
    vx = preds - preds.mean()
    vy = targs - targs.mean()
    num = (vx * vy).sum()
    den = torch.sqrt((vx ** 2).sum() * (vy ** 2).sum())
    return num / (den + 1e-8)


###############################################################################
# 4) MetricsCallback
###############################################################################
class MetricsCallback:
    """
    A callback that, after each epoch, computes regression metrics:
      - Jensen-Shannon divergence between predictions and targets
      - R2 score
      - Pearson correlation coefficient
      - Mean Absolute Error (MAE)
      - Mean Squared Error (MSE)
    """
    def __init__(self, verbose=False):
        self.verbose = verbose

    def on_epoch_end(self, model, loader, device):
        model.eval()
        preds_all, targs_all = [], []
        with torch.no_grad():
            for inputs, targets in loader:
                inputs = inputs.to(device)
                targets = targets.to(device)

                outputs = model(inputs)
                if isinstance(outputs, tuple):
                    outputs = outputs[0]

                preds_all.append(outputs.cpu())
                targs_all.append(targets.cpu())

        # Concatenate across batches
        preds_tensor = torch.cat(preds_all, dim=0)  # e.g. [N, 128]
        targs_tensor = torch.cat(targs_all, dim=0)  # e.g. [N] or [N,1]

        # If preds have extra dims, collapse to one value per sample
        if preds_tensor.dim() > targs_tensor.dim():
            preds_tensor = preds_tensor.mean(dim=1)

        # Ensure both are 1-D
        preds_tensor = preds_tensor.view(-1)
        targs_tensor = targs_tensor.view(-1)

        # Compute metrics
        js_metric      = jensen_shannon(preds_tensor, targs_tensor).item()
        r2_metric      = r2_fn        (preds_tensor, targs_tensor).item()
        pearson_metric = pearsonr_fn  (preds_tensor, targs_tensor).item()
        mae_metric     = F.l1_loss    (preds_tensor, targs_tensor).item()
        mse_metric     = F.mse_loss   (preds_tensor, targs_tensor).item()

        if self.verbose:
            print(
                f"Regression Metrics: Jensen-Shannon={js_metric:.4f}, "
                f"R2={r2_metric:.4f}, Pearson={pearson_metric:.4f}, "
                f"MAE={mae_metric:.4f}, MSE={mse_metric:.4f}"
            )

        model.train()
