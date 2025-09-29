import math
import torch
import numpy as np
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

###############################################################################
# 1) EarlyStopping
###############################################################################
class EarlyStopping:
    """
    Early stops the training if a chosen validation metric doesn't improve after a given patience.
    mode='min' or 'max' depending on if you want to minimize or maximize the metric.
    """
    def __init__(self, patience=5, min_delta=0.0, mode='min', verbose=False):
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
            # We want to stop when metric stops decreasing
            if (self.best_metric - current_metric) > self.min_delta:
                self.best_metric = current_metric
                self.num_bad_epochs = 0
            else:
                self.num_bad_epochs += 1
        else:  # mode == 'max'
            # We want to stop when metric stops increasing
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

        improved = False
        if self.mode == 'min':
            if current_metric < self.best_metric:
                improved = True
        else:  # mode == 'max'
            if current_metric > self.best_metric:
                improved = True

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
# 3) Pairwise Classification Metrics
###############################################################################
def compute_metrics(y_true, y_pred):
    """
    Computes accuracy, sensitivity (TPR), and specificity (TNR) for binary classification:
      label=0 => Same ID (Positive)
      label=1 => Different ID (Negative)
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    assert set(np.unique(y_true)).issubset({0,1}), "y_true must contain only 0 or 1"
    assert set(np.unique(y_pred)).issubset({0,1}), "y_pred must contain only 0 or 1"

    # Confusion matrix layout:
    #   TP = (0 -> 0)
    #   FN = (0 -> 1)
    #   FP = (1 -> 0)
    #   TN = (1 -> 1)
    TP = np.sum((y_true == 0) & (y_pred == 0))
    FN = np.sum((y_true == 0) & (y_pred == 1))
    FP = np.sum((y_true == 1) & (y_pred == 0))
    TN = np.sum((y_true == 1) & (y_pred == 1))

    total = TP + TN + FP + FN
    accuracy = round((TP + TN) / total, 4) if total else 0.0
    sensitivity = round(TP / (TP + FN), 4) if (TP + FN) else 0.0
    specificity = round(TN / (TN + FP), 4) if (TN + FP) else 0.0

    return {
        'accuracy': accuracy,
        'sensitivity': sensitivity,
        'specificity': specificity
    }


def plot_confusion_matrix(cm, classes=('Same ID','Diff ID'), normalize=False):
    """
    Quick confusion matrix plot. 
    """
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1, keepdims=True)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='.2f' if normalize else 'd', cmap='Blues',
                xticklabels=classes, yticklabels=classes)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.show()


###############################################################################
# 4) Retrieval / Ranking Metrics
###############################################################################
def recall_at_k(embeddings, labels, k=5):
    """
    Computes Recall@K for an embedding-based retrieval scenario.
    """
    if isinstance(embeddings, torch.Tensor):
        embeddings = embeddings.detach().cpu().numpy()

    labels = np.array(labels)
    N = len(labels)
    correct = 0

    # L2-normalize for simpler distance
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / (norms + 1e-12)

    for i in range(N):
        dist = np.sum((embeddings - embeddings[i])**2, axis=1)
        dist[i] = 1e12
        knn_indices = np.argsort(dist)[:k]
        same_label_in_topk = np.any(labels[knn_indices] == labels[i])
        if same_label_in_topk:
            correct += 1

    return correct / N

def mean_reciprocal_rank(embeddings, labels):
    """
    Computes Mean Reciprocal Rank (MRR) for embedding-based retrieval.
    """
    if isinstance(embeddings, torch.Tensor):
        embeddings = embeddings.detach().cpu().numpy()

    labels = np.array(labels)
    N = len(labels)
    rr_sum = 0.0

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / (norms + 1e-12)

    for i in range(N):
        dist = np.sum((embeddings - embeddings[i])**2, axis=1)
        dist[i] = 1e12
        sorted_indices = np.argsort(dist)
        # find first correct label
        rank = None
        for r, idx in enumerate(sorted_indices, start=1):
            if labels[idx] == labels[i]:
                rank = r
                break
        if rank is not None:
            rr_sum += 1.0 / rank

    return rr_sum / N


###############################################################################
# 5) A Combined "MetricsCallback" to Evaluate Both Pairwise & Triplet
###############################################################################
class MetricsCallback:
    """
    A callback that, after each epoch, can:
      - Compute retrieval metrics (Recall@k, MRR) from triplet data.
      - Also compute pairwise classification metrics (accuracy, sensitivity, specificity)
        by treating each (anchor, positive, negative) as two pairs:
          - (anchor, positive) → label=0 (same)
          - (anchor, negative) → label=1 (diff)
      - Chooses the threshold that maximizes Youden's index each epoch.
      - Returns a dict of all computed metrics at epoch end.
    """
    def __init__(self, do_plot=False,
                 data_list=None, transform=None, top_k=5):
        """
        Args:
            do_plot (bool): whether to plot confusion matrix for pairwise metrics
            data_list (list): for retrieval metrics => list of { 'id', 'path', ... }
            transform (callable): to preprocess images for retrieval
            top_k (int): for Recall@k
        """
        self.do_plot = do_plot
        self.data_list = data_list
        self.transform = transform
        self.top_k = top_k

    def embed_dataset(self, model, device):
        from PIL import Image
        model.eval()

        embeddings = []
        labels = []
        # If the backbone was precomputed, each item has "embeddings"
        if getattr(model.embedding_net, "use_precomputed_backbone", False):
            for item in self.data_list:
                emb = torch.tensor(item["embeddings"], dtype=torch.float32)
                embeddings.append(emb.cpu().numpy())
                labels.append(item["id"])
        else:
            for item in self.data_list:
                img_path = item['path']
                label_id = item['id']
                pil_img = Image.open(img_path).convert('RGB')
                input_tensor = self.transform(pil_img).unsqueeze(0).to(device)
                with torch.no_grad():
                    emb = model.embedding_net(input_tensor)
                embeddings.append(emb.squeeze(0).cpu().numpy())
                labels.append(label_id)

        return np.array(embeddings), np.array(labels)

    def on_epoch_end_triplet(self, model, triplet_loader, device):
        """
        (1) Compute retrieval metrics (Recall@k, MRR) on self.data_list.
        (2) Compute pairwise classification metrics by iterating over triplet_loader,
            producing two pairs per triplet (anchor-positive, anchor-negative),
            but now selecting the best threshold via Youden index.

        Returns:
            metrics_dict (dict): {
                'recall_at_k': float or None,
                'mrr': float or None,
                'accuracy': float,
                'sensitivity': float,
                'specificity': float,
                'best_threshold': float
            }
        """
        # ——— Retrieval metrics (unchanged) ———
        recall_val = None
        mrr_val = None
        if self.data_list and self.transform:
            emb, lbls = self.embed_dataset(model, device)
            recall_val = recall_at_k(emb, lbls, k=self.top_k)
            mrr_val = mean_reciprocal_rank(emb, lbls)
            print(f"Triplet ⇒ Recall@{self.top_k} = {recall_val:.4f}, MRR = {mrr_val:.4f}")
        # else:  # no data_list or transform ⇒ skip retrieval
        #     pass

        # ——— Collect all similarity scores + true labels from triplets ———
        model.eval()
        sims = []    # will hold similarity scores (cosine)
        truths = []  # will hold ground‐truth labels: 0 for same, 1 for diff

        with torch.no_grad():
            for anchor, positive, negative, prog_flag in triplet_loader:
                anchor = anchor.to(device)
                positive = positive.to(device)
                negative = negative.to(device)

                # Compute embeddings
                emb_anchor = model.embedding_net(anchor)
                emb_pos = model.embedding_net(positive)
                emb_neg = model.embedding_net(negative)

                # Cosine similarity (shape: [batch_size])
                sim_pos = F.cosine_similarity(emb_anchor, emb_pos)
                sim_neg = F.cosine_similarity(emb_anchor, emb_neg)

                # Accumulate as numpy
                sims.extend(sim_pos.cpu().numpy().tolist())
                truths.extend([1] * sim_pos.shape[0])  # label 1 = diff
                sims.extend(sim_neg.cpu().numpy().tolist())
                truths.extend([0] * sim_neg.shape[0])  # label 0 = same

        sims = np.array(sims)
        truths = np.array(truths)

        # ——— Find best threshold by Youden index ———
        # Candidate thresholds: unique sorted similarity scores
        unique_sims = np.unique(sims)
        # To avoid exactly selecting at edge, evaluate mid‐points between consecutive sim values:
        # e.g. if sorted sims = [0.2, 0.4, 0.6], consider thresholds at (0.2,0.4,0.6) and also midpoints (0.3, 0.5).
        cand_thresh = []
        sorted_sims = np.sort(unique_sims)
        # Include each unique sim itself
        cand_thresh.extend(sorted_sims.tolist())
        # Include midpoints
        mids = (sorted_sims[:-1] + sorted_sims[1:]) / 2.0
        cand_thresh.extend(mids.tolist())
        cand_thresh = np.array(cand_thresh)

        best_thresh = 0.0
        best_youden = -1.0

        # Pre‐compute the number of actual same/diff
        n_same = np.sum(truths == 0)
        n_diff = np.sum(truths == 1)

        for thresh in cand_thresh:
            # Predict: (sim < thresh) → label 1 (“diff”), else label 0 (“same”)
            preds = (sims < thresh).astype(int)

            # True positives (TP) = predicted same (0) & truth same (0)
            tp = np.sum((preds == 0) & (truths == 0))
            # False negatives (FN) = predicted diff (1) & truth same (0)
            fn = np.sum((preds == 1) & (truths == 0))
            # True negatives (TN) = predicted diff (1) & truth diff (1)
            tn = np.sum((preds == 1) & (truths == 1))
            # False positives (FP) = predicted same (0) & truth diff (1)
            fp = np.sum((preds == 0) & (truths == 1))

            sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
            youden = sensitivity + specificity - 1

            if youden > best_youden:
                best_youden = youden
                best_thresh = thresh

        # ——— Using best threshold, compute final metrics ———
        final_preds = (sims < best_thresh).astype(int)

        tp = np.sum((final_preds == 0) & (truths == 0))
        fn = np.sum((final_preds == 1) & (truths == 0))
        tn = np.sum((final_preds == 1) & (truths == 1))
        fp = np.sum((final_preds == 0) & (truths == 1))

        accuracy = round((tp + tn) / truths.shape[0], 4) if truths.shape[0] > 0 else 0.0
        sensitivity = round(tp / (tp + fn), 4) if (tp + fn) > 0 else 0.0
        specificity = round(tn / (tn + fp), 4) if (tn + fp) > 0 else 0.0

        # Optionally plot confusion matrix
        if self.do_plot:
            cm = confusion_matrix(truths, final_preds)
            # plot_confusion_matrix(cm, classes=('Same', 'Diff'), normalize=False)

        cr = classification_report(truths, final_preds, target_names=['Same', 'Diff'])
        # print("Classification Report:\n", cr)

        metrics_dict = {
            # 'recall_at_k': round(recall_val, 4) if recall_val is not None else None,
            # 'mrr': round(mrr_val, 4) if mrr_val is not None else None,
            'accuracy': round(float(accuracy), 4),
            'sensitivity': round(float(sensitivity), 4),
            'specificity': round(float(specificity), 4),
            'best_threshold': round(float(best_thresh), 4)
        }
        return metrics_dict

    def on_epoch_end(self, model, loader, device):
        """
        Always treats `loader` as a triplet loader (anchor, pos, neg). 
        Returns a dict of metrics at the end of the epoch.
        """
        return self.on_epoch_end_triplet(model, loader, device)
    
    def evaluate_on_test(self, model, test_loader, device, output_csv_path):
        """
        Run final evaluation on a pairwise test set and save (path1, path2, score, pred, true)
        to a CSV at `output_csv_path`.

        Assumptions:
          - `test_loader` yields batches of exactly:
                img1, img2, label_true, path1, path2
            where:
              * img1, img2: torch.Tensor image pairs (already normalized/resized)
              * label_true: 0 for “same ID”, 1 for “diff ID”
              * path1, path2: Python strings (filenames or full paths)
          - `self.best_threshold` has been set (after at least one call to on_epoch_end_triplet).
          - We use cosine similarity to score each pair:
                score = F.cosine_similarity(emb1, emb2)
            then predict:
                pred_label = 0 if score >= best_threshold else 1
        """
        # if not hasattr(self, "best_threshold"):
        #     raise RuntimeError(
        #         "best_threshold not found. Make sure to call on_epoch_end_triplet at least once before evaluating."
        #     )

        model.eval()
        results = []  # will hold dicts of {path1, path2, score, pred_label, true_label}

        with torch.no_grad():
            for batch in test_loader:
                # Unpack exactly: (img1, img2, label_true, path1, path2)
                anchor_img, positive_img, negative_img, prog_flag = batch


                # Move images to device
                anchor_img = anchor_img.to(device)
                positive_img = positive_img.to(device)
                negative_img = negative_img.to(device)

                # Compute embeddings
                emb_anchor = model.embedding_net(anchor_img)  # shape: [B, D]
                emb_pos = model.embedding_net(positive_img)  # shape: [B, D]
                emb_neg = model.embedding_net(negative_img)  # shape: [B, D]

                # Cosine similarity per‐pair → shape [B]
                sims_pos = F.cosine_similarity(emb_anchor, emb_pos, dim=1).cpu().tolist()
                sims_neg = F.cosine_similarity(emb_anchor, emb_neg, dim=1).cpu().tolist()

                # Ensure prog_flag is iterable per sample
                if isinstance(prog_flag, torch.Tensor):
                    prog_list = prog_flag.cpu().tolist()
                else:
                    prog_list = list(prog_flag)

                # Append positive pairs (true_label=1) with prog_flag
                for i, score in enumerate(sims_pos):
                    if prog_list[i] == 1:
                        results.append({
                            "score": float(round(score, 6)),
                            "true_label": 1,
                        })

                # Append negative pairs (true_label=0) with prog_flag
                for i, score in enumerate(sims_neg):
                    results.append({
                        "score": float(round(score, 6)),
                        "true_label": 0,
                    })
                    
        # Convert to DataFrame and save
        df = pd.DataFrame(results)
        df.to_csv(output_csv_path, index=False)