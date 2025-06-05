import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np
import os
import glob
import argparse
from tqdm import tqdm
from icecream import ic
import pandas as pd

from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns

# local imports
from src.model import SiameseNetwork
import src.config as cfg
import src.dataloader as data_loader
import os
import re

def parse_model_name(model_name):
    pattern = (
        r"bb(?P<backbone>.*?)_ed(?P<embedding_dim>\d+)_dt(?P<distance_type>[^_]+)_"
        r"lr(?P<lr>[\d\.e-]+)_m(?P<margin>[\d\.e-]+)_bs(?P<batch_size>\d+)_"
        r"un(?P<use_neck>[^_]+)_dp(?P<p_dropout>[\d\.e-]+)_(?P<name_extra>.+?)(?:\.pth)?$"
    )
    match = re.match(pattern, model_name)
    if match:
        args = match.groupdict()
        args["embedding_dim"] = int(args["embedding_dim"])
        args["lr"] = float(args["lr"])
        args["margin"] = float(args["margin"])
        args["batch_size"] = int(args["batch_size"])
        args["p_dropout"] = float(args["p_dropout"])

        # Convert use_neck from string to bool.
        un_val = args["use_neck"].lower()
        if un_val in ("true", "1"):
            args["use_neck"] = True
        elif un_val in ("false", "0"):
            args["use_neck"] = False
        else:
            raise ValueError(f"Invalid value for use_neck: {args['use_neck']}")
        return args
    else:
        raise ValueError("Model name format is incorrect.")

# ---------------------------------------------------------------------------
# 1) AllPairsDataset (Enumerates All Image Pairs)
# ---------------------------------------------------------------------------
class AllPairsDataset(Dataset):
    """
    Enumerates all unique pairs (i, j) with i < j in 'data_list'.
    label=0 if same ID, label=1 if different ID.
    No randomness => results are deterministic each run.
    """
    def __init__(self, data_list, transform=None, use_precomputed=False):
        """
        Args:
            data_list: List of dictionaries like {'id': ..., 'path': ..., 'eye': ..., 'embeddings': ... (optional)}
            transform: torchvision transforms (applied if not using precomputed embeddings)
            use_precomputed: if True, use the precomputed embeddings stored under 'embeddings' key.
        """
        self.transform = transform
        self.use_precomputed = use_precomputed
        
        # Build a list of samples. If using precomputed embeddings, store the embedding;
        # otherwise store the image path.
        self.samples = []
        for item in data_list:
            if self.use_precomputed:
                # Store the embedding (assumed to be a list, numpy array, or tensor), along with id and eye.
                self.samples.append((item['embeddings'], item['id'], item['eye']))
            else:
                # Store the image path along with id and eye.
                self.samples.append((item['path'], item['id'], item['eye']))
                
        # Build a list of pairs (i, j) with i < j.
        self.pairs = []
        n = len(self.samples)
        for i in range(n):
            for j in range(i + 1, n):
                # Unpack id and eye from both samples.
                _, id_i, eye_i = self.samples[i]
                _, id_j, eye_j = self.samples[j]
                
                # Only compare if the images are from the same eye.
                if eye_i != eye_j:
                    continue
                
                # Determine label: 0 if same ID, 1 if different ID.
                label = 0 if id_i == id_j else 1
                
                if self.use_precomputed:
                    emb_i, _, _ = self.samples[i]
                    emb_j, _, _ = self.samples[j]
                    self.pairs.append((emb_i, emb_j, label))
                else:
                    path_i, _, _ = self.samples[i]
                    path_j, _, _ = self.samples[j]
                    self.pairs.append((path_i, path_j, label))
                    
    def __len__(self):
        return len(self.pairs)
    
    def __getitem__(self, idx):
        a, b, label = self.pairs[idx]
        if self.use_precomputed:
            # a and b are embeddings; ensure they are tensors.
            if not torch.is_tensor(a):
                a = torch.tensor(a, dtype=torch.float32)
            if not torch.is_tensor(b):
                b = torch.tensor(b, dtype=torch.float32)
            return a, b, torch.tensor(label, dtype=torch.float32)
        else:
            # Load images from disk and apply transform if provided.
            img1 = Image.open(a).convert('RGB')
            img2 = Image.open(b).convert('RGB')
            if self.transform:
                img1 = self.transform(img1)
                img2 = self.transform(img2)
            return img1, img2, torch.tensor(label, dtype=torch.float32)

# ---------------------------------------------------------------------------
# 2) Helper function: Evaluate and Plot
# ---------------------------------------------------------------------------
def plot_confusion_matrix(cm, classes, normalize=False, title='Confusion Matrix'):
    if normalize:
        cm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='.2f' if normalize else 'd', cmap='Blues',
                xticklabels=classes, yticklabels=classes)
    plt.title(title)
    plt.ylabel('True')
    plt.xlabel('Predicted')
    plt.show()

def evaluate_siamese_and_plot(model, loader, device, metric='cosine', test_dataset=None):
    """
    Evaluate a Siamese network over a range of thresholds.
    
    For each sample, the model computes a continuous score (distance or similarity). 
    For the cosine metric (assumed to be such that lower values indicate “same”), 
    the decision rule is: predict "same" (label 0) if score < threshold.
    For the euclidean metric (after batchwise normalization to [0,1], where higher 
    indicates “same”), the decision rule is: predict "diff" (label 1) if score > threshold.
    
    This function sweeps thresholds in [0, 1] to:
      • compute accuracy, sensitivity, specificity, and Youden's index,
      • identify the threshold that maximizes Youden's index,
      • find (if possible) a threshold with specificity >= 0.99 and report its sensitivity and accuracy,
      • and plot the ROC curve with its AUC.
    
    Note: For ROC, we first convert the stored scores into a form where a higher value 
    indicates “same”. For the cosine metric, we simply multiply by -1.
    """
    
    model.eval()
    all_scores = []  # will hold the raw continuous score from each sample
    all_labels = []  # ground truth: 0 for same, 1 for different

    with torch.no_grad():
        for batch in tqdm(loader, desc='Evaluating'):
            img1, img2, label = batch
            img1, img2, label = img1.to(device), img2.to(device), label.to(device)
            out1, out2 = model(img1, img2)  # each of shape (B, D)

            if metric == 'cosine':
                # For cosine, assume lower score means more similar (i.e. same).
                # (Normally cosine similarity is high for similar pairs, but here we follow your original logic.)
                score = torch.nn.functional.cosine_similarity(out1, out2, dim=1)
                # Decision: same (0) if score < threshold
            elif metric == 'euclidean':
                # For Euclidean, compute pairwise distance and then normalize to [0,1] per batch.
                dist = torch.nn.functional.pairwise_distance(out1, out2, p=2)
                # Normalize: high normalized score means more similar (i.e. same)
                min_val = dist.min()
                max_val = dist.max()
                score = 1 - (dist - min_val) / (max_val - min_val + 1e-8)
                # Decision: diff (1) if score > threshold, so same (0) if score <= threshold
            else:
                raise ValueError(f"Unknown metric: {metric}")
            
            all_scores.extend(score.cpu().numpy())
            all_labels.extend(label.cpu().numpy())
    
    # Convert lists to numpy arrays for further processing
    all_scores = np.array(all_scores)
    all_labels = np.array(all_labels)
    total = len(all_labels)

    # For ROC curve we need a continuous score where a higher value means “same”.
    # For the cosine branch, multiply by -1.
    if metric == 'cosine':
        roc_scores = -all_scores
    else:
        roc_scores = all_scores

    # For ROC, create binary ground truth: 1 for same (original label 0), 0 for different (original label 1)
    y_true_roc = np.where(all_labels == 1, 1, 0)
    fpr, tpr, _ = roc_curve(y_true_roc, roc_scores, pos_label=1)
    roc_auc = auc(fpr, tpr)

    # Plot ROC curve
    plt.figure()
    plt.plot(fpr, tpr, label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.show()

    # Sweep thresholds from 0 to 1 (inclusive) and compute metrics at each point.
    thresholds = np.linspace(0, 1, 101)
    metrics_list = []  # will store tuples of (threshold, accuracy, sensitivity, specificity, Youden)
    counts = []
    for th in thresholds:
        if metric == 'cosine':
            # For cosine: predict same (0) if score < threshold, else diff (1)
            preds = np.where(all_scores > th, 0, 1)
        else:  # euclidean
            # For euclidean: predict diff (1) if score > threshold, else same (0)
            preds = np.where(all_scores < th, 1, 0)
        
        # Compute confusion matrix components
        TP = np.sum((preds == 0) & (all_labels == 0))
        TN = np.sum((preds == 1) & (all_labels == 1))
        FP = np.sum((preds == 0) & (all_labels == 1))
        FN = np.sum((preds == 1) & (all_labels == 0))
        
        sens = TP / (TP + FN) if (TP + FN) > 0 else 0.0  # True positive rate for "same"
        spec = TN / (TN + FP) if (TN + FP) > 0 else 0.0  # True negative rate for "diff"
        acc = (TP + TN) / total if total > 0 else 0.0
        youden = sens + spec - 1
        metrics_list.append((th, acc, sens, spec, youden))
        counts.append({'youden': youden, 'tp': TP, 'tn': TN, 'fp': FP, 'fn': FN})
    
    # Print total Positive examples and Negative
    pos = TP + FN
    neg = TN + FP
    print(f"Total Positives: {pos} -- Total Negative {neg}")
    
    #Print the best youden counts
    best_youden = max(counts, key=lambda x: x['youden'])
    print(f"Best Youden: {best_youden}")
    
    
    # Identify the threshold with the maximum Youden's index.
    best = max(metrics_list, key=lambda x: x[4])
    best_threshold, best_acc, best_sens, best_spec, best_youden = best
    print(f"Best threshold based on Youden's index: {best_threshold:.2f}")
    print(f"Accuracy: {best_acc:.2f}, Sensitivity: {best_sens:.2f}, Specificity: {best_spec:.2f}, Youden's index: {best_youden:.2f}")
    
    
    # Save csv with predictions True or False for the best youden threshold with filenames list
    filenames = [(os.path.basename(p[0]), os.path.basename(p[1])) for p in test_dataset.pairs]
    predictions = pd.DataFrame({'filename': filenames, 'similarity': all_scores, 'ground_truth': all_labels})
    predictions.to_csv('predictions.csv', index=False)
    
    # Find threshold(s) that yield specificity >= 0.99.
    spec99 = [m for m in metrics_list if m[3] >= 0.99]
    if spec99:
        # Among those, choose the threshold with the highest sensitivity.
        best_spec99 = max(spec99, key=lambda x: x[2])
        th_spec99, acc_spec99, sens_spec99, spec_spec99, _ = best_spec99
        print(f"\nThreshold with specificity >= 0.99: {th_spec99:.2f}")
        print(f"Sensitivity: {sens_spec99:.2f}, Accuracy: {acc_spec99:.2f}, Specificity: {spec_spec99:.2f}")
    else:
        print("\nNo threshold found with specificity >= 0.99.")
    
    # Optionally, you could also plot the Youden index as a function of threshold.
    # Uncomment the following if desired:
    # thresholds_vals, acc_vals, sens_vals, spec_vals, youden_vals = zip(*metrics_list)
    # plt.figure()
    # plt.plot(thresholds_vals, youden_vals, marker='o')
    # plt.xlabel('Threshold')
    # plt.ylabel("Youden's Index")
    # plt.title("Youden's Index vs Threshold")
    # plt.show()
    
    return {
        'roc_auc': roc_auc,
        'best_threshold': best_threshold,
        'best_accuracy': best_acc,
        'best_sensitivity': best_sens,
        'best_specificity': best_spec,
        'best_youden': best_youden,
        'spec99_threshold': best_spec99[0] if spec99 else None,
        'spec99_accuracy': best_spec99[1] if spec99 else None,
        'spec99_sensitivity': best_spec99[2] if spec99 else None,
        'spec99_specificity': best_spec99[3] if spec99 else None
    }


# ---------------------------------------------------------------------------
# 3) Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--threshold', type=float, default=0.5, help='Cosine threshold')
    parser.add_argument('--no_show', action='store_true', help='If set, does not display plots.')
    parser.add_argument('--model', type=str, default='triplet_model.pth', help='Model checkpoint')
    parser.add_argument('--val', action='store_true', default=False, help='Use validation data')
    parser.add_argument('--data_source', type=str, default=cfg.PATH_DF, help='Path to the CSV file with data')

    args = parser.parse_args()
    ic(args)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    if args.val:
        _, data, _ = data_loader.get_data(data_source=args.data_source)
    else:
        _, _, data = data_loader.get_data(data_source=args.data_source)


    # Transform
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # Load your Siamese model
    parsed_args = parse_model_name(args.model)
    ic(parsed_args)
    
    # Build the enumerated pairs dataset
    if parsed_args['backbone'] == 'retfound':
        precomputed = True
    else:
        precomputed = False
    test_dataset = AllPairsDataset(data, transform=transform, use_precomputed=precomputed)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=2)

        
    # Create model with the arguments
    model = SiameseNetwork(
        embedding_dim=parsed_args['embedding_dim'],
        backbone_name= parsed_args['backbone'],
        pretrained= True,
        freeze_backbone=True,
        use_neck=parsed_args['use_neck'],
        neck_hidden_dim=128,  #!
        p_dropout=parsed_args['p_dropout'],
    ).to(device)
    
    model_ckpt = f'models/{args.model}'
    if not os.path.exists(model_ckpt):
        print(f"Checkpoint {model_ckpt} not found!")
        return
    model.load_state_dict(torch.load(model_ckpt, map_location=device))

    # Evaluate
    test_names = AllPairsDataset(data, transform=transform, use_precomputed=False)  # To get filenames
    evaluate_siamese_and_plot(model, test_loader, device, metric='cosine', test_dataset=test_names) #! Euclidean not good

    # If --no_show is set, you might want to hide or close plots
    if args.no_show:
        plt.close('all')

if __name__ == "__main__":
    main()
