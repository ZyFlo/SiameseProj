import os
import argparse
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm

# Logging with wandb
import wandb

# Custom modules
import config as cfg
from loss import TripletDistanceLoss, TripletBCELoss
from model import SiameseNetwork
from dataloader import TripletDataset, get_data
from callbacks import EarlyStopping, ReduceLROnPlateau, MetricsCallback
from icecream import ic

# -------------------------------------------------------------------
# Configure icecream & Argument Parser
# -------------------------------------------------------------------
ic.configureOutput(includeContext=False)

parser = argparse.ArgumentParser(description='Train with TripletDataset (+ model hyperparams)')

# 1) Logging & Basic Controls
parser.add_argument('--verbose', action='store_true', default=True, help='Enable verbose output')
parser.add_argument('--epochs', type=int, default=50, help='Number of training epochs')
parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
parser.add_argument('--batch_size', type=int, default=32, help='Batch size')

# 2) Triplet Loss
parser.add_argument('--margin', type=float, default=1.0, help='Margin for TripletDistanceLoss')
parser.add_argument('--distance_type', type=str, default='euclidean', choices=['cosine','euclidean'],
                    help="Distance to use in TripletDistanceLoss")

# 3) EarlyStopping & LR Scheduler
parser.add_argument('--patience_es', type=int, default=10, help='Patience for EarlyStopping')
parser.add_argument('--patience_lr', type=int, default=5, help='Patience for ReduceLROnPlateau')

# 4) Model Hyperparams
parser.add_argument('--embedding_dim', type=int, default=128, help='Final embedding dimension')
parser.add_argument('--backbone_name', type=str, default='resnet18',
                    choices=['resnet18','resnet50','efficientnet_b0','mobilenet_v3','vgg16','retfound'],
                    help='Choice of backbone architecture')
parser.add_argument('--pretrained', type=lambda x: (str(x).lower() == 'true'),
                    default=True, help='Use pretrained weights? (true/false)')
parser.add_argument('--freeze_backbone', type=lambda x: (str(x).lower() == 'true'),
                    default=False, help='Freeze the backbone? (true/false)')
parser.add_argument('--use_neck', type=lambda x: (str(x).lower() == 'true'),
                    default=False, help='Whether to add a BN/ReLU/Dropout neck? (true/false)')
parser.add_argument('--neck_hidden_dim', type=int, default=64, help='Hidden size in the neck MLP')
parser.add_argument('--p_dropout', type=float, default=0.3, help='Dropout probability if use_neck=True')

# 5) W&B arguments (optional)
parser.add_argument('--wandb_project', type=str, default='change_detection', help='W&B project name')
parser.add_argument('--wandb_run_name', type=str, default='triplet_run', help='Name of this W&B run')

# 6) Data Source
parser.add_argument('--data_source', type=str, default=cfg.PATH_DF, help='Path to the CSV file with data')
parser.add_argument('--name_extra', type=str, default='', help='Extra name for the model')

args = parser.parse_args()

if args.verbose:
    ic.enable()
else:
    ic.disable()

# Optional: Initialize wandb
wandb.init(
    project=args.wandb_project,
    name=args.wandb_run_name,
    config=vars(args)
)

# -------------------------------------------------------------------
# Device & Model
# -------------------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ic(device)

model = SiameseNetwork(
    embedding_dim=args.embedding_dim,
    backbone_name=args.backbone_name,
    pretrained=args.pretrained,
    freeze_backbone=args.freeze_backbone,
    use_neck=args.use_neck,
    neck_hidden_dim=args.neck_hidden_dim,
    p_dropout=args.p_dropout,
).to(device)

model_name = (
    f"bb{args.backbone_name}_ed{args.embedding_dim}_dt{args.distance_type}_"
    f"lr{args.lr}_m{args.margin}_bs{args.batch_size}_un{args.use_neck}_"
    f"dp{args.p_dropout}_{args.name_extra}"
)
ic(f"Model name: {model_name}")

# -------------------------------------------------------------------
# Load Data (TripletDataset via get_data)
# Note: get_data(...) must now return (train_dataset, val_dataset, test_dataset)
# -------------------------------------------------------------------
train_dataset, val_dataset, test_dataset = get_data(data_source=args.data_source)

train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=2)
val_loader   = DataLoader(val_dataset,   batch_size=args.batch_size, shuffle=False, num_workers=2)

# Build a *pairwise* test loader for evaluate_on_test().
# Assume your test_dataset yields (img1, img2, label, path1, path2).
# If test_dataset is currently a TripletDataset, you’ll need to replace or adapt it with a PairDataset.
test_loader  = DataLoader(test_dataset,  batch_size=args.batch_size, shuffle=False, num_workers=2)

# -------------------------------------------------------------------
# Define Training Loop (with tqdm loading bars)
# -------------------------------------------------------------------
def train_triplet(model,
                  train_loader,
                  val_loader,
                  test_loader,
                  device,
                  epochs=50,
                  lr=1e-4,
                  margin=1.0,
                  distance_type='cosine',
                  patience_es=5,
                  patience_lr=3):

    # Instantiate MetricsCallback *once* so it can remember the best_threshold throughout training.
    metrics_cb = MetricsCallback(do_plot=False, data_list=None, transform=None, top_k=5)

    criterion = TripletBCELoss(margin=margin, distance_type=distance_type)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    early_stopper = EarlyStopping(patience=patience_es, min_delta=1e-4, mode='min', verbose=True)
    lr_scheduler  = ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=patience_lr, verbose=True)

    best_val_loss = float('inf')

    for epoch in range(epochs):
        # --- TRAIN ---
        model.train()
        running_loss = 0.0

        train_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]", leave=False)
        for anchor_img, positive_img, negative_img, prog_flag in train_bar:
            anchor_img = anchor_img.to(device)
            positive_img = positive_img.to(device)
            negative_img = negative_img.to(device)

            optimizer.zero_grad()
            out_anchor, out_positive, out_negative = model.forward_triplet(anchor_img, positive_img, negative_img)
            loss = criterion(out_anchor, out_positive, out_negative)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * anchor_img.size(0)
            train_bar.set_postfix(loss=f"{loss.item():.4f}")

        train_loss = running_loss / len(train_loader.dataset)

        # --- VALIDATION ---
        model.eval()
        val_running_loss = 0.0
        val_bar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]", leave=False)

        with torch.no_grad():
            for anchor_img, positive_img, negative_img, prog_flag in val_bar:
                anchor_img = anchor_img.to(device)
                positive_img = positive_img.to(device)
                negative_img = negative_img.to(device)

                out_anchor, out_positive, out_negative = model.forward_triplet(anchor_img, positive_img, negative_img)
                val_loss_ = criterion(out_anchor, out_positive, out_negative)
                val_running_loss += val_loss_.item() * anchor_img.size(0)
                val_bar.set_postfix(loss=f"{val_loss_:.4f}")

        val_loss = val_running_loss / len(val_loader.dataset)

        # Step callbacks
        early_stopper(val_loss)
        if early_stopper.should_stop():
            ic("Early stopping triggered.")
            break
        lr_scheduler.step(val_loss)

        # ─── METRICS CALLBACK ─────────────────────────────────────────────────
        # This will run the retrieval+pairwise‐threshold logic and store best_threshold in metrics_cb.
        metrics = metrics_cb.on_epoch_end(model, val_loader, device)

        # Logging to W&B
        wandb.log({
            "epoch": epoch + 1,
            "Train Loss": train_loss,
            "Val Loss": val_loss,
            "Metrics accuracy": metrics.get('accuracy', None),
            "Metrics spec": metrics.get('specificity', None),
            "Metrics sensitivity": metrics.get('sensitivity', None),
            "Best threshold": metrics.get('best_threshold', None),
        })

        print(
            f"Epoch [{epoch+1}/{epochs}] - "
            f"Train Loss: {train_loss:.4f} - "
            f"Val Loss: {val_loss:.4f}"
            f" - Metrics: {metrics}"
        )

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            os.makedirs('models', exist_ok=True)
            torch.save(model.state_dict(), f'models/{model_name}.pth')

    print("Training complete. Best val loss:", best_val_loss)

    # ────────────────────────────────────────────────────────────────────────────
    # AFTER TRAINING: run evaluate_on_test() and write results to CSV
    # ────────────────────────────────────────────────────────────────────────────
    print("Running final evaluation on test set...")

    # This will read each pair (img1,img2,label,path1,path2), compute embeddings, 
    # apply the stored best_threshold, and save a CSV.
    metrics_cb.evaluate_on_test(
        model=model,
        test_loader=test_loader,
        device=device,
        output_csv_path="test_results.csv"
    )

    print("All done. Test‐set CSV is at `test_results.csv`.")


# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------
def main():
    train_triplet(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        device=device,
        epochs=args.epochs,
        lr=args.lr,
        margin=args.margin,
        distance_type=args.distance_type,
        patience_es=args.patience_es,
        patience_lr=args.patience_lr
    )

if __name__ == "__main__":
    main()
