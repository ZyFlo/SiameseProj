import os
import argparse
import torch
import torch.optim as optim
import torch.nn as nn
from torch.utils.data import DataLoader
import wandb
from tqdm import tqdm

import config as cfg
from model import SiameseNetwork
import dataloader as data_loader
from callbacks import EarlyStopping, ReduceLROnPlateau, MetricsCallback


def train(
    model,
    train_loader,
    val_loader,
    device,
    epochs,
    lr,
    patience_es,
    patience_lr,
    model_name
):
    # --- Loss and optimizer (binary classification) ---
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # --- Callbacks ---
    early_stopper = EarlyStopping(patience=patience_es, min_delta=1e-4, mode='min', verbose=True)
    lr_scheduler  = ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=patience_lr, verbose=True)
    metrics_cb    = MetricsCallback(verbose=False)  # will compute BCE + contrastive + classification metrics

    best_val_loss = float('inf')

    for epoch in range(1, epochs + 1):
        # --- TRAINING ---
        model.train()
        train_loss_sum = 0.0
        train_bar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs} [Train]", leave=False)
        for (img1, img2), labels in train_bar:
            img1 = img1.to(device)
            img2 = img2.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            emb1, emb2, dist, logit = model(img1, img2)
            loss = criterion(logit, labels)
            loss.backward()
            optimizer.step()

            train_loss_sum += loss.item() * img1.size(0)
            train_bar.set_postfix(loss=f"{loss.item():.4f}")

        train_loss = train_loss_sum / len(train_loader.dataset)

        # --- VALIDATION ---
        model.eval()
        val_loss_sum = 0.0
        val_bar = tqdm(val_loader, desc=f"Epoch {epoch}/{epochs} [Val]", leave=False)
        with torch.no_grad():
            for (img1, img2), labels in val_bar:
                img1 = img1.to(device)
                img2 = img2.to(device)
                labels = labels.to(device)

                emb1, emb2, dist, logit = model(img1, img2)
                loss_val = criterion(logit, labels)
                val_loss_sum += loss_val.item() * img1.size(0)
                val_bar.set_postfix(loss=f"{loss_val.item():.4f}")

        val_loss = val_loss_sum / len(val_loader.dataset)

        # --- CALLBACKS: EarlyStopping & LR Scheduler ---
        early_stopper(val_loss)
        if early_stopper.should_stop():
            print("Early stopping triggered.\n")
            break
        lr_scheduler.step(val_loss)

        # --- METRICS CALLBACK ---
        # This computes:
        #   - average BCE loss
        #   - average contrastive loss
        #   - classification metrics: accuracy, precision, recall, F1, AUC, PRC
        metrics = metrics_cb.on_epoch_end(model, val_loader, device)

        # --- LOGGING TO W&B ---
        wandb.log({
            "epoch":              epoch,
            "Train Loss (BCE)":   train_loss,
            "Val Loss (BCE)":     val_loss,
            "Val BCE Loss":       metrics["loss_bce"],
            "Val Contrastive":    metrics["loss_contrastive"],
            "Val Accuracy":       metrics["accuracy"],
            "Val Precision":      metrics["precision"],
            "Val Recall":         metrics["recall"],
            "Val F1":             metrics["f1"],
            "Val AUC":            metrics["auc"],
            "Val PRC":            metrics["prc"]
        })

        print(
            f"Epoch [{epoch}/{epochs}] "
            f"Train BCE: {train_loss:.4f} | Val BCE: {val_loss:.4f} | "
            f"Acc: {metrics['accuracy']:.4f} | Precision: {metrics['precision']:.4f} | "
            f"Recall: {metrics['recall']:.4f} | F1: {metrics['f1']:.4f} | "
            f"AUC: {metrics['auc']:.4f} | PRC: {metrics['prc']:.4f}"
        )

        # --- SAVE BEST MODEL ---
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            os.makedirs('models', exist_ok=True)
            torch.save(model.state_dict(), os.path.join('models', f"{model_name}.pth"))

    print(f"Training complete. Best Val Loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train change-detection Siamese network")
    # Training hyperparameters
    parser.add_argument('--epochs',     type=int,   default=50,   help='Number of epochs')
    parser.add_argument('--lr',         type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--batch_size', type=int,   default=16,   help='Batch size')
    parser.add_argument('--patience_es',type=int,   default=10,   help='EarlyStopping patience')
    parser.add_argument('--patience_lr',type=int,   default=10,   help='LR scheduler patience')
    # Model configuration
    parser.add_argument('--embedding_dim',   type=int,    default=128, help='Embedding dimension')
    parser.add_argument('--backbone_name',   type=str,    default='resnet18', help='Backbone (e.g., resnet18, vgg16, retfound)')
    parser.add_argument('--pretrained',      action='store_true', help='Use pretrained backbone weights')
    parser.add_argument('--freeze_backbone', action='store_true', help='Freeze backbone during training')
    parser.add_argument('--use_neck',        action='store_true', help='Add neck (MLP) after backbone')
    parser.add_argument('--neck_hidden_dim', type=int,    default=256,  help='Hidden dimension for neck')
    parser.add_argument('--p_dropout',       type=float,  default=0.3,  help='Dropout probability in neck')
    # Cross-validation settings
    parser.add_argument('--n_splits', type=int, default=5, help='Number of CV folds (default=5)')
    parser.add_argument('--fold_idx', type=int, default=0, help='Which fold to use as test (0-based)')
    parser.add_argument('--seed',     type=int, default=42, help='Random seed for splitting')
    # W&B
    parser.add_argument('--wandb_project',   type=str, default='change_detection',  help='W&B project name')
    parser.add_argument('--wandb_run_name',  type=str, default='siamese_run',      help='W&B run name')
    # Data source
    parser.add_argument('--data_source', type=str, default=cfg.PATH_DF, help='Path to CSV with patient/image info')
    parser.add_argument('--name_extra',  type=str, default='', help='Extra suffix for model filename')

    args = parser.parse_args()

    # Initialize W&B
    wandb.init(project=args.wandb_project, name=args.wandb_run_name, config=vars(args))

    # Device setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Model instantiation (SiameseNetwork)
    model = SiameseNetwork(
        embedding_dim=args.embedding_dim,
        backbone_name=args.backbone_name,
        pretrained=args.pretrained,
        freeze_backbone=args.freeze_backbone,
        use_neck=args.use_neck,
        neck_hidden_dim=args.neck_hidden_dim,
        p_dropout=args.p_dropout
    ).to(device)

    # Build a descriptive model name for saving
    model_name = (
        f"siam_{args.backbone_name}_ed{args.embedding_dim}_lr{args.lr}"
        f"_bs{args.batch_size}_{args.name_extra}"
    )

    # Load data with CV split at patient level
    train_dataset, val_dataset, _ = data_loader.get_data(
        data_source=args.data_source,
        fold_idx=args.fold_idx,
        n_splits=args.n_splits,
        seed=args.seed
    )

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,  num_workers=4
    )
    val_loader = DataLoader(
        val_dataset,   batch_size=args.batch_size, shuffle=False, num_workers=4
    )

    # Start training
    train(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=args.epochs,
        lr=args.lr,
        patience_es=args.patience_es,
        patience_lr=args.patience_lr,
        model_name=model_name
    )