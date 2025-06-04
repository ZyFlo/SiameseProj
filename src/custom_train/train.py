
import os
import argparse
import torch
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
import wandb
from tqdm import tqdm

import config as cfg
from loss import ImageRegressionLoss
from model import RegressionNetwork
import dataloader as data_loader
from callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    MetricsCallback,
    jensen_shannon,
    r2_fn,
    pearsonr_fn
)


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
    # Loss and optimizer
    criterion = ImageRegressionLoss(loss_type='smooth_l1')
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # Callbacks
    early_stopper = EarlyStopping(patience=patience_es, min_delta=1e-4, mode='min', verbose=True)
    lr_scheduler  = ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=patience_lr, verbose=True)
    metrics_cb    = MetricsCallback(verbose=False)

    best_val_loss = float('inf')

    for epoch in range(1, epochs + 1):
        # --- TRAINING ---
        model.train()
        train_loss_sum = 0.0
        train_bar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs} [Train]", leave=False)
        for images, targets in train_bar:
            images = images.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            _, preds = model(images)
            loss = criterion(preds, targets)
            loss.backward()
            optimizer.step()

            train_loss_sum += loss.item() * images.size(0)
            train_bar.set_postfix(loss=f"{loss.item():.4f}")

        train_loss = train_loss_sum / len(train_loader.dataset)

        # --- VALIDATION ---
        model.eval()
        val_loss_sum = 0.0
        val_bar = tqdm(val_loader, desc=f"Epoch {epoch}/{epochs} [Val]", leave=False)
        with torch.no_grad():
            for images, targets in val_bar:
                images = images.to(device)
                targets = targets.to(device)

                _, preds = model(images)
                loss_val = criterion(preds, targets)
                val_loss_sum += loss_val.item() * images.size(0)
                val_bar.set_postfix(loss=f"{loss_val.item():.4f}")

        val_loss = val_loss_sum / len(val_loader.dataset)

        # --- CALLBACKS ---
        early_stopper(val_loss)
        if early_stopper.should_stop():
            print("Early stopping triggered.\n")
            break
        lr_scheduler.step(val_loss)

        # Print full set of metrics via our callback (JS, R2, Pearson, MAE, MSE)
        metrics_cb.on_epoch_end(model, val_loader, device)

        # --- EXTRA METRICS FOR LOGGING (duplicate of callback’s computations) ---
        preds_all, targs_all = [], []
        with torch.no_grad():
            for images, targets in val_loader:
                images = images.to(device)
                targets = targets.to(device)
                _, preds_batch = model(images)
                preds_all.append(preds_batch.cpu())
                targs_all.append(targets.cpu())
        preds_tensor = torch.cat(preds_all)
        targs_tensor = torch.cat(targs_all)

        js      = jensen_shannon(preds_tensor, targs_tensor).item()
        r2      = r2_fn(preds_tensor, targs_tensor).item()
        pearson = pearsonr_fn(preds_tensor, targs_tensor).item()
        mae     = F.l1_loss(preds_tensor, targs_tensor).item()
        mse     = F.mse_loss(preds_tensor, targs_tensor).item()

        # --- LOGGING ---
        wandb.log({
            "epoch":            epoch,
            "Train Loss":       train_loss,
            "Val Loss":         val_loss,
            "Jensen-Shannon":   js,
            "R2":               r2,
            "Pearson":          pearson,
            "MAE":              mae,
            "MSE":              mse
        })

        print(
            f"Epoch [{epoch}/{epochs}] "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"JS: {js:.4f} | R2: {r2:.4f} | Pearson: {pearson:.4f} | "
            f"MAE: {mae:.4f} | MSE: {mse:.4f}"
        )

        # --- SAVE BEST MODEL ---
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            os.makedirs('models', exist_ok=True)
            torch.save(model.state_dict(), os.path.join('models', f"{model_name}.pth"))

    print(f"Training complete. Best Val Loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train image regression model")
    # Training hyperparameters
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=1e-2, help='Learning rate')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size')
    parser.add_argument('--patience_es', type=int, default=10, help='EarlyStopping patience')
    parser.add_argument('--patience_lr', type=int, default=10, help='LR scheduler patience')
    # Model configuration
    parser.add_argument('--embedding_dim', type=int, default=128, help='Embedding dimension')
    parser.add_argument('--backbone_name', type=str, default='vgg16', help='Backbone architecture')
    parser.add_argument('--pretrained', action='store_true', help='Use pretrained weights')
    parser.add_argument('--freeze_backbone', action='store_true', help='Freeze backbone weights')
    parser.add_argument('--use_neck', action='store_true', help='Add neck layers')
    parser.add_argument('--neck_hidden_dim', type=int, default=256, help='Neck hidden dimension')
    parser.add_argument('--p_dropout', type=float, default=0.3, help='Dropout probability')
    # W&B
    parser.add_argument('--wandb_project', type=str, default='regression_project', help='W&B project name')
    parser.add_argument('--wandb_run_name', type=str, default='regression_run', help='W&B run name')
    # Data source
    parser.add_argument('--data_source', type=str, default=cfg.PATH_DF, help='Path to data CSV')
    parser.add_argument('--name_extra', type=str, default='', help='Extra suffix for model name')

    args = parser.parse_args()

    # Initialize W&B
    wandb.init(project=args.wandb_project, name=args.wandb_run_name, config=vars(args))

    # Device setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Model instantiation
    model = RegressionNetwork(
        embedding_dim=args.embedding_dim,
        backbone_name=args.backbone_name,
        pretrained=args.pretrained,
        freeze_backbone=  False, #args.freeze_backbone,
        use_neck=args.use_neck,
        neck_hidden_dim=args.neck_hidden_dim,
        p_dropout=args.p_dropout
    ).to(device)

    model_name = (
        f"bb{args.backbone_name}_ed{args.embedding_dim}_lr{args.lr}"
        f"_bs{args.batch_size}_{args.name_extra}"
    )

    # Load data
    train_dataset, val_dataset, _ = data_loader.get_data(data_source=args.data_source)

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4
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


