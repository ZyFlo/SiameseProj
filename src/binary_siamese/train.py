import os
import argparse
import torch
import datetime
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
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    args
):
    # ─── INITIAL FREEZE ─────────────────────────────────────────────────────────
    if args.freeze_backbone:
        model.freeze_backbone()
        print(f"→ Backbone frozen for first {args.freeze_epochs} epochs.")

    # ─── BUILD OPTIMIZER ───────────────────────────────────────────────────────
    backbone_params = list(model.embedding_net.features.parameters())
    non_backbone_params = [
        p for p in model.parameters() if p not in set(backbone_params)
    ]
    optimizer = optim.Adam(
        [
            {"params": non_backbone_params, "lr": args.lr},
        ],
        weight_decay=args.weight_decay
    )

    # ─── LOSS, SCHEDULER, CALLBACKS ────────────────────────────────────────────
    best_val_loss = float("inf")
    early_stopper = EarlyStopping(
        patience=args.patience_es, min_delta=1e-4, mode="min", verbose=True
    )
    lr_scheduler = ReduceLROnPlateau(
        optimizer, mode="min", factor=0.1, patience=args.patience_lr, verbose=True
    )
    metrics_cb = MetricsCallback(verbose=False)
    criterion = nn.BCEWithLogitsLoss()

    # ─── TRAINING LOOP ─────────────────────────────────────────────────────────
    for epoch in range(1, args.epochs + 1):
        if args.freeze_backbone and (epoch == args.freeze_epochs + 1):
            model.unfreeze_backbone()
            print(f"→ Unfreezing backbone at epoch {epoch}.")
            optimizer.add_param_group({
                "params": backbone_params,
                "lr": args.lr_backbone,
            })

        # ─── TRAINING ────────────────────────────────────────────────────────
        model.train()
        train_loss_sum = 0.0
        train_bar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs} [Train]", leave=False)

        for (img1, img2), labels in train_bar:
            img1 = img1.to(device)
            img2 = img2.to(device)
            labels = labels.to(device).float().view(-1)

            optimizer.zero_grad()
            _, _, _, logit = model(img1, img2)
            loss = criterion(logit, labels)
            loss.backward()
            optimizer.step()

            train_loss_sum += loss.item() * img1.size(0)
            train_bar.set_postfix(loss=f"{loss.item():.4f}")

        avg_train_loss = train_loss_sum / len(train_loader.dataset)

        # ─── VALIDATION ──────────────────────────────────────────────────────
        model.eval()
        val_loss_sum = 0.0
        val_bar = tqdm(val_loader, desc=f"Epoch {epoch}/{args.epochs} [Val]", leave=False)

        with torch.no_grad():
            for (img1, img2), labels in val_bar:
                img1 = img1.to(device)
                img2 = img2.to(device)
                labels = labels.to(device).float().view(-1)

                _, _, _, logit = model(img1, img2)
                loss_val = criterion(logit, labels)

                val_loss_sum += loss_val.item() * img1.size(0)
                val_bar.set_postfix(loss=f"{loss_val.item():.4f}")

        avg_val_loss = val_loss_sum / len(val_loader.dataset)

        # ─── EARLY STOPPING & LR SCHEDULER ──────────────────────────────────────
        early_stopper(avg_val_loss)
        if early_stopper.should_stop():
            print("→ Early stopping triggered.\n")
            break
        lr_scheduler.step(avg_val_loss)

        # ─── METRICS CALLBACK ─────────────────────────────────────────────────
        metrics = metrics_cb.on_epoch_end(model, val_loader, device)

        # ─── LOGGING TO W&B ───────────────────────────────────────────────────
        wandb.log({
            "epoch":               epoch,
            "Train BCE Loss":      avg_train_loss,
            "Val BCE Loss":        avg_val_loss,
            "Val Accuracy":        metrics["accuracy"],
            "Val Precision":       metrics["precision"],
            "Val Recall":          metrics["recall"],
            "Val F1":              metrics["f1"],
            "Val AUC":             metrics["auc"],
            "Val PRC":             metrics["prc"],
        })

        print(
            f"Epoch [{epoch}/{args.epochs}] "
            f"Train Loss: {avg_train_loss:.4f} | "
            f"Val Loss: {avg_val_loss:.4f} | "
            f"Acc: {metrics['accuracy']:.4f} | Prec: {metrics['precision']:.4f} | "
            f"Rec: {metrics['recall']:.4f} | F1: {metrics['f1']:.4f} | "
            f"AUC: {metrics['auc']:.4f} | PRC: {metrics['prc']:.4f}"
        )

        # ─── SAVE BEST MODEL ─────────────────────────────────────────────────
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            os.makedirs('models', exist_ok=True)
            torch.save(model.state_dict(), os.path.join('models', f"{args.model_name}.pth"))

    print(f"Training complete. Best Val Loss: {best_val_loss:.4f}")

def test(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
):
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    model.eval()
    with torch.no_grad():
        for (img1, img2), labels in tqdm(test_loader):
            img1 = img1.to(device)
            img2 = img2.to(device)
            labels = labels.to(device).float().view(-1)

            _, _, _, logit = model(img1, img2)
            preds = (torch.sigmoid(logit) > 0.5).float()

            correct += (preds == labels).sum()
            total += labels.size(0)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

        wandb.log({"Test Accuracy": correct / total})

    #torch.onnx.export(model, (img1, img2), f"models/{args.model_name}.onnx")
    #wandb.save(f"models/{args.model_name}.onnx")
            

    accuracy = correct / total if total > 0 else 0

    print(f"\n Test Results:")
    print(f"   Total samples: {total}")
    print(f"   Correct predictions: {correct}")
    print(f"   Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Siamese network with classification head")

    # ─── Training hyperparameters ─────────────────────────────────────────────
    parser.add_argument('--epochs',          type=int,   default=25)
    parser.add_argument('--lr',              type=float, default=1e-3)
    parser.add_argument('--lr_backbone',     type=float, default=1e-4)
    parser.add_argument('--weight_decay',    type=float, default=1e-5)
    parser.add_argument('--margin',          type=float, default=1.0)  # unused now
    parser.add_argument('--freeze_epochs',   type=int,   default=3)
    parser.add_argument('--freeze_backbone', action='store_true')
    parser.add_argument('--patience_es',     type=int,   default=10)
    parser.add_argument('--patience_lr',     type=int,   default=10)
    parser.add_argument('--batch_size',      type=int,   default=32)

    # ─── Model configuration ───────────────────────────────────────────────────
    parser.add_argument('--embedding_dim',         type=int,   default=128)
    parser.add_argument('--backbone_name',         type=str,   default='resnet50')
    parser.add_argument('--pretrained',            action='store_false')
    parser.add_argument('--neck_type',            type=str,   default='single')  # options: see build_neck
    parser.add_argument('--use_neck',              action='store_false')
    parser.add_argument('--neck_hidden_dim',       type=int,   default=512)
    parser.add_argument('--neck_bottleneck_dim',   type=int,   default=256)  # NEW!
    parser.add_argument('--p_dropout',             type=float, default=0.3)
    parser.add_argument('--classifier_hidden_dim', type=int,   default=512)
    parser.add_argument('--classification_dropout', type=float, default=0.4)
    parser.add_argument('--distance_metric',       type=str,   default='cosine')

    # ─── Cross‐validation settings ─────────────────────────────────────────────
    parser.add_argument('--n_splits', type=int, default=5)
    parser.add_argument('--fold_idx', type=int, default=0)
    parser.add_argument('--seed',     type=int, default=42)

    # ─── W&B ───────────────────────────────────────────────────────────────────
    parser.add_argument('--wandb_project',  type=str, default='change_detection')
    parser.add_argument('--wandb_run_name', type=str, default='siamese_run')

    # ─── Data source ───────────────────────────────────────────────────────────
    parser.add_argument('--data_source', type=str, default=cfg.PATH_DF_FGNET)#cfg.PATH_DF_CND #cfg.PATH_DF
    parser.add_argument('--name_extra',  type=str, default='')

    args = parser.parse_args()
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    args.wandb_run_name = f"{args.backbone_name}_ed{args.embedding_dim}_bs{args.batch_size}_lr{args.lr}_nt{args.neck_type}_{timestamp}"
    wandb.init(project=args.wandb_project, name=args.wandb_run_name, config=vars(args))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = SiameseNetwork(
        embedding_dim=args.embedding_dim,
        backbone_name=args.backbone_name,
        pretrained=args.pretrained,
        freeze_backbone=args.freeze_backbone,
        neck_type=args.neck_type,
        neck_bottleneck_dim=args.neck_bottleneck_dim,
        use_neck=args.use_neck,
        neck_hidden_dim=args.neck_hidden_dim,
        p_dropout=args.p_dropout,
        classifier_hidden_dim=args.classifier_hidden_dim,
        classification_dropout=args.classification_dropout,
        distance_metric=args.distance_metric
    ).to(device)

    args.model_name = (
        f"siam_{args.backbone_name}_ed{args.embedding_dim}_lr{args.lr}"
        f"_fb{int(args.freeze_backbone)}_fe{args.freeze_epochs}_{args.name_extra}"
    )

    train_dataset, val_dataset, test_dataset = data_loader.get_data(
        data_source=args.data_source,
        fold_idx=args.fold_idx,
        n_splits=args.n_splits,
        seed=args.seed
    )

    from torch.utils.data import Subset
    import numpy as np
    t_indices = np.random.choice(len(train_dataset), size=1000, replace=False)
    train_subset = Subset(train_dataset, t_indices)

    v_indices = np.random.choice(len(val_dataset), size=250, replace=False)
    val_subset = Subset(val_dataset, v_indices)

    train_loader = DataLoader(train_subset, batch_size=args.batch_size, shuffle=True, num_workers=4)
    val_loader   = DataLoader(val_subset,   batch_size=args.batch_size, shuffle=False, num_workers=4)
    test_loader  = DataLoader(test_dataset,  batch_size=args.batch_size, shuffle=False, num_workers=4)

    print(f"→ Train samples: {len(train_subset)}")
    train(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        args=args
    )

    test(
        model=model,
        test_loader=test_loader,
        device=device,
    )

