'''
Provides a reusable run_training(cfg) function plus a main() CLI entry point 
so you can either run 

python -m src.train --data-path ... 
or 
import run_training 

directly from another script or scheduler.
'''

import argparse
import json
import random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.config import TrainConfig
from src.data import create_dataloaders
from src.model import ResidualMLP


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.eval()
    loss_sum = 0.0
    count = 0
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        preds = model(xb)
        loss = criterion(preds, yb)
        loss_sum += loss.item() * yb.shape[0]
        count += yb.shape[0]
    return loss_sum / max(count, 1)


def run_training(cfg: TrainConfig) -> Path:
    seed_everything(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader, in_features, mean, std = create_dataloaders(
        data_path=cfg.data_path,
        target_column=cfg.target_column,
        batch_size=cfg.batch_size,
        val_split=cfg.val_split,
        seed=cfg.seed,
    )

    model = ResidualMLP(
        in_features=in_features,
        hidden_dim=cfg.hidden_dim,
        dropout=cfg.dropout,
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_count = 0

        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()

            if cfg.grad_clip_norm > 0:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
            optimizer.step()

            train_loss_sum += loss.item() * yb.shape[0]
            train_count += yb.shape[0]

        train_loss = train_loss_sum / max(train_count, 1)
        val_loss = evaluate(model, val_loader, criterion, device)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        print(f"Epoch {epoch:02d}/{cfg.epochs:02d} | train_mse={train_loss:.6f} | val_mse={val_loss:.6f}")

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    weights_path = cfg.output_dir / "best_model.pt"
    torch.save(best_state if best_state is not None else model.state_dict(), weights_path)

    np.savez(cfg.output_dir / "scaler_stats.npz", mean=mean, std=std)
    metadata = {
        "in_features": in_features,
        "hidden_dim": cfg.hidden_dim,
        "dropout": cfg.dropout,
        "target_column": cfg.target_column,
        "best_val_mse": best_val_loss,
    }
    (cfg.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return weights_path


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="Train a PyTorch model on a CSV dataset.")
    parser.add_argument("--data-path", type=Path, default=TrainConfig.data_path)
    parser.add_argument("--target-column", type=str, default=TrainConfig.target_column)
    parser.add_argument("--output-dir", type=Path, default=TrainConfig.output_dir)
    parser.add_argument("--hidden-dim", type=int, default=TrainConfig.hidden_dim)
    parser.add_argument("--dropout", type=float, default=TrainConfig.dropout)
    parser.add_argument("--batch-size", type=int, default=TrainConfig.batch_size)
    parser.add_argument("--lr", type=float, default=TrainConfig.lr)
    parser.add_argument("--weight-decay", type=float, default=TrainConfig.weight_decay)
    parser.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    parser.add_argument("--val-split", type=float, default=TrainConfig.val_split)
    parser.add_argument("--grad-clip-norm", type=float, default=TrainConfig.grad_clip_norm)
    parser.add_argument("--seed", type=int, default=TrainConfig.seed)
    args = parser.parse_args()

    return TrainConfig(
        data_path=args.data_path,
        target_column=args.target_column,
        output_dir=args.output_dir,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        epochs=args.epochs,
        val_split=args.val_split,
        grad_clip_norm=args.grad_clip_norm,
        seed=args.seed,
    )


def main() -> None:
    cfg = parse_args()
    saved_path = run_training(cfg)
    print(f"Saved best checkpoint to {saved_path}")


if __name__ == "__main__":
    main()