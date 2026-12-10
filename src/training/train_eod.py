from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.config import SystemConfig
from src.data.dataset import build_loaders
from src.models.resmlp import ResidualMLP
from src.training.promote import promote_if_better


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.inference_mode()
def eval_mse(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> float:
    model.eval()
    total_loss = 0.0
    total_rows = 0
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        loss = criterion(model(xb), yb)
        total_loss += loss.item() * yb.shape[0]
        total_rows += yb.shape[0]
    return total_loss / max(total_rows, 1)


def train_end_of_day(cfg: SystemConfig) -> dict[str, object]:
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader, feature_cols, mean, std = build_loaders(
        data_path=cfg.data_path,
        target_column=cfg.target_column,
        batch_size=cfg.batch_size,
        val_split=cfg.val_split,
        seed=cfg.seed,
    )

    model = ResidualMLP(
        in_features=len(feature_cols),
        hidden_dim=cfg.hidden_dim,
        dropout=cfg.dropout,
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    best_val_mse = float("inf")
    best_weights: dict[str, torch.Tensor] | None = None

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        train_loss = 0.0
        train_rows = 0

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

            train_loss += loss.item() * yb.shape[0]
            train_rows += yb.shape[0]

        val_mse = eval_mse(model, val_loader, criterion, device)
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        print(
            f"Epoch {epoch:02d}/{cfg.epochs:02d} | "
            f"train_mse={train_loss / max(train_rows, 1):.6f} | val_mse={val_mse:.6f}"
        )

    run_id = datetime.now(timezone.utc).strftime("run_%Y%m%d_%H%M%S")
    ckpt_dir = cfg.artifacts_dir / "checkpoints" / run_id
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    weights_to_save = best_weights if best_weights is not None else {
        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
    }
    torch.save(weights_to_save, ckpt_dir / "model.pt")
    np.savez(ckpt_dir / "scaler_stats.npz", mean=mean, std=std)

    metadata = {
        "run_id": run_id,
        "in_features": len(feature_cols),
        "feature_cols": feature_cols,
        "hidden_dim": cfg.hidden_dim,
        "dropout": cfg.dropout,
        "target_column": cfg.target_column,
        "val_mse": best_val_mse,
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()},
    }
    (ckpt_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    active_dir = cfg.artifacts_dir / "active"
    promoted = promote_if_better(
        checkpoint_dir=ckpt_dir,
        active_dir=active_dir,
        val_mse=best_val_mse,
        min_improvement=cfg.min_improvement,
    )
    return {
        "run_id": run_id,
        "checkpoint_dir": str(ckpt_dir),
        "val_mse": best_val_mse,
        "promoted": promoted,
    }