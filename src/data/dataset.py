from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset


class LowDimBatchDataset(Dataset):
    """Holds float32 low-dim features (N, F) and targets (N, 1)."""

    def __init__(self, features: np.ndarray, targets: np.ndarray) -> None:
        if features.ndim != 2:
            raise ValueError(f"Expected 2D features (N, F), got shape {features.shape}.")
        if len(features) != len(targets):
            raise ValueError("Features and targets must have matching row counts.")
        self.x = torch.as_tensor(features, dtype=torch.float32)
        self.y = torch.as_tensor(targets, dtype=torch.float32).unsqueeze(-1)

    def __len__(self) -> int:
        return self.x.shape[0]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.x[idx], self.y[idx]


def build_loaders(
    data_path: Path,
    target_column: str,
    batch_size: int,
    val_split: float,
    seed: int,
) -> tuple[DataLoader, DataLoader, list[str], np.ndarray, np.ndarray]:
    df = pd.read_csv(data_path)
    if target_column not in df.columns:
        raise KeyError(f"Missing target column '{target_column}' in {data_path}.")

    feature_cols = [c for c in df.columns if c != target_column]
    if not feature_cols:
        raise ValueError("No feature columns found.")

    x_raw = df[feature_cols].to_numpy(dtype=np.float32)
    y_raw = df[target_column].to_numpy(dtype=np.float32)

    # Time-ordered split: earlier rows train, later rows validate
    split_idx = int(len(df) * (1.0 - val_split))
    split_idx = max(1, min(split_idx, len(df) - 1))

    x_train_raw, y_train = x_raw[:split_idx], y_raw[:split_idx]
    x_val_raw, y_val = x_raw[split_idx:], y_raw[split_idx:]

    mean = x_train_raw.mean(axis=0)
    std = np.where(x_train_raw.std(axis=0) > 1e-8, x_train_raw.std(axis=0), 1.0).astype(np.float32)

    x_train = (x_train_raw - mean) / std
    x_val = (x_val_raw - mean) / std

    train_loader = DataLoader(LowDimBatchDataset(x_train, y_train), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(LowDimBatchDataset(x_val, y_val), batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, feature_cols, mean, std