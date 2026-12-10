from pathlib import Path
from dataclasses import dataclass

@dataclass
class TrainConfig:
    data_path: Path = Path("data/curated/eod_dataset.csv")
    target_column: str = "target"
    output_dir: Path = Path("artifacts")
    hidden_dim: int = 128
    dropout: float = 0.1
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 25
    val_split: float = 0.2
    grad_clip_norm: float = 1.0
    seed: int = 42

@dataclass
class SystemConfig:
    data_path: Path = Path("data/curated/eod_dataset.csv")
    target_column: str = "target"
    artifacts_dir: Path = Path("artifacts")
    in_features: int = 6
    hidden_dim: int = 128
    dropout: float = 0.1
    batch_size: int = 512
    lr: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 25
    val_split: float = 0.2
    grad_clip_norm: float = 1.0
    seed: int = 42
    min_improvement: float = 0.0