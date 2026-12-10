import json
from pathlib import Path
import numpy as np
import torch

from src.models.resmlp import ResidualMLP


class MomentBatchScorer:
    """Evaluates (N, F) low-dimensional values at a moment with hot-reload support."""

    def __init__(self, active_dir: Path, device: torch.device | None = None) -> None:
        self.active_dir = active_dir
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.run_id: str | None = None
        self.model: ResidualMLP | None = None
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None
        self.refresh_if_needed()

    def refresh_if_needed(self) -> bool:
        manifest_path = self.active_dir / "manifest.json"
        if not manifest_path.exists():
            return False

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        new_run_id = manifest.get("run_id")
        if new_run_id == self.run_id and self.model is not None:
            return False

        meta = json.loads((self.active_dir / "metadata.json").read_text(encoding="utf-8"))
        model = ResidualMLP(
            in_features=int(meta["in_features"]),
            hidden_dim=int(meta["hidden_dim"]),
            dropout=float(meta.get("dropout", 0.0)),
        ).to(self.device).eval()

        state_dict = torch.load(self.active_dir / "model.pt", map_location=self.device, weights_only=True)
        model.load_state_dict(state_dict)

        stats = np.load(self.active_dir / "scaler_stats.npz")
        mean = np.asarray(stats["mean"], dtype=np.float32)
        std = np.where(np.asarray(stats["std"], dtype=np.float32) > 1e-8, stats["std"], 1.0).astype(np.float32)

        self.model = model
        self.mean = mean
        self.std = std
        self.run_id = new_run_id
        return True

    @torch.inference_mode()
    def score_moment(self, moment_rows: np.ndarray) -> np.ndarray:
        """
        Args:
            moment_rows: 2D array of shape (N, F) representing N items/readings at one moment.
        Returns:
            1D float32 array of shape (N,) containing model scores for each row at that moment.
        """
        self.refresh_if_needed()
        if self.model is None or self.mean is None or self.std is None:
            raise RuntimeError(f"No active model found in {self.active_dir}. Run end-of-day training first.")

        arr = np.asarray(moment_rows, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != self.mean.shape[0]:
            raise ValueError(
                f"Expected shape (N, {self.mean.shape[0]}), got {arr.shape}."
            )

        normed = (arr - self.mean) / self.std
        tensor_x = torch.from_numpy(normed).to(self.device)
        preds = self.model(tensor_x).squeeze(-1).cpu().numpy().astype(np.float32)
        return preds