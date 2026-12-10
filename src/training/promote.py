import json
import os
import shutil
from pathlib import Path


def get_active_metric(active_dir: Path) -> float:
    manifest_path = active_dir / "manifest.json"
    if not manifest_path.exists():
        return float("inf")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    return float(data.get("val_mse", float("inf")))


def promote_if_better(checkpoint_dir: Path, active_dir: Path, val_mse: float, min_improvement: float = 0.0) -> bool:
    current_best = get_active_metric(active_dir)
    if not (val_mse < current_best - min_improvement):
        return False

    active_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = active_dir.parent / f".staging_{checkpoint_dir.name}"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    for fname in ("model.pt", "scaler_stats.npz", "metadata.json"):
        shutil.copy2(checkpoint_dir / fname, staging_dir / fname)

    manifest_tmp = staging_dir / "manifest.json.tmp"
    manifest_final = staging_dir / "manifest.json"
    manifest_tmp.write_text(
        json.dumps({"run_id": checkpoint_dir.name, "val_mse": val_mse}, indent=2),
        encoding="utf-8",
    )
    os.replace(manifest_tmp, manifest_final)

    backup_dir = active_dir.parent / ".active_prev"
    if backup_dir.exists():
        shutil.rmtree(backup_dir)
    if active_dir.exists():
        active_dir.rename(backup_dir)
    staging_dir.rename(active_dir)
    if backup_dir.exists():
        shutil.rmtree(backup_dir)
    return True