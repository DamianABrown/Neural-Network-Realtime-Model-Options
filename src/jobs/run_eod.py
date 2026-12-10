import argparse
from pathlib import Path

from src.config import SystemConfig
from src.training.train_eod import train_end_of_day


def main() -> None:
    parser = argparse.ArgumentParser(description="Run end-of-day training and checkpoint promotion.")
    parser.add_argument("--data-path", type=Path, default=SystemConfig.data_path)
    parser.add_argument("--target-column", type=str, default=SystemConfig.target_column)
    parser.add_argument("--artifacts-dir", type=Path, default=SystemConfig.artifacts_dir)
    parser.add_argument("--epochs", type=int, default=SystemConfig.epochs)
    parser.add_argument("--batch-size", type=int, default=SystemConfig.batch_size)
    parser.add_argument("--lr", type=float, default=SystemConfig.lr)
    args = parser.parse_args()

    cfg = SystemConfig(
        data_path=args.data_path,
        target_column=args.target_column,
        artifacts_dir=args.artifacts_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )
    result = train_end_of_day(cfg)
    print(f"Finished {result['run_id']} | val_mse={result['val_mse']:.6f} | promoted={result['promoted']}")


if __name__ == "__main__":
    main()