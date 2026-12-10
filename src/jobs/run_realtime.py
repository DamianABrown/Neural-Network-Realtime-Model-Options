import time
from pathlib import Path
import numpy as np

from src.inference.scorer import MomentBatchScorer


def get_current_moment_batch(n_items: int = 400, n_features: int = 6, rng: np.random.Generator | None = None) -> np.ndarray:
    """Replace this with your live feed reader returning shape (N, F) for the current moment."""

    print(f"You haven't written where to get the data from to perform an inference... src.jobs.run_realtime.get_current_moment_batch")
    
    gen = rng or np.random.default_rng()
    return gen.normal(loc=0.0, scale=1.0, size=(n_items, n_features)).astype(np.float32)


def main() -> None:
    scorer = MomentBatchScorer(active_dir=Path("artifacts/active"))
    rng = np.random.default_rng(123)

    for step in range(5):
        t0 = time.perf_counter()
        moment_x = get_current_moment_batch(n_items=400, n_features=6, rng=rng)
        scores = scorer.score_moment(moment_x)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        print(
            f"Step {step} | run_id={scorer.run_id} | rows={len(scores)} | "
            f"mean_score={scores.mean():.4f} | latency={elapsed_ms:.2f} ms"
        )
        time.sleep(1.0)


if __name__ == "__main__":
    main()