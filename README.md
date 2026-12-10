# Neural-Network-Realtime-Model-Options
This is the project for developing a neural network that is trained on the options chain data, evaluate data for defined outcomes, provide response information determining how the historical data related to this moments' current values. Display output for end user or provide REST API like responses to be used in trade management.


Project Structure

realtime_model_system/
├── .env.example
├── pyproject.toml
├── configs/
│   ├── realtime.yaml
│   └── train_eod.yaml
├── data/
│   ├── live_stream/          # Append-only real-time / intraday records (partitioned by date)
│   ├── curated/              # Validated, leakage-checked datasets ready for training
│   └── archive/              # Older raw logs moved after ingestion/compaction
├── artifacts/
│   ├── checkpoints/
│   │   ├── run_20261208_01/
│   │   │   ├── model.pt
│   │   │   ├── scaler_stats.npz
│   │   │   ├── metrics.json
│   │   │   └── config.json
│   │   └── run_20261208_02/
│   └── active/               # Promoted checkpoint used by real-time scorer (or active.json pointer)
│       ├── model.pt
│       ├── scaler_stats.npz
│       └── manifest.json
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data/
│   │   ├── ingest.py
│   │   ├── dataset.py
│   │   └── scaler.py
│   ├── models/
│   │   └── net.py
│   ├── inference/
│   │   └── scorer.py         # Real-time scorer + hot-reload watcher
│   ├── training/
│   │   ├── train_eod.py      # End-of-day training & validation entry point
│   │   └── promote.py        # Gate check + atomic promotion to active/
│   └── jobs/
│       ├── run_realtime.py   # CLI/service entry point for live evaluation
│       └── run_eod.py        # CLI/scheduler entry point for end-of-day training
└── tests/
    ├── test_data.py
    └── test_promotion.py



Intended CLI prompt to train a model on a dataset, whether it's adhoc or EOD training
`python -m src.train --data-path path/to/your_data.csv --target-column label --epochs 30 --batch-size 128`


CLI Entry Points (`src/jobs/run_eod.py`, `src/jobs/run_realtime.py`)

How to run it:

1. Train at end of day (creates checkpoint + promotes to artifacts/active):
`python -m src.jobs.run_eod --data-path data/curated/eod_dataset.csv --target-column target --epochs 25`

2. Score hundreds of rows per moment in real time:
`python -m src.jobs.run_realtime`