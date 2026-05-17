#!/usr/bin/env bash
set -euo pipefail
python -m src.training.train_synthetic --config configs/synthetic.yaml
