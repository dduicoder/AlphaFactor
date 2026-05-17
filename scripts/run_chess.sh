#!/usr/bin/env bash
set -euo pipefail
python -m src.training.train_chess --config configs/chess.yaml
