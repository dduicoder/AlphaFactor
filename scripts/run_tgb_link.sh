#!/usr/bin/env bash
set -euo pipefail
python -m src.training.train_tgb_link --config configs/tgb_link.yaml
