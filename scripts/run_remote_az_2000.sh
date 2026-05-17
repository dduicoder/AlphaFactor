#!/usr/bin/env bash
set -euo pipefail
cd <remote-project-dir>
source .venv/bin/activate
mkdir -p outputs/az logs checkpoints/az
python -m src.training.train_chess_az \
  --base-checkpoint checkpoints/best_chess_fgnn_path_large.pt \
  --output-dir outputs/az \
  --checkpoint-dir checkpoints/az \
  --replay-path outputs/az/replay.jsonl \
  --device cuda \
  --graph-structure tactical \
  --iterations "${AZ_ITERATIONS:-100}" \
  --target-elo "${AZ_TARGET_ELO:-2000}" \
  --num-games-per-iteration "${AZ_GAMES:-16}" \
  --num-simulations "${AZ_SIMS:-24}" \
  --max-plies "${AZ_MAX_PLIES:-120}" \
  --epochs-per-iteration "${AZ_EPOCHS:-2}" \
  --batch-size "${AZ_BATCH:-16}" \
  --replay-size "${AZ_REPLAY:-8192}" \
  --eval-every "${AZ_EVAL_EVERY:-1}" \
  --eval-games-per-pair "${AZ_EVAL_GAMES:-8}" \
  --eval-max-plies "${AZ_EVAL_PLIES:-120}" \
  --material-adjudication-scale "${AZ_MATERIAL_SCALE:-12}" \
  --num-threads 1
