#!/usr/bin/env bash
set -euo pipefail
mkdir -p outputs/fgnn_paper_repro checkpoints/fgnn_paper_repro artifacts/fgnn_paper_repro
python -m src.training.train_chess_az_paper \
  --base-checkpoint "${BASE_CHECKPOINT:-checkpoints/stockfish2/best_stockfish2.pt}" \
  --run-name "${RUN_NAME:-fgnn_paper_repro}" \
  --output-dir outputs/fgnn_paper_repro \
  --checkpoint-dir checkpoints/fgnn_paper_repro \
  --replay-path outputs/fgnn_paper_repro/replay.jsonl \
  --ranking-path outputs/fgnn_paper_repro/rankings.json \
  --device "${DEVICE:-auto}" \
  --graph-structure "${GRAPH_STRUCTURE:-tactical_motifs}" \
  --iterations "${ITERATIONS:-500}" \
  --checkpoint-every "${CHECKPOINT_EVERY:-2}" \
  --num-games-per-iteration "${SELFPLAY_GAMES:-256}" \
  --self-play-batch-size "${SELFPLAY_BATCH_SIZE:-32}" \
  --num-simulations "${SELFPLAY_SIMS:-128}" \
  --mcts-leaf-batch-size "${MCTS_LEAF_BATCH_SIZE:-4}" \
  --self-play-max-plies "${SELFPLAY_MAX_PLIES:-512}" \
  --epochs-per-iteration "${EPOCHS_PER_ITERATION:-1}" \
  --batch-size "${BATCH_SIZE:-128}" \
  --replay-size "${REPLAY_SIZE:-1000000}" \
  --rank-matches "${RANK_MATCHES:-5}" \
  --rank-games "${RANK_GAMES:-64}" \
  --rank-simulations "${RANK_SIMS:-128}" \
  --rank-max-plies "${RANK_MAX_PLIES:-256}" \
  --num-threads "${NUM_THREADS:-8}"
python scripts/plot_fgnn_paper_curve.py \
  --ranking outputs/fgnn_paper_repro/rankings.json \
  --run-name "${RUN_NAME:-fgnn_paper_repro}" \
  --output-dir artifacts/fgnn_paper_repro
