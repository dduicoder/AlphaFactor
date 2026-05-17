# FGNN MCTS/self-play attempt toward AlphaGATEAU

Date: 2026-05-12

## What was implemented

This pass added the missing search/improvement path that the earlier FGNN sweep lacked:

- `src/rl/chess_mcts.py`: PUCT chess MCTS over `python-chess` legal moves.
  - Supports checkpoint-backed `ModelPolicyValue` using the local FGNN/AlphaGATEAU checkpoint format.
  - Includes `HeuristicPolicyValue` for fast tests and checkpoint-free smoke runs.
- `src/rl/self_play.py`: AlphaZero-style self-play examples `(fen, MCTS visit policy, final value)`.
- `src/training/train_chess_mcts.py`: fine-tunes a checkpoint on soft MCTS policy targets plus value targets.
- `src/data/chess_graph.py` and `src/data/factor_graph_batch.py`: carry variable-length soft policy targets aligned to legal-move factors.
- `src/models/chess_fgnn.py`: `chess_policy_value_loss` now accepts either hard expert moves or MCTS soft visit distributions.
- `src/evaluation/chess_elo.py`: optional `--mcts-simulations` inference agent to evaluate MCTS-guided play.
- `tests/test_chess_mcts.py`: includes policy normalization, soft-target loss, self-play dataset, and forced-mate backup sign regression.

## Official AlphaGATEAU reproducibility evidence

The official AlphaGATEAU repository contains runnable training/ranking code and saved checkpoints, not just paper text. The relevant official checkpoint we inspected is:

- `models/chess_2024-08-20:00h13/000499.ckpt`

The official checkpoint metadata reports:

- 5 GNN layers, hidden size 128, 719,245 parameters.
- `num_simulations: 128`, `selfplay_batch_size: 256`, `training_batch_size: 256`.
- `n_iter: 500`, checkpoint iteration 499.
- `frames: 65,536,000`.
- Official ranking entry `chess_2024-08-20:00h13/499`: Elo `2104` with std `21.2265` (about `±42` at two sigma).

So the paper's 2000+ Elo is not from a small supervised run. It is from a large self-play/MCTS training run with an official checkpoint available in the repo. I did not find separate published training tensors/datasets; the reproducibility path is the code + checkpoints + self-play training/ranking scripts.

## Remote GPU verification

Remote host: `ubuntu@<gpu-host>`, venv in `<remote-project-dir>/.venv`.

Fresh tests after implementation and verifier-requested mate/sign regression:

```bash
python -m pytest -q
# 19 passed in 3.78s
```

MCTS fine-tune smoke:

```bash
python -m src.training.train_chess_mcts \
  --base-checkpoint checkpoints/best_chess_fgnn_path_large.pt \
  --output-checkpoint checkpoints/best_chess_fgnn_mcts_smoke.pt \
  --examples-output outputs/mcts/self_play_smoke.jsonl \
  --device cuda --num-games 2 --num-simulations 4 \
  --max-plies 20 --epochs 1 --batch-size 4
```

Evidence before material adjudication: `37` self-play examples, best validation loss `0.16094`. After adding material adjudication for truncated self-play games, the same smoke produced best validation loss `0.16662` with non-zero value loss, proving value targets are no longer all draws.

Larger smoke:

```bash
python -m src.training.train_chess_mcts \
  --base-checkpoint checkpoints/best_chess_fgnn_path_large.pt \
  --output-checkpoint checkpoints/best_chess_fgnn_mcts_g4s8.pt \
  --examples-output outputs/mcts/self_play_g4s8.jsonl \
  --device cuda --num-games 4 --num-simulations 8 \
  --max-plies 80 --epochs 2 --batch-size 8
```

Evidence: `120` self-play examples, best validation loss `0.21932`.

## Elo results in the local AlphaGATEAU-style evaluator

These are small baseline-pool relative Elo scores with average fixed at 1000. They are not FIDE Elo and are not directly comparable to the official 2104 number.

| model / setting | games per pair | local relative Elo | evidence file |
|---|---:|---:|---|
| FGNN `path_large` (previous best, 30 gpp) | 30 | 1179 | `outputs/sweeps/elo_path_large.json` |
| Local PyTorch AlphaGATEAU large (previous best baseline, 30 gpp) | 30 | 1148 | `outputs/alphagateau/elo_alphagateau_large.json` |
| FGNN `path_large` retest | 10 | 1132 | `outputs/mcts/elo_fgnn_path_large_gpp10.json` |
| FGNN MCTS fine-tuned, 2 games x 4 sims | 8 | 1123 | `outputs/mcts/elo_fgnn_mcts_smoke.json` |
| FGNN MCTS fine-tuned, 4 games x 8 sims | 10 | 1132 | `outputs/mcts/elo_fgnn_mcts_g4s8.json` |
| FGNN `path_large` with MCTS inference, 8 sims/move | 6 | 1111 | `outputs/mcts/elo_fgnn_path_large_mcts8.json` |
| Official AlphaGATEAU checkpoint/ranking | official ranking | 2104 | `AlphaGateau/models/chess_2024-08-20:00h13/000499.ckpt`, `rankings.json` |

## Did this beat AlphaGATEAU?

- It **does beat our local PyTorch AlphaGATEAU baseline** from the same heuristic/small-pool harness: best FGNN `path_large` was `1179` vs local AlphaGATEAU large `1148`.
- It **does not beat official AlphaGATEAU**. The official model is `2104`, and the MCTS/self-play smoke runs here are around `1111-1132` in the local baseline pool.
- The newly added MCTS path is functional and tested, but the tiny self-play budgets used here did not improve over the previous best supervised FGNN checkpoint.

## Why we cannot honestly get 2000+ in this pass

The official AlphaGATEAU improvement from around baseline strength to 2000+ comes from a full AlphaZero loop: many self-play games, MCTS policy improvement at 128 simulations/move, 500 training iterations, and 65.5M frames. Our strongest new run used only 4 self-play games, 8 simulations/move, and 120 training positions. That is a pipeline validation, not a comparable training scale.

The concrete blocker is compute/training scale, not missing syntax/code now. To make a fair attempt at official AlphaGATEAU strength, the next run should scale toward:

1. persistent self-play replay buffer/window,
2. batched MCTS inference instead of one graph eval per simulation,
3. hundreds/thousands of self-play games,
4. evaluation against the official checkpoint or official `ranking.py`, and
5. repeated checkpoint promotion only when Elo improves.
