# Chess FGNN: Factor-Graph Neural Chess Bot

Clean research repository for a chess policy/value model that combines AlphaGATEAU-style legal-move graphs with Factor Graph Neural Network message passing.

## What is included

- `src/` — model, data encoding, training, MCTS/self-play, and evaluation code.
- `tests/` — regression tests for graph construction, batching, MCTS, Elo, and training steps.
- `configs/` — smoke and larger experiment configs.
- `scripts/` — sweep/evaluation/plotting helpers.
- `report/` — arXiv-style report source and compiled PDF.
- `papers/` — citation notes for the reference AlphaGATEAU and FGNN papers; PDFs are local-only and ignored.
- `artifacts/` — small presentation/evidence artifacts only; no checkpoints or run logs.

## What is intentionally excluded

Generated or machine-local material is not tracked: `.omx/`, `outputs/`, `checkpoints/`, caches, old slides, submission templates, screenshots, temporary logs, and remote-machine credentials.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For Linux/CUDA machines, `requirements.txt` currently pins PyTorch CUDA 12.4 wheels. GitHub Actions installs a portable CPU PyTorch wheel explicitly in `.github/workflows/tests.yml`.

## Verify

```bash
pytest -q
python -m compileall -q src tests scripts
```

## Quick chess smoke run

```bash
python -m src.training.train_chess --config configs/chess_smoke.yaml
python -m src.evaluation.chess_elo \
  --checkpoint checkpoints/best_chess_fgnn_smoke.pt \
  --games-per-pair 4 \
  --output outputs/chess_elo_smoke.json
```

## Paper-style self-play reproduction

The AlphaGATEAU-style FGNN runner is:

```bash
python -m src.training.train_chess_az_paper \
  --base-checkpoint checkpoints/stockfish2/best_stockfish2.pt \
  --run-name fgnn_paper_repro \
  --output-dir outputs/fgnn_paper_repro \
  --checkpoint-dir checkpoints/fgnn_paper_repro \
  --ranking-path outputs/fgnn_paper_repro/rankings.json \
  --graph-structure tactical_motifs \
  --iterations 500 \
  --num-games-per-iteration 256 \
  --self-play-batch-size 128 \
  --num-simulations 128 \
  --mcts-leaf-batch-size 4 \
  --rank-matches 5 \
  --rank-games 64 \
  --rank-simulations 128
```

This produces AlphaGATEAU-style checkpoint-tournament Elo in `outputs/fgnn_paper_repro/rankings.json`. Plot with:

```bash
python scripts/plot_fgnn_paper_curve.py \
  --ranking outputs/fgnn_paper_repro/rankings.json \
  --run-name fgnn_paper_repro \
  --output-dir artifacts/fgnn_paper_repro
```


## GitHub/public-release hygiene

- No checkpoints, replay buffers, run logs, `.omx/` state, or credentials are tracked.
- Third-party PDFs are not redistributed; see `papers/README.md`.
- A GitHub Actions test workflow is included at `.github/workflows/tests.yml`.
- Choose a license deliberately before publishing; see `docs/github_release_checklist.md`.

## Important evaluation note

All Elo numbers produced by this repo are internal relative Elo values for the evaluated pool, not human/FIDE Elo. The official AlphaGATEAU value around 2104 is a checkpoint-tournament Elo measured with MCTS against nearby AlphaGATEAU checkpoints.
