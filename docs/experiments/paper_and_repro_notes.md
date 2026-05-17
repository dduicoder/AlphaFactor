# Paper and reproducibility notes

## AlphaGATEAU

Core idea: replace AlphaZero's grid CNN blocks with graph neural blocks over a chess-position graph. Board squares are nodes; AlphaZero-style actions/legal moves are directed edge objects. GATEAU updates edge features from sender node, receiver node, and existing edge state, uses the updated edge state to compute attention weights, and mixes edge information back into node updates. AlphaGATEAU then uses residual GATEAU blocks plus a value head over pooled node embeddings and a policy head over edge/move embeddings.

Reported paper evidence from `papers/AlphaGATEAU.pdf`:
- 8x8 chess graph uses 64 square nodes and legal action-derived move edges; node features are AlphaZero-like history/state features and edge features encode legality/direction/promotion/piece capability.
- Elo estimation uses a W/D/L match matrix and weighted linear regression over Elo-difference targets, with average rating fixed to 1000.
- Reported AlphaGATEAU 5-layer result: about `2105 ± 42` after 500 iterations; simplified AlphaZero baseline reached about `667 ± 38` in the same comparison.
- Reported fine-tuning path: 5x5-to-8x8 model around `1876 ± 47` after fine-tuning.
- Training scale: self-play + MCTS; one cited run lasted about 13 days 16 hours on multi-GPU infrastructure.

Reproducibility state from `akulen/AlphaGateau`:
- The repository provides `train.py`, `ranking.py`, `match.py`, `mcts.py`, model definitions, and the exact Elo helper in `elo.py`.
- The README says `python train.py` starts full training and `python ranking.py <model>` evaluates saved models.
- Dependencies are fragile: old `requirements.txt` pins JAX/JAXLIB CUDA 12.2-era packages and a PGX git commit; `pixi.toml` is newer but explicitly says it has not been fully tested and may be incompatible with older trained models.
- On our available A100 host (CUDA driver reports 12.4), full reproduction is not a quick verification task: it requires building a separate JAX/PGX/MCTX/AIM environment and running self-play/MCTS training for many iterations.

## Factor Graph Neural Network (FGNN)

Core idea: represent higher-order relations as factor nodes in a bipartite variable-factor graph. The FGNN layer alternates Variable-to-Factor and Factor-to-Variable modules. The paper derives this from low-rank loopy belief propagation: factor messages can be approximated by learnable matrix transforms plus aggregation rather than explicit exponential-size tensors.

Relevant design implications for chess:
- Squares/pieces can be variable nodes; legal moves, attacks, pins, king-safety contexts, and move paths can be factor nodes or factor incidences.
- Typed/conditioned factors are natural: quiet move, capture, promotion, castle, check, path-square, king-context.
- Stacking FGNN layers lets information propagate from local tactical move structure to global board state.

## Current implementation direction

Our implementation currently hybridizes the papers:
- AlphaGATEAU policy format: one policy logit per legal move factor.
- FGNN bipartite update: variable-to-factor then factor-to-variable message passing.
- GATEAU-style edge features: incidence edge attributes are transformed and used as attention logits/messages.

The current score should not be compared directly to AlphaGATEAU's reported 2105 Elo because we do not yet run self-play MCTS training. The honest benchmark is local baseline-relative Elo until a comparable AlphaGATEAU reproduction or a self-play/MCTS training loop exists.
