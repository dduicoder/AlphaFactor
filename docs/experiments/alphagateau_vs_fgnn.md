# AlphaGATEAU baseline vs FGNN comparison

## Did we look deeply at FGNN?

Yes. The key FGNN paper point is not merely "use a factor graph"; it is to use an explicit factor graph whose factorization makes higher-order reasoning efficient. The paper derives FGNN from low-rank loopy belief propagation: a factor over many variables is not represented by an exponential full tensor. Instead, messages are transformed and aggregated through Variable-to-Factor and Factor-to-Variable modules, with factor parameters/features optionally tied or conditioned by factor type. The efficient structure is therefore the modeling decision: choose factor nodes and incidences that expose the right higher-order constraints while keeping message passing linear in factor arity.

For chess this means a useful FGNN should not be only a square-to-move edge model. It should add explicit tactical factors such as move path, king context, capture value, attack/pin/defense relations, and eventually search/self-play factors. In this pass we implemented the first concrete set: source/destination, king context, slider path, capture/context, and path+context structures.

## AlphaGATEAU understanding and implementation

AlphaGATEAU represents chess positions as graphs where squares are nodes and legal AlphaZero-style moves are directed edge objects. GATEAU updates edge features from sender node, edge state, and receiver node, uses updated edge features to compute attention over receiver neighborhoods, then feeds edge features to the policy head and pooled node features to the value head.

We implemented a concrete PyTorch AlphaGATEAU baseline in `src/models/alphagateau_chess.py`:

- `AlphaGateauChess`: square-node projection, move-edge projection, stacked sparse `GateauLayer`s, edge policy head, node attention-pooled value head.
- `GateauLayer`: updates each move edge from source square, previous edge state, and destination square; uses edge attention for destination-square aggregation; optionally mixes edge state into node messages.
- `src/training/train_chess.py` now supports `model.architecture: alphagateau`.
- `src/chess_bot.py` can load either `fgnn` or `alphagateau` checkpoints.

This is a local architecture reproduction for fair comparison in our PyTorch harness. It is not a full reproduction of the paper's self-play + MCTS training pipeline.

## Upstream AlphaGATEAU reproducibility check

The upstream repo includes `train.py`, `ranking.py`, `match.py`, `mcts.py`, and `elo.py`. Its README says `python train.py` starts full training and `python ranking.py <model>` estimates Elo. However:

- The paper's reported score comes from AlphaZero-style self-play/MCTS over hundreds of iterations and multi-day training.
- The old `requirements.txt` pins JAX/JAXLIB CUDA 12.2-era packages plus a PGX git commit.
- `pixi.toml` is newer, but the README says this environment is experimental and may be incompatible with older trained models.

So full upstream reproduction is possible in principle but not a quick or robust in-session check. We therefore implemented the baseline architecture locally and compared it under the same evaluator as FGNN.

## Same-harness results

All local Elo numbers below are relative to the small baseline pool with average fixed at 1000, using our AlphaGATEAU-style W/D/L regression. They are not human/FIDE Elo and are not directly comparable to the paper's 2105±42.

| model | dataset/budget | local Elo | test policy acc | vs heuristic | vs random | vs first_legal |
|---|---|---:|---:|---|---|---|
| AlphaGATEAU baseline | 512 heuristic positions, 5 epochs | 1161 | 0.921875 | 10/0/10 | 20/0/0 | 10/0/10 |
| AlphaGATEAU baseline large | 4096 positions, early-stopped at 9/10 epochs | 1148 | 0.930288 | 15/0/15 | 29/1/0 | 15/0/15 |
| FGNN `path_large` | 4096 positions, 10 epochs | 1179 | 0.919071 | 15/0/15 | 30/0/0 | 15/0/15 |
| FGNN `path_context_large` | 4096 positions, 10 epochs | 1148 | 0.942308 | 15/0/15 | 29/1/0 | 15/0/15 |

## Answer to the core question

Under this local supervised heuristic benchmark, the best FGNN variant (`path_large`, Elo 1179) slightly beats our local PyTorch AlphaGATEAU baseline (`alphagateau_large`, Elo 1148) and the smaller AlphaGATEAU baseline (Elo 1161). That is a local architecture/training-harness result only.

It does **not** make FGNN greater than the published AlphaGATEAU system. The published AlphaGATEAU score (`~2105 ± 42`) depends on self-play, MCTS, and much larger training. Our current best local FGNN remains far below that published result.

## Concrete next implementation step to actually compete

The next required step is not another static heuristic sweep. It is to implement a search/improvement loop:

1. Add FGNN-guided MCTS using policy priors and value estimates from `ChessFGNN`.
2. Generate self-play games with the MCTS-improved policy.
3. Train on `(position, improved policy, game result)` targets rather than heuristic one-ply labels.
4. Evaluate checkpoints against the local AlphaGATEAU baseline and, if feasible, upstream AlphaGATEAU checkpoints or a reproduced AlphaGATEAU run.

Until this exists, claims of beating AlphaGATEAU's paper score would be unsupported.
