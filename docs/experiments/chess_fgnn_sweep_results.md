# Chess FGNN sweep results

## Target comparison

AlphaGATEAU reports roughly `2105 ± 42` Elo for its 5-layer model after 500 AlphaZero-style self-play/MCTS iterations. Our current FGNN implementation is supervised/imitation trained on a heuristic-generated dataset and evaluated in a small baseline pool. Therefore the numbers below are useful for local regression but are not comparable to human/FIDE Elo or to AlphaGATEAU's full self-play result.

## Structures tried

All variants keep AlphaGATEAU's legal-move policy format and FGNN variable-to-factor/factor-to-variable layers. They differ in which square variables each legal-move factor touches:

- `basic`: source and destination squares.
- `king`: source, destination, own king, opponent king.
- `path`: source, destination, and intermediate path squares for sliders.
- `context`: source, destination, kings, and capture context.
- `path_context`: source, destination, kings, and path squares.

Move factor features were expanded with captured-piece and capture-value information. Incidence edge features encode role, relative square offset, side-to-move occupancy, and opponent attack status.

## Small sweep, 512 heuristic positions, 5 epochs

| structure | fgnn Elo | fgnn vs heuristic | fgnn vs random | fgnn vs first_legal |
|---|---:|---|---|---|
| basic | 926 | 0/0/20 | 17/2/1 | 10/0/10 |
| king | 969 | 0/0/20 | 19/1/0 | 10/0/10 |
| path | 1000 | 0/0/20 | 20/0/0 | 10/0/10 |
| context | 936 | 0/0/20 | 18/1/1 | 10/0/10 |
| path_context | 1000 | 0/0/20 | 20/0/0 | 10/0/10 |

## Larger sweep, 4096 heuristic positions, 10 epochs

| structure | fgnn Elo | fgnn vs heuristic | fgnn vs random | fgnn vs first_legal |
|---|---:|---|---|---|
| path | 1179 | 15/0/15 | 30/0/0 | 15/0/15 |
| path_context | 1148 | 15/0/15 | 29/1/0 | 15/0/15 |

Best local result: `path_large`, checkpoint `checkpoints/best_chess_fgnn_path_large.pt`, local relative Elo `1179`.

## Conclusion

The best FGNN variant improved over the initial smoke/local result and reliably beats random, but it does not beat AlphaGATEAU's reported score. The evidence suggests the bottleneck is not only graph structure: AlphaGATEAU's strength comes from AlphaZero-style self-play, MCTS evaluation, and many days of training. A fair attempt to beat AlphaGATEAU needs a comparable search/self-play pipeline, not just supervised heuristic imitation.

## Hard blocker for the requested target

Within the available single A100 session, we could not reproduce or exceed AlphaGATEAU's reported `2105 ± 42` because:

1. AlphaGATEAU's own README describes a full `python train.py` training run and ranking flow, but the paper reports multi-day self-play/MCTS training.
2. Its environment is fragile: old pinned JAX/JAXLIB/PGX/MCTX/AIM dependencies and a newer pixi environment explicitly marked as not fully tested.
3. Our current FGNN training path lacks self-play data generation and MCTS policy improvement, so it is not measuring the same capability.

Next work item: implement FGNN-guided MCTS/self-play and train on generated games before claiming direct AlphaGATEAU comparability.
