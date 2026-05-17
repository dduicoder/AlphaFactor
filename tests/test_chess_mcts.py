import chess
import torch

from src.data.chess_graph import board_to_factor_graph
from src.data.factor_graph_batch import collate_factor_graphs
from src.models.chess_fgnn import chess_policy_value_loss
from src.rl.chess_mcts import ChessMCTS, HeuristicPolicyValue
from src.rl.self_play import ChessSelfPlayDataset, generate_self_play_examples


class MateFirstEvaluator:
    def evaluate(self, board):
        legal = list(board.legal_moves)
        priors = {move: 0.0 for move in legal}
        mate = chess.Move.from_uci("f7f8")
        if mate in priors:
            priors[mate] = 1.0
        elif legal:
            priors[legal[0]] = 1.0
        return 0.0, priors


def test_mcts_policy_covers_legal_moves_and_normalizes():
    board = chess.Board()
    mcts = ChessMCTS(HeuristicPolicyValue(), num_simulations=4)
    policy = mcts.policy(board, temperature=1.0)
    assert set(policy) == set(board.legal_moves)
    assert abs(sum(policy.values()) - 1.0) < 1e-6
    assert any(prob > 0 for prob in policy.values())


def test_mcts_backs_up_forced_mate_from_parent_perspective():
    board = chess.Board("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1")
    move = chess.Move.from_uci("f7f8")
    assert move in board.legal_moves
    board.push(move)
    assert board.is_checkmate()
    board.pop()

    mcts = ChessMCTS(MateFirstEvaluator(), num_simulations=1)
    policy = mcts.policy(board, temperature=0.0)
    root = ChessMCTS._key(board)

    assert policy[move] == 1.0
    assert mcts.visits[root][move] == 1
    assert mcts.q_values[root][move] == 1.0


def test_soft_policy_targets_collate_and_loss():
    board = chess.Board()
    policy = {"e2e4": 0.7, "d2d4": 0.3}
    batch = collate_factor_graphs(
        [
            board_to_factor_graph(board, value=0.0, policy_target=policy),
            board_to_factor_graph(board, value=0.0, policy_target=policy),
        ]
    )
    logits = torch.zeros(batch.num_factors, requires_grad=True)
    out = {"policy_logits": logits, "value": torch.zeros(2, requires_grad=True)}
    loss, metrics = chess_policy_value_loss(out, batch)
    assert torch.isfinite(loss)
    assert metrics["policy_loss"] > 0
    loss.backward()
    assert logits.grad is not None


def test_self_play_examples_make_dataset_graphs():
    examples = generate_self_play_examples(HeuristicPolicyValue(), num_games=1, num_simulations=2, max_plies=3)
    assert examples
    dataset = ChessSelfPlayDataset(examples)
    graph = dataset[0]
    assert graph.metadata["policy_target"].shape == (graph.num_factors,)
    assert abs(float(graph.metadata["policy_target"].sum()) - 1.0) < 1e-6
