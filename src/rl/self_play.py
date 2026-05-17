from __future__ import annotations

import random
from dataclasses import dataclass

import chess
from torch.utils.data import Dataset

from src.data.chess_graph import board_to_factor_graph
from src.data.factor_graph_batch import FactorGraphBatch
from src.rl.chess_mcts import ChessMCTS, PolicyValue, material_balance_for_white


@dataclass(frozen=True)
class ChessSelfPlayExample:
    fen: str
    policy: dict[str, float]
    value: float


class ChessSelfPlayDataset(Dataset):
    def __init__(self, examples: list[ChessSelfPlayExample], graph_structure: str = "basic"):
        if not examples:
            raise ValueError("ChessSelfPlayDataset requires at least one example")
        self.examples = examples
        self.graph_structure = graph_structure

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> FactorGraphBatch:
        example = self.examples[idx]
        return board_to_factor_graph(
            chess.Board(example.fen),
            value=example.value,
            graph_structure=self.graph_structure,
            policy_target=example.policy,
        )


def choose_from_policy(policy: dict[chess.Move, float], rng: random.Random) -> chess.Move:
    moves = list(policy)
    weights = [max(0.0, policy[move]) for move in moves]
    total = sum(weights)
    if total <= 0:
        return rng.choice(moves)
    threshold = rng.random() * total
    cumulative = 0.0
    for move, weight in zip(moves, weights):
        cumulative += weight
        if cumulative >= threshold:
            return move
    return moves[-1]


def result_for_white(board: chess.Board, material_adjudication_scale: float = 20.0) -> float:
    if board.is_checkmate():
        return -1.0 if board.turn == chess.WHITE else 1.0
    outcome = board.outcome(claim_draw=True)
    if outcome is not None and outcome.winner is not None:
        return 1.0 if outcome.winner == chess.WHITE else -1.0
    material = material_balance_for_white(board)
    return max(-1.0, min(1.0, material / material_adjudication_scale))


def generate_self_play_examples(
    evaluator: PolicyValue,
    num_games: int = 4,
    num_simulations: int = 16,
    max_plies: int = 120,
    graph_temperature: float = 1.0,
    move_temperature_plies: int = 12,
    seed: int = 42,
    c_puct: float = 1.5,
    material_adjudication_scale: float = 20.0,
) -> list[ChessSelfPlayExample]:
    """Generate AlphaZero-style `(position, MCTS policy, final value)` examples."""

    rng = random.Random(seed)
    examples: list[ChessSelfPlayExample] = []
    mcts = ChessMCTS(evaluator, num_simulations=num_simulations, c_puct=c_puct, root_noise_fraction=0.25, rng=rng)

    for _game_idx in range(num_games):
        board = chess.Board()
        game_pending: list[tuple[str, dict[str, float], chess.Color]] = []
        for ply in range(max_plies):
            if board.is_game_over(claim_draw=True):
                break
            mcts.reset()
            temperature = graph_temperature if ply < move_temperature_plies else 0.0
            policy = mcts.policy(board, temperature=temperature, add_noise=True)
            if not policy:
                break
            game_pending.append((board.fen(), {move.uci(): prob for move, prob in policy.items()}, board.turn))
            move = choose_from_policy(policy, rng) if ply < move_temperature_plies else max(policy, key=policy.get)
            board.push(move)
        white_value = result_for_white(board, material_adjudication_scale=material_adjudication_scale)
        for fen, policy, turn in game_pending:
            value = white_value if turn == chess.WHITE else -white_value
            examples.append(ChessSelfPlayExample(fen=fen, policy=policy, value=value))

    return examples
