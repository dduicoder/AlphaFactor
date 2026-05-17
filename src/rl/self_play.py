from __future__ import annotations

import random
from dataclasses import dataclass

import chess
from torch.utils.data import Dataset

from src.data.chess_graph import board_to_factor_graph
from src.data.factor_graph_batch import FactorGraphBatch
from src.rl.chess_mcts import BatchedChessMCTS, BatchedPolicyValue, ChessMCTS, PolicyValue, material_balance_for_white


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


def generate_batched_self_play_examples(
    evaluator: BatchedPolicyValue,
    num_games: int = 32,
    num_simulations: int = 128,
    max_plies: int = 512,
    graph_temperature: float = 1.0,
    move_temperature_plies: int = 12,
    seed: int = 42,
    c_puct: float = 1.5,
    material_adjudication_scale: float = 20.0,
    progress_every: int = 0,
    mcts_leaf_batch_size: int = 4,
) -> list[ChessSelfPlayExample]:
    """Generate self-play games with batched MCTS GPU inference.

    All unfinished games at the same ply are searched together.  For each MCTS
    simulation, the search selects one leaf per active game and asks the
    evaluator to score those leaves in one batch.  This mirrors the serial
    ``generate_self_play_examples`` output format, but its forward-pass count is
    roughly ``plies * (num_simulations + 1)`` per batch rather than
    ``games * plies * (num_simulations + 1)``.
    """

    if num_games <= 0:
        return []

    rng = random.Random(seed)
    boards = [chess.Board() for _ in range(num_games)]
    pending: list[list[tuple[str, dict[str, float], chess.Color]]] = [[] for _ in range(num_games)]
    completed = [False] * num_games
    mcts = BatchedChessMCTS(
        evaluator,
        num_simulations=num_simulations,
        c_puct=c_puct,
        leaf_batch_size=mcts_leaf_batch_size,
        root_noise_fraction=0.25,
        rng=rng,
    )

    for ply in range(max_plies):
        active_indices = [idx for idx, board in enumerate(boards) if not completed[idx] and not board.is_game_over(claim_draw=True)]
        if not active_indices:
            break

        mcts.reset()
        active_boards = [boards[idx] for idx in active_indices]
        temperature = graph_temperature if ply < move_temperature_plies else 0.0

        # Many parallel games share the exact same opening position.  Evaluate
        # each distinct FEN once and reuse the returned policy for duplicate
        # roots; stochastic move sampling still diversifies the games while
        # avoiding repeated graph construction and identical GPU work.
        unique_boards: list[chess.Board] = []
        unique_ids: list[int] = []
        fen_to_unique: dict[str, int] = {}
        for board in active_boards:
            fen = board.fen()
            if fen not in fen_to_unique:
                fen_to_unique[fen] = len(unique_boards)
                unique_boards.append(board)
            unique_ids.append(fen_to_unique[fen])
        unique_policies = mcts.policy_many(unique_boards, temperature=temperature, add_noise=True)
        policies = [unique_policies[unique_id] for unique_id in unique_ids]

        for game_idx, board, policy in zip(active_indices, active_boards, policies):
            if not policy:
                completed[game_idx] = True
                continue
            pending[game_idx].append((board.fen(), {move.uci(): prob for move, prob in policy.items()}, board.turn))
            move = choose_from_policy(policy, rng) if ply < move_temperature_plies else max(policy, key=policy.get)
            board.push(move)
            if board.is_game_over(claim_draw=True):
                completed[game_idx] = True

        if progress_every > 0 and (ply == 0 or (ply + 1) % progress_every == 0):
            active_after = sum(1 for idx, board in enumerate(boards) if not completed[idx] and not board.is_game_over(claim_draw=True))
            total_examples = sum(len(game) for game in pending)
            print(
                f"batched_self_play ply={ply + 1}/{max_plies} active={active_after}/{num_games} examples={total_examples}",
                flush=True,
            )

    examples: list[ChessSelfPlayExample] = []
    for board, game_pending in zip(boards, pending):
        white_value = result_for_white(board, material_adjudication_scale=material_adjudication_scale)
        for fen, policy, turn in game_pending:
            value = white_value if turn == chess.WHITE else -white_value
            examples.append(ChessSelfPlayExample(fen=fen, policy=policy, value=value))
    return examples
