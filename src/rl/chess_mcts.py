from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Protocol

import chess
import torch

from src.chess_bot import load_model
from src.data.chess_graph import HeuristicChessDataset, board_to_factor_graph
from src.data.factor_graph_batch import collate_factor_graphs


class PolicyValue(Protocol):
    """Evaluator returning value from side-to-move perspective and legal priors."""

    def evaluate(self, board: chess.Board) -> tuple[float, dict[chess.Move, float]]: ...


class BatchedPolicyValue(Protocol):
    """Evaluator that scores many boards in one accelerator forward pass."""

    def evaluate_many(self, boards: list[chess.Board]) -> list[tuple[float, dict[chess.Move, float]]]: ...


@dataclass
class HeuristicPolicyValue:
    """Fast deterministic evaluator used for MCTS tests and checkpoint-free smoke runs."""

    temperature: float = 1.0

    def evaluate(self, board: chess.Board) -> tuple[float, dict[chess.Move, float]]:
        legal = list(board.legal_moves)
        if not legal:
            return terminal_value(board), {}
        scores = torch.tensor([HeuristicChessDataset._score_move(board, move) for move in legal], dtype=torch.float)
        probs = torch.softmax(scores / max(self.temperature, 1e-6), dim=0).tolist()
        material = material_balance_for_white(board)
        stm_value = material if board.turn == chess.WHITE else -material
        value = max(-1.0, min(1.0, stm_value / 20.0))
        return value, dict(zip(legal, probs))

    def evaluate_many(self, boards: list[chess.Board]) -> list[tuple[float, dict[chess.Move, float]]]:
        return [self.evaluate(board) for board in boards]


class BatchedModelPolicyValue:
    """Checkpoint policy/value wrapper with true batched GPU inference.

    The old self-play path evaluated one leaf position per PyTorch forward,
    which starved the GPU because graph construction and python-chess dominated
    wall time.  This wrapper keeps one loaded model and exposes
    :meth:`evaluate_many`, collating all non-terminal leaf graphs into a single
    ``FactorGraphBatch`` before one accelerator forward pass.
    """

    def __init__(self, checkpoint: str, device: torch.device | str = "cpu", policy_temperature: float = 1.0):
        self.device = torch.device(device)
        self.model = load_model(checkpoint, self.device)
        self.policy_temperature = policy_temperature

    @torch.no_grad()
    def evaluate_many(self, boards: list[chess.Board]) -> list[tuple[float, dict[chess.Move, float]]]:
        if not boards:
            return []

        results: list[tuple[float, dict[chess.Move, float]] | None] = [None] * len(boards)
        graph_items: list[tuple[int, chess.Board]] = []
        graphs = []
        graph_structure = getattr(self.model, "graph_structure", "basic")
        for idx, board in enumerate(boards):
            if board.is_game_over(claim_draw=True):
                results[idx] = (terminal_value(board), {})
                continue
            graph_items.append((idx, board))
            graphs.append(board_to_factor_graph(board, graph_structure=graph_structure))

        if graphs:
            batch = collate_factor_graphs(graphs).to(self.device) if len(graphs) > 1 else graphs[0].to(self.device)
            out = self.model(batch)
            flat_logits = out["policy_logits"].detach()
            values = out["value"].detach().cpu().reshape(-1).tolist()

            if batch.metadata is not None and "num_factors_per_graph" in batch.metadata:
                factor_counts = [int(n) for n in batch.metadata["num_factors_per_graph"]]
                legal_lists = batch.metadata.get("legal_uci", [])
            else:
                factor_counts = [int(flat_logits.shape[0])]
                legal_lists = [[move.uci() for move in graph_items[0][1].legal_moves]]

            offset = 0
            for local_idx, ((original_idx, board), factor_count) in enumerate(zip(graph_items, factor_counts)):
                logits = flat_logits[offset : offset + factor_count]
                offset += factor_count
                if self.policy_temperature != 1.0:
                    logits = logits / max(self.policy_temperature, 1e-6)
                probs = torch.softmax(logits, dim=0).cpu().tolist()
                legal_uci = legal_lists[local_idx] if local_idx < len(legal_lists) else [m.uci() for m in board.legal_moves]
                priors = {chess.Move.from_uci(uci): float(prob) for uci, prob in zip(legal_uci, probs)}
                value = max(-1.0, min(1.0, float(values[local_idx])))
                results[original_idx] = (value, priors)

        # All slots are populated either by terminal handling or the model batch.
        return [result if result is not None else (0.0, {}) for result in results]

    def evaluate(self, board: chess.Board) -> tuple[float, dict[chess.Move, float]]:
        return self.evaluate_many([board])[0]


class ModelPolicyValue(BatchedModelPolicyValue):
    """Backward-compatible single-board checkpoint evaluator."""


def terminal_value(board: chess.Board) -> float:
    """Return terminal value from the current side-to-move perspective."""

    if board.is_checkmate():
        return -1.0
    outcome = board.outcome(claim_draw=True)
    if outcome is None or outcome.winner is None:
        return 0.0
    return 1.0 if outcome.winner == board.turn else -1.0


def material_balance_for_white(board: chess.Board) -> float:
    values = {
        chess.PAWN: 1.0,
        chess.KNIGHT: 3.0,
        chess.BISHOP: 3.2,
        chess.ROOK: 5.0,
        chess.QUEEN: 9.0,
    }
    score = 0.0
    for piece_type, value in values.items():
        score += len(board.pieces(piece_type, chess.WHITE)) * value
        score -= len(board.pieces(piece_type, chess.BLACK)) * value
    return score


@dataclass
class ChessMCTS:
    """PUCT MCTS over python-chess legal moves.

    `_search` returns value from the current side-to-move perspective. After a
    move is pushed, the child value is negated before updating the parent edge.
    """

    evaluator: PolicyValue
    num_simulations: int = 32
    c_puct: float = 1.5
    root_dirichlet_alpha: float = 0.3
    root_noise_fraction: float = 0.0
    rng: random.Random = field(default_factory=random.Random)
    children: dict[str, list[chess.Move]] = field(default_factory=dict)
    priors: dict[str, dict[chess.Move, float]] = field(default_factory=dict)
    visits: dict[str, dict[chess.Move, int]] = field(default_factory=dict)
    q_values: dict[str, dict[chess.Move, float]] = field(default_factory=dict)

    def reset(self) -> None:
        self.children.clear()
        self.priors.clear()
        self.visits.clear()
        self.q_values.clear()

    def policy(self, board: chess.Board, temperature: float = 1.0, add_noise: bool = False) -> dict[chess.Move, float]:
        if board.is_game_over(claim_draw=True):
            return {}
        root = self._key(board)
        if root not in self.children:
            self._expand(board)
        if add_noise:
            self._add_root_noise(root)
        for _ in range(self.num_simulations):
            self._search(board)
        counts = self.visits[root]
        legal = self.children[root]
        if temperature <= 1e-6:
            best = max(legal, key=lambda move: counts.get(move, 0))
            return {move: 1.0 if move == best else 0.0 for move in legal}
        powered = [counts.get(move, 0) ** (1.0 / temperature) for move in legal]
        total = sum(powered)
        if total <= 0:
            return {move: 1.0 / len(legal) for move in legal}
        return {move: weight / total for move, weight in zip(legal, powered)}

    def select_move(self, board: chess.Board, temperature: float = 0.0) -> chess.Move:
        policy = self.policy(board, temperature=temperature)
        if not policy:
            raise ValueError("cannot select an MCTS move from a terminal position")
        return max(policy, key=policy.get)

    def _search(self, board: chess.Board) -> float:
        if board.is_game_over(claim_draw=True):
            return terminal_value(board)
        key = self._key(board)
        if key not in self.children:
            return self._expand(board)

        move = self._select_child(key)
        board.push(move)
        child_value = self._search(board)
        board.pop()

        value = -child_value
        n = self.visits[key][move]
        q = self.q_values[key][move]
        self.visits[key][move] = n + 1
        self.q_values[key][move] = q + (value - q) / (n + 1)
        return value

    def _expand(self, board: chess.Board) -> float:
        key = self._key(board)
        legal = list(board.legal_moves)
        value, priors = self.evaluator.evaluate(board)
        if not legal:
            return value
        prior_values = {move: max(0.0, float(priors.get(move, 0.0))) for move in legal}
        total = sum(prior_values.values())
        if total <= 0.0:
            prior_values = {move: 1.0 / len(legal) for move in legal}
        else:
            prior_values = {move: prob / total for move, prob in prior_values.items()}
        self.children[key] = legal
        self.priors[key] = prior_values
        self.visits[key] = {move: 0 for move in legal}
        self.q_values[key] = {move: 0.0 for move in legal}
        return value

    def _select_child(self, key: str) -> chess.Move:
        legal = self.children[key]
        visits = self.visits[key]
        priors = self.priors[key]
        q_values = self.q_values[key]
        total_visits = max(1, sum(visits.values()))

        def score(move: chess.Move) -> float:
            exploration = self.c_puct * priors[move] * math.sqrt(total_visits) / (1 + visits[move])
            return q_values[move] + exploration

        return max(legal, key=score)

    def _add_root_noise(self, key: str) -> None:
        if self.root_noise_fraction <= 0.0 or key not in self.priors:
            return
        moves = self.children[key]
        gamma = [self.rng.gammavariate(self.root_dirichlet_alpha, 1.0) for _ in moves]
        total = sum(gamma)
        if total <= 0.0:
            return
        for move, noise in zip(moves, gamma):
            self.priors[key][move] = (1.0 - self.root_noise_fraction) * self.priors[key][move] + self.root_noise_fraction * (noise / total)

    @staticmethod
    def _key(board: chess.Board) -> str:
        return board.fen()

@dataclass(frozen=True)
class _LeafRequest:
    root_index: int
    board: chess.Board
    path: list[tuple[str, chess.Move]]


@dataclass
class BatchedChessMCTS:
    """PUCT MCTS that batches leaf network evaluations across positions.

    For a batch of root boards, each simulation selects one leaf per root using
    normal PUCT on CPU, then evaluates all selected leaf boards with a single
    ``BatchedPolicyValue.evaluate_many`` call.  This preserves the same search
    semantics as ``ChessMCTS`` while replacing many tiny GPU launches with one
    large inference batch per simulation step.
    """

    evaluator: BatchedPolicyValue
    num_simulations: int = 32
    c_puct: float = 1.5
    leaf_batch_size: int = 4
    root_dirichlet_alpha: float = 0.3
    root_noise_fraction: float = 0.0
    rng: random.Random = field(default_factory=random.Random)
    children: dict[str, list[chess.Move]] = field(default_factory=dict)
    priors: dict[str, dict[chess.Move, float]] = field(default_factory=dict)
    visits: dict[str, dict[chess.Move, int]] = field(default_factory=dict)
    q_values: dict[str, dict[chess.Move, float]] = field(default_factory=dict)

    def reset(self) -> None:
        self.children.clear()
        self.priors.clear()
        self.visits.clear()
        self.q_values.clear()

    def policy(self, board: chess.Board, temperature: float = 1.0, add_noise: bool = False) -> dict[chess.Move, float]:
        return self.policy_many([board], temperature=temperature, add_noise=add_noise)[0]

    def policy_many(
        self,
        boards: list[chess.Board],
        temperature: float | list[float] = 1.0,
        add_noise: bool = False,
    ) -> list[dict[chess.Move, float]]:
        if not boards:
            return []
        roots = [self._key_for(idx, board) for idx, board in enumerate(boards)]

        unexpanded = [idx for idx, board in enumerate(boards) if not board.is_game_over(claim_draw=True) and roots[idx] not in self.children]
        if unexpanded:
            evals = self.evaluator.evaluate_many([boards[idx] for idx in unexpanded])
            for idx, (value, priors) in zip(unexpanded, evals):
                self._expand_with_eval(idx, boards[idx], value, priors)

        if add_noise:
            for root in roots:
                self._add_root_noise(root)

        remaining = self.num_simulations
        wave_size = max(1, int(self.leaf_batch_size))
        while remaining > 0:
            wave = min(wave_size, remaining)
            requests: list[_LeafRequest] = []
            terminal_updates: list[tuple[list[tuple[str, chess.Move]], float]] = []
            for _ in range(wave):
                for root_index, board in enumerate(boards):
                    if board.is_game_over(claim_draw=True):
                        continue
                    leaf = self._select_leaf(root_index, board)
                    if isinstance(leaf, _LeafRequest):
                        self._add_virtual_visits(leaf.path)
                        requests.append(leaf)
                    else:
                        path, value = leaf
                        self._add_virtual_visits(path)
                        terminal_updates.append((path, value))

            for path, value in terminal_updates:
                self._remove_virtual_visits(path)
                self._backup(path, value)

            if requests:
                evals = self.evaluator.evaluate_many([request.board for request in requests])
                for request, (value, priors) in zip(requests, evals):
                    self._remove_virtual_visits(request.path)
                    self._expand_with_eval(request.root_index, request.board, value, priors)
                    self._backup(request.path, value)
            remaining -= wave

        temps = temperature if isinstance(temperature, list) else [temperature] * len(boards)
        return [self._policy_from_counts(idx, board, temp) for idx, (board, temp) in enumerate(zip(boards, temps))]

    def _select_leaf(
        self, root_index: int, root_board: chess.Board
    ) -> _LeafRequest | tuple[list[tuple[str, chess.Move]], float]:
        board = root_board.copy(stack=False)
        path: list[tuple[str, chess.Move]] = []
        while True:
            if board.is_game_over(claim_draw=True):
                return path, terminal_value(board)
            key = self._key_for(root_index, board)
            if key not in self.children:
                return _LeafRequest(root_index=root_index, board=board.copy(stack=False), path=path)
            move = self._select_child(key)
            path.append((key, move))
            board.push(move)

    def _expand_with_eval(self, root_index: int, board: chess.Board, value: float, priors: dict[chess.Move, float]) -> float:
        key = self._key_for(root_index, board)
        legal = list(board.legal_moves)
        if not legal:
            return value
        prior_values = {move: max(0.0, float(priors.get(move, 0.0))) for move in legal}
        total = sum(prior_values.values())
        if total <= 0.0:
            prior_values = {move: 1.0 / len(legal) for move in legal}
        else:
            prior_values = {move: prob / total for move, prob in prior_values.items()}
        self.children[key] = legal
        self.priors[key] = prior_values
        self.visits[key] = {move: 0 for move in legal}
        self.q_values[key] = {move: 0.0 for move in legal}
        return value

    def _add_virtual_visits(self, path: list[tuple[str, chess.Move]]) -> None:
        for key, move in path:
            if key in self.visits and move in self.visits[key]:
                self.visits[key][move] += 1

    def _remove_virtual_visits(self, path: list[tuple[str, chess.Move]]) -> None:
        for key, move in path:
            if key in self.visits and move in self.visits[key]:
                self.visits[key][move] = max(0, self.visits[key][move] - 1)

    def _backup(self, path: list[tuple[str, chess.Move]], leaf_value: float) -> float:
        value = leaf_value
        for key, move in reversed(path):
            value = -value
            n = self.visits[key][move]
            q = self.q_values[key][move]
            self.visits[key][move] = n + 1
            self.q_values[key][move] = q + (value - q) / (n + 1)
        return value

    def _policy_from_counts(self, root_index: int, board: chess.Board, temperature: float = 1.0) -> dict[chess.Move, float]:
        if board.is_game_over(claim_draw=True):
            return {}
        root = self._key_for(root_index, board)
        if root not in self.children:
            return {}
        counts = self.visits[root]
        legal = self.children[root]
        if temperature <= 1e-6:
            best = max(legal, key=lambda move: counts.get(move, 0))
            return {move: 1.0 if move == best else 0.0 for move in legal}
        powered = [counts.get(move, 0) ** (1.0 / temperature) for move in legal]
        total = sum(powered)
        if total <= 0:
            return {move: 1.0 / len(legal) for move in legal}
        return {move: weight / total for move, weight in zip(legal, powered)}

    def _select_child(self, key: str) -> chess.Move:
        legal = self.children[key]
        visits = self.visits[key]
        priors = self.priors[key]
        q_values = self.q_values[key]
        total_visits = max(1, sum(visits.values()))

        def score(move: chess.Move) -> float:
            exploration = self.c_puct * priors[move] * math.sqrt(total_visits) / (1 + visits[move])
            return q_values[move] + exploration

        return max(legal, key=score)

    def _add_root_noise(self, key: str) -> None:
        if self.root_noise_fraction <= 0.0 or key not in self.priors:
            return
        moves = self.children[key]
        gamma = [self.rng.gammavariate(self.root_dirichlet_alpha, 1.0) for _ in moves]
        total = sum(gamma)
        if total <= 0.0:
            return
        for move, noise in zip(moves, gamma):
            self.priors[key][move] = (
                (1.0 - self.root_noise_fraction) * self.priors[key][move]
                + self.root_noise_fraction * (noise / total)
            )

    @staticmethod
    def _key_for(root_index: int, board: chess.Board) -> str:
        return f"{root_index}:{board.fen()}"

    @staticmethod
    def _key(board: chess.Board) -> str:
        return board.fen()
