from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import chess
import numpy as np
import torch

from src.chess_bot import choose_move, choose_move_with_tactical_guard, load_model
from src.data.chess_graph import HeuristicChessDataset
from src.rl.chess_mcts import ChessMCTS, ModelPolicyValue
from src.training.train_synthetic import resolve_device


def match_two_hot(i1: int, i2: int, n: int) -> np.ndarray:
    """AlphaGATEAU Elo design row: +1 for player i1, -1 for i2."""

    x = np.zeros(n)
    x[i1] = 1.0
    x[i2] = -1.0
    return x


def score_from_results(results: list[int]) -> float:
    """AlphaGATEAU's smoothed score from [wins, draws, losses]."""

    return (results[0] - results[2]) / (sum(results) + 1)


def compute_elo(data: dict[str, dict[str, list[int]]], average: int = 1000) -> dict[str, int]:
    """Compute relative Elo with AlphaGATEAU's regression target.

    This mirrors `AlphaGateau/elo.py`: convert match score to an Elo
    difference with the logistic formula, then solve a weighted least-squares
    system with an average-rating constraint.
    """

    players = sorted(data)
    player_id = {player: idx for idx, player in enumerate(players)}
    matches = [
        (player1, player2)
        for player1 in players
        for player2 in data[player1]
        if player1 < player2 and sum(data[player1][player2]) > 0
    ]
    if not matches:
        return {player: average for player in players}

    x_rows = [match_two_hot(player_id[p1], player_id[p2], len(players)) for p1, p2 in matches]
    r_bar = np.array([score_from_results(data[p1][p2]) for p1, p2 in matches])
    p_bar = np.clip((r_bar + 1.0) / 2.0, 1e-6, 1.0 - 1e-6)
    y = -(400.0 / np.log(10.0)) * np.log(1.0 / p_bar - 1.0)
    weights = np.array([sum(data[p1][p2]) for p1, p2 in matches], dtype=float)

    x = np.vstack([*x_rows, np.ones(len(players))])
    y = np.concatenate([y, [average * len(players)]])
    weights = np.concatenate([weights, [1.0]])
    sqrt_w = np.sqrt(weights).reshape(-1, 1)
    coef, *_ = np.linalg.lstsq(x * sqrt_w, y * sqrt_w.reshape(-1), rcond=None)
    return {player: int(round(coef[player_id[player]])) for player in players}


class ChessAgent(Protocol):
    name: str

    def move(self, board: chess.Board) -> chess.Move: ...


@dataclass
class FirstLegalAgent:
    name: str = "first_legal"

    def move(self, board: chess.Board) -> chess.Move:
        return next(iter(board.legal_moves))


@dataclass
class RandomAgent:
    seed: int = 42
    name: str = "random"

    def __post_init__(self) -> None:
        self.rng = random.Random(self.seed)

    def move(self, board: chess.Board) -> chess.Move:
        return self.rng.choice(list(board.legal_moves))


@dataclass
class HeuristicAgent:
    name: str = "heuristic"

    def move(self, board: chess.Board) -> chess.Move:
        return max(board.legal_moves, key=lambda move: HeuristicChessDataset._score_move(board, move))


class FGNNAgent:
    def __init__(
        self,
        checkpoint: str | Path,
        device: torch.device,
        name: str = "fgnn",
        tactical_guard_threshold: float | None = None,
    ):
        self.name = name
        self.device = device
        self.model = load_model(checkpoint, device)
        self.tactical_guard_threshold = tactical_guard_threshold

    def move(self, board: chess.Board) -> chess.Move:
        if self.tactical_guard_threshold is not None:
            return choose_move_with_tactical_guard(
                self.model,
                board,
                self.device,
                guard_threshold=self.tactical_guard_threshold,
            )
        return choose_move(self.model, board, self.device)


class MCTSAgent:
    def __init__(
        self,
        checkpoint: str | Path,
        device: torch.device,
        simulations: int,
        name: str = "fgnn_mcts",
        c_puct: float = 1.5,
    ):
        self.name = name
        self.evaluator = ModelPolicyValue(str(checkpoint), device=device)
        self.simulations = simulations
        self.c_puct = c_puct

    def move(self, board: chess.Board) -> chess.Move:
        mcts = ChessMCTS(self.evaluator, num_simulations=self.simulations, c_puct=self.c_puct)
        return mcts.select_move(board, temperature=0.0)


def play_game(
    white: ChessAgent,
    black: ChessAgent,
    max_plies: int,
    material_adjudication_threshold: float,
) -> tuple[float, list[str]]:
    board = chess.Board()
    moves: list[str] = []
    for _ in range(max_plies):
        if board.is_game_over(claim_draw=True):
            break
        agent = white if board.turn == chess.WHITE else black
        move = agent.move(board)
        if move not in board.legal_moves:
            move = next(iter(board.legal_moves))
        moves.append(move.uci())
        board.push(move)

    if board.is_checkmate():
        return (-1.0 if board.turn == chess.WHITE else 1.0), moves
    outcome = board.outcome(claim_draw=True)
    if outcome is not None and outcome.winner is not None:
        return (1.0 if outcome.winner == chess.WHITE else -1.0), moves
    if material_adjudication_threshold > 0:
        material = material_balance_for_white(board)
        if abs(material) >= material_adjudication_threshold:
            return (1.0 if material > 0 else -1.0), moves
    return 0.0, moves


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


def add_result(
    results: dict[str, dict[str, list[int]]],
    player: str,
    opponent: str,
    score_for_player: float,
) -> None:
    results.setdefault(player, {}).setdefault(opponent, [0, 0, 0])
    results.setdefault(opponent, {}).setdefault(player, [0, 0, 0])
    if score_for_player > 0:
        results[player][opponent][0] += 1
        results[opponent][player][2] += 1
    elif score_for_player < 0:
        results[player][opponent][2] += 1
        results[opponent][player][0] += 1
    else:
        results[player][opponent][1] += 1
        results[opponent][player][1] += 1


def evaluate_round_robin(
    agents: list[ChessAgent],
    games_per_pair: int,
    max_plies: int,
    material_adjudication_threshold: float,
    repeat_deterministic: bool = False,
) -> dict[str, object]:
    results: dict[str, dict[str, list[int]]] = {agent.name: {} for agent in agents}
    games: list[dict[str, object]] = []

    for i, agent_a in enumerate(agents):
        for agent_b in agents[i + 1 :]:
            deterministic_pair = repeat_deterministic and not isinstance(agent_a, RandomAgent) and not isinstance(agent_b, RandomAgent)
            games_to_play = min(games_per_pair, 2) if deterministic_pair else games_per_pair
            pair_records: list[tuple[float, list[str], bool]] = []
            for game_idx in range(games_to_play):
                a_is_white = game_idx % 2 == 0
                white, black = (agent_a, agent_b) if a_is_white else (agent_b, agent_a)
                white_score, moves = play_game(
                    white,
                    black,
                    max_plies=max_plies,
                    material_adjudication_threshold=material_adjudication_threshold,
                )
                score_a = white_score if a_is_white else -white_score
                pair_records.append((score_a, moves, a_is_white))
            repeats = [1] * len(pair_records)
            if deterministic_pair and games_per_pair > games_to_play:
                repeats = [games_per_pair // games_to_play] * games_to_play
                for extra_idx in range(games_per_pair % games_to_play):
                    repeats[extra_idx] += 1
            for (score_a, moves, a_is_white), repeat_count in zip(pair_records, repeats):
                white, black = (agent_a, agent_b) if a_is_white else (agent_b, agent_a)
                for _ in range(repeat_count):
                    add_result(results, agent_a.name, agent_b.name, score_a)
                games.append(
                    {
                        "white": white.name,
                        "black": black.name,
                        "white_score": score_a if a_is_white else -score_a,
                        "moves": moves,
                        "repeat_count": repeat_count,
                    }
                )

    return {
        "results": results,
        "elo": compute_elo(results),
        "games": games,
        "games_per_pair": games_per_pair,
        "max_plies": max_plies,
        "material_adjudication_threshold": material_adjudication_threshold,
        "repeat_deterministic": repeat_deterministic,
        "note": (
            "Elo is relative to this baseline pool with average fixed at 1000; "
            "it is not human/FIDE Elo. Non-terminal games at the ply cap are "
            "adjudicated by material when the absolute material edge reaches the threshold."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/best_chess_fgnn.pt")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--games-per-pair", type=int, default=20)
    parser.add_argument("--max-plies", type=int, default=160)
    parser.add_argument("--material-adjudication-threshold", type=float, default=1.0)
    parser.add_argument("--output", default="outputs/chess_elo.json")
    parser.add_argument("--mcts-simulations", type=int, default=0)
    parser.add_argument("--include-greedy", action="store_true", help="include greedy checkpoint agent alongside MCTS")
    parser.add_argument("--repeat-deterministic", action="store_true", help="cache and repeat deterministic non-random pair results")
    parser.add_argument("--tactical-guard-threshold", type=float, default=None)
    args = parser.parse_args()

    device = resolve_device(args.device)
    model_agents: list[ChessAgent]
    if args.mcts_simulations > 0:
        model_agents = [MCTSAgent(args.checkpoint, device, args.mcts_simulations, "fgnn_mcts")]
        if args.include_greedy:
            model_agents.append(FGNNAgent(args.checkpoint, device, "fgnn"))
    else:
        model_agents = [FGNNAgent(args.checkpoint, device, "fgnn", args.tactical_guard_threshold)]
    agents: list[ChessAgent] = [
        *model_agents,
        HeuristicAgent(),
        RandomAgent(seed=7),
        FirstLegalAgent(),
    ]
    report = evaluate_round_robin(
        agents,
        args.games_per_pair,
        args.max_plies,
        material_adjudication_threshold=args.material_adjudication_threshold,
        repeat_deterministic=args.repeat_deterministic,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ["elo", "results", "note"]}, indent=2))
    print(f"elo_report={output}")


if __name__ == "__main__":
    main()
