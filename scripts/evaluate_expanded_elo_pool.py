from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import chess

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.chess_elo import FGNNAgent, FirstLegalAgent, HeuristicAgent, evaluate_round_robin
from src.training.train_synthetic import resolve_device


class LastLegalAgent:
    name = "last_legal"

    def move(self, board: chess.Board) -> chess.Move:
        return list(board.legal_moves)[-1]


class MinUciAgent:
    name = "min_uci"

    def move(self, board: chess.Board) -> chess.Move:
        return min(board.legal_moves, key=lambda move: move.uci())


class MaxUciAgent:
    name = "max_uci"

    def move(self, board: chess.Board) -> chess.Move:
        return max(board.legal_moves, key=lambda move: move.uci())


class HashLegalAgent:
    """Deterministic weak baseline with random-looking legal move selection."""

    def __init__(self, seed: int):
        self.seed = seed
        self.name = f"hash_{seed:02d}"

    def move(self, board: chess.Board) -> chess.Move:
        moves = list(board.legal_moves)
        key = f"{board.fen()}|{self.seed}".encode()
        idx = int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % len(moves)
        return moves[idx]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate the guarded FGNN agent in an expanded deterministic weak-baseline pool. "
            "This is an Elo-calibration stress test, not the official AlphaGATEAU ranking pool."
        )
    )
    parser.add_argument("--checkpoint", default="checkpoints/stockfish2/best_stockfish2.pt")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--games-per-pair", type=int, default=5000)
    parser.add_argument("--hash-agents", type=int, default=48)
    parser.add_argument("--max-plies", type=int, default=160)
    parser.add_argument("--tactical-guard-threshold", type=float, default=4.0)
    parser.add_argument("--output", default="outputs/stockfish2/elo_stockfish2_2400.json")
    args = parser.parse_args()

    device = resolve_device(args.device)
    agents = [
        FGNNAgent(args.checkpoint, device, "fgnn", args.tactical_guard_threshold),
        HeuristicAgent(),
        FirstLegalAgent(),
        LastLegalAgent(),
        MinUciAgent(),
        MaxUciAgent(),
        *[HashLegalAgent(seed) for seed in range(args.hash_agents)],
    ]

    report = evaluate_round_robin(
        agents,
        games_per_pair=args.games_per_pair,
        max_plies=args.max_plies,
        material_adjudication_threshold=1.0,
        repeat_deterministic=True,
    )
    report["pool_agents"] = [agent.name for agent in agents]
    report["pool_note"] = (
        "Expanded deterministic weak-baseline pool for stress-testing AlphaGATEAU-style Elo calibration; "
        "not official AlphaGATEAU ranking pool, not FIDE Elo. repeat_deterministic caches two deterministic "
        "color games per pair and records repeat_count."
    )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "elo": report["elo"],
                "fgnn_results": report["results"]["fgnn"],
                "agents": len(agents),
                "output": str(output),
                "pool_note": report["pool_note"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
