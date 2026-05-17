from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import chess
import chess.engine

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.chess_elo import FGNNAgent, material_balance_for_white, play_game
from src.training.train_synthetic import resolve_device


OPENINGS = [
    [],
    ["e2e4", "e7e5"],
    ["d2d4", "d7d5"],
    ["c2c4", "e7e5"],
    ["g1f3", "d7d5"],
    ["e2e4", "c7c5"],
    ["e2e4", "e7e6"],
    ["d2d4", "g8f6"],
    ["c2c4", "g8f6"],
    ["e2e4", "c7c6"],
]


class StockfishAgent:
    def __init__(self, engine: chess.engine.SimpleEngine, depth: int):
        self.engine = engine
        self.depth = depth
        self.name = f"stockfish_d{depth}"

    def move(self, board: chess.Board) -> chess.Move:
        return self.engine.play(board, chess.engine.Limit(depth=self.depth)).move


def play_from_board(
    board: chess.Board,
    white,
    black,
    max_plies: int,
    material_adjudication_threshold: float,
) -> tuple[float, list[str]]:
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


def opening_board(opening: list[str]) -> chess.Board:
    board = chess.Board()
    for uci in opening:
        board.push(chess.Move.from_uci(uci))
    return board


def add_result(wdl: list[int], score: float) -> None:
    if score > 0:
        wdl[0] += 1
    elif score < 0:
        wdl[2] += 1
    else:
        wdl[1] += 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Pit guarded FGNN against Stockfish depths on a small fixed opening suite.")
    parser.add_argument("--checkpoint", default="checkpoints/stockfish2/best_stockfish2.pt")
    parser.add_argument("--engine", default="/usr/games/stockfish")
    parser.add_argument("--depths", type=int, nargs="+", default=[1, 2, 4, 6])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-plies", type=int, default=160)
    parser.add_argument("--material-adjudication-threshold", type=float, default=1.0)
    parser.add_argument("--tactical-guard-threshold", type=float, default=4.0)
    parser.add_argument("--output", default="outputs/stockfish2/stockfish_hard_baselines.json")
    args = parser.parse_args()

    device = resolve_device(args.device)
    fgnn = FGNNAgent(args.checkpoint, device, "fgnn", args.tactical_guard_threshold)
    report: dict[str, object] = {
        "checkpoint": args.checkpoint,
        "engine": args.engine,
        "openings": OPENINGS,
        "max_plies": args.max_plies,
        "material_adjudication_threshold": args.material_adjudication_threshold,
        "note": "Hard-baseline sanity check against Stockfish, not AlphaGATEAU official ranking. Results are W/D/L for guarded FGNN.",
        "results": {},
        "games": [],
    }

    with chess.engine.SimpleEngine.popen_uci(args.engine) as engine:
        for depth in args.depths:
            stockfish = StockfishAgent(engine, depth)
            wdl = [0, 0, 0]
            for opening_idx, opening in enumerate(OPENINGS):
                for fgnn_white in [True, False]:
                    board = opening_board(opening)
                    white, black = (fgnn, stockfish) if fgnn_white else (stockfish, fgnn)
                    white_score, moves = play_from_board(
                        board,
                        white,
                        black,
                        max_plies=args.max_plies,
                        material_adjudication_threshold=args.material_adjudication_threshold,
                    )
                    fgnn_score = white_score if fgnn_white else -white_score
                    add_result(wdl, fgnn_score)
                    report["games"].append(
                        {
                            "opponent": stockfish.name,
                            "opening_idx": opening_idx,
                            "opening": opening,
                            "fgnn_white": fgnn_white,
                            "fgnn_score": fgnn_score,
                            "moves": moves,
                        }
                    )
            report["results"][stockfish.name] = wdl

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"results": report["results"], "output": str(output)}, indent=2))


if __name__ == "__main__":
    main()
