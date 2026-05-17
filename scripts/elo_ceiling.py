from __future__ import annotations

import argparse
import json

from src.evaluation.chess_elo import compute_elo


def add(data: dict[str, dict[str, list[int]]], a: str, b: str, result: list[int]) -> None:
    data[a][b] = result
    data[b][a] = [result[2], result[1], result[0]]


def main() -> None:
    parser = argparse.ArgumentParser(description="Theoretical Elo ceiling for the current small baseline pool.")
    parser.add_argument("--games-per-pair", type=int, default=10)
    args = parser.parse_args()
    n = args.games_per_pair
    players = ["fgnn", "heuristic", "first_legal", "random"]
    data = {player: {} for player in players}
    add(data, "fgnn", "heuristic", [n, 0, 0])
    add(data, "fgnn", "first_legal", [n, 0, 0])
    add(data, "fgnn", "random", [n, 0, 0])
    add(data, "heuristic", "first_legal", [n, 0, 0])
    add(data, "heuristic", "random", [n, 0, 0])
    add(data, "first_legal", "random", [n, 0, 0])
    print(json.dumps({"games_per_pair": n, "perfect_fgnn_pool_elo": compute_elo(data)}, indent=2))


if __name__ == "__main__":
    main()
