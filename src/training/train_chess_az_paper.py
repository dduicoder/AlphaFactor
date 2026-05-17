from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chess
import numpy as np
import torch

from src.chess_bot import load_model
from src.evaluation.chess_elo import material_balance_for_white
from src.rl.chess_mcts import BatchedChessMCTS, BatchedModelPolicyValue, ModelPolicyValue
from src.rl.self_play import generate_batched_self_play_examples, generate_self_play_examples
from src.training.train_chess_az import append_replay, load_replay, save_checkpoint, train_on_replay
from src.training.train_chess_mcts import checkpoint_config
from src.training.train_synthetic import resolve_device
from src.utils.seed import set_seed


def score_from_results(results: list[int]) -> float:
    """AlphaGATEAU-style smoothed score from [wins, draws, losses]."""

    return (results[0] - results[2]) / (sum(results) + 1)


def match_two_hot(i1: int, i2: int, n: int) -> np.ndarray:
    row = np.zeros(n, dtype=float)
    row[i1] = 1.0
    row[i2] = -1.0
    return row


def compute_elo_wls(
    results: dict[str, dict[str, list[int]]],
    average: int = 1000,
) -> tuple[dict[str, int], dict[str, float]]:
    """Compute AlphaGATEAU-like WLS Elo and a best-effort standard error.

    This mirrors the public AlphaGATEAU `elo.py` transform: match score is
    converted into a logistic Elo difference and solved with an average-rating
    constraint.  We intentionally keep this self-contained instead of depending
    on statsmodels on the remote training box.
    """

    players = sorted(results)
    if not players:
        return {}, {}
    player_id = {player: idx for idx, player in enumerate(players)}
    matches = [
        (player1, player2)
        for player1 in players
        for player2 in results[player1]
        if player1 < player2 and sum(results[player1][player2]) > 0
    ]
    if not matches:
        return {player: average for player in players}, {player: 499.5 for player in players}

    x_rows = [match_two_hot(player_id[p1], player_id[p2], len(players)) for p1, p2 in matches]
    r_bar = np.array([score_from_results(results[p1][p2]) for p1, p2 in matches], dtype=float)
    p_bar = np.clip((r_bar + 1.0) / 2.0, 1e-6, 1.0 - 1e-6)
    y = -(400.0 / np.log(10.0)) * np.log(1.0 / p_bar - 1.0)
    game_counts = np.array([sum(results[p1][p2]) for p1, p2 in matches], dtype=float)

    x = np.vstack([*x_rows, np.ones(len(players), dtype=float)])
    y = np.concatenate([y, [average * len(players)]])

    # AlphaGATEAU WLS variance for the logistic transform, plus hard average
    # constraint.  Use pseudo-inverse so early sparse graphs still produce a
    # connected, inspectable curve instead of crashing.
    var = (400.0 / np.log(10.0)) ** 2 / np.clip(game_counts * p_bar * (1.0 - p_bar), 1e-9, None)
    weights = np.concatenate([1.0 / var, [1e7]])
    sqrt_w = np.sqrt(weights).reshape(-1, 1)
    xw = x * sqrt_w
    yw = y * sqrt_w.reshape(-1)
    xtwx_inv = np.linalg.pinv(xw.T @ xw)
    beta = xtwx_inv @ xw.T @ yw

    residuals = yw - xw @ beta
    dof = max(1, x.shape[0] - len(players))
    sigma2 = float((residuals @ residuals) / dof)
    stderr = np.sqrt(np.maximum(0.0, np.diag(xtwx_inv) * sigma2))

    elo = {player: int(round(float(beta[player_id[player]]))) for player in players}
    std = {player: float(stderr[player_id[player]]) for player in players}
    return elo, std


@dataclass
class RankedCheckpoint:
    name: str
    checkpoint: str


def ensure_player(results: dict[str, dict[str, list[int]]], name: str) -> None:
    results.setdefault(name, {})


def add_match_result(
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


def load_ranking(path: Path, base_name: str, base_checkpoint: Path) -> dict[str, Any]:
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
    else:
        data = {"results": {}, "elo": {}, "std": {}, "checkpoints": {}}
    data.setdefault("results", {})
    data.setdefault("elo", {})
    data.setdefault("std", {})
    data.setdefault("checkpoints", {})
    data["checkpoints"].setdefault(base_name, str(base_checkpoint))
    ensure_player(data["results"], base_name)
    data["elo"].setdefault(base_name, 1000)
    data["std"].setdefault(base_name, 499.5)
    return data


def save_ranking(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def choose_closest_opponents(
    data: dict[str, Any],
    player: str,
    n_matches: int,
) -> list[str]:
    current = float(data.get("elo", {}).get(player, 1000))
    candidates = [name for name in data["checkpoints"] if name != player]
    candidates.sort(key=lambda name: (abs(float(data.get("elo", {}).get(name, 1000)) - current), name))
    return candidates[:n_matches]


def _ranked_board_score_for_white(board: chess.Board, material_adjudication_threshold: float) -> float:
    if board.is_checkmate():
        return -1.0 if board.turn == chess.WHITE else 1.0
    outcome = board.outcome(claim_draw=True)
    if outcome is not None and outcome.winner is not None:
        return 1.0 if outcome.winner == chess.WHITE else -1.0
    if material_adjudication_threshold > 0:
        material = material_balance_for_white(board)
        if abs(material) >= material_adjudication_threshold:
            return 1.0 if material > 0 else -1.0
    return 0.0


def _agent_is_to_move(board: chess.Board, agent_is_white: bool) -> bool:
    return (board.turn == chess.WHITE and agent_is_white) or (board.turn == chess.BLACK and not agent_is_white)


def play_ranked_match(
    player: RankedCheckpoint,
    opponent: RankedCheckpoint,
    device: torch.device,
    graph_structure: str,
    games: int,
    simulations: int,
    max_plies: int,
    material_adjudication_threshold: float,
    c_puct: float,
    log_every: int,
    mcts_leaf_batch_size: int,
) -> tuple[list[int], list[dict[str, Any]]]:
    """Play a checkpoint match with batched GPU MCTS across all games.

    The old evaluator loop instantiated single-board MCTS agents and therefore
    did one model forward per selected leaf.  Ranking can be as expensive as
    training in paper-scale runs, so this match runner batches all boards whose
    side-to-move belongs to the same checkpoint at each ply.
    """

    if games <= 0:
        return [0, 0, 0], []

    eval_player = BatchedModelPolicyValue(player.checkpoint, device=device)
    eval_opponent = BatchedModelPolicyValue(opponent.checkpoint, device=device)
    eval_player.model.graph_structure = graph_structure
    eval_opponent.model.graph_structure = graph_structure
    mcts_player = BatchedChessMCTS(
        eval_player, num_simulations=simulations, c_puct=c_puct, leaf_batch_size=mcts_leaf_batch_size
    )
    mcts_opponent = BatchedChessMCTS(
        eval_opponent, num_simulations=simulations, c_puct=c_puct, leaf_batch_size=mcts_leaf_batch_size
    )

    boards = [chess.Board() for _ in range(games)]
    player_is_white = [game_idx % 2 == 0 for game_idx in range(games)]
    move_records: list[list[str]] = [[] for _ in range(games)]

    print(
        f"ranking_match {player.name} vs {opponent.name} games={games} sims={simulations} mode=batched_gpu",
        flush=True,
    )
    for ply in range(max_plies):
        active = [idx for idx, board in enumerate(boards) if not board.is_game_over(claim_draw=True)]
        if not active:
            break
        player_indices = [idx for idx in active if _agent_is_to_move(boards[idx], player_is_white[idx])]
        opponent_indices = [idx for idx in active if idx not in set(player_indices)]

        for indices, mcts in ((player_indices, mcts_player), (opponent_indices, mcts_opponent)):
            if not indices:
                continue
            mcts.reset()
            policies = mcts.policy_many([boards[idx] for idx in indices], temperature=0.0, add_noise=False)
            for idx, policy in zip(indices, policies):
                if policy:
                    move = max(policy, key=policy.get)
                else:
                    move = next(iter(boards[idx].legal_moves))
                if move not in boards[idx].legal_moves:
                    move = next(iter(boards[idx].legal_moves))
                move_records[idx].append(move.uci())
                boards[idx].push(move)

        if log_every > 0 and (ply == 0 or (ply + 1) % log_every == 0):
            active_after = sum(1 for board in boards if not board.is_game_over(claim_draw=True))
            print(
                f"ranking_match {player.name} vs {opponent.name} ply={ply + 1}/{max_plies} active={active_after}/{games}",
                flush=True,
            )

    wdl = [0, 0, 0]
    game_records: list[dict[str, Any]] = []
    for game_idx, board in enumerate(boards):
        a_is_white = player_is_white[game_idx]
        white_score = _ranked_board_score_for_white(board, material_adjudication_threshold)
        score_a = white_score if a_is_white else -white_score
        if score_a > 0:
            wdl[0] += 1
        elif score_a < 0:
            wdl[2] += 1
        else:
            wdl[1] += 1
        game_records.append(
            {
                "white": player.name if a_is_white else opponent.name,
                "black": opponent.name if a_is_white else player.name,
                "white_score": white_score,
                "score_for_player": score_a,
                "moves": move_records[game_idx],
            }
        )
    return wdl, game_records

def rank_checkpoint(
    checkpoint_name: str,
    checkpoint_path: Path,
    ranking_path: Path,
    base_name: str,
    base_checkpoint: Path,
    device: torch.device,
    graph_structure: str,
    n_matches: int,
    n_games: int,
    n_simulations: int,
    max_plies: int,
    material_adjudication_threshold: float,
    c_puct: float,
    games_dir: Path,
    log_every: int,
    mcts_leaf_batch_size: int,
) -> dict[str, Any]:
    data = load_ranking(ranking_path, base_name=base_name, base_checkpoint=base_checkpoint)
    data["checkpoints"][checkpoint_name] = str(checkpoint_path)
    ensure_player(data["results"], checkpoint_name)
    data["elo"].setdefault(checkpoint_name, data["elo"].get(base_name, 1000))
    data["std"].setdefault(checkpoint_name, 499.5)

    opponents = choose_closest_opponents(data, checkpoint_name, n_matches=n_matches)
    match_summaries: list[dict[str, Any]] = []
    player = RankedCheckpoint(checkpoint_name, str(checkpoint_path))
    for opponent_name in opponents:
        opponent = RankedCheckpoint(opponent_name, data["checkpoints"][opponent_name])
        wdl, records = play_ranked_match(
            player,
            opponent,
            device=device,
            graph_structure=graph_structure,
            games=n_games,
            simulations=n_simulations,
            max_plies=max_plies,
            material_adjudication_threshold=material_adjudication_threshold,
            c_puct=c_puct,
            log_every=log_every,
            mcts_leaf_batch_size=mcts_leaf_batch_size,
        )
        for result in ([1.0] * wdl[0] + [0.0] * wdl[1] + [-1.0] * wdl[2]):
            add_match_result(data["results"], checkpoint_name, opponent_name, result)
        games_dir.mkdir(parents=True, exist_ok=True)
        safe_name = f"{checkpoint_name}_vs_{opponent_name}".replace("/", "_")
        (games_dir / f"{safe_name}.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
        match_summaries.append({"opponent": opponent_name, "wdl": wdl, "games": n_games})

    elo, std = compute_elo_wls(data["results"], average=1000)
    data["elo"] = elo
    data["std"] = std
    data.setdefault("ranking_history", []).append(
        {
            "checkpoint": checkpoint_name,
            "checkpoint_path": str(checkpoint_path),
            "opponents": match_summaries,
            "elo": elo.get(checkpoint_name),
            "std": std.get(checkpoint_name),
        }
    )
    save_ranking(ranking_path, data)
    return data


def should_checkpoint(iteration: int, checkpoint_every: int) -> bool:
    if checkpoint_every <= 1:
        return True
    # Match AlphaGATEAU's odd-numbered checkpoint curve: 001, 003, ..., 499.
    return iteration % checkpoint_every == 1


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Paper-scale AlphaZero-style self-play plus AlphaGATEAU-style checkpoint Elo for chess FGNN."
    )
    parser.add_argument("--base-checkpoint", default="checkpoints/stockfish2/best_stockfish2.pt")
    parser.add_argument("--run-name", default="fgnn_paper_repro")
    parser.add_argument("--output-dir", default="outputs/fgnn_paper_repro")
    parser.add_argument("--checkpoint-dir", default="checkpoints/fgnn_paper_repro")
    parser.add_argument("--replay-path", default="outputs/fgnn_paper_repro/replay.jsonl")
    parser.add_argument("--ranking-path", default="outputs/fgnn_paper_repro/rankings.json")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--graph-structure", default="tactical_motifs")
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--checkpoint-every", type=int, default=2)
    parser.add_argument("--num-games-per-iteration", type=int, default=256)
    parser.add_argument("--self-play-batch-size", type=int, default=32)
    parser.add_argument("--serial-self-play", action="store_true", help="Disable batched MCTS self-play and use the legacy one-game-at-a-time path.")
    parser.add_argument("--num-simulations", type=int, default=128)
    parser.add_argument("--mcts-leaf-batch-size", type=int, default=4)
    parser.add_argument("--self-play-max-plies", type=int, default=512)
    parser.add_argument("--move-temperature-plies", type=int, default=12)
    parser.add_argument("--epochs-per-iteration", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--replay-size", type=int, default=1_000_000)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--value-weight", type=float, default=0.5)
    parser.add_argument("--material-adjudication-scale", type=float, default=20.0)
    parser.add_argument("--rank-matches", type=int, default=5)
    parser.add_argument("--rank-games", type=int, default=64)
    parser.add_argument("--rank-simulations", type=int, default=128)
    parser.add_argument("--rank-max-plies", type=int, default=256)
    parser.add_argument("--rank-material-threshold", type=float, default=1.0)
    parser.add_argument("--c-puct", type=float, default=1.5)
    parser.add_argument("--num-threads", type=int, default=1)
    parser.add_argument("--self-play-log-every", type=int, default=8)
    parser.add_argument("--rank-log-every", type=int, default=8)
    args = parser.parse_args()
    # `save_checkpoint` is shared with the smaller AZ runner and expects this
    # attribute name in its metadata block.
    args.max_plies = args.self_play_max_plies

    torch.set_num_threads(args.num_threads)
    set_seed(args.seed)
    device = resolve_device(args.device)

    base_checkpoint = Path(args.base_checkpoint)
    output_dir = Path(args.output_dir)
    checkpoint_dir = Path(args.checkpoint_dir)
    replay_path = Path(args.replay_path)
    ranking_path = Path(args.ranking_path)
    games_dir = output_dir / "ranking_games"
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    cfg = checkpoint_config(base_checkpoint, device)
    model = load_model(base_checkpoint, device)
    model.graph_structure = args.graph_structure
    current_checkpoint = base_checkpoint
    history_path = output_dir / "history.jsonl"
    base_name = f"{args.run_name}/000"

    # Make the base checkpoint part of the same artifact family for later sync.
    base_copy = checkpoint_dir / "iter_0000.pt"
    if not base_copy.exists():
        shutil.copy2(base_checkpoint, base_copy)
    current_checkpoint = base_copy

    ranking_data = load_ranking(ranking_path, base_name=base_name, base_checkpoint=base_copy)
    save_ranking(ranking_path, ranking_data)

    for iteration in range(1, args.iterations + 1):
        evaluator_cls = ModelPolicyValue if args.serial_self_play else BatchedModelPolicyValue
        evaluator = evaluator_cls(str(current_checkpoint), device=device)
        evaluator.model.graph_structure = args.graph_structure
        new_examples = []
        mode = "serial" if args.serial_self_play else "batched_gpu"
        print(
            f"iteration={iteration} self_play_start mode={mode} games={args.num_games_per_iteration} "
            f"batch_size={args.self_play_batch_size} sims={args.num_simulations} "
            f"max_plies={args.self_play_max_plies}",
            flush=True,
        )
        if args.serial_self_play:
            for game_idx in range(args.num_games_per_iteration):
                game_examples = generate_self_play_examples(
                    evaluator,
                    num_games=1,
                    num_simulations=args.num_simulations,
                    max_plies=args.self_play_max_plies,
                    move_temperature_plies=args.move_temperature_plies,
                    seed=args.seed + iteration * 1_000_000 + game_idx,
                    c_puct=args.c_puct,
                    material_adjudication_scale=args.material_adjudication_scale,
                )
                new_examples.extend(game_examples)
                if game_idx == 0 or (
                    args.self_play_log_every > 0 and (game_idx + 1) % args.self_play_log_every == 0
                ):
                    print(
                        f"iteration={iteration} self_play_game={game_idx + 1}/"
                        f"{args.num_games_per_iteration} examples={len(new_examples)}",
                        flush=True,
                    )
        else:
            games_done = 0
            chunk_size = max(1, int(args.self_play_batch_size))
            chunk_idx = 0
            while games_done < args.num_games_per_iteration:
                chunk_idx += 1
                games_in_chunk = min(chunk_size, args.num_games_per_iteration - games_done)
                print(
                    f"iteration={iteration} self_play_chunk_start chunk={chunk_idx} "
                    f"games={games_done + 1}-{games_done + games_in_chunk}/{args.num_games_per_iteration}",
                    flush=True,
                )
                chunk_examples = generate_batched_self_play_examples(
                    evaluator,
                    num_games=games_in_chunk,
                    num_simulations=args.num_simulations,
                    max_plies=args.self_play_max_plies,
                    move_temperature_plies=args.move_temperature_plies,
                    seed=args.seed + iteration * 1_000_000 + games_done,
                    c_puct=args.c_puct,
                    material_adjudication_scale=args.material_adjudication_scale,
                    progress_every=args.self_play_log_every,
                    mcts_leaf_batch_size=args.mcts_leaf_batch_size,
                )
                new_examples.extend(chunk_examples)
                games_done += games_in_chunk
                print(
                    f"iteration={iteration} self_play_chunk_done chunk={chunk_idx} "
                    f"games_done={games_done}/{args.num_games_per_iteration} examples={len(new_examples)}",
                    flush=True,
                )
        print(f"iteration={iteration} self_play_done examples={len(new_examples)}", flush=True)
        replay = append_replay(replay_path, new_examples, max_examples=args.replay_size)
        print(f"iteration={iteration} train_start replay_size={len(replay)}", flush=True)
        train_history = train_on_replay(
            model,
            replay,
            graph_structure=args.graph_structure,
            device=device,
            batch_size=args.batch_size,
            epochs=args.epochs_per_iteration,
            lr=args.lr,
            weight_decay=args.weight_decay,
            value_weight=args.value_weight,
            seed=args.seed + iteration,
        )

        checkpoint_path = checkpoint_dir / f"iter_{iteration:04d}.pt"
        save_checkpoint(
            model,
            checkpoint_path,
            cfg,
            args.graph_structure,
            iteration,
            len(replay),
            train_history,
            args,
        )
        current_checkpoint = checkpoint_path

        ranking_record = None
        if should_checkpoint(iteration, args.checkpoint_every):
            checkpoint_name = f"{args.run_name}/{iteration:03d}"
            print(f"iteration={iteration} ranking_start checkpoint={checkpoint_name}", flush=True)
            ranking_data = rank_checkpoint(
                checkpoint_name,
                checkpoint_path,
                ranking_path=ranking_path,
                base_name=base_name,
                base_checkpoint=base_copy,
                device=device,
                graph_structure=args.graph_structure,
                n_matches=args.rank_matches,
                n_games=args.rank_games,
                n_simulations=args.rank_simulations,
                max_plies=args.rank_max_plies,
                material_adjudication_threshold=args.rank_material_threshold,
                c_puct=args.c_puct,
                games_dir=games_dir,
                log_every=args.rank_log_every,
                mcts_leaf_batch_size=args.mcts_leaf_batch_size,
            )
            ranking_record = {
                "checkpoint_name": checkpoint_name,
                "elo": ranking_data["elo"].get(checkpoint_name),
                "std": ranking_data["std"].get(checkpoint_name),
            }

        record = {
            "iteration": iteration,
            "checkpoint": str(checkpoint_path),
            "new_examples": len(new_examples),
            "replay_size": len(replay),
            "train_history": train_history,
            "ranking": ranking_record,
        }
        with history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        print(json.dumps(record, indent=2), flush=True)


if __name__ == "__main__":
    main()
