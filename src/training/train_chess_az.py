from __future__ import annotations

import argparse
import json
from collections import deque
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, random_split

from src.chess_bot import load_model
from src.data.factor_graph_batch import collate_factor_graphs
from src.evaluation.chess_elo import FGNNAgent, FirstLegalAgent, HeuristicAgent, RandomAgent, evaluate_round_robin
from src.rl.chess_mcts import ModelPolicyValue
from src.rl.self_play import ChessSelfPlayDataset, ChessSelfPlayExample, generate_self_play_examples
from src.training.train_chess import run_epoch
from src.training.train_chess_mcts import checkpoint_config
from src.training.train_synthetic import resolve_device
from src.utils.logging import log_metrics
from src.utils.seed import set_seed


def load_replay(path: Path, max_examples: int) -> list[ChessSelfPlayExample]:
    if not path.exists():
        return []
    rows: deque[ChessSelfPlayExample] = deque(maxlen=max_examples)
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            raw = json.loads(line)
            rows.append(ChessSelfPlayExample(fen=raw["fen"], policy=dict(raw["policy"]), value=float(raw["value"])))
    return list(rows)


def append_replay(path: Path, examples: list[ChessSelfPlayExample], max_examples: int) -> list[ChessSelfPlayExample]:
    replay = load_replay(path, max_examples=max_examples)
    replay.extend(examples)
    replay = replay[-max_examples:]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for example in replay:
            handle.write(json.dumps({"fen": example.fen, "policy": example.policy, "value": example.value}) + "\n")
    return replay


def train_on_replay(
    model,
    examples: list[ChessSelfPlayExample],
    graph_structure: str,
    device: torch.device,
    batch_size: int,
    epochs: int,
    lr: float,
    weight_decay: float,
    value_weight: float,
    seed: int,
) -> list[dict[str, Any]]:
    dataset = ChessSelfPlayDataset(examples, graph_structure=graph_structure)
    val_n = max(1, int(0.1 * len(dataset))) if len(dataset) > 8 else 1
    train_n = len(dataset) - val_n
    if train_n <= 0:
        raise ValueError("not enough replay examples for training")
    train_ds, val_ds = random_split(dataset, [train_n, val_n], generator=torch.Generator().manual_seed(seed))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_factor_graphs)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_factor_graphs)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    history: list[dict[str, Any]] = []
    for epoch in range(1, epochs + 1):
        train_metrics = run_epoch(model, train_loader, device, value_weight, optimizer)
        val_metrics = run_epoch(model, val_loader, device, value_weight)
        log_metrics(f"az epoch={epoch} train", train_metrics)
        log_metrics(f"az epoch={epoch} val", val_metrics)
        history.append({"epoch": epoch, "train": train_metrics, "val": val_metrics})
    return history


def save_checkpoint(
    model,
    path: Path,
    base_config: dict[str, Any],
    graph_structure: str,
    iteration: int,
    replay_size: int,
    history: list[dict[str, Any]],
    args: argparse.Namespace,
) -> None:
    cfg = dict(base_config)
    cfg.setdefault("data", {})["graph_structure"] = graph_structure
    cfg.setdefault("training", {})["az_iterative"] = {
        "iteration": iteration,
        "replay_size": replay_size,
        "num_games_per_iteration": args.num_games_per_iteration,
        "num_simulations": args.num_simulations,
        "max_plies": args.max_plies,
        "epochs_per_iteration": args.epochs_per_iteration,
        "graph_structure": graph_structure,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": cfg,
            "epoch": iteration,
            "az_history": history,
            "replay_size": replay_size,
        },
        path,
    )


def evaluate_checkpoint(path: Path, device: torch.device, games_per_pair: int, max_plies: int) -> dict[str, Any]:
    agents = [
        FGNNAgent(path, device, "fgnn"),
        HeuristicAgent(),
        RandomAgent(seed=7),
        FirstLegalAgent(),
    ]
    return evaluate_round_robin(
        agents,
        games_per_pair=games_per_pair,
        max_plies=max_plies,
        material_adjudication_threshold=1.0,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Iterative AlphaZero-style self-play fine-tuning for chess FGNN.")
    parser.add_argument("--base-checkpoint", default="checkpoints/best_chess_fgnn_path_large.pt")
    parser.add_argument("--output-dir", default="outputs/az")
    parser.add_argument("--checkpoint-dir", default="checkpoints/az")
    parser.add_argument("--replay-path", default="outputs/az/replay.jsonl")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--graph-structure", default="tactical")
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--target-elo", type=int, default=2000)
    parser.add_argument("--num-games-per-iteration", type=int, default=8)
    parser.add_argument("--num-simulations", type=int, default=16)
    parser.add_argument("--max-plies", type=int, default=120)
    parser.add_argument("--epochs-per-iteration", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--replay-size", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--value-weight", type=float, default=0.5)
    parser.add_argument("--material-adjudication-scale", type=float, default=12.0)
    parser.add_argument("--eval-every", type=int, default=1)
    parser.add_argument("--eval-games-per-pair", type=int, default=6)
    parser.add_argument("--eval-max-plies", type=int, default=120)
    parser.add_argument("--num-threads", type=int, default=1)
    args = parser.parse_args()

    torch.set_num_threads(args.num_threads)
    set_seed(args.seed)
    device = resolve_device(args.device)
    base_checkpoint = Path(args.base_checkpoint)
    output_dir = Path(args.output_dir)
    checkpoint_dir = Path(args.checkpoint_dir)
    replay_path = Path(args.replay_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    model = load_model(base_checkpoint, device)
    model.graph_structure = args.graph_structure
    cfg = checkpoint_config(base_checkpoint, device)
    best_elo = -10_000
    current_checkpoint = base_checkpoint
    history_path = output_dir / "history.jsonl"

    for iteration in range(1, args.iterations + 1):
        evaluator = ModelPolicyValue(str(current_checkpoint), device=device)
        evaluator.model.graph_structure = args.graph_structure
        new_examples = generate_self_play_examples(
            evaluator,
            num_games=args.num_games_per_iteration,
            num_simulations=args.num_simulations,
            max_plies=args.max_plies,
            seed=args.seed + iteration,
            material_adjudication_scale=args.material_adjudication_scale,
        )
        replay = append_replay(replay_path, new_examples, max_examples=args.replay_size)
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
        save_checkpoint(model, checkpoint_path, cfg, args.graph_structure, iteration, len(replay), train_history, args)
        current_checkpoint = checkpoint_path

        eval_report = None
        current_elo = None
        if args.eval_every > 0 and iteration % args.eval_every == 0:
            eval_report = evaluate_checkpoint(checkpoint_path, device, args.eval_games_per_pair, args.eval_max_plies)
            current_elo = int(eval_report["elo"].get("fgnn", 0))
            eval_path = output_dir / f"elo_iter_{iteration:04d}.json"
            eval_path.write_text(json.dumps(eval_report, indent=2), encoding="utf-8")
            if current_elo > best_elo:
                best_elo = current_elo
                best_path = checkpoint_dir / "best.pt"
                save_checkpoint(model, best_path, cfg, args.graph_structure, iteration, len(replay), train_history, args)

        record = {
            "iteration": iteration,
            "checkpoint": str(checkpoint_path),
            "new_examples": len(new_examples),
            "replay_size": len(replay),
            "train_history": train_history,
            "elo": current_elo,
            "best_elo": best_elo,
        }
        with history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        print(json.dumps(record, indent=2))
        if current_elo is not None and current_elo >= args.target_elo:
            print(f"target_elo_reached={current_elo}")
            break


if __name__ == "__main__":
    main()
