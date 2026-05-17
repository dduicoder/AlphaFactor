from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path
from typing import Any

import chess
import chess.engine
import torch
from torch.utils.data import DataLoader, Dataset, random_split

from src.chess_bot import load_model
from src.data.chess_graph import ChessExample, board_to_factor_graph
from src.data.factor_graph_batch import FactorGraphBatch, collate_factor_graphs
from src.models.chess_fgnn import chess_policy_value_loss
from src.training.train_chess import run_epoch
from src.training.train_chess_mcts import checkpoint_config
from src.training.train_synthetic import resolve_device
from src.utils.logging import log_metrics
from src.utils.seed import set_seed


class ExampleDataset(Dataset):
    def __init__(self, examples: list[ChessExample], graph_structure: str):
        self.examples = examples
        self.graph_structure = graph_structure

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> FactorGraphBatch:
        example = self.examples[idx]
        return board_to_factor_graph(
            chess.Board(example.fen),
            target_move=example.move_uci,
            value=example.value,
            graph_structure=self.graph_structure,
        )


def random_position(rng: random.Random, max_random_plies: int) -> chess.Board:
    board = chess.Board()
    for _ in range(rng.randint(0, max_random_plies)):
        if board.is_game_over(claim_draw=True):
            break
        board.push(rng.choice(list(board.legal_moves)))
    return board


def score_to_value(score: chess.engine.PovScore, turn: chess.Color) -> float:
    pov = score.pov(turn)
    mate = pov.mate()
    if mate is not None:
        return 1.0 if mate > 0 else -1.0
    cp = pov.score(mate_score=10000) or 0
    return max(-1.0, min(1.0, cp / 600.0))


def generate_stockfish_examples(
    engine_path: str,
    num_positions: int,
    max_random_plies: int,
    depth: int,
    time_limit: float | None,
    seed: int,
    output_csv: Path,
) -> list[ChessExample]:
    rng = random.Random(seed)
    examples: list[ChessExample] = []
    limit = chess.engine.Limit(depth=depth, time=time_limit) if time_limit else chess.engine.Limit(depth=depth)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with chess.engine.SimpleEngine.popen_uci(engine_path) as engine, output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["fen", "move", "value"])
        writer.writeheader()
        attempts = 0
        while len(examples) < num_positions and attempts < num_positions * 5:
            attempts += 1
            board = random_position(rng, max_random_plies)
            if board.is_game_over(claim_draw=True) or not list(board.legal_moves):
                continue
            result = engine.play(board, limit)
            if result.move is None or result.move not in board.legal_moves:
                continue
            info = engine.analyse(board, limit)
            value = score_to_value(info["score"], board.turn)
            example = ChessExample(board.fen(), result.move.uci(), value)
            examples.append(example)
            writer.writerow({"fen": example.fen, "move": example.move_uci, "value": example.value})
    return examples


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a chess checkpoint on Stockfish expert positions.")
    parser.add_argument("--base-checkpoint", default="checkpoints/az_continue/best.pt")
    parser.add_argument("--output-checkpoint", default="checkpoints/best_chess_fgnn_stockfish.pt")
    parser.add_argument("--examples-csv", default="outputs/stockfish/examples.csv")
    parser.add_argument("--engine", default="stockfish")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--graph-structure", default="tactical")
    parser.add_argument("--num-positions", type=int, default=1024)
    parser.add_argument("--max-random-plies", type=int, default=40)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--time-limit", type=float, default=0.02)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--value-weight", type=float, default=0.5)
    parser.add_argument("--num-threads", type=int, default=1)
    args = parser.parse_args()

    torch.set_num_threads(args.num_threads)
    set_seed(args.seed)
    device = resolve_device(args.device)
    examples = generate_stockfish_examples(
        args.engine,
        args.num_positions,
        args.max_random_plies,
        args.depth,
        args.time_limit,
        args.seed,
        Path(args.examples_csv),
    )
    if len(examples) < 2:
        raise RuntimeError("stockfish generated too few examples")

    dataset = ExampleDataset(examples, args.graph_structure)
    val_n = max(1, int(0.1 * len(dataset)))
    train_n = len(dataset) - val_n
    train_ds, val_ds = random_split(dataset, [train_n, val_n], generator=torch.Generator().manual_seed(args.seed))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_factor_graphs)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_factor_graphs)

    model = load_model(args.base_checkpoint, device)
    model.graph_structure = args.graph_structure
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    history: list[dict[str, Any]] = []
    best_val = float("inf")
    best_state = None
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, train_loader, device, args.value_weight, optimizer)
        val_metrics = run_epoch(model, val_loader, device, args.value_weight)
        log_metrics(f"stockfish epoch={epoch} train", train_metrics)
        log_metrics(f"stockfish epoch={epoch} val", val_metrics)
        history.append({"epoch": epoch, "train": train_metrics, "val": val_metrics})
        if val_metrics["loss"] < best_val:
            best_val = val_metrics["loss"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)

    cfg = checkpoint_config(args.base_checkpoint, device)
    cfg.setdefault("data", {})["graph_structure"] = args.graph_structure
    cfg.setdefault("training", {})["stockfish_finetune"] = {
        "examples": len(examples),
        "depth": args.depth,
        "time_limit": args.time_limit,
        "base_checkpoint": args.base_checkpoint,
    }
    output = Path(args.output_checkpoint)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "config": cfg, "stockfish_history": history}, output)
    print({"output_checkpoint": str(output), "examples": len(examples), "best_val_loss": best_val})


if __name__ == "__main__":
    main()
