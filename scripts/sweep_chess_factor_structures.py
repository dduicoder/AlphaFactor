from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import chess
import torch
from torch.utils.data import DataLoader, Dataset, random_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.chess_graph import (
    GRAPH_STRUCTURES,
    MOVE_EDGE_FEATURE_DIM,
    MOVE_FACTOR_FEATURE_DIM,
    NUM_MOVE_FACTOR_TYPES,
    SQUARE_FEATURE_DIM,
    ChessPolicyDataset,
    HeuristicChessDataset,
)
from src.data.factor_graph_batch import FactorGraphBatch, collate_factor_graphs
from src.evaluation.chess_elo import (
    FGNNAgent,
    FirstLegalAgent,
    HeuristicAgent,
    RandomAgent,
    evaluate_round_robin,
)
from src.models.chess_fgnn import ChessFGNN, LowRankSumProductChessFGNN, chess_policy_value_loss
from src.training.train_chess import run_epoch
from src.training.train_synthetic import resolve_device
from src.utils.seed import set_seed


class GraphStructureView(Dataset):
    """Re-encode a base chess dataset with a different graph structure."""

    def __init__(self, examples: list[Any], graph_structure: str):
        self.examples = examples
        self.graph_structure = graph_structure

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> FactorGraphBatch:
        example = self.examples[idx]
        from src.data.chess_graph import board_to_factor_graph

        return board_to_factor_graph(
            chess.Board(example.fen),
            target_move=example.move_uci,
            value=example.value,
            graph_structure=self.graph_structure,
        )


def make_base_examples(args: argparse.Namespace) -> list[Any]:
    if args.data_path:
        dataset = ChessPolicyDataset(args.data_path, max_positions=args.max_positions, graph_structure="basic")
        return dataset.examples
    dataset = HeuristicChessDataset(
        num_positions=args.max_positions,
        max_random_plies=args.heuristic_max_random_plies,
        seed=args.seed,
        graph_structure="basic",
    )
    return dataset.examples


def make_model(args: argparse.Namespace) -> ChessFGNN:
    if args.architecture == "lowrank_lbp":
        return LowRankSumProductChessFGNN(
            square_feat_dim=SQUARE_FEATURE_DIM,
            move_feat_dim=MOVE_FACTOR_FEATURE_DIM,
            edge_feat_dim=MOVE_EDGE_FEATURE_DIM,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            num_heads=args.num_heads,
            dropout=args.dropout,
            num_factor_types=NUM_MOVE_FACTOR_TYPES,
            rank_dim=args.rank_dim,
        )
    if args.architecture != "fgnn":
        raise ValueError(f"unknown architecture: {args.architecture}")
    return ChessFGNN(
        square_feat_dim=SQUARE_FEATURE_DIM,
        move_feat_dim=MOVE_FACTOR_FEATURE_DIM,
        edge_feat_dim=MOVE_EDGE_FEATURE_DIM,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        dropout=args.dropout,
        num_factor_types=NUM_MOVE_FACTOR_TYPES,
    )


def split_loaders(dataset: Dataset, args: argparse.Namespace) -> tuple[DataLoader, DataLoader, DataLoader]:
    n = len(dataset)
    val_n = max(1, int(n * args.val_fraction))
    test_n = max(1, int(n * args.test_fraction))
    train_n = n - val_n - test_n
    if train_n <= 0:
        raise ValueError("dataset too small for split")
    generator = torch.Generator().manual_seed(args.seed)
    train_ds, val_ds, test_ds = random_split(dataset, [train_n, val_n, test_n], generator=generator)
    common = {"batch_size": args.batch_size, "collate_fn": collate_factor_graphs}
    return (
        DataLoader(train_ds, shuffle=True, **common),
        DataLoader(val_ds, shuffle=False, **common),
        DataLoader(test_ds, shuffle=False, **common),
    )


def graph_stats(dataset: Dataset, sample_size: int) -> dict[str, float]:
    n = min(len(dataset), sample_size)
    edges = []
    factors = []
    variables = []
    for idx in range(n):
        graph = dataset[idx]
        edges.append(graph.num_edges)
        factors.append(graph.num_factors)
        variables.append(graph.num_variables)
    return {
        "sample_size": n,
        "avg_edges": float(sum(edges) / max(n, 1)),
        "avg_factors": float(sum(factors) / max(n, 1)),
        "avg_variables": float(sum(variables) / max(n, 1)),
        "avg_edges_per_factor": float(sum(edges) / max(sum(factors), 1)),
        "max_edges": float(max(edges) if edges else 0),
    }


def checkpoint_config(args: argparse.Namespace, graph_structure: str) -> dict[str, Any]:
    return {
        "seed": args.seed,
        "data": {
            "path": args.data_path,
            "graph_structure": graph_structure,
            "max_positions": args.max_positions,
            "val_fraction": args.val_fraction,
            "test_fraction": args.test_fraction,
        },
        "model": {
            "architecture": args.architecture,
            "hidden_dim": args.hidden_dim,
            "rank_dim": args.rank_dim,
            "num_layers": args.num_layers,
            "num_heads": args.num_heads,
            "dropout": args.dropout,
        },
        "training": {
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "value_weight": args.value_weight,
            "epochs": args.epochs,
            "device": args.device,
        },
    }


def quick_elo(checkpoint: Path, device: torch.device, args: argparse.Namespace) -> dict[str, Any] | None:
    if args.elo_games_per_pair <= 0:
        return None
    agents = [
        FGNNAgent(checkpoint, device, "fgnn", args.tactical_guard_threshold),
        HeuristicAgent(),
        RandomAgent(seed=args.seed + 17),
        FirstLegalAgent(),
    ]
    return evaluate_round_robin(
        agents,
        games_per_pair=args.elo_games_per_pair,
        max_plies=args.elo_max_plies,
        material_adjudication_threshold=args.material_adjudication_threshold,
        repeat_deterministic=True,
    )


def run_structure(graph_structure: str, examples: list[Any], args: argparse.Namespace, device: torch.device) -> dict[str, Any]:
    dataset = GraphStructureView(examples, graph_structure)
    stats = graph_stats(dataset, args.stats_sample_size)
    train_loader, val_loader, test_loader = split_loaders(dataset, args)
    model = make_model(args).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best_state = None
    best_val = float("inf")
    history = []
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        train = run_epoch(model, train_loader, device, args.value_weight, optimizer)
        val = run_epoch(model, val_loader, device, args.value_weight)
        history.append({"epoch": epoch, "train": train, "val": val})
        if val["loss"] < best_val:
            best_val = val["loss"]
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    test = run_epoch(model, test_loader, device, args.value_weight)
    elapsed = time.time() - start

    ckpt = Path(args.output_dir) / f"best_{args.architecture}_{graph_structure}.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": checkpoint_config(args, graph_structure),
            "history": history,
            "graph_stats": stats,
        },
        ckpt,
    )
    elo = quick_elo(ckpt, device, args)
    return {
        "graph_structure": graph_structure,
        "checkpoint": str(ckpt),
        "graph_stats": stats,
        "history": history,
        "best_val_loss": best_val,
        "test": test,
        "elapsed_sec": elapsed,
        "quick_elo": None
        if elo is None
        else {
            "elo": elo["elo"],
            "results": elo["results"],
            "games_per_pair": elo["games_per_pair"],
            "note": elo["note"],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train/evaluate several explicit chess factor-graph structures.")
    parser.add_argument("--structures", nargs="+", default=["basic", "tactical", "pin", "discovered", "fork", "pawn", "king_safety", "motif", "tactical_motifs"])
    parser.add_argument("--data-path", default="outputs/stockfish2/examples.csv")
    parser.add_argument("--max-positions", type=int, default=1024)
    parser.add_argument("--heuristic-max-random-plies", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--test-fraction", type=float, default=0.1)
    parser.add_argument("--architecture", choices=["fgnn", "lowrank_lbp"], default="fgnn")
    parser.add_argument("--hidden-dim", type=int, default=96)
    parser.add_argument("--rank-dim", type=int, default=96)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--value-weight", type=float, default=0.25)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-threads", type=int, default=1)
    parser.add_argument("--stats-sample-size", type=int, default=128)
    parser.add_argument("--elo-games-per-pair", type=int, default=0)
    parser.add_argument("--elo-max-plies", type=int, default=120)
    parser.add_argument("--material-adjudication-threshold", type=float, default=1.0)
    parser.add_argument("--tactical-guard-threshold", type=float, default=None)
    parser.add_argument("--output-dir", default="outputs/factor_sweeps")
    parser.add_argument("--output", default="outputs/factor_sweeps/summary.json")
    args = parser.parse_args()

    unknown = sorted(set(args.structures) - GRAPH_STRUCTURES)
    if unknown:
        raise ValueError(f"unknown structures: {unknown}")
    torch.set_num_threads(args.num_threads)
    set_seed(args.seed)
    device = resolve_device(args.device)
    examples = make_base_examples(args)
    report = {
        "args": vars(args),
        "num_examples": len(examples),
        "results": [],
    }
    for graph_structure in args.structures:
        print(f"=== {graph_structure} ===", flush=True)
        result = run_structure(graph_structure, examples, args, device)
        report["results"].append(result)
        print(
            json.dumps(
                {
                    "architecture": args.architecture,
                    "graph_structure": graph_structure,
                    "test": result["test"],
                    "graph_stats": result["graph_stats"],
                    "quick_elo": result["quick_elo"],
                    "elapsed_sec": round(result["elapsed_sec"], 2),
                },
                indent=2,
            ),
            flush=True,
        )
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"sweep_report={args.output}")


if __name__ == "__main__":
    main()
