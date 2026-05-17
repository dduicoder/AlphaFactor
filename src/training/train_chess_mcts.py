from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, random_split

from src.chess_bot import load_model
from src.data.factor_graph_batch import collate_factor_graphs
from src.models.chess_fgnn import chess_policy_value_loss
from src.rl.chess_mcts import ModelPolicyValue
from src.rl.self_play import ChessSelfPlayDataset, generate_self_play_examples
from src.training.train_chess import run_epoch
from src.training.train_synthetic import resolve_device
from src.utils.logging import log_metrics
from src.utils.seed import set_seed


def checkpoint_config(path: str | Path, device: torch.device) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location=device)
    return dict(checkpoint.get("config", {}))


def main() -> None:
    parser = argparse.ArgumentParser(description="Bootstrap FGNN chess with AlphaZero-style MCTS self-play targets.")
    parser.add_argument("--base-checkpoint", default="checkpoints/best_chess_fgnn_path_large.pt")
    parser.add_argument("--output-checkpoint", default="checkpoints/best_chess_fgnn_mcts.pt")
    parser.add_argument("--examples-output", default="outputs/mcts/self_play_examples.jsonl")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-games", type=int, default=4)
    parser.add_argument("--num-simulations", type=int, default=16)
    parser.add_argument("--max-plies", type=int, default=120)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--value-weight", type=float, default=0.25)
    parser.add_argument("--material-adjudication-scale", type=float, default=20.0)
    parser.add_argument("--num-threads", type=int, default=1)
    args = parser.parse_args()

    torch.set_num_threads(args.num_threads)
    set_seed(args.seed)
    device = resolve_device(args.device)
    base_checkpoint = Path(args.base_checkpoint)
    if not base_checkpoint.exists():
        raise FileNotFoundError(f"base checkpoint not found: {base_checkpoint}")

    evaluator = ModelPolicyValue(str(base_checkpoint), device=device)
    graph_structure = getattr(evaluator.model, "graph_structure", "basic")
    examples = generate_self_play_examples(
        evaluator,
        num_games=args.num_games,
        num_simulations=args.num_simulations,
        max_plies=args.max_plies,
        seed=args.seed,
        material_adjudication_scale=args.material_adjudication_scale,
    )
    if not examples:
        raise RuntimeError("self-play produced no training examples")

    examples_path = Path(args.examples_output)
    examples_path.parent.mkdir(parents=True, exist_ok=True)
    with examples_path.open("w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(json.dumps({"fen": example.fen, "policy": example.policy, "value": example.value}) + "\n")

    dataset = ChessSelfPlayDataset(examples, graph_structure=graph_structure)
    val_n = max(1, int(0.15 * len(dataset))) if len(dataset) > 3 else 1
    train_n = len(dataset) - val_n
    if train_n <= 0:
        raise ValueError("not enough self-play examples for a train/val split")
    train_ds, val_ds = random_split(dataset, [train_n, val_n], generator=torch.Generator().manual_seed(args.seed))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_factor_graphs)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_factor_graphs)

    model = load_model(base_checkpoint, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best_val = float("inf")
    best_state = None
    history: list[dict[str, Any]] = []
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, train_loader, device, args.value_weight, optimizer)
        val_metrics = run_epoch(model, val_loader, device, args.value_weight)
        log_metrics(f"mcts epoch={epoch} train", train_metrics)
        log_metrics(f"mcts epoch={epoch} val", val_metrics)
        history.append({"epoch": epoch, "train": train_metrics, "val": val_metrics})
        if val_metrics["loss"] < best_val:
            best_val = val_metrics["loss"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    cfg = checkpoint_config(base_checkpoint, device)
    cfg.setdefault("data", {})["graph_structure"] = graph_structure
    cfg.setdefault("training", {})["mcts_finetune"] = {
        "base_checkpoint": str(base_checkpoint),
        "num_games": args.num_games,
        "num_simulations": args.num_simulations,
        "max_plies": args.max_plies,
        "material_adjudication_scale": args.material_adjudication_scale,
        "epochs": args.epochs,
        "examples": len(examples),
    }
    output = Path(args.output_checkpoint)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": cfg,
            "epoch": args.epochs,
            "mcts_history": history,
            "mcts_examples": len(examples),
        },
        output,
    )
    print(
        json.dumps(
            {
                "base_checkpoint": str(base_checkpoint),
                "output_checkpoint": str(output),
                "examples": len(examples),
                "graph_structure": graph_structure,
                "best_val_loss": best_val,
                "examples_output": str(examples_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
