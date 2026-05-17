from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
import yaml
from torch.utils.data import DataLoader, Dataset, random_split

from src.data.chess_graph import (
    MOVE_EDGE_FEATURE_DIM,
    MOVE_FACTOR_FEATURE_DIM,
    NUM_MOVE_FACTOR_TYPES,
    SQUARE_FEATURE_DIM,
    ChessPolicyDataset,
    HeuristicChessDataset,
)
from src.data.factor_graph_batch import collate_factor_graphs
from src.models.chess_fgnn import ChessFGNN, LowRankSumProductChessFGNN, chess_policy_value_loss
from src.models.alphagateau_chess import AlphaGateauChess
from src.training.train_synthetic import resolve_device
from src.utils.logging import log_metrics
from src.utils.seed import set_seed


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def make_dataset(cfg: dict[str, Any]) -> Dataset:
    data_cfg = cfg["data"]
    path = data_cfg.get("path")
    graph_structure = data_cfg.get("graph_structure", "basic")
    if path:
        return ChessPolicyDataset(
            path,
            max_positions=data_cfg.get("max_positions"),
            graph_structure=graph_structure,
        )
    return HeuristicChessDataset(
        num_positions=int(data_cfg.get("heuristic_positions", 512)),
        max_random_plies=int(data_cfg.get("heuristic_max_random_plies", 20)),
        seed=int(cfg.get("seed", 42)),
        graph_structure=graph_structure,
    )


def split_dataset(dataset: Dataset, cfg: dict[str, Any]) -> tuple[Dataset, Dataset, Dataset]:
    n = len(dataset)
    val_n = max(1, int(n * float(cfg["data"].get("val_fraction", 0.1))))
    test_n = max(1, int(n * float(cfg["data"].get("test_fraction", 0.1))))
    train_n = n - val_n - test_n
    if train_n <= 0:
        raise ValueError("dataset is too small for requested train/val/test split")
    generator = torch.Generator().manual_seed(int(cfg.get("seed", 42)))
    return random_split(dataset, [train_n, val_n, test_n], generator=generator)


def make_model(cfg: dict[str, Any]) -> ChessFGNN:
    model_cfg = cfg["model"]
    architecture = model_cfg.get("architecture", "fgnn")
    if architecture == "alphagateau":
        return AlphaGateauChess(
            square_feat_dim=SQUARE_FEATURE_DIM,
            move_feat_dim=MOVE_FACTOR_FEATURE_DIM,
            hidden_dim=int(model_cfg["hidden_dim"]),
            num_layers=int(model_cfg["num_layers"]),
            dropout=float(model_cfg.get("dropout", 0.1)),
            num_factor_types=NUM_MOVE_FACTOR_TYPES,
            mix_edge_node=bool(model_cfg.get("mix_edge_node", True)),
        )
    if architecture == "lowrank_lbp":
        return LowRankSumProductChessFGNN(
            square_feat_dim=SQUARE_FEATURE_DIM,
            move_feat_dim=MOVE_FACTOR_FEATURE_DIM,
            edge_feat_dim=MOVE_EDGE_FEATURE_DIM,
            hidden_dim=int(model_cfg["hidden_dim"]),
            num_layers=int(model_cfg["num_layers"]),
            num_heads=int(model_cfg.get("num_heads", 4)),
            dropout=float(model_cfg.get("dropout", 0.1)),
            num_factor_types=NUM_MOVE_FACTOR_TYPES,
            rank_dim=int(model_cfg.get("rank_dim", model_cfg["hidden_dim"])),
        )
    if architecture != "fgnn":
        raise ValueError(f"unknown chess model architecture: {architecture}")
    return ChessFGNN(
        square_feat_dim=SQUARE_FEATURE_DIM,
        move_feat_dim=MOVE_FACTOR_FEATURE_DIM,
        edge_feat_dim=MOVE_EDGE_FEATURE_DIM,
        hidden_dim=int(model_cfg["hidden_dim"]),
        num_layers=int(model_cfg["num_layers"]),
        num_heads=int(model_cfg["num_heads"]),
        dropout=float(model_cfg.get("dropout", 0.1)),
        num_factor_types=NUM_MOVE_FACTOR_TYPES,
    )


def run_epoch(model, loader, device, value_weight: float, optimizer=None) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_policy_loss = 0.0
    total_value_loss = 0.0
    total_acc = 0.0
    total_batches = 0

    for batch in loader:
        batch = batch.to(device)
        with torch.set_grad_enabled(training):
            out = model(batch)
            loss, metrics = chess_policy_value_loss(out, batch, value_weight=value_weight)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()
        total_batches += 1
        total_loss += metrics["loss"]
        total_policy_loss += metrics["policy_loss"]
        total_value_loss += metrics.get("value_loss", 0.0)
        total_acc += metrics["policy_accuracy"]

    denom = max(total_batches, 1)
    metrics = {
        "loss": total_loss / denom,
        "policy_loss": total_policy_loss / denom,
        "policy_accuracy": total_acc / denom,
    }
    if total_value_loss:
        metrics["value_loss"] = total_value_loss / denom
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/chess.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    torch.set_num_threads(int(cfg["training"].get("num_threads", 1)))
    set_seed(int(cfg.get("seed", 42)))
    device = resolve_device(cfg["training"].get("device", "auto"))

    dataset = make_dataset(cfg)
    train_ds, val_ds, test_ds = split_dataset(dataset, cfg)
    batch_size = int(cfg["training"]["batch_size"])
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_factor_graphs)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_factor_graphs)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_factor_graphs)

    model = make_model(cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["training"]["lr"]),
        weight_decay=float(cfg["training"].get("weight_decay", 0.0)),
    )
    value_weight = float(cfg["training"].get("value_weight", 0.25))

    checkpoint_path = Path(cfg["training"].get("checkpoint_path", "checkpoints/best_chess_fgnn.pt"))
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    best_epoch = -1
    patience = int(cfg["training"].get("patience", 3))

    for epoch in range(1, int(cfg["training"]["epochs"]) + 1):
        train_metrics = run_epoch(model, train_loader, device, value_weight, optimizer)
        val_metrics = run_epoch(model, val_loader, device, value_weight)
        log_metrics(f"epoch={epoch} train", train_metrics)
        log_metrics(f"epoch={epoch} val", val_metrics)
        if val_metrics["loss"] < best_val:
            best_val = val_metrics["loss"]
            best_epoch = epoch
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": cfg,
                    "epoch": epoch,
                    "feature_dims": {
                        "square": SQUARE_FEATURE_DIM,
                        "move": MOVE_FACTOR_FEATURE_DIM,
                        "edge": MOVE_EDGE_FEATURE_DIM,
                    },
                },
                checkpoint_path,
            )
        elif epoch - best_epoch >= patience:
            print(f"early_stop epoch={epoch} best_epoch={best_epoch}")
            break

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics = run_epoch(model, test_loader, device, value_weight)
    log_metrics("test", test_metrics)
    print(f"best_checkpoint={checkpoint_path}")


if __name__ == "__main__":
    main()
