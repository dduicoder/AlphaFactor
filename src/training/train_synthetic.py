from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
import yaml
from torch.utils.data import DataLoader

from src.data.factor_graph_batch import collate_factor_graphs
from src.data.synthetic_dynamic_factor import SyntheticDynamicFactorDataset
from src.models.dfg_model import AttentiveDynamicFactorGNN
from src.training.losses import factor_binary_loss
from src.training.metrics import binary_metrics
from src.utils.logging import log_metrics
from src.utils.seed import set_seed


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(value)


def make_dataset(cfg: dict[str, Any], split: str, seed_offset: int) -> SyntheticDynamicFactorDataset:
    data = cfg["data"]
    return SyntheticDynamicFactorDataset(
        num_graphs=data[f"num_{split}"],
        num_variables=data["num_variables"],
        num_factors=data["num_factors"],
        var_feat_dim=data["var_feat_dim"],
        factor_feat_dim=data["factor_feat_dim"],
        num_types=data["num_types"],
        min_arity=data["min_arity"],
        max_arity=data["max_arity"],
        seed=cfg["seed"] + seed_offset,
    )


def run_epoch(model, loader, device, optimizer=None) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_examples = 0
    all_logits: list[torch.Tensor] = []
    all_y: list[torch.Tensor] = []

    for batch in loader:
        batch = batch.to(device)
        with torch.set_grad_enabled(training):
            out = model(batch)
            loss = factor_binary_loss(out["logits"], batch.y)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()
        n = int(batch.y.numel())
        total_loss += float(loss.detach().cpu()) * n
        total_examples += n
        all_logits.append(out["logits"].detach().cpu())
        all_y.append(batch.y.detach().cpu())

    logits = torch.cat(all_logits)
    y = torch.cat(all_y)
    metrics = binary_metrics(logits, y)
    metrics["loss"] = total_loss / max(total_examples, 1)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/synthetic.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    # Sparse batches are generated on CPU. Small graph top-k sampling is faster and
    # more predictable with one CPU worker thread than with many oversubscribed BLAS
    # threads competing with the GPU training loop.
    torch.set_num_threads(int(cfg["training"].get("num_threads", 1)))
    set_seed(int(cfg["seed"]))
    device = resolve_device(cfg["training"].get("device", "auto"))

    train_ds = make_dataset(cfg, "train", 0)
    val_ds = make_dataset(cfg, "val", 10_000)
    test_ds = make_dataset(cfg, "test", 20_000)
    batch_size = int(cfg["training"]["batch_size"])
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_factor_graphs)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_factor_graphs)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_factor_graphs)

    model_cfg = cfg["model"]
    data_cfg = cfg["data"]
    model = AttentiveDynamicFactorGNN(
        var_feat_dim=data_cfg["var_feat_dim"],
        factor_feat_dim=data_cfg["factor_feat_dim"],
        hidden_dim=model_cfg["hidden_dim"],
        num_layers=model_cfg["num_layers"],
        num_heads=model_cfg["num_heads"],
        dropout=model_cfg["dropout"],
        num_factor_types=model_cfg.get("num_factor_types"),
        use_time=model_cfg.get("use_time", True),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["training"]["lr"]),
        weight_decay=float(cfg["training"].get("weight_decay", 0.0)),
    )

    checkpoint_path = Path(cfg["training"].get("checkpoint_path", "checkpoints/best_synthetic.pt"))
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    best_epoch = -1
    patience = int(cfg["training"].get("patience", 8))

    for epoch in range(1, int(cfg["training"]["epochs"]) + 1):
        train_metrics = run_epoch(model, train_loader, device, optimizer)
        val_metrics = run_epoch(model, val_loader, device)
        log_metrics(f"epoch={epoch} train", train_metrics)
        log_metrics(f"epoch={epoch} val", val_metrics)
        if val_metrics["loss"] < best_val:
            best_val = val_metrics["loss"]
            best_epoch = epoch
            torch.save({"model_state_dict": model.state_dict(), "config": cfg, "epoch": epoch}, checkpoint_path)
        elif epoch - best_epoch >= patience:
            print(f"early_stop epoch={epoch} best_epoch={best_epoch}")
            break

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics = run_epoch(model, test_loader, device)
    log_metrics("test", test_metrics)
    print(f"best_checkpoint={checkpoint_path}")


if __name__ == "__main__":
    main()
