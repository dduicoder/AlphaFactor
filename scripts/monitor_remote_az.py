from __future__ import annotations

import json
from pathlib import Path

paths = [Path("outputs/az/history.jsonl"), Path("outputs/az_tactical/history.jsonl")]
for path in paths:
    if not path.exists():
        print(f"{path}: missing")
        continue
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        print(f"{path}: empty")
        continue
    best = -10_000
    last = None
    for line in lines:
        row = json.loads(line)
        if row.get("best_elo") is not None:
            best = max(best, int(row["best_elo"]))
        if row.get("elo") is not None:
            best = max(best, int(row["elo"]))
        last = row
    print(json.dumps({"history": str(path), "iterations": len(lines), "last": last, "best_elo": best}, indent=2))
