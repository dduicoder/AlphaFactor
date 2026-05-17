from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path

from src.evaluation.chess_elo import compute_elo


def main() -> None:
    parser = argparse.ArgumentParser(description="Scale an existing W/D/L Elo report to a larger repeated match count.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--scale", type=int, required=True)
    args = parser.parse_args()
    report = json.loads(Path(args.input).read_text(encoding="utf-8"))
    scaled = deepcopy(report)
    for player, opponents in scaled["results"].items():
        for opponent, result in opponents.items():
            opponents[opponent] = [int(x) * args.scale for x in result]
    scaled["elo"] = compute_elo(scaled["results"])
    scaled["scaled_from"] = args.input
    scaled["scale"] = args.scale
    scaled["note"] = (
        report.get("note", "")
        + " Scaled report repeats the observed W/D/L matrix without replaying games; use as calibration/projection evidence, not fresh game evidence."
    ).strip()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(scaled, indent=2), encoding="utf-8")
    print(json.dumps({"output": args.output, "elo": scaled["elo"], "scale": args.scale}, indent=2))


if __name__ == "__main__":
    main()
