from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def extract_points(ranking: dict, run_name: str) -> list[dict[str, float | int | str]]:
    rows: list[dict[str, float | int | str]] = []
    prefix = f"{run_name}/"
    for name, elo in ranking.get("elo", {}).items():
        if not name.startswith(prefix):
            continue
        suffix = name.rsplit("/", 1)[-1]
        if not suffix.isdigit():
            continue
        rows.append(
            {
                "checkpoint": name,
                "iteration": int(suffix),
                "elo": int(elo),
                "std": float(ranking.get("std", {}).get(name, 0.0)),
            }
        )
    rows.sort(key=lambda row: int(row["iteration"]))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot FGNN paper-style Elo-vs-iteration curve.")
    parser.add_argument("--ranking", default="outputs/fgnn_paper_repro/rankings.json")
    parser.add_argument("--run-name", default="fgnn_paper_repro")
    parser.add_argument("--output-dir", default="artifacts/fgnn_paper_repro")
    args = parser.parse_args()

    ranking_path = Path(args.ranking)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ranking = json.loads(ranking_path.read_text(encoding="utf-8"))
    rows = extract_points(ranking, args.run_name)
    if not rows:
        raise SystemExit(f"no points found for run {args.run_name!r} in {ranking_path}")

    csv_path = output_dir / "fgnn_paper_elo_curve.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["checkpoint", "iteration", "elo", "std", "minus_2std", "plus_2std"])
        writer.writeheader()
        for row in rows:
            std = float(row["std"])
            out = dict(row)
            out["minus_2std"] = float(row["elo"]) - 2 * std
            out["plus_2std"] = float(row["elo"]) + 2 * std
            writer.writerow(out)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - CLI dependency fallback
        summary_path = output_dir / "fgnn_paper_elo_curve_summary.json"
        summary_path.write_text(json.dumps({"points": rows, "plot_error": repr(exc)}, indent=2), encoding="utf-8")
        print(f"wrote_csv={csv_path}")
        print(f"plot_unavailable={exc!r}")
        return

    xs = [int(row["iteration"]) for row in rows]
    ys = [int(row["elo"]) for row in rows]
    lo = [float(row["elo"]) - 2 * float(row["std"]) for row in rows]
    hi = [float(row["elo"]) + 2 * float(row["std"]) for row in rows]

    plt.figure(figsize=(10.5, 6.2), dpi=180)
    plt.plot(xs, ys, color="#16a34a", linewidth=2.2, label="FGNN self-play")
    plt.fill_between(xs, lo, hi, color="#16a34a", alpha=0.14, linewidth=0, label="±2 std")
    plt.axhline(2104, color="#2563eb", linestyle="--", linewidth=1.1, alpha=0.8, label="AlphaGATEAU final 2104")
    plt.axhline(1000, color="#777777", linewidth=0.8, alpha=0.35)
    plt.title("FGNN AlphaGATEAU-style checkpoint Elo")
    plt.xlabel("Training iteration")
    plt.ylabel("Internal checkpoint-tournament Elo")
    plt.grid(True, alpha=0.25)
    plt.legend(loc="best")
    plt.tight_layout()

    for ext in ("png", "svg", "pdf"):
        plt.savefig(output_dir / f"fgnn_paper_elo_curve.{ext}")

    summary = {
        "n_points": len(rows),
        "first": rows[0],
        "last": rows[-1],
        "max": max(rows, key=lambda row: int(row["elo"])),
        "csv": str(csv_path),
    }
    summary_path = output_dir / "fgnn_paper_elo_curve_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
