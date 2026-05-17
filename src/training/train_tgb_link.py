from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/tgb_link.yaml")
    parser.parse_args()
    raise SystemExit(
        "TGB training is the second milestone. Install py-tgb and complete the adapter/evaluator "
        "after the synthetic ADFGNN milestone is verified."
    )


if __name__ == "__main__":
    main()
