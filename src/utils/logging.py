from __future__ import annotations

import json
from typing import Any


def log_metrics(prefix: str, metrics: dict[str, Any]) -> None:
    payload = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in metrics.items()}
    print(f"{prefix} {json.dumps(payload, sort_keys=True)}")
