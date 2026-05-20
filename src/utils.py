"""
src/utils.py
Shared utilities: logging, path helpers, metrics formatting.
"""

import os
import json
import datetime


RESULTS_DIR = "results"


def save_metrics(metrics: dict, filename: str = "metrics.json"):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    metrics["timestamp"] = datetime.datetime.now().isoformat()
    path = os.path.join(RESULTS_DIR, filename)
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved to {path}")


def load_metrics(filename: str = "metrics.json") -> dict:
    path = os.path.join(RESULTS_DIR, filename)
    if not os.path.exists(path):
        return {}
    with open(path, "r") as f:
        return json.load(f)


def format_metric_table(metrics: dict) -> str:
    """Return a human-readable string table of metrics."""
    lines = []
    for k, v in metrics.items():
        if isinstance(v, float):
            lines.append(f"  {k:<20}: {v:.4f}")
        else:
            lines.append(f"  {k:<20}: {v}")
    return "\n".join(lines)


def project_root() -> str:
    """Return the absolute path to the project root directory."""
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
