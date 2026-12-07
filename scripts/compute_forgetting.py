from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def clipped_forgetting(base: float, score: float) -> float:
    """Paper metric: F_mu,b = max(0, S_0,b - S_mu,b)."""
    return max(0.0, float(base) - float(score))


def read_scores(path: Path) -> dict[str, float]:
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        return {str(k): float(v) for k, v in payload.items()}
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or "dataset" not in rows[0] or "score" not in rows[0]:
        raise ValueError("CSV input must contain dataset and score columns")
    return {str(row["dataset"]): float(row["score"]) for row in rows}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compute clipped forgetting from two score files. This package does "
            "not bundle full benchmark runners or paper result CSV files."
        )
    )
    parser.add_argument("--base", type=Path, required=True, help="JSON or CSV baseline scores keyed by dataset.")
    parser.add_argument("--scores", type=Path, required=True, help="JSON or CSV adapted-model scores keyed by dataset.")
    args = parser.parse_args()

    base = read_scores(args.base)
    scores = read_scores(args.scores)
    common = sorted(set(base) & set(scores))
    if not common:
        raise ValueError("no overlapping dataset keys")
    values = [clipped_forgetting(base[name], scores[name]) for name in common]
    print(json.dumps({
        "datasets": common,
        "avg_f": sum(values) / len(values),
        "worst_f": max(values),
        "num_drop_gt_1": sum(v > 1.0 for v in values),
    }, indent=2))


if __name__ == "__main__":
    main()
