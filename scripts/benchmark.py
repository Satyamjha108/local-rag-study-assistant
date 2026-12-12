"""Reproducible benchmark runner for Local RAG Study Assistant."""

from __future__ import annotations

import dataclasses
import json
import sys
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.evaluate import run_benchmark


def main() -> None:
    tracemalloc.start()
    results = run_benchmark()
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    peak_mb = round(peak_bytes / (1024 * 1024), 3)
    payload = [
        {
            **dataclasses.asdict(row),
            "peak_memory_mb": peak_mb,
        }
        for row in results
    ]

    out_path = ROOT / "benchmarks" / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
