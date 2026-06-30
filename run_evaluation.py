from __future__ import annotations

import argparse
from pathlib import Path

from evaluator.pipeline import DEFAULT_MODEL, run_pipeline, write_artifacts

BASE_DIR = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run auto-reply evaluation pipeline.")
    parser.add_argument("--mode", choices=["auto", "mock", "deepseek"], default="auto")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--output", default=str(BASE_DIR / "output"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = run_pipeline(BASE_DIR, mode=args.mode, model=args.model)
    output_dir = Path(args.output)
    write_artifacts(payload, output_dir)
    summary = payload["summary"]
    print(f"Loaded {summary['case_count']} cases")
    print(f"Judge mode: {summary['judge_mode']}")
    print(f"Average score: {summary['average_score']}")
    print(f"Artifacts written to: {output_dir}")


if __name__ == "__main__":
    main()
