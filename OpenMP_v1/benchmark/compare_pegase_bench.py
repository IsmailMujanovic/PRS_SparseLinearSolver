#!/usr/bin/env python3
"""Interleave repeated baseline/candidate runs for PEGASE timing comparisons."""

import argparse
import csv
import os
import statistics
import sys
from pathlib import Path

from run_pegase_bench import PHASES, read_sample


def resolve_from_root(path: str, root: Path) -> Path:
    result = Path(path)
    return (result if result.is_absolute() else root / result).resolve()


def median(samples: list[dict[str, float | int]], field: str) -> float:
    return statistics.median(float(sample[field]) for sample in samples)


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dir", required=True, help="Directory containing baseline PEGASE executables")
    parser.add_argument("--candidate-dir", required=True, help="Directory containing candidate PEGASE executables")
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--csv", help="Output CSV path; defaults inside candidate-dir")
    args = parser.parse_args()
    if args.repeats < 1 or args.warmups < 0 or args.threads < 1:
        parser.error("repeats and threads must be positive; warmups cannot be negative")

    baseline_dir = resolve_from_root(args.baseline_dir, root)
    candidate_dir = resolve_from_root(args.candidate_dir, root)
    csv_path = Path(args.csv) if args.csv else candidate_dir / f"pegase-comparison-{args.threads}t.csv"
    if not csv_path.is_absolute():
        csv_path = root / csv_path
    csv_path = csv_path.resolve()

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(args.threads)
    env["OMP_DYNAMIC"] = "FALSE"
    rows = []

    for matrix in (2, 6, 8):
        binaries = {
            "baseline": baseline_dir / f"program_pegase_{matrix}.exe",
            "candidate": candidate_dir / f"program_pegase_{matrix}.exe",
        }
        for label, binary in binaries.items():
            if not binary.is_file():
                raise FileNotFoundError(f"{label} executable not found: {binary}")

        samples: dict[str, list[dict[str, float | int]]] = {"baseline": [], "candidate": []}
        for run in range(args.warmups + args.repeats):
            order = ("baseline", "candidate") if run % 2 == 0 else ("candidate", "baseline")
            for label in order:
                print(f"PEGASE {matrix} {label}: run {run + 1}/{args.warmups + args.repeats}", flush=True)
                sample = read_sample(binaries[label], env, matrix)
                if run >= args.warmups:
                    samples[label].append(sample)

        base = samples["baseline"]
        candidate = samples["candidate"]
        if base[-1]["nnz_a"] != candidate[-1]["nnz_a"]:
            raise RuntimeError(f"PEGASE {matrix} baseline/candidate matrix nnz differs")

        row: dict[str, str | int | float] = {
            "matrix": f"PEGASE {matrix}",
            "n": 18482,
            "nnz_a": int(base[-1]["nnz_a"]),
            "threads": args.threads,
            "repeats": args.repeats,
        }
        for phase in (*PHASES, "pipeline_ms"):
            base_ms = median(base, phase)
            candidate_ms = median(candidate, phase)
            row[f"baseline_{phase}"] = round(base_ms, 3)
            row[f"candidate_{phase}"] = round(candidate_ms, 3)
            row[f"{phase}_speedup"] = round(base_ms / candidate_ms, 3) if candidate_ms else 0.0
        base_pipeline = float(row["baseline_pipeline_ms"])
        candidate_pipeline = float(row["candidate_pipeline_ms"])
        row["pipeline_improvement_percent"] = round((base_pipeline - candidate_pipeline) * 100.0 / base_pipeline, 2)
        rows.append(row)

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["matrix", "n", "nnz_a", "threads", "repeats"]
    for phase in (*PHASES, "pipeline_ms"):
        fields.extend((f"baseline_{phase}", f"candidate_{phase}", f"{phase}_speedup"))
    fields.append("pipeline_improvement_percent")
    with csv_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    print("\nPipeline is the per-run sum of phase timings; medians are compared after interleaving trials.")
    print(f"{'Matrix':<12} {'base ms':>10} {'new ms':>10} {'speedup':>9} {'change':>9}")
    for row in rows:
        print(
            f"{row['matrix']:<12} {row['baseline_pipeline_ms']:>10.3f} "
            f"{row['candidate_pipeline_ms']:>10.3f} {row['pipeline_ms_speedup']:>8.2f}x "
            f"{row['pipeline_improvement_percent']:>8.2f}%"
        )
    print(f"CSV: {csv_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, RuntimeError) as error:
        print(error, file=sys.stderr)
        raise SystemExit(1)
