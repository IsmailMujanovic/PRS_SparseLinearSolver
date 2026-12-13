#!/usr/bin/env python3
"""Run the three PEGASE executables repeatedly and summarize phase medians."""

import argparse
import csv
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

PHASES = ("ordering", "permutation", "symbolic", "numeric", "solve")
NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
PHASE_VALUE = re.compile(rf"([a-z]+)=({NUMBER})")
NNZ_VALUE = re.compile(r"nnz\(A\)=(\d+)")


def parse_args():
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin-dir", required=True, help="Directory containing program_pegase_*.exe")
    parser.add_argument("--label", default="run", help="Label written to the result CSV")
    parser.add_argument("--repeats", type=int, default=7, help="Measured process runs per matrix")
    parser.add_argument("--warmups", type=int, default=2, help="Unmeasured process runs per matrix")
    parser.add_argument("--threads", type=int, default=1, help="Fixed OMP_NUM_THREADS value")
    parser.add_argument("--csv", help="Result CSV path; defaults to a file in --bin-dir")
    args = parser.parse_args()

    if args.repeats < 1 or args.warmups < 0 or args.threads < 1:
        parser.error("repeats and threads must be positive; warmups cannot be negative")

    args.bin_dir = Path(args.bin_dir)
    if not args.bin_dir.is_absolute():
        args.bin_dir = project_root / args.bin_dir
    args.bin_dir = args.bin_dir.resolve()
    args.csv = Path(args.csv) if args.csv else args.bin_dir / f"pegase-{args.label}-summary.csv"
    if not args.csv.is_absolute():
        args.csv = project_root / args.csv
    args.csv = args.csv.resolve()
    return args


def read_sample(executable: Path, env: dict[str, str], matrix: int) -> dict[str, float | int]:
    result = subprocess.run([str(executable)], capture_output=True, text=True, env=env, check=False)
    if result.returncode:
        raise RuntimeError(
            f"{executable.name} exited with {result.returncode}\n"
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )

    lines = result.stdout.splitlines()
    timing_lines = [line for line in lines if "profile [ms]:" in line]
    if not timing_lines:
        raise RuntimeError(f"{executable.name} did not print phase timings")

    values = {name: float(value) for name, value in PHASE_VALUE.findall(timing_lines[-1])}
    missing = [phase for phase in PHASES if phase not in values]
    if missing:
        raise RuntimeError(f"{executable.name} timing line is missing {missing}: {timing_lines[-1]}")

    summary_line = next((line for line in lines if f"PEGASE {matrix}:" in line), "")
    nnz_match = NNZ_VALUE.search(summary_line)
    sample: dict[str, float | int] = {phase: values[phase] for phase in PHASES}
    sample["pipeline_ms"] = sum(values[phase] for phase in PHASES)
    sample["nnz_a"] = int(nnz_match.group(1)) if nnz_match else 0
    return sample


def median(samples: list[dict[str, float | int]], field: str) -> float:
    return statistics.median(float(sample[field]) for sample in samples)


def main() -> int:
    args = parse_args()
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(args.threads)
    env["OMP_DYNAMIC"] = "FALSE"

    rows = []
    for matrix in (2, 6, 8):
        executable = args.bin_dir / f"program_pegase_{matrix}.exe"
        if not executable.is_file():
            raise FileNotFoundError(f"PEGASE executable not found: {executable}")

        measured = []
        for run in range(args.warmups + args.repeats):
            print(f"PEGASE {matrix}: run {run + 1}/{args.warmups + args.repeats}", flush=True)
            sample = read_sample(executable, env, matrix)
            if run >= args.warmups:
                measured.append(sample)

        row = {
            "label": args.label,
            "matrix": f"PEGASE {matrix}",
            "n": 18482,
            "nnz_a": measured[-1]["nnz_a"],
            "threads": args.threads,
            "repeats": args.repeats,
        }
        row.update({f"{phase}_ms": round(median(measured, phase), 3) for phase in PHASES})
        row["pipeline_ms"] = round(median(measured, "pipeline_ms"), 3)
        rows.append(row)

    args.csv.parent.mkdir(parents=True, exist_ok=True)
    fields = ["label", "matrix", "n", "nnz_a", "threads", "repeats"]
    fields.extend(f"{phase}_ms" for phase in PHASES)
    fields.append("pipeline_ms")
    with args.csv.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    print("\nPipeline = per-run sum of ordering, permutation, symbolic, numeric, and solve.")
    print("Excludes matrix/RHS setup and process startup; timings are medians in ms.")
    print(f"{'Matrix':<12} {'threads':>7} {'AMD/order':>10} {'permute':>10} {'symbolic':>10} {'numeric':>10} {'solve':>10} {'pipeline':>10}")
    for row in rows:
        print(
            f"{row['matrix']:<12} {row['threads']:>7} {row['ordering_ms']:>10.3f} "
            f"{row['permutation_ms']:>10.3f} {row['symbolic_ms']:>10.3f} "
            f"{row['numeric_ms']:>10.3f} {row['solve_ms']:>10.3f} {row['pipeline_ms']:>10.3f}"
        )
    print(f"CSV: {args.csv}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, RuntimeError) as error:
        print(error, file=sys.stderr)
        raise SystemExit(1)
