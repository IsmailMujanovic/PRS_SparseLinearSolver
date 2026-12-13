#!/usr/bin/env python3
"""Aggregate raw bench-simd CSVs across passes and print Markdown tables."""

import csv
import glob
import os
import statistics
import sys
from collections import defaultdict


FIELDS = [
    "kind", "case", "kernel", "variant", "threads", "n", "length", "nnzA", "nnzL",
    "numeric_ms", "numeric_iqr_ms", "solve_ms", "flops", "gflops",
    "factor_residual", "solve_residual", "ns_per_element", "checksum", "setup_ms",
]


def as_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def median(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def fmt(value, digits=3):
    if value is None:
        return "-"
    if value != 0 and (abs(value) < 1e-3 or abs(value) >= 1e4):
        return f"{value:.{digits}e}"
    return f"{value:.{digits}f}"


def load_rows(raw_dir):
    rows = []
    for path in sorted(glob.glob(os.path.join(raw_dir, "*.csv"))):
        with open(path, newline="") as handle:
            for row in csv.DictReader(handle):
                rows.append(row)
    return rows


def main():
    if len(sys.argv) < 3:
        print("usage: aggregate.py RAW_DIR OUTPUT_CSV")
        return 1

    raw_dir, output_csv = sys.argv[1], sys.argv[2]
    rows = load_rows(raw_dir)
    if not rows:
        print(f"no CSV rows found in {raw_dir}")
        return 1

    groups = defaultdict(list)
    for row in rows:
        kind = row["kind"]
        if kind == "case":
            key = ("case", row["case"], row["variant"], int(row["threads"]))
        else:
            key = ("micro", row["kernel"], row["variant"], int(row["length"]))
        groups[key].append(row)

    out_rows = []
    for key, members in sorted(groups.items()):
        first = members[0]
        merged = {field: "" for field in FIELDS}
        merged["kind"] = key[0]
        for field in ("case", "kernel", "variant"):
            merged[field] = first[field]
        if key[0] == "case":
            merged["threads"] = str(key[3])
            for field in ("n", "nnzA", "nnzL", "flops", "numeric_iqr_ms"):
                merged[field] = first[field]
            for field in ("numeric_ms", "solve_ms", "gflops", "factor_residual", "solve_residual",
                          "setup_ms"):
                merged[field] = median(as_float(row[field]) for row in members)
        else:
            merged["length"] = str(key[3])
            merged["ns_per_element"] = median(as_float(row["ns_per_element"]) for row in members)
            merged["gflops"] = median(as_float(row["gflops"]) for row in members)
        out_rows.append(merged)

    os.makedirs(os.path.dirname(os.path.abspath(output_csv)), exist_ok=True)
    with open(output_csv, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(out_rows)

    cases = sorted({row["case"] for row in out_rows if row["kind"] == "case"})
    variants = [v for v in ("s0", "a0", "a1", "p1", "v1", "v2")
                if any(row["variant"] == v for row in out_rows if row["kind"] == "case")]
    threads = sorted({int(row["threads"]) for row in out_rows if row["kind"] == "case"})
    by_key = {(row["case"], row["variant"], int(row["threads"])): row
              for row in out_rows if row["kind"] == "case"}

    lines = []
    lines.append("# SIMD comparison summary\n")
    for thread in threads:
        lines.append(f"## Numeric phase, {thread} thread(s)\n")
        lines.append("| Case | " + " | ".join(variants) + " |")
        lines.append("|---|" + "---:|" * len(variants))
        for case in cases:
            baseline = as_float(by_key[(case, "s0", thread)]["numeric_ms"])
            cells = []
            for variant in variants:
                value = as_float(by_key[(case, variant, thread)]["numeric_ms"])
                if value is None:
                    cells.append("-")
                elif baseline and baseline > 0:
                    cells.append(f"{value:.3f} ({baseline / value:.2f}x)")
                else:
                    cells.append(f"{value:.3f}")
            lines.append(f"| {case} | " + " | ".join(cells) + " |")
        lines.append("")

    lines.append("## Numeric setup time (rowlist + diagPos), ms\n")
    lines.append("| Case | setup ms (median) |")
    lines.append("|---|---:|")
    for case in cases:
        row = by_key.get((case, "s0", threads[0]))
        lines.append(f"| {case} | {fmt(as_float(row['setup_ms']) if row else None)} |")
    lines.append("")

    lines.append("## Kernel microbenchmarks, ns/element\n")
    kernels = sorted({row["kernel"] for row in out_rows if row["kind"] == "micro"})
    lengths = sorted({int(row["length"]) for row in out_rows if row["kind"] == "micro"})
    micro_variants = [v for v in variants
                      if any(row["variant"] == v and row["kind"] == "micro" for row in out_rows)]
    by_micro = {(row["kernel"], row["variant"], int(row["length"])): row
                for row in out_rows if row["kind"] == "micro"}
    for kernel in kernels:
        lines.append(f"### {kernel}\n")
        lines.append("| Length | " + " | ".join(micro_variants) + " |")
        lines.append("|---:|" + "---:|" * len(micro_variants))
        for length in lengths:
            cells = []
            for variant in micro_variants:
                row = by_micro.get((kernel, variant, length))
                cells.append(fmt(as_float(row["ns_per_element"])) if row else "-")
            lines.append(f"| {length} | " + " | ".join(cells) + " |")
        lines.append("")

    lines.append("## Accuracy\n")
    lines.append("| Case | Threads | " + " | ".join(variants) + " |")
    lines.append("|---|---:|" + "---:|" * len(variants))
    for case in cases:
        for thread in threads:
            cells = []
            for variant in variants:
                row = by_key[(case, variant, thread)]
                cells.append(f"{fmt(as_float(row['factor_residual']), 2)} / "
                             f"{fmt(as_float(row['solve_residual']), 2)}")
            lines.append(f"| {case} | {thread} | " + " | ".join(cells) + " |")
    lines.append("")

    summary = "\n".join(lines)
    summary_path = os.path.join(os.path.dirname(os.path.abspath(output_csv)), "summary.md")
    with open(summary_path, "w") as handle:
        handle.write(summary)
    print(summary)
    print(f"wrote {output_csv} and {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
