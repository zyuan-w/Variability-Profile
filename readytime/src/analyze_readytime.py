#!/usr/bin/env python3
"""Aggregate ready-time GEMM CSV results."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


def parse_args():
    parser = argparse.ArgumentParser(description="Analyze ready-time GEMM CSV.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def percentile(values, pct):
    values = sorted(values)
    if not values:
        return float("nan")
    if len(values) == 1:
        return values[0]
    rank = (len(values) - 1) * pct / 100.0
    low = int(rank)
    high = min(low + 1, len(values) - 1)
    weight = rank - low
    return values[low] * (1.0 - weight) + values[high] * weight


def to_float(row, key):
    return float(row[key])


def summarize(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["logical_gpu"]].append(row)

    summary_rows = []
    for logical_gpu, gpu_rows in sorted(grouped.items(), key=lambda item: int(item[0])):
        compute = [to_float(row, "compute_ms") for row in gpu_rows]
        lag = [to_float(row, "ready_lag_ms") for row in gpu_rows]
        finish = [to_float(row, "finish_ms") for row in gpu_rows]
        submit = [to_float(row, "host_submit_ms") for row in gpu_rows]
        ready = [to_float(row, "ready_time_ms") for row in gpu_rows]
        tflops = [to_float(row, "tflops") for row in gpu_rows]

        first_ready = min(ready)
        last_finish = max(finish)
        duration_s = max((last_finish - first_ready) / 1000.0, 1e-9)
        event_rate = len(gpu_rows) / duration_s

        first = gpu_rows[0]
        summary_rows.append(
            {
                "profile_name": first["profile_name"],
                "logical_gpu": logical_gpu,
                "gpu_name": first["gpu_name"],
                "throughput_ratio": first["throughput_ratio"],
                "ready_interval_ms": first["ready_interval_ms"],
                "events": len(gpu_rows),
                "event_rate_per_s": f"{event_rate:.6f}",
                "compute_ms_mean": f"{mean(compute):.6f}",
                "compute_ms_p50": f"{median(compute):.6f}",
                "compute_ms_p95": f"{percentile(compute, 95):.6f}",
                "ready_lag_ms_mean": f"{mean(lag):.6f}",
                "ready_lag_ms_p95": f"{percentile(lag, 95):.6f}",
                "submit_ms_first": f"{min(submit):.6f}",
                "finish_ms_last": f"{last_finish:.6f}",
                "tflops_mean": f"{mean(tflops):.6f}",
            }
        )
    return summary_rows


def main():
    args = parse_args()
    with open(args.input, "r", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError(f"No rows found in {args.input}")

    summary_rows = summarize(rows)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"Wrote summary to {out_path}")
    for row in summary_rows:
        print(
            "GPU {gpu}: ratio={ratio}, interval={interval} ms, "
            "events/s={rate}, compute_p50={p50} ms".format(
                gpu=row["logical_gpu"],
                ratio=row["throughput_ratio"],
                interval=row["ready_interval_ms"],
                rate=row["event_rate_per_s"],
                p50=row["compute_ms_p50"],
            )
        )


if __name__ == "__main__":
    main()
