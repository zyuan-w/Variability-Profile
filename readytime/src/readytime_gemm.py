#!/usr/bin/env python3
"""Run controlled multi-GPU GEMM with producer ready-time injection.

This script keeps the GEMM workload identical across GPUs and injects
variability only through per-GPU ready intervals.
"""

import argparse
import csv
import json
import multiprocessing as mp
import os
import queue
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import torch


def parse_args():
    parser = argparse.ArgumentParser(description="Ready-time straggler GEMM experiment.")
    parser.add_argument("--profile-config", required=True, help="JSON file with profile definitions.")
    parser.add_argument("--profile", required=True, help="Profile name in the JSON file.")
    parser.add_argument("--gpus", default="0,1,2,3,4,5", help="Comma-separated logical CUDA GPU ids.")
    parser.add_argument("--m", type=int, default=8192)
    parser.add_argument("--n", type=int, default=8192)
    parser.add_argument("--k", type=int, default=8192)
    parser.add_argument("--dtype", choices=["fp32", "fp16", "bf16"], default="fp16")
    parser.add_argument("--ready-events", type=int, default=100, help="Ready events per GPU.")
    parser.add_argument("--baseline-ready-ms", type=float, default=10.0)
    parser.add_argument("--gemms-per-ready", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20260712)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def parse_gpu_list(raw: str) -> List[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def torch_dtype(name: str):
    if name == "fp32":
        return torch.float32
    if name == "fp16":
        return torch.float16
    if name == "bf16":
        return torch.bfloat16
    raise ValueError(f"Unsupported dtype: {name}")


def load_profile(path: str, name: str, num_gpus: int) -> Dict:
    with open(path, "r") as f:
        config = json.load(f)
    profiles = config["profiles"]
    if name not in profiles:
        available = ", ".join(sorted(profiles))
        raise KeyError(f"Unknown profile '{name}'. Available profiles: {available}")

    profile = profiles[name]
    ratios = profile["throughput_ratios"]
    if len(ratios) < num_gpus:
        raise ValueError(
            f"Profile '{name}' has {len(ratios)} ratios, but {num_gpus} GPUs were requested."
        )
    profile = dict(profile)
    profile["throughput_ratios"] = [float(x) for x in ratios[:num_gpus]]
    return profile


def sleep_until(target_time: float):
    while True:
        remaining = target_time - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(min(remaining, 0.001))


def worker(
    worker_id: int,
    logical_gpu: int,
    throughput_ratio: float,
    args_dict: Dict,
    start_time_value,
    barrier,
    result_queue,
):
    args = argparse.Namespace(**args_dict)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    torch.cuda.set_device(logical_gpu)
    device = torch.device(f"cuda:{logical_gpu}")
    dtype = torch_dtype(args.dtype)

    # Keep input generation deterministic and independent per GPU.
    torch.manual_seed(args.seed)
    generator = torch.Generator(device=device)
    generator.manual_seed(args.seed)

    a = torch.randn((args.m, args.k), device=device, dtype=dtype, generator=generator)
    b = torch.randn((args.k, args.n), device=device, dtype=dtype, generator=generator)

    for _ in range(args.warmup):
        c = a @ b
    torch.cuda.synchronize(device)

    barrier.wait()
    if worker_id == 0:
        start_time_value.value = time.monotonic() + 1.0
    barrier.wait()

    experiment_start = float(start_time_value.value)
    ready_interval_ms = args.baseline_ready_ms / throughput_ratio
    ready_interval_s = ready_interval_ms / 1000.0
    flops_per_gemm = 2.0 * args.m * args.n * args.k

    rows = []
    for event_idx in range(args.ready_events):
        scheduled_ready = experiment_start + event_idx * ready_interval_s
        sleep_until(scheduled_ready)

        host_submit = time.monotonic()
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

        start_event.record()
        for _ in range(args.gemms_per_ready):
            c = a @ b
        end_event.record()
        torch.cuda.synchronize(device)
        host_finish = time.monotonic()

        compute_ms = start_event.elapsed_time(end_event)
        total_flops = flops_per_gemm * args.gemms_per_ready
        tflops = total_flops / (compute_ms / 1000.0) / 1e12

        rows.append(
            {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "profile_name": args.profile,
                "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
                "worker_id": worker_id,
                "logical_gpu": logical_gpu,
                "gpu_name": torch.cuda.get_device_name(device),
                "throughput_ratio": f"{throughput_ratio:.6f}",
                "ready_interval_ms": f"{ready_interval_ms:.6f}",
                "baseline_ready_ms": f"{args.baseline_ready_ms:.6f}",
                "ready_event": event_idx,
                "gemms_per_ready": args.gemms_per_ready,
                "dtype": args.dtype,
                "m": args.m,
                "n": args.n,
                "k": args.k,
                "ready_time_ms": f"{(scheduled_ready - experiment_start) * 1000.0:.6f}",
                "host_submit_ms": f"{(host_submit - experiment_start) * 1000.0:.6f}",
                "finish_ms": f"{(host_finish - experiment_start) * 1000.0:.6f}",
                "ready_lag_ms": f"{(host_submit - scheduled_ready) * 1000.0:.6f}",
                "compute_ms": f"{compute_ms:.6f}",
                "wall_event_ms": f"{(host_finish - host_submit) * 1000.0:.6f}",
                "tflops": f"{tflops:.6f}",
            }
        )

    # Keep the final result live so the measured GEMM cannot be treated as unused.
    checksum = float(c[0, 0].detach().cpu())
    result_queue.put({"worker_id": worker_id, "rows": rows, "checksum": checksum})


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available in this Python environment. "
            "Run this script on a GPU node with a CUDA-enabled PyTorch build."
        )

    gpus = parse_gpu_list(args.gpus)
    if not gpus:
        raise ValueError("At least one GPU must be selected.")
    available_gpus = torch.cuda.device_count()
    for gpu in gpus:
        if gpu < 0 or gpu >= available_gpus:
            raise ValueError(f"Requested logical GPU {gpu}, but only {available_gpus} CUDA devices are visible.")
    if args.ready_events <= 0:
        raise ValueError("--ready-events must be positive.")
    if args.baseline_ready_ms <= 0:
        raise ValueError("--baseline-ready-ms must be positive.")
    if args.gemms_per_ready <= 0:
        raise ValueError("--gemms-per-ready must be positive.")

    profile = load_profile(args.profile_config, args.profile, len(gpus))
    ratios = profile["throughput_ratios"]

    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(len(gpus))
    start_time_value = ctx.Value("d", 0.0)
    result_queue = ctx.Queue()

    args_dict = vars(args)
    processes = []
    for worker_id, (gpu, ratio) in enumerate(zip(gpus, ratios)):
        p = ctx.Process(
            target=worker,
            args=(worker_id, gpu, ratio, args_dict, start_time_value, barrier, result_queue),
        )
        p.start()
        processes.append(p)

    all_rows = []
    checksums = {}
    for _ in processes:
        try:
            result = result_queue.get(timeout=60 * 60)
        except queue.Empty as exc:
            raise RuntimeError("Timed out waiting for worker results.") from exc
        all_rows.extend(result["rows"])
        checksums[result["worker_id"]] = result["checksum"]

    for p in processes:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Worker process {p.pid} exited with code {p.exitcode}.")

    all_rows.sort(key=lambda row: (int(row["worker_id"]), int(row["ready_event"])))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = list(all_rows[0].keys())
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"Wrote {len(all_rows)} rows to {out_path}")
    print(f"Profile: {args.profile}")
    print(f"GPUs: {gpus}")
    print(f"Throughput ratios: {ratios}")
    print(f"Checksums by worker: {checksums}")


if __name__ == "__main__":
    main()
