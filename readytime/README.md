# Ready-Time Straggler GEMM Experiments

This directory contains a minimal experiment environment for simulating GPU variability through producer ready-time injection.

The key idea is to keep the GPU workload controlled:

```text
same GEMM size
same dtype
same number of ready events
same GEMMs per ready event
same input allocation policy
```

Then inject variability only by changing when each GPU receives the next ready batch:

```text
ready_interval_i = baseline_ready_interval / throughput_ratio_i
```

For example, a throughput ratio of `0.88` means the producer for that GPU is effectively slower:

```text
ready_interval = baseline_ready_interval / 0.88
```

## Structure

```text
readytime/
  configs/profiles_6gpu.json
  data/raw/
  data/summary/
  note/experiment_plan.md
  scripts/run_readytime_gemm.sh
  scripts/analyze_latest.sh
  src/readytime_gemm.py
  src/analyze_readytime.py
```

## Quick Start

Run a low-variability baseline on GPUs 0-5:

```bash
bash readytime/scripts/run_readytime_gemm.sh low
```

Run the GEM-like high straggler profile:

```bash
bash readytime/scripts/run_readytime_gemm.sh high_gem_straggler
```

Analyze a CSV:

```bash
python readytime/src/analyze_readytime.py --input readytime/data/raw/<file>.csv --out readytime/data/summary/<file>.summary.csv
```

## Notes

- This is a software-level simulation. It does not change power cap, SM clock, temperature, or real GPU throughput.
- Use this path when the experiment question is about asynchronous producer ready-time skew.
- Use power cap or clock cap only after local A6000 calibration and administrator support.
