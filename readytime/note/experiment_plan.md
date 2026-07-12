# Ready-Time Straggler GEMM 实验计划

## 1. 实验目标

当前目标不是复现 GEM 的 H200 power cap 数值，而是复现 GEM 的核心实验结构：

```text
target throughput profile
-> 构造多个 GPU 的相对快慢
-> 观察同步/异步系统如何受 variability 影响
```

由于本地非 sudo 用户无法设置 `nvidia-smi -pl`，本实验先采用 ready-time injection：

```text
target throughput ratio r_i
-> ready_interval_i = baseline_ready_interval / r_i
-> producer 给 GPU_i 提供数据的时间间隔变长
```

这样可以精确构造 `low / moderate / high / stress` profile，并避免把实验卡在 power cap 权限上。

## 2. 实验分两阶段

### 阶段 A：GEMM ready-time straggler 最小实验

目的：

- 在多张 GPU 上运行相同 GEMM workload；
- 固定矩阵大小、dtype、batch、ready event 数量；
- 仅改变每张 GPU 的 ready interval；
- 记录每个 GPU 的 compute latency、ready delay、实际完成时间和吞吐。

推荐 workload：

```text
GEMM: C[M,N] = A[M,K] @ B[K,N]
dtype: fp16
M/N/K: 8192 或 4096
gemms_per_ready: 1 或 4
```

说明：

- Not All GPUs 使用 SGEMM 作为 compute-bound kernel，但它的矩阵规模面向 V100/MI60 长时间 kernel；
- 本实验先用 PyTorch fp16 GEMM，目的是让 GPU compute 足够稳定，同时不让单次运行太慢；
- 如果 8192 太慢或显存压力大，先用 4096；
- 如果单次 kernel 太短，可以提高 `gemms_per_ready`。

控制变量：

- 所有 GPU 使用同样 `M/N/K`；
- 所有 GPU 使用同样 dtype；
- 所有 GPU 使用同样 `ready_events`；
- 所有 GPU 使用同样 `gemms_per_ready`；
- 输入矩阵在实验开始前分配，正式计时阶段不做 H2D 拷贝；
- warmup 不写入结果；
- 每张 GPU 一个进程，避免 Python GIL 和单进程多 GPU 调度干扰。

### 阶段 B：cluster variability 模拟

目的：

- 不再关注单次 GEMM latency，而关注给定 cluster profile 下每张 GPU 的 ready/finish 时间分布；
- 使用 GEM / Not All / Perseus 支撑的 profile；
- 比较不同 profile 对系统层吞吐和 straggler 行为的影响。

推荐 profile：

```text
Low:
[1.00, 1.00, 1.00, 1.00, 1.00, 1.00]

Moderate:
[1.00, 0.97, 0.95, 0.93, 0.90, 0.88]

High:
[1.00, 1.00, 1.00, 1.00, 1.00, 0.88]

Stress:
[1.00, 1.00, 0.95, 0.90, 0.85, 0.80]
```

解释：

- `0.88` 来自 GEM high profile 中约 `12%` slow GPU；
- `0.90-0.95` 与 Not All 中 SGEMM/BERT 的 `~8%-9%` variation 相容；
- `0.80` 只作为 stress test，不应作为真实 A6000 variability 主结论。

## 3. 运行方式

低 variability baseline：

```bash
bash readytime/scripts/run_readytime_gemm.sh low
```

GEM-like high straggler：

```bash
bash readytime/scripts/run_readytime_gemm.sh high_gem_straggler
```

GEM-like moderate：

```bash
bash readytime/scripts/run_readytime_gemm.sh moderate_gem_like
```

## 4. 结果应如何看

CSV 中每行是某张 GPU 的一个 ready event。

关键列：

- `profile_name`：使用的 profile；
- `logical_gpu`：逻辑 GPU id；
- `throughput_ratio`：目标 normalized throughput；
- `ready_interval_ms`：该 GPU 的 producer ready interval；
- `ready_time_ms`：本 event 计划 ready 的时间；
- `host_submit_ms`：CPU 实际提交 GEMM 的时间；
- `finish_ms`：该 event 完成时间；
- `compute_ms`：CUDA event 测得的 GEMM compute 时间；
- `ready_lag_ms`：实际提交时间比计划 ready time 晚多少；
- `gemms_per_ready`：每次 ready 后执行几个 GEMM。

分析重点：

```text
1. low profile 下，各 GPU 的 finish/event rate 应接近；
2. high profile 下，slow GPU 的 ready interval 更长，event rate 更低；
3. compute_ms 应基本不随 profile 改变，因为硬件没有被降频；
4. 如果 compute_ms 明显漂移，说明实验环境还有真实 GPU 干扰，需要记录 clock/power/temp 辅助解释。
```

## 5. 与 GEM power cap 方案的区别

GEM：

```text
power cap -> real throughput change -> target variability profile
```

本实验：

```text
target variability profile -> ready-time interval change -> producer-side straggler
```

因此本文档建议论文中使用如下措辞：

```text
We emulate GPU throughput variability at the producer side by injecting ready-time skew according to normalized throughput profiles derived from GEM and Not All GPUs Are Created Equal. This is a software-level profile-driven simulation, not a hardware-level power-cap emulation.
```

