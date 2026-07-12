# GPU Variability Distribution 与模拟方法文献调研

本文档围绕当前实验问题整理：

1. 现有论文中 GPU variability 分布是如何 profile 得到的？
2. 论文中如何实验模拟这种 variability？
3. 机器型号、集群规模、workload、profile 数值是什么？
4. 这些 profile 是否可以直接迁移到 RTX A6000 / 6-GPU 异步推理实验？

结论先行：

- GEM 的 L40 profile 是最贴近 LLM inference 的 target distribution。
- 多篇论文中的“可用 slowdown / variability 档位”集中在 `5%-20%`，其中 `10%-15%` 最适合作为主实验档。
- 具体 power cap / clock cap 数值不可跨 GPU SKU 直接复用。
- 对 RTX A6000，若做 hardware-level emulation，必须本地 calibration。
- 若只做异步系统级模拟，ready-time injection 可以直接复用文献中的 normalized throughput profile。

## 0. 可用结论总表

| 论文 / 来源 | GPU 与规模 | 如何得到 profile / 实验数据 | 关键 variability / slowdown 数据 | 如何模拟或控制 | 对本项目的可用结论 |
| --- | --- | --- | --- | --- | --- |
| [GEM](https://arxiv.org/abs/2605.19945) | 128x NVIDIA L40 profile；4x H200 emulation | 在 16 个 8xL40 节点上跑 LLM inference，统计 per-GPU throughput / TPOT；再在 4x H200 上扫 `power cap -> throughput` 反查 cap | fastest vs slowest gap `27.7%`；fastest 约 `+10.8%/+11%`；slowest 约 `-12%/-13.23%`；High 为单 straggler `~12%` 慢 | H200 power cap：Low `600/600/600/600`，Moderate `418/444/480/600`，High `418/600/600/600` | 最贴近 LLM inference，可直接借 `~12%` slow GPU 作为 high profile；不能借 H200 watt；moderate 中间 throughput vector 未公开 |
| [Not All GPUs Are Created Equal](https://arxiv.org/abs/2208.11035) | CloudLab 12x V100；Longhorn 416x V100；Frontera 360x RTX 5000；Vortex 216x V100；Summit 27648x V100；Corona 328x MI60 | 在真实大规模集群上跑 SGEMM、ResNet-50、BERT、LAMMPS、PageRank，统计 normalized runtime / power / frequency / temperature | 平均 variation 约 `8%`，最大约 `22%`；Longhorn SGEMM `9%`；Summit SGEMM `8%`；outlier 可到 median 的 `1.5x` 慢；PageRank 约 `1%` | 不模拟，只测真实分布 | 支撑 `5%-10%` 常见档，`15%-20%` stress 档；说明 profile 与 workload 强相关 |
| [PAL](https://arxiv.org/abs/2408.11919) | TACC Longhorn / Frontera；64-GPU Frontera testbed；Frontera 总 360x RTX 5000 | 对每个 application 在每张 GPU 上运行，execution time normalize 到 median，得到 PM-Score | compute-bound ResNet-50 约 `22%` geomean variability，极端可到 `3.5x`；PageRank 约 `1%` | 不注入，使用 PM-Score 做 variability-aware scheduling | 支撑 per-workload profile 思路；ready-time profile 可类比 PM-Score；不建议从单一 GEMM profile 泛化 |
| [Lit Silicon](https://arxiv.org/abs/2511.09861) | 单节点 8x AMD MI300X | Llama 3.1 8B training；profile temperature、frequency、kernel duration、communication overlap | 热/频率不均导致节点内 straggler；优化最多 `6%` performance、`4%` power improvement | 不模拟，分析真实 thermal/frequency-induced straggling，并提出 power/frequency 调整 | 支撑记录 temp/clock/power；不直接给可迁移 throughput profile |
| [POLCA [33]](https://arxiv.org/abs/2308.12908) | 8x A100-40GB DGX；8x A100-80GB DGX | LLM inference/training；DCGM 100ms 采样；扫 power cap 和 SM clock | A100 power cap `100W-400W`；SM clock `0.2-1.4GHz`；实验扫 `325W-400W`、`1.1-1.4GHz`；frequency cap 可降 peak power `22%` 且性能影响约 `10%` | power cap / frequency cap；指出 power cap reactive，frequency cap 更可控 | 支撑 power/clock 是有效 actuator；不能复用 A100 cap 到 A6000；倾向 clock cap 比 power cap 稳 |
| [GPU Power Capping for CNN Training [38]](https://doi.org/10.1007/978-3-031-08751-6_48) | 8x Quadro RTX 6000；8x Tesla V100-SXM2 | CNN training；NVML 设置 power limit；全 power range 以 `5W` 步长扫描；每档 5 次；记录 execution time / energy | RTX 6000 EDP 下 performance loss `4.5%-15.4%`；RTX 6000 EDS(k=2) `4.5%-13.8%`；V100 EDP `13%-21%`；V100 EDS(k=2) `4.5%-13.8%` | power cap sweep | 强支撑 `5%-20%` 可实现；RTX 6000 接近但不是 A6000，不能直接借 watt；A6000 仍需校准 |
| [Perseus [39]](https://arxiv.org/abs/2312.06902) | 4x A40-48G；4x A100-80G PCIe；大模型部分 emulation | NVML 设置 SM frequency；profile forward/backward time-energy frontier；用 straggler slowdown factor 做实验变量 | A100 frequency `210-1410MHz`；A40 `210-1740MHz`；slowdown factors `1.05, 1.1, 1.2, 1.3, 1.4, 1.5`；A100 平均 straggler `~1.1`，A40 `~1.15` | frequency control；profile-driven time-energy scheduling | 支撑 `10%/15%/20%` ready-time slowdown 档位；不能复用 A100/A40 clock 到 A6000 |
| [Zeus](https://arxiv.org/abs/2208.06102) | 多种 DNN training job / GPU setting | online exploration-exploitation + just-in-time energy profiling，自动找 job/GPU 配置 | 报告 energy efficiency improvement，不直接给 variability distribution | power/performance profile search | 支撑“必须按 workload/profile 找 sweet spot”，不提供 6-GPU profile |
| [GROMACS Unplugged](https://arxiv.org/abs/2510.06902) | A40、A100、L4、L40 | GROMACS + compute/memory synthetic benchmark；研究 clock frequency 与 power cap 对 performance 的影响 | compute-bound 对频率敏感，memory-bound 可能饱和；power cap 在阈值前性能可稳定 | power cap / frequency sweep | 支撑 cap 效果依赖 workload 和架构；可解释为什么 A6000 不能直接推理 |

**用于本项目的最小推荐：**

```text
Low:      [1.00, 1.00, 1.00, 1.00, 1.00, 1.00]
Moderate: [1.00, 0.97, 0.95, 0.93, 0.90, 0.88]
High:     [1.00, 1.00, 1.00, 1.00, 1.00, 0.88]
Stress:   [1.00, 1.00, 0.95, 0.90, 0.85, 0.80]
```

其中 `0.88` 来自 GEM high profile 的约 `12%` slow GPU；`0.90/0.95` 与多篇 power/clock 论文中的 `5%-15%` performance loss 区间相容；`0.80` 只建议作为 stress test。

## 1. 文献分类

| 类别 | 代表论文 | 回答的问题 |
| --- | --- | --- |
| 真实 GPU variability profiling | GEM, Not All GPUs Are Created Equal, PAL, Lit Silicon | 真实集群/节点中 throughput、runtime、temperature、frequency 差异有多大 |
| Power / clock actuator | POLCA [33], GPU Power Capping [38], Perseus [39], Zeus | power cap / frequency cap 能否制造可控 performance point |
| Profile-driven scheduling / simulation | PAL, Perseus, GEM | 如何把 profile 用于 scheduling、mapping 或模拟 straggler |
| 异步 ready-time 模拟 | 本项目方案，借鉴 GEM/PAL/Perseus 的 profile 思想 | 不改变硬件，直接控制 producer ready time |

## 2. 真实 Variability Profile 来源

### 2.1 GEM

链接：[arXiv:2605.19945](https://arxiv.org/abs/2605.19945)

来源：

- 128x NVIDIA L40；
- 16 个 8xL40 节点；
- LLM inference workload；
- 统计 per-GPU throughput / TPOT。

关键数据：

- fastest vs slowest throughput gap：`27.7%`；
- fastest GPU 比平均 throughput 高约 `10.8% / 11%`；
- slowest GPU 比平均 throughput 低约 `12% / 13.23%`；
- high profile：单个 straggler 约慢 `12%`；
- moderate profile：从 128x L40 throughput distribution 中抽取 `1000` 个 size=4 Monte Carlo samples，再平均 variation。

模拟方式：

- 在 4x H200 上扫 `power cap -> throughput`；
- 反查 target normalized throughput；
- 得到 Table 2 的 H200 cap：

```text
Low:      600 / 600 / 600 / 600
Moderate: 418 / 444 / 480 / 600
High:     418 / 600 / 600 / 600
```

可迁移性：

- 可迁移：`10%-15%` 量级的 normalized throughput profile；
- 不可迁移：H200 的 watt 数值；
- 缺口：moderate profile 的 intermediate throughput vector 没公开。

### 2.2 Not All GPUs Are Created Equal

链接：[arXiv:2208.11035](https://arxiv.org/abs/2208.11035)

来源：

- CloudLab：12x V100；
- Longhorn：416x V100；
- Frontera：360x RTX 5000；
- Vortex：216x V100；
- Summit：27648x V100；
- Corona：328x AMD MI60。

workload：

- SGEMM；
- ResNet-50；
- BERT；
- LAMMPS；
- PageRank。

关键数据：

- 平均 performance variation：约 `8%`；
- 最大平均 variation：约 `22%`；
- outlier：可到 median GPU 的 `1.5x` 慢；
- SGEMM Longhorn：约 `9%`；
- SGEMM Summit：约 `8%`；
- memory-heavy workload 如 PageRank：约 `1%`。

模拟方式：

- 不模拟；
- 真实大规模 profiling。

对本项目意义：

- 支持 `5%-10%` 是常见档；
- 支持 `15%-20%` 作为较强 variation / stress 档；
- 说明 workload 类型会显著影响 variation。

### 2.3 PAL

链接：[arXiv:2408.11919](https://arxiv.org/abs/2408.11919)

来源：

- TACC Longhorn；
- TACC Frontera；
- 物理验证使用 64-GPU Frontera testbed；
- Frontera 总规模：360x NVIDIA Quadro RTX 5000。

profile 方法：

- 对 application 在每张 GPU 上运行；
- 收集 execution time；
- normalize 到 cluster median GPU；
- 得到 PM-Score。

关键概念：

```text
PM-Score = GPU execution time / median GPU execution time
```

例如：

```text
PM-Score = 1.5
```

表示这张 GPU 上的 job 比 median GPU 慢 `50%`。

关键数据：

- ResNet-50 这类 compute-bound workload：约 `22%` geomean variability，极端可到 `3.5x`；
- PageRank：约 `1%`。

模拟方式：

- 不模拟；
- 用真实 profile 做 variability-aware scheduling。

对本项目意义：

- 支持“profile 应按 workload 获取”；
- ready-time profile 可以类比 PM-Score；
- 不建议从单个 GEMM profile 泛化到所有 workload。

### 2.4 Lit Silicon

链接：[arXiv:2511.09861](https://arxiv.org/abs/2511.09861)

来源：

- 8x AMD MI300X 单节点；
- Llama 3.1 8B training；
- profile temperature、frequency、kernel duration、communication overlap。

关键观察：

- 同节点内 hotter / lower-frequency GPU 会成为 straggler；
- thermal imbalance 会与 computation-communication overlap 耦合；
- 优化后最多带来 `6%` performance improvement 和 `4%` power improvement。

模拟方式：

- 不模拟；
- 分析真实节点内 thermal/frequency-induced straggling；
- 提出 node-level power/frequency 调整。

对本项目意义：

- 支持记录 temperature / clock / power；
- 但不直接提供可迁移 throughput profile。

## 3. Power / Clock Cap 模拟方法

### 3.1 POLCA [33]

链接：[arXiv:2308.12908](https://arxiv.org/abs/2308.12908)

硬件：

- 8x A100-40GB DGX；
- 8x A100-80GB DGX。

workload：

- LLM inference；
- LLM training。

实验设置：

- DCGM 100ms 采样；
- A100 power cap range：`100W-400W`；
- SM clock range：`0.2GHz-1.4GHz`；
- 实验扫描：`325W-400W`，`1.1GHz-1.4GHz`。

关键结论：

- power cap 是 reactive；
- frequency cap 更 proactive、更可控；
- training 中 frequency cap 可降低 peak server power 约 `22%`，性能影响约 `10%`；
- power cap 引入更多 performance variability，控制性较弱。

可迁移性：

- 支持 power/clock cap 作为 actuator；
- 不提供可直接给 A6000 使用的 cap 数值。

### 3.2 GPU Power Capping for CNN Training [38]

链接：[DOI:10.1007/978-3-031-08751-6_48](https://doi.org/10.1007/978-3-031-08751-6_48)

硬件：

- 8x NVIDIA Quadro RTX 6000；
- 8x NVIDIA Tesla V100-SXM2-16GB。

workload：

- AlexNet；
- VGG-19；
- Inception V3/V4；
- ResNet50；
- ResNet152。

实验设置：

- 使用 NVML 设置 GPU power limit；
- 采样周期：`0.5s`；
- 全部可用 power limits 用 `5W` 步长扫描；
- 每个 power limit 跑 5 次；
- 记录 execution time 和 energy。

关键数据：

- Quadro RTX 6000：EDP 下 performance loss `4.5%-15.4%`；
- Quadro RTX 6000：EDS(k=2) 下 performance loss `4.5%-13.8%`；
- V100：EDP 下 performance loss `13%-21%`；
- V100：EDS(k=2) 下 performance loss `4.5%-13.8%`。

可迁移性：

- 支持 `5%-20%` 是 power cap 可产生的合理 performance-loss 范围；
- RTX 6000 接近但不等于 RTX A6000，不能直接迁移 watt；
- 需要 A6000 本地扫 curve。

### 3.3 Perseus [39]

链接：[arXiv:2312.06902](https://arxiv.org/abs/2312.06902)

硬件：

- 4x NVIDIA A40-48G；
- 4x NVIDIA A100-80G PCIe；
- 大规模实验用 emulation。

实验设置：

- 使用 NVML 设置 SM frequency；
- 对 forward/backward computation profile time-energy frontier；
- 使用 straggler slowdown factor 作为变量。

关键数据：

- A100 frequency range：`210-1410MHz`；
- A40 frequency range：`210-1740MHz`；
- straggler slowdown factor 覆盖：`1.05, 1.1, 1.2, 1.3, 1.4, 1.5`；
- A100 平均 straggler slowdown 约 `1.1`；
- A40 平均 straggler slowdown 约 `1.15`。

可迁移性：

- 支持 `10%-20%` slowdown 档位；
- 支持 profile-driven control；
- 不提供 A6000 的 frequency-throughput curve。

### 3.4 Zeus

链接：[arXiv:2208.06102](https://arxiv.org/abs/2208.06102)

主题：

- DNN training energy optimization；
- 自动探索 batch size / power limit 等配置；
- 使用 online exploration-exploitation 和 just-in-time energy profiling。

关键意义：

- 支持“不同 workload / GPU setting 需要 profiling，而不是直接套固定值”；
- 说明 power/performance tradeoff 是 job-specific 的。

可迁移性：

- 方法论有用；
- 不提供本项目 6-GPU variability profile。

### 3.5 GROMACS Unplugged

链接：[arXiv:2510.06902](https://arxiv.org/abs/2510.06902)

主题：

- A40、A100、L4、L40；
- GROMACS workload + synthetic compute/memory benchmark；
- 研究 graphics clock frequency 和 power capping 对 performance 的影响。

关键意义：

- 进一步证明 power cap / frequency 的效果强烈依赖 workload；
- compute-bound benchmark 对频率更敏感；
- memory-bound benchmark 可能很快饱和，对 power cap 不敏感。

可迁移性：

- 对理解 L40/A40/A100 的 power/clock 行为有帮助；
- 但 workload 是分子动力学/HPC，不是 LLM inference；
- 不建议直接复用其 profile。

## 4. A6000 是否可以直接推理

目前没有找到可靠公开论文给出：

```text
RTX A6000 power cap -> GEMM / FFN / LLM throughput
```

或：

```text
RTX A6000 clock cap -> throughput
```

的完整曲线。

因此：

- 不应从 H200 的 `418/444/480/600W` 推理 A6000；
- 不应从 A100 的 `325W-400W` 推理 A6000；
- 不应从 RTX 6000 的 power cap optimum 推理 A6000；
- 如果要 hardware-level emulation，A6000 必须本地 calibration。

但可以合理推理：

- `5%-20%` performance skew 是多篇论文中都出现过的合理量级；
- `10%-15%` 是主实验档；
- `20%` 是 stress 档。

## 5. 对 6-GPU 实验的建议

### 5.1 如果做 hardware-level emulation

需要管理员权限：

```text
nvidia-smi -pl
nvidia-smi -lgc
```

最小 calibration：

1. GEMM：测 `cap -> throughput`；
2. FFN-like：测 `cap -> throughput`；
3. 如果两者趋势一致，再用于 Batchless FFN；
4. 反查目标 profile。

目标 profile：

```text
Low:      [1.00, 1.00, 1.00, 1.00, 1.00, 1.00]
Moderate: [1.00, 0.97, 0.95, 0.93, 0.90, 0.88]
High:     [1.00, 1.00, 1.00, 1.00, 1.00, 0.88]
Stress:   [1.00, 1.00, 0.95, 0.90, 0.85, 0.80]
```

### 5.2 如果做 async ready-time simulation

可以直接使用 target profile：

```text
ready_interval_i = baseline_interval / throughput_i
```

例如 baseline 为 `10ms`：

```text
throughput 0.88 -> 11.36ms ready interval
throughput 0.90 -> 11.11ms ready interval
throughput 0.95 -> 10.53ms ready interval
```

该方案不模拟硬件 DVFS，但能模拟异步推理系统真正看到的 producer arrival skew。

## 6. 结论

现有文献支持如下判断：

1. GEM 的 L40 distribution 是合理 target，但不是普遍真理；
2. 多篇论文都支持 `5%-20%` 的 performance variation / slowdown 档位；
3. power cap 和 clock cap 都有效，但 mapping strongly device- and workload-dependent；
4. A6000 不能直接复用 H200/A100/V100/RTX6000 的 cap 数值；
5. 如果没有权限做本地 calibration，ready-time injection 是最合理的系统级模拟方案；
6. 6-GPU 实验建议使用 low / moderate / high / stress 四档 profile。
