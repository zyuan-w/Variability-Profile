# 6-GPU Variability Profile 设计说明

本文档回答当前实验中的核心问题：

1. GEM 中 L40 cluster variability distribution 有没有普遍性和可移植性意义？
2. power cap / clock cap / ready-time injection 是否能有效模拟这种分布？
3. 是否可以直接复用论文里的数据，而不在本地 A6000 上重新统计？
4. 如何在 6 张 GPU 上构造 high / moderate / low variability profile？

## 1. 对 GEM L40 分布的判断

GEM 的 L40 variability distribution 是当前最贴近我们任务的分布，因为它来自 LLM inference，而不是传统 HPC benchmark。

GEM 的关键数据：

- 128x NVIDIA L40；
- fastest vs slowest throughput gap：27.7%；
- fastest GPU 比平均 throughput 高约 10.8% / 11%；
- slowest GPU 比平均 throughput 低约 12% / 13.23%；
- high variability setup：单个 straggler GPU 比其他 GPU 慢约 12%；
- moderate variability setup：从 128x L40 throughput distribution 中抽取 1000 个 size=4 Monte Carlo samples，并平均 variation。

但是 GEM 没有公开：

- 128 张 L40 的原始 per-GPU throughput；
- Monte Carlo 采样结果；
- moderate profile 的 normalized throughput vector；
- Figure 14 的精确 power cap-throughput 表格。

因此，GEM 的 L40 分布有参考意义，但不能严格复现。

## 2. 普遍性与可移植性

### 可以迁移的部分

可以迁移的是 profile 的“比例级别”：

- low：接近无差异；
- moderate：多张 GPU 有小到中等差异；
- high：至少一张明显慢卡，慢约 10%-15%；
- stress：慢约 20%。

这些比例和 GEM / Perseus / power-management 论文中的设置相容。

### 不应直接迁移的部分

不应直接迁移的是具体 power cap 数值：

```text
418W / 444W / 480W / 600W
```

这些是 H200 上通过 Figure 14 反查得到的 cap。A6000 的本地 power limit 是：

```text
100W - 300W
```

因此 H200 的 watt 数值对 A6000 没有直接意义。

### A6000 直接复用公开 profile 的问题

目前没有找到可靠公开论文给出：

```text
RTX A6000 power cap -> GEMM/LLM throughput
```

或：

```text
RTX A6000 clock cap -> throughput
```

的完整曲线。因此，不能严谨地声称“直接复用某篇 A6000 profile 即可”。如果要做硬件级 power/clock 注入，A6000 仍需要本地 calibration。

## 3. 三种模拟方案的可用性

### 方案 A：Power Cap

机制：

```text
power limit -> DVFS / clock adjustment -> throughput change
```

有效性：

- GEM 直接使用该方案；
- [33] / [38] 支撑 power cap 可改变 GPU workload 的 energy-performance tradeoff；
- 对 compute-bound workload，power cap 通常更容易影响 throughput；
- 对 memory-bound 或 decode 类 workload，power cap 可能不触发或效果弱。

限制：

- 本地非 sudo 用户无法执行 `nvidia-smi -pl`；
- A6000 必须重新扫曲线；
- 不能复用 H200 的 418/444/480/600W。

适用结论：

Power cap 是最像 GEM 的方案，但需要管理员权限和本地标定。

### 方案 B：Clock Cap / Clock Lock

机制：

```text
SM clock limit -> compute speed change -> throughput change
```

有效性：

- POLCA 指出 frequency cap 比 power cap 更主动、更可控；
- Perseus 通过 frequency profile 构造 time-energy frontier；
- 对 compute-bound GEMM / FFN-like workload，clock cap 通常比 power cap 更直接。

限制：

- 通常也需要管理员权限；
- A6000 仍需要本地 clock-throughput calibration；
- 对 memory-bound workload 影响可能小于 compute-bound workload。

适用结论：

如果管理员能开放 clock lock，它可能比 power cap 更适合作为硬件级模拟方案。

### 方案 C：Ready-Time Injection

机制：

```text
target throughput profile -> producer interval / ready time -> async arrival skew
```

有效性：

- 对异步推理最直接；
- 不需要 sudo；
- 可以精确复现目标 profile，例如 5% / 10% / 15%；
- 不依赖 A6000 power/clock 曲线。

限制：

- 它不是 hardware-level emulation；
- 不会自然改变 power / clock / temperature；
- 论文中应表述为 profile-driven simulation 或 producer ready-time injection。

适用结论：

这是当前项目最可执行、最可控的主方案。

## 4. 是否可以不在本地 A6000 统计

分两种情况：

### 如果目标是 hardware-level power/clock emulation

不建议跳过本地统计。

原因：

- 不同 GPU SKU 的 power/clock-throughput 曲线差异很大；
- 同一 workload 的 compute-bound / memory-bound 程度会影响 cap 的效果；
- A6000 没有可直接复用的公开曲线；
- H200 / A100 / L40 的 watt 或 clock 不能直接推理 A6000。

最少需要本地测：

```text
power/clock setting -> GEMM/FFN throughput
```

### 如果目标是 async ready-time simulation

可以跳过本地硬件统计。

原因：

- ready-time injection 只需要 target profile；
- target profile 可以来自 GEM 的 L40 分布；
- 我们模拟的是异步系统看到的 producer arrival skew，而不是硬件 DVFS 机制。

推荐写法：

> We use GEM's L40 variability statistics to define target producer-throughput profiles, rather than reusing GEM's H200 power-cap values. Since our system is asynchronous, we inject the corresponding ready-time skew directly.

## 5. 6-GPU Profile 设计

下面给出 6 卡 profile。这里的数值表示 normalized throughput：

```text
1.00 = baseline throughput
0.90 = throughput 降低 10%，理想 latency 增加约 11.1%
```

### Low variability

目标：几乎无差异，用于 baseline。

```text
[1.00, 1.00, 1.00, 1.00, 1.00, 1.00]
```

可选轻微扰动版本：

```text
[1.00, 0.99, 1.00, 0.98, 1.00, 0.99]
```

### Moderate variability

目标：模拟 GEM moderate 的“多档 GPU throughput”，但不强行复现 418/444/480/600W。

推荐 6 卡版本：

```text
[1.00, 0.97, 0.95, 0.93, 0.90, 0.88]
```

更保守版本：

```text
[1.00, 0.98, 0.96, 0.94, 0.92, 0.90]
```

解释：

- 覆盖约 10%-12% 的慢卡范围；
- 与 GEM high 中的 12% straggler 接近；
- 多张卡逐渐变慢，符合 moderate 的“平均采样差异”直觉。

### High variability

目标：一个明显 straggler，接近 GEM high。

推荐：

```text
[1.00, 1.00, 1.00, 1.00, 1.00, 0.88]
```

或：

```text
[1.00, 1.00, 1.00, 1.00, 0.95, 0.88]
```

解释：

- `0.88` 对应 throughput 低约 12%；
- 这是 GEM high 的核心设定；
- 如果想稍强，可用 `0.85`，对应 15% throughput loss。

### Stress profile

目标：不是主结果，只用于压力测试。

```text
[1.00, 1.00, 0.95, 0.90, 0.85, 0.80]
```

解释：

- 覆盖 20% throughput loss；
- 可用于看系统是否在强 skew 下仍稳定；
- 不建议作为主 profile。

## 6. Ready-Time 映射方式

如果 baseline producer interval 是：

```text
T = 10 ms
```

normalized throughput 为 `r`，则 ready interval 可以设为：

```text
T_i = T / r
```

例子：

| Throughput r | Ready interval | Latency/interval 增加 |
| ---: | ---: | ---: |
| 1.00 | 10.00 ms | 0% |
| 0.95 | 10.53 ms | 5.3% |
| 0.90 | 11.11 ms | 11.1% |
| 0.88 | 11.36 ms | 13.6% |
| 0.85 | 11.76 ms | 17.6% |
| 0.80 | 12.50 ms | 25.0% |

因此，高 profile：

```text
[1.00, 1.00, 1.00, 1.00, 1.00, 0.88]
```

对应 ready interval：

```text
[10.00, 10.00, 10.00, 10.00, 10.00, 11.36] ms
```

## 7. 推荐结论

当前最合理的实验路线：

1. 使用 GEM 的 L40 分布作为 target variability 的来源；
2. 不复用 GEM 的 H200 power cap 数值；
3. 如果有权限，再做 A6000 power/clock calibration；
4. 如果没有权限，直接用 ready-time injection 在 6 卡上构造 low / moderate / high；
5. 论文中明确区分：
   - `power/clock cap`：hardware-level emulation；
   - `ready-time injection`：profile-driven asynchronous simulation。

推荐主实验 profile：

```text
Low:      [1.00, 1.00, 1.00, 1.00, 1.00, 1.00]
Moderate: [1.00, 0.97, 0.95, 0.93, 0.90, 0.88]
High:     [1.00, 1.00, 1.00, 1.00, 1.00, 0.88]
```

