# Perseus: Reducing Energy Bloat in Large Model Training - Variability Notes

链接：[arXiv:2312.06902](https://arxiv.org/abs/2312.06902)

## 1. 这篇文章和本项目的关系

Perseus 不是一篇“真实 GPU variability distribution profiling”论文。它不统计大规模集群中同 SKU GPU 的 throughput 分布，也不直接给 L40 / A6000 的 variability profile。

它对本项目最有价值的地方是：

- 把 straggler 表示为一个明确的 slowdown factor：`T' / T`；
- 在实验中使用 `1.05, 1.1, 1.2, 1.3, 1.4, 1.5` 作为 straggler slowdown 档位；
- 使用 GPU SM frequency control 作为 slowdown / time-energy scheduling 的 actuator；
- 明确讨论 synchronous data-parallel / pipeline training 中，非 straggler pipeline 会等待慢 pipeline；
- 它的建模方式可以迁移到本项目的 ready-time injection：

```text
Perseus: straggler iteration time T' = slowdown_factor * normal iteration time T
本项目: producer ready interval T_i = slowdown_factor_i * baseline ready interval T
```

因此，Perseus 更适合作为“如何用 profile / slowdown factor 做系统实验”的参考，而不是“真实 GPU variability 比例从哪里来”的参考。

## 2. 文章核心问题

大模型训练中，多个 pipeline 以同步方式训练。一个 iteration 结束时，各 pipeline 需要同步梯度。如果某个 pipeline 变慢，其他 pipeline 即使提前完成，也必须等待它。

Perseus 把这种等待造成的能耗浪费称为 extrinsic energy bloat。

简化逻辑：

```text
多个 pipeline 同步训练
-> 一个 pipeline 变成 straggler
-> 其他 pipeline 提前完成也无法进入下一轮
-> 快 pipeline 在等待中浪费能量
-> Perseus 让快 pipeline 降频，刚好慢到不超过 straggler
```

这和本项目的同步/异步推理问题有相似结构：

```text
同步系统:
GPU throughput / ready time 不一致
-> 快 GPU 等慢 GPU
-> straggler 降低整体 throughput

异步系统:
ready 的数据可以先处理
-> 不必所有 GPU 严格等齐
-> 更能吸收 variability
```

## 3. 两类 energy bloat

### 3.1 Intrinsic energy bloat

来源：

- pipeline 内部不同 stage 的计算量不完全均衡；
- 一些 forward / backward computation 不在 critical path 上；
- 这些非关键计算即使跑慢一点，也不会增加 iteration time。

文章用 A100 上的 stage imbalance ratio 说明完美 pipeline balance 很难。

Table 1 中部分 imbalance ratio：

| Model | 参数量 | 4 stages | 8 stages |
| --- | ---: | ---: | ---: |
| GPT-3 | 3B | 1.13 | 1.25 |
| GPT-3 | 7B | 1.11 | 1.23 |
| GPT-3 | 13B | 1.08 | 1.17 |
| GPT-3 | 175B | 1.02 | 1.03 |
| Bloom | 3B | 1.13 | 1.25 |
| Bloom | 7B | 1.13 | 1.25 |
| Bloom | 176B | 1.05 | 1.10 |
| BERT | 0.1B | 1.33 | 2.00 |
| BERT | 0.3B | 1.17 | 1.33 |
| T5 | 0.2B | 1.19 | 1.50 |
| T5 | 0.7B | 1.05 | 1.11 |
| T5 | 2.9B | 1.06 | 1.16 |
| Wide-ResNet50 | 0.8B | 1.23 | 1.46 |
| Wide-ResNet101 | 1.5B | 1.09 | 1.25 |

注意：

- 这个 ratio 是 pipeline stage forward latency 的 longest / shortest；
- `1.00` 表示完美均衡；
- 这不是 GPU variability，而是 model partition / stage workload imbalance。

对本项目意义：

- 它提醒我们要区分两件事：

```text
load imbalance: 不同 GPU / stage 分到的工作量不同
hardware variability: 工作量相同，但 GPU throughput 不同
```

本项目关注后者，但实验系统里可能同时存在前者。

### 3.2 Extrinsic energy bloat

来源：

- 多个 data-parallel pipeline 同步训练；
- 一个或多个 pipeline 变慢；
- 其他 pipeline 必须等 straggler。

Perseus 关心的是已知/可预期 straggler，例如：

- datacenter power / thermal throttling；
- non-compute bottlenecks；
- fault-tolerant planning；
- infrastructure-created straggler。

原文提到：thermal or power throttling in datacenter can result in `10-50% slowdown`。

对本项目意义：

- 这是最接近 ready-time 方案的部分；
- 它把 straggler 看成一个持续一段时间的、可被系统知道的 slowdown；
- 本项目也可以把某些 GPU 的 ready interval 固定拉长，模拟 persistent producer variability。

## 4. Straggler slowdown 建模

Perseus 用：

```text
T' / T
```

表示 straggler slowdown。

其中：

- `T`：正常 pipeline iteration time；
- `T'`：straggler pipeline iteration time；
- `T'/T = 1.1` 表示 straggler 慢 `10%`；
- `T'/T = 1.2` 表示 straggler 慢 `20%`。

Table 4 使用的 slowdown factor：

```text
1.05, 1.1, 1.2, 1.3, 1.4, 1.5
```

这组数值对本项目很有用，因为它可以直接变成 ready-time profile：

| Perseus `T'/T` | 含义 | 本项目 ready interval |
| ---: | --- | --- |
| 1.05 | 慢 5% | `T_i = 1.05 * T_base` |
| 1.10 | 慢 10% | `T_i = 1.10 * T_base` |
| 1.20 | 慢 20% | `T_i = 1.20 * T_base` |
| 1.30 | 慢 30% | `T_i = 1.30 * T_base` |
| 1.40 | 慢 40% | `T_i = 1.40 * T_base` |
| 1.50 | 慢 50% | `T_i = 1.50 * T_base` |

和 normalized throughput 的换算：

```text
throughput_ratio = 1 / slowdown_factor
```

例如：

| slowdown factor | normalized throughput |
| ---: | ---: |
| 1.05 | 0.952 |
| 1.10 | 0.909 |
| 1.15 | 0.870 |
| 1.20 | 0.833 |
| 1.30 | 0.769 |
| 1.40 | 0.714 |
| 1.50 | 0.667 |

注意：

- GEM high profile 中的 `0.88` throughput 大约对应 slowdown `1 / 0.88 = 1.136`；
- 因此 Perseus 的 `1.1` 和 `1.15` 与 GEM 的 high profile 很接近；
- Perseus 的 `1.2+` 更适合作为 stress setting。

## 5. Perseus 如何控制速度

Perseus 通过 NVIDIA GPU 的 SM frequency control 控制 GPU computation speed。

关键点：

- GPU SM frequency 可通过 NVML 设置；
- 论文中说设置开销约 `10ms`；
- 锁定 GPU frequency 可以让 computation latency 更 deterministic；
- 客户端有 asynchronous frequency controller，不阻塞主训练进程；
- 在 forward / backward computation 开始前调用 `set_speed(type)`。

Table 2 的关键 API：

| API | 作用 |
| --- | --- |
| `profiler.begin(type)` | 开始 profile 某类 computation |
| `profiler.end(type)` | 记录该 computation 的 time / energy |
| `controller.set_speed(type)` | 按计划设置硬件执行速度 |
| `server.set_straggler(id, delay, degree)` | 通知系统某 accelerator 将成为 straggler，degree 表示 slowdown |

对本项目意义：

- `set_straggler(id, delay, degree)` 这个抽象非常接近 ready-time injection；
- 它说明可以把 straggler degree 当成系统输入；
- 但 Perseus 的 actuator 是 frequency control，本项目可以用 ready-time delay 作为 software-level actuator。

## 6. Profiling 方法

Perseus 需要先 profile 每类 computation 在不同 GPU frequency 下的 time-energy behavior。

原文方法：

- 在训练 job 开始时进行 in vivo profiling；
- 每个 supported GPU frequency 都 profile；
- frequency 从最高到最低依次测试；
- 每个 frequency profile 约 `5` 个 iteration；
- 如果更低 frequency 同时带来更长 time 和更高 energy，则停止，因为这些点严格劣于更高 frequency；
- 额外 profile `P_blocking`，即 GPU 阻塞在通信时的 power。

对本项目意义：

- 如果以后做 clock cap / power cap 硬件实验，也应采用类似 profile 表：

```text
frequency or cap -> latency / throughput / power / energy
```

- 如果只做 ready-time injection，则不需要真实频率控制，但仍需要说明 target profile 来自文献或本地 profiling。

## 7. 实验平台与 workload

### 7.1 真实 GPU testbed

Perseus 使用两个 4-GPU testbed：

| GPU | 节点配置 | 频率范围 |
| --- | --- | --- |
| NVIDIA A40-48G | AMD EPYC 7513, 512GB DRAM, 4x A40 | `210-1740MHz` |
| NVIDIA A100-80G PCIe | 2x Intel Xeon Platinum 8380, 512GB DRAM, 4x A100 | `210-1410MHz` |

### 7.2 Workload

真实 testbed workload：

- GPT-3；
- Bloom；
- BERT；
- T5；
- Wide-ResNet。

参数规模：

- testbed 上使用 `1.3B` 到 `6.7B` 级别模型；
- large-scale emulation 扩展到 `175B / 176B`。

### 7.3 Evaluation metrics

Perseus 报告：

- GPU energy reduction；
- training iteration slowdown；
- 相对于所有 GPU 都使用 maximum frequency 的 baseline。

## 8. 真实实验结果：无 straggler

Table 3 研究 intrinsic energy bloat，即没有外部 straggler，仅利用 pipeline 内部 slack 降频。

### 8.1 A100, 4-stage pipeline

| Model | Perseus energy saving | Perseus slowdown |
| --- | ---: | ---: |
| GPT-3 1.3B | 13.2% | 0.1% |
| BERT 1.3B | 12.9% | 0.5% |
| T5 3B | 10.6% | 1.3% |
| Bloom 3B | 11.7% | 0.2% |
| Wide-ResNet 1.5B | 3.2% | 2.3% |

### 8.2 A40, 8-stage pipeline

| Model | Perseus energy saving | Perseus slowdown |
| --- | ---: | ---: |
| GPT-3 2.7B | 21.1% | 0.2% |
| BERT 1.3B | 15.7% | 0.0% |
| T5 3B | 28.5% | 0.0% |
| Bloom 3B | 22.4% | 0.0% |
| Wide-ResNet 1.5B | 20.4% | 0.2% |

解释：

- A40 的 dynamic clock frequency range `210-1740MHz` 大于 A100 PCIe 的 `210-1410MHz`；
- 因此 A40 上降频带来的 time/energy 调节空间更大；
- A100 的节能幅度相对小。

对本项目意义：

- clock/frequency actuator 的效果依赖 GPU SKU；
- 不能把 A100/A40 的 clock 数值直接迁移到 RTX A6000；
- 但“frequency control 可以制造可预测 latency 变化”这个思想可借鉴。

## 9. 真实实验结果：有 straggler

Table 4 研究 extrinsic energy bloat。给定 straggler slowdown `T'/T`，Perseus 让 non-straggler pipeline 降频，目标是：

```text
T_opt = min(T*, T')
```

也就是：

- 如果 straggler 只是 moderate slowdown，就把 non-straggler pipeline 慢到刚好接近 straggler；
- 如果 straggler 非常慢，non-straggler 不会无限继续降频，因为超过最低能耗点后反而浪费能量。

### 9.1 A100, 4-stage pipeline

Perseus energy saving under different straggler slowdowns：

| Model | 1.05 | 1.1 | 1.2 | 1.3 | 1.4 | 1.5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GPT-3 1.3B | 14.7% | 15.9% | 15.5% | 15.0% | 14.6% | 14.3% |
| Bloom 3B | 13.6% | 15.6% | 15.2% | 14.7% | 14.3% | 14.0% |
| BERT 1.3B | 14.9% | 16.9% | 16.4% | 15.9% | 15.5% | 15.0% |
| T5 3B | 15.3% | 18.0% | 17.9% | 17.4% | 16.9% | 16.5% |
| Wide-ResNet 1.5B | 9.4% | 12.7% | 12.6% | 12.3% | 12.0% | 11.6% |

### 9.2 A40, 8-stage pipeline

Perseus energy saving under different straggler slowdowns：

| Model | 1.05 | 1.1 | 1.2 | 1.3 | 1.4 | 1.5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GPT-3 2.7B | 24.5% | 26.0% | 25.9% | 25.2% | 24.6% | 24.0% |
| Bloom 3B | 25.5% | 26.4% | 25.9% | 25.2% | 24.6% | 24.0% |
| BERT 1.3B | 20.0% | 22.6% | 24.1% | 23.4% | 22.8% | 22.2% |
| T5 3B | 27.9% | 27.3% | 26.2% | 25.2% | 24.3% | 23.4% |
| Wide-ResNet 1.5B | 24.3% | 26.2% | 26.3% | 25.7% | 25.0% | 24.4% |

关键观察：

- energy saving 通常在 moderate straggler 附近达到峰值；
- A100 上平均 `1.1` slowdown 左右即可充分利用潜在节能；
- A40 上平均 `1.15` slowdown 左右即可充分利用潜在节能；
- 这两个数值非常适合支撑本项目的 `10%-15%` slowdown 主实验档。

## 10. 大规模 emulation

Perseus 没有真实运行 GPT-3 175B / Bloom 176B 大规模训练，而是使用 fine-grained profiling 支撑 emulation。

emulation 设置：

- 模型：GPT-3 175B、Bloom 176B；
- GPU：A100 SXM / A40；
- pipeline：tensor parallel degree `8`，pipeline stages `8`；
- 使用 strong scaling，保持 global batch size constant；
- 变化 GPU 数量和 pipeline 数量；
- straggler slowdown 示例：`1.2`；
- Figure 7 使用 `1024 GPUs` 和 slowdown `1.2`；
- Figure 8 扫描不同 `T'/T`。

结果：

- Perseus 在大规模 emulation 中最多约 `30%` energy saving；
- emulation trend 与真实 testbed 实验一致；
- 作者认为 emulator 低估实际 savings：
  - frontier 左端平均低估 `18.6%`；
  - 右端平均低估 `21.7%`。

对本项目意义：

- 它提供了一个合法的论文先例：用小规模 profile 支撑大规模系统级 emulation；
- 但注意它 emulation 的目标是 energy scheduling，不是 GPU variability distribution；
- 我们可以借鉴“profile-driven emulation”的方法，而不是照搬它的 energy savings 结果。

## 11. 与 ready-time injection 的映射

Perseus 的变量：

```text
straggler degree = T' / T
```

本项目可以映射为：

```text
ready_interval_i = baseline_ready_interval * slowdown_factor_i
```

例如 baseline producer 每 `10ms` 产生一次 ready data：

| GPU | slowdown | ready interval |
| --- | ---: | ---: |
| GPU0 | 1.00 | 10.0 ms |
| GPU1 | 1.05 | 10.5 ms |
| GPU2 | 1.10 | 11.0 ms |
| GPU3 | 1.15 | 11.5 ms |
| GPU4 | 1.20 | 12.0 ms |
| GPU5 | 1.30 | 13.0 ms |

如果使用 normalized throughput profile：

```text
ready_interval_i = baseline_ready_interval / throughput_ratio_i
```

例如 GEM high 中 slow GPU throughput ratio `0.88`：

```text
ready_interval = 10ms / 0.88 = 11.36ms
slowdown_factor = 1.136
```

## 12. 对本项目 profile 设计的建议

Perseus 可以支撑如下 slowdown 档位：

| 档位 | slowdown factor | normalized throughput | 依据 |
| --- | ---: | ---: | --- |
| Low | 1.00-1.02 | 1.00-0.98 | baseline / tiny noise |
| Moderate | 1.05-1.10 | 0.95-0.91 | Perseus Table 4 使用 1.05/1.1；Not All / BERT 约 8% |
| High | 1.10-1.15 | 0.91-0.87 | Perseus A100/A40 平均 1.1/1.15；GEM high 约 0.88 |
| Stress | 1.20+ | 0.83 以下 | Perseus large-scale emulation 使用 1.2；更高只作压力测试 |

推荐 6-GPU ready-time profile：

```text
Low:
slowdown = [1.00, 1.00, 1.00, 1.00, 1.00, 1.00]

Moderate:
slowdown = [1.00, 1.03, 1.05, 1.07, 1.10, 1.12]

High:
slowdown = [1.00, 1.00, 1.00, 1.00, 1.00, 1.136]

Stress:
slowdown = [1.00, 1.00, 1.05, 1.10, 1.20, 1.30]
```

对应 normalized throughput：

```text
Low:
[1.00, 1.00, 1.00, 1.00, 1.00, 1.00]

Moderate:
[1.00, 0.971, 0.952, 0.935, 0.909, 0.893]

High:
[1.00, 1.00, 1.00, 1.00, 1.00, 0.88]

Stress:
[1.00, 1.00, 0.952, 0.909, 0.833, 0.769]
```

其中：

- High 的 `1.136 / 0.88` 主要来自 GEM；
- Moderate 的 `1.05-1.12` 可由 Perseus + Not All + BERT 支撑；
- Stress 的 `1.20+` 可由 Perseus 表 4 和 large-scale emulation 支撑，但不要作为真实 GPU variability 的主结论。

## 13. 与 power cap / clock cap 的关系

Perseus 支撑的是：

```text
frequency cap / SM clock control 可以作为改变 GPU computation time 的 actuator
```

但它不直接证明：

```text
power cap 在 RTX A6000 上能稳定制造某个 slowdown profile
```

原因：

- Perseus 用的是 A100/A40；
- control knob 是 SM frequency，不是 power cap；
- workload 是 large model training，不是本项目的异步 inference；
- GPU SKU 不同，clock-frequency/latency 曲线不可直接迁移。

因此本项目中应这样使用 Perseus：

- 作为 slowdown factor / profile-driven simulation 的方法依据；
- 作为 clock cap 可能有效的补充依据；
- 不作为 A6000 power cap 数值来源。

## 14. 可以直接引用/改写的表述

英文：

```text
Perseus models persistent stragglers using a slowdown degree T'/T and evaluates slowdown factors from 1.05 to 1.5. Although Perseus targets energy reduction in synchronous large-model training rather than GPU variability profiling, its slowdown-factor abstraction provides a useful precedent for our ready-time based emulation. We map a slowdown factor s to a producer ready interval of s times the baseline interval, or equivalently to a normalized throughput of 1/s.
```

中文：

```text
Perseus 并不测真实 GPU variability 分布，而是假设系统已知 straggler 的 slowdown degree，并据此调节非 straggler pipeline 的频率以减少等待能耗。它的 T'/T slowdown 建模非常适合迁移到本项目的 ready-time injection：若某 GPU 的 slowdown factor 为 s，则其 producer ready interval 设置为 baseline 的 s 倍，等价 throughput ratio 为 1/s。
```

## 15. 和其他论文的分工

| 论文 | 在本项目中承担的角色 |
| --- | --- |
| GEM | 最接近 LLM inference 的真实 variability profile 来源，尤其 high profile 约 `0.88` throughput |
| Not All GPUs Are Created Equal | 证明同 SKU GPU variability 广泛存在且稳定；提供 `7%-9%` 常见 variation 和 `22%` 上界 |
| Perseus | 提供 `T'/T` slowdown-factor 实验抽象，支撑 ready-time injection 档位 |
| POLCA / Ref38 | 支撑 power/clock cap 可以改变 GPU performance，但不能直接迁移 cap 数值 |

