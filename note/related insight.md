# Not All GPUs Are Created Equal 相关工作调研笔记

本文针对 `paper/方案参考/Not All GPUs Are Created Equal.pdf` 中 Section II-A 的相关工作段落，整理其中先前研究对本项目的利用价值。

原文相关段落：

```text
However, less work has examined how GPU PM and manufacturing variability affect applications. Coplin, et al. [37] and Jiao, et al. [38] demonstrated that memory- and compute-bound GPU workloads exhibit significant differences in performance and energy for a variety of configurations. Jiao, et al. also found that increasing frequency often increased both power consumption and performance in Fermi-class GPUs. Moreover, they demonstrated that GPUs utilize dynamic voltage and frequency scaling (DVFS) to help stay within their power limit. However, both studies were conducted on GPUs several generations older than the ones in use today and focus on performance variability for a single-GPU workstation. Similarly, Scogland, et al. examined how LINPACK's performance varied for CPU clusters and AMD GPUs [30]. However, this study was done in 2015, only used a single benchmark, and motivates the need for a more in-depth study of GPU variability. Thus, while these papers are a useful foundation, characterization is needed to determine the impact of PM on modern GPU-rich systems for representative workloads. Other recent work has also examined how the Titan supercomputer's thousands of GPUs behaved over the machine's lifetime [39]. However, this work focused on issues like reliability, and did not investigate the impact of PM.
```

## 1. 对本项目最有用的结论

| 引用 | 研究对象 | 是否给出可直接复用的 GPU variability profile | 对本项目的利用价值 |
| --- | --- | --- | --- |
| Not All GPUs Are Created Equal | 12 到 27648 张 GPU 的真实 HPC/超算集群 | 是，给出真实 runtime/power/frequency/temperature variation | 作为主要证据：同 SKU GPU 在真实集群中存在约 `8%` 平均 performance variation、最高约 `22%`，outlier 可到 median 的 `1.5x` 慢 |
| [30] Scogland et al., SC 2015 | Green500/Top500/EEHPCWG 大规模功耗测量，含 CPU clusters 与 AMD GPUs 的 LINPACK | 部分有用，但 workload 单一 | 支撑“大规模节点之间 power/performance measurement 本身存在 variability”；可作为 Not All 的前置证据，不建议直接拿 profile |
| [37] Coplin & Burtscher, IPDPSW 2016 | GPGPU benchmark programs 的 energy/power/performance | 不给集群分布；是单机/workload 层面 | 支撑不同 GPU workload 对 power/performance 的敏感性不同；说明用 GEMM/producer kernel 做 calibration 时必须固定 workload |
| [38] Jiao et al., GreenCom 2010 | GPU computational kernels 的 power/performance/frequency | 不给现代 GPU 集群分布；GPU 代际较老 | 支撑 frequency/power 对 throughput 有因果影响；可作为 power cap / clock cap actuator 的早期依据 |
| [39] Ostrouchov et al., SC 2020 | Titan 超算 GPU lifetime / reliability | 不给 PM-induced performance profile | 对本项目价值较低，只能说明大规模 GPU 系统中 GPU 生命周期/可靠性差异值得监测 |
| [24]-[29] CPU/PM variability 工作 | CPU-based HPC / NUMA / power-constrained systems | 不是 GPU profile | 提供第一性原理：制造差异 + TDP/PM 会把功耗差异转换成性能差异；可用于论文背景论证，但不能直接给 A6000 profile |

因此，真正可用于设置本项目实验 profile 的仍然是：

```text
GEM: L40 inference profile, high ~= 12% slow GPU
Not All GPUs: large-scale GPU profile, common variation ~= 8%, max ~= 22%, outlier up to 1.5x
PAL / Perseus / power-cap papers: 5%-20% slowdown 档位合理
```

而这一段相关工作中的 `[30], [37], [38], [39]` 更适合作为“为什么 power/clock/PM 会造成 variability”的支撑，不适合直接拿来作为 6-GPU throughput profile。

## 2. 逐篇整理

### 2.1 [30] Node Variability in Large-Scale Power Measurements

文献信息：

```text
T. Scogland, J. Azose, D. Rohr, S. Rivoire, N. Bates, and D. Hackenberg,
"Node Variability in Large-Scale Power Measurements: Perspectives from the Green500, Top500 and EEHPCWG,"
SC 2015.
DOI: https://doi.org/10.1145/2807591.2807653
```

Not All 对它的引用目的：

- 说明 2015 年已有工作观察到 `LINPACK` 在 CPU clusters 与 AMD GPUs 上的性能/功耗测量差异；
- 但 Not All 明确指出该工作 `only used a single benchmark`，因此不足以说明现代 GPU-rich 系统在多 workload 下的 PM-induced variability。

对本项目的价值：

- 可用于写背景：大规模系统中“节点间 variability”并不是 LLM/MoE 特有现象；
- 不建议直接复用其中的 profile，因为 workload 是 LINPACK，且 GPU 部分不是现代 L40/A6000/H100/H200；
- 若论文需要引用“power measurement / large-scale measurement methodology”，这篇比它的具体数值更有价值。

### 2.2 [37] Energy, Power, and Performance Characterization of GPGPU Benchmark Programs

文献信息：

```text
J. Coplin and M. Burtscher,
"Energy, Power, and Performance Characterization of GPGPU Benchmark Programs,"
IPDPSW 2016, pp. 1190-1199.
DOI: https://doi.org/10.1109/IPDPSW.2016.164
```

Not All 对它的引用目的：

- 原文说 `[37]` 和 `[38]` 证明 memory-bound 与 compute-bound GPU workloads 在不同配置下会表现出明显不同的 performance/energy；
- 但它们是较老 GPU、单 GPU workstation 视角，不是现代大规模 GPU 集群 profile。

对本项目的价值：

- 支撑“profile 不能脱离 workload”：GEMM、attention、FFN、producer kernel 的 power/clock 敏感性可能不同；
- 支撑我们做最小 GEMM kernel 时，应该明确它只是 compute-heavy calibration，不等价于完整异步推理；
- 可用于解释为什么 `ready-time injection` 更适合作为系统实验变量：它直接控制 producer arrival/throughput，而不依赖某个 kernel 对 power cap 的敏感性。

不可直接复用：

- 没有给出同 SKU 多 GPU 集群分布；
- 没有可迁移到 RTX A6000 的 power cap -> throughput 曲线。

### 2.3 [38] Power and Performance Characterization of Computational Kernels on the GPU

文献信息：

```text
Y. Jiao, H. Lin, P. Balaji, and W. Feng,
"Power and Performance Characterization of Computational Kernels on the GPU,"
GreenCom/CPSCom 2010, pp. 221-228.
```

Not All 对它的引用目的：

- 这篇展示 increasing frequency 往往同时增加 power consumption 与 performance；
- 还展示 GPU 使用 DVFS 来保持在 power limit 内；
- 因此它是 GPU PM/DVFS 会影响应用性能的早期证据。

对本项目的价值：

- 可作为 power cap / clock cap 方案的基础依据：改变频率/功耗约束确实可能改变 kernel throughput；
- 支撑我们记录 `power, clock, temp, latency/throughput` 四类指标，而不是只看 runtime；
- 与 POLCA / Perseus 一起说明：如果有权限，clock cap 通常是比 power cap 更直接的 actuator。

不可直接复用：

- Fermi-class GPU 与 RTX A6000 代际差距很大；
- 该文没有给现代 LLM inference 或同 SKU GPU 集群分布；
- 不能从这篇直接推出 A6000 的 100W/150W/200W/300W 对应 throughput。

### 2.4 [39] GPU Lifetimes on Titan Supercomputer

文献信息：

```text
G. Ostrouchov, D. Maxwell, R. A. Ashraf, C. Engelmann, M. Shankar, and J. H. Rogers,
"GPU Lifetimes on Titan Supercomputer: Survival Analysis and Reliability,"
SC 2020.
```

Not All 对它的引用目的：

- 说明有人研究过 Titan 超算中数千张 GPU 在生命周期内的行为；
- 但 Not All 明确指出这篇关注 reliability/lifetime，而不是 PM 对 performance 的影响。

对本项目的价值：

- 仅适合背景：大规模 GPU 集群中 GPU 个体差异和长期状态值得关注；
- 不适合用来设计 variability profile；
- 不支持 power cap / clock cap / ready-time simulation 的具体数值。

### 2.5 [24]-[29] CPU power-management / manufacturing variability 工作

这些引用不是 GPU profile，但它们解释了 Not All 的理论前提：

```text
large-scale systems are power-constrained
-> same-SKU chips still have manufacturing variability
-> older systems may expose variability as power consumption difference
-> newer power-capped systems may expose variability as performance difference
```

其中尤其相关的是：

| 引用 | 主题 | 对本项目的意义 |
| --- | --- | --- |
| [25] Runtime-Guided Mitigation of Manufacturing Variability in Power-Constrained Multi-Socket NUMA Nodes | power-constrained NUMA 节点中制造差异导致 runtime 差异 | 支撑“同型号设备在 power constraint 下会产生性能差异” |
| [26] Power Efficient Job Scheduling by Predicting the Impact of Processor Manufacturing Variability | 预测 manufacturing variability 对 job scheduling 的影响 | 支撑 profile-driven scheduling 思路 |
| [27] Analyzing and Mitigating the Impact of Manufacturing Variability in Power-Constrained Supercomputing | power-constrained supercomputing 的制造差异分析与缓解 | 支撑“变异不是 transient noise，而是可 profile 的系统属性” |
| [29] Understanding the causes of performance variability in HPC workloads | HPC workload performance variability 的早期分析 | 背景引用，可说明 variability 会破坏同步并行效率 |

对本项目的使用方式：

- 可以写在 introduction / related work：CPU/HPC 已经长期观察到 PM 与 manufacturing variability 会造成 load imbalance；
- 不能把它们的 CPU 数值直接迁移到 GPU；
- 对实验设计的启发是：应采用 `profile -> normalized slowdown -> scheduling/simulation` 的结构，而不是只报告单次 runtime。

## 3. 对当前实验设计的直接启发

### 3.1 profile 数值应继续以 GPU 论文为主

这段相关工作不能替代 GEM / Not All / PAL 的 GPU profile。最合理的取值仍然是：

```text
Low:      0%-2% variability
Moderate: 5%-12% variability
High:     单 straggler 约 12%-15% 慢
Stress:   20% 或更高，仅作为压力实验
```

### 3.2 power/clock cap 只应视为 actuator，不应视为 profile 来源

`[37]` 和 `[38]` 说明 power/frequency 会影响 GPU kernel performance，但没有给出现代 A6000 的可复用曲线。因此：

- 如果做 hardware emulation：必须在 A6000 上本地校准 `cap -> throughput`；
- 如果做系统方案验证：可用 ready-time injection 直接实现 normalized profile；
- 若没有 sudo 权限，power cap 方案不应作为主路径。

### 3.3 本项目可以这样引用这段相关工作

可写成：

```text
Prior CPU-side studies have shown that manufacturing variability and power-management policies can turn a nominally homogeneous cluster into a performance-heterogeneous one under power constraints. Earlier GPU studies further show that GPU kernels react differently to power/frequency settings, and that DVFS affects performance under power limits. However, these works either focus on CPU systems, single-GPU workstations, old GPU generations, or reliability rather than modern GPU-rich inference workloads. Therefore, we use modern GPU profiling results such as GEM and Not All GPUs Are Created Equal to choose normalized variability profiles, and treat power/clock/ready-time control only as mechanisms to emulate those profiles.
```

中文解释：

```text
这些相关工作证明了“PM/制造差异会导致性能异质性”这个机制是合理的；
但它们本身不是我们 6-GPU profile 的主要数据来源。
profile 数值应来自 GEM、Not All GPUs Are Created Equal、PAL 等现代 GPU profiling 工作；
power cap / clock cap / ready-time 只是复现或模拟这些 profile 的手段。
```

