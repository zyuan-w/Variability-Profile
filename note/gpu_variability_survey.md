# GEM Power-Cap Variability Minimal Survey

本文档只关注 GEM Section 4.2 中用于说明 power-cap variability emulation 的四个引用：

- `[33]` Characterizing power management opportunities for LLMs in the cloud
- `[38]` GPU power capping for energy-performance trade-offs in training of deep convolutional neural networks for image recognition
- `[39]` Reducing energy bloat in large model training
- `[40]` The Monte Carlo method

当前目标不是重新展开所有 GPU variability 相关论文，而是解释 GEM 这两句话在实验设计中的含义，并给出我们项目最小化可复用的方案。

## 1. GEM 原文中的两类引用

GEM 在 Section 4.2 中有两段关键描述。

第一段：

> "we scale their performance (throughput)"

定位关键词：`Emulating Performance Variability`、`scale their performance`、`prior works [33, 38, 39]`

这句话说明：GEM 只有 4 张 H200，因此没有办法直接复现 128 张 L40 的真实大规模 variability。作者选择用 power cap 改变 GPU throughput，让小规模实验平台表现出类似大规模集群中的快慢差异。

这里引用 `[33, 38, 39]` 的作用主要是支撑：

- power cap / frequency cap 可以作为 GPU performance scaling 的控制手段；
- 改变 power / clock 会影响 throughput、latency、energy；
- 用受控硬件参数构造不同性能点，是系统论文里已有的实验方法。

第二段：

> "1000 Monte Carlo samples"

定位关键词：`1000 Monte Carlo samples`、`size four`、`throughput distribution`、`moderate-variability setup`

这句话说明：GEM 的 moderate variability 不是随便选的，而是从 128 张 L40 的 throughput distribution 中做 size=4 的 Monte Carlo sampling，然后对 1000 次采样的 variation 做平均。

这里引用 `[40]` 的作用不是提供 GPU 数据分布，而是提供 Monte Carlo 方法本身。也就是说：

- `[40]` 说明“随机采样估计分布特征”这种方法；
- 真实 GPU throughput distribution 来自 GEM 自己的 128x L40 characterization；
- moderate profile 的具体数值来自 GEM 作者对这个 distribution 的 Monte Carlo sampling。

## 2. [33] 的作用

GEM 引用：

```text
[33] Pratyush Patel, Esha Choukse, Chaojie Zhang, Íñigo Goiri,
Brijesh Warrier, Nithish Mahalingam, and Ricardo Bianchini.
Characterizing power management opportunities for LLMs in the cloud.
ASPLOS, 2024.
```

我们当前下载的相关 PDF 是：

```text
paper/POLCA_Power_Oversubscription_LLM_Cloud_Providers/
```

这篇工作关注 LLM cloud 中的 power management / power oversubscription。它对我们有用的不是 GPU variability 分布，而是 power / frequency control 对 LLM workload throughput 和 power 的影响。

对 GEM 的支撑点：

- LLM workloads 中存在可观的 power management 空间；
- GPU power cap / frequency cap 会改变性能和功耗；
- 可以通过调节 GPU 控制旋钮研究 performance-power tradeoff。

对本项目的意义：

- `[33]` 支撑“power cap/clock cap 是合理的实验控制手段”；
- 它不直接给出 4-GPU moderate variability profile；
- 它不负责提供 GEM 中 128x L40 的 throughput distribution。

## 3. [38] 的作用

GEM 引用：

```text
[38] Adam Krzywaniak, Paweł Czarnul, and Jerzy Proficz.
GPU power capping for energy-performance trade-offs in training of
deep convolutional neural networks for image recognition.
ICCS, 2022.
```

这篇文章的标题已经说明它关注：

- GPU power capping；
- energy-performance trade-off；
- DNN training workload；
- 通过调节 power cap 得到不同性能/能耗点。

对 GEM 的支撑点：

- power cap 可以作为 controlled performance scaling 方法；
- 不同 power limit 对训练吞吐、耗时、能耗有可测影响；
- 用 power cap 构造性能差异不是 GEM 首创。

对本项目的意义：

- `[38]` 是 power cap 方法论引用；
- 它可以帮助我们说明“用 power cap 让 GPU 变慢”有已有实验先例；
- 但它不提供 GEM moderate profile 的分布来源。

当前仓库里还没有单独下载 `[38]` 的 PDF。如果后续继续做最小调研，建议补下载并为它单独建 `paper/` 文件夹。

## 4. [39] 的作用

GEM 引用：

```text
[39] Jae-Won Chung, Yile Gu, Insu Jang, Luoxi Meng,
Nikhil Bansal, and Mosharaf Chowdhury.
Reducing energy bloat in large model training.
SOSP, 2024.
```

仓库对应 PDF：

```text
paper/Perseus_Reducing_Energy_Bloat_Large_Model_Training/
```

这篇文章通过 GPU frequency control 调整不同 computation 的执行速度，以降低大模型训练中的 energy bloat。它和 GEM 的共同点是：都把 GPU 执行速度看作可以被控制、profile 和利用的变量。

对 GEM 的支撑点：

- 可以 profile 不同 GPU speed / frequency 下的 time-energy frontier；
- 可以通过控制 GPU frequency 调整 computation latency；
- straggler slowdown 可以作为实验变量。

对本项目的意义：

- `[39]` 支撑 “performance scaling” 这件事；
- 它还给出有用的 slowdown 档位：例如 1.1、1.15、1.2；
- 这些档位可转化为我们异步推理中的 producer ready-time profile。

## 5. [40] 的作用

GEM 引用：

```text
[40] Nicholas Metropolis and Stanislaw Ulam.
The Monte Carlo method.
Journal of the American Statistical Association, 1949.
```

这不是 GPU 论文。它的作用是支撑 GEM 的采样方法。

GEM moderate variability 的逻辑应是：

1. 已经有一个 128x L40 throughput distribution；
2. 每次从这个 distribution 中随机抽 4 个 GPU；
3. 重复 1000 次；
4. 对这些 size=4 样本的 variation 做平均；
5. 得到 moderate variability target；
6. 再通过 H200 的 `power cap -> throughput` 曲线反查 power cap。

关键点：

- `[40]` 只解释 Monte Carlo sampling 方法；
- `[40]` 不提供 GPU throughput distribution；
- GEM 的 moderate profile 仍依赖作者自己的 128x L40 原始数据。

## 6. High 与 Moderate 的可复现性差异

High variability 的来源比较清楚：

- GEM 观测到最慢 L40 GPU 比平均慢约 12%；
- high setup 假设一个 straggler GPU 比其他 GPU 慢 12%；
- 对应 Table 2 中 `418W / 600W / 600W / 600W`。

Moderate variability 的来源不完全透明：

- 原文说它来自 1000 次 size=4 Monte Carlo samples；
- 但没有公开 128 张 L40 的 per-GPU throughput 数组；
- 没有公开 1000 次采样结果；
- 没有公开 moderate profile 的 normalized throughput vector；
- 只给出了反查 power cap 后的结果：`418W / 444W / 480W / 600W`。

因此，GEM 的 moderate profile 可以解释为：

```text
128x L40 throughput distribution
-> 1000 Monte Carlo samples of size 4
-> average variation
-> target 4-GPU throughput profile
-> H200 power-cap inversion
-> 418W / 444W / 480W / 600W
```

但它不能被严格复现，除非作者公开原始 L40 throughput distribution 或 intermediate sampled profile。

## 7. 对本项目的最小化结论

为了最小化工作量，我们当前只需要保留两个实验思路：

### 方案一：GEM-style power/clock profile

如果有管理员权限：

1. 在 A6000 上测 `power cap -> GEMM/FFN throughput`；
2. 用 5%、10%、15%、20% 作为 target slowdown；
3. 反查每个 target 所需 power cap；
4. 构造本地 throughput profile。

这个方案对应 GEM 中 `[33, 38, 39]` 支撑的 performance scaling 思路。

### 方案二：Monte-Carlo-style ready-time profile

如果没有管理员权限：

1. 不直接设置 power cap；
2. 借用 GEM 的 sampling 思想；
3. 直接构造 producer throughput / ready-time profile；
4. 例如使用 `[1.00, 0.95, 0.90, 0.85]` 或 `[1.00, 0.96, 0.92, 0.88]`；
5. 在异步推理系统中控制 producer ready time。

这个方案对应 GEM 中 `[40]` 支撑的 sampling 思路，但我们需要明确说明：这是 profile-driven simulation，不是 hardware-level emulation。

## 8. 建议写法

可以在报告中这样写：

> GEM uses two ingredients to emulate large-scale GPU variability on a 4-GPU H200 node. First, following prior power-management studies [33, 38, 39], it scales GPU throughput via power caps. Second, it derives its moderate variability profile by averaging 1000 Monte Carlo samples of size four from the measured 128-GPU L40 throughput distribution [40]. Since GEM does not report the sampled throughput vector, we use its high-profile 12% straggler and the reported moderate power-cap table as references, while evaluating our own simplified 5%-20% producer-throughput profiles.

