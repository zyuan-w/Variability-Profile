# Not All GPUs Are Created Equal: Characterizing Variability in Large-Scale, Accelerator-Rich Systems

链接：[arXiv:2208.11035](https://arxiv.org/abs/2208.11035)

## 1. 文章目的

- 研究同一 SKU GPU 在真实大规模 GPU-rich HPC / 超算集群中的 performance、power、frequency、temperature variability。
- 重点不是 MoE 负载不均衡，而是：即使 workload 相同、GPU 型号相同，硬件个体差异和 PM/DVFS 机制也会让不同 GPU 表现不同。
- 这篇文章对本项目的价值：
  - 证明 GPU variability 是真实存在的、可 profile 的、并且在多次运行中相对稳定；
  - 给出可参考的 variability 比例：常见约 `7%-9%`，compute-heavy ML workload 可到 `22%`，memory-bound workload 约 `1%`；
  - 支撑我们把 variability 建模为稳定的 per-GPU throughput / ready-time profile，而不是每轮随机噪声。

## 2. 实验平台

文章研究了 6 个 GPU 集群 / 超算系统：

| 集群 | GPU | GPU 数量 | 节点数量 | 冷却方式 |
| --- | --- | ---: | ---: | --- |
| CloudLab | NVIDIA V100 | 12 | 4 | air |
| Longhorn | NVIDIA V100 | 416 | 104 | air |
| Frontera | NVIDIA RTX 5000 | 360 | 90 | mineral oil |
| Vortex | NVIDIA V100 | 216 | 54 | water |
| Summit | NVIDIA V100 | 27648 | 4608 | water |
| Corona | AMD MI60 | 328 | 82 | air |

注意：

- 这些系统应称为“大规模 HPC / 超算中心”，不是一般意义上的商业 datacenter。
- 作者没有管理员权限，无法 pin frequency / power limit / voltage ID；但确认所有 GPU 都配置到最大 frequency 和 power limit：
  - V100：`1530MHz`，`300W`
  - MI60：`1800MHz`，`300W`
- 这个设定反而接近普通用户视角：用户在真实共享 HPC 系统上通常也没有权限控制底层 PM 设置。

## 3. Workload 与测量方式

| Workload | 类型 | 运行方式 | Performance metric | 研究集群 |
| --- | --- | --- | --- | --- |
| SGEMM | compute-intensive | single GPU | kernel duration | Longhorn, Summit, Corona, Vortex, Frontera |
| ResNet-50 | compute-intensive ML training | multi GPU + single GPU | iteration duration | Longhorn |
| BERT Large | Transformer pre-training | multi GPU | iteration duration | Longhorn |
| LAMMPS | memory-bound molecular dynamics | single GPU | large-kernel duration sum | Longhorn |
| PageRank | memory-bound / irregular graph analytics | single GPU | kernel duration | Longhorn |

文章采集四类指标：

- performance：kernel runtime / iteration duration / total large-kernel duration；
- temperature；
- power；
- frequency。

文章的 variation 定义：

```text
variation = range / Q2
```

其中 `range` 是 boxplot 上下 whisker 的差，`Q2` 是 median。outlier 不计入 variation。

## 4. 总体结论

- 同 SKU GPU 的 performance variation 明显存在：
  - 平均 performance variation 约 `8%`；
  - 最大平均 variation 约 `22%`；
  - outlier 可达 median GPU 的 `1.5x` 慢。
- variability 与 workload 强相关：
  - compute-heavy workload 更容易出现 performance variability；
  - memory-bound workload 的 performance variability 很小，但 power / temperature variability 仍然存在。
- frequency 与 performance 通常强相关，尤其在 SGEMM 中非常明显。
- 温度不是唯一原因：
  - 水冷 / 油冷能减少 temperature variation；
  - 但不能消除 performance / power variation；
  - 说明 variability 很可能与 GPU 个体制造差异、PM/DVFS 控制行为、同一 TDP 下不同 voltage-frequency point 有关。
- 单张 GPU 多次运行通常稳定：
  - 说明慢 GPU 往往持续慢，快 GPU 往往持续快；
  - 支撑固定 per-GPU profile 的建模方式。

## 5. SGEMM 跨集群 variability

SGEMM 是 compute-intensive single-kernel workload。作者使用 cuBLAS / hipBLAS，并调大矩阵尺寸以保证：

- kernel runtime 足够长；
- SM/CU occupancy 高；
- DVFS 有时间进入稳定状态；
- 每次实验包含 `100` 次 SGEMM kernel repetition，并先做 warm-up。

### 5.1 Longhorn: 416x V100, air cooling

关键结果：

- performance variation：`9%`
- frequency variation：约 `140MHz`，即 `11%`
- temperature：Q1 到 Q3 跨度约 `33°C`
- 有些 GPU power 明显低于 `300W`，约 `250W`

相关性：

- performance vs temperature：弱相关，`rho = 0.46`
  - 相同温度下，不同 GPU 可能有约 `200ms` / `10%` 的性能差异；
  - 高温 GPU 更可能慢，但不是充分条件。
- performance vs frequency：强负相关，`rho = -0.97`
  - kernel duration 越长，frequency 越低。
- power vs performance：弱负相关，`rho = -0.35`
  - 较低 power 的 GPU 往往性能较差。
- power vs temperature：基本不相关，`rho = -0.1`

对本项目意义：

- compute-heavy GEMM workload 能观察到接近 `10%` 的同 SKU GPU variability；
- 如果我们用 GEMM 做最小 kernel benchmark，应重点记录 frequency / power / temperature，而不是只记录 latency。

### 5.2 Summit: 27648x V100, water cooling

关键结果：

- performance variation：`8%`
- frequency variation：约 `100MHz`
- temperature range：约 `40°C-62°C`，明显比 Longhorn 窄
- power：多数 GPU 在 `295W-300W`，但存在低于 `290W` 的 outlier，尤其集中在部分 row，例如 A 和 H

相关性：

- performance vs frequency：强负相关，`rho = -0.99`
- 存在 power outlier：
  - 一些 GPU runtime 约 `2510ms`，power 却低于 `290W`；
  - Row H column 36 中部分节点 power 低到约 `255W`；
  - 这些节点没有 temperature outlier。

Takeaway：

- Summit 和 Longhorn 有相似的 performance / frequency variation；
- Summit 虽然是水冷，temperature variation 更小，但仍有明显 performance / power variation；
- 这说明 performance variability 不能只用温度解释。

### 5.3 Corona: 328x AMD MI60, air cooling

关键结果：

- runtime variation：`7%`
- power variation：约 `2%`
- temperature variability：约 `20%`
- Corona GPU 没有达到 `300W` max power；
- outlier node `c115` power 约 `165W`。

相关性：

- performance vs frequency：`rho = -0.76`
  - 比 Longhorn / Summit 弱；
  - 作者认为 MI60 的 frequency level 更粗，说明不同 vendor 的 DVFS 策略不同。
- performance vs power：`rho = -0.48`
- performance vs temperature：`rho = 0.20`

额外重要结论：同一张 GPU 多次运行稳定。

公式：

```text
Delta Perf_perGPU = (t_max - t_min) / t_median
```

中位数：

- Longhorn：`0.44%`
- Summit：`0.12%`
- Corona：`6.06%`

含义：

- 同一张 GPU 自己多次运行的波动通常很小；
- cluster-level variability 不是 transient noise；
- 表现差的 GPU 往往持续表现差，即 `ill-performing GPUs are consistently ill-performing`。

对本项目意义：

- 异步推理实验中，应该使用稳定的 per-GPU throughput / ready-time profile；
- 不应默认每个 iteration 都重新随机扰动 GPU 速度。

### 5.4 Vortex: 216x V100, water cooling

关键结果：

- 实际测量 GPU 数量：`184`
- performance variation：`9%`
- frequency range：约 `1330-1442MHz`
- frequency variation：约 `100MHz`，即 `10%`
- temperature：Q1 到 Q3 约 `10°C`，比 Longhorn 窄
- power：所有 GPU 都在 `300W` power limit 的 `5W` 以内

相关性：

- performance vs frequency：强负相关；
- temperature vs performance：在水冷系统中相关性更弱；
- 相同温度下，不同 GPU 仍可能有约 `200ms` / `10%` performance difference。

DVFS 时间序列：

- kernel launch 后 frequency 和 power 上升；
- power 达到 / 超过 `300W TDP` 后，DVFS 触发降频；
- GPU-1 在较低频率就触发 power limit，median frequency 约 `1327MHz`；
- GPU-2 median frequency 约 `1440MHz`；
- 两者平均温度相同，约 `44°C`，平均 power 也几乎相同；
- 但 performance 差异约 `173ms`，即 `8%`。

Takeaway：

- 水冷减少 temperature variation；
- 但不减少 performance / power variability；
- performance difference 与 PM/DVFS 为维持 TDP 而采取的 frequency 调节密切相关。

### 5.5 Frontera: 360x RTX 5000, mineral oil cooling

关键结果：

- performance variation：`5%`
- frequency variation：`7%`
- RTX 5000 TDP：`230W`
- 几乎所有 GPU 都在 TDP 的 `5W` 以内
- 有两个 c197 cabinet 的 outlier：
  - 比 median kernel duration 慢 `1100-1600ms`
  - 比 median temperature 低约 `16°C`
  - 比 median power 低约 `59W`

Takeaway：

- 油冷能更好地控制温度；
- 但仍不能完全消除 performance outlier；
- cooling 不是 variability 的唯一解释。

## 6. ResNet-50 variability

平台：

- TACC Longhorn；
- 4-GPU per node multi-GPU training；
- ImageNet `1.2M` images；
- batch size `64`；
- 每次训练 run 为 `500` iterations；
- 每个节点训练 `3-4` 次；
- 另做 single-GPU ResNet，对应 batch size 缩小到 `16`。

为什么不用 kernel duration：

- ResNet-50 约有 `85` 种 unique kernels；
- 每次 run 超过 `1.3M` kernel；
- `75%` kernel runtime 小于 `2ms`；
- 因此使用 iteration duration 作为 performance metric。

### 6.1 Multi-GPU ResNet-50

关键结果：

- performance variation：`22%`
  - 是全文所有 benchmark 中最高；
- temperature range：约 `30°C`，与 Longhorn SGEMM 类似；
- power variation：`104%`
- frequency variation 很小，大多数 GPU 运行在 max `1530MHz`。

相关性：

- performance vs frequency：几乎不相关，`rho = -0.01`
- performance vs power：负相关，`rho = -0.48`
- c002 cabinet 中有些 GPU 在 `1530MHz` 下仍表现差，并且 power 低到 `76W`。

跨 workload 稳定性：

- SGEMM 中最差的 10 张 GPU，有 8 张在 ResNet 中也是 outlier；
- 说明 variability 不是 transient，而是部分 GPU 持续表现差。

### 6.2 Single-GPU ResNet-50

关键结果：

- performance variation：`14%`
- median power variation：`24%`
- GPU 多数运行在 max `1530MHz`

解释：

- single-GPU ResNet 仍有明显 variability；
- multi-GPU ResNet 更差，因为 bulk synchronous pattern 会被最慢 GPU 拖慢；
- 这和同步 MoE / synchronous training 的 straggler 问题一致。

Takeaway：

- ResNet-50 是本文中 variability 最大的 workload：

```text
Multi-GPU ResNet-50: 22%
Single-GPU ResNet-50: 14%
```

- variability 是 application-specific；
- compute intensity 和 kernel mix 会改变 frequency / power / performance 的关系。

对本项目意义：

- 如果实验系统有同步等待，`10%-20%` 的 GPU 差异会被放大为明显的 end-to-end slowdown；
- 对异步推理而言，这支持我们比较“同步方案 vs 异步方案”时，使用固定 slow GPU profile。

## 7. BERT variability

平台：

- TACC Longhorn；
- BERT Large；
- `24` encoders；
- `16` bidirectional self-attention heads；
- training set：`30522` words；
- batch size：`64`；
- 每次 run：`250` iterations；
- 每个节点 4-GPU training；
- 共观测 `53` 个 Longhorn nodes；
- 每个节点测量 `5` 次。

关键结果：

- performance variability：约 `8%`
- power variability：约 `87%`
- median power 比 ResNet 低约 `40W`
- frequency outlier 比 ResNet 少。

解释：

- BERT 的 GEMM 没有 ResNet 那么 compute-intensive；
- GEMM 占 BERT 总 runtime 的 `30%-65%`，但 GPU utilization 只有约 `40%-50%`；
- 因此 BERT performance variability 低于 ResNet。

跨 workload 稳定性：

- BERT 中 c002 cabinet 的 performance outlier 也是 ResNet 中的 outlier；
- 说明某些 GPU 对多个 ML workload 都持续表现差。

Takeaway：

```text
BERT performance variability: ~8%
BERT power variability: ~87%
```

对本项目意义：

- BERT 与 LLM inference 更接近，`8%` 是一个很有参考价值的 moderate variability 比例；
- power variability 很大，但 performance variability 不一定同等大，说明不能只用 power 差异推断 throughput 差异。

## 8. LAMMPS variability

平台：

- TACC Longhorn；
- single-GPU；
- 使用 REAXC setting；
- input size：`(x, y, z) = (8, 16, 16)`；
- 该配置下 LAMMPS 是 memory-bound。

workload 特征：

- LAMMPS 的 DRAM utilization 是 ResNet 的 `42x`；
- ResNet 的 FU utilization 是 LAMMPS 的 `4.3x`；
- 说明 LAMMPS 在这里不是 compute-bound。

为什么不用 median kernel duration：

- LAMMPS 有大量短 kernel 和 4 类长 kernel；
- 长 kernel runtime `20-200ms`，占总 runtime 的 `98%`；
- 作者使用所有 large kernel duration 的 sum 作为 performance metric。

关键结果：

- performance variation：小于 `1%`
- median power：不超过 `180W`
- power variability：`20%`
- temperature：Q1 到 Q3 约 `8°C`
- frequency 很快到 max `1530MHz` 并保持稳定。

解释：

- memory-bound workload 不容易触发 TDP 上限；
- SM frequency 被 pin 到较高值后，performance 仍主要受 memory behavior 限制；
- 因此 runtime 更可预测。

Takeaway：

- memory-intensive workload 的 performance variability 很低；
- 但 power / temperature variability 仍然明显。

对本项目意义：

- 如果 producer kernel / FFN kernel 是 compute-heavy，不能用 LAMMPS 这类 memory-bound profile；
- 这再次说明 profile 必须和 workload 类型匹配。

## 9. PageRank variability

平台：

- TACC Longhorn；
- single-GPU；
- 使用 pull-based PageRank；
- input graph：`rajat30` circuit simulation graph；
- PageRank 是 memory-bound 且 highly irregular。

workload 特征：

- LAMMPS DRAM utilization 是 PageRank 的 `4.24x`；
- PageRank memory dependency stalls：`61%`
- LAMMPS memory dependency stalls：`7%`
- SGEMM memory dependency stalls：`3%`
- PageRank FU dependency stalls 比 SGEMM 小 `12x`。

关键结果：

- performance variability：`1%`
- power variability：`22%`
- temperature：Q1 到 Q3 约 `8°C`
- frequency variation 很小。

Takeaway：

- PageRank 与 LAMMPS 类似，performance variability 很小；
- memory-bound workload 可以放在较差节点上运行，而不会造成显著 performance penalty。

对本项目意义：

- 如果我们模拟的是 compute-bound FFN / GEMM / dense model inference，不应该直接借 PageRank 的 `1%` profile；
- 但它可以作为反例：variability 不是所有 workload 都一样大。

## 10. 各 workload variability 总表

| Workload | 集群 / GPU | Workload 类型 | Performance variability | Power variability | Frequency 特征 | 对本项目可用性 |
| --- | --- | --- | ---: | ---: | --- | --- |
| SGEMM | Longhorn V100 | compute-bound | `9%` | 有低 power outlier，约 `250W` | variation `11%`，与 performance 强相关 `rho=-0.97` | 可作为 GEMM producer kernel 的近似依据 |
| SGEMM | Summit V100 | compute-bound | `8%` | 有低于 `290W` outlier，最低约 `255W` | 与 performance 强相关 `rho=-0.99` | 支撑大规模水冷系统仍有 variability |
| SGEMM | Corona MI60 | compute-bound | `7%` | 约 `2%`，outlier `165W` | 与 performance 相关 `rho=-0.76` | 支撑 vendor-independent variability |
| SGEMM | Vortex V100 | compute-bound | `9%` | 基本在 `300W +/- 5W` | 约 `10%`，DVFS 造成 8% 性能差 | 支撑 PM/DVFS actuator 解释 |
| SGEMM | Frontera RTX 5000 | compute-bound | `5%` | outlier 低约 `59W` | `7%` | 支撑 cooling 无法完全消除 outlier |
| ResNet-50 multi-GPU | Longhorn V100 | compute-intensive ML | `22%` | `104%` | 多数 max frequency，freq/perf 几乎不相关 | 可作为 high variability / 同步等待放大效应依据 |
| ResNet-50 single-GPU | Longhorn V100 | compute-intensive ML | `14%` | `24%` median power variation | 多数 max frequency | 可作为 high profile 的上界参考 |
| BERT Large | Longhorn V100 | Transformer training | `8%` | `87%` | frequency outlier 少 | 与 LLM 更接近，适合作为 moderate profile 参考 |
| LAMMPS | Longhorn V100 | memory-bound MD | `<1%` | `20%` | max frequency 稳定 | 反例：memory-bound 不应套 compute-heavy profile |
| PageRank | Longhorn V100 | memory-bound irregular graph | `1%` | `22%` | frequency variation 小 | 反例：profile 强 workload-dependent |

## 11. 对当前项目的实验设计启发

### 11.1 profile 应是 stable per-GPU profile

由于同一 GPU 多次运行的 variance 很小：

```text
Longhorn: 0.44%
Summit:   0.12%
Corona:   6.06%
```

本项目不应主要模拟 transient random noise，而应给每张 GPU 固定一个 throughput / ready-time ratio。

推荐解释：

```text
Not All GPUs Are Created Equal shows that poor GPUs tend to remain consistently poor across independent runs. Therefore, we model GPU variability as a stable per-device throughput profile rather than transient random noise.
```

### 11.2 profile 数值可以这样取

结合这篇文章和 GEM：

```text
Low:      0%-2% variability
Moderate: 5%-10% variability
High:     12%-15% slow GPU
Stress:   20%+ variability
```

对应 6-GPU normalized throughput 可以设为：

```text
Low:      [1.00, 1.00, 1.00, 1.00, 1.00, 1.00]
Moderate: [1.00, 0.98, 0.96, 0.94, 0.92, 0.90]
High:     [1.00, 1.00, 1.00, 1.00, 1.00, 0.88]
Stress:   [1.00, 1.00, 0.95, 0.90, 0.85, 0.80]
```

其中：

- `0.90` 对应 Not All 中 SGEMM/BERT 常见的 `8%-10%`；
- `0.88` 对应 GEM high profile 中约 `12%` slow GPU；
- `0.80` 只作为 stress test，不作为主实验结论。

### 11.3 power cap / clock cap / ready-time 的关系

这篇文章说明：

- power/frequency/temperature 与 performance 有关系，但关系随 workload 改变；
- cooling 不能消除 performance variability；
- PM/DVFS 是重要机制，但不是可以直接跨 SKU 复用的 watt/clock 曲线。

因此：

- 如果使用 power cap / clock cap：必须在 A6000 上做本地 calibration；
- 如果没有 sudo 权限：ready-time injection 是更稳的主实验方案；
- power/clock 结果可以作为 hardware-level emulation 的补充，而不是唯一方案。

