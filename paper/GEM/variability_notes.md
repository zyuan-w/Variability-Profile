# Variability Notes

## 原文短引

> "throughput differs by up to 27.7%"

定位建议：在 PDF 中搜索 `27.7%`、`128 NVIDIA L40`、`Emulating Performance Variability`、`Power Cap`、`Table 2`。

## 分布如何得到

GEM 的真实 variability 分布来自 128 张 NVIDIA L40。论文将 16 个 8xL40 节点上的 LLM inference throughput / TPOT 做 per-GPU profiling，并观察 fastest / slowest GPU 的持续差异。

关键数字：

- fastest vs slowest throughput gap：27.7%
- fastest GPU 约比平均快 10.8% / 11%
- slowest GPU 约比平均慢 12% / 13.23%
- Appendix A 中 NVIDIA L40 的 TPOT variability 约 15.86%

## 如何模拟

GEM 没有在实验平台上拥有 128 张 H200，而是在 4x H200 上做 power cap calibration：

1. 扫描 `power cap -> throughput` 曲线；
2. 根据目标 normalized throughput 反查 power cap；
3. 构造 Low / Moderate / High variability profile。

论文 Table 2 的 H200 cap：

| Profile | GPU0 | GPU1 | GPU2 | GPU3 |
| --- | ---: | ---: | ---: | ---: |
| Low | 600W | 600W | 600W | 600W |
| Moderate | 418W | 444W | 480W | 600W |
| High | 418W | 600W | 600W | 600W |

## Moderate variability 的来源问题

High variability 的来源相对清楚：论文明确说 high setup 假设一个 straggler GPU 比其他 GPU 慢约 12%，这个数字来自 128x L40 characterization 中最慢 GPU 相对平均 GPU 的差异。

Moderate variability 的来源不如 High 透明。原文只说明：

> "average variation across 1000 Monte Carlo samples"

定位建议：搜索 `moderate-variability setup`、`1000 Monte Carlo samples`、`size four`。

根据原文，Moderate 的流程应是：

1. 从 128x L40 throughput distribution 中随机采样 4 张 GPU；
2. 重复 1000 次 Monte Carlo；
3. 对这些 size=4 样本中的 variability differences 做平均；
4. 得到一个 4-GPU moderate variability target；
5. 再用 Figure 14 的 `power cap -> throughput` 曲线反查 H200 power cap；
6. 最后得到 Table 2 中的 `418W / 444W / 480W / 600W`。

但是论文没有公开以下中间数据：

- 128x L40 的原始 per-GPU throughput 数组；
- 1000 次 Monte Carlo 的采样结果；
- size=4 样本如何排序并映射到 GPU0-3；
- moderate profile 的 normalized throughput 数值；
- Figure 14 中每个 power cap 的精确 throughput 表格。

因此，Moderate profile 很难严格复现。我们最多能根据 Figure 14 视觉近似推断：`418W / 444W / 480W / 600W` 对应一组从慢到快的 H200 throughput levels，大致类似 `~12% / ~7.7% / ~4% / 0%` 的性能差异。但这些数字不是论文表格直接给出的精确 normalized throughput，只能作为近似解读。

对本项目而言，比较稳妥的写法是：

> GEM constructs its moderate variability profile by averaging 1000 Monte Carlo samples of four GPUs from the measured 128-GPU L40 throughput distribution. Since the paper does not report the sampled throughput vector, we use GEM's reported power-cap table as a reference and separately evaluate profile levels such as 5%, 10%, and 15%.

## 对本项目的可借鉴点

- 可以借 `10%-15%` 作为主 variability profile。
- 可以借“先 profile 分布，再反查注入参数”的实验结构。
- 不能直接借 418/444/480/600W，因为 A6000 的 power limit 范围和 DVFS 行为不同。
- 对异步推理，应把该分布解释为 producer throughput / ready-time profile，而不是同步 barrier straggler。
