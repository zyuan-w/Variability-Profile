# Variability Notes

## 原文短引

> "power capping is reactive"

定位建议：在 PDF 中搜索 `power capping is reactive`、`frequency cap`、`100W–400W`、`325–400W`、`22%`、`10%`。

## 分布如何得到

POLCA 的重点不是同 SKU variability 分布，而是 power / frequency control 对 LLM workload 的影响。实验在 DGX A100 上运行 LLM inference/training，并使用 DCGM 100ms 采样 power、temperature、utilization。

## 关键设置

- GPU：A100-40GB 和 A100-80GB；
- 每台机器：8 GPU；
- A100 power cap range：100W-400W；
- SM clock range：0.2GHz-1.4GHz；
- 实验主要扫描：325W-400W 和 1.1GHz-1.4GHz。

## 如何模拟或控制

POLCA 比较两种控制：

- power cap：反应式，功耗峰值可能先出现再被限制；
- frequency cap：主动式，控制更可靠，但会持续影响性能。

关键结果之一：frequency cap 可降低 peak server power 约 22%，性能影响约 10%。

## 对本项目的可借鉴点

- 如果管理员允许 clock lock，优先考虑 frequency/clock profile。
- 如果只能做 power cap，必须记录 jitter，因为 power cap 可能带来额外 variability。
- `10%` 性能影响是合理实验档位。

