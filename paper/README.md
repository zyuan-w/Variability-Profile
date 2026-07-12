# Minimal Paper Set for GEM Section 4.2

当前 `paper/` 只保留 GEM 以及 GEM Section 4.2 中与 variability emulation 直接相关的 `[33, 38, 39, 40]`。

目录按作用分成两类：

- `方案参考/`：支撑 GEM 中通过 power cap / frequency cap / performance scaling 模拟 throughput variability 的方法。
- `数据参考/`：支撑 GEM 中从 throughput distribution 做 Monte Carlo sampling 的数据/统计方法。

## 保留目录

| Folder | GEM 引用 | 用途 |
| --- | --- | --- |
| `GEM/` | GEM 主论文 | 当前背景论文，包含 power-cap variability setup |
| `方案参考/Ref33_POLCA/` | `[33]` 相关 PDF | power / frequency control 对 LLM workload 的影响 |
| `方案参考/Ref38_GPU_Power_Capping_CNN_ICCS2022/` | `[38]` | GPU power capping 的方法论引用，已保存 PDF |
| `方案参考/Ref39_Perseus/` | `[39]` | GPU frequency / speed control 与 straggler slowdown |
| `数据参考/Ref40_The_Monte_Carlo_Method_1949/` | `[40]` | Monte Carlo sampling 方法引用，当前未保存 PDF |

## 当前解释

- `[33, 38, 39]`：支撑 GEM 中 “scale their performance (throughput)” 的方法论，即通过 power cap / frequency cap / performance scaling 构造不同 GPU throughput。
- `[40]`：支撑 GEM 中 “1000 Monte Carlo samples of size four” 的采样方法。它不提供 GPU throughput distribution。

## 注意

`[40]` 目前只创建了引用说明文件夹，没有 PDF。Taylor & Francis DOI PDF 链接返回 Cloudflare challenge，JSTOR stable PDF 返回 403，暂时无法从当前环境保存有效 PDF。
