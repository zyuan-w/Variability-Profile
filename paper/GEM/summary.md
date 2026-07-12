# GEM: GPU-Variability-Aware Expert-to-GPU Mapping

## 基本信息

- PDF：`GEM_arXiv_2605.19945.pdf`
- 主题：MoE 推理中的 GPU variability-aware expert mapping
- 硬件：真实分布来自 128x NVIDIA L40；主要模拟实验在 4x NVIDIA H200
- 系统：vLLM，expert parallelism + tensor parallelism

## 论文问题

GEM 关注 MoE expert parallelism 中的同步执行问题：每层需要等待所有 GPU 完成，最慢 GPU 会成为 straggler。straggler 可能来自 expert load imbalance，也可能来自同型号 GPU 之间的 throughput 差异。

## 方法概述

论文先 profile expert utilization 和 GPU variability，再搜索 expert-to-GPU mapping。核心直觉是：快 GPU 可以承载更多 token，但不能简单把所有热门 expert 放到最快 GPU，否则最快 GPU 也会被压成新的 straggler。

## 与本项目关系

GEM 的 power cap 实验很适合作为本项目的参考方法：先得到真实 GPU throughput 分布，再在小规模 GPU 节点上用 power cap 反查并模拟该分布。但本项目是异步推理，不应直接复用 GEM 的 lock-step waiting 模型，而应借鉴其 throughput profile。

