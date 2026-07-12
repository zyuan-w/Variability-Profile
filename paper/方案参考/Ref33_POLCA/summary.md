# POLCA: Power Oversubscription for LLM Cloud Providers

## 基本信息

- PDF：`POLCA_Power_Oversubscription_LLM_Cloud_Providers.pdf`
- 主题：LLM cluster power oversubscription
- 硬件：两台 DGX A100，分别为 8x A100-40GB 和 8x A100-80GB

## 论文问题

LLM 推理和训练集群通常按峰值功耗 provision，导致平均功耗利用率不足。POLCA 研究 GPU power / frequency control 是否能安全提升 cluster power utilization。

## 方法概述

论文用 DCGM 以 100ms 粒度采样 utilization、power、temperature 等指标，并比较 power cap 与 SM frequency cap 对 LLM inference/training 的影响。

## 与本项目关系

POLCA 不是 GPU variability 论文，但它详细讨论了 power cap / frequency cap 的可控性。它支持一个重要判断：如果权限允许，clock/frequency cap 可能比 power cap 更稳定。

