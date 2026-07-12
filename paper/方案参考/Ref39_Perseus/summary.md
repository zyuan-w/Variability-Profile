# Perseus: Reducing Energy Bloat in Large Model Training

## 基本信息

- PDF：`Perseus_Reducing_Energy_Bloat_Large_Model_Training.pdf`
- 主题：大模型训练中的 time-energy frontier 和 GPU frequency control
- 硬件：4x NVIDIA A40-48G；4x NVIDIA A100-80G PCIe；大规模部分用 emulation

## 论文问题

大模型分布式训练中有些 GPU 或 pipeline stage 不在 critical path 上，继续全速运行会浪费能量。Perseus 通过调节 GPU frequency 让非关键路径慢下来，从而减少能耗且尽量不增加整体 iteration time。

## 方法概述

Perseus 对 forward/backward computation 在不同 GPU frequency 下 profile time-energy frontier，然后根据 DAG 和 straggler 情况为不同 computation 分配合适的 frequency。

## 与本项目关系

Perseus 对本项目最有价值的是 slowdown factor 的选择。它使用 1.1、1.15、1.2 这类 straggler slowdown，能支撑本项目选择 10%、15%、20% 档位。

