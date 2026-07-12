# [38] GPU Power Capping for Energy-Performance Trade-offs

## 引用信息

GEM Reference [38]:

```text
Adam Krzywaniak, Paweł Czarnul, and Jerzy Proficz.
GPU power capping for energy-performance trade-offs in training of
deep convolutional neural networks for image recognition.
In Proceedings of ICCS, pages 123-133. Springer, 2022.
```

## 当前状态

已保存 PDF：

```text
GPU_Power_Capping_CNN_ICCS2022.pdf
```

DOI：

```text
10.1007/978-3-031-08751-6_48
```

## 与 GEM 的关系

GEM 在解释 power-cap variability emulation 时引用 `[38]`，主要是为了说明：GPU power cap 可以作为一种实验控制手段，用来改变 GPU workload 的性能/能耗表现。

它支持的是 “performance scaling by power cap” 这件事，而不是 GEM 的 L40 throughput distribution。
