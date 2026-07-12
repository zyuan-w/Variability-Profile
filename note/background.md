下面是我建议你带到 Codex 的完整上下文（按研究目标、论文理解、实验规划三部分整理）。

---

# 一、当前研究背景

当前阅读论文：

> **GEM: GPU-Variability-Aware Expert Mapping for MoE Models**

目标不是复现整个 GEM，而是借鉴其中关于 **GPU Variability / Straggler** 的 Motivation 与实验设计。

我们的实际工作：

> **Batchless FFN（8×RTX A6000 小集群）**

因此我们讨论后认为：

* GEM 面向大型数据中心（几十~上百 GPU）
* 我们没有必要证明真实数据中心存在 GPU variability
* 我们真正需要的是

> **一种 controllable、repeatable 的 slowdown injection 方法**

即：

人为制造

```text
GPU0 慢
GPU1 正常
GPU2 正常
...
```

用于后续 Batchless FFN 实验。

---

# 二、GEM论文的重要理解

## 1. GEM解决的问题

MoE由于：

```text
Lock-step Execution
```

导致：

```text
Layer latency

=

最慢GPU latency
```

即：

```text
Straggler GPU
```

来源：

① Expert Load Imbalance

② Hardware Variability

---

## 2. Hardware Variability

论文认为来源：

* Process Variation
* DVFS
* Temperature
* Cooling
* Power Management
* OS Scheduling
* PCIe Contention

Appendix A:

Figure20：

跨节点：

GPU throughput distribution

Figure21：

单节点：

GPU TPOT distribution

证明：

即使同型号GPU：

也存在：

持续：

performance variability。

---

## 3. GEM如何模拟GPU Variability

Section 4.2

作者：

没有：

大量GPU。

只有：

4×H200。

于是：

采用：

Power Cap。

流程：

① 统计真实128张L40：

Throughput Distribution

↓

② 测：

PowerCap

↓

Throughput

得到：

Figure14

↓

③ 根据目标Throughput

反查：

PowerCap

↓

④ 设置：

Low

Moderate

High

Variability

例如：

```text
418W
444W
480W
600W
```

对应：

不同：

Normalized Throughput。

---

# 三、目前我们的工作重点（不是GEM原方案）

经过组会讨论：

目前：

重点：

不是：

验证：

GPU variability

存在。

因为：

8卡：

没有：

数据中心：

意义。

真正：

目标：

变成：

> **寻找一种合理的GPU slowdown injection方法**

即：

人为：

构造：

Straggler。

---

# 四、目前需要调研的问题

## Task1

调研：

GPU slowdown

有哪些：

方法。

目前：

想到：

① Power Cap（GEM）

② Clock Lock（固定SM Clock）

③ Background Workload

④ Software Delay

调研：

优缺点。

---

## Task2

重点：

Power Cap。

需要：

调研：

* 原理
* NVIDIA如何实现
* DVFS关系
* 是否已有论文采用
* 是否稳定

---

## Task3

Background Workload

目前：

我们：

想到：

一种：

新的：

slowdown方法。

不是：

Power Cap。

而是：

> **人工增加GPU Working Load**

即：

在：

GPU：

后台：

持续：

运行：

Kernel。

让：

GPU：

资源：

被：

占用。

最终：

导致：

主Kernel：

Latency：

增加。

本质：

属于：

```text
Background Contention
```

不是：

Hardware Variability。

而是：

Runtime Resource Contention。

优点：

* 不需要改PowerCap
* 不需要sudo
* 可控
* 更容易实现

缺点：

模拟：

Runtime Slowdown。

不是：

真实：

Hardware Variability。

因此：

后续：

论文：

描述：

应该：

写成：

> slowdown injection

不要：

说：

hardware variability emulation。

---

# 五、实验计划（目前版本）

## 第一阶段

单GPU。

验证：

Background Workload：

是否：

真的：

能够：

让：

GPU：

变慢。

例如：

主程序：

```text
GEMM
```

后台：

```text
另一个GEMM

或者

Memory Kernel
```

测：

Latency。

指标：

* GEMM Latency
* TFLOPS
* Throughput
* SM Clock
* Power Draw

---

## 第二阶段

多GPU。

例如：

8GPU。

GPU0：

后台：

跑：

Background Kernel。

GPU1~7：

正常。

验证：

GPU0：

Latency：

是否：

持续：

增加。

---

## 第三阶段

如果：

Background：

能够：

稳定：

产生：

例如：

```text
5%

10%

15%
```

Slowdown。

则：

后续：

Batchless FFN：

直接：

采用：

这种：

方式：

制造：

Straggler。

---

# 六、后续需要调研的论文

目前：

优先：

调研：

### ① GEM引用

关于：

GPU Variability：

论文：

[14]

[15]

以及：

Power Cap：

引用：

[33]

[38]

[39]

重点：

他们：

是否：

采用：

Power Cap。

还有：

没有：

其它：

Injection：

方法。

---

### ② 搜索关键词

建议：

Google Scholar：

```text
GPU slowdown injection

GPU performance variability emulation

GPU resource contention benchmark

GPU background workload interference

Power cap GPU performance

DVFS GPU latency

GPU heterogeneity emulation

GPU contention microbenchmark
```

---

# 七、目前希望Codex帮助完成的任务

1. 阅读 GEM 引用 [14][15][33][38][39]，总结：

   * GPU variability 来源
   * 是否使用 Power Cap
   * 是否还有其它模拟方案。

2. 调研：

   * NVIDIA Power Cap 工作机制；
   * Clock Lock；
   * Background workload；
   * GPU contention；
   * 是否已有论文采用 Background Workload 模拟慢 GPU。

3. 设计：

   * Background workload microbenchmark；
   * 如何稳定控制 slowdown 为 5%、10%、20%。

4. 最终输出：

   * 一份 GPU slowdown injection survey；
   * 推荐最适合 Batchless FFN 的实验方案；
   * 与 GEM PowerCap 方法进行对比（真实性、可控性、实现难度、权限需求、可重复性）。
