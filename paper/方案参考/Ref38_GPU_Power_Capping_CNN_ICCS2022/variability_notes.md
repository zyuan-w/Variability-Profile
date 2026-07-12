# Variability Notes for [38]

## 在 GEM 中的作用

GEM 原文附近的关键表述：

> "scale their performance (throughput)"

定位关键词：`prior works [33, 38, 39]`、`Emulating Performance Variability`

`[38]` 被放在 `[33, 38, 39]` 这一组引用里，说明它的作用是支撑通过 power cap 改变 GPU performance / throughput 的实验方法。

## 对本项目的意义

- 它不是 GPU variability 分布来源；
- 它不是 Monte Carlo sampling 来源；
- 它是 power cap 方法论引用；
- 如果后续要写 “power cap has been used to explore energy-performance trade-offs in DNN training”，可引用它。

## 与 GEM Moderate Profile 的关系

`[38]` 不解释 GEM 的 moderate profile 为什么是 `418W / 444W / 480W / 600W`。

Moderate profile 的来源仍然是：

```text
GEM 128x L40 throughput distribution
-> 1000 Monte Carlo samples of size four
-> average variation
-> H200 power-cap inversion
```

