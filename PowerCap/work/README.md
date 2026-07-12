# PowerCap GEMM Microbenchmark

这个目录用于做最小化 GEMM 实验，先在默认 power cap 下跑一个合适规模的 GEMM kernel，记录 latency / TFLOPS，并为后续 power cap 或 background workload 实验做基线。

当前阶段不设置 power cap，因为非 sudo 用户执行 `nvidia-smi -pl` 会失败。

## 目录结构

```text
PowerCap/work/
  README.md
  src/
    gemm_benchmark.py
  scripts/
    run_gemm_baseline.sh
  data/
    raw/
    summary/
```

## 推荐执行顺序

1. 确认当前 GPU 状态：

```bash
nvidia-smi
```

2. 运行默认 GEMM baseline：

```bash
cd /home/wangziyuan/wzy_projects/BatchlessFFN
bash PowerCap/work/scripts/run_gemm_baseline.sh
```

3. 输出 CSV 会写入：

```text
PowerCap/work/data/raw/
```

## 初学者实现路线

建议你按这个顺序理解和补代码：

1. 先理解 `torch.randn(..., device="cuda")`：这一步是在 GPU 上分配矩阵。
2. 再理解 `C = A @ B`：这会调用 GPU GEMM kernel。
3. 再理解 CUDA event 计时：GPU kernel 是异步的，不能只用 Python `time.time()`。
4. 最后理解 TFLOPS 计算：GEMM 的 FLOPs 约为 `2 * M * N * K`。

## 为什么不用 sudo

当前阶段只做默认 power limit 下的性能基线。后续如果要复现 GEM 的 power cap 曲线，需要管理员执行类似：

```bash
sudo nvidia-smi -i 0 -pl 250
```

或者让管理员临时开放设置 power cap 的权限。

