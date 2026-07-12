#!/usr/bin/env python3
"""PowerCap 复现实验中的最小 GEMM benchmark。
"""

import argparse
import csv
import os
from datetime import datetime
from pathlib import Path

import torch


def parse_args():
    """解析命令行参数。

    这样写的好处是：不用每次改 Python 文件，只需要在命令行里改参数。
    例如：

        python gemm_benchmark.py --m 8192 --n 8192 --k 8192 --dtype fp16 ...

    GEMM 的数学形式是：

        C[M, N] = A[M, K] @ B[K, N]

    所以：
    - m 控制 A 和 C 的行数；
    - n 控制 B 和 C 的列数；
    - k 控制 A 的列数 / B 的行数。
    """
    parser = argparse.ArgumentParser(description="Run a simple GPU GEMM benchmark.")
    parser.add_argument("--m", type=int, default=4096, help="Rows of A and C.")
    parser.add_argument("--n", type=int, default=4096, help="Columns of B and C.")
    parser.add_argument("--k", type=int, default=4096, help="Columns of A / rows of B.")
    parser.add_argument("--dtype", choices=["fp32", "fp16", "bf16"], default="fp16")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--gpu", type=int, default=0, help="Logical CUDA device index.")
    parser.add_argument("--out", type=str, required=True, help="Output CSV path.")
    return parser.parse_args()


def get_dtype(name: str):
    """把命令行里的字符串 dtype 转成 PyTorch dtype 对象。

    fp16 / bf16 通常会走 Tensor Core 路径，更适合观察 GPU GEMM 峰值性能。
    fp32 一般会慢很多，可以作为对照实验。
    """
    if name == "fp32":
        return torch.float32
    if name == "fp16":
        return torch.float16
    if name == "bf16":
        return torch.bfloat16
    raise ValueError(f"Unsupported dtype: {name}")


def main():
    # 读取命令行参数。后面所有矩阵规模、dtype、GPU 选择都来自 args。
    args = parse_args()

    # 如果当前 PyTorch 没有检测到 CUDA，就直接报错。
    # 常见原因包括：没有 GPU、PyTorch 是 CPU 版本、CUDA/driver 环境没配好。
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Check PyTorch/CUDA installation.")

    # 设置当前进程使用的逻辑 GPU。
    #
    # 注意这里的 args.gpu 是“逻辑编号”，会受到 CUDA_VISIBLE_DEVICES 影响。
    # 例如脚本外部设置 CUDA_VISIBLE_DEVICES=3，那么程序内部 cuda:0 实际对应物理 GPU3。
    torch.cuda.set_device(args.gpu)
    device = torch.device(f"cuda:{args.gpu}")

    # 把 "fp16" / "fp32" / "bf16" 转成 torch.float16 等真正的 dtype。
    dtype = get_dtype(args.dtype)

    # Step 1: 直接在 GPU 上分配输入矩阵。
    #
    # 这里传入了 device=device，所以 a 和 b 从一开始就在 GPU 显存里。
    # 如果先在 CPU 上创建再搬到 GPU，会额外引入 H2D 拷贝，不适合这个最小 GEMM 测试。
    #
    # a 的形状是 [M, K]，b 的形状是 [K, N]，所以 a @ b 的输出 c 是 [M, N]。
    # 你可以修改 m/n/k，观察 latency 和 TFLOPS 如何变化。
    a = torch.randn((args.m, args.k), device=device, dtype=dtype)
    b = torch.randn((args.k, args.n), device=device, dtype=dtype)

    # Step 2: warmup。
    #
    # GPU benchmark 一般不能直接计第一次运行，因为第一次运行可能包含：
    # - CUDA context 初始化；
    # - PyTorch/CUDA allocator 初始化；
    # - cuBLAS/cuBLASLt 算法选择或 lazy initialization；
    # - GPU 从 idle clock 拉升到较高 clock。
    #
    # warmup 的结果不写入 CSV，只用于让运行状态更稳定。
    for _ in range(args.warmup):
        c = a @ b

    # PyTorch 的 CUDA 操作默认是异步提交的。
    # synchronize() 会等待前面所有 GPU 工作真正完成，避免 warmup 和正式计时互相重叠。
    torch.cuda.synchronize()

    # rows 用来暂存每一次正式测量的结果，最后一次性写入 CSV。
    rows = []

    # GEMM C[M,N] = A[M,K] @ B[K,N] 的浮点操作数通常按 2*M*N*K 估算：
    # 对 C 中每个元素，需要 K 次乘法和 K 次加法，约 2*K FLOPs。
    flops = 2.0 * args.m * args.n * args.k

    # Step 3: 正式计时。
    #
    # 这里每次 iteration 都只测一次 a @ b 的 GPU 执行时间。
    # 用 CUDA Event 的原因是：它记录的是 GPU timeline 上的时间，比 Python time.time()
    # 更适合测量异步 GPU kernel。
    for iteration in range(args.iters):
        # enable_timing=True 表示这个 event 可以用于 elapsed_time 计时。
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        # start.record() 和 end.record() 都是把 event 插入到当前 CUDA stream 中。
        # GPU 会按顺序执行：记录 start -> 执行 GEMM -> 记录 end。
        start.record()
        c = a @ b
        end.record()

        # 等待本轮 GEMM 和 end event 完成。
        # 如果没有 synchronize，CPU 可能会提前读取一个尚未完成的计时结果。
        torch.cuda.synchronize()

        # elapsed_time 返回 start 到 end 之间的 GPU 时间，单位是毫秒。
        latency_ms = start.elapsed_time(end)

        # TFLOPS = FLOPs / seconds / 1e12。
        # latency_ms / 1000.0 把毫秒转成秒。
        tflops = flops / (latency_ms / 1000.0) / 1e12

        # 把这一轮的测量结果保存成一行字典。
        # visible_devices 用来记录外部 CUDA_VISIBLE_DEVICES 设置，方便之后追踪逻辑 GPU
        # 和物理 GPU 的对应关系。
        rows.append(
            {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
                "logical_gpu": args.gpu,
                "gpu_name": torch.cuda.get_device_name(device),
                "dtype": args.dtype,
                "m": args.m,
                "n": args.n,
                "k": args.k,
                "iteration": iteration,
                "latency_ms": f"{latency_ms:.6f}",
                "tflops": f"{tflops:.6f}",
            }
        )

    # 读取 c 的一个元素，确保最后一次 GEMM 的结果确实被使用。
    #
    # 对 PyTorch 来说，通常不会因为结果没被使用就删掉 GEMM；
    # 但 benchmark 里保留这一步是个好习惯，避免某些编译/图优化场景下出现问题。
    # detach() 表示不需要梯度，cpu() 表示把这个标量搬回 CPU，float() 转成 Python 数字。
    _ = float(c[0, 0].detach().cpu())

    # 准备输出 CSV 路径。如果父目录不存在，就自动创建。
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 写 CSV。
    # 每一行是一轮 GEMM 的结果，后续可以用 pandas / Excel / matplotlib 分析。
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # 在终端打印一个简单 summary，方便快速判断这次运行是否正常。
    # 更详细的 p50/p90/p99 可以后续用分析脚本从 CSV 计算。
    latencies = [float(row["latency_ms"]) for row in rows]
    tflops_values = [float(row["tflops"]) for row in rows]
    print(f"Wrote {len(rows)} rows to {out_path}")
    print(f"Mean latency: {sum(latencies) / len(latencies):.4f} ms")
    print(f"Mean TFLOPS:  {sum(tflops_values) / len(tflops_values):.4f}")


if __name__ == "__main__":
    # Python 文件被直接执行时，会进入 main()。
    # 如果这个文件以后被别的脚本 import，则不会自动运行 benchmark。
    main()
