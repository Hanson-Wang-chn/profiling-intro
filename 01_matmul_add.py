"""
================================================================================
01_matmul_add.py — PyTorch 性能剖析第 1 课：从最简单的矩阵乘加入门 torch.profiler
================================================================================

对应教程：
    PyTorch 性能剖析（第 1 部分）：torch.profiler 入门指南
    https://huggingface.co/blog/zh/torch-profiler

核心学习目标：
    1. 掌握 torch.profiler 的标准四步用法：准备函数 -> record_function 标注 ->
       配置 schedule 并运行 profile -> 导出统计表 (.txt) 与 Perfetto 轨迹 (.json)。
    2. 区分「开销受限 (overhead-bound)」与「计算受限 (compute-bound)」：
       - 小矩阵 (64×64)：CPU 耗时 ms 级、GPU 耗时 µs 级，GPU 99% 在等 CPU 派发任务；
       - 大矩阵 (4096×4096)：GPU 真正忙起来，成为计算瓶颈。
    3. 理解冷启动开销与预热 (--warmup) 的作用，以及 schedule(wait, warmup, active)。
    4. 读懂从 Python 到 CUDA 内核的完整调用链：
       ProfilerStep -> record_function -> aten::matmul -> aten::mm/bmm ->
       (cudaOccupancyMaxActiveBlocksPerMultiprocessor) -> cudaLaunchKernel -> GPU Kernel。
    5. 理解 torch.compile 在单算子下的真实行为：调度层融合 (aten::addmm)、
       GEMM epilogue 触发的隐藏 Memcpy DtoD、以及单算子下 CPU 固定开销不降反升的原因。

常用实验命令（建议按顺序逐步运行，每次运行前先「猜一猜」会看到什么）：
    # 实验 1：小矩阵冷启动（观察 overhead-bound、ProfilerStep#2 冷启动空窗）
    .venv/bin/python 01_matmul_add.py --size 64

    # 实验 2：小矩阵 + 预热（观察一次性冷启动开销移出采样窗口）
    .venv/bin/python 01_matmul_add.py --size 64 --warmup

    # 实验 3：wait=0, warmup=0 排查 CPU/GPU 初始偏移（暴露 Activity Buffer Request）
    .venv/bin/python 01_matmul_add.py --size 64 --warmup --wait 0 --warmup_steps 0 --active 3

    # 实验 4：20 轮采样（验证偶发内核间隙由剖析器缓冲区申请引起，以及观察同内核耗时抖动）
    .venv/bin/python 01_matmul_add.py --size 64 --warmup --wait 0 --warmup_steps 0 --active 20
    .venv/bin/python 01_matmul_add.py --size 4096 --warmup --wait 0 --warmup_steps 0 --active 20

    # 实验 5：3D 批量矩阵乘（观察 aten::matmul 从 aten::mm 切换为 aten::bmm）
    .venv/bin/python 01_matmul_add.py --size 64 --batch 8 --warmup

    # 实验 6：大矩阵计算受限（从 overhead-bound 转向 compute-bound）
    .venv/bin/python 01_matmul_add.py --size 4096 --warmup

    # 实验 7：启用 torch.compile（观察 TorchDynamo/Inductor 链路与隐藏 Memcpy DtoD）
    .venv/bin/python 01_matmul_add.py --size 4096 --warmup --compile

    # 课后练习 A：直接调用原生 torch.addmm 对比 matmul + add
    .venv/bin/python 01_matmul_add.py --size 4096 --warmup --op addmm

    # 课后练习 B：使用 reduce-overhead (CUDA Graphs) 降低编译后的 CPU 派发开销
    .venv/bin/python 01_matmul_add.py --size 4096 --warmup --compile --compile_mode reduce-overhead
"""

import argparse
import os
import torch


def parse_arguments():
    p = argparse.ArgumentParser(
        description="Part 1: 使用 torch.profiler 剖析矩阵乘加 (matmul + add)"
    )
    # 矩阵边长：64 用于演示开销受限，4096 用于演示计算受限
    p.add_argument("--size", type=int, default=64, help="方阵边长 N (默认: 64)")
    # 批量维度：0 表示教程默认的 2D 矩阵 [N, N]；设为 >0（如 8）表示 3D [B, N, N]，触发 aten::bmm
    p.add_argument(
        "--batch",
        type=int,
        default=0,
        help="批量大小，0 表示 2D 张量 [N, N]；>0 表示 3D 张量 [B, N, N] 以观察 aten::bmm (默认: 0)",
    )
    # 数据类型：bf16 会走 Tensor Core 快速路径；fp32 可对比精度与内核差异
    p.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16", help="张量精度 (默认: bf16)")
    # 运算方式：matmul_add 为教程主线；addmm 为教程 NOTE 课后练习（仅支持 2D）
    p.add_argument(
        "--op",
        choices=["matmul_add", "addmm"],
        default="matmul_add",
        help="算子形式：matmul_add 或原生 torch.addmm (默认: matmul_add)",
    )
    # 是否启用 torch.compile
    p.add_argument("--compile", action="store_true", help="使用 torch.compile 编译前向函数")
    # 教程 TIP 课后练习：探索不同编译模式（如 reduce-overhead 会启用 CUDA Graphs 压低 CPU 开销）
    p.add_argument(
        "--compile_mode",
        choices=["default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"],
        default="default",
        help="torch.compile 的 mode 参数 (默认: default)",
    )
    # 是否在进入 profiler 之前先手动预热 3 轮
    p.add_argument("--warmup", action="store_true", help="开启剖析前先手动预热 GPU 3 轮")
    # torch.profiler.schedule 参数（默认与教程一致：wait=1, warmup=1, active=3）
    p.add_argument("--wait", type=int, default=1, help="schedule 的 wait 步数 (默认: 1)")
    p.add_argument("--warmup_steps", type=int, default=1, help="schedule 的 warmup 步数 (默认: 1)")
    p.add_argument("--active", type=int, default=3, help="schedule 的 active 步数 (默认: 3)")
    # 以下三项默认关闭，因为教程特别指出开启它们会增加 CPU 采集开销，容易干扰极小算子的测量
    p.add_argument("--record_shapes", action="store_true", help="记录算子输入张量形状（会增加少量 CPU 开销）")
    p.add_argument("--profile_memory", action="store_true", help="记录显存/内存分配事件（会增加 CPU 开销）")
    p.add_argument("--with_stack", action="store_true", help="采集 Python 调用栈（会显著增加 CPU 开销）")
    p.add_argument("--trace_dir", default="./traces/01_matmul_add", help="输出目录")
    return p.parse_args()


def main():
    args = parse_arguments()

    if not torch.cuda.is_available():
        raise RuntimeError("未检测到可用 CUDA GPU，本脚本需要在 GPU 上运行。")

    if args.op == "addmm" and args.batch > 0:
        raise ValueError("torch.addmm 仅支持 2D 矩阵，请将 --batch 设为 0（3D 批量版请用 --op matmul_add）。")

    device = "cuda"
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32

    # --------------------------------------------------------------------------
    # 第 1 步：准备输入张量与待剖析的目标函数
    # --------------------------------------------------------------------------
    # 注意：这里偏置 b 的形状与矩阵乘输出保持一致（教程原文如此设计，用来演示
    # 4096×4096 bf16 下 32MB 的 Memcpy DtoD）。
    shape = (args.batch, args.size, args.size) if args.batch > 0 else (args.size, args.size)
    x = torch.randn(shape, device=device, dtype=dtype)
    w = torch.randn(shape, device=device, dtype=dtype)
    b = torch.randn(shape, device=device, dtype=dtype)

    if args.op == "matmul_add":
        def fn(x, w, b):
            # 矩阵乘 + 偏置加法：神经网络中最核心的数学基石
            return torch.add(torch.matmul(x, w), b)
        label = "matmul_add"
    else:
        def fn(x, w, b):
            # 课后练习：PyTorch 原生 addmm，直接计算 b + x @ w
            return torch.addmm(b, x, w)
        label = "addmm"

    # 若启用 --compile，TorchDynamo 会捕获计算图，交由 TorchInductor 编译优化
    if args.compile:
        fn = torch.compile(fn, mode=args.compile_mode)

    # --------------------------------------------------------------------------
    # 第 2 步：用 record_function 给关键代码块打上可读标签
    # --------------------------------------------------------------------------
    # 强烈建议总是用 record_function 包裹逻辑块：在密密麻麻的 Perfetto 轨迹中，
    # 这个自定义标签就是最醒目的路标，帮你一眼定位自己关心的代码区间。
    def step():
        with torch.profiler.record_function(label):
            return fn(x, w, b)

    # --------------------------------------------------------------------------
    # 可选：进入剖析器前的显式 GPU 预热
    # --------------------------------------------------------------------------
    # 首次执行矩阵乘时，GPU 侧会发生多种「一次性」初始化：
    #   1) cuBLAS 申请临时工作区显存、运行启发式算法挑选最优内核；
    #   2) CUDA 模块懒加载 (CUDA_MODULE_LOADING=LAZY)；
    #   3) 若启用了 --compile，首次调用还要触发完整的 Dynamo/Inductor 编译。
    # 预热并不是把这些开销变没了，而是把它们排除在正式采样窗口之外，避免污染稳态数据。
    if args.warmup:
        for _ in range(3):
            step()
        # 关键细节：GPU 执行是异步的！必须 synchronize() 清空任务队列，
        # 否则预热阶段还没跑完的 GPU 内核会被错误记到后面剖析周期的账上。
        torch.cuda.synchronize()

    # 构造与教程一致的输出文件名（修改扩展参数时自动附加后缀，防止覆盖基准文件）
    os.makedirs(args.trace_dir, exist_ok=True)
    compile_tag = (
        f"compile_{args.compile_mode}"
        if (args.compile and args.compile_mode != "default")
        else ("compile" if args.compile else "eager")
    )
    warmup_tag = "warm" if args.warmup else "cold"
    tag_parts = [f"{args.size}", args.dtype, warmup_tag, compile_tag]
    if args.batch > 0:
        tag_parts.insert(0, f"b{args.batch}")
    if args.op != "matmul_add":
        tag_parts.append(args.op)
    if (args.wait, args.warmup_steps, args.active) != (1, 1, 3):
        tag_parts.append(f"w{args.wait}_wu{args.warmup_steps}_a{args.active}")
    tag = "_".join(tag_parts)

    table_path = os.path.join(args.trace_dir, f"{tag}.txt")
    trace_path = os.path.join(args.trace_dir, f"{tag}.json")

    # --------------------------------------------------------------------------
    # 第 3 步：配置 schedule 并用 torch.profiler.profile 上下文包裹执行循环
    # --------------------------------------------------------------------------
    # schedule 状态机解释（默认 wait=1, warmup=1, active=3, repeat=1，总计 5 步）：
    #   - Step 0 (wait=1)   : 完全不采集，跳过最嘈杂的初始化轮次
    #   - Step 1 (warmup=1) : 剖析器开始追踪但不记录，让剖析器自身与硬件缓存进入稳态
    #   - Step 2~4 (active=3): 正式采集并写入最终的统计表与轨迹（即你在轨迹里看到的 ProfilerStep#2~#4）
    total_steps = args.wait + args.warmup_steps + args.active
    schedule = torch.profiler.schedule(
        wait=args.wait,
        warmup=args.warmup_steps,
        active=args.active,
        repeat=1,
    )

    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,   # 追踪 CPU 算子调度与 CUDA Runtime API
            torch.profiler.ProfilerActivity.CUDA,  # 追踪 GPU 上实际执行的 CUDA 内核与 Memcpy
        ],
        schedule=schedule,
        record_shapes=args.record_shapes,
        profile_memory=args.profile_memory,
        with_stack=args.with_stack,
    ) as prof:
        for _ in range(total_steps):
            step()
            # 每次迭代结束必须调用 prof.step()，通知状态机推进一格（wait -> warmup -> active）
            prof.step()

    # 等待所有 GPU 任务彻底完成
    torch.cuda.synchronize()

    # --------------------------------------------------------------------------
    # 第 4 步：导出两类核心产物 —— 性能轨迹 (.json) 与 性能统计表 (.txt)
    # --------------------------------------------------------------------------
    # 1) 性能轨迹：回答「何时发生、为什么发生、CPU/GPU 是否存在空闲气泡」
    prof.export_chrome_trace(trace_path)

    # 2) 性能统计表：回答「谁最耗时、调用了多少次」
    #    注意区分 Self（仅自身耗时，不含子调用）与 Total（包含所有嵌套子调用的耗时）
    table_str = prof.key_averages().table(sort_by="cuda_time_total", row_limit=15)
    with open(table_path, "w", encoding="utf-8") as f:
        f.write(table_str + "\n")

    gpu_name = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    print(f"[01_matmul_add] GPU: {gpu_name} (sm{cc[0]}{cc[1]}) | shape={shape} | dtype={args.dtype} | op={args.op} | warmup={args.warmup} | compile={compile_tag}")
    print(f"  -> 轨迹已保存: {trace_path}")
    print(f"  -> 表格已保存: {table_path}")
    print("\n" + table_str)


if __name__ == "__main__":
    main()
