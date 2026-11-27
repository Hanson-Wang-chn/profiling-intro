"""
================================================================================
tools/analyze_trace.py — SSH 终端内的 PyTorch Trace 透视与对比工具
================================================================================

定位与价值：
    在无头服务器上学习 PyTorch 性能剖析时，虽然 Perfetto UI 是精读时间线的最佳工具，
    但我们经常想在 SSH 终端里「一秒钟先确认核心事实」：
      - 这一步到底启动了几个 GPU 内核？分别叫什么名字？
      - 有没有隐藏的 Memcpy DtoD？有没有 cudaOccupancy 查询？
      - 寄存器、共享内存、Est. Occupancy 是多少？
      - 相同内核跑 20 轮，最短/中位数/最长分别是多少？
      - 优化前后两份轨迹到底差了多少倍？

    本脚本仅依赖 Python 标准库，直接解析 `torch.profiler` 导出的 `.json` 文件，
    自动识别三篇 Hugging Face 教程中讲到的全部经典信号。

用法示例：
    # 分析单份 trace
    .venv/bin/python tools/analyze_trace.py traces/04_a_naive_attention/8_16_1024_64_eager.json

    # 并排对比两份 trace（例如对比 04_a 朴素版 vs 04_b 原地版）
    .venv/bin/python tools/analyze_trace.py --compare \\
        traces/04_a_naive_attention/8_16_1024_64_eager.json \\
        traces/04_b_inplace_ops_attention/8_16_1024_64_eager.json
"""

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# ------------------------------------------------------------------------------
# 辅助格式化函数
# ------------------------------------------------------------------------------
def fmt_us(us: float) -> str:
    """将微秒数值按量级格式化为易读的 us / ms 字符串。"""
    if abs(us) >= 1000.0:
        return f"{us / 1000.0:.3f} ms"
    return f"{us:.1f} µs"


def shorten(name: str, max_len: int = 76) -> str:
    """对极长的 C++ 模板化 CUDA 内核名做温和截断，保留最具辨识度的前后特征。"""
    if len(name) <= max_len:
        return name
    head = max_len - 22
    return f"{name[:head]}...{name[-19:]}"


# ------------------------------------------------------------------------------
# 核心解析逻辑
# ------------------------------------------------------------------------------
def parse_trace(trace_path: str) -> Dict[str, Any]:
    """解析 PyTorch Profiler Chrome Trace JSON，提取 CPU/GPU 关键指标与教程信号。"""
    path = Path(trace_path)
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    events = data.get("traceEvents", [])

    # 1. 按类别归类关键 Complete 事件 (ph == "X")
    steps: List[Dict[str, Any]] = []           # ProfilerStep#N
    cpu_ops: List[Dict[str, Any]] = []         # cpu_op / user_annotation
    runtimes: List[Dict[str, Any]] = []        # cuda_runtime / cuda_driver
    gpu_events: List[Dict[str, Any]] = []      # kernel / gpu_memcpy / gpu_memset
    buffer_reqs: List[Dict[str, Any]] = []     # Activity Buffer Request

    # 通过 correlation id 把 CPU 侧 CUDA API 发射与 GPU 侧实际执行的内核精准关联起来
    corr_to_gpu: Dict[int, List[Dict[str, Any]]] = defaultdict(list)

    for ev in events:
        if ev.get("ph") != "X":
            continue
        cat = str(ev.get("cat", "")).lower()
        name = str(ev.get("name", ""))
        args = ev.get("args", {}) or {}

        if "activity buffer" in name.lower():
            buffer_reqs.append(ev)

        if name.startswith("ProfilerStep#"):
            steps.append(ev)
        elif cat in ("cpu_op", "user_annotation", "python_function"):
            cpu_ops.append(ev)
        elif cat in ("cuda_runtime", "cuda_driver"):
            runtimes.append(ev)
        elif cat in ("kernel", "gpu_memcpy", "gpu_memset"):
            gpu_events.append(ev)
            corr = args.get("correlation")
            if corr is not None:
                corr_to_gpu[corr].append(ev)

    steps.sort(key=lambda e: e.get("ts", 0))
    runtimes.sort(key=lambda e: e.get("ts", 0))
    gpu_events.sort(key=lambda e: e.get("ts", 0))

    # 2. 把每个 ProfilerStep 时间区间内发射的 runtime API -> 关联到对应的 GPU 内核
    step_summaries: List[Dict[str, Any]] = []
    for st in steps:
        ts = st.get("ts", 0)
        dur = st.get("dur", 0)
        te = ts + dur
        tid = st.get("tid")

        # 找出本 ProfilerStep 线程时间窗内的所有 CUDA runtime / driver 调用
        st_runtimes = [
            r for r in runtimes
            if r.get("tid") == tid and ts <= r.get("ts", 0) <= te
        ]
        st_gpus: List[Dict[str, Any]] = []
        seen_ids = set()
        for r in st_runtimes:
            corr = (r.get("args") or {}).get("correlation")
            if corr is not None and corr in corr_to_gpu:
                for g in corr_to_gpu[corr]:
                    gid = (g.get("ts"), g.get("dur"), g.get("name"))
                    if gid not in seen_ids:
                        seen_ids.add(gid)
                        st_gpus.append(g)
        st_gpus.sort(key=lambda e: e.get("ts", 0))

        # 同时查找本步内用户打的 record_function 标签（cpu_op / user_annotation）
        st_annots = [
            op.get("name") for op in cpu_ops
            if op.get("cat", "").lower() == "user_annotation"
            and op.get("tid") == tid
            and ts <= op.get("ts", 0) <= te
            and not str(op.get("name", "")).startswith("ProfilerStep#")
        ]

        step_summaries.append({
            "name": st.get("name"),
            "cpu_ts": ts,
            "cpu_dur_us": dur,
            "annotations": st_annots,
            "runtime_names": [r.get("name", "") for r in st_runtimes],
            "gpu_events": st_gpus,
            "gpu_count": len(st_gpus),
            "gpu_dur_us": sum(g.get("dur", 0) for g in st_gpus),
        })

    # 3. 统计所有 GPU 内核的名称分布与多轮耗时抖动
    kernel_durs: Dict[str, List[float]] = defaultdict(list)
    kernel_meta: Dict[str, Dict[str, Any]] = {}
    memcpy_count = 0
    for g in gpu_events:
        gname = g.get("name", "")
        cat = str(g.get("cat", "")).lower()
        if "memcpy" in cat or "memcpy" in gname.lower():
            memcpy_count += 1
        kernel_durs[gname].append(float(g.get("dur", 0)))
        if gname not in kernel_meta:
            gargs = g.get("args", {}) or {}
            kernel_meta[gname] = {
                "cat": cat,
                "registers": gargs.get("registers per thread"),
                "shared_mem": gargs.get("shared memory"),
                "grid": gargs.get("grid"),
                "block": gargs.get("block"),
                "occupancy": gargs.get("est. achieved occupancy %"),
            }

    # 4. 扫描三篇教程中重点强调的典型信号
    runtime_counter = Counter(r.get("name", "") for r in runtimes)
    op_counter = Counter(op.get("name", "") for op in cpu_ops)

    signals = {
        "occupancy_queries": sum(
            v for k, v in runtime_counter.items() if "OccupancyMaxActiveBlocks" in k
        ),
        "cuda_launch_kernel": runtime_counter.get("cudaLaunchKernel", 0),
        "cu_launch_kernel_ex": sum(
            v for k, v in runtime_counter.items()
            if k in ("cuLaunchKernel", "cuLaunchKernelEx", "cudaLaunchKernelEx", "cudaLaunchKernelExC")
        ),
        "cuda_memcpy_async": sum(
            v for k, v in runtime_counter.items() if "Memcpy" in k
        ),
        "cuda_device_sync_us": sum(
            float(r.get("dur", 0)) for r in runtimes if "DeviceSynchronize" in r.get("name", "")
        ),
        "gpu_memcpy_events": memcpy_count,
        "buffer_requests": len(buffer_reqs),
        "has_torch_compile": any(
            "Torch-Compiled Region" in k or "CompiledFxGraph" in k or "TorchDynamo" in k
            for k in op_counter
        ),
        "triton_kernels": [k for k in kernel_durs if "triton" in k.lower() or "geglu" in k.lower()],
        "transpose_ops": sum(
            v for k, v in op_counter.items() if k in ("aten::t", "aten::transpose")
        ),
        "safe_softmax_ops": op_counter.get("aten::_safe_softmax", 0),
        "addmm_ops": op_counter.get("aten::addmm", 0),
        "bmm_ops": op_counter.get("aten::bmm", 0),
        "mm_ops": op_counter.get("aten::mm", 0),
        "cudagraph_replays": sum(
            v for k, v in runtime_counter.items() if "GraphLaunch" in k
        ),
    }

    # 5. 选取最具代表性的「稳态步骤」（若有 >=2 步，默认取最后一步以避开首步可能存在的冷启动）
    steady_step = step_summaries[-1] if step_summaries else None
    total_gpu_us = sum(float(g.get("dur", 0)) for g in gpu_events)
    total_step_cpu_us = sum(s["cpu_dur_us"] for s in step_summaries)

    # 计算首步是否明显冷启动（若多步且首步 CPU 耗时 > 其余步中位数的 2 倍）
    cold_start_ratio = None
    if len(step_summaries) >= 2:
        rest = [s["cpu_dur_us"] for s in step_summaries[1:]]
        med = statistics.median(rest)
        if med > 0:
            cold_start_ratio = step_summaries[0]["cpu_dur_us"] / med

    return {
        "file": str(path),
        "steps": step_summaries,
        "steady_step": steady_step,
        "total_gpu_events": len(gpu_events),
        "total_gpu_us": total_gpu_us,
        "total_step_cpu_us": total_step_cpu_us,
        "kernel_durs": dict(kernel_durs),
        "kernel_meta": kernel_meta,
        "signals": signals,
        "cold_start_ratio": cold_start_ratio,
    }


def build_diagnostic_notes(info: Dict[str, Any]) -> List[str]:
    """根据三篇教程的「轨迹阅读速查表」，自动给出人性化中文解读。"""
    notes: List[str] = []
    sig = info["signals"]
    steps = info["steps"]
    steady = info["steady_step"]

    # 1. Overhead-bound vs Compute-bound 判定
    if steady and steady["cpu_dur_us"] > 0:
        cpu_us = steady["cpu_dur_us"]
        gpu_us = steady["gpu_dur_us"]
        if gpu_us > 0 and cpu_us > gpu_us * 3:
            notes.append(
                f"【开销受限 (Overhead-bound)】稳态单步 CPU={fmt_us(cpu_us)} 显著大于 GPU={fmt_us(gpu_us)}，"
                "GPU 大部分时间在等 CPU 派发任务（可尝试增大规模、融合算子或启用 CUDA Graphs）。"
            )
        elif gpu_us >= cpu_us * 0.7 and gpu_us > 50:
            notes.append(
                f"【GPU 主导 / 计算密集】稳态单步 GPU={fmt_us(gpu_us)}、CPU={fmt_us(cpu_us)}，GPU 得到了较充分的利用。"
            )

    # 2. 冷启动检测
    ratio = info.get("cold_start_ratio")
    if ratio is not None and ratio > 2.0:
        notes.append(
            f"【检测到首步冷启动】首个记录步 ({steps[0]['name']}) CPU 耗时是后续稳态步的 {ratio:.1f}x，"
            "通常由 cuBLAS 启发式初始化或懒加载引起；添加 --warmup 可将其移出采样窗口。"
        )

    # 3. 隐藏 Memcpy 检测
    if sig["gpu_memcpy_events"] > 0:
        notes.append(
            f"【发现 GPU 内存拷贝】共记录到 {sig['gpu_memcpy_events']} 次 GPU Memcpy 事件！"
            "请检查是否来自 addmm epilogue 的偏置拷贝，或 out-of-place 算子（如 masked_fill）。"
        )

    # 4. Occupancy Query 检测
    if sig["occupancy_queries"] > 0:
        notes.append(
            f"【重型自适应 GEMM 信号】检测到 {sig['occupancy_queries']} 次 cudaOccupancyMaxActiveBlocksPerMultiprocessor 查询，"
            "说明后方紧跟资源占用较高的 GEMM/卷积内核。"
        )

    # 5. 驱动层启动 (cuLaunchKernel / cuLaunchKernelEx) & 0% occupancy 盲区检测
    if sig["cu_launch_kernel_ex"] > 0:
        notes.append(
            f"【驱动层启动 (cuLaunchKernel / cuLaunchKernelEx)】共 {sig['cu_launch_kernel_ex']} 次（常见于 cuDNN SDPA / Hopper GEMM 内核）。"
            "若 Perfetto 中该内核 Occupancy 显示 0%，属于 CUPTI 对驱动层启动的统计盲区，并非 GPU 空转！"
        )

    # 6. Triton 融合内核检测
    if sig["triton_kernels"]:
        names_preview = ", ".join(shorten(n, 48) for n in sig["triton_kernels"][:3])
        notes.append(f"【检测到融合 Triton 内核】{names_preview} —— 中间结果停留在片上寄存器，避免 HBM 往返。")

    # 7. torch.compile / CUDA Graphs 检测
    if sig["has_torch_compile"]:
        notes.append("【torch.compile 区域】CPU 时间线包含 TorchDynamo / CompiledFxGraph 调度帧。")
    if sig["cudagraph_replays"] > 0:
        notes.append(f"【CUDA Graphs 生效】检测到 {sig['cudagraph_replays']} 次 cudaGraphLaunch，整段内核图被打包一次性重放。")

    # 8. SDPA math 特征检测
    if sig["safe_softmax_ops"] > 0:
        notes.append("【检测到 aten::_safe_softmax】这是 SDPA math 后端的防 NaN 安全版 Softmax 特征。")

    # 9. Activity Buffer Request 检测
    if sig["buffer_requests"] > 0:
        notes.append(
            f"【剖析器缓冲区申请】出现 {sig['buffer_requests']} 次 Activity Buffer Request，"
            "它属于 Profiler 自身内存管理行为，可解释最初的 CPU/GPU 时间线偏移。"
        )

    return notes


def print_single_report(info: Dict[str, Any]):
    """在终端以清晰的中文表格打印单份 trace 分析结果。"""
    print("=" * 96)
    print(f"Trace 体检报告: {info['file']}")
    print("=" * 96)

    steps = info["steps"]
    print(f"\n[1] ProfilerStep 逐轮概览（共采集 {len(steps)} 个 active 步，总计 {info['total_gpu_events']} 个 GPU 事件）")
    if steps:
        print(f"  {'Step':<16} {'CPU 耗时':>12} {'GPU 内核数':>10} {'GPU 总耗时':>14}  {'标注 (record_function)'}")
        print("  " + "-" * 86)
        for s in steps:
            ann = ", ".join(s["annotations"][:3]) if s["annotations"] else "-"
            print(
                f"  {s['name']:<16} {fmt_us(s['cpu_dur_us']):>12} {s['gpu_count']:>10d} "
                f"{fmt_us(s['gpu_dur_us']):>14}  {ann}"
            )
    else:
        print("  (未检测到 ProfilerStep#N 事件)")

    # 打印稳态单步的 GPU 内核按执行先后顺序清单
    steady = info["steady_step"]
    if steady and steady["gpu_events"]:
        print(f"\n[2] 稳态单步 ({steady['name']}) 启动的 GPU 事件序列（共 {steady['gpu_count']} 个，按时间先后排列）")
        print(f"  {'#':>2}  {'耗时':>10}  {'Reg':>4}  {'ShMem':>8}  {'Occ%':>6}  {'GPU 内核 / Memcpy 名称'}")
        print("  " + "-" * 90)
        for idx, g in enumerate(steady["gpu_events"], 1):
            gargs = g.get("args", {}) or {}
            reg = gargs.get("registers per thread")
            shmem = gargs.get("shared memory")
            occ = gargs.get("est. achieved occupancy %")
            reg_s = f"{reg}" if reg is not None else "-"
            sh_s = f"{shmem}B" if shmem is not None else "-"
            occ_s = f"{occ:.1f}%" if isinstance(occ, (int, float)) else "-"
            print(f"  {idx:>2}  {fmt_us(g.get('dur', 0)):>10}  {reg_s:>4}  {sh_s:>8}  {occ_s:>6}  {shorten(g.get('name', ''), 58)}")

    # 打印多轮内核耗时抖动统计（呼应 Part 1 的“不能只看平均值”）
    if info["kernel_durs"]:
        print("\n[3] 各类 GPU 内核多轮耗时分布（验证同内核耗时抖动：min / median / avg / max）")
        print(f"  {'次数':>4}  {'Min':>10}  {'Median':>10}  {'Avg':>10}  {'Max':>10}  {'内核名称'}")
        print("  " + "-" * 90)
        sorted_kernels = sorted(
            info["kernel_durs"].items(),
            key=lambda kv: sum(kv[1]),
            reverse=True,
        )
        for kname, durs in sorted_kernels[:12]:
            mn = min(durs)
            md = statistics.median(durs)
            av = statistics.mean(durs)
            mx = max(durs)
            print(
                f"  {len(durs):>4d}  {fmt_us(mn):>10}  {fmt_us(md):>10}  {fmt_us(av):>10}  {fmt_us(mx):>10}  "
                f"{shorten(kname, 48)}"
            )

    # 关键调度计数摘要
    sig = info["signals"]
    print("\n[4] 关键调度信号计数")
    print(
        f"  aten::mm={sig['mm_ops']} | aten::bmm={sig['bmm_ops']} | aten::addmm={sig['addmm_ops']} | "
        f"transpose/t={sig['transpose_ops']} | cudaLaunchKernel={sig['cuda_launch_kernel']} | "
        f"cuLaunch(Driver)={sig['cu_launch_kernel_ex']} | OccupancyQuery={sig['occupancy_queries']} | "
        f"GPU_Memcpy={sig['gpu_memcpy_events']} | Sync={fmt_us(sig['cuda_device_sync_us'])}"
    )

    # 诊断解读
    notes = build_diagnostic_notes(info)
    if notes:
        print("\n[5] 结合教程速查表的自动解读")
        for n in notes:
            print(f"  • {n}")
    print("=" * 96)


def print_compare_report(info_a: Dict[str, Any], info_b: Dict[str, Any]):
    """并排对比两份 trace 的关键性能指标与 GPU 内核变化。"""
    sa = info_a["steady_step"]
    sb = info_b["steady_step"]

    print("=" * 96)
    print("Trace 并排对比报告")
    print(f"  基线 (A): {info_a['file']}")
    print(f"  对比 (B): {info_b['file']}")
    print("=" * 96)

    def avg_step_metric(info, key):
        st = info["steps"]
        if not st:
            return 0.0
        # 若 >=3 步，取后半段稳态步求平均，否则全步平均
        target = st[1:] if len(st) >= 3 else st
        return statistics.mean(s[key] for s in target)

    cpu_a, cpu_b = avg_step_metric(info_a, "cpu_dur_us"), avg_step_metric(info_b, "cpu_dur_us")
    gpu_a, gpu_b = avg_step_metric(info_a, "gpu_dur_us"), avg_step_metric(info_b, "gpu_dur_us")
    cnt_a = sa["gpu_count"] if sa else 0
    cnt_b = sb["gpu_count"] if sb else 0

    cpu_speedup = (cpu_a / cpu_b) if cpu_b > 0 else 0.0
    gpu_speedup = (gpu_a / gpu_b) if gpu_b > 0 else 0.0

    print(f"\n  {'指标 (稳态单步均值)':<24} {'基线 (A)':>16} {'对比 (B)':>16} {'变化 (A / B)':>16}")
    print("  " + "-" * 76)
    print(f"  {'GPU 内核数 / step':<24} {cnt_a:>16d} {cnt_b:>16d} {f'{cnt_b - cnt_a:+d}':>16}")
    print(f"  {'GPU 总耗时 / step':<24} {fmt_us(gpu_a):>16} {fmt_us(gpu_b):>16} {f'{gpu_speedup:.2f}x':>16}")
    print(f"  {'CPU 调度耗时 / step':<24} {fmt_us(cpu_a):>16} {fmt_us(cpu_b):>16} {f'{cpu_speedup:.2f}x':>16}")
    print(
        f"  {'GPU Memcpy 次数 (全程)':<24} {info_a['signals']['gpu_memcpy_events']:>16d} "
        f"{info_b['signals']['gpu_memcpy_events']:>16d} "
        f"{info_b['signals']['gpu_memcpy_events'] - info_a['signals']['gpu_memcpy_events']:>+16d}"
    )
    print(
        f"  {'transpose/t 次数 (全程)':<24} {info_a['signals']['transpose_ops']:>16d} "
        f"{info_b['signals']['transpose_ops']:>16d} "
        f"{info_b['signals']['transpose_ops'] - info_a['signals']['transpose_ops']:>+16d}"
    )

    if sa and sb:
        print(f"\n  [A 稳态内核序列 ({cnt_a} 个)]")
        for i, g in enumerate(sa["gpu_events"], 1):
            print(f"    {i}. {fmt_us(g.get('dur', 0)):>9}  {shorten(g.get('name', ''), 70)}")
        print(f"\n  [B 稳态内核序列 ({cnt_b} 个)]")
        for i, g in enumerate(sb["gpu_events"], 1):
            print(f"    {i}. {fmt_us(g.get('dur', 0)):>9}  {shorten(g.get('name', ''), 70)}")
    print("=" * 96)


def main():
    p = argparse.ArgumentParser(description="解析或对比 PyTorch Profiler 导出的 Chrome Trace JSON")
    p.add_argument("trace", nargs="?", help="单份 trace .json 路径")
    p.add_argument("--compare", nargs=2, metavar=("TRACE_A", "TRACE_B"), help="并排对比两份 trace .json")
    args = p.parse_args()

    if args.compare:
        info_a = parse_trace(args.compare[0])
        info_b = parse_trace(args.compare[1])
        print_compare_report(info_a, info_b)
    elif args.trace:
        info = parse_trace(args.trace)
        print_single_report(info)
    else:
        p.print_help()


if __name__ == "__main__":
    main()
