# PyTorch 性能剖析（Profiling）零基础实战指南

> **“无法测量，就无法优化。”**
>
> 本仓库基于 Hugging Face 广受好评的三篇《PyTorch 性能剖析》系列教程完整构建，并针对 **无管理员权限、无头 Linux 开发机（8×NVIDIA H200）+ Mac 远程连接** 的真实学习场景做了全套代码实现、详细中文注释、远程可视化工具与渐进式进阶实验。

对应三篇原版教程：
1. [第 1 部分：torch.profiler 入门指南](https://huggingface.co/blog/zh/torch-profiler)
2. [第 2 部分：从 nn.Linear 到融合 MLP](https://huggingface.co/blog/zh/torch-mlp-fusion)
3. [第 3 部分：Attention is all you profile](https://huggingface.co/blog/torch-attention-profile)

---

## 开始前：5 分钟建立底层心智模型

如果你是刚接触 GPU 性能分析的 CS 本科生，先记住这 **三个生活化类比**，后面看轨迹图就会豁然开朗：

1. **CPU 是“包工头”，GPU 是“超级工厂”**：
   - 你写的 Python / PyTorch 代码跑在 CPU 上。CPU 自己不做大矩阵乘法，它负责把任务拆成一个个 **GPU 内核（Kernel）**，通过 CUDA API（如 `cudaLaunchKernel` / `cuLaunchKernelEx`）异步发给 GPU 去算。
   - **重要推论**：GPU 算得飞快，但 CPU 派活需要时间。如果每次派的活太小（比如 64×64 小矩阵），工厂 99% 的时间都在发呆等包工头派单——这叫 **开销受限（Overhead-bound）**；只有单次任务足够重，工厂满负荷运转时，才进入理想的 **计算受限（Compute-bound）**。
2. **HBM 是“大仓库”，寄存器 / 共享内存是“手边工作台”**：
   - GPU 显存（HBM，本机 H200 单卡 141 GB）容量大但搬运慢；芯片内部的 **寄存器（Registers）** 和 **共享内存（Shared Memory / SRAM）** 极小但速度快一到两个数量级。
   - 现代深度学习最核心的优化思路就一句话：**算子融合（Kernel Fusion）**——把连续几步运算揉进同一个 GPU 内核里，让中间结果留在“手边工作台”上算完，绝不来回搬进“大仓库”。
3. **本系列最重要的习惯：先猜，再看（Guess first, then look）**：
   - 打开任何一份性能轨迹（Trace）前，**先对照代码大声猜出“我觉得 GPU 上应该启动几个内核、分别是什么”**。
   - 打开轨迹后，如果和你想的一模一样，说明理解扎实；**如果和你想的不一样，别跳过——那个偏差往往就是整份轨迹里最有价值的发现！**

---

## 仓库结构与学习路线

按从易到难的认知顺序组织，教程原版核心脚本全部放在根目录，进阶扩展与辅助工具分门别类放在 `extras/` 与 `tools/`：

```text
profiling/
├── setup_env.sh                            # 第 0 步：无 root 本地环境搭建与自检（零外部污染）
├── run_all.sh                              # 一键复现全部核心实验（加 --with-extras 含进阶实验）
│
├── 01_matmul_add.py                        # 第 1 站：matmul + add，入门 torch.profiler 与 torch.compile
├── 02_linear.py                            # 第 2 站(上)：nn.Linear、stride/view 零拷贝与 GEMM Epilogue
├── 03_simple_mlp.py                        # 第 2 站(中)：GeGLU MLP 与 torch.compile 自动 Triton 融合
├── 03_kernels_mlp.py                       # 第 2 站(下)：Hugging Face Kernels Hub 手写 LigerGEGLUMLP
├── 04_a_naive_attention.py                 # 第 3 站(1/4)：手写朴素注意力（抓出隐藏 Memcpy！）
├── 04_b_inplace_ops_attention.py           # 第 3 站(2/4)：一行 masked_fill_ 消除隐藏 Memcpy
├── 04_c_sdpa_attention.py                  # 第 3 站(3/4)：透视 SDPA 四大后端 (math/efficient/flash/cudnn)
├── 04_d_kernels_attention.py               # 第 3 站(4/4)：BSHD 布局直调独立 FlashAttention-2
│
├── tools/
│   ├── serve_traces.py                     # Mac 远程浏览器一键直连 Perfetto UI 的本地 Web 服务
│   └── analyze_trace.py                    # SSH 终端秒懂轨迹体检 & 两份轨迹并排对比工具
│
└── extras/                                 # 第 4 站：呼应教程课后题与实战迁移的自然延伸
    ├── 05_compile_modes_and_dynamic_shapes.py  # CUDA Graphs 降 CPU 开销 + 动态形状重编译对比
    ├── 06_memory_and_backward_profile.py       # 训练态反向传播、O(S^2) vs O(S) 显存剖析、in-place 报错复现
    ├── 07_mini_transformer_block.py            # 把前面全套技巧合体到一个完整 Transformer Block
    └── 08_nsys_preview.sh                      # 无 root 权限下初探 NVIDIA Nsight Systems (nsys)
```

---

## 第 0 步：环境配置与 Mac 远程查看指南

### 0.1 无 root 权限本地一键配置

本机预装了 NVIDIA NGC 环境（Python 3.12、PyTorch `2.7.0a0+nv25.04`、CUDA 12.9、Triton 3.2.0、`flash_attn 2.7.3`），且系统限制了必须使用虚拟环境安装新包。直接运行：

```bash
bash setup_env.sh
```

它会在**当前目录内**完成以下动作（绝不修改系统目录或 `~/.cache`）：
1. 创建 `.venv`（开启 `--system-site-packages` 复用本机 PyTorch / CUDA / Triton / flash_attn）；
2. 在 `.venv` 中安装与系统 `huggingface-hub 0.34.4` 完全兼容的 `kernels==0.12.2`；
3. 将 Hugging Face 缓存目录 `HF_HOME` 收敛至本仓库的 `.cache/huggingface/`；
4. 自动完成 SDPA 四后端、`LigerGEGLUMLP` 和 `flash_attn_func` 的全套可用性自检。

> **小贴士（多卡开发机习惯）**：本机有 8 张 H200。运行脚本时默认使用 0 号卡；如果想指定某张空闲卡（比如 3 号卡），在任意命令前加 `CUDA_VISIBLE_DEVICES=3` 即可，例如：
> ```bash
> CUDA_VISIBLE_DEVICES=3 .venv/bin/python 01_matmul_add.py --size 64
> ```

---

### 0.2 无头服务器 + Mac 远程查看 Perfetto 轨迹（三种方式任选）

原教程使用 `uvx trace-util` 把轨迹传到公网 Hugging Face Bucket。在无头开发机上，更安全也更顺手的做法是直接用本仓库自带的两个工具：

#### 方式 A（强烈推荐）：Mac 浏览器一键直连 Perfetto UI（不上传任何云端）

1. 在开发机终端启动本地轨迹浏览台（默认只监听 `127.0.0.1`，不对外网暴露）：
   ```bash
   .venv/bin/python tools/serve_traces.py --port 8765
   ```
2. 将服务器的 `8765` 端口映射到你的 Mac：
   - **如果你用 Cursor / VS Code Remote SSH**：端口 `8765` 通常会自动转发；如果没有，在底部 **Ports（端口）** 面板点击 `Forward a Port` 输入 `8765`。
   - **如果你用 Mac 终端直连 SSH**：在 Mac 新开一个终端窗口执行：
     ```bash
     ssh -N -L 8765:127.0.0.1:8765 <你的用户名>@<服务器地址>
     ```
3. 在 Mac 的 Chrome / Safari / Arc 浏览器打开：**http://127.0.0.1:8765**
4. 点击任意轨迹旁的 **「🚀 在 Perfetto 中打开」** —— 网页会通过 Perfetto 官方 `postMessage` 接口直接把 `.json` 推送进 [ui.perfetto.dev](https://ui.perfetto.dev)（全程留在 Mac 本地浏览器内存，**绝不上传任何第三方服务器**），还能直接弹窗看 `.txt` 统计表和诊断摘要！

#### 方式 B（极速排查）：直接在 SSH 终端做“轨迹体检”与并排对比

不用切窗口，跑完实验直接在终端秒看 GPU 内核序列、耗时分布、Occupancy、隐藏 Memcpy 和诊断建议：

```bash
# 查看单份轨迹的详细体检报告
.venv/bin/python tools/analyze_trace.py traces/01_matmul_add/64_bf16_cold_eager.json

# 并排对比两份轨迹的加速比与内核增减
.venv/bin/python tools/analyze_trace.py --compare \
    traces/04_a_naive_attention/8_16_1024_64_eager.json \
    traces/04_b_inplace_ops_attention/8_16_1024_64_eager.json
```

#### 方式 C（离线拖放）：下载 `.json` 到 Mac

在网页点击 **「⬇️ 下载 .json」** 或在 Mac 终端 `scp` 下载，然后直接把 `.json` 文件拖进 [https://ui.perfetto.dev](https://ui.perfetto.dev) 或 Chrome 地址栏输入 `chrome://tracing` 打开。

> **Perfetto 最常用的 4 个操作（记牢这 4 个就够用了）**：
> - **`W` / `S`**：放大 / 缩小时间轴（像打游戏一样顺手）；
> - **`A` / `D`**：向左 / 向右平移时间轴；
> - **`F`**：选中某个矩形条后按 `F`，立刻把它缩放居中到满屏；
> - **鼠标左键横拉框选**：实时测量两个事件之间的精确微秒（µs）间隔。

---

### 0.3 提前剧透：原教程（A100）vs 本机（H200）的 4 个真实屏幕差异

原版三篇博客是在 **NVIDIA A100（Ampere, `sm80`）** 上截的图，而你的机器是更新一代的 **NVIDIA H200（Hopper, `sm90`, CUDA 12.9）**。当你照着教程跑代码时，以下 4 点现象是**完全正常的架构升级特征**，提前知道就不会发懵：

| 你在 A100 博客截图里看到的 | 你在这台 H200 屏幕上实际看到的 | 背后的硬核原因 |
| :--- | :--- | :--- |
| `ampere_bf16_s16816gemm_...` | `nvjet_tst_256x128_..._coopA_NNT` | CUDA 12.9 为 Hopper 架构配备的新一代 WGMMA 矩阵乘内核（后缀 `NNT`/`TNT`/`bias`/`badd` 依然指示布局与 epilogue） |
| GEMM 前出现 `cudaOccupancy...` + `cudaLaunchKernel` | GEMM 直接通过驱动层 `cuLaunchKernelEx` 启动，且 Perfetto 里 **Occupancy 显示 `0%`** | Hopper 协作式内核需要传递 Cluster 等扩展属性，必须走驱动级扩展启动；CUPTI 无法给驱动层启动归因占用率，**`0%` 是测量盲区，不是 GPU 摸鱼**！看它的 `168 regs + 213 KB shmem` 便知它正满血运转 |
| 某些 GEMM 前没有额外小事件 | GEMM 前偶现一个极短的 `Memset (Device)`（`0.7 µs`） | Hopper `coopA` 协作式 GEMM 为内部同步工作区清零，开销不到 1 微秒 |
| SDPA 中 `flash` 快于 `cudnn` | **SDPA 中 `cudnn` (`61.5 µs`) 明显反超 `flash` (`93.0 µs`)！** | PyTorch 内置 `flash` 是面向 sm80 设计的 FlashAttention-2；而本机 cuDNN 9.9 会针对 H200 动态生成原生 **`sm90` Hopper WGMMA** 融合内核！ |

---

## 第 1 站：`torch.profiler` 入门 —— 从 `matmul + add` 开始

对应代码：[01_matmul_add.py](file:///home/wanghaisheng/profiling/01_matmul_add.py)

先花 2 分钟打开 [01_matmul_add.py](file:///home/wanghaisheng/profiling/01_matmul_add.py) 通读里面的中文注释，记住 `torch.profiler` 的标准四步模板：
1. 写好待测函数 `fn(x, w, b)`；
2. 用 `with torch.profiler.record_function("matmul_add"):` 给关键逻辑块贴上可读标签；
3. 配好 `schedule(wait=1, warmup=1, active=3, repeat=1)` 状态机（跳过第 0 步杂音 → 第 1 步内部预热 → 正式记录第 2、3、4 步），循环里每步结尾调用 `prof.step()`；
4. 导出两类产物：**性能统计表（`.txt`）**看“谁最耗时”，**性能轨迹（`.json`）**看“何时发生、为何卡顿”。

> **看统计表必懂的一个概念：`Self` vs `Total`**
> - **`Self CPU / CUDA`**：仅算这个事件**自己**干活的时间，不含它内部调用的子函数；
> - **`CPU / CUDA total`**：包含自己 + 所有嵌套子调用的总时间。
> 就像“做一顿饭”总耗时 30 分钟（`total`），其中切菜 5 分钟、炒菜 25 分钟，那么“做一顿饭”本身的协调时间（`self`）可能只有 0 分钟。如果某一行 `total ≫ self`，就要往它里面一层层钻！

### 实验 1.1：64×64 冷启动 —— 认识“开销受限”与冷启动空窗

```bash
.venv/bin/python 01_matmul_add.py --size 64
.venv/bin/python tools/analyze_trace.py traces/01_matmul_add/64_bf16_cold_eager.json
```

**你会亲眼看到（本机 H200 实测）**：
- 统计表底部：`Self CPU time total: ~912 µs`，而 `Self CUDA time total: ~10.9 µs`（3 步合计）——**GPU 耗时不到 CPU 的 1.2%**！这就是典型的 **开销受限（Overhead-bound）**。
- 逐轮拆解：`ProfilerStep#2` 的 CPU 耗时高达 **785.3 µs**，而 `#3` 只有 **74.0 µs**、`#4` 只有 **44.0 µs**（首步比稳态慢 **13 倍**！）。在 Perfetto 中放大 `#2`，会看到进入 `matmul_add` 到真正派发 `aten::matmul` 之间有一大片空白——那是 cuBLAS 启发式选核与模块懒加载带来的**一次性冷启动开销**。

### 实验 1.2：加上 `--warmup`，并揭开 CPU/GPU 初始偏移的秘密

```bash
# 1) 进入 profiler 前手动预热 3 轮 + torch.cuda.synchronize()
.venv/bin/python 01_matmul_add.py --size 64 --warmup
.venv/bin/python tools/analyze_trace.py traces/01_matmul_add/64_bf16_warm_eager.json

# 2) 把 schedule 改成 wait=0, warmup=0，在 Perfetto 的 GPU 泳道里抓出 Activity Buffer Request
.venv/bin/python 01_matmul_add.py --size 64 --warmup --wait 0 --warmup_steps 0 --active 3
.venv/bin/python tools/analyze_trace.py traces/01_matmul_add/64_bf16_warm_eager_w0_wu0_a3.json
```

**看什么**：
- 预热后 `#2` 的冷启动大幅收窄；记住：**预热并没有消灭初始化开销，只是把它移出了正式采样窗口**，让我们能看清稳态性能。
- 设置 `wait=0, warmup=0` 后，轨迹里会冒出 `Activity Buffer Request`——这是剖析器向 GPU 申请自身日志缓冲区导致的，解释了为什么 CPU 发射和 GPU 首次执行之间有一段偏移，以及为什么偶发会在两个内核间出现空隙。

### 实验 1.3：透视调用链 & 3D 批量矩阵乘（`aten::mm` → `aten::bmm`）

```bash
.venv/bin/python 01_matmul_add.py --size 64 --batch 8 --warmup
.venv/bin/python tools/analyze_trace.py traces/01_matmul_add/b8_64_bf16_warm_eager.json
```

**看什么**：在 2D 模式下，`aten::matmul` 下沉调用的是 `aten::mm`；加上 `--batch 8` 变成 3D 张量 `[8, 64, 64]` 后，关键信号里变成 `aten::mm=0 | aten::bmm=3`！PyTorch 根据维度自动分发给了批量矩阵乘后端。

### 实验 1.4：放大到 4096×4096 —— 转为“计算受限”，并观察同内核耗时抖动

```bash
# 标准 3 步剖析
.venv/bin/python 01_matmul_add.py --size 4096 --warmup
.venv/bin/python tools/analyze_trace.py traces/01_matmul_add/4096_bf16_warm_eager.json

# 连续采 20 步，观察同一个内核的 min / median / avg / max 波动
.venv/bin/python 01_matmul_add.py --size 4096 --warmup --wait 0 --warmup_steps 0 --active 20
.venv/bin/python tools/analyze_trace.py traces/01_matmul_add/4096_bf16_warm_eager_w0_wu0_a20.json
```

**本机 H200 实测**：
- 4096×4096 稳态单步：GPU 耗时跃升至 **193.6 µs**（GEMM `169.1 µs` + 加法 `23.8 µs`），而 CPU 调度只需 **49.3 µs**——成功转为 **计算受限（Compute-bound）**！
- 20 轮采样中，一模一样的 GEMM 内核耗时在 `168.5 µs ~ 175.6 µs` 间波动（GPU Boost 频率、温升、功耗策略、驱动后台任务都会导致波动）。**工程铁律：做性能评测绝不能只看平均值，一定要结合轨迹和中位数！**

### 实验 1.5：`torch.compile` 在单算子上的真相 + 原生 `torch.addmm` 练习

```bash
# 开启 torch.compile
.venv/bin/python 01_matmul_add.py --size 4096 --warmup --compile

# 教程 NOTE 课后练习：直接调用原生 torch.addmm
.venv/bin/python 01_matmul_add.py --size 4096 --warmup --op addmm

# 并排对比 Eager vs Compile
.venv/bin/python tools/analyze_trace.py --compare \
    traces/01_matmul_add/4096_bf16_warm_eager.json \
    traces/01_matmul_add/4096_bf16_warm_compile.json
```

**这一步会打破很多初学者对 `torch.compile` 的盲目迷信（本机 H200 实测）**：

| 模式（4096×4096 bf16 稳态单步） | CPU 调度耗时 | GPU 实际执行的事件序列 | GPU 总耗时 |
| :--- | :---: | :--- | :---: |
| `eager` (`matmul + add`) | **49.3 µs** | `nvjet_..._bz_NNT` (169.1 µs) + `vectorized_elementwise_add` (23.8 µs) | 193.6 µs |
| `compile` (`default`) | **79.3 µs (↑1.6×)** | **`Memcpy DtoD` (16.3 µs)** + `nvjet_..._badd_NNT` (172.6 µs) | 189.6 µs |
| `eager` 原生 `torch.addmm` | **52.8 µs** | **`Memcpy DtoD` (16.0 µs)** + `nvjet_..._badd_NNT` (171.8 µs) | 188.5 µs |

**三个核心洞察**：
1. **看清 `torch.compile` 运行时架构**：在 Perfetto 的 CPU 轨道中，每次调用都会依次走 `TorchDynamo Cache Lookup`（检查形状/dtype/设备是否命中缓存）→ `Torch-Compiled Region` → `AOTDispatcher Runtime Wrapper` → `Call CompiledFxGraph <hash>`（多轮哈希一致说明命中缓存，生成代码藏在 `/tmp/torchinductor_<user>/`）。
2. **调度层融合 ≠ GPU 单内核融合**：Inductor 把 `matmul + add` 改写成了 `aten::addmm`，但因为 cuBLAS 的 `badd` epilogue 要求输出缓冲区先装好偏置 `b`，底层多了一次 **16.3 µs 的隐藏 `Memcpy DtoD`**（拷贝 32 MiB 的 `b`）！
3. **单算子下 CPU 开销反升**：每次都要走一遍 Dynamo 缓存检查与包装帧，只有多算子堆叠的大模型才能把这笔固定开销平摊掉（课后练习“如何用 `reduce-overhead` 压低 CPU 开销”见进阶实验 `extras/05`！）。

---

## 第 2 站：从 `nn.Linear` 到融合 MLP

对应代码：[02_linear.py](file:///home/wanghaisheng/profiling/02_linear.py)、[03_simple_mlp.py](file:///home/wanghaisheng/profiling/03_simple_mlp.py)、[03_kernels_mlp.py](file:///home/wanghaisheng/profiling/03_kernels_mlp.py)

### 实验 2.1：拆解单个 `nn.Linear`（`y = x @ W.T + b`）

```bash
# 先演示 stride/view 零拷贝原理，再剖析 Eager nn.Linear
.venv/bin/python 02_linear.py --batch 1024 --in_dim 32 --out_dim 64 --demo_stride

# 开启 --compile 对比
.venv/bin/python 02_linear.py --batch 1024 --in_dim 32 --out_dim 64 --compile

# 并排对比 Eager vs Compile
.venv/bin/python tools/analyze_trace.py --compare \
    traces/02_linear/1024_32_64_eager.json \
    traces/02_linear/1024_32_64_compile.json
```

**看什么（本机 H200 实测）**：
- **为什么没有单独的 `aten::add`？** 因为 `nn.Linear` 有 `bias=True` 时直接调用 `aten::addmm`，GPU 上只跑 **1 个**内核：`nvjet_tst_64x8_64x16_1x2_h_bz_bias_TNT`（`3.1 µs`）——名字里的 **`bias`** 表示偏置已折叠进 GEMM 写回阶段（**Epilogue**），**`TNT`** 表示权重直接按转置布局读取！
- **为什么 `aten::t` 的 CUDA 耗时是 `0.000us`？** 运行 `--demo_stride` 你会亲眼看到 `T = M.t()` 与 `M` 的底层内存地址 `data_ptr` 完全一致，它只在 CPU 上互换了 `shape` 和 `stride` 元数据，一个字节都没搬！
- **为什么 `--compile` 帮不了单个 Linear？** 对比结果一目了然：GPU 跑的仍是**逐字节完全相同**的 `nvjet_..._bias_TNT`（`3.1 µs`）；`--compile` 唯一干的事是在编译期把转置步长算死，让 CPU 侧 `transpose/t` 次数从 **6 次降为 0 次**。**编译器至少需要两个以上可合并的算子，才能发挥融合威力！**

### 实验 2.2 & 2.3：堆叠三个 Linear 构成 GeGLU MLP —— 亲眼见证 Triton 算子融合！

`SimpleGeGLUMLP` 的前向逻辑是：`down_proj(GELU_tanh(gate_proj(x)) * up_proj(x))`。
**先猜，再看！** Eager 模式下 GPU 上应该启动几个核心计算内核？答案：**5 个**（3 个无偏置 GEMM + 1 个 GeLU + 1 个逐元素乘法）。来验证：

```bash
# 1) Eager 模式 GeGLU MLP
.venv/bin/python 03_simple_mlp.py --batch 64 --seq 128 --dim 768 --hidden 3072

# 2) Compile 模式 GeGLU MLP
.venv/bin/python 03_simple_mlp.py --batch 64 --seq 128 --dim 768 --hidden 3072 --compile

# 3) 手工调优内核 LigerGEGLUMLP（顺带校验数值等价性）
.venv/bin/python 03_kernels_mlp.py --batch 64 --seq 128 --dim 768 --hidden 3072 --verify
```

用终端对比工具一看便知全貌：

```bash
.venv/bin/python tools/analyze_trace.py --compare \
    traces/03_simple_mlp/64_128_768_3072_eager.json \
    traces/03_simple_mlp/64_128_768_3072_compile.json

.venv/bin/python tools/analyze_trace.py --compare \
    traces/03_simple_mlp/64_128_768_3072_compile.json \
    traces/03_kernels_mlp/64_128_768_3072_eager.json
```

**本机 H200 实测数据对比（`B=64, S=128 -> M=8192, D=768, FF=3072, bf16`）**：

| 实现方案 | 3 个 GEMM 内核（合计 38.7×3 GFLOP） | 激活 + 门控乘法 GPU 耗时 | CPU `transpose/t` | 单步总 GPU 耗时 | 是否有编译前置开销 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Eager MLP** (`03_simple_mlp`) | `gate`/`up`: `256x128_coopA` (~56 µs×2)<br>`down`: `192x128_coopB` (~52 µs) | `gelu` (30.8 µs) + `mul` (36.5 µs) = **67.3 µs**<br>（48 MiB 中间张量 `h` 完整写出+读回 HBM！） | 18 | 233.9 µs | 否 |
| **Compiled MLP** (`03_simple_mlp --compile`) | 完全相同的 3 个 cuBLAS GEMM | **`triton_poi_fused_gelu_mul_0`** = **58.9 µs**<br>（合并为 1 个 Triton 内核，16 regs，零 HBM 往返） | **0** | 224.0 µs | 是（Dynamo/Guard + 遇新形状会重编译） |
| **Liger MLP** (`03_kernels_mlp`) | 完全相同的 3 个 cuBLAS GEMM | **`_geglu_tanh_forward_kernel`** = **45.3 µs**<br>（手写融合 Triton 内核，比 Eager 快 **1.49×**！） | 18 | **211.5 µs** | **否**（一套参数通吃任意动态形状） |

**一定要品出这 3 个细节**：
1. **同样 38.7 GFLOP，为何 GEMM 选了两种内核？** `gate`/`up` 是 `[8192, 768] @ [768, 3072]`，而 `down` 是 `[8192, 3072] @ [3072, 768]`。cuBLAS 根据矩阵长宽比自动为 `down_proj` 挑了更合身的 `192x128_coopB` 分块策略，反而更快 ~5 µs！
2. **如何解码 Inductor 生成的内核名 `triton_poi_fused_gelu_mul_0`？**
   - `triton`：由 TorchInductor 的 Triton 后端自动生成；
   - `poi`：pointwise 逐元素算子（规约叫 `red`，持久规约叫 `per`，在进阶实验 `07` 中你会见到 `triton_per_fused_...`！）；
   - `fused_gelu_mul`：被打包进同一个芯片内循环的算子清单；
   - `0`：图内编号。
3. **`torch.compile` vs 手写 `LigerGEGLUMLP` 怎么选？** 不是“谁更高级”，而是**静态形状编译特化 vs 动态形状零重编译**的工程权衡（在 `extras/05` 中你会亲眼看到输入序列长度变化时两者的巨大反差）。

---

## 第 3 站：Attention is all you profile（注意力剖析全景）

对应代码：[04_a_naive_attention.py](file:///home/wanghaisheng/profiling/04_a_naive_attention.py)、[04_b_inplace_ops_attention.py](file:///home/wanghaisheng/profiling/04_b_inplace_ops_attention.py)、[04_c_sdpa_attention.py](file:///home/wanghaisheng/profiling/04_c_sdpa_attention.py)、[04_d_kernels_attention.py](file:///home/wanghaisheng/profiling/04_d_kernels_attention.py)

默认配置：`batch=8, heads=16, seq=1024, head_dim=64, bf16`。仅单份 `scores = Q @ K^T` 矩阵（`[8, 16, 1024, 1024]`）就重达 **256 MiB**！

### 实验 3.1 & 3.2：手写朴素注意力 vs 一行原地改写（抓出隐藏的 128 µs `Memcpy`！）

```bash
# 1) 手写朴素版（先猜：5 步运算 -> 应该启动 5 个主要计算内核？打开看看！）
.venv/bin/python 04_a_naive_attention.py

# 2) 只把 masked_fill 改成 masked_fill_（多一个下划线）
.venv/bin/python 04_b_inplace_ops_attention.py

# 3) 终端并排对比：亲眼见证 128.1 µs 的 Memcpy DtoD 灰飞烟灭！
.venv/bin/python tools/analyze_trace.py --compare \
    traces/04_a_naive_attention/8_16_1024_64_eager.json \
    traces/04_b_inplace_ops_attention/8_16_1024_64_eager.json
```

**啊哈瞬间**：
- `04_a` 里竟然在 `mul` 和 `masked_fill` 之间冒出了一个 **128.1 µs 的 `Memcpy DtoD`**！原因是 `masked_fill` 是非原地操作，PyTorch 先把 256 MiB 的 `scores` 完整拷贝了一份新副本，再往副本里填 `-inf`。
- 仅仅改成 `scores.masked_fill_(mask, float("-inf"))`，`Memcpy DtoD` 彻底消失，单步 GPU 耗时从 **1.082 ms 降到 949.1 µs（快 1.14×）**，还白省 256 MiB 显存！
- **安全警告**：之所以这里能用 `masked_fill_`，是因为外层套了 `torch.no_grad()`（推理无反向传播）；**训练态随意原地改写被 autograd 保存的张量会直接报错**（见 `extras/06` 现场演示）。

### 实验 3.3 & 3.4：PyTorch SDPA 四大后端 + 独立 `flash_attn_func` 全面对决

```bash
# 依次剖析 math / efficient / flash / cudnn / auto 全部 5 种配置
.venv/bin/python 04_c_sdpa_attention.py --backend all

# 独立 FlashAttention-2（BSHD 布局，省去 transpose）
.venv/bin/python 04_d_kernels_attention.py

# 用终端体检器细看每个后端的寄存器、共享内存、Occupancy 与内核名：
.venv/bin/python tools/analyze_trace.py traces/04_c_sdpa_attention/8_16_1024_64_math_eager.json
.venv/bin/python tools/analyze_trace.py traces/04_c_sdpa_attention/8_16_1024_64_efficient_eager.json
.venv/bin/python tools/analyze_trace.py traces/04_c_sdpa_attention/8_16_1024_64_flash_eager.json
.venv/bin/python tools/analyze_trace.py traces/04_c_sdpa_attention/8_16_1024_64_cudnn_eager.json
.venv/bin/python tools/analyze_trace.py traces/04_d_flash_kernels/8_16_1024_64_flashattn.json
```

**震撼全景表（本机 NVIDIA H200 实测，`B=8, H=16, S=1024, D=64, bf16`）**：

| 方案 | GPU 事件数 / 步 | 稳态 GPU 耗时 | 相对 Naive 加速 | `transpose` 次数 (3步) | 核心 GPU 内核与资源指纹 | 轨迹教会我们的核心一课 |
| :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| `04_a` Naive | 7 | 1,082 µs | 1.00× | 3 | 2 GEMM + mul + **Memcpy** + mask + softmax | 抓出 out-of-place `masked_fill` 藏着的 **128 µs `Memcpy DtoD`** |
| `04_b` In-place | 6 | 949 µs | 1.14× | 3 | 同上，**无 Memcpy** | 一行 `masked_fill_` 省去拷贝与 256 MiB 显存（仅限 `no_grad`） |
| `04_c` SDPA `math` | **22** | **2,025 µs** | **0.53× (反慢!)** | 3 | `sm90_xmma_gemm_f32...` + `triu_tril` + `_safe_softmax` | 兜底参考实现：升 FP32 丢了 bf16 吞吐、每轮重建掩码、防 NaN 安全 Softmax |
| `04_c` SDPA `efficient` | **1** | 176.5 µs | **6.13×** | 12 | `fmha_cutlassF_bf16_aligned_64x64_rf_sm80` (128 reg, 19KB shmem, 25% occ) | xFormers/CUTLASS 单内核融合，全程留在 bf16 + Tensor Core |
| `04_c` SDPA `flash` (`auto` 默认) | **1** | 93.0 µs | **11.6×** | 12 | `pytorch_flash::flash_fwd_kernel` (**255 reg**, 49KB shmem, **13% occ**) | FlashAttention-2 分块 + 在线 Softmax 永不写回 `[S, S]`；**低 Occupancy 是刻意用重片上资源换零 HBM 往返！** |
| `04_d` 独立 `flash_attn` | **1** | 87.4 µs | **12.4×** | **0** | `flash_fwd_kernel` (255 reg, 49KB shmem, 13% occ) | 原生 `[B, S, H, D]` 布局省掉 12 次 `aten::transpose`；同时体会 CUDA 扩展内核的版本绑定痛点 |
| `04_c` SDPA `cudnn` | 1 (+0.7µs memset) | **61.5 µs** | **17.6× 🏆** | **0** | `cudnn_generated_fort_native_sdpa_sm90_..._wgmma_f16_knob_32_64x256x64` (168 reg, **230KB shmem**, `0%` 盲区) | 原生 Hopper `sm90` WGMMA 动态生成内核在 H200 上称王！零 transpose，但驱动层 `cuLaunchKernel` 导致 CUPTI 报 `0%` 盲区，且调优耗时挪进了库内部 |

**初学者最容易拍案叫绝的两个“反直觉”知识点**：
1. **为什么 FlashAttention-2 速度飞快，Perfetto 里 `est. achieved occupancy` 却只有惨淡的 `13%`？**
   - 传统教科书常说“Occupancy 越高越好”，但 Occupancy 高只是为了靠大量并发 Warp **掩盖访存延迟**，并不代表计算本身高效。
   - FlashAttention 每个线程直接吃满 **255 个寄存器** + 整个线程块吃掉 **49 KB 共享内存**，一个 SM 里只能塞进 2 个线程块（约 8 个 Warp / 64 个上限 ≈ `12.5%~13%`）——它是**故意牺牲并发数，换取把整个 K/V 分块死死按在芯片内部做极限复用，彻底消灭 256 MiB 矩阵往返 HBM 的天价运费**！
2. **为什么 SDPA `cudnn` 的 CPU 轨迹干净得像一张白纸（0 次 transpose），CPU 耗时却未必最低？**
   - 当你在轨迹里看到“ATen 算子突然变少了”，先别急着欢呼——有时工作并没有消失，只是被**打包藏进了闭源库（cuDNN 的执行计划/knob 选择）内部**，表现为一个粗壮不透明的 CPU 条。学会对比 CPU total 耗时，才能不被“干净的表面”蒙蔽！

---

## 第 4 站：进阶巩固与实战迁移（`extras/`）

学完三篇教程后，以下 4 个脚本沿着你的认知曲线自然向前迈出一步，直接回答你脑海里一定会冒出的 4 个后续问题：

### 进阶 5：解答 Part 1 & Part 2 课后题 —— CUDA Graphs 与动态形状重编译

```bash
.venv/bin/python extras/05_compile_modes_and_dynamic_shapes.py
```

- **本机实测 A（小算子 8 连乘加）**：`eager` **105.3 µs** → `compile(default)` **129.8 µs**（反而变慢）→ `compile(mode="reduce-overhead")` 启用 **CUDA Graphs** 后暴降至 **45.0 µs（快 2.34×）**！打开 `traces/05_compile_modes/labA_compile_reduce_overhead.json` 能亲眼看到 `cudaGraphLaunch`。
- **本机实测 B（序列长度动态变化 `128 → 256 → 512 → 192`）**：`compile(static)` 首次遇到新形状会卡顿 **378 ms / 450 ms** 重编译；`compile(dynamic=True)` 仅首次泛化编译后稳定；而手写 `LigerGEGLUMLP` 全程稳定在 **0.19 ~ 0.51 ms**，零重编译尖峰！

### 进阶 6：从推理走向训练 —— 反向传播、峰值显存剖析与 in-place 报错复现

```bash
.venv/bin/python extras/06_memory_and_backward_profile.py
```

- **实验 A**：现场复现训练态下对 `softmax` 输出做原地修改时，PyTorch Autograd 的 `_version` 版本号保护报错。
- **实验 B（本机 H200 训练态前向+反向峰值显存实测，`B=4, H=16, D=64, bf16`）**：

  | 序列长度 `seq` | Naive Attention 峰值显存 | SDPA Flash 峰值显存 | 显存节省倍数 |
  | :---: | :---: | :---: | :---: |
  | 512 | 244.3 MiB | 108.3 MiB | 2.3× |
  | 1024 | 745.0 MiB | 152.5 MiB | 4.9× |
  | 2048 | 2,708.0 MiB | 241.0 MiB | 11.2× |
  | **4096** | **10,480.0 MiB (10.2 GiB)** | **418.0 MiB** | **25.1×** |

- **实验 C**：演示开启 `profile_memory=True` + `record_shapes=True` 并按 `self_cuda_memory_usage` 排序抓“显存刺客”，同时在 Perfetto 中观察完整的前向 + 反向（`flash_bwd_kernel`）时间线。

### 进阶 7：融会贯通 —— 把全套优化合体到一个完整 Transformer Block

```bash
.venv/bin/python extras/07_mini_transformer_block.py
.venv/bin/python tools/analyze_trace.py --compare \
    traces/07_mini_transformer_block/block_naive.json \
    traces/07_mini_transformer_block/block_sdpa_compile.json
```

**本机 H200 端到端实测（`B=8, S=1024, D=1024, H=16, FF=3072, bf16`，严格同权重并校验数值一致）**：

| 实现方案 | 单步 GPU 内核数 | GPU 中位耗时 | 相对 Naive 加速 | 核心变化 |
| :--- | :---: | :---: | :---: | :--- |
| `naive` | **40 个** | 1.899 ms | 1.00× | 手写 RMSNorm + 朴素 Attention（含 Memcpy）+ 朴素 GeGLU |
| `liger_hub_sdpa` | **15 个** | 0.627 ms | **3.03×** | `LigerRMSNorm` + `SDPA(flash)` + `LigerGEGLUMLP`，零编译延迟 |
| `sdpa_compile` | **14 个** | **0.549 ms** | **3.46×** | Inductor 把 RMSNorm (`triton_per_fused_...`)、GeGLU、残差加法全融合！ |

### 进阶 8：入门之后的下一站 —— 无 root 权限初探 NVIDIA Nsight Systems (`nsys`)

当你将来排查多卡 NCCL 通信、多 CUDA Stream 重叠或 DataLoader I/O 瓶颈时，会用到工业级系统剖析器 `nsys`。本机已装好 `nsys 2025.2`，运行：

```bash
bash extras/08_nsys_preview.sh
```

> **两大无头非 root 实战经验**：
> 1. 本机 `perf_event_paranoid=4` 无 root 权限，加上 `--sample=none --cpuctxsw=none` 就能无报错抓取完整的 CUDA + NVTX 时间线；
> 2. **切勿同时嵌套 `nsys` 与 `torch.profiler`**：两者底层会争抢同一个 CUPTI 硬件接口！用 `nsys` 时应使用轻量的 `torch.cuda.nvtx.range(...)` 打标签。
> 3. 生成的 `traces/08_nsys/sdpa_compare.nsys-rep` 可用 `scp` 下载到 Mac，用免费官方软件 **NVIDIA Nsight Systems macOS GUI** 直接打开（Mac 无需独显）。

---

## 第 5 站：性能轨迹阅读速查表（收藏备用）

下次打开陌生项目的性能统计表或 Perfetto 轨迹时，直接按这张表对号入座：

| 类别 | 你看到的现象 | 通常意味着什么 / 下一步怎么查 |
| :--- | :--- | :--- |
| **统计表** | `Self CPU time total` ≫ `Self CUDA time total`（ms vs µs） | **开销受限**：CPU 派发成了瓶颈。尝试增大 batch/尺寸、算子融合或 CUDA Graphs（`mode="reduce-overhead"`） |
| **统计表** | `Self CPU` ≈ `Self CUDA`（或 GPU 更大，且均为 ms 级） | **计算/访存受限**：GPU 真正在干活，优先优化占比最高的 CUDA 内核 |
| **统计表** | 某行 `CPU total` ≫ `Self CPU` | 真正耗时在它调用的子算子里，沿着调用链往下钻 |
| **统计表** | `aten::t` / `transpose` / `view` / `reshape` 的 CUDA 耗时为 `0.000us` | 纯 CPU 元数据（stride/shape）改写，零数据拷贝，不启动 GPU 内核 |
| **CPU 泳道** | 首个 `ProfilerStep` 比后续步宽得多 | **冷启动开销**（cuBLAS 选核、工作区分配、懒加载）。剖析前加 `--warmup` + `torch.cuda.synchronize()` |
| **CPU 泳道** | 采样末尾出现一条极长的 `cudaDeviceSynchronize` | 剖析器在等 GPU 把队列跑完以便收集数据；若 GPU 活很小但同步很长，说明开销受限 |
| **CPU 泳道** | 没写拷贝代码却出现 `cudaMemcpyAsync` | 隐藏的 `Memcpy DtoD`：常见于 `addmm` epilogue 偏置拷贝，或 out-of-place 算子（如 `masked_fill`） |
| **CPU 泳道** | 出现 `cudaOccupancyMaxActiveBlocksPerMultiprocessor` | 后方紧跟重型自适应内核（如 A100 上的 GEMM/卷积）；逐元素轻量内核无需查询 |
| **GPU 泳道** | 出现 `Activity Buffer Request` 或首步内核间偶发空隙 | Profiler 自身申请日志缓冲区；多跑几轮（如 `active=20`）若只出现一次即可放心排除 |
| **GPU 泳道** | 同一内核多轮耗时参差不齐 | GPU 睿频/温升/功耗调度/驱动后台任务导致；**永远看中位数和分布，别只看平均值** |
| **GPU 泳道** | 内核很快但 `Occupancy` 只有 ~13% | 查寄存器与共享内存！很可能是 FlashAttention 类刻意高片上资源复用的高效内核 |
| **GPU 泳道** | `cuLaunchKernel` / `cuLaunchKernelEx` 启动且 `Occupancy = 0%` | **CUPTI 对驱动层 API 的统计盲区**（在 H200 GEMM 和 cuDNN SDPA 中非常常见），并非 GPU 空转 |
| **Compile** | `TorchDynamo Cache Lookup` + `CompiledFxGraph <hash>` | 每次调用都会校验输入元数据；多轮哈希一致说明命中缓存；单算子下 CPU 固定开销可能反升 |
| **Compile** | 出现 `triton_poi_fused_...` / `triton_per_fused_...` | Inductor 成功把多个逐元素/规约算子融合成单个 Triton 内核，省去了中间张量往返 HBM！ |

---

## 一键复现与参考资料

如果你想一口气跑完所有核心实验（含生成全套轨迹供 `serve_traces.py` 浏览）：

```bash
# 仅运行三篇教程全部核心实验（约 1 分钟）
bash run_all.sh

# 运行核心实验 + 全部 4 个进阶扩展实验（约 2 分钟）
bash run_all.sh --with-extras
```

参考资料：
- [Hugging Face Blog (Part 1, 中文): PyTorch 性能剖析 — torch.profiler 入门指南](https://huggingface.co/blog/zh/torch-profiler)
- [Hugging Face Blog (Part 2, 中文): PyTorch 性能剖析 — 从 nn.Linear 到融合 MLP](https://huggingface.co/blog/zh/torch-mlp-fusion)
- [Hugging Face Blog (Part 3, EN): Profiling in PyTorch — Attention is all you profile](https://huggingface.co/blog/torch-attention-profile)
- [官方配套原始脚本仓库: `ariG23498/profiling-pytorch`](https://huggingface.co/datasets/ariG23498/profiling-pytorch)
- [Perfetto Trace Viewer](https://ui.perfetto.dev)
