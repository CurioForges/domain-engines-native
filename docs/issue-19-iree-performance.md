# #19 IREE CPU / Vulkan 同口径专项复测

**结论：业主于 2027-01-02 21:06 确认正式采用 IREE local-sync CPU。**以下数据是用户 2027-01-02 20:55 的独立专项复测，非前一次三样本探查，也非生产部署。PR #37 在专项复测期间保持草稿。

## 口径与原始材料

- HUR Windows 11 x64，Intel Core i5-13600K 14C/20T、RTX 2000 Ada 16GB（PCI 01:00.0）。
- 同一固定 Pyannote segmentation-3.0 F32 checkpoint（da85c29829d4002daedd676e012936488234d9255e65e86dfab9bec6b1729298）；同一次 typed ONNX 输入 MLIR SHA256 802b186076e5e361c3e94d6876016e9e068fb5152a52f0ccb4752adfc882eb2d。IREE 同一版本 e4a3b0405d7d23554da26403658d0e8c3c5ecf25。CPU LLVM CPU host 与 Vulkan ampere 目标分别编译（CPU VMFB 41c825771a1e34d4711519738db07b2975ccdc665161cd2398658e7d52476426；Vulkan VMFB 6a9209caddb8fb41991d4b3a0ce43044a762a184524f05c8fcc821792a52f640）；两份中间 Flow IR 均为 109 dispatch sites，8 个 589 次循环。目标 ISA 与浮点细节不同，计算语义相同，不要求 VMFB 或输出逐字节相同。
- 同一个真实语音混合的10秒、160000个FP32输入，SHA256 4d089aad91a694587f73bf489dd26a0e2280bb18590577e26d5d9ed4ac7d1b60，输出 [1,589,7]。设备/模型只初始化一次，每次单独上传相同输入，执行原生同步 module.main_graph，读取结果，再释放该次 buffer；预热3次，正式20次（iteration 3–22），串行，无并发。CPU/Vulkan 单独进程，使用同一测试源码；IREE HAL IR 的同步 stub 明示 hal.fence.await，非异步 enqueue 计时。H2D/D2H 都正常等待。
- 两端各23次输出哈希在各自设备内完全一致，各589帧 argmax均与官方参考一致（0差异），CPU-Vulkan 最大 log-score 差 9.63211e-5；与原模型最大差 CPU 1.06812e-4、Vulkan 4.81606e-5。无意更换精度、模型、窗口。
- [原始测试 CSV、统计、IR 摘要及 GPU 采样](evidence/issue-19-iree-performance/)；[实测 benchmark 源](../native/pyannote/benchmark-iree.rs)（仅测量，不是运行时改动）。完整 MLIR、VMFB、全部46个输出和参考、原始运行日志、本机输入、编译日志、源码与 Nsight 失败日志保留在用户本地仓库 target/issue19-overlap-probe/benchmark，未提交权重或 VMFB。原始 CSV 散列见下方。
- 复现：使用已完成的 export-overlap.py 生成 typed ONNX MLIR，再分别用 iree-compile --iree-input-type=onnx --iree-hal-target-backends=llvm-cpu --iree-llvmcpu-target-cpu=host 与 --iree-input-type=onnx --iree-hal-target-device=vulkan --iree-vulkan-target=ampere，分别输出 cpu.vmfb、vulkan.vmfb。为 benchmark 源临时在 src/iree.rs 增加 #[cfg(test)] #[path = "../native/pyannote/benchmark-iree.rs"] mod overlap_benchmark;，cargo test --release --locked --offline --lib --no-run 后恢复临时 hook。设置 OVERLAP_BENCH_DIR（父目录 mixed-exact.f32 和 mixed-exact.ref）、OVERLAP_BENCH_MODE=cpu 或 vulkan、OVERLAP_BENCH_COUNT=23，分别运行该测试二进制 --exact iree::overlap_benchmark::benchmark_pyannote_same_window --ignored --nocapture。Vulkan URI 是本机明确的 PCI01设备；换设备应使用 IREE 枚举的精确 URI。

## 冷启动及卸载（ms，实测一次）

| 阶段 | CPU local-sync | Vulkan |
|---|---:|---:|
| Runtime instance 初始化 | 0.052 | 0.023 |
| Driver + 设备初始化 | 0.057 | 531.911 |
| 读取 VMFB | 3.973 | 5.148 |
| VM bytecode 创建 | 0.104 | 0.122 |
| Session 创建 | 0.043 | 0.039 |
| Module append（含初始化执行） | 0.186 | 874.061 |
| 整体模型/Session 加载（上述4项合计） | 4.306 | 879.370 |
| 最终卸载 | 0.362 | 157.857 |

## 正式20次（ms）

| 阶段/设备 | min | 中位数 | mean | P95（nearest rank） | max |
|---|---:|---:|---:|---:|---:|
| CPU 输入上传 | 0.110 | 0.155 | 0.168 | 0.242 | 0.247 |
| Vulkan 输入上传 | 1.754 | 3.264 | 4.718 | 5.370 | 32.803 |
| CPU 同步推理 | 740.397 | 784.040 | 795.273 | 852.374 | 1048.716 |
| Vulkan 同步推理 | 4323.841 | 11086.959 | 12535.061 | 20344.748 | 26714.583 |
| CPU 输出读取 | 0.010 | 0.016 | 0.017 | 0.029 | 0.034 |
| Vulkan 输出读取 | 0.488 | 0.886 | 2.596 | 3.594 | 29.910 |
| CPU 单次释放 buffer | 0.003 | 0.005 | 0.006 | 0.012 | 0.013 |
| Vulkan 单次释放 buffer | 0.325 | 0.560 | 2.991 | 3.406 | 46.234 |
| CPU 端到端 | 740.623 | 784.216 | 795.465 | 852.507 | 1048.882 |
| Vulkan 端到端 | 4326.446 | 11131.235 | 12545.367 | 20349.498 | 26749.157 |

同步推理中位数 Vulkan/CPU **14.14 倍**，平均 15.76倍；最好的 Vulkan 4.32s 仍慢于 CPU 最慢的1.05s。整个窗口输入640000 bytes、输出16492 bytes，显式上传读取平均合计7.314ms vs Vulkan 推理12535.061ms，占端到端约0.058%，所以外部上传和读取不是瓶颈。加载不在20次推理内，不能解释差异。

## 算子/搬运/同步的定位依据

IREE 编译 Flow IR 实际 109 个 dispatch sites，8个独立 LSTM 前向/反向循环，每个循环589次；循环 body 交替9/10 dispatch（数个 1x128x60/128/256 matmul 与逐元素门控）。按循环展开预测 **44797 个逻辑 dispatch**。两后端同样的 Flow 结构。

Vulkan HAL IR 中 async body CFG 的8个循环，每步各有1个 queue.execute、4个 copy_buffer，其中3次512B，1次301568B（整个589x128的序列中间缓冲）；外层5个固定 queue.execute。按 IR CFG 展开：

- 4717 次逻辑 queue.execute，含 fence 依赖；
- 44764 次循环/async body 内 dispatch，加外层预录制部分共44797（Flow 预测）；
- 63612 次 async body 中逻辑 execution_barrier；
- 18848 次设备内部 copy_buffer（14136×512B、4712×301568B），合计1428226048 bytes（约1.43 GB，非主机上传读取）。包含中间序列整缓冲反复复制，是独立于微小首尾 I/O 的成本。
- 同步 stub 在返回前明确 hal.fence.await；不是每个内部 fence 都要阻塞 CPU，也不能把逻辑 queue.execute、barrier、copy count直接等同实际硬件命令、物理搬运字节或驱动 API 调用。

运行中 GPU0 107 次采样：中位利用率9%，71次 SM clock 210MHz、85次 memory clock405MHz，显存起止101MiB，运行观察约116–126MiB，没有明显资源 OOM/挤满。采样不是 GPU 精确活动时间线，频率和负载变化会放大延迟波动，但不能单独作为因果结论。大量小型串行 dispatch、依赖同步与反复中间复制，与低利用率和实测差异相符。CPU local-sync 的同步主机执行开销较低，对此 LSTM 图更适合。

**运行时驱动 trace 局限**：Nsight Systems 独立一次 Vulkan API profile 请求未运行，返回 “Failed to register Vulkan extension JSON file. This operation requires registry writing permissions.” 此次未申请提升、未更改注册表或全局 GPU 设置。上述 dispatch、queue、barrier、copy 是编译 IR 的确定性逻辑展开，**不是** Nsight 捕获的 vkCmdDispatch/实际驱动提交次数，也不是 GPU 物理带宽实测。若需逐项分摊 GPU、驱动调用、等待、设备内部传输的时间，需要用户允许管理员权限后单独采集 trace，不污染普通性能测量。

当前两端正确性等价且所有同口径性能样本 CPU 占优，因此业主确认正式采用 CPU；现有候选实现不变，保留 Vulkan 实验数据和驱动 trace 的未验证边界。无性能门槛，不修改模型、公开契约、内核、生产部署。

## 原始 CSV SHA256

- cpu-iterations.csv: 054b870d33448e152023612e8db6b5d190165437dad7f35514cd0ee4914af87c
- vulkan-iterations.csv: 68f2ce00646b95b00364eba7bfc14dcef37a0d8bd0cf04345c1a67ea6bb7a543
- cpu-stages.csv: 6154196fea4800c0580083cf2290199438e9bdf46b508d264ba642201e3dd7e0
- vulkan-stages.csv: d7a9d366ee51633b3fa29aa124c5d872a2b70efe16c2573d0504581a1a46bf7c
- benchmark.rs: cd29a4895add4c91518242f0decba2caf87ac899ff42c658463f6979ae0944a7
