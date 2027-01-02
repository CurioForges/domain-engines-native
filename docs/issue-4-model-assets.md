# 模块二 · 模型资产、调度与原生上下文

对应 [工单 #4](https://github.com/CurioForges/domain-engines-native/issues/4) 和 [草稿 PR #9](https://github.com/CurioForges/domain-engines-native/pull/9)。实现消费 #3 验收基线 `58b1ebc78d08a9ebea0ad955948484d819b591b9` 的原生适配契约。业务输入和会话边界以 [已审定的 #5 契约](issue-5-contract-review.md) 为准。

本报告验收实现提交 `3d8919f744b9da620e4929e9ce72d4821ca1541d`。

2027-01-02 的显存准入补充定案及 PR #29 的实施和复验见 [#13 显存承诺与弹性准入](issue-13-htdemucs.md#1248-与-124957-显存承诺与弹性准入)、[实际加载确认与缓存](issue-13-htdemucs.md#1317-与-1318-实际加载确认与缓存) 及 [Kernel M3 显存预测](issue-13-htdemucs.md#kernel-m3-显存预测)。下文保留 #4 的原始验收记录。

## 开发接口

- 部署用 `Catalog::register` 安装资产。每个资产拥有标识、修订、存储精度、实际业务能力、模型原生参数、业务数据转换和分阶段资源计划。独立权重或量化版本使用独立标识。`Scheduler::catalog()` 提供同一份资产描述，通用特殊能力携带业务输入、结果和增量 schema。
- 进程用同一个 `Scheduler` 承接标准和通用路由，使两类任务使用同一等候队列和同一分配门。
- 处理器向 `Scheduler::ordinary` 或 `open_session` 提供从注册得出的业务路由、资产标识、原消息 ID、业务数据和流式消费者。会话将原生权威身份传给 `open_session`，并用 `call_session` 提交后续新增数据。模型与交付方式沿用开启时的绑定。资产存储、推理参数及设备计划在部署侧提供。
- 普通请求和会话开启在等待队列竞争资源。标准优先，只影响排队。同优先级按到达顺序分配，队首等待时后续不得插队。已有原生上下文的续调用在该会话拥有线程按入队顺序执行。专用 `cancel_queued(message_id)` 只撤销仍在等待的消息。上游权威取消使用 `stop_message`，关闭或失效使用 `release_session`。
- 每次处理队首时从后端刷新设备事实。GGML 从固定 C ABI 的 device properties 读取物理 PCI 标识和实际容量。标准租用在共享状态中占用对应 GPU 的一个标准位，未关闭的有效会话也保有其标准位。通用任务可与标准任务共存。通用逐卡使用 `floor(0.8 * total) - used` 作为新增容量上限，包括空卡。多个可行候选按真实剩余量比较，并列按稳定物理设备顺序。跨卡按资产支持的分组逐卡判定。
- 分配阶段串行，资产在拥有线程依次完成原生装载和执行资源准备，确认资源由原生句柄实际持有后才开放下一次分配。已有分配的实时占用进入下一次后端观测，标准位只记录标准租用关系。适配器须在分配阶段取得其计划需要的 GPU 资源。各任务的原生执行可并行，原生上下文留在创建线程。
- 普通结果交付前释放模块持有的权重和计算资源。仅有效未关闭会话保有原生计算状态。未改变原生状态的错误后可以继续。上下文容量不足明确报告。状态已改变且不再可靠时释放并向原续调报告上下文不可用。会话关闭/失效通知触发安全停止与资源回收。`shutdown` 等待原生安全退出。

## 原生能力

| 后端 | 本次使用与边界 |
| --- | --- |
| llama.cpp | 文本资产完成业务提示、UTF-8 C4 文本、模型模板和原生位置接续。使用固定 GGUF、CPU、单 GPU、双 GPU Layer/Row 计划及 F32/F16 K/V。流式交付真实 token 组成的 UTF-8 文本增量。GPU decode 在调用边界响应停止，CPU 能使用后端停机回调。 |
| Whisper | 资产将正式 C4 的访问路径交给文件 API，解析原生适配所需的 16 kHz 单声道 PCM16 WAV。任务提示词作为原生转录提示，交付文本或实际片段。当前公开资产采用 CPU 权重与 decoder state，无会话接续能力。严格 GPU 部署仍受已验收适配的回退可见性限制。 |
| IREE | #3 原生 VMFB/HAL 接口保留。当前模块无已绑定的公开 IREE 业务资产。通用 GPU 分配需要物理标识、容量和实际剩余量，现行 IREE HAL 枚举未提供完整事实。 |

独立权重热迁移、原生局部权重上传和下载、通用运行期精度转换受现有后端边界限制。标准媒体和全模态契约的无资产能力、以及通用特例 schema，按真实资产公布。验收中的通用测试能力使用真实 llama.cpp 计算和明确的测试业务格式。

## Windows 命令与环境

Windows 11 26H2 x86_64（26300.10251），Core i5-13600K，双 NVIDIA RTX 2000 Ada（PCI `0000:01:00.0` 与 `0000:06:00.0`，各 16,380 MiB，驱动 621.47）。Rust/Cargo 1.97.1，libclang 18.1.1。使用 README 固定的 #3 原生构建及 fixture，CUDA DLL 由 CUDA 13.2 构建。

除 README 中的 GGUF、三文件分片和 Whisper 测试文件外，使用以下两个量化资产。Qwen 下载内容为 491,400,032 字节，SHA-256 为 `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`。

```powershell
cmake --build target/fixture-tools/llama --target llama-quantize --parallel 6
./target/fixture-tools/llama/bin/llama-quantize.exe --token-embedding-type q4_0 --output-tensor-type q4_0 target/fixtures/stories260K.gguf target/fixtures/stories260K-q4_0.gguf F16
curl.exe -fL https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf -o target/fixtures/qwen2.5-0.5b-instruct-q4_k_m.gguf

cargo fmt --all -- --check
cargo clippy --locked --offline --all-targets -- -D warnings
cargo test --locked --offline

$env:ATELIER_TEST_QWEN = '1'
Remove-Item Env:ATELIER_NATIVE_BUILD,Env:ATELIER_TEST_GPU -ErrorAction SilentlyContinue
cargo test --release --locked --offline --test windows_assets -- --ignored --nocapture

$env:ATELIER_NATIVE_BUILD = (Resolve-Path target/native/accelerated).Path
$env:ATELIER_TEST_GPU = '1'
cargo test --release --locked --offline --test windows_assets -- --ignored --nocapture
```

测试通过 `Scheduler` 的提交、续调、取消和关闭入口运行。压力由独立 Whisper 原生权重和 state 实际占用 GPU。80% 边界用资产需求与实际读数连同逐卡匹配共同判定。Qwen 两组会话验证后续只提交新增问题，独立普通调用验证上下文隔离。

## 实测结果

| 检查 | 本轮结果 |
| --- | --- |
| 格式、Clippy、默认 Cargo 测试、Git diff 检查 | 通过。默认测试按约定跳过需原生权重和 DLL 的测试，模块二采用下列 Release 测试显式执行。 |
| Windows CPU 及 Qwen Release | 1/1 通过，3.88 秒。日志 `target/issue-4-current-cpu.log`。 |
| Windows 双 CUDA 及 Qwen Release | 1/1 通过，5.65 秒。日志 `target/issue-4-current-gpu.log`。 |
| 已审定 #5 注册草案 | 固定 v0.1.1 编译器离线检查 29 条注册和 101 组 schema/示例，通过。单 schema 最大 1,954 字节，注册数组 94,158 字节。本地命令 `& ./target/issue-5-contract-review/check.exe`，日志 `target/issue-5-contract-review/result.log`。离线检查复用固定提交的注册编译器与 C4 逻辑路径校验，未创建正式对象或注册域。 |

- **资源判定。** CUDA0 真实可用量从 16,014,901,248 降至 15,786,311,680 字节，测试配置的可用量分界为 15,900,606,464 字节。受压时通用自动方案实际在 CUDA1 装载，指定该约束的需求留在等待队列，可凭原消息 ID 取消。再次提交的同一需求在外部资源释放后自行获准。单卡和跨卡均拒绝超过 80% 的通用需求，标准路径可接受同样的容量需求。容量需求以资产测试配置施加，实际 GGUF 权重远小于此边界。
- **跨卡和阶段。** 三文件 GGUF 经原生权重装载后创建执行 context。Layer 权重缓冲 CUDA0 为 0.52 MiB、CUDA1 为 0.47 MiB。Row 使用原生 `CUDA1_Split` 0.50 MiB，并使用已指定的 F16 K/V。Whisper 测试实际装载权重和 decoder state，单次与转录流的片段对应。
- **顺序和共存。** 标准会话占位时，同卡可运行通用任务，反向共存也通过。标准占位导致的队首等待阻挡后续任务，取消队首后先分配标准、再分配通用。首卡的原生请求仍在交付增量时，第二张卡完成了另一普通请求。执行中的消息无法通过排队取消撤销。
- **会话与回收。** 两套 Qwen 上下文仅传新增输入时分别返回 `mango`、`violet`，独立普通调用均返回 `UNKNOWN`。未修改原生状态的输入错误和容量不足后仍可续调。已执行原生变更后的交付失败会释放上下文。普通停止、会话修改后失败和在途失效三条 GPU 路径观察到可用显存从 15,993,929,728 回升到 16,008,609,792 字节。正常关闭通用会话后，此次读数从 15,998,124,032 回到 16,012,804,096 字节。测试进程退出后，`nvidia-smi` 的两张卡读数均回到运行前的 16,109 MiB 可用。过程内不同阶段的少量全局显存差值未归因给某个原生库。

## 未执行项

#5 真实内核注册、活动目录传输、正式 C4 挂载、内核会话通知和内核终态竞态接入留在 #5。测试向 #4 提供会话与消息身份，以及本地可访问的 C4 业务对象 fixture。此次未进行 Linux、macOS、三个及以上 GPU、CUDA 之外的加速后端、IREE 业务能力、其他 K/V 组合及性能测试。已验收依赖算法和性能不属于本次验证。
