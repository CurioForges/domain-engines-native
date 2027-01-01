# 模块二 · 模型资产与资源调度

对应 [工单 #4](https://github.com/CurioForges/domain-engines-native/issues/4) 和 [草稿 PR #9](https://github.com/CurioForges/domain-engines-native/pull/9)。使用 #3 验收基线 `58b1ebc78d08a9ebea0ad955948484d819b591b9` 的 Windows Rust 原生后端。

通过下述验收的实现提交为 [`ac463f71139b5fdf67568368dc59c3bfcaf06628`](https://github.com/CurioForges/domain-engines-native/commit/ac463f71139b5fdf67568368dc59c3bfcaf06628)。

## 开发接口

- 用 `Scheduler::new(Registry)` 创建目录和调度入口。资产所有方通过 `register` 提供稳定 `model`、权重修订和存储精度、后端、原生文件/有序分片/字节来源、操作及可用方案。可独立选取的权重或量化版本各有自己的 `model`。部署应为每个标识保留其对应修订的实际权重。重复标识、未知标识、后端不支持的格式或操作均有明确错误。
- `describe(model)` 提供标识、权重修订、存储精度和操作参数描述。资产位置、设备方案和原生装载选项留在资产配置中。租用后的 `Resources::facts()` 提供模型实际支持的原生操作、停止能力及模型事实，`placement()` 返回选中的方案和设备。模型参数保留原生 Rust 类型，例如 `llama::ContextOptions` 和 `whisper::Input` 中的 `FullOptions`。
- 每次新租用读取一次后端设备与可用内存。单设备方案按设备类别或后端当前选择符匹配，跨卡方案按资产授权的有序设备组检查逐卡预算。设备选择符来自同一后端的当前原生设备枚举。提供字节门槛时分别报告事实未知和容量不足，未提供门槛时由原生装载及分配决定可行性。显式指定方案时只评估该方案。由硬件事实排除其他候选后可自动选取唯一候选，同时符合的候选交由调用方明确选择。原生装载或准备失败直接返回该错误。
- 调度依次取得权重、词表或 VM module，再取得原生 context、decoder state 或 HAL session。llama.cpp 和 Whisper 的设备选在装载阶段，IREE 的设备传到准备阶段。失败、取消或后续阶段停止会释放此前取得的句柄。资源预算是装载前的现场读数，最终分配由原生库完成。
- 普通调用使用 `Scheduler::ordinary` 的执行闭包，范围结束时释放模块持有的资源。会话调用使用 `Scheduler::session`，由未来的会话权威持有租用，并把失效信号转为随租用传入的 `StopToken`。信号可跨线程通知在途调用，拥有线程通过 `release()` 或析构回收空闲租用。一次执行返回失败或停止后，其原生执行状态和权重租用一并释放。拥有原生缓冲区的输出仍按其句柄寿命持有必要资源。
- 两种资源持有方式都通过 `Resources::execute` 使用 `ResultDelivery::Single` 或 `Stream`。单次返回原生结果，流式通过同步观察器交付 Whisper 的原生 segment 或 llama.cpp 的调用方逐步执行结果。流式能力按操作自描述，IREE 同步调用、llama.cpp 的 tokenize 等单次操作会拒绝流式请求。原生可中止操作接收停止信号。其他操作在阶段或调用边界检查信号，已经进入原生的同步调用返回后释放。

最小入口和测试资产定义见 [Windows 实测用例](../tests/windows_assets.rs)。

## 后端能力范围

| 后端 | 当前模块使用的能力 |
| --- | --- |
| llama.cpp | 原生 CPU、单 GPU offload、显式 GGUF 文件分片和 GPU Layer/Row 分片。权重精度来自 GGUF，兼容的 K/V 精度随原生 context 参数传入。Row 按原生 split buffer 的设备顺序布置，设备列表为原生登记表前缀时须提供逐卡权重。输入层和不适合 GPU 缓冲区的张量可由原生运行时放在 CPU。原生 decode 停止限 CPU。 |
| Whisper | CPU 权重/decoder state 和单次/原生 segment 流式，权重类型来自模型。模块二的 GPU 方案明确报错，因为现有原生契约无法确认 GPU 初始化失败时是否转到了 CPU。原生模型装载无停止/进度接口，多 GPU 分片和运行时权重精度切换不可用。 |
| IREE | 先装载 VM module，再用显式 HAL URI 创建执行资源。运行精度由 VMFB 决定。HAL 设备显存容量和可用量未知。runtime 权重分片、动态权重精度转换、原生流式和原生停止不可用。 |

三个适配器均以现有原生装载、句柄析构和分阶段操作取得及归还权重资源，未提供独立的热迁移或局部权重上传/下载操作。现有 IREE HAL 数据缓冲区传输保留原生语义。多候选优先级、资源紧张时的排序、跨租用权重驻留和缓存策略待业主定案。每个租用目前仅管理自身原生引用的存续。

## Windows 复现命令

原生库、基础 fixture、三文件 GGUF 分片与 Vulkan VMFB 的准备命令见 [README](../README.md)。从同一个 F32 GGUF 制作独立的量化变体，保留形状不适合 Q4 块量化的张量为 F16。下列步骤在 x64 Visual Studio Developer PowerShell 中执行，并按本机配置设置 `LIBCLANG_PATH`。

```powershell
cmake --build target/fixture-tools/llama --target llama-quantize --parallel 6
./target/fixture-tools/llama/bin/llama-quantize.exe --token-embedding-type q4_0 --output-tensor-type q4_0 target/fixtures/stories260K.gguf target/fixtures/stories260K-q4_0.gguf F16

cargo fmt --all -- --check
cargo clippy --locked --offline --all-targets -- -D warnings
cargo test --locked --offline

Remove-Item Env:ATELIER_NATIVE_BUILD, Env:ATELIER_TEST_GPU -ErrorAction SilentlyContinue
cargo test --release --locked --offline --test windows_assets -- --ignored --nocapture
$env:ATELIER_TEST_EXTENDED = '1'
cargo test --release --locked --offline --test windows_native -- --ignored --nocapture

$env:ATELIER_NATIVE_BUILD = (Resolve-Path target/native/accelerated).Path
$env:ATELIER_TEST_GPU = '1'
cargo test --release --locked --offline --test windows_assets -- --ignored --nocapture
cargo test --release --locked --offline --test windows_native -- --ignored --nocapture
```

GPU 用例使用两张 CUDA 卡检查跨卡路径，并借助已验收的 Whisper 原生入口在指定显卡上施加真实显存占用。Vulkan 用例使用同机枚举出的 HAL 设备。测试记录实际字节和原生权重缓冲区，资源数值随机器当前负载变化。

## 本地验收结果

Windows 11 26H2 x86_64（26300.10251），Core i5-13600K、双 NVIDIA RTX 2000 Ada Generation（每张 16,380 MiB，驱动 621.47）和 Intel UHD Graphics 770。Rust/Cargo 1.97.1，libclang 18.1.1。复用 #3 已验收的 MSVC 19.50.35721、Windows SDK 10.0.26100.0 构建产物，CUDA 13.2 Ada 与 Vulkan 配置及固定上游提交与 README 一致。

| 本地检查 | 结果 |
| --- | --- |
| 格式、Clippy、默认 Cargo 测试、`git diff --check` | 全部通过。默认 Cargo 测试依约跳过两个原生测试，均已单独运行。 |
| 模块二 CPU Release | 1/1 通过，1.84 秒。日志 `target/test-assets-cpu.log`。 |
| 模块二 CUDA/Vulkan Release | 1/1 通过，2.54 秒。日志 `target/test-assets-gpu.log`。 |
| #3 对内契约回归，CPU 和 CUDA/Vulkan 各启用扩展用例 | 两轮分别 1/1 通过，2.41 秒和 3.67 秒。日志 `target/test-assets-native-cpu.log` 和 `target/test-assets-native-gpu.log`。 |

- 资产及参数映射。相同修订的两个模型标识分别装载 F32 和 F16/Q4_0 GGUF，原生权重占用报告 1,171,200 和 492,800 字节。原生日志确认 F32、F16 K/V 类型。验证重复与缺失标识、资产操作子集、CPU 和 IREE HAL 参数与输出的原生透传。
- 实时资源决策。CUDA0 可用量由 16,014,901,248 降至 15,786,311,680 字节，门槛为 15,900,606,464 字节。受压时，同一模型的 CPU/GPU 方案选 CPU，仅限 GPU 的请求选 CUDA1，显式 CUDA0 请求报告资源不足。占用释放后 CUDA0 可用量恢复至 16,014,901,248 字节，多可行候选返回歧义，显式 CUDA0 请求已可运行。IREE 需要定量内存事实的方案报告未知，显式 Vulkan HAL 方案在 Intel UHD 770 上成功执行。
- 跨卡和分阶段装载。使用三文件 GGUF 分片完成 Layer 和 Row 推理调用。Layer 日志记录 CUDA0 和 CUDA1 权重缓冲区分别为 0.52 和 0.47 MiB。Row 日志记录原生 `CUDA1_Split` 权重缓冲区 0.50 MiB。验证 llama.cpp 装载阶段取消、Whisper 权重后建立 decoder state、IREE VM module 后建立 HAL session。CUDA context 准备失败后显存回到失败前读数 16,012,804,096 字节。
- 执行与回收。覆盖普通/会话和单次/流式四组合，包括 Whisper 原生 segment、llama.cpp 逐步输出、IREE 拒绝流式、会话执行失败和 Whisper 回调中跨线程失效。CUDA 普通闭包结束以及会话正常关闭、失败、取消、失效四条路径均观察到可用量 16,012,804,096 → 16,008,609,792 → 16,012,804,096 字节。

未执行项包括其他操作系统、三个及以上 GPU 的拓扑、F32/F16 以外的 K/V 组合、GGML 的 CPU/CUDA 之外的驱动、IREE 同步调用期间收到取消的回收时序，以及长时间并发或性能评测。独立权重热迁移、Whisper 强制 GPU、IREE 原生流式和在途原生停止受上述后端能力限制。内核实际会话通知与公开处理器交付属于后续 #5。
