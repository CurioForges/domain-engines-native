# #5 原生 Kernel 处理器实施与 Windows 验收

- 实现提交 `7f630319f30627695ed94b2eb975269ba2bbc44e`，基线合并提交 `a92faecc2a0121044592cd62d516f8049a091de4`。分支 `feat/issue-5-kernel-processors`。 [工单 #5](https://github.com/CurioForges/domain-engines-native/issues/5) · [草稿 PR #10](https://github.com/CurioForges/domain-engines-native/pull/10)
- Kernel 使用官方 Windows x86_64 v0.1.1 归档，对应 `e9847f068da75fed5a5fe009d73202c75ea8a3ad`。归档 SHA-256 为 `b0ad9525c3bf3caae459f19c7028aab881d67501963fbba8d55169b841dfb127`，本地下载文件与发布记录一致。 [Kernel v0.1.1 制品](https://github.com/CurioForges/Kernel/releases/tag/v0.1.1)
- **验收状态。** Windows 原生资源与实际模型回归通过，发布版 Kernel 独立进程及控制通道正常。WinFsp 在正式装配的 `launch` 阶段挂载失败，`engines` 未启动，真实 Kernel 端到端验收待完成。

## 实现

- `kernel-domain` 从已审定的注册定义发布 28 个 `Infer` 路由和 `cancel-queued`。七类业务按路由选择模块二的标准或通用调度。普通和 `open` 从 `{model}` 选择资产。`call` 使用空 `params` 和内核投递的 `session_id`，只提交本轮 `data`。模块二负责同一上下文串行接续与原生资源释放。
- 官方绑定承接 `atelier_handler`、`atelier_defer`、`atelier_finish` 和 `atelier_emit`。等待原生调度与结果的作业让出客户端回调线程。`SessionDestroyed`、`MessageCancelled` 和流生产侧的 `atelier_wait_cancelled` 驱动模块二的释放与停止。业务取消使用原消息 ID，在模块二实际等待队列中原子移除，原消息通过 `execution_failed` 携带 `queued_cancelled` 终结。
- 活动代际的注册从模块二的 `Catalog` 生成 `x-atelier-engines.model_catalog`。通用入口从同一 `SpecialCapability` 生成业务输入、结果及增量 schema 分支。资产通过业务契约完成模型输入转换，调用方提供业务条件和数据。
- 文本与音频资产把完整 C4 对象的相对 `access_path` 交给标准文件 API。资产需要交付正式文件时，可通过模块二下发的 `Services::publish` 提交已关闭的相对暂存文件并接收内核正式对象。Native load/execute 回调上报的比例以及实际分配和作业结果直接通过 `atelier_log` 发布。
- 现有资产直接构造模块二的 `LlamaText` 和 `WhisperAudio`。部署配置选择权重路径及 Qwen CPU 或 CUDA 卡数。请求继续使用已审定的业务 schema，推理配置、设备与原生数据由资产适配器管理。原有模块二 `Request` 构造方可用 `services: Default::default()`，能力条目用 `conditions: None` 保留原行为。

| 部署资产 | 公布的能力与边界 |
| --- | --- |
| `qwen/0.5b-q4` | Qwen2.5-0.5B-Instruct Q4_K_M 文本生成、翻译业务条件和理解。普通或原生接续会话，单次文本或真实文本增量，流结束返回增量计数。|
| `whisper/tiny-en-q5` | tiny.en Q5_1 CPU 转录，16 kHz 单声道 PCM16 WAV。普通单次输出文本与实际时间轴，普通流输出转录片段。无接续会话或音频生成。|
| 其他业务资产 | 当前目录无图像、视频、全模态向量、全模态语言和通用特殊能力绑定。已识别资产对无绑定的路由或能力返回 `capability_unsupported`。无可生成正式媒体产物的现行资产。|
| IREE | 保留模块一的 VMFB/HAL 原生能力，当前无公开业务资产。IREE HAL 现有设备枚举缺少通用 GPU 调度所需的完整物理标识和容量读数。|

## 构建与独立实例复验

本轮环境为 Windows 11 x86_64，内核系统构建 26300，Rust/Cargo 1.97.1，libclang 18.1.1，双 RTX 2000 Ada，驱动 621.47。使用 README 固定的 CPU/CUDA 后端制品和 [#4 报告](issue-4-model-assets.md)中的真实 Qwen、Whisper 权重及语音样本。`LIBCLANG_PATH` 指向本机 LLVM 的 DLL 所在目录。

在仓库根按 README 构建原生依赖，随后下载并展开官方 Kernel 归档到下面的固定路径。`kernel-domain` 的清单直接以归档里的 `bindings/rust` 为路径依赖。

```powershell
$archive = 'target/Atelier-Kernel-runtime-windows-x86_64-v0.1.1.zip'
gh release download v0.1.1 -R CurioForges/Kernel -p Atelier-Kernel-runtime-windows-x86_64-v0.1.1.zip --output $archive
Get-FileHash -Algorithm SHA256 $archive
Expand-Archive -LiteralPath $archive -DestinationPath target/kernel-v0.1.1
$runtime = (Resolve-Path target/kernel-v0.1.1).Path
$env:ATELIER_CLIENT = Join-Path $runtime 'atelier_client.dll'
$env:ATELIER_NATIVE_BUILD = (Resolve-Path target/native/accelerated).Path
cargo build --manifest-path kernel-domain/Cargo.toml --locked --offline --release --all-targets
$build = (Resolve-Path kernel-domain/target/release).Path
Copy-Item -LiteralPath $env:ATELIER_CLIENT -Destination $build
Copy-Item -LiteralPath $env:ATELIER_CLIENT -Destination (Join-Path $build 'examples')
```

用一处可由 WinFsp 挂载的全新本机目录存放独立实例。域由监督器在各自 C4 根下启动，部署配置、可执行文件、权重和探针语音路径都使用绝对路径。`cuda_cards=2` 由既有 Llama 资产适配器提供两卡 Layer 方案，供下列排队取消验收保留两张卡的标准槽位。常规 CPU 部署设为 `0`。

```powershell
$kernel = Join-Path $runtime 'atelier-kernel.exe'
$instance = Join-Path (Get-Location) 'target/issue-5-clean-instance'
New-Item -ItemType Directory -Path $instance | Out-Null
$db = Join-Path $instance 'kernel.db'
$root = Join-Path $instance 'data'
$pipe = 'atelier-issue5-' + [guid]::NewGuid().ToString('N').Substring(0,12)
$deployment = Join-Path $instance 'engines.json'
@{
    qwen = @{
        gguf = (Resolve-Path target/fixtures/qwen2.5-0.5b-instruct-q4_k_m.gguf).Path
        cuda_cards = 2
    }
    whisper_tiny_en = (Resolve-Path target/fixtures/ggml-tiny.en-q5_1.bin).Path
} | ConvertTo-Json | Set-Content $deployment
& $kernel --init (Join-Path $instance 'demo')
$hostProcess = Start-Process -FilePath $kernel `
    -ArgumentList "--db `"$db`" --root `"$root`" --control-pipe $pipe" `
    -WorkingDirectory $instance -WindowStyle Hidden -PassThru
& $kernel control ping --pipe $pipe
& $kernel control attach --pipe $pipe --domain-id engines `
    --command (Join-Path $build 'atelier-engines-domain.exe') --arg $deployment
& $kernel control attach --pipe $pipe --domain-id issue5_probe `
    --command (Join-Path $build 'examples/windows_acceptance.exe')
& $kernel control snapshot engines --pipe $pipe
& $kernel control snapshot issue5_probe --pipe $pipe
```

两域显示 `active` 后查询正式目录并运行探针。探针内部请求使用有限等待，覆盖四种文本组合、隔离与接续、两卡标准会话占位、原消息 ID 排队取消、流取消、真实 C4 输入、Whisper 片段和进度，以及错误终态。C4 探针发布自己的文本和 WAV 输入对象。完整媒体生成输出需要实际绑定资产。

```powershell
& $kernel control handlers --pipe $pipe --scope business --domain engines --view full --json
$verify = @{
    message_type = 'Verify'
    data = @{waveform = (Resolve-Path target/upstream/whisper/samples/jfk.wav).Path}
} | ConvertTo-Json -Depth 5 -Compress
& $kernel call issue5_probe.verify $verify --envelope --db $db
```

要验证活动目录随代际更新，另写内容为 `{}` 的部署文件，用 `control update engines --pipe $pipe --spec ...` 按正式进程规格更新。同一执行文件使用新的部署文件路径作为 `args`。再次查询活动目录应仍有 29 个路由，模型条目应为空。 [Kernel 控制面规格](https://github.com/CurioForges/Kernel/blob/e9847f068da75fed5a5fe009d73202c75ea8a3ad/docs/versions/v0.1.1/source/operations/control-plane.md)

## 本轮实际验证

| 检查 | 结果 |
| --- | --- |
| Cargo 构建和静态检查 | 模块二和 `kernel-domain` 格式、Clippy、`git diff --check` 通过。模块二默认 `cargo test --locked --offline` 通过，默认跳过两个需硬件和权重的集成用例。`kernel-domain` 和 Windows 探针 Release 构建通过。|
| CPU 原生资源与真实模型 | `ATELIER_TEST_QWEN=1`，默认 CPU 构建。`cargo test --release --locked --offline --test windows_assets -- --ignored --nocapture` 通过（1/1，4.18 秒），见 `target/issue-5-regression-cpu.log`。两组 Qwen 原生上下文续调返回 `mango` 和 `violet`，独立调用返回 `unknown`。|
| 双 CUDA 原生资源与真实模型 | `ATELIER_NATIVE_BUILD=target/native/accelerated`、`ATELIER_TEST_GPU=1`、`ATELIER_TEST_QWEN=1`，同一命令通过（1/1，5.26 秒），见 `target/issue-5-regression-gpu.log`。回归覆盖已分配资源回收、队列取消、失效处理，以及真实 Whisper 转录和适配器进度回调。|
| 运行时生成的注册声明 | 以同一部署配置生成声明，在固定 Kernel 源码的注册编译器离线检查。29 个注册、101 组 schema/示例通过。最大 schema 1,954 字节，注册批次 94,483 字节。另用仅供编译的两个 schema 资产检查同名能力的本地引用、输入分支、结果和增量校验。未做 IPC 注册。|
| 官方 Kernel 独立实例 | `control ping` 返回 `pong:true`。正式 `control attach … --domain-id engines` 返回 `spawn_failed`，`first_fault.stage=launch`，`pid:null`。`control handlers … --domain engines` 返回 `count:0`。实例随后关闭，日志保留在 `G:\Atelier\tmp\ak5-win\kernel.stdout.log` 和 `kernel.stderr.log`。|

### WinFsp 阻塞与未执行项

WinFsp 2.2 已安装，`WinFsp.Launcher` 正在运行。本机发布版 v0.1.1 的 `--init` 和实际 `control attach` 在 G 盘挂载均返回 HRESULT `0xD0000120`（I/O 请求已取消）。显式与默认挂载目录均复现，经 WSL 启动同一个 Windows EXE 也复现。C 盘专用临时目录返回 Windows 错误 5。现有官方 v0.1.0 的 `--init` 对照同样返回 `0xD0000120`。故障落在宿主 WinFsp 挂载和 Kernel 启动前置阶段，具体系统原因尚未查明。

真实 Kernel 的 29 项活动注册、目录代际切换、四种组合、调度映射、会话事件回收、取消终态与背压、官方 Logger 上报、正式 C4 输入和公开错误终态均待跑通。正式 C4 媒体输出待实际生成资产绑定。CPU、CUDA 原生回归中的语音输入使用本地 fixture。ABI 文档说明 handler callbacks 可独立调度，现行 FIFO 从域收到并入队的顺序开始。待现场验证原生客户端的单次会话取消与 handler 入队竞态。模型算法和性能未重复验收。
