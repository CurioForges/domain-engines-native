# #5 原生 Kernel 处理器实施与 Windows 验收

- 实现提交 `7f630319f30627695ed94b2eb975269ba2bbc44e`，基线合并提交 `a92faecc2a0121044592cd62d516f8049a091de4`。分支 `feat/issue-5-kernel-processors`。 [工单 #5](https://github.com/CurioForges/domain-engines-native/issues/5) · [草稿 PR #10](https://github.com/CurioForges/domain-engines-native/pull/10)
- Kernel 使用官方 Windows x86_64 v0.1.1 归档，对应 `e9847f068da75fed5a5fe009d73202c75ea8a3ad`。归档 SHA-256 为 `b0ad9525c3bf3caae459f19c7028aab881d67501963fbba8d55169b841dfb127`，本地下载文件与发布记录一致。 [Kernel v0.1.1 制品](https://github.com/CurioForges/Kernel/releases/tag/v0.1.1)
- **最终验收状态。** Windows 原生资源、实际模型回归与官方 Kernel v0.1.1 独立实例真实接入验收通过。已绑定能力经过原生调用，当前未绑定的媒体生成及其他模型明确不支持。06:34 初次环境挂载失败记录保留，06:47 在独立工作区恢复真实挂载。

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

### 初次 WinFsp 阻塞与当时未执行项（历史记录）

WinFsp 2.2 已安装，`WinFsp.Launcher` 正在运行。本机发布版 v0.1.1 的 `--init` 和实际 `control attach` 在 G 盘挂载均返回 HRESULT `0xD0000120`（I/O 请求已取消）。显式与默认挂载目录均复现，经 WSL 启动同一个 Windows EXE 也复现。C 盘专用临时目录返回 Windows 错误 5。现有官方 v0.1.0 的 `--init` 对照同样返回 `0xD0000120`。故障落在宿主 WinFsp 挂载和 Kernel 启动前置阶段，具体系统原因尚未查明。

真实 Kernel 的 29 项活动注册、目录代际切换、四种组合、调度映射、会话事件回收、取消终态与背压、官方 Logger 上报、正式 C4 输入和公开错误终态均待跑通。正式 C4 媒体输出待实际生成资产绑定。CPU、CUDA 原生回归中的语音输入使用本地 fixture。ABI 文档说明 handler callbacks 可独立调度，现行 FIFO 从域收到并入队的顺序开始。待现场验证原生客户端的单次会话取消与 handler 入队竞态。模型算法和性能未重复验收。

## 2027-01-02 06:52 独立交付复核及真实 Kernel 验收

后续修正提交 `597417ba6f882260aad531f15eb54be6e1636529`，同一正式 PR。没有修改 Kernel、生产实例或 WinFsp 配置。相同 WinFsp 环境：独立 memfs 挂载通过；现役旧内核原路径执行 `--init` 通过，但其字节完全相同的副本放在 G:\Atelier 子目录失败。GitHub、Gitea v0.1.1 在该目录的同一挂载错误可复现。实际官方 GitHub v0.1.1 归档展开至独立 G:\Development\Engine5-Native-Acceptance-9829abc9 后 `--init` 通过、两真实域成功挂载。故障与工作目录所在路径环境相关；具体系统 ACL/WinFsp 原因未证实，不将其归咎于 v0.1.1 源码，也没有修改权限。

原生接入首轮真实注册已返回 29。首次真实请求明确发现部署配置 `n_gpu_layers=-1` 与既有 #3 后端 `load_selected` 的 GPU 参数契约冲突；改为与已通过双 CUDA 原生回归一致的默认 `ModelOptions`，由既有后端和设备计划决定实际 offload，无底座改动。第二轮实际单次会话在排队取消后第一次续调已返回 mango，但夹具重复发送相同问题后模型产生 UNKNOWN。该重复语义回答不是上下文身份保证；保留第一次实际续调、错误容量、取消、独立/流式续调及会话关闭的原有断言，并将真实返回值记录在最终结果，不改推理行为或重放历史。

按上文构建命令使用固定 `ATELIER_NATIVE_BUILD=target/native/accelerated`、官方 ABI DLL、实际 LLVM 18.1.1 `LIBCLANG_PATH`，执行 `cargo build --manifest-path kernel-domain/Cargo.toml --locked --offline --release --all-targets` 通过；`cargo clippy --manifest-path kernel-domain/Cargo.toml --locked --offline --all-targets -- -D warnings`、`cargo fmt --manifest-path kernel-domain/Cargo.toml -- --check` 及 `git diff --check` 全部通过。`cargo fmt --all` 涉及上游生成绑定格式，未修改其文件；本项目格式检查使用无 `--all` 的指定清单命令。复用此前同基线 CPU、双 CUDA 原生回归证据，不重复底层算法测试。

以官方归档的独立 Kernel 和两个实际原生域通过 `control attach`、`control handlers --scope business --domain engines --view full --json`、`call issue5_probe.verify ... --envelope --db <独立数据库>` 实测完成，外层真实 Durable 回执 `msg_1798843785196_dc00b9836fe140519222459a8bbcf46b_00000000000000000068`，status=completed，exit=0，实际 6.122 s。结果：

- 活动 29 个入口；实际普通文本独立回答 UNKNOWN，真实 C4 文本输入与流式增量，摘要不重复全文。
- 普通与会话四模式实际模型调用；同一内核会话单次续调 mango、流式续调 violet，均为实际 native context；容量拒绝及非空 call params 负例，真实 SessionDestroyed 事件；按实际输入排队取消和继续原有效会话。
- 两卡标准资源槽实际占用、等待消息取消并返回明确终态；已经分配的流式请求不能被排队取消，真正流式调用取消后再次成功推理。
- C4 正式 WAV、Whisper CPU 实际转录 `And so my fellow Americans ask not what your country can do for you. Ask what you can do for your country.`；实际单次片段与流增量相符；真实原生进度和历史 `progress_terminal` 因果字段通过断言。
- 无模型、未绑定能力（通用/图像）、非法显卡参数和无消息取消均按公开业务错误/内核契约；不声称未绑定图像、视频、向量、全模态语言、特殊通用或媒体输出资产功能通过。
- 真实 `control update engines --spec <空资产新配置> --pipe <独立通道>` 成功，old_pid=245820，新 pid=155296，instance_id=9。注册数量仍 29，Qwen/Whisper 模型目录分别由 4/2 个名字出现变为 0/0；活动、自描述依真实代际，不保留旧目录。两域显式 detach 后管理列表空，结束独立实例，两 GPU 恢复至各 9 MiB、0% 利用率。无生产更新。

原始本地证据目录 `G:\Development\Engine5-Native-Acceptance-9829abc9`；最终 `probe-3.log` SHA256 `fa2b1b81dd48213c2d57ba9933bd2e31bdbaab3115fe0815c0c5c278d0a57b5a`，`handlers-active.json` `d6f789d1fd08509732d86c3a1a8c1738f8be5e0451f126bd19c180e86ec3d7ee`，`handlers-after-update-utf8.json` `0016a8dc54f178c745d4eca2494a9462fa7a3d2a8e8a7566048c1807dff95e1a`，`kernel.stdout.log` `14b81ace16b9e6476d633fb6c264474efdc411a9060d4ce8b9ad729fb2f6c154`。初次失败证据 `probe.log`、`probe-2.log` 保留。目录前后查询的第一次 PowerShell 非 UTF-8 输出无法解析，使用原 UTF-8 活动目录和正常 UTF-8 重读新目录验证，没有将乱码文件计为证据。
