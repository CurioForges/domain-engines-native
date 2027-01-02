# #13 HTDemucs 四轨分离资产

实现及验收探针提交 `919f0f63dd419c09ca029b2f9e7197d0fe35ee85`，主干基线 `e4f0794eddbf5c19f326b102ce6e67c3e9bc0f11`，交付分支 `feat/issue-13-htdemucs`。 [工单 #13](https://github.com/CurioForges/domain-engines-native/issues/13) · [草稿 PR #29](https://github.com/CurioForges/domain-engines-native/pull/29)

最新补充见 [Kernel M3 显存预测](#kernel-m3-显存预测)。[实际加载确认与缓存](#1317-与-1318-实际加载确认与缓存) 保留此前的 CUDA 和 Vulkan 准入验收，包括四轨、同卡并发、压力下重新排队和取消。历史 CPU 验收、GPU 原生探针和显存承诺见各轮记录。

## 权重与许可证

`htdemucs/955717e8-q8_0` 对应 Facebook Research Demucs v4 的四轨 HTDemucs 原始检查点 `955717e8-8726e21a.th`。使用 audio.cpp 官方 GGUF 仓库固定提交 `0dc9c9307387635eb7731ae879671026c6994824` 中的 `HTDemucs-GGUF/htdemucs-q8_0.gguf`。文件大小 61,940,768 字节，实测 SHA-256 为 `b0f532ac6e5f373aeb11fa0df73253251e133832d9c8b9942dc58f50bc5b4388`，与该仓库的 LFS 摘要一致。固定版音频后端清单和 GGUF 内嵌包都包含 `955717e8`。原始检查点为 MIT，允许使用、修改及再分发，分发时保留版权及许可声明。audio.cpp v0.9.9（`488cdc6f4b2e16ce01f000c5d93e717e70c0ff76`）本身采用 Apache-2.0，加载的原生 C ABI 为 `0.7.0`。本分支未加入权重文件或第三方运行库。 [原始检查点记录](https://github.com/facebookresearch/demucs/blob/main/demucs/remote/files.txt) · [Demucs MIT 许可](https://github.com/facebookresearch/demucs/blob/main/LICENSE) · [固定 GGUF](https://huggingface.co/audio-cpp/audio.cpp-gguf/blob/0dc9c9307387635eb7731ae879671026c6994824/HTDemucs-GGUF/htdemucs-q8_0.gguf) · [固定 backend 模型清单](https://github.com/0xShug0/audio.cpp/blob/488cdc6f4b2e16ce01f000c5d93e717e70c0ff76/model_specs/htdemucs.json) · [audio.cpp 许可](https://github.com/0xShug0/audio.cpp/blob/488cdc6f4b2e16ce01f000c5d93e717e70c0ff76/LICENSE)

## 集成与能力

- 部署显式配置权重路径和固定 audio.cpp 发行包的 `libs` 目录。模型配置使用原生 `htdemucs`、`sep/offline`、CPU 四线程、运行时 F32 权重存储。`Q8_0` 指分发权重精度。Catalog 声明业务能力和输入输出，同一份资产描述生成活动路由的自描述。
- 业务通过现有 `engines.inference-ordinary-single` 的 `Infer` 请求，`params.model` 为资产 ID，`data` 为 `{"capability":"audio-separation","input":{"audio":<完整正式 C4 WAV 对象>}}`。读取 Kernel 提供的相对 `access_path`，接受 44,100 Hz PCM16 WAV 的单声道或双声道。沿用 Whisper 的 RIFF 读取逻辑，按各资产分别解释采样率及声道要求。请求不携带原生参数或设备。
- `data.result.stems` 列出 `drums`、`bass`、`other` 和 `vocals`。文件来自原生具名 PCM，每轨以 IEEE float32 WAV 保存保留原生数值，使用官方 C ABI 创建相对 TMP、写入、关闭并提交为正式 C4 对象。`file`、`mime_type`、`duration_ms`、`sample_rate_hz` 和 `channels` 由正式回执与原生实际输出生成。一次运行的四轨放在同一逻辑输出目录。
- 原生模型只支持离线分离，资产只声明普通单次。尝试普通流式、会话单次或会话流式均明确返回 `capability_unsupported`。原生接口不提供分离进度数值或者执行中停止。现有 Logger 报告实际资源分配和结算，`cancel-queued` 只取消仍在排队的实际消息。普通调用结束释放原生模型和计算上下文，重新调用重新装载。 [固定后端分离说明](https://github.com/0xShug0/audio.cpp/blob/488cdc6f4b2e16ce01f000c5d93e717e70c0ff76/docs/audio_tools.md#htdemucs) · [C4 原生文件契约](https://github.com/CurioForges/Kernel/blob/e9847f068da75fed5a5fe009d73202c75ea8a3ad/docs/versions/v0.1.1/source/capabilities/native-c4.md)

现有 `Catalog`、`Scheduler`、29 项公开 handler 和 Kernel 官方绑定继续作为运行入口。内核域的 Cargo 锁文件补齐 #12 已引入的 Windows 依赖，使 `--locked` 构建可用。

### 设备与资源边界

调度使用现有 `DeviceUse::Host` 事实，模型固定工作集的主机计划为 3 GiB。单块实测的引擎进程私有内存峰值 2,945,298,432 字节，工作集峰值 941,723,648 字节。原生图使用固定分块，整段离线输入、组合缓冲和各轨结果另随输入帧数增长。现有 `Adapter::plans` 在准入时不接收输入，3 GiB 是本资产固定工作集的准入值，长音频的输入相关主机峰值未实测。 [固定图构建](https://github.com/0xShug0/audio.cpp/blob/488cdc6f4b2e16ce01f000c5d93e717e70c0ff76/src/models/demucs/pipeline.cpp) · [整段离线缓冲](https://github.com/0xShug0/audio.cpp/blob/488cdc6f4b2e16ce01f000c5d93e717e70c0ff76/src/models/demucs/session.cpp)

原生 CUDA 和 Vulkan 各对同一秒 44.1 kHz 单声道测试信号成功返回四轨。Windows 专用显存事实显示，两个后端会话创建后仍在首次 `run` 追加分配。#4 的 `Adapter::open` 契约要求在放行并行执行前完成 GPU 分配，当前 `HTDemucsSession::prepare` 只检查音频契约，#12 的 C ABI 无这部分执行分配的提前物化接口。因此本资产不声明 GPU 调度方案。此缺口属于原生资源准备与 #4 准入的边界，保留现有调度规则。 [已验收的 Windows GPU 事实](issue-12-audio-cpp.md) · [现行资产适配契约](../src/assets.rs)

| 官方 audio.cpp 包的原生探针 | 会话创建后可用专用显存 | 一次执行后可用专用显存 | 执行耗时 |
| --- | ---: | ---: | ---: |
| CUDA 13.3，CUDA0 `0000:01:00.0` | 16,261,009,408 B | 16,204,378,112 B | 0.543 s |
| Vulkan，Vulkan1 `0000:06:00.0` | 16,431,132,672 B | 16,296,046,592 B | 15.054 s |
| CPU portable，Core i5-13600K | — | — | 6.995 s |

## Windows 复验

Windows 11 26H2 x64（`26300.10251`），Core i5-13600K，双 NVIDIA RTX 2000 Ada（驱动 `621.47`），Rust/Cargo `1.97.1`，libclang `18.1.1`，FFmpeg `N-117043-g8707c8660d`，WinFsp `2.2.26323`。独立 Kernel 使用官方 v0.1.1 Windows x86_64 归档（`e9847f068da75fed5a5fe009d73202c75ea8a3ad`，归档 SHA-256 `b0ad9525c3bf3caae459f19c7028aab881d67501963fbba8d55169b841dfb127`）。最终源构建用归档未改动的 Rust 绑定 `src/lib.rs`（SHA-256 `efda70c2593dd2861afec5068f655f4b1cdcb679c6d6073e85beeedf856e0675`）。 [官方 Kernel 归档](https://github.com/CurioForges/Kernel/releases/tag/v0.1.1) · [audio.cpp Windows 发行包](https://github.com/0xShug0/audio.cpp/releases/tag/v0.9.9)

按 [仓库构建说明](../README.md#windows-x86_64-构建)、[#12](issue-12-audio-cpp.md#windows-复验) 和 [#5](issue-5-kernel-processors.md#构建与独立实例复验) 准备固定原生依赖、官方 Kernel 归档及绑定，设置 `LIBCLANG_PATH`。验收输入取既有 `jfk.wav` 的一秒真实语音，加入测试用 180 Hz 正弦信号构建双声道，再转换一份单声道。 [固定语音样本](https://github.com/ggml-org/whisper.cpp/blob/96ec4d9823e9d0211944172da35f9f29134af990/samples/jfk.wav)

```powershell
curl.exe -fLsS 'https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/0dc9c9307387635eb7731ae879671026c6994824/HTDemucs-GGUF/htdemucs-q8_0.gguf' -o target/fixtures/htdemucs-q8_0.gguf
Get-FileHash -Algorithm SHA256 target/fixtures/htdemucs-q8_0.gguf
ffmpeg -v error -y -ss 2 -i target/upstream/whisper/samples/jfk.wav -f lavfi -i 'sine=frequency=180:sample_rate=44100:duration=1' -filter_complex '[0:a]aformat=sample_fmts=s16:sample_rates=44100:channel_layouts=mono[s];[1:a]volume=0.6,aformat=sample_fmts=s16:sample_rates=44100:channel_layouts=mono[t];[s][t]amerge=inputs=2' -t 1 -c:a pcm_s16le target/fixtures/issue-13-stereo.wav
ffmpeg -v error -y -i target/fixtures/issue-13-stereo.wav -ac 1 -c:a pcm_s16le target/fixtures/issue-13-mono.wav
$env:ATELIER_CLIENT = (Resolve-Path target/kernel-v0.1.1/atelier_client.dll).Path
cargo fmt --all -- --check
cargo fmt --manifest-path kernel-domain/Cargo.toml --package atelier-engines-domain -- --check
cargo clippy --locked --offline --all-targets --features audio-cpp -- -D warnings
cargo clippy --manifest-path kernel-domain/Cargo.toml --locked --offline --all-targets --features audio-cpp -- -D warnings
cargo test --locked --offline
cargo test --manifest-path kernel-domain/Cargo.toml --locked --offline
cargo build --manifest-path kernel-domain/Cargo.toml --locked --offline --release --features audio-cpp --all-targets
```

将官方 ZIP 解压到 `G:\Development` 下的新独立工作目录，使用该目录自己的 Kernel 数据库、根目录和管道名称。把新构建的 `atelier-engines-domain.exe`、`windows_acceptance.exe` 和官方 `atelier_client.dll` 一起复制到独立 `bin`。域部署文件中的路径均为绝对路径。audio.cpp 提取内嵌 GGUF 包时需要可写的原生临时目录，此次通过测试实例进程的 `TEMP`、`TMP` 指向其专属 `temp`。 `--init` 产生的样板域未启动。实际调用的两个域均为 Rust 可执行文件。

```powershell
$config = Join-Path $instance 'engines.json'
@{ htdemucs_q8_0 = @{
    gguf = (Resolve-Path target/fixtures/htdemucs-q8_0.gguf).Path
    libs = (Resolve-Path target/audio-cpp-v0.9.9/libs).Path
} } | ConvertTo-Json | Set-Content $config
& $kernel --init (Join-Path $instance 'demo')
Start-Process -FilePath $kernel -ArgumentList "--db `"$db`" --root `"$root`" --control-pipe $pipe" -WorkingDirectory $instance -WindowStyle Hidden
& $kernel control attach --pipe $pipe --domain-id engines --command (Join-Path $bin 'atelier-engines-domain.exe') --arg $config
& $kernel control attach --pipe $pipe --domain-id issue5_probe --command (Join-Path $bin 'windows_acceptance.exe')
& $kernel control snapshot engines --pipe $pipe
& $kernel control snapshot issue5_probe --pipe $pipe
& $kernel control handlers --pipe $pipe --scope business --domain engines --view full --json
$body = @{message_type='Verify'; data=@{
    waveform=(Resolve-Path target/fixtures/issue-13-stereo.wav).Path
    htdemucs_mono_waveform=(Resolve-Path target/fixtures/issue-13-mono.wav).Path
}} | ConvertTo-Json -Compress
& $kernel call issue5_probe.verify $body --envelope --db $db
& $kernel control detach issue5_probe --pipe $pipe
& $kernel control detach engines --pipe $pipe
```

## 本机结果和原始证据

最终实例 `G:\Development\Engine13-HTDemucs-5aebf7b7`。WinFsp 初始化通过，两个域活动，正式目录共 29 项。HTDemucs 仅出现在通用普通单次的模型目录中，业务输入和结果均有 C4 标记。裸路径请求为 `contract_invalid`，另三种模式均为 `capability_unsupported`。

| 真实调用 | 业务结果 | 实际耗时 |
| --- | --- | ---: |
| 双声道普通单次 `…00000028` | 四个 `audio/wav`，每个 352,856 B，44,100 Hz、2 声道、1,000 ms | 8.260 s |
| 单声道普通单次 `…00000040` | 四个 `audio/wav`，每个 176,456 B，44,100 Hz、1 声道、1,000 ms | 8.444 s |
| 排队取消 `…00000042` | 权威 `message_id` 成功取消，调用终态 `execution_failed` / `queued_cancelled` | — |

业务结果的 8 个文件均由探针通过正式相对路径打开，验证 C4 大小、`file_type`、WAV 容器及帧数与业务媒体元数据相符，并读取到非空原生音频。传临时操作号取消返回 `false`。同一排队消息取消后再请求、以及对已进入原生执行的消息请求排队取消均返回 `false`。两个成功消息的真实日志含资源分配和请求结算，无伪造的分离百分比。进程私有内存从峰值 2,945,298,432 字节回落至 12,812,288 字节，工作集从 941,723,648 字节回落至 26,079,232 字节。两域 detach 后管理列表为空，独立进程已退出。验收使用有界等待来报告无进展，表中的推理耗时仅为观察值。

```text
status=completed
probe message_id=msg_1798860656422_6c88983ead52476da4a7f15457cf0caf_00000000000000000012
queued_cancelled=msg_1798860664829_6c88983ead52476da4a7f15457cf0caf_00000000000000000042
active_cancellation=false
stereo example=objects/engines/separation/ad2c79b9aa3c479a86a16dba620a9e78/drums.wav
mono example=objects/engines/separation/3b62c0805bfb45a5b4485186d7924c4e/drums.wav
```

| 完整本地证据 | SHA-256 |
| --- | --- |
| 独立实例 `probe.log` | `3724dca6e86a4398890d3bec8d6550bd2996912dcc24597c56dfd884a25e45f7` |
| 独立实例 `engine-memory.csv` | `ecad7957c1f9ea22e50cb2e26449ee13022bc4e171f771d89abc218348ac276a` |
| 独立实例 `handlers.json` | `957ac992088cfa9e693f46b6ae571ffaa11c5e2ce13dbc6c16e6ca5e580bc2d8` |
| `target/issue-13-native-cuda-actual.log` | `b8bf2a41d2db24219e5fb2d036e377a6b0bf24cc84e1ec078814acdd2095436e` |
| `target/issue-13-native-vulkan.log` | `ada008018f3b8fac0fa1b36d89af41993b536376666e5f224d22bb7915f9177c` |
| `target/issue-13-native-cpu.log` | `4dd6e5a2a2e92c673110dcf1e3a4f5f5461194c303b5f7a93dff1fecd739418a` |

构建、格式检查、Clippy 及默认测试通过，输出见 `target/issue-13-final-checks.log`。另显式运行了 #12 的 Silero VAD CPU 后端回归（1/1）和 #4 的已配置 CPU 资产回归（1/1），分别记录于 `target/issue-13-regression-audio-cpp.log` 和 `target/issue-13-regression-assets.log`。后者也运行了 Qwen 的实际会话接续和隔离用例。

```powershell
$env:ATELIER_NATIVE_BUILD = (Resolve-Path target/native/cpu).Path
$env:ATELIER_TEST_QWEN = '1'
cargo test --release --locked --offline --features audio-cpp --test windows_audio_cpp -- --ignored --nocapture
cargo test --release --locked --offline --test windows_assets -- --ignored --nocapture
```

## 未执行项

CUDA 和 Vulkan 完成了原生资源探针，未在 Kernel 中调度 HTDemucs。未执行长音频资源峰值验证、其他精度或检查点、多卡分离、其他操作系统及算法准确率或性能基准。原生推理中断和流式增量没有对应的已声明能力。没有进行生产切换。

## 12:06 GPU 准入追查

追查从 PR #29 的 `5b12cb42f13a3ee37f4ab38e5dee5768e1298ad6` 开始。远端主干为 `e4f0794eddbf5c19f326b102ce6e67c3e9bc0f11`。按业主决定，核实固定版实际分配后再判断 GPU 是否可接入。 [业主决定](https://github.com/CurioForges/domain-engines-native/issues/13#issuecomment-8298467088)

### 源码与分配边界

- 会话构造通过 `HTDemucsGraph::rebuild` 分配权重、常量和 GGML 图缓冲。公开 `audiocpp_session_prepare` 调用 `HTDemucsSession::prepare`，仅检查输入采样率、声道并标记就绪。`audiocpp_session_run` 仍重新执行该输入校验，再调用实际分离。 [固定图的分配](https://github.com/0xShug0/audio.cpp/blob/488cdc6f4b2e16ce01f000c5d93e717e70c0ff76/src/models/demucs/pipeline.cpp#L1397-L1410) · [模型准备](https://github.com/0xShug0/audio.cpp/blob/488cdc6f4b2e16ce01f000c5d93e717e70c0ff76/src/models/demucs/session.cpp#L149-L168) · [C ABI 调用顺序](https://github.com/0xShug0/audio.cpp/blob/488cdc6f4b2e16ce01f000c5d93e717e70c0ff76/src/capi/audiocpp.cpp#L772-L809)
- 两个 GGML GPU 后端的 `graph_plan_create`、`graph_plan_update`、`graph_plan_compute` 都为空。通用 `ggml_backend_sched_reserve` 只预备 GGML 图张量分配器。CUDA 在执行算子时扩充同一上下文的 VMM 池，Vulkan 在记录、提交执行命令期间扩充缓冲。固定 C ABI 没有独立准备这些执行资源的入口，也没有在实际设备分配前向调用方交付精确需求和等待准入的回调。 [CUDA VMM 池](https://github.com/0xShug0/audio.cpp/blob/488cdc6f4b2e16ce01f000c5d93e717e70c0ff76/external/ggml/src/ggml-cuda/ggml-cuda.cu#L524-L571) · [CUDA 图接口](https://github.com/0xShug0/audio.cpp/blob/488cdc6f4b2e16ce01f000c5d93e717e70c0ff76/external/ggml/src/ggml-cuda/ggml-cuda.cu#L5516-L5533) · [Vulkan 图接口](https://github.com/0xShug0/audio.cpp/blob/488cdc6f4b2e16ce01f000c5d93e717e70c0ff76/external/ggml/src/ggml-vulkan/ggml-vulkan.cpp#L15969-L15985) · [GGML 张量分配器预备](https://github.com/0xShug0/audio.cpp/blob/488cdc6f4b2e16ce01f000c5d93e717e70c0ff76/external/ggml/src/ggml-backend.cpp#L2027-L2044)
- #4 在 `Adapter::open` 返回后释放串行分配门，之后可放行其他普通任务和会话。现有实现没有执行中重新进入分配门的入口。一次较大的计划数字、把整个 `run` 放到该门内、或给 C API 另加一层调用包装都无法满足本轮同时要求的真实设备准入与并行执行。Windows `SetVideoMemoryReservation` 提供最小工作集提示，无法替代同一原生上下文持有的执行资源。 [现行适配约定](../src/assets.rs) · [现行调度代码](../src/assets/scheduler.rs) · [#4 决策](https://github.com/CurioForges/domain-engines-native/issues/4) · [Windows DXGI 文档](https://learn.microsoft.com/windows/win32/api/dxgi1_4/ns-dxgi1_4-dxgi_query_video_memory_info)

### Windows 真实分配观测

同一主机、同一固定权重、同一物理卡 `0000:01:00.0`（`CUDA0`、`Vulkan2`，LUID `00000000:d0bf8289`）。原生探针通过官方 `audiocpp_session_create` 建立 session、复用同一请求显式调用 `audiocpp_session_prepare`、执行一次 `audiocpp_session_run`。输入是一秒 44.1 kHz PCM 测试信号，逐次记录系统 WDDM 专用显存及 `IDXGIAdapter3::QueryVideoMemoryInfo` 当前进程本地显存。`run` 内的进程读数是采样峰值，瞬时更高值仍可能出现在采样之间。 [Windows 资源事实的实现](../src/windows_gpu.rs)

| 阶段 | CUDA 系统剩余 / 进程使用（字节） | Vulkan 系统剩余 / 进程使用（字节） |
| --- | ---: | ---: |
| 加载权重前 | 16,768,499,712 / 117,440,512 | 16,886,771,712 / 0 |
| 会话创建后 | 16,223,236,096 / 662,700,032 | 16,431,132,672 / 451,784,704 |
| 显式 `prepare` 后 | 16,223,236,096 / 662,700,032 | 16,431,132,672 / 451,784,704 |
| `run` 内进程采样峰值 | — / 719,323,136 | — / 586,526,720 |
| `run` 后 | 16,166,604,800 / 719,323,136 | 16,296,046,592 / 586,526,720 |
| 释放原生句柄后 | 16,755,904,512 / 130,023,424 | 16,865,370,112 / 18,329,600 |

CUDA 系统剩余与进程使用分别变化 56,631,296 字节。NVTX 标记之间 `prepare` 无 CUDA 分配事件。首次 `run` 首个 GPU kernel 启动后，Nsight 记录 5 笔 `Device` 分配合计 42,075,136 字节，其中两次 VMM 各增加 16,777,216 字节。可关联到两个 `cuMemCreate`、两个 `cuMemMap` 和三个 `cudaMalloc` 调用。另有 `Device Static` 事件。CUDA API 记录与 WDDM 驻留口径不同，这些数字不作为资产计划上限。Vulkan 在 `run` 内记录 X/Y 工作缓冲扩容，日志最大的 Y 分配请求为 115,605,504 字节。系统剩余减少 135,086,080 字节，同一进程增加 134,742,016 字节。两次 `run` 均返回 4 个具名轨道。释放后进程读数明显下降，仍有驱动级占用，探针退出后 `nvidia-smi` 显示两卡均回到 9 MiB、0% 利用率。

本轮命令在 CPU 验收同一 Windows 环境运行，CUDA 使用本机 Nsight Systems `2025.6.3`。临时探针源码、CUDA SQLite 查询汇总 `cuda-phased-allocator.json` 和原始证据保存在 `target/issue-13-gpu-admission/`。构建使用仓库从官方头文件生成的 `audio-cpp.rs`，没有重定义 C ABI。第一份 CUDA trace 的 Nsight CLI 未捕获应用控制台，带 NVTX 的正式记录同时写出 `cuda-phases.log`。

```powershell
$diag = (Resolve-Path target/issue-13-gpu-admission).Path
$env:TEMP = Join-Path $diag 'temp'
$env:TMP = $env:TEMP
$env:ISSUE13_AUDIOCPP_BINDINGS = (Get-ChildItem target/release/build -Recurse -Filter audio-cpp.rs | Select-Object -First 1).FullName
$env:ISSUE13_PCI = '0000:01:00.0'
Copy-Item -LiteralPath "$diag/probe.rs" -Destination tests/issue13_gpu_admission_probe.rs
cargo test --release --locked --offline --features audio-cpp --test issue13_gpu_admission_probe --no-run
$probe = (Get-ChildItem target/release/deps -Filter 'issue13_gpu_admission_probe-*.exe' | Sort-Object LastWriteTime -Descending | Select-Object -First 1).FullName
$nsys = 'C:/Program Files/NVIDIA Corporation/Nsight Systems 2025.6.3/target-windows-x64/nsys.exe'
$env:ISSUE13_DRIVER = 'CUDA'
$env:ATELIER_AUDIO_CPP_GPU_LIBS = (Resolve-Path target/audio-cpp-v0.9.9-cuda13.3/libs).Path
$env:ISSUE13_NVTX_DLL = 'C:/Program Files/NVIDIA Corporation/NvToolsExt/bin/x64/nvToolsExt64_1.dll'
$env:ISSUE13_PHASE_LOG = "$diag/cuda-phases.log"
& $nsys profile --trace=cuda,cublas,nvtx --sample=none --cpuctxsw=none --cuda-memory-usage=true --force-overwrite=true --output "$diag/cuda-phased" $probe --nocapture
& $nsys export --type=sqlite --force-overwrite=true --output "$diag/cuda-phased.sqlite" "$diag/cuda-phased.nsys-rep"
$env:ISSUE13_DRIVER = 'Vulkan'
$env:ATELIER_AUDIO_CPP_GPU_LIBS = (Resolve-Path target/audio-cpp-v0.9.9-vulkan/libs).Path
Remove-Item Env:ISSUE13_NVTX_DLL,Env:ISSUE13_PHASE_LOG -ErrorAction SilentlyContinue
$env:GGML_VK_MEMORY_LOGGER = '1'
& $probe --nocapture *> "$diag/vulkan.log"
```

| 原始证据 | SHA-256 |
| --- | --- |
| `cuda-phases.log` | `5ef704fb99eef452523e31c8fc07031e12fa1a7801fd7b526a650436b6646a16` |
| `cuda-phased.nsys-rep` | `6aa35a7b7624ac8e88af3a1cf516b1420d92a7d32056fcc8896ecd6639b93d08` |
| `cuda-phased.sqlite` | `6ffc126686b11576b6d1e052c9fcc86041ca569465bf56f869c2f8c3870784a8` |
| `vulkan.log` | `b315d0eee661e0afb57c11cdb90f9f27e961bd74dd877fb2f22e46e9db24ac57` |

### 待决定的最小变更

优先补原生后端能力。由 audio.cpp/GGML 对选定 GPU 和固定模型图提供两步原生接口，先给出可核实的执行占用需求，再在同一 native session 和实际 allocator 中建立并持有完整工作区。现有 `Adapter::open` 在串行分配段内调用准备接口，并在取得确证后交还分配门。随后真正分离只执行一次。接口必须覆盖算子池、库工作区和首次驱动分配；如后端无法给出完整保证，仍然没有 GPU 方案。此路径保留 #4 的现有准入和优先级。

若原生侧只能在开始执行后揭示精确需求，需要由原生分配边界提供分配前的可阻塞请求，再由 #4 明确定义运行中再次准入，复用现有逐卡 WDDM 事实和原有 80% 规则。CUDA 轨迹显示分配发生在首个 kernel 之后，即使在 `run` 前加一次准入也不足以实现此路径。此方案涉及运行通知、等待及释放语义，须经业主确认。

本轮只提交技术证据和最小设计。CPU 普通单次继续采用上一轮独立 Kernel 验收结果。未启用 CUDA/Vulkan 的 Kernel 调度，未执行 GPU C4 和单卡并发准入验收。没有改变引擎调度、公开 handler 或生产配置。

## 12:48 与 12:49:57 显存承诺与弹性准入

本轮实现提交 `83daf13a3d63409ca3a01aec731716e51f8ba003`，基于调查报告提交 `f42cf62da802300af3613381be11b8901246c049`。以下规则以最后一次业主确认的适用范围为准。 [#4 准入预留定案](https://github.com/CurioForges/domain-engines-native/issues/4#issuecomment-8299169933) · [#13 弹性增长补充定案](https://github.com/CurioForges/domain-engines-native/issues/13#issuecomment-8299194958)

`DeviceDemand.bytes` 表示当前准入阶段的总需求，`deferred_bytes` 是其中明确承诺稍后分配的 GPU 部分。原生装载成功后，现有 Lease 在释放串行分配门前将承诺按物理 PCI 身份计入共享调度状态。候选准入使用新任务总需求、WDDM 当前实际占用和同卡有效承诺。通用任务按逐卡 80% 比较，并按扣除承诺后的可用量排序。标准任务按实际可用量扣除承诺后比较，同时保留每卡一个标准槽。

现有后端没有提供可逐 Lease 归因的兑现通知。实现完整持有该项承诺，随原生上下文释放后退租。失败前未建立的承诺无需回收，已建立的承诺沿普通调用、执行失败、关闭会话和停止后的原生资源回收路径退回。WDDM 仍是物理容量和实际占用的权威，每次后续准入读取当前值。已运行任务的自然增长不会触发停止。队列、优先级、同级 FIFO、排队取消、会话和 29 项公开入口沿用原契约。 [资源计划及实现](../src/assets.rs) · [准入与租用](../src/assets/scheduler.rs)

### HTDemucs 的本轮设备范围

HTDemucs CUDA/Vulkan 的原生四轨能力已经实测。此版本 GPU 会话构造用后端实际分配权重缓冲、常量和固定图。源码传入的 1 GiB、128 MiB 和 768 MiB 数值属于主机 GGML 上下文容量，设备缓冲随后由所选后端分配。GGML 的图张量尺寸测量接口需要已经构建的 `ggml_cgraph`。官方 audio.cpp C ABI 只公开已创建会话的设备信息、执行准备和运行，未公开在创建前为该 HTDemucs 配置获取当前阶段初始 GPU 总需求的入口。早期 WDDM 和原生日志中的观察值保留为实测证据，未写入资产资源计划。 [权重缓冲创建](https://github.com/0xShug0/audio.cpp/blob/488cdc6f4b2e16ce01f000c5d93e717e70c0ff76/include/engine/framework/core/backend_weight_store.h#L37-L57) · [固定图构造](https://github.com/0xShug0/audio.cpp/blob/488cdc6f4b2e16ce01f000c5d93e717e70c0ff76/src/models/demucs/pipeline.cpp#L1436-L1466) · [公开 C ABI](https://github.com/0xShug0/audio.cpp/blob/488cdc6f4b2e16ce01f000c5d93e717e70c0ff76/include/audiocpp.h#L268-L315)

因此本轮资产仍仅声明 CPU 普通单次。当前缺少的是可靠的 GPU 初始准入需求。执行期后续自然增长没有设置固定上限。将来如果原生接口能独立提供初始设备需求和已知承诺值，就可用同一调度入口准入。固定版也没有可控的额外 GPU 分配阶段接口，本轮无需新增阶段队列或后台监视。

### Windows 复验与证据

继续使用 Windows 11 x64 `26300.10251`、双 RTX 2000 Ada、驱动 `621.47`、Rust `1.97.1` 和未改动的官方 Kernel `v0.1.1` 绑定。根库和 Kernel 域的 Clippy、格式检查、根库测试均通过。调度单元检查覆盖精确 80% 边界、标准槽、同 PCI 的 CUDA/Vulkan 承诺共用、候选排序、失败前后清理，以及在观测到 83% 实际占用时等待新增通用任务、保留正在运行的任务。原生验收命令如下。

```powershell
cargo fmt --all -- --check
cargo clippy --locked --offline --all-targets --features audio-cpp -- -D warnings
cargo clippy --manifest-path kernel-domain/Cargo.toml --locked --offline --all-targets --features audio-cpp -- -D warnings
cargo test --locked --offline --features audio-cpp
$env:ATELIER_NATIVE_BUILD = (Resolve-Path target/native/cpu).Path
$env:ATELIER_CLIENT = (Resolve-Path target/kernel-v0.1.1/atelier_client.dll).Path
cargo build --manifest-path kernel-domain/Cargo.toml --locked --offline --release --features audio-cpp --all-targets
$env:ATELIER_NATIVE_BUILD = (Resolve-Path target/native/accelerated).Path
$env:ATELIER_TEST_GPU = '1'
$env:ATELIER_TEST_QWEN = '1'
cargo test --release --locked --offline --test windows_assets -- --ignored --nocapture
$env:ATELIER_AUDIO_CPP_GPU_LIBS = (Resolve-Path target/audio-cpp-v0.9.9-vulkan/libs).Path
$env:ATELIER_AUDIO_CPP_COMPARE_BUILTINS = '1'
cargo test --release --locked --offline --features audio-cpp --test windows_audio_cpp_gpu -- --ignored --nocapture
```

- Windows 真实调度套件通过（1/1，6.34 s）。两个真实 llama.cpp 通用任务同时在 `0000:01:00.0` 持有独立上下文。测试资产声明承诺 `134,217,728` 字节，取自测试使用的独立 Whisper 压力前后差值，用于覆盖队列边界。两上下文持有时，WDDM 报告可用 `16,791,588,864`，扣除承诺后为 `16,657,371,136`，低于第三个任务所需分界 `16,739,164,160`。第三个任务排队且可取消，两个已准入任务的排队取消均返回 `false`。释放第二个上下文后 WDDM 可用 `16,795,783,168`，第一份承诺仍让后续任务等待。第一份 Lease 释放后后续请求成功。另一次普通请求在实际取得原生上下文后返回输入错误，后续大需求仍成功，确认错误路径退租。现有标准优先、标准和通用双向共存、每卡单槽、跨卡、停止、会话关闭及回收回归均通过。
- Windows Vulkan/CUDA 物理身份回归通过（1/1，1.86 s）。实际 Vulkan1/Vulkan2 对应 CUDA 后端的 `0000:06:00.0`、`0000:01:00.0`，均读到物理容量 `16,899,899,392` 字节。使用模块一既有 VAD fixture 验证实际设备放置和释放。Intel 核显没有可确认的专用显存事实，仍为 `ReportedOnly`。
- 按前文复验命令在 `G:\Development\Engine13-HTDemucs-9ad0d8fc` 新建独立 WinFsp 实例，使用本轮 CPU 构建。外层正式回执 `msg_1798865852902_762c3c145b864e0c9294884c3dce5cd5_00000000000000000012`，状态 `completed`。29 项入口、单双声道各四轨正式 C4、实际 WAV 元数据和排队取消 `msg_1798865860916_762c3c145b864e0c9294884c3dce5cd5_00000000000000000042` 均通过。两次普通调用耗时 7.884 s 和 8.224 s，仅作记录。进程私有内存峰值 `2,945,110,016` 字节，最后读到 `12,746,752` 字节。两域已退出，独立实例管理列表为空。

| 完整证据 | SHA-256 |
| --- | --- |
| `target/issue-13-admission-final-checks.log` | `cf121b994052979f16109b3cf6b5a4e8885630957171ee557ba116b39a0c4a6b` |
| `target/issue-13-admission-final-windows-gpu.log` | `ae79fdf6ca545c1b18800a09f1e0c82a6466ba4d85859f11584c9888ae78435e` |
| `target/issue-13-admission-cross-backend.log` | `a7d62d1796401744202143e9eb1baed8363d56dbb8e8738bfd01649d868fc8f0` |
| 独立实例 `probe.log` | `38297baaf58f517ffd696170b0f17250ce0a7c765d509ece895ca7c70c56f820` |
| 独立实例 `engine-memory.csv` | `9f80d46d9b77222390f23fa05c9474ea03edc5c91dd14526d32ca2c355e74115` |
| 独立实例 `handlers.json` | `957ac992088cfa9e693f46b6ae571ffaa11c5e2ce13dbc6c16e6ca5e580bc2d8` |

未执行 HTDemucs GPU 的 Kernel C4 四轨及该资产的 GPU 并发验收。同卡准入测试使用真实 llama.cpp 上下文和显式的测试承诺。未验证可归因的部分兑现或原生运行中二次准入。无合并、发布或生产切换。

## 13:17 与 13:18 实际加载确认与缓存

基于 `84303c29f2e74aa77acf8a04194aab22393e2733` 实现 GPU 实际加载确认。实现提交为 `10b6462e1140b256a888d50e9092daca8f9a584f`，WDDM 发布延迟修正及最终实测代码为 `f607f8e0e2d331ea4f4e0c1bad12dafa833e119d`。 [#4 实际加载定案](https://github.com/CurioForges/domain-engines-native/issues/4#issuecomment-8299631759) · [#13 初始化需求缓存定案](https://github.com/CurioForges/domain-engines-native/issues/13#issuecomment-8299648789)

### 实现和部署

- `DeviceDemand` 可声明加载前未知的 GPU 初始需求。现有 `Scheduler` 在串行分配段中按 WDDM 物理设备身份、当前余量和有效显存承诺选择候选卡，在同一线程实际装载。只有重新核验通过才交还分配门和执行。通用任务依旧按有效余量排序并使用逐卡 80% 新增准入线。标准任务沿用实际容量和每卡标准槽。
- 加载后的专用显存超线，或者接近边界且全卡计数尚不能确认进程已观测到的显存增长时，释放刚建立的上下文。请求回到原优先级队首，只有对应物理卡的有效余量改善才在该卡重试。其他可行的物理卡仍按既有策略选择。准入中的不完整 WDDM 数据按实际诊断失败，固定 C ABI 的明确设备缓冲分配失败进入资源等待，其他原生错误原样终结。在已有串行段内最多复读一次 WDDM，复读沿用现有 250 ms 资源刷新间隔。
- 同一代际内，单独装载时可归因的正向 DXGI 进程显存差值，在通过 WDDM 准入后用作下次同配置的初始预测。键由代际内唯一的模型与固定资产部署、驱动、物理 PCI 身份及容量组成。其他活跃租用存在时，进程总差值无法按任务分开，该次不更新预测。配置更新由 Kernel 启动新代际，同时得到新缓存。每次命中后仍实际完成原生装载并复核 WDDM，普通结束释放权重和原生上下文。已有运行任务可自然增长，80% 检查只发生在新增准入。 [调度实现](../src/assets/scheduler.rs) · [进程显存观测](../src/windows_gpu.rs)
- `htdemucs_q8_0.device` 为部署选项，可显式选 `cuda` 或 `vulkan`，缺省仍为 `cpu`。GPU 使用对应的固定 audio.cpp v0.9.9 官方包及模型原生权重转换默认值。`cpu` 沿用四线程 F32 运行配置。没有自动切换设备。29 项公开入口、C4 对象和资产单次业务能力保持原契约。

```json
{
  "htdemucs_q8_0": {
    "gguf": "G:/fixtures/htdemucs-q8_0.gguf",
    "libs": "G:/native/audio-cpp-v0.9.9-cuda13.3/libs",
    "device": "cuda"
  }
}
```

### 最终实测

Windows 11 26H2 x64 `26300.10251`、Core i5-13600K、双 RTX 2000 Ada、驱动 `621.47`、Rust `1.97.1`、WinFsp `2.2.26323`。各能力用 `G:\Development` 下隔离的官方 Kernel v0.1.1 实例验收，Rust 绑定和 DLL 来自官方包。本轮 C4 输入沿用上文固定真语音信号和两份 WAV，模型权重仍是 `955717e8` Q8_0。设备限定环境变量仅用于隔离验证，生产选卡继续用实时 WDDM。

| 用例与独立实例尾号 | 通过的实际检查 |
| --- | --- |
| CUDA 四轨 `4640a9a0` | 29 项注册，PCI `0000:01:00.0`，单声道和双声道各四个正式 C4 WAV，均为 44,100 Hz、1,000 ms，探针重新打开每轨并核验实际字节及声道。首次预测为空，实际初始观测为 `545,259,520` 字节。随后同配置以该值预测，再次实际加载并通过 WDDM 确认。双声道 0.995 s，单声道 0.586 s。 |
| Vulkan 同卡并发 `66379c58` | PCI `0000:06:00.0` 上两个调用的资源分配日志均先于任一结算，两个调用各交付四轨。首次预测为空，实际观测 `451,784,704` 字节。随后请求使用该预测。另一任务活跃时，该次不归因进程显存差值。后一项实际准入时系统可用 `15,962,640,384` 字节。 |
| CUDA 拒绝与排队 `ba0e542c` | 同卡独立进程在试加载前造成专用显存占用 `13,333,037,056` 字节。新上下文加载后，WDDM 实际占用达到 `13,958,791,168` 字节，高于通用准入线 `13,519,919,513`。上下文释放，权威消息 ID `…00000020` 重新排队并成功取消。一条试加载核验日志，无执行放行。 |
| Vulkan 发布延迟与排队 `4c11aeb9` | 压力下首次实际读取的全卡占用仍是 `13,408,665,600` 字节，进程已观测到 `451,784,704` 字节增长，超过开始时能用的准入余量。最初实现曾把该次错误放行，失败回执和日志保存在 `Engine13-Confirm-vulkan-pressure-142aa73b`。最终构建保留串行门复读，仍无法确认显存已计入后回收，原消息 `…00000020` 排队并取消。跨两个资源刷新周期仅一次试加载。 |
| 非资源错误 `442327de` | 配置指向不存在的 GGUF，正式结果 `execution_failed` / `asset_execution_failed`，携带 `audiocpp_model_load` 状态 3 和原生诊断。 |
| 配置更新 `beca5163` | 同一隔离 Kernel 中 `control update engines --spec` 将进程 PID `169204` 的 CUDA 部署切到 PID `153192` 的 Vulkan 部署。新代际首次预测为空，实测重新取得 `451,784,704` 字节，其后按新观测预测。更新前后正式 C4 四轨成功。 |
| CPU 回归 `a613b76e` | 单双声道各四轨，29 项注册，排队取消、未支持模式回执和媒体元数据通过。双声道 7.423 s，单声道 7.596 s。 |

CUDA 首次确认后 WDDM 已用 `638,857,216` 字节，执行期间采样峰值 `695,488,512` 字节。两次普通调用完成后为 `106,188,800` 字节。Vulkan 两个同卡任务的采样峰值 `1,057,361,920` 字节，完成后为 `34,529,280` 字节。压力负载也实际释放，两个测试域卸载后各实例域列表为空，探针退出后两卡 `nvidia-smi` 均为 9 MiB、0%。耗时仅作为展示值。

`windows_assets` 真实双 RTX 2000 Ada 回归通过（1/1，6.04 s），包括既有逐设备准入、通用与标准共存、标准槽、排队优先级、同级 FIFO、外部压力缓解、停止、会话与承诺回收。格式检查、根库 Clippy 的两种构建配置、Kernel 域 Clippy、根库测试及 Release 构建均通过。调度单元检查还验证缓存命中、驱动变化时重新试加载和相同压力下不重试。

### 实际复验命令和日志

使用仓库前述固定制品并设置 `LIBCLANG_PATH`。在 Visual Studio x64 Developer PowerShell 中构建本地压力探针。该探针仅调用 CUDA DLL 在空闲测试卡短期分配和释放内存，实际压力由同一物理卡的 WDDM 计数核对。PowerShell 验收驱动和压力源码保留在本地 `target`，测试运行在独立 Kernel，验收函数来自提交中的 `windows_acceptance`。

```powershell
$env:ATELIER_CLIENT = (Resolve-Path target/kernel-v0.1.1/atelier_client.dll).Path
$env:ATELIER_NATIVE_BUILD = (Resolve-Path target/native/accelerated).Path
cargo fmt --all -- --check
cargo fmt --manifest-path kernel-domain/Cargo.toml --package atelier-engines-domain -- --check
cargo clippy --locked --offline --all-targets -- -D warnings
cargo clippy --locked --offline --all-targets --features audio-cpp -- -D warnings
cargo clippy --manifest-path kernel-domain/Cargo.toml --locked --offline --all-targets --features audio-cpp -- -D warnings
cargo test --locked --offline --features audio-cpp
cargo build --manifest-path kernel-domain/Cargo.toml --locked --offline --release --features audio-cpp --all-targets
cl.exe /nologo /O2 /EHsc /Fo:target/issue-13-pressure.obj /Fe:target/issue-13-pressure.exe target/issue-13-pressure.cpp
./target/issue-13-run-confirmation.ps1 -Device vulkan -Probe pressure
./target/issue-13-run-confirmation.ps1 -Device cuda -Probe normal
./target/issue-13-run-confirmation.ps1 -Device vulkan -Probe parallel
./target/issue-13-run-confirmation.ps1 -Device cuda -Probe pressure
./target/issue-13-run-confirmation.ps1 -Device cuda -Probe non_resource_error
./target/issue-13-run-confirmation.ps1 -Device cpu -Probe normal
./target/issue-13-run-confirmation.ps1 -Device cuda -Probe normal -Reconfigure
Remove-Item Env:CUDA_VISIBLE_DEVICES,Env:GGML_VK_VISIBLE_DEVICES -ErrorAction SilentlyContinue
$env:ATELIER_TEST_GPU = '1'
$env:ATELIER_TEST_QWEN = '1'
cargo test --release --locked --offline --test windows_assets -- --ignored --nocapture
```

| 完整证据 | SHA-256 |
| --- | --- |
| CUDA 四轨 `probe.log` | `10f2652a8160a59ed32237593209fab21c1c026d22101c76daff7e1731ee2e7e` |
| Vulkan 同卡并发 `probe.log` | `5e73cda9b114a0d858295cae6353d485e32312bcfb1d68ea3b05bddeae02e408` |
| CUDA 压力 `probe.log` | `7e83a00fb5f6d2f3dba047339b54bb17de739c14389e84f13d1001c3fdb9234e` |
| Vulkan 压力 `probe.log` | `0cd3edac20c056d1bf4724b28ff9d4d5598b131224b410a02aa1dbc6401ff662` |
| 缺失权重 `probe.log` | `4100ba3cc3c726e57c13e30905624923a8d0269bbf95dbbe3df94a119132fef8` |
| CPU 回归 `probe.log` | `81e86a305abface2869be5c07e59257c0b3159df2fde71ed0ff4d41c4702f458` |
| 配置更新 `after-update-probe.log` | `4c56eeef7fc3b196e8d072deb6af7cc00f37d5d83a445671116a6fa200b0d961` |
| `target/issue-13-confirm-final-checks.log` | `2e1ff8d27fb1674852a69fdae5d9ddb3edd47504aee15023db829a3ec3dfe33e` |
| `target/issue-13-confirm-final-assets.log` | `8c7104e71ddc21f082ed258f374086a0c2ad4a5c0d96163bca14ddc75f790d4f` |

本轮没有让物理显存耗尽，未验证驱动真正 OOM 时的全部错误种类。未执行 HTDemucs 多卡分片、长音频资源峰值、原生执行中中断或流式交付。没有改变公开处理器、自定义分配器、权重驻留策略或生产配置。

## Kernel M3 显存预测

本轮实现与验收探针为 `528910a65e73228774554cd3ad39274df429e5a1`，接续 `99ded4856b28493e5c5419048bd41b92a5772f79` 的 Windows 验收。 [#13 业主补充定案](https://github.com/CurioForges/domain-engines-native/issues/13#issuecomment-8302842683) · [Kernel v0.1.1 M3](https://github.com/CurioForges/Kernel/blob/e9847f068da75fed5a5fe009d73202c75ea8a3ad/docs/current/architecture/CONSTITUTION.md)

- 域启动时通过官方生成 Rust C ABI 分页调用 `StorageQuery`，从本域读取 `gpu-initial-load-v1` 中匹配当前部署的记录，恢复调度器的内存预测索引。记录使用 `StorageInsert` 的 `permanent: true` 和 `upsert: true`，归 `engines` 域所有。 [M3 桥接实现](../kernel-domain/src/gpu_load_storage.rs)
- 记录键按模型 ID、上游权重修订、量化、实际 GGUF 内容、实际音频后端和 ggml 核心/加速库、原生 load/session 配置，以及 WDDM 对应的物理 PCI、设备名称、后端驱动类型和专用显存容量区分。文件 SHA-256 在配置代际启动时计算一次，加载选项和指纹共用同一资产配置。记录仅保存需求观测及其键。
- 原生成功加载、WDDM 放行且差值可归因于该上下文时，新增或变化的数值才写入 M3。相同结果复用已读或已提交的记录。存储故障记录诊断并降级为实际加载确认。后续准入仍调取实时 WDDM，按原队列、标准槽、通用 80% 新增准入线和有效承诺处理，在运行任务自然增长时继续依据活跃设备事实调度。

### Windows 独立 Kernel 验收

Windows 11 26H2 x64 `26300.10251`、Core i5-13600K、双 RTX 2000 Ada、驱动 `621.47`、Rust `1.97.1`、WinFsp `2.2.26323`，官方 Kernel v0.1.1 及其生成绑定。使用固定 audio.cpp v0.9.9 CUDA 与 Vulkan 包、HTDemucs `955717e8` Q8_0、独立 `G:\Development` 工作区和正式双声道 C4 音频。主验收实例 `G:\Development\Engine13-M3-51db9d3b` 的验收进程通过公开 C ABI 跨域只读查询 `engines`，调度器通过本域作用域读写。每次成功调用均重新打开并核对四个正式 C4 轨道。

| 用例 | 实际结果 |
| --- | --- |
| 初次加载 | 公开接口读到零条记录。CUDA 在 PCI `0000:01:00.0` 交付四轨，预测为空，观测 `545,259,520` 字节。随后读到一条 `StorageInsert` 成功提交的正式记录，字节数与原生观测相同。 |
| 同配置重启 | 同一 Kernel 与数据库中，`control update engines --spec` 将域 PID 从 `281420` 更新为 `19948`。新进程第一条四轨调用从 M3 读回 `545,259,520` 字节，重新实际加载并通过 WDDM。 |
| 改变制品内容 | 同一卡、同一模型 ID，使用有效 GGUF 副本，末尾附加 32 个填充字节以改变制品指纹，保持实际权重张量。新 PID `206996` 首次调用预测为空。M3 有两条配置指纹不同的正式记录。 |
| 更换物理 GPU | 保持原权重和 CUDA 配置，新 PID `62504` 使用 PCI `0000:06:00.0`。预测为空，实际观测 `545,259,520` 字节。公开查询显示同一配置指纹在两张物理卡各有一条独立记录。 |
| 更换后端 | 保持原权重和 PCI `0000:06:00.0`，新 PID `207504` 切换到 Vulkan。预测为空，实际观测 `451,784,704` 字节，并形成第四条正式记录。 |
| 原生加载失败 | 部署切换到可读取但无有效 GGUF 头的负例，PID `96680`。原生 `audiocpp_model_load` 返回状态 `3`，业务返回 `execution_failed / asset_execution_failed`。公开查询得到的四条完整记录在失败前后相同。 |
| 资源释放 | 首个 CUDA 请求放行时该卡全卡专用占用 `830,603,264` 字节，终态采样为 `295,837,696` 字节。第二张卡的 CUDA 终态采样为 `274,866,176` 字节，切到 Vulkan 前降为 `183,877,632` 字节，Vulkan 终态为 `171,724,800` 字节。两个域卸载后实例域列表为空，`nvidia-smi` 显示两卡均为 9 MiB 和 0% 使用率。 |

根库格式、Clippy 和资产单元测试通过（4 项通过，真实 Windows 环境用例按既有配置默认忽略）。Kernel 域默认与 `audio-cpp` 配置的 Clippy、Release 全目标构建通过。调度单元用例覆盖模型 ID、PCI 和驱动类型变化时的预测隔离。

```powershell
$env:LIBCLANG_PATH = 'G:/Development/Kernel-010-Integration-20270101/integration-local/native-tools/clang/native'
$env:ATELIER_CLIENT = (Resolve-Path target/kernel-v0.1.1/atelier_client.dll).Path
$env:ATELIER_NATIVE_BUILD = (Resolve-Path target/native/accelerated).Path
cargo fmt --all -- --check
cargo fmt --manifest-path kernel-domain/Cargo.toml --package atelier-engines-domain -- --check
cargo clippy --locked --offline --all-targets -- -D warnings
cargo clippy --manifest-path kernel-domain/Cargo.toml --locked --offline --all-targets -- -D warnings
cargo clippy --manifest-path kernel-domain/Cargo.toml --locked --offline --all-targets --features audio-cpp -- -D warnings
cargo test --locked --offline --features audio-cpp
cargo build --manifest-path kernel-domain/Cargo.toml --locked --offline --release --features audio-cpp --all-targets
./target/issue-13-run-m3.ps1 -VulkanOnly
./target/issue-13-run-m3.ps1
```

两次调用本地脚本均执行提交中的 `windows_acceptance` 探针并输出 `M3_VERIFIED`。第一次单卡运行实例 `G:\Development\Engine13-M3-6849ae52`，在同卡另有负载时验证了 Vulkan 初次写入、重启复读、独立制品和失败不写。完整双卡运行的下列原始证据位于 `G:\Development\Engine13-M3-51db9d3b`，构建记录位于仓库 `target`。

| 文件 | SHA-256 |
| --- | --- |
| `first-records.json` | `ea6b7a3141ac3cac695c6f975518067f3e42453c5c8c36aee057ccc75632e998` |
| `same-config.json` | `680a020fbd99937b7a75f5f5eeadbdffa6bc4c96e39c282b4abf065f8efda6ce` |
| `other-artifact-records.json` | `a51b958c6ea3d62228f08067a089ef67be234529b29dc2c6cd9c23a0a78490f1` |
| `other-card-records.json` | `054bf541652eaa1f1e3f0a1f3fbf5101fc66324de1ecc89a2f5ee7630df9cc84` |
| `vulkan-records.json` | `fd5872e7b8c88ff8feeb9eb53ee5ac054a36a69c050bd3e61b5e2f6c8e10bdd1` |
| `native-failure.json` | `e18a2f3372719a0f391a61f52a0ca3cbba9700ccc14bd383abc96a82a287e8c0` |
| `before-failure.json` | `bafb1f27c49e5ec65eebd3f3ebd69b53667d00144dbfcc26c3171a11b4f7f467` |
| `after-failure.json` | `2bfdb69e778f4330fdc5e62e289ea388e8dabfa02bb67723aa4a918f3a455f1c` |
| `wddm.csv` | `e09d71551f0570afc61970dc03d7fdd85c470080c55a450cf60a9a7f6d733450` |
| `target/issue-13-m3-checks.log` | `13cfdc8acf556ee840052743aae541a137baa645cea776dcc3b6f03c532e7949` |

本轮复验域进程重启，未重启 Kernel 宿主。CPU、同卡并发、显存压力和排队取消沿用上一轮的实际验收证据。跨模型 ID 的键隔离由调度单元测试覆盖，真实模型调用使用本工单的 HTDemucs。公开入口、生产配置及发版流程均未变更。

## Dot 独立复审整改：原生加载后尚未反映到 WDDM 的显存

实现提交 `7df5f070cc54fb13cb37884e133e4b6f37401a37`，基线 `fe1a3a54a444ef85fbfee26dfb2968d0a0762a38`。对应 [#13 复审记录](https://github.com/CurioForges/domain-engines-native/issues/13#issuecomment-8303607638)。

原本只有单笔测得增长超过 Room 才检查 WDDM 计数滞后，本域两次串行准入仍可在陈旧样本下超出通用新增准入线。复审夹具模拟 1000 容量、原占 300、两笔实际增长 300/250，而全卡计数滞后为 350/400：原始实现第二笔放行，模拟实际 850 超出 800，测试执行失败（exit 101），不是实际物理 GPU 超配。原始失败夹具和日志保存在 `G:/Development/Engine13-Review-fe1a3a5`。初次尝试仅严格等待计数完整反映，CUDA 通过但 Vulkan 在刷新后仍只显示 88,756,224 B 全卡占用，原生进程观察却增长 451,784,704 B，正常任务被拒绝；该中间候选没有提交（`Engine13-Confirm-vulkan-parallel-adf2aad1`）。

最终仅在已有串行准入阶段，把本次原生加载量中尚未被全卡使用量差额覆盖的正差纳入现有 GPU lease 承诺，先完成原有一次资源刷新，再使用实际全卡占用 + 既有承诺 + 此次未反映差额判断是否放行。允许后才将该承诺登记到原 lease，释放上下文时随原承诺删除；被拒绝仍按原队列、取消和资源改善条件推进。WDDM 依旧是实际使用量权威；未反映部分不是另一份使用量，也不是运行时硬上限。由于全卡计数无法可靠归因到具体 lease，沿用既有保守约定，在上下文生命周期保留该差额，后来实际驻留可能造成暂时的保守重复预留；不将其解释为实际使用量，也不覆盖缓存初始模型需求或限制已运行任务增长。日志 committed_bytes 显示本次准入使用的现有与新增承诺合计。没有增加处理器、外部契约、后台任务、独立状态或持久化机制。仅证明可测本域增长的滞后边界，不声称任意外部进程并发变化、驱动统计失效、运行时增长均有硬上限。

### 本地验收（2027-01-02）

Windows x64 HUR，两张 RTX 2000 Ada，独立 Kernel v0.1.1、原钉定 audio.cpp CUDA/Vulkan 及 HTDemucs GGUF；未切换生产。

| 场景 | 实际证据 |
| --- | --- |
| 两笔串行滞后样本 | `serial_admission_reserves_unreflected_native_load` 通过；先登记未反映 250，再拒绝不符合剩余 200 的已知需求，未知需求第二次确认 850>800，不放行；lease 释放后承诺为空。 |
| CUDA 真四轨（e4aef7e2） | 单/双声道各四个正式 C4 对象，29 路由，首次及第二次观察 545,259,520 B，第二次预测命中，取消通过。 |
| Vulkan 真同卡并发（92baee39） | 两次均准入，首次观察 451,784,704 B，未反映承诺 376,156,160 B；第二笔同卡预测命中且保留该承诺，两次 C4 四轨完成。 |
| Vulkan 临界拒绝（e3da8c51） | 实际全卡空余 3,491,209,216 B，增加未反映承诺 376,156,160 B 后超过新增准入线，拒绝加载、返回队列且取消成功。 |
| CUDA 临界拒绝（9a8ae7c1） | 实际空余 2,941,083,648 B，已超 80% 新增准入线，拒绝加载、返回队列且取消成功。 |
| M3 复验（236636ed） | `M3_VERIFIED`，四个独立正式记录；同配置域重启预测 545,259,520 B，变更制品/卡/后端均隔离，原生失败前后四条记录逐字段相等。 |
| 资源释放 | 四个隔离实例卸载结果均为空域列表，测试退出双 GPU 回到 9 MiB/0%（nvidia-smi 显示值）。 |
| 既有资产调度回归 | `windows_asset_contract` 1/1 passed（6.89s），双卡、队列优先级、会话和 Qwen 原生接续。 |
| 构建/静态检查 | Rust fmt、默认实际资产 release 构建、audio-cpp 库及 Kernel 域 Clippy -D warnings、audio-cpp 普通测试 5 passed 0 failed 5 ignored（独立原生专项上表已执行）、Kernel 域 release --all-targets 成功。 |

实际命令（在原工作区，沿用报告前述本地 pinned fixtures 和环境变量）：

```powershell
cargo fmt --all -- --check
cargo clippy --locked --offline --all-targets --features audio-cpp -- -D warnings
cargo clippy --manifest-path kernel-domain/Cargo.toml --locked --offline --all-targets --features audio-cpp -- -D warnings
cargo test --locked --offline --features audio-cpp
cargo build --manifest-path kernel-domain/Cargo.toml --locked --offline --release --features audio-cpp --all-targets
./target/issue-13-run-confirmation.ps1 -Device cuda -Probe normal
./target/issue-13-run-confirmation.ps1 -Device vulkan -Probe parallel
./target/issue-13-run-confirmation.ps1 -Device vulkan -Probe pressure
./target/issue-13-run-confirmation.ps1 -Device cuda -Probe pressure
./target/issue-13-run-m3.ps1
$env:ATELIER_TEST_GPU='1'
$env:ATELIER_TEST_QWEN='1'
cargo test --release --locked --offline --test windows_assets -- --ignored --nocapture
```

本轮未重复运行独立底层依赖算法验收、Kernel 宿主重启、其它模型资产、多平台适配；既有验收与边界保持。仓库没有 GitHub Actions 工作流（0 个），本轮不声称 CI 已运行。

| 原始证据路径 | SHA-256 |
| --- | --- |
| `G:/Atelier/domain-engines-native-rust/target/issue-13-dot-lag-checks.log` | `321258a0630d84d8b7827287bf0b95e55f046120e32d91df441c8e342bf512df` |
| `G:/Atelier/domain-engines-native-rust/target/issue-13-dot-lag-native-v2.log` | `a90cf1451fad74765766c115973cea230ae5330d25b6733ce9557926572c3379` |
| `G:/Atelier/domain-engines-native-rust/target/issue-13-dot-lag-assets.log` | `feb80fb63a7c9bda864378b7422bbcfc87c19c5f1c716a8dbc3243eedea48d65` |
| `G:/Development/Engine13-Confirm-cuda-normal-e4aef7e2/probe.log` | `6e36d4748c9655a0b7a8b87b6cf73650535094884da77f9263f06c4624c2e9b9` |
| `G:/Development/Engine13-Confirm-vulkan-parallel-92baee39/probe.log` | `1058ac9caba9e39f04efa8e8e18d143c3e113662a1bd4461307927d47c2da3f0` |
| `G:/Development/Engine13-Confirm-vulkan-pressure-e3da8c51/probe.log` | `575f33804571011912557ac0211768e15822b8f8a68afac861af6a0604383052` |
| `G:/Development/Engine13-Confirm-cuda-pressure-9a8ae7c1/probe.log` | `e4bec9c46c3667e3e27be75882ff78a804e9fcbb41db55a2dff56d0903d7ce48` |
| `G:/Development/Engine13-M3-236636ed/first-records.json` | `f40585a08e36084ae9e69ca2ae831046f34c866ba428161cae812fd8319a609a` |
| `G:/Development/Engine13-M3-236636ed/same-config.json` | `b84d80777984ca4fea78a80d4318637ec80a2db42667f6ebedc271608e525be2` |
| `G:/Development/Engine13-M3-236636ed/other-artifact-records.json` | `924c265352213bfbb7785dba8333cd83498267e356ce369ef55e15d2af27d02e` |
| `G:/Development/Engine13-M3-236636ed/other-card-records.json` | `e43be855c829128b1f150066ccae728726f226a612f09905b17c80807c58cd29` |
| `G:/Development/Engine13-M3-236636ed/vulkan-records.json` | `4ce475c8b53cdb30a4ab7f4aeac970c81c453348d20b4dac3c4aac4f8c8b8cd9` |
| `G:/Development/Engine13-M3-236636ed/native-failure.json` | `672a8ad6ea08badd3c110ee4af49279f023816598c9e4534f7a569355f110258` |
| `G:/Development/Engine13-M3-236636ed/before-failure.json` | `024bbe24d4d6757489fe2e7f660dcec6e5947a911f72c531e8695fdb9fc6b146` |
| `G:/Development/Engine13-M3-236636ed/after-failure.json` | `d3612551f584717a7820b2f4bee176da424af54b224b13db452b9aac275cfa04` |
| `G:/Development/Engine13-M3-236636ed/wddm.csv` | `1eb4e450650b4418d25f983e21abc7870dd604fba61896ec491c92325f63bc9d` |
