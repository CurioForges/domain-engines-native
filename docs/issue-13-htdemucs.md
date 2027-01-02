# #13 HTDemucs 四轨分离资产

实现及验收探针提交 `919f0f63dd419c09ca029b2f9e7197d0fe35ee85`，主干基线 `e4f0794eddbf5c19f326b102ce6e67c3e9bc0f11`，交付分支 `feat/issue-13-htdemucs`。 [工单 #13](https://github.com/CurioForges/domain-engines-native/issues/13) · [草稿 PR #29](https://github.com/CurioForges/domain-engines-native/pull/29)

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
