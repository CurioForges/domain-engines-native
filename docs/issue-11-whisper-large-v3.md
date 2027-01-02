# #11 Whisper Large-v3 多语言转录资产

实现提交为 `8c163b672e25b12455596c9ce8a16bddea5470b2`，基线为 `bff524bc8252c7523d13721910e03951d53b08cc`，交付分支为 `feat/issue-11-whisper-large-v3`。 [工单 #11](https://github.com/CurioForges/domain-engines-native/issues/11) · [草稿 PR #16](https://github.com/CurioForges/domain-engines-native/pull/16)

## 资产与部署

`whisper/large-v3-q5_0` 对应 OpenAI Whisper Large-v3 的 GGML Q5_0 权重，由固定的 whisper.cpp `v1.9.6`（`96ec4d9823e9d0211944172da35f9f29134af990`）通过现有 C ABI 加载。本地核对 `ggml-large-v3-q5_0.bin` 的大小为 1,081,140,203 字节，SHA-256 为 `d75795ecff3f83b5faa89d1900604ad8c780abd5739fae406de19f23ecd98ad1`。 [上游权重及摘要](https://huggingface.co/ggerganov/whisper.cpp/blob/main/ggml-large-v3-q5_0.bin) · [固定后端](https://github.com/ggml-org/whisper.cpp/tree/v1.9.6)

- 现有 `WhisperAudio` 负责 C4 相对路径读取、PCM16 转换、原生调用和片段映射。Large-v3 配置原生语言自动识别后继续转录，输出保持源语言。资产使用贪心解码，关闭温度回退，会话接续不在能力目录中。`whisper/tiny-en-q5` 沿用原来的 CPU 和英语配置。
- 资产为主机或单张 CUDA 卡声明 3 GiB 可用容量需求，覆盖权重、解码状态和计算缓冲。CUDA 由既有调度从真实可用卡选择，启用原生 Flash Attention。设备和权重路径仅出现在部署配置中。标准资源调度、取消语义、C4 对象和公开 schema 与 #5 一致。
- 调用 `engines.audio-ordinary-single` 或 `engines.audio-ordinary-stream`，消息类型为 `Infer`，用 `params.model` 选择资产。`data.intent` 为 `understand`，`data.input` 提供正式音频对象和业务提示词。输入为 16 kHz 单声道 PCM16 WAV。单次交付文本及真实毫秒时间轴，流式通过实际 `transcript_segment` 回调交付并在终态返回计数。 [公开契约](issue-5-contract-review.md)

在 [#5 独立实例说明](issue-5-kernel-processors.md) 的部署 JSON 中加入 `whisper_large_v3_q5_0`。`cuda` 缺省为 `false`，使用 CPU。两种已验证模式均可与 tiny.en 同时列出。

```json
{
  "whisper_tiny_en": "G:/fixtures/ggml-tiny.en-q5_1.bin",
  "whisper_large_v3_q5_0": {
    "bin": "G:/fixtures/ggml-large-v3-q5_0.bin",
    "cuda": true
  }
}
```

## Windows 复验命令

Windows 11 26H2 x64（26300.10251），Core i5-13600K，Rust/Cargo 1.97.1、libclang 18.1.1、CUDA 13.2。双 RTX 2000 Ada（`0000:01:00.0`、`0000:06:00.0`，各 16,380 MiB），驱动 621.47。独立实例使用官方 Windows Kernel v0.1.1（`e9847f068da75fed5a5fe009d73202c75ea8a3ad`）和其生成的 Rust C ABI 绑定。 [官方 Kernel 制品](https://github.com/CurioForges/Kernel/releases/tag/v0.1.1)

按 [README](../README.md) 准备原生构建和 tiny.en 权重，再用 #5 的固定目录准备官方 Kernel 归档。普通话录音选 FLEURS `cmn_hans_cn/test` 的 `10852536777113131618.wav`，原始时长 8.22 秒，为真实人声。仅在准备 fixture 时把其 32 位浮点 WAV 转为 PCM16。英语使用上游 `jfk.wav`，时长 11.00 秒。主动停止用同一英语录音重复得到 132 秒的测试输入。 [FLEURS 数据集（CC BY 4.0）](https://huggingface.co/datasets/google/fleurs) · [whisper.cpp 英语录音](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/samples/jfk.wav)

```powershell
curl.exe -fsSL https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-q5_0.bin -o target/fixtures/ggml-large-v3-q5_0.bin
Get-FileHash target/fixtures/ggml-large-v3-q5_0.bin -Algorithm SHA256
curl.exe -fsSL https://huggingface.co/datasets/google/fleurs/resolve/main/data/cmn_hans_cn/audio/test.tar.gz -o target/fixtures/fleurs-zh-test.tar.gz
tar.exe -xf target/fixtures/fleurs-zh-test.tar.gz -C target/fixtures --strip-components 1 test/10852536777113131618.wav
ffmpeg -i target/fixtures/10852536777113131618.wav -ac 1 -ar 16000 -c:a pcm_s16le target/fixtures/issue-11-mandarin-pcm16.wav
ffmpeg -stream_loop 11 -i target/upstream/whisper/samples/jfk.wav -ac 1 -ar 16000 -c:a pcm_s16le target/fixtures/issue-11-stop-pcm16.wav
$env:ATELIER_CLIENT = (Resolve-Path target/kernel-v0.1.1/atelier_client.dll).Path
$env:ATELIER_NATIVE_BUILD = (Resolve-Path target/native/accelerated).Path
cargo build --manifest-path kernel-domain/Cargo.toml --locked --offline --release --all-targets
```

在 `G:\Development` 下展开官方运行包并运行 `atelier-kernel.exe --init`。独立实例指定自己的 `--db`、`--root` 和 `--control-pipe`。按 #5 命令装配 `engines` 和 `issue5_probe`，让两个可执行文件都能找到同版本的 `atelier_client.dll`。待两域为 `active` 后执行下列调用。然后对独立 `engines` 用 `control update --spec` 切换为 `cuda=false` 的部署配置，再执行同样的验证。

```powershell
& $kernel control handlers --pipe $pipe --scope business --domain engines --view full --json
$request = @{
    message_type = 'Verify'
    data = @{
        waveform = (Resolve-Path target/upstream/whisper/samples/jfk.wav).Path
        mandarin_waveform = (Resolve-Path target/fixtures/issue-11-mandarin-pcm16.wav).Path
        stop_waveform = (Resolve-Path target/fixtures/issue-11-stop-pcm16.wav).Path
    }
} | ConvertTo-Json -Depth 5 -Compress
& $kernel call issue5_probe.verify $request --envelope --db $db
```

GPU 采样使用 `nvidia-smi --query-gpu=timestamp,pci.bus_id,memory.used,utilization.gpu --format=csv,noheader,nounits -lms 100`。探针直接返回每次正式请求的耗时，功能断言依据回执、内容、时间轴和实际生命周期。取消探针以无进展超时等待原生调用进入运行及到达停止边界。单次和流式推理请求不设耗时通过门槛。

## 本机验收证据

隔离目录为 `G:\Development\Engine11-Whisper-Large-v3-0bccc5ce`。WinFsp 2.2 的挂载、写入、读取、删除检查通过。官方 v0.1.1 进程通过控制通道启动两个域，`QueryHandlers` 返回 29 项。新资产只出现在普通音频单次和流式路由，其中 tiny.en 仍可发现。CPU 与 CUDA 档位切换使用此实例的 `control update`。

- 原生加载确认了 `type = 5 (large v3)`、`ftype = 8`、128 个 Mel 通道和 100 个语言标识。实际音频自动识别日志包含 `zh` 和 `en`。三段验收音频都由调用方提交为正式 `audio/wav` 对象，`engines` 通过 `objects/issue5_probe/…` 相对路径读取。普通话转换后 SHA-256 为 `e63ca5b0fc43afc3c22a41d46e0b4b8336dc1d15058384ff89839b8d17d83406`。
- 探针验证单次文本和时间轴，与流式逐段内容一致。流终态只返回片段和文本增量计数。尝试开启语音会话得到 `execution_failed` / `capability_unsupported`。普通成功消息的原生进度通过 `SubscribeLogs` 收到，`QueryLogs` 保留带因果标识的 `completed` 进度终态。
- 已运行取消探针实际收到活动进度再发 `atelier_cancel`。排队取消入口对此已经进入执行的消息返回 `false`。消费者收到 `invocation_abandoned`，权威回执为 `execution_failed` / `invocation_cancelled`，Logger 以开始时的进度键播报 `cancelled`，原生模型随后可以重新加载并完成英语转录。
- 早期探针在短录音首片段交付时请求取消，此时原生推理已经结束。改用长录音的运行进度后，真实取消得到证实。内核取消后撤销因果权限，测试按已收到的进度键匹配实时停止终态。CPU 首轮复验的原生编码停止边界约 15 秒，超过了原探针 12 秒等待，现按真实停止事件判定并记录耗时。
- Release 构建通过。`cargo fmt`、两个清单的 `cargo clippy --locked --offline --all-targets -- -D warnings`、根清单 `cargo test --locked --offline` 和 `git diff --check` 通过。显式运行 `ATELIER_TEST_QWEN=1` 下的 `cargo test --release --locked --offline --test windows_assets -- --ignored --nocapture`，CPU 回归 1/1（4.05 秒），Accelerated 构建下再设 `ATELIER_TEST_GPU=1` 的 CUDA 回归 1/1（5.50 秒）。原始回归日志位于 `target/issue-11-regression-cpu.log` 和 `target/issue-11-regression-cuda.log`。

两轮正式 `Verify` 回执均为 `completed`。普通话实际转录包含“带来新的创新流程”，片段时间轴为 0–7,300 ms。英语实际转录包含 “ask not what your country can do for you”，片段时间轴为 0–11,000 ms。每种语言在各档位的单次与流式均得到同一文本和片段。

| 模式 | 普通话单次 / 流式 | 英语单次 / 流式 | 发取消至原生停止进度 |
| --- | ---: | ---: | ---: |
| CUDA | 2,327 / 1,954 ms | 1,671 / 1,698 ms | 141 ms |
| CPU | 34,852 / 34,571 ms | 32,966 / 32,831 ms | 15,249 ms |

- CUDA 原生日志确认权重和计算状态跟随 `CUDA0`，该卡的模型缓冲为 1,080.58 MB。`nvidia-smi` 测得 CUDA0 从 9 MiB 到 1,669 MiB 峰值，普通请求终结后回落到 97 MiB。第二张卡峰值为 85 MiB。两测试域卸载并关停独立实例后，两卡均回到 9 MiB。
- CPU 原生日志确认 `use gpu = 0`、权重在 CPU，共 1,080.47 MB。45 次进程采样中私有内存峰值为 2,919,104,512 字节，工作集峰值为 2,140,688,384 字节。正常终结后同一进程的私有内存为 643,350,528 字节，工作集为 394,649,600 字节。取消原生状态释放后，同一代际再次装载并成功交付英语单次及流式。以上均为本机观测值。

| 独立实例证据文件 | SHA-256 |
| --- | --- |
| `cuda-probe.log` | `fe8f771717ef52b2440b1121a9ff4847f98c2266f39693cab8133befcdd96d2e` |
| `cpu-probe.log` | `c8f3fab7b2e12df0617eb01c54320ce67a434146a18a0001bd0ddade35eef25c` |
| `handlers-active.json` | `8a2d87ae7c84769b571c5b07ff1260c6a5b0135b2b0ad75805ea4a5e87288ab2` |
| `cuda-gpu.csv` | `1da766fdf7c62064aeaac97714446d07347757efed0081231a47b18df4298987` |
| `cpu-process-memory-final.csv` | `36fdf321b06fbecbb67ce86cc495fb3f7ca53da5b2a684a632346b9e37877520` |

`kernel.stdout.log` 保留模型型号、设备、语言识别和原生执行输出。`cpu-idle-after.json`、`domains-after-detach.json` 和 `gpu-after-detach.csv` 保留资源释放及实例清理证据。全部测试使用独立实例，两个域均已卸载。

本轮验收覆盖 Windows x64 上官方 Q5_0 权重、同一加速构建中的 CPU 执行与单卡 CUDA 执行。其余语言、其它权重与量化、CPU 专用构建下的 Large-v3、CUDA1 装载及其它平台未执行。Whisper 原生适配无多卡分片或模型装载阶段原生停止，业务会话和音频生成未声明为此资产能力。成熟依赖的算法和性能未重复验收。
