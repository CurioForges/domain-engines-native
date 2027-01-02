# #12 audio.cpp 原生后端

基线 `46399b9a6b6f362bf70cb320582d598e1f6cdff7`，实测实现提交 `37bcaf86478c932b6d89b929c644a802b684856c`。交付分支 `feat/issue-12-audio-cpp`。[工单 #12](https://github.com/CurioForges/domain-engines-native/issues/12) · [草稿 PR #17](https://github.com/CurioForges/domain-engines-native/pull/17)

## 固定依赖和候选资产

audio.cpp 固定在稳定版 `v0.9.9`，源码提交 `488cdc6f4b2e16ce01f000c5d93e717e70c0ff76`。Windows 验收使用官方 `audio-v0.9.9-lib-windows-x64-cpu-portable.zip`。发行包头文件与该提交的 `include/audiocpp.h` 逐字节一致，实际 DLL 报告版本 `0.9.9` 和 ABI `0.7.0`（`0x000700`）。运行库许可为 Apache-2.0，版权归 ShugoAI LLC。 [官方发行包](https://github.com/0xShug0/audio.cpp/releases/tag/v0.9.9) · [固定源码许可证](https://github.com/0xShug0/audio.cpp/blob/488cdc6f4b2e16ce01f000c5d93e717e70c0ff76/LICENSE)

在该版本的原生运行时查到了下列模型族，也核对了相同提交下的模型清单。下表是上游证据。相关权重装载、模型 I/O 和资源配置由各资产工单验收。 [固定版本模型许可表](https://github.com/0xShug0/audio.cpp/blob/488cdc6f4b2e16ce01f000c5d93e717e70c0ff76/docs/model_licenses.md)

| 工单 | 原生模型事实 | 权重许可 |
| --- | --- | --- |
| #13 HTDemucs | `htdemucs`，离线 `sep`，清单列出 Q8_0 和 F16 GGUF。 [上游模型清单](https://github.com/0xShug0/audio.cpp/blob/488cdc6f4b2e16ce01f000c5d93e717e70c0ff76/model_specs/htdemucs.json) | MIT。 [Demucs 许可证](https://github.com/facebookresearch/demucs/blob/main/LICENSE) |
| #14 MossFormer2 SS 16K | `mossformer2` 的 SS 16K F32/F16 GGUF 用于离线 `sep`，与同族的 48 kHz 增强、超分辨率权重分开。 [上游模型清单](https://github.com/0xShug0/audio.cpp/blob/488cdc6f4b2e16ce01f000c5d93e717e70c0ff76/model_specs/mossformer2.json) | Apache-2.0。 [原始 SS 16K 权重](https://huggingface.co/alibabasglab/MossFormer2_SS_16K) |
| #15 IndexTTS2.5 | `index_tts2` 家族包含配置 `2.5` 和对应 Q8_0/F16 GGUF。家族清单列出离线和流式，具体权重、选项和事件由 #15 实测。 [上游模型清单](https://github.com/0xShug0/audio.cpp/blob/488cdc6f4b2e16ce01f000c5d93e717e70c0ff76/model_specs/index_tts2.json) | bilibili Model Use License 附使用条件。 [2.5 权重许可证](https://huggingface.co/IndexTeam/IndexTTS-2.5/blob/main/LICENSE) |

实测使用 audio.cpp 随源码提供的 Silero VAD v6.2 MIT 权重，以及本仓库既有 whisper.cpp 验收所用的 11 秒 `jfk.wav`。两者都从固定版本读取。 [Silero 权重来源](https://github.com/0xShug0/audio.cpp/blob/488cdc6f4b2e16ce01f000c5d93e717e70c0ff76/docs/model_licenses.md#families) · [语音样本](https://github.com/ggml-org/whisper.cpp/blob/96ec4d9823e9d0211944172da35f9f29134af990/samples/jfk.wav)

## 对内接口

- `audio-cpp` Cargo 特性用 `bindgen` 读取发行包的官方 C 头文件，通过 `libloading` 装载 `audiocpp.dll`。Rust 直接调用 C ABI，无额外 C/C++ 桥接。`AudioCpp::open` 接收官方包的 `libs` 目录，调用方通过既有 `Registry::register` 注册。该仓库的默认构建和默认后端注册不依赖 audio.cpp。
- `Backend::load` 接受原生模型文件或包目录以及原生装载配置。`Loaded::facts` 读取已载入模型的任务、执行模式、语言、时间戳、参考音频、风格及选项元数据。模型家族、任务和能力由上游提供。运行时未报告模型常驻字节的字段保留为空。
- 设备和可用容量来自同一发行包的 GGML 注册表，复用模块一的 GGML 枚举。`Prepare` 把当前注册表内的设备 ID 映射为原生注册表名称和内部序号，用于创建单个主要设备的 session。主设备通过 `audiocpp_session_backend` 读取。辅助阶段是否在 CPU 执行由具体模型决定。原生 `run` 或 `stream_start` 会按输入形状进一步准备和分配资源，`Prepare` 只表示 session 已创建。后续资产依据具体模型的需求配置资源计划。 [原生设备选择](https://github.com/0xShug0/audio.cpp/blob/488cdc6f4b2e16ce01f000c5d93e717e70c0ff76/src/framework/core/backend.cpp) · [原生装载和执行实现](https://github.com/0xShug0/audio.cpp/blob/488cdc6f4b2e16ce01f000c5d93e717e70c0ff76/src/capi/audiocpp.cpp)
- `Execution` 提供同步结果，以及调用方驱动的 `Start`、`Push`、`NextEvent`、`Finish` 和 `Reset`。增量通过原生事件取得。`Reset` 在原生调用之间清除流状态。固定版本的 C ABI 无原生数值进度、装载停止或正在执行调用的取消入口，适配层声明 `Unsupported`。原生错误保留操作名、状态码和线程内错误文本。
- 注册表、模型、session、request、result 和 event 使用 Rust 所有权管理，原生句柄保持线程归属。session 通过原生引用持有模型和注册表，结果拥有自身数据。PCM 和产物缓冲区按原生句柄借用。DLL 在进程期保留，同一进程使用一套官方 audio.cpp DLL。 [官方 C ABI 契约](https://github.com/0xShug0/audio.cpp/blob/488cdc6f4b2e16ce01f000c5d93e717e70c0ff76/docs/c_api.md) · [官方 C 头文件](https://github.com/0xShug0/audio.cpp/blob/488cdc6f4b2e16ce01f000c5d93e717e70c0ff76/include/audiocpp.h)

本次交付位于模块一。三项候选资产的注册、模型业务输入输出、调度和公开 Kernel 入口沿用原模块责任分工。

## Windows 复验

实测主机为 Windows 11 26H2 x64（`26300.10251`），Intel Core i5-13600K，Rust/Cargo `1.97.1`（`x86_64-pc-windows-msvc`），生成 C 绑定使用 libclang `18.1.1`。原生插件装载日志为 `ggml-cpu-alderlake.dll`。这次测试直接运行模块一的真实 Rust 入口，未启动 Kernel。

先按仓库 [Windows x86_64 构建说明](../README.md#windows-x86_64-构建) 准备现有三个后端及其测试 fixture，并设置 `LIBCLANG_PATH`。首次取得 audio.cpp 的命令如下，已有固定产物时可直接使用。

```powershell
git clone --depth 1 --branch v0.9.9 https://github.com/0xShug0/audio.cpp.git target/upstream/audio.cpp
git -C target/upstream/audio.cpp rev-parse HEAD
gh release download v0.9.9 --repo 0xShug0/audio.cpp --pattern audio-v0.9.9-lib-windows-x64-cpu-portable.zip --dir target
Expand-Archive target/audio-v0.9.9-lib-windows-x64-cpu-portable.zip target/audio-cpp-v0.9.9 -Force
git diff --no-index -- target/upstream/audio.cpp/include/audiocpp.h target/audio-cpp-v0.9.9/include/audiocpp.h
Get-FileHash -Algorithm SHA256 -LiteralPath target/audio-v0.9.9-lib-windows-x64-cpu-portable.zip
```

| 实测文件 | SHA-256 |
| --- | --- |
| `audio-v0.9.9-lib-windows-x64-cpu-portable.zip` | `c840d7ec02983597be12f9362af2d3552f7353795788d3b5504f2059496e7fe8` |
| `audiocpp.dll` | `607b01a9236e64ea0e4b7d25defe8dd1a8390d75674e64c2a607efaf39cd507c` |
| `audiocpp.h` | `31024afc3bceb36bcbf5cdd9c5569c43a6bb51019028ed3298a66f0db96ae442` |
| `silero_vad_16k.safetensors` | `d7fb67a5b4de0414a0178270ee81439b9e3067c883c304aa758c247d50ffd79d` |
| `jfk.wav` | `59dfb9a4acb36fe2a2affc14bacbee2920ff435cb13cc314a08c13f66ba7860e` |

实际执行并通过的命令如下。`cargo test` 默认构建检查成功，两个既有硬件集成测试按既有配置跳过，其中模块一的测试随后显式运行。

```powershell
cargo fmt --all -- --check
cargo clippy --locked --offline --all-targets --features audio-cpp -- -D warnings
cargo test --locked --offline
cargo test --release --locked --offline --features audio-cpp --test windows_audio_cpp -- --ignored --nocapture
cargo test --release --locked --offline --test windows_native -- --ignored --nocapture
```

## 结果和原始证据

- `windows_audio_cpp_contract` 通过，实际调用模块一的 `Registry`、`Backend`、`Loaded` 和 `Execution`。同一进程可注册既有三个后端及 audio.cpp。读到原生 CPU 内存和 session 放置 `cpu:0`。缺失路径返回 `audiocpp_model_load` 状态 3，非法阈值选项返回 `audiocpp_session_create` 状态 1。传入不支持的停止控制得到 `Unsupported`。
- 原生离线调用返回 4 个语音区段。流式先推送一帧并重置，再按原生策略每次推送 512 帧。样本末尾 384 帧不足一块，本次流式验收使用前 175,616 帧。完成前收到 343 个原生事件，其中有 9 个活动条目，`Finish` 交付区段结果。
- 先释放 Rust 模型和注册表，再通过原生持有的 session 完成调用。释放离线 session 后仍可读取已交付结果。之后释放 request、event、result 和 session，重新创建注册表并装载、释放模型。此项验证句柄所有权和重载，不测量系统内存泄漏。
- `windows_native_contract` 的 CPU Release 测试通过，覆盖现有 llama.cpp、whisper.cpp 和 IREE 模块一入口。记录中的耗时仅供观察，测试不以时长判定成功。

原始 audio.cpp 输出摘录如下。完整本地日志为 `target/issue-12-audio-cpp-windows.log`，SHA-256 `5f0d9347898410565a51356fc0f6703fc5734947548853508229530c1decca38`。既有后端回归日志为 `target/issue-12-windows-native-regression.log`，SHA-256 `d66601e25ca261b2e6af497cef2d04c08dafd1fb3c4efaaa609a85b7a4840a40`。

```text
audio.cpp build 0.9.9, ABI 0x000700, 176000 speech samples
native registry has 185 families, including htdemucs, mossformer2, index_tts2 and silero_vad
native CPU device Device { id: DeviceId("0"), native_id: "CPU", driver: "CPU", name: "13th Gen Intel(R) Core(TM) i5-13600K", kind: Cpu, selection: Host, physical_id: None, total_bytes: Some(68423176192), available_bytes: Some(25134190592) }
native model loaded in 1.166ms
native session placement SessionBackend { backend: "cpu", device: 0, device_name: "CPU", device_description: "13th Gen Intel(R) Core(TM) i5-13600K" }
native offline VAD finished in 26.657ms
native offline segments [Segment { start_sample: 5152, end_sample: 36320, confidence: 1.0, text: "" }, Segment { start_sample: 52256, end_sample: 71136, confidence: 1.0, text: "" }, Segment { start_sample: 86048, end_sample: 122848, confidence: 1.0, text: "" }, Segment { start_sample: 130592, end_sample: 169952, confidence: 1.0, text: "" }]
native stream policy StreamPolicy { input_kind: 1, output_kind: 0, preferred_chunk_samples: 512, preferred_chunk_seconds: 0.0 }
native streaming VAD finished in 24.516ms, 343 events and 9 activity items, [Segment { start_sample: 5152, end_sample: 36320, confidence: 0.5, text: "" }, Segment { start_sample: 52256, end_sample: 71136, confidence: 0.5, text: "" }, Segment { start_sample: 86048, end_sample: 122848, confidence: 0.5, text: "" }, Segment { start_sample: 130592, end_sample: 169952, confidence: 0.5, text: "" }]
released native request, result, event, model and session handles; package reloaded and released
test windows_audio_cpp_contract ... ok
```

## 未执行项

本次只运行 audio.cpp 官方 CPU portable 包。CUDA、Vulkan 及其他 GGML 插件的实际执行和多设备定位未验证。未加载 #13–15 的权重，也未验证语音合成、分离输出、原生文本、具名 PCM 和自定义产物的实际模型结果。当前适配入口提供调用方驱动的事件，原生同步推送回调和批量接口尚未暴露。既有资产集成套件和 Kernel 验收未在本工单执行。底层算法精度和性能不属于本次测试。

## 2027-01-02 补充：HUR 真机 GPU 适配验收

独立复审在原提交 `c855719` 基础上增加纯测试 `tests/windows_audio_cpp_gpu.rs`；未改生产实现及公开处理器。Windows x64、NVIDIA 驱动 621.47（CUDA UMD 13.5）、两张 RTX 2000 Ada 16 GiB 及 Intel UHD 770。使用相同 v0.9.9 官方 C 头文件和真实 Silero VAD 样本，每种原生 DLL 包在独立测试进程中加载。分别对该包实际枚举出的每个 GPU 逐卡选择、验证原生 session 返回的设备名与请求选择器一致、完成真实推理及结果校验、释放句柄，并观察原生设备可用内存。

```powershell
gh release download v0.9.9 --repo 0xShug0/audio.cpp --pattern audio-v0.9.9-lib-windows-x64-vulkan-portable.zip --dir target
gh release download v0.9.9 --repo 0xShug0/audio.cpp --pattern audio-v0.9.9-lib-windows-x64-cuda13.3.zip --pattern audio-v0.9.9-cudart-windows-x64-cuda13.3.zip --dir target
Expand-Archive target/audio-v0.9.9-lib-windows-x64-vulkan-portable.zip target/audio-cpp-v0.9.9-vulkan
Expand-Archive target/audio-v0.9.9-lib-windows-x64-cuda13.3.zip target/audio-cpp-v0.9.9-cuda13.3
Expand-Archive target/audio-v0.9.9-cudart-windows-x64-cuda13.3.zip target/audio-cpp-v0.9.9-cudart13.3
Get-ChildItem target/audio-cpp-v0.9.9-cudart13.3 -File -Filter '*.dll' | ForEach-Object { Copy-Item -LiteralPath $_.FullName -Destination target/audio-cpp-v0.9.9-cuda13.3/libs }
# LIBCLANG_PATH 按原构建环境设置，分别启动独立测试进程。
$env:ATELIER_AUDIO_CPP_GPU_LIBS=(Resolve-Path target/audio-cpp-v0.9.9-vulkan/libs).Path
cargo test --release --locked --offline --features audio-cpp --test windows_audio_cpp_gpu -- --ignored --nocapture
$env:ATELIER_AUDIO_CPP_GPU_LIBS=(Resolve-Path target/audio-cpp-v0.9.9-cuda13.3/libs).Path
cargo test --release --locked --offline --features audio-cpp --test windows_audio_cpp_gpu -- --ignored --nocapture
cargo fmt --all -- --check
cargo clippy --locked --offline --all-targets --features audio-cpp -- -D warnings
```

| 原生包 | 实际设备 | prepare | run | 实际结果 |
| --- | --- | ---: | ---: | --- |
| Vulkan portable | Vulkan0 Intel UHD 770 | 19.32ms | 654.52ms | 4 段，释放 |
| Vulkan portable | Vulkan1 RTX，PCI 06:00.0 | 44.53ms | 185.46ms | 4 段，释放 |
| Vulkan portable | Vulkan2 RTX，PCI 01:00.0 | 38.16ms | 139.84ms | 4 段，释放 |
| CUDA 13.3 | CUDA0 RTX，PCI 01:00.0 | 2.14ms | 179.43ms | 4 段，释放 |
| CUDA 13.3 | CUDA1 RTX，PCI 06:00.0 | 2.61ms | 57.74ms | 4 段，释放 |

两种包各 1/1 通过；CUDA 日志有真实 graph warmup，进程退出前后两张卡通过 nvidia-smi 均为 9 MiB 已用；原生可用字节在 run 后从 16014901248 降至 15968763904，释放句柄后回升到 15979249664（两卡相同观测，驱动上下文仍在的进程内不要求回到基线）。运行耗时包含原生冷启动/图构建影响，非性能阈值。GPU 真实设备选择与执行通过；未重复上游算法正确性测试，未接入 #13–15，未做 GPU 流式/并发抢占的重复专项验收，本工单只验证适配层。

**资源事实发现，尚未修复：** 两张 16 GiB RTX 的 CUDA 原生 total=17175150592 bytes（16379 MiB，与 nvidia-smi 的 16380 MiB 一致到 MiB 级），free=16014901248 bytes；同卡 Vulkan 原生 total=33154924544、free=32346144768 bytes，约 31 GiB 预算而非物理显存；核显还报告 free > total 且没有 PCI physical_id。固定上游 `external/ggml/src/ggml-vulkan/ggml-vulkan.cpp:16031–16056` 汇总符合条件的内存堆及 memory-budget，而 CUDA 的 `ggml-cuda.cu:5749–5752` 直接调用 cudaMemGetInfo。现有资产调度器 `src/assets/scheduler.rs:640–658` 以 total/free 计算物理显存 80% 限额，故不能直接把 Windows Vulkan 的上述预算作为该限额权威事实。本轮只记录，未改变调度器或后端实现；建议当前 NVIDIA 生产选用已验证 CUDA 包，Vulkan 的可调度资源事实需要单独明确，不以预算冒充专用显存。

原始制品/日志 SHA-256：

- Vulkan zip: dc7f26aae76fb0bb75e70c136e607ad21b472e71d5abb80aa5266b2ce05d8935
- CUDA 13.3 lib zip: 6634a1fb4e8307b5875fa385bb0213dd8b7fa46dc2ce46adda5d16d580bd678d
- CUDA 13.3 runtime zip: a93baa4b3807e32eac5aa7024fbaff2a7a4091d1b65cfac15b84e91382375c89
- Vulkan 日志 `target/issue-12-audio-cpp-gpu-vulkan-final.log`: 3b65d49126f5a80184b4e1b9065c23806bf1a48359b0de9b174385c67d1f28c2
- CUDA 日志 `target/issue-12-audio-cpp-gpu-cuda-final.log`: 4f3a7bde3d772197bb4247fecf42f348a2a58fd591deeeB8973da994157ebed3

GPU 补测替代上文“CUDA、Vulkan 未验证”的历史状态；模型资产、原生停止/进度缺口及生产接入边界不变。
