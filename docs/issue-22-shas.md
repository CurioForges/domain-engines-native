# #22 SHAS 原生语音语义分段资产

## 原生产事实

基线：合并 #21 后的主干 `54f47cbae8aa100bacdfb99f98fe2ff13e191e87`。生产管线 S02 使用原 `SpeechSegmentEngine`，不是训练实验的候选权重。原生产引擎 checkout `a2aa42821431626f6e72fa58717290b7c670eab8`，`media/speech_segment.py` SHA-256 `e50876faa92895d3531234372d0c17b27e50997b41aa3d3fe70b2874f2da8273`。

| 输入 | 实际 SHA-256 |
| --- | --- |
| 原 multilingual.pt 分段分类器 (67,222,289 bytes) | 3bbb8e8787e3772512c47002a5d03b2897c96d8cfd85198201c1b3f7322fe212 |
| facebook/wav2vec2-xls-r-300m 原 backbone safetensors | 683ca455157e8c9da75a67eb0c7737768f3db9f0876e3ca1fec53320babdfe6b |
| backbone config.json | 0bffa0d0e98153e883b828d86491f3c6062cb563dc9d7a9cfd1790da30c286ac |
| feature extractor config | a2254a5b58f72cd4de3632f8eee64f3f098b7c1402128d2f419e7d00ae13e335 |

结构为 XLS-R 前 15 层、移除末端 encoder layer norm，1024 维隐藏特征、两层 Transformer 分类头（8 heads、GELU、pre-norm）、sigmoid 语音内部概率。16kHz 单声道；20 秒窗口、10 秒步长；49.95 Hz 聚合重叠概率；生产 S02 采用 non-strict pDAC，max 26 秒、min 0.2 秒、threshold 0.5；不足 0.5 秒为空。长段无合法低概率切分点时保留完整区间，不添加强制切点或能量兜底。精确概率相同的候选点在 Rust 按时间先后确定性排序；不依赖 NumPy quicksort 的非稳定相等项排列。

分类器/pDAC 来源 [mt-upc/SHAS](https://github.com/mt-upc/SHAS/tree/9e87b387935cb58260574ef1282c92211a33d304)（MIT，见 `native/shas/LICENSE`），[XLS-R 权重](https://huggingface.co/facebook/wav2vec2-xls-r-300m)（Apache-2.0）。原分类器权重的独立再分发许可尚未证实；本 PR 不分发任何权重或 VMFB。已有本地生产权重按原字节校验后离线转换，不把训练域实验结果当作生产资产。

## 使用方式

部署 JSON 增加 `"shas_multilingual_f32": "path/to/shas-production.cpu.vmfb"`；运行时由已有 IREE 原生 C ABI 加载，采用 CPU local-task。仅资产声明普通单次模式，现有 29 个入口和调度策略不变：

```json
{"params":{"model":"shas/multilingual-xls-r-300m-f32"},"data":{"capability":"speech-segmentation","input":{"audio":{"access_path":"..."}}}}
```

`audio` 为内核返回的完整 C4 对象，16kHz 单声道 PCM16/F32 WAV；上面的路径仅简写，不是物理路径。返回 `data.result.segments`，每个元素 `[start,end]`（秒）。按原生产设定处理，不把模型专有参数透传给调用域。普通完成释放 native execution；无会话权重缓存、无额外资源事实、无新 GPU 准入或调度机制。

离线转换工具 `native/shas/export_shas.py` 使用 PyTorch 2.7.1、Transformers 4.52.4、safetensors、soundfile 和 IREE 3.11.0（`e4a3b0405d7d23554da26403658d0e8c3c5ecf25`）。Python 仅用于离线编译与独立参考，不引入运行时。传入对应四个已校验文件，以及一个 16kHz mono WAV 作为转换验证：

```powershell
python native/shas/export_shas.py --checkpoint multilingual.pt --backbone model.safetensors --config config.json --feature-config preprocessor_config.json --iree-package target/fixtures/iree-compiler --sample test.wav --output shas-production.cpu.vmfb
```

实际动态 CPU 制品 SHA-256 `f5f3cd541b73ba9ff5463494c67ad02babeacc068fc11c0c68f058d1f00f0b75`；采用通用 x64 目标，避免引入特定 CPU 指令集要求。转换验证实际长度 8000 / 48000 / 131520 / 160003 / 320000 samples，原模型与导出图最大差 2.81e-6。

## 原生后端调查

动态 Vulkan 编译受动态 workgroup allocation 限制。固定 20 秒输入 + 精确有效前缀 attention mask 的静态图可使 Vulkan 编译成功，但用真实 RTX 2000 Ada 运行首次推理即返回 `VK_ERROR_DEVICE_LOST`；因此不声明 Vulkan 可用。测试机事后两卡仍可枚举、显存 101/89 MiB、利用率 0%，无生产切换。静态 Vulkan 试验未被加入产品代码。

动态 CPU 实测（早期同一导出图的制品，IREE native local-sync/local-task，20 逻辑线程 i5-13600K；测试间曾与其他独立编译/探针并存，因此耗时为观察值，不作为精确性能对比）：

| 音频时长 | CPU local-task | 原模型概率最大绝对差 | 0.5 阈值差异 |
| --- | ---: | ---: | ---: |
| 0.5s | 0.64s | 8.65e-7 | 0 |
| 3s | 3.78s | 4.48e-6 | 0 |
| 8.22s | 12.49s | 3.63e-5 | 0 |
| 10.0002s | 18.32s | 4.08e-5 | 0 |
| 20s | 47.35s | 3.46e-5 | 0 |

local-sync 远慢于 local-task；额外 x86-64-v3 编译观察虽略有变化，但并未得到同口径可比性能优势，且会限制 CPU，所以不选择。未对性能施加通过时限。

## 独立内核验收

验收参考工具 `native/shas/reference_shas.py` 从固定 hash 的生产源码 AST 提取原始分类头、原始分帧及 pDAC 进行独立复算，不读取候选模型结果为 oracle。两条真实公开 FLEURS 语音组合及短音频参考分别得 `[[0.941,7.307]]`、`[[3.463,9.029]]` 和 `[]`，不是 SHAS 训练反馈评价或人工语义评分。官方 Kernel 0.1.2 隔离实例 `Engine22-SHAS-0a235345` 实际验收通过，三组边界完全相同（最大差 0 秒）。不作为训练评价。

本地 Windows x64：根 crate audio-cpp feature 13 passed / 0 failed / 1 ignored（另 5 个既有硬件集成 ignored，未重验无关后端）；两 crate feature/无 feature Clippy 均通过；kernel-domain cargo test 无独立单元测试，Release all-targets 构建成功。首次验收父目录过深造成 WinFsp 初始化失败，已改用已有的短路径隔离验收目录；不修改生产内核。

| 独立内核 C4 样本 | 时长 | 实际响应耗时 | 原生产 / 新原生输出 |
| --- | ---: | ---: | --- |
| FLEURS 原始公开语音 | 8.22s | 8,759ms | [[0.941,7.307]] |
| 截短公开语音 | 0.3s | 477ms | [] |
| 公共语音多段组合（跨 20s 窗口） | 28s | 47,526ms | [[3.463,9.029]] |

三组实际 Kernel QueryLogs 各有 allocated/settled 真实因果日志，错误采样率拒绝，三个未声明模式拒绝；真实调用 cancel 返回 invocation_abandoned，后续真实调用成功。普通 scheduler 路径在 finish 前 drop(context) 和 drop(lease)，此资产没有会话模式；验收域 PID 188020 已退出，独立实例 detach 后无域。没有宣称未测的 mid-kernel 即时中断、GPU 模式、Linux 及正式业务管线部署或训练质量改善。

实际命令（仓库根目录，已有正式 Windows runtime 与对应原生构建环境）：

```powershell
cargo fmt --all -- --check
cargo fmt --manifest-path kernel-domain/Cargo.toml -- --check
cargo clippy --locked --offline --all-targets -- -D warnings
cargo clippy --locked --offline --features audio-cpp --all-targets -- -D warnings
cargo clippy --manifest-path kernel-domain/Cargo.toml --locked --offline --all-targets -- -D warnings
cargo clippy --manifest-path kernel-domain/Cargo.toml --locked --offline --features audio-cpp --all-targets -- -D warnings
cargo test --locked --offline --features audio-cpp
cargo test --manifest-path kernel-domain/Cargo.toml --locked --offline --features audio-cpp
cargo build --manifest-path kernel-domain/Cargo.toml --locked --offline --release --features audio-cpp --all-targets
python native/shas/reference_shas.py --checkpoint multilingual.pt --backbone model.safetensors --config config.json --feature-config preprocessor_config.json --original-source path/to/speech_segment.py --sample short.flac composite.flac --output target/shas-reference
python kernel-domain/examples/support/issue22_windows.py --runtime path/to/official-runtime --output-parent path/to/short-test-directory --vmfb path/to/shas-production.cpu.vmfb --manifest target/shas-reference/manifest.json
```

Windows x64 原始证据保留在 HUR 的独立验收实例目录和 `target/issue22-shas-probe`；真实回执 shas-cpu.stdout SHA-256 `36d4692c7a861ebd3deef5e500326f8d444577e695970238b0e5c1cf5c4fac7f`，acceptance-final.log SHA-256 `c94defacab2e6d7dd366b0404ab61f187c9a2e53696ea340f4d874255a15caa9`；VMFB 875,662,375 bytes。测试证据仅包含公开样本，不提交生产媒体、模型权重、运行产物或训练实验权重。

结论：现有 IREE CPU 后端可以保持原权重和生产分段行为；Vulkan 未通过实际运行验证，CPU 性能低于实时，需业主选择是否接受当前 CPU 资产再合并，不将性能问题伪装为功能失败。
## 2027-01-02 GPU 专项复核（业主要求暂不合并）

**CUDA 后端真实推理确认成功**。本 PR 恢复草稿，现有 CPU 资产不合并。创建独立的现有 IREE CUDA HAL 接入依赖 [#43](https://github.com/CurioForges/domain-engines-native/issues/43)。

- Vulkan 23:01 的 DEVICE_LOST 同时记录 Windows System nvlddmkm 事件 153；不把它解释成特定算子已证实崩溃，也不通过修改驱动 TDR 参数规避。
- 固定 IREE 源码 KnownTargets.cpp 的 NVIDIA GPU target detail 表不含 sm_89；sm_89 编译报告 missing GPU target。ampere（编译器归一为 sm_80）动态默认编译在 Wav2Vec2 归一化向量分布遇到 “Cannot set layouts on a dynamically shaped iteration space”；固定窗口亦报 “failed to distribute”。禁用编译器的两个 vector distribution 优化后，原始动态形状 CPU 同一图可直接生成 CUDA 制品。不修改模型、权重、窗口或分段算法。
- 使用同一 IREE commit、MSVC x64、CUDA 13.2.51 构建独立官方 `iree-run-module.exe`（SHA-256 `6a9603bb2bd67c4ea6e49af2e4370b324311c95db9cbc8c2f962812f4c75abdb2`），不换生产运行库；公开真实 SHAS 样本同一 F32 输入、原始参考。

```powershell
iree-compile shas-fx-lowered.mlirbc --iree-input-type=torch --iree-hal-target-device=cuda --iree-cuda-target=ampere --iree-codegen-llvmgpu-use-reduction-vector-distribution=false --iree-codegen-llvmgpu-use-vector-distribution=false -o shas-dynamic-ampere-legacy.cuda.vmfb
iree-run-module --list_devices=cuda
iree-run-module --device=cuda://GPU-9c9b45a9-0e6a-42db-75e0-b55e13fe6a41 --module=shas-dynamic-ampere-legacy.cuda.vmfb --function=main --input=1x320000xf32=@wave-320000.f32 --output=@cuda-320000.npy --print_statistics=true
```

动态 CUDA 制品 875,971,297 bytes，SHA-256 `e2dc6077415fad4d702f3fb6040f8804bb0bf46c9df0fe20f6fad68b76935db2`。两张卡 CUDA URI 与 nvidia-smi 对应；本轮真实模型只在 PCI 06:00.0 RTX 2000 Ada 执行。

| 音频时长 | CUDA CLI 全进程耗时（包含加载、推理、输出） | 最大概率误差 | 0.5 阈值差异 |
| --- | ---: | ---: | ---: |
| 0.5s | 2.178s | 7.04e-7 | 0 |
| 3s | 2.621s | 5.25e-6 | 0 |
| 8.22s | 3.648s | 3.86e-5 | 0 |
| 10.0002s | 4.086s | 3.98e-5 | 0 |
| 20s | 9.933s | 3.41e-5 | 0 |

20 秒峰值 IREE allocator DEVICE_LOCAL 1,560,516,488 字节（此为后端 allocator 统计，不作 Windows 权威显存数据）；所有调用完成后两张物理 GPU 占用恢复 101/89 MiB、利用率 0%。本轮没有新的 NV 驱动事件，未重启/切换生产实例。原始 NPY、CLI 日志及编译失败日志保留于本机隔离证据目录。当前仅证明 CUDA graph + IREE 原生工具接口可实际执行，不代表正式引擎域已支持 CUDA（构建、物理设备权威资源事实与准入仍是 #43 共享后端职责）。不通过在 SHAS 资产内部另建 CUDA 资源管理来规避。

