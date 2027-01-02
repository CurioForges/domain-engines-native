# #20 Nemotron 3 说话人活动：原生资产验收

## 权威事实与资产范围

基线 a9bbfa06c09a5382a60b9288d8fe8dcbd4abfe17。旧生产源码 a2aa42821431626f6e72fa58717290b7c670eab8 media/nemotron_diarization.py、S02 Nemotron3DiarizationEngine：nvidia/Nemotron-3-Diarization，Transformers 5.18 原生实现，10ms 逐帧×8说话人概率，官方 extract_speaker_dict 阈值0.5。S02 同时使用 probs 和 frame_sec，不仅是时间区间，因此均保留。旧生产 HF snapshot 52a432672732425e4c19765b9fec9b5810e6f4ba，model.safetensors 396954592 B、417 F32张量、SHA256 c074d86335b3b794f8fa5edc25594558f128bdb3914d27806a3a5a2e44963cb6。

NVIDIA [官方模型卡](https://huggingface.co/nvidia/Nemotron-3-Diarization) 明确 [OpenMDW-1.1](https://openmdw.ai/license/1-1/)。既有 pinned audio.cpp v0.9.9（488cdc6f4b2e16ce01f000c5d93e717e70c0ff76）明确支持该 family [native docs](https://github.com/0xShug0/audio.cpp/blob/488cdc6f4b2e16ce01f000c5d93e717e70c0ff76/docs/models/nemotron_3_diar.md)。直接加载 HF 目录实际被 native loader 拒绝（missing required json key: encoder）。因此使用相同官方 NeMo checkpoint 723e19c601d99b7e58fba6a14e32153e0afe48d9，SHA256 867c53f552998f772e5b5e5c082962ae85ee7ca5669c2bc17d7f615133d4e96d，按 audio.cpp 自带转换脚本生成 canonical safetensors 权重目录，不自行重写模型。原 NeMo BF16 经过 Hugging Face Transformers 官方转换脚本（Git blob 080c8a19772cb1d23fa7fb2cf50f2f3a3f4c0112）映射至 HF 名称、拆标准 QKV、转 F32，与生产实际权重逐个 tensor torch.equal；417/417 完全一致，missing=0、extra=0、differences=0，复跑同样结果。

实际 canonical model.safetensors 198564710 B，SHA256 565e3c1a6c1a48fc6d4796e1a6237e6d8106650c2b7705788f6cea437fa9dba0；config 580edf2f2db0741144eb1fddc93b61aa528dfa80df871385b1356bd4348b29e3；processor_config a5f7d86912e44462c01faf5d3a50f447db49a22b82f30452df97c3f0d8f30efd。audio.cpp CUDA13.3 DLL SHA256 7583567e42167e1a729a38a3dbe047c06b4640936cd27168d41f6a10df6ad97b。无量化替换、无 Python 运行时、无额外推理后端。Python 仅用于官方离线权重转换及独立参考比对。权重及转换产物不进入仓库。实际原生 GPU 使用 native BF16 weight storage，原 HF 张量是同一数值升为 F32；输出为 F32。两个配置与权重及 native library fingerprint 一起参与既有 GPU load cache。

## 使用方法

在既有引擎域 deployment JSON 中声明当地 canonical weight directory 与已固定 audio.cpp CUDA bundle：

    {"nemotron_3_diar_bf16":{"model_dir":"<absolute canonical directory>","libs":"<absolute audio.cpp CUDA libs>"}}

现有 29 个入口不变，仅本模型声明普通非会话单次模式（生产 S02 的实际需求）；native family 还支持连续音频流的 incremental speaker turns，本次未将完整文件输入契约冒充连续音频会话或新增其他业务接口。普通请求完成后释放模型。

    {"params":{"model":"nemotron-3-diarization/bf16"},"data":{"capability":"speaker-diarization","input":{"audio":<16kHz mono PCM16 or float32 WAV C4 object>}}}

返回 result：
- frame_sec=0.01，frames、speakers=8。
- segments 为原生 speaker turns 的秒数转换和 0..7 speaker ID，不重复分类、聚类、重排身份。
- probs 为正式 C4 文件对象，原生 speaker_probabilities Safetensors，F32 [frames,8]。直接发布原 native artifact bytes（不是再解码/重新算概率，也不是复制一份 JSON 浮点矩阵进入消息信封）。消费方使用标准 Safetensors 库读取 C4 文件即可获得原始数值。单个长音频可产生百万级数值，C4 承载其数据，内核消息传递元数据与区间。HF 有一帧额外尾端输出，native 返回实际音频 N/160 完整帧；不填造尾帧。

## 可重现权重转换及参考

使用 audio.cpp 官方固定提交源码，从其根目录执行原有转换工具：

    python tools/gguf/nemotron_3_diar_convert.py --checkpoint <pinned official .nemo> --output-dir <canonical directory>

工具明确原权重来源、revision、tensor manifest，使用 standard safetensors 保存。官方 HF 源码转换脚本 [GitHub source](https://github.com/huggingface/transformers/blob/main/src/transformers/models/nemotron3_diarization/convert_nemotron3_diarization_to_hf.py)，上述 blob 记录精确测试版本。用提供的离线脚本验证全部权重及独立参考：

    python native/nemotron/verify_weights.py --nemo <local .nemo> --native-converter <pinned audio.cpp official script> --hf-converter <pinned HF official script> --production-weights <production HF model.safetensors> --output <weight-equivalence.json>
    python native/nemotron/reference_diarization.py --production-model <production HF snapshot> --output <manifest.json> --wrong-rate <incorrect WAV> --sample <name> <16kHz mono WAV> [--sample ...]
    python kernel-domain/examples/support/issue20_windows.py --runtime <official Kernel 0.1.2 directory> --output-parent <isolated work directory> --model-dir <canonical model directory> --libs <pinned bundle> --manifest <manifest.json>

## 原生 Windows 独立实证

Windows x64，官方 Kernel 0.1.2，RTX 2000 Ada 双卡 16 GB，Engine20-Nemotron-4ce610c5 隔离实例。真实 JFK 单说话人与 JFK+Mandarin 两路真实语音合成混合样本（3/10/12.8s）。从独立官方 Transformers 5.18.0 F32 参考得到真实概率及区间，再以真实 Kernel C4 + 现有处理器调用得到 native 结果，由独立测试调用者直接 C4 读取 native artifact、用成熟 Safetensors 库验证 dtype、shape 和原始数值。首轮/滚动重建复验：

| 音频 | Native frames（HF） | 首轮 ms | 重建后 ms | 区间数 | 最大边界差 | 最大概率差、平均差 | >0.5 分类不一致数 |
|---|---:|---:|---:|---:|---:|---|---:|
| 3s | 300 (301) | 756 | 737 | 1 | 0ms | 0.00406024、0.00009186 | 0 |
| 10s | 1000 (1001) | 253 | 265 | 5 | 10ms | 0.04772502、0.00011248 | 1 |
| 12.8s | 1280 (1281) | 317 | 312 | 5 | 0ms | 0.00446582、0.00002933 | 0 |

每轮相同，speaker ID 匹配；真实离线 native 输出有效音频帧，HF 多1尾帧，比较共同前 N 帧。测试阈值只针对概率数值及一个10ms帧边界的功能差异，不以耗时作为功能阻隔。原生单独实际 CUDA probe 3/10/12.8s ~164/44/58ms，端到端耗时含加载和 C4，未将二者混同。

两卡实际首次 native load observed_bytes=199229440（190 MiB），初次 predicted=null，后续 predicted=199229440；Kernel 正式 StorageQuery 两条按物理 GPU 记录，重建后完全一致。逐次 committed_bytes=0，日志均资源分配与结算；普通请求取消后调用端 invocation_abandoned（outcome unknown，不声称 native 同步执行瞬时中断），随后的实际推理成功。错误采样率及三种未声明模式明确拒绝。QueryHandlers 确认 29 个处理器仅一个宣告该资产；隔离域最终 detach 清单空。生产8000未改。

实际编译检查：
- cargo fmt --all；cargo fmt --manifest-path kernel-domain/Cargo.toml
- cargo test --locked --offline --features audio-cpp（11 passed/0 failed/1 ignored；5个已有实物依赖 ignored tests 未重复运行）
- cargo test --manifest-path kernel-domain/Cargo.toml --locked --offline --features audio-cpp（成功，无 ordinary unit）
- cargo clippy --locked --offline --all-targets [--features audio-cpp] -- -D warnings；kernel-domain 同样两组，四组全部通过。
- cargo build --manifest-path kernel-domain/Cargo.toml --locked --offline --release --features audio-cpp --all-targets 成功。
- 两次实际独立 Kernel 验收，最终实例两轮原始 JSON SHA256：
  - nemotron-cuda.stdout 699eb7f7c1ab43b13fb99c90fb87598115decf5444397edc4aff652b028f74cd
  - nemotron-after-restart.stdout 75ff105606f29dd26e08b82dbf0263810f7b8e57eb12e08061debf25c3909756
  - 原始概率证据、原始日志、模型来源及权重比较保留在本机验收目录。
Source commit: f4763c1625291959695c92cce0dadc98a316fbb0.
