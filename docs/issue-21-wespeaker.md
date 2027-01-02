# #21 WeSpeaker 原生声纹向量资产

基线 `c231bfe56e64387c448ce1f09406c5524bd8e614`。生产原 `domain-engines/media/speaker_embedding.py` 的固定模型为 `pyannote/wespeaker-voxceleb-resnet34-LM`，实际缓存版本 `837717ddb9ff5507820346191109dc79c958d614`，pytorch_model.bin SHA-256 `366edf44f4c80889a3eb7a9d7bdf02c4aede3127f7dd15e274dcdb826b143c56`，与 audio.cpp 官方 `tools/gguf/wespeaker_export.py` 强制校验完全一致；原模型 CC-BY-4.0，[原模型](https://huggingface.co/pyannote/wespeaker-voxceleb-resnet34-LM/tree/837717ddb9ff5507820346191109dc79c958d614)。后端 `audio.cpp v0.9.9` commit `488cdc6f4b2e16ce01f000c5d93e717e70c0ff76` 官方 F32 GGUF：[固定原生制品](https://huggingface.co/audio-cpp/audio.cpp-gguf/blob/0dc9c9307387635eb7731ae879671026c6994824/WeSpeaker-ResNet34-LM-GGUF/wespeaker-resnet34-lm-f32.gguf)，26530432 bytes，SHA-256 `33d838bfaf023b980e93ad898b51f98c4dc51e59dc1a40b11c23449310a693b3` 与 HF LFS 公布摘要完全一致。未换权重，未引入 Python 运行时；测试参考使用旧生产 Pyannote 3.1.1。

## 候选契约

现有 `engines.inference-ordinary-single`，`params.model=wespeaker/voxceleb-resnet34-lm-f32`，`data.capability=speaker-embedding`，`data.input.audio` 为 C4 16kHz 单声道 PCM16/float32 WAV 或有序 C4 数组；原生接受 0.125–30秒。旧生产 S02 / S04b 已以 16kHz 片段独立提取向量；单输入结果 `result.embedding`，数组返回 `result.embeddings`，顺序对应且每个向量 256 个原始 L2 归一化 F32，数值仅从原生 artifact 解码，无二次计算、聚类/业务决策、无新处理器。一批复用同一次 native execution，底层只提供逐片段 run，因此不是模型张量级 batch。独立片段不具有上下文接续意义，未声明 Kernel 会话/流式，不把模型驻留冒充会话。部署字段 `wespeaker_f32: {gguf,libs}`，CUDA 候选使用现有确认式 GPU 准入和 Kernel 存储 profile 机制。

## 原厂未修补制品的历史功能结果

Windows x64 / Kernel 官方0.1.2 / RTX 2000 Ada 双卡；独立实例 `Engine21-WeSpeaker-5b7aa92e`，原3/10/12.8秒测试语音，未改生产。旧 Pyannote F32 同音频参考与真实 native F32 直接对照：

| 样本 | 原生 CUDA (一次连续 session, ms) | 原生 CPU (同样连续 session, ms) | 参考点积 | 256 维最大绝对误差 | 真 Kernel 单次耗时 ms（两轮） |
|---|---:|---:|---:|---:|---:|
| 3s | 166.27 | 181.52 | 0.9999993458 | 0.0002240 | 780 / 718 |
| 10s | 40.56 | 621.02 | 0.9999995261 | 0.0002102 | 131 / 111 |
| 12.8s | 52.38 | 885.29 | 0.9999967637 | 0.0004812 | 127 / 119 |

首次包含 lazy 权重上传，不能作为纯推理同口径性能结论，后二次为同一 session 已初始化。真实4片段批次 `[2,0,1,0]` 两轮 194 / 207ms，输出顺序与各自独立向量一致，重复输入两个结果完全相等。全部真实结果 norm 与1差值小于1e-7。取消真实调用返回 invocation_abandoned，后续独立调用成功；并非承诺在 C++ run 中立即中断。三种未声明的流式/会话模式均拒绝，29 个原处理器注册保持不变，日志 settled、重建再次完整输出、实例清理成功。

**没有通过总验收**：两轮 Kernel GPU profile 查询均 `count=0`。所有观察 `Native GPU load checked` 的 observed/predicted 均 null。原生后端 prepare 只调用 `mark_prepared()`；`speaker_encoders/session.cpp` 的 `run` 中 `if (!encoder_)` 才初始化/上传实际模型权重（原生记录 `wespeaker.buffer_mb=25.291748046875`，第一调真实产生），所以现有准入阶段无法获得可归因的实际初载增量。不能把该权重 buffer 值当作实际显存总需求，不能自行填造缓存，不应在资源调度模块业务中另写一套。候选实现和证据保留草稿；需要决定 CPU 部署还是先处理原生加载边界，后者应作为独立底座问题，不扩大本工单。没有启动生产加载或切换。

## 复现（当前应使用 #40 原生制品；旧版失败证据保留）

固定工具链构建 `cargo build --manifest-path kernel-domain/Cargo.toml --locked --offline --release --features audio-cpp --all-targets`，环境 `LIBCLANG_PATH` / `ATELIER_NATIVE_BUILD=target/native/accelerated` / `ATELIER_CLIENT=<官方 Kernel0.1.2>/atelier_client.dll`。参考：

```
python native/wespeaker/reference.py --checkpoint <fixed pytorch_model.bin> --output manifest.json --sample single-short <3s.wav> --sample mixed-exact <10s.wav> --sample mixed-tail <12.8s.wav>
python kernel-domain/examples/support/issue21_windows.py --runtime <official runtime> --output-parent <isolated parent> --gguf <fixed GGUF> --libs <按 #40 构建的 audio.cpp v0.9.9-atelier-prepare CUDA libs> --manifest manifest.json
```

实际原始证据见 HUR 本地测试目录 `target/issue21-wespeaker-probe`（含 native-cuda.log, native-cpu.log, reference.log, kernel-acceptance.log）及独立实例 `wespeaker-cuda.stdout`/`wespeaker-after-restart.stdout`；测试最后 profile 非空断言失败，明确保留该证据，不移除断言以假装验收通过。未测试其他非本工单设备/运行模式；不重复上游算法覆盖。

常规检查已通过：根和 kernel-domain 各自无 feature / audio-cpp feature 的 `cargo clippy --all-targets -- -D warnings` 四组，`cargo test --locked --offline --features audio-cpp` 11 passed / 0 failed / 1 ignored，加既有5个硬件 fixture 集成测试未重跑；`cargo test --manifest-path kernel-domain/Cargo.toml --locked --offline --features audio-cpp` 成功（无单元测试）。两轮真实 Kernel 功能验收均通过至最后缓存断言；资源准入仍待确认。

### 最终测试夹具复验

第二次复跑发现 settled 日志已由生产方输出，但 Logger 尚未持久化即查询的测试竞争（`Engine21-WeSpeaker-16a1634f/kernel.stdout.log`）。仅调整验收夹具等待异步证据，不变更引擎域或内核源码/行为。最终实例 `Engine21-WeSpeaker-7c9522d1` 两轮全部功能通过（3/10/12.8秒真实端到端分别 621/138/144ms、630/133/144ms，4片段批次237/239ms）。已空闲的 CUDA1 准入时剩余16382758912 bytes / 总16899899392 bytes，实际初载观测仍 null，Kernel profile 最终两轮 count=0，保留真实失败断言。排除生产并发压力为唯一成因。最终重新 Clippy 与 release 构建通过，退出后独立实例域清单为空。候选保持草稿。

## #40 合并后最终验收（2027-01-02 22:49）

基线已更新为 `0c452c1536299e2e7ee79660dc6935463f02f694`，#40 已合并。正式候选使用 [#40 原生加载准入修复](issue-40-native-load.md) 中完整 Windows x64 CUDA13.2 / SM89 构建的 `v0.9.9-atelier-prepare` 底座，`audiocpp.dll` SHA256 `600aff4bb458af372843016e753d871166fbf41995978d6bc2df858cc8e5e144`；仍是同一个固定 WeSpeaker F32 GGUF，**不使用未修补的原厂 0.9.9 DLL**。构建/部署原生库依照 #40 复现脚本与匹配的 GGML、CUDA runtime，不能混用 DLL。原厂失败记录仅作历史证据，未被删除或改作通过。

当前资产的既有 `Loaded::prepare` 使用已修正原生 `Session` 构造实际加载 GPU 权重。仅将原生已明确的 `audiocpp_session_create` / `AUDIOCPP_ERR_RUNTIME` / `failed to allocate wespeaker backend weight buffer` 转交给既有 `ResourceUnavailable` 调度错误；其他模型错误、数据错误、操作和错误码均正常失败，不自行缓存或重试。精准错误映射单元测试通过；未人为填满显存，不声称真实 OOM 已测试。

HUR 独立官方 Kernel 0.1.2 实例 `Engine21-WeSpeaker-2118d702`，真实 CUDA GPU1 `0000:06:00.0`（#40 固定制品验收为 GPU0 `0000:01:00.0`）；两卡均实际观测 **27,262,976 bytes（26 MiB）**，不是 GGML 权重文件大小，GPU1 首次 `predicted=null`，随后与滚动重建后 `predicted=observed=27262976`，正式数据记录一致，归属内核存储。3个真实 16k mono 音频，普通单条及有序批量，256维未二次计算向量与原生产模型参考最低 dot 0.9999967637；与原厂 CUDA 原始向量完全相等。三种未声明调用方式均明确拒绝、实际取消后新任务成功、同配置重建复验、日志可见，29 个处理器不变，独立域清理为空。最终两轮实测端到端：

| 样本 | 首轮 ms | 重建 ms | 参考点积 |
|---|---:|---:|---:|
| 3 秒 | 467 | 454 | 0.9999993458 |
| 10 秒 | 99 | 98 | 0.9999995261 |
| 12.8 秒 | 110 | 126 | 0.9999967637 |
| 有序 4 片段 | 188 | 209 | 逐项/顺序校验通过 |

计时只作性能记录；最终驻留设备观测 GPU0/1 为 101/89 MiB、利用率0/0%。当前验收 exit 0。真实 `wespeaker-cuda.stdout` SHA256 `e245fa7e45a8cf80bad5dbf8ed9b16e3a5382e87ab65820a8cf38151eec1b8b1`，`wespeaker-after-restart.stdout` SHA256 `d393950fe2ba5c31baa45156e962ab40dc47db1ca67e0a820a30d1d16992c77f`；`target/issue21-wespeaker-probe/kernel-accepted-final.log` SHA256 `d7571c9b2e3fe957c809ab06bc8fbd334f5ac9d51436c6597ea0aac015defc76`。复用 #40 既有 4 个原生音频资产的真实回归报告，不再重复；本次根及 kernel-domain feature / 非 feature 四组 Clippy 均通过，`cargo test --locked --offline --features audio-cpp` 12 passed / 0 failed / 1 ignored；5 个原有硬件 ignored integration 未重跑，kernel-domain cargo test 通过无单元测试；最终 `cargo build --manifest-path kernel-domain/Cargo.toml --locked --offline --features audio-cpp --release --all-targets` 成功。未做 CPU 正式资产配置、物理显存 OOM、其他平台/未声明执行模式的功能验收，不改生产实例。
