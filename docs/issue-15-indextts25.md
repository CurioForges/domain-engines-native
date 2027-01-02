# #15 IndexTTS-2.5 模型资产接入及本地验收

## 实现与契约

- 基线 GitHub main `243b2a4b948b4dfa96606b922a273b6024aae899`；经过实测的实现 `8f251caad4be52a2284d3639090a7d241960ecb7`，tree `9cac2d2879a2108052169bba26656a8f6c84a3b9`；原草稿 PR #33，关联 #15。
- 固定资产 `indextts/2.5-q8_0`，不新增处理器，不改变 29 条公开契约。注册到 `engines.audio-ordinary-single` 与 `engines.audio-ordinary-stream` 的 `generate` 能力；真实模型不支持原生计算上下文接续，不伪造会话。
- 使用 audio.cpp v0.9.9 / C ABI 0x000700，源码 `488cdc6f4b2e16ce01f000c5d93e717e70c0ff76`，固定 CUDA 13.3 bundle；[模型包](https://huggingface.co/audio-cpp/audio.cpp-gguf/tree/0dc9c9307387635eb7731ae879671026c6994824/IndexTTS2.5-GGUF) `index-tts2_5-q8_0.gguf` 3,502,960,096 B，SHA256 `d1ab7b5c3f5ecf2bcd285753be76c7290b0a54939a76b7c39e8f886f80cf6b5c`，全文件校验通过，权重不进 Git。IndexTTS-2.5 权重遵循 [上游模型许可](https://huggingface.co/IndexTeam/IndexTTS-2.5/blob/main/LICENSE)，不是无条件 OSI 开源许可；上游 audio.cpp 模型说明提及不得将模型输出用于改善其他 AI 模型，本次不进行该用途。
- 输入为现有公开文本 prompt（字符串或 C4 文本）+ 1 个说话人参考、可选第 2 个独立情绪参考 C4 WAV（PCM16/float32，单/双声道，由 native 处理重采样）。模型专属 language 与 segment_tokens 由部署配置管理，业务调用不透传原生参数。输出真实 C4 WAV（IEEE float32，22.05kHz mono 实测），元数据来自 native 样本。
- 真实 stream-start 同步 native callback 交付每个已完成文本段的音频，为借用数据做所有权复制，回调在原生 Start 返回后清除；不在最终完成后伪造流式。停止消费后不再交付，native 无强制 abort，须待 native 实际返回后释放上下文；已经正式提交的片段不是隐式回滚。沿用标准 GPU slot、实际 native 装载确认与 M3 成功装载需求缓存；非运行期显存上限。未引入 Python 推理运行时，仅独立验收脚本使用 Python。

## 使用方式

部署 JSON 新增模型资产（路径为本机安装位置，使用现有 audio.cpp bundle）：

```json
{"indextts25_q8_0":{"gguf":"G:/models/index-tts2_5-q8_0.gguf","libs":"G:/native/audio-cpp-v0.9.9-cuda13.3/libs","device":"cuda","language":"auto","segment_tokens":120}}
```

调用目标 `engines.audio-ordinary-single` 或 `engines.audio-ordinary-stream`，消息 `Infer`：`params={"model":"indextts/2.5-q8_0"}`，`data={"intent":"generate","input":{"prompt":"hello","references":[<说话人C4对象>,<可选情绪C4对象>]}}`。示例数组中第二项可省略；文本也可用 C4 对象。实际测试配置 language=en、segment_tokens=24 用来产生多段 native stream。默认 auto 为原生中英文识别，其他语言使用后端实际支持的部署配置；本次只验收英文生成，不宣称所有语种已验证。

## 实际本地测试

HUR Windows x86_64 NT 10.0.26300，Rust 1.97.1，RTX 2000 Ada Generation 单卡 CUDA。使用正式 Kernel 0.1.2 ABI 2.0（高于工单初始0.1.1且仍采用冻结契约），官方 runtime exe/DLL复制到独立 G:/Development/Engine15-IndexTTS25-a07638d2。两个四秒 16kHz PCM16 参考来自公开 FLEURS 与 JFK 样本，仅接入验证；不验证底层算法或生成质量。实际全套脚本退出 0；从模型校验完成到独立实例关闭约122秒。

```powershell
$env:LIBCLANG_PATH = 'G:/Development/Kernel-010-Integration-20270101/integration-local/native-tools/clang/native'
$env:ATELIER_CLIENT = '<official v0.1.2 runtime>/atelier_client.dll'
$env:ATELIER_NATIVE_BUILD = (Resolve-Path target/native/accelerated).Path
cargo fmt --all -- --check
cargo fmt --manifest-path kernel-domain/Cargo.toml -- --check
cargo test --locked --offline --features audio-cpp
cargo test --manifest-path kernel-domain/Cargo.toml --locked --offline --features audio-cpp
cargo clippy --locked --offline --all-targets --features audio-cpp -- -D warnings
cargo clippy --manifest-path kernel-domain/Cargo.toml --locked --offline --features audio-cpp --all-targets -- -D warnings
cargo clippy --locked --offline --all-targets -- -D warnings
cargo clippy --manifest-path kernel-domain/Cargo.toml --locked --offline --all-targets -- -D warnings
cargo build --manifest-path kernel-domain/Cargo.toml --locked --offline --release --features audio-cpp --all-targets
python -u kernel-domain/examples/support/issue15_windows.py --runtime <official-release-directory> --output-parent <independent-test-output-parent>
cargo test --locked --offline --features audio-cpp --test windows_audio_cpp -- --ignored --nocapture
cargo test --locked --offline --features audio-cpp --test windows_assets -- --ignored --nocapture
git diff origin/main...HEAD --check
```

| 确认项 | 真机结果 |
|---|---|
| 29 路由和资产目录 | PASS；仅普通单次、普通流式 audio 两路线声明该模型；两种会话能力正确拒绝，缺参考正确拒绝 |
| C4文本+单说话人参考 | PASS；12,832ms，实际输出2589ms、228,408B、22,050Hz mono WAV，另一域经 C4 读取原样，samples 非零、元数据吻合 |
| 独立情绪 C4 参考 | PASS；13,915ms，实际输出2867ms；native 日志 same_as_speaker 分别 1/0 |
| 原生增量流式 | PASS；2 个 native 完成段、22,050Hz mono C4 WAV，6664/6504ms、587,832/573,728B；总13168ms，调用21,221ms；两 C4 提交相隔约3.1s，native segment_count=2，终态计数相等；另一域读取两段真实样本与媒体元数据 |
| 停止、后续同卡复用 | PASS；在第一个真实 chunk 接收时撤销调用，终态 `invocation_abandoned`；下一普通调用17,218ms/2786ms；native 无强制 abort 不作承诺 |
| 同配置新代际及 M3 | PASS；原 PID 320924→127356，generation 5；原生首次观测2,711,617,536B (~2.53GiB)，后续预测与观测相同；独立正式 M3 记录重建前后内容完全相同；重新普通输出2867ms/15,267ms |
| 资源退出 | PASS；全部测试域 detach、独立内核终止，后续设备读回107/97MiB空闲；不是峰值显存测量 |
| fmt、7非忽略普通单元、clippy 双特性、release build | PASS；0失败；5个默认 ignored 设备/资产专项不假称普通执行 |
| 受影响已有接口回归 | PASS；显式现有 windows_audio_cpp 原生 Silero CPU 流/pull/reset/finish、windows_assets CPU 资产运行测试各1/1（并未新增 Silero 资产） |

原始 kernel.stderr 有一个独立测试库 StorageQuery 排序索引维护提示，不影响实际 M3 查询、内容一致性及重建；不在本资产修改内核。未运行 Vulkan / CPU IndexTTS / Linux / 双 GPU 并发 / 全部语言 / 上游语音主观质量回归。当前部署明确需要 GPU；不把测试时长作为功能门槛。仓库无远端 Actions 快检工作流，不声称 CI 通过。未部署或更改8000及其他业务域。

## 原始证据指纹

独立试验目录 `G:/Development/Engine15-IndexTTS25-a07638d2`；独立验收复核14个原始文件及7个物理 WAV对象的头部、真实长度和SHA，正式 C4 返回由测试域直接读取；模型、实现及真实 executable 对应上述版本。以下为关键原始证据：

| 文件 | SHA-256 |
|---|---|
| tts-full.stdout | f881480b1d581c7329870b3aae96448fb934a0c212bf74bcdfd06ec07710c31f |
| consumer-cancel.stdout | d435cda170b3f4d65e7966b58ea509d3e6bf298f57c5db5ae791bffa29e7ffbe |
| tts-after-cancel.stdout | 26d44264d024604902f6356fb7008ce7cb1871e1b439e36d4ed081362399eae1 |
| tts-after-restart.stdout | bf5e2c1b57300820c04356e1d533b3c16c150d7731edf47967ef0927e44b5669 |
| profiles-before.stdout | 928e265dcc35c96b8ea9b120674fbffc4160a4f8f7133aa3d6a1d6aee60569c1 |
| profiles-after.stdout | 169e09120fed2764bd66f9759ec141b6d7be1530e37e98d4ea30824753a9a7d4 |
| handlers.stdout | 93ae01a9b1ecf363f6c2907b107b04e58b4cbf35321eb78205a6d900a1d84f97 |
| restart-same-configuration.stdout | 2dc7482f1febfa85bbbeb4fadfc70257be18e5e7249166dc411e78e3fc68626a |
| domains-after.stdout | fad9a2f6a84d943c76a85aec869d7af42eec9cf1f6efd40d37a7fc42130cafef |
| kernel.stdout.log | dac75ec3f2c9849a252fd7e84c2aa3012cd11c185aef108a69b6d2bb3e8172a7 |
| kernel.stderr.log | 49b3de6ae7c24549bdaaf99f7c7b07ed7720a221ebe0e1d5c0e2b45d1b1565a0 |
| bin/atelier-engines-domain.exe | 904bbd42454712cf93cea13fd5d4d63757583222768475a6dd865b1b89a4cb62 |
| bin/windows_acceptance.exe | acfd3ce2166c90842426db6e010e4393241d53292c6f1c851dd92c4ccc5a0811 |
| bin/atelier-kernel.exe | e428043b67979f2ecdd6e4568ce25c4841f44b02c401dd57f6587e75eb39b206 |
| bin/atelier_client.dll | 4628e6199f22a3686d69cd869ec665c626a979cbc7efccb2f8c82cd031892e6a |
| target/fixtures/issue-15-speaker.wav | ea8011a1b3a82ed1ca648400d786319601d8933b827b5f5f5921d250e3e4728c |
| target/fixtures/issue-15-emotion.wav | 1974bbc5a526ae79157bb32f26247d154d9b601e051d42ec6f591ae07f031c46 |
