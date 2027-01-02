# #18 BEATs 唱声检测：原生资产交付与验收

## 范围与权威事实

基线 a4124e28443ab7c64e0d9ec747eeac81f7905315（#34 IREE Windows GPU 事实已合并）。旧生产源码 a2aa428 的 media/singing_detect.py 与视频 S02 使用 BEATs iter3+ AS2M cpt2，527 个 AudioSet 概率。固定原权重 363145291 B，SHA256 e5815275a04b6885e7b8af63d120b29bffae2cd2225cf4915e1ec6d819d3022c；checkpoint 标签映射 speech=20, singing=49, choir=290, rapping=493, music=2。引擎只返回这五个原始概率，不做歌唱阈值、分类决策、边界判断。16kHz mono WAV PCM16/float32，短于 1s 循环平铺，超过 30s 取中心窗；空音频明确拒绝，不伪造概率。

仅在现有 engines.inference-ordinary-single 槽公开资产 beats/iter3-plus-as2m-cpt2-f32，capability=singing-detection，C4 audio 对象输入。其余 28 个入口不变；本模型没有独立连续上下文或真实增量输出，不声明会话/流式。现有资源调度与实际加载确认、内核正式数据缓存不改。没有生产切换或改动内核。

## 原生构建与转换

- Microsoft 原 BEATs 源码 [固定提交](https://github.com/microsoft/unilm/tree/0ad33e0acf97e7228e48be23d7a57882f7dc698a/beats)。IREE v3.11.0 / e4a3b0405d7d23554da26403658d0e8c3c5ecf25。Torch 2.7.1+cu128 仅在离线导出/独立参考使用，不进入生产推理。原 SpeechBrain 同权重的 527 输出与 Microsoft 实现比对 max diff=0。
- 原始全波形图含 FFT，无法直接走当前 exporter；保留官方 transformer、patch、pooling、predictor，离线在原 preprocess 边界导出动态 fbank 图。直接 FX + run_decompositions + IREE Vulkan ampere，避免新增 ONNX Runtime。动态真实 98/199/398/998 帧验证通过。导出脚本为 native/kaldi-fbank/export-beats.py；实际重新导出并在最终 Kernel 验收使用其 363335288 B VMFB，SHA256 e8f8a7fcac42a6b95c08fed6c79e608eddeacd3e8740e58dbbc77d78ed208beb。
- Kaldi Native Fbank v1.24.0 (35c3c6ac94eac133c8accd1f8a49f05baee550fa) 原生 C++ 库与最小 C ABI 桥接，25ms/10ms、128 bins、dither=0、原始归一化；未自研 FFT/分类。DLL SHA256 cf59f6075bb88cbdb8e658fc9a731c749c597cdf8e7223eeB0d761814fb3844c。原始预研究 native fbank vs 官方最高特征误差 0.000279、全部 527 概率 native CPU/Vulkan 最大差分别 2.623e-6/2.563e-6；正式资产仅声明 Vulkan，不为验收强制 CPU 或其他 GPU。
- 权重与 VMFB 不提交、不分发；微软代码 MIT，权重具体再分发许可未确认（[原作者仓库询问](https://github.com/microsoft/unilm/issues/1760)），本次仅使用已有本地生产权重进行转换和验收，不宣称可再分发。

Windows x64、VS18 2026 BuildTools、Rust MSVC、已有 pinned IREE native Vulkan 构建；另需 pinned Kaldi source：

    cmake -S native/kaldi-fbank -B target/native/accelerated/kaldi-beats-fbank -G "Visual Studio 18 2026" -A x64 -DKALDI_FBANK_SOURCE=<absolute pinned source> -DCMAKE_POLICY_VERSION_MINIMUM=3.10
    cmake --build target/native/accelerated/kaldi-beats-fbank --config Release --target atelier_beats_fbank --parallel 4
    python native/kaldi-fbank/export-beats.py --checkpoint <local fixed checkpoint> --beats-source <pinned official beats directory> --iree-package <pinned compiler package root> --output <local vmfb>

部署配置（路径为本机绝对路径）：

    {"beats_iter3_as2m_cpt2_f32":{"vmfb":"<local VMFB>","fbank_lib":"<built atelier_beats_fbank.dll>"}}

调用现有 Infer 消息：

    {"params":{"model":"beats/iter3-plus-as2m-cpt2-f32"},"data":{"capability":"singing-detection","input":{"audio":<C4 object>}}}

## 验收证据

本地 Windows Kernel 0.1.2、两个 RTX 2000 Ada（PCI 0000:01:00.0、0000:06:00.0），隔离实例 Engine18-BEATs-7a185287。真实 Mandarin/FLEURS / Whisper JFK 片段经 C4 Put、普通处理器实际运行；同一配置滚动重建后再跑。两轮各 5 次正式请求、取消与随后恢复请求、错误采样率及三种未声明模式均按契约返回。独立 Kernel QueryHandlers 29 个，只有 ordinary-single 宣告此资产；日志为真实消息作用域，均有 Native engine request settled。没有生产实例或代码切换。

| 音频时长 | 首轮端到端 ms | 重建后 ms | 五概率 max abs diff |
|---|---:|---:|---:|
| 1s | 1876 | 1373 | 4.768e-7 |
| 2.35s | 1019 | 861 | 3.800e-7 |
| 4s | 929 | 935 | 3.614e-7 |
| 8.218s | 1177 | 968 | 4.172e-7 |
| 11s | 1488 | 1876 | 3.795e-8 |

实际独立 Kernel 日志两卡 observed_bytes=366305280 (~349 MiB)，首次 predicted=null，后续及滚动重建 predicted=366305280，逐次 committed_bytes=0。StorageQuery 返回两条正式独立物理 GPU 记录，rebuild 后与之前完全相同；实际日志/资源证明请求释放而不驻留。取消在 sent 回执后由正式 ABI cancel 返回 true，调用端终止 invocation_abandoned（outcome=unknown，不声称同步 IREE native dispatch 已瞬时中止），后续真实推理成功，两轮均通过。最终 detach 后隔离域清单为空。绝对耗时仅为实际观测，不作为验收阻断项。

运行命令（使用实际设置的 LIBCLANG_PATH、ATELIER_NATIVE_BUILD、ATELIER_CLIENT 指向同一正式 Kernel 版本）：

    cargo fmt --all
    cargo fmt --manifest-path kernel-domain/Cargo.toml
    cargo test --locked --offline --features audio-cpp
    cargo test --manifest-path kernel-domain/Cargo.toml --locked --offline --features audio-cpp
    cargo clippy --locked --offline --all-targets --features audio-cpp -- -D warnings
    cargo clippy --locked --offline --all-targets -- -D warnings
    cargo clippy --manifest-path kernel-domain/Cargo.toml --locked --offline --all-targets --features audio-cpp -- -D warnings
    cargo clippy --manifest-path kernel-domain/Cargo.toml --locked --offline --all-targets -- -D warnings
    cargo build --manifest-path kernel-domain/Cargo.toml --locked --offline --release --features audio-cpp --all-targets
    python kernel-domain/examples/support/issue18_windows.py --runtime <official 0.1.2 runtime directory> --output-parent <isolated work directory> --vmfb <local converted vmfb> --fbank <built dll> --manifest <official-reference manifest>

参考 manifest 可通过 native/kaldi-fbank/reference-beats.py 生成；指定同一 checkpoint/source、--output、--wrong-rate 和反复 --sample WAV 样本数。本次样本数 16000/37600/64000/131488/176000。原始报告目录含两轮原始 JSON、日志、C4 数据及实际域清单。本地普通测试 10 passed, 0 failed，1 GPU counters ignored；5 个原有依赖实物的 ignored integration test 未全部重跑（#34 已完成 GPU 事实矩阵独立验收），kernel-domain cargo test 成功（无普通 unit）。本次实际 asset Kernel 验收不依赖 ignored 模拟结果。四次 clippy 通过，无新警告。编译通过。未进行生产工作流切换、真实发布或训练。

Source commit: 72307dd294edc68f4507abfafc8c53df8d60e3f2.
Reference regeneration returned exact same five labels across all five files. Raw Kernel reply SHA256:
- beats-vulkan.stdout ae5b560c8c802305f122e6520eece4114211e4807de2c8c8ba9a7a5156be2c55
- beats-after-restart.stdout 088985e5c889472a57a3a4066c36579c01dc84c70453011eac5587078745c580
