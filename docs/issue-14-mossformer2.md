# #14 MossFormer2 SS 16K F32：模型接入与本地验收

## 交付与原生契约

- 基线 GitHub main 2d9d4d838962fa902cdd25806fd4ecffe3627017；实现 82e37d7c38f67ad0cd9cf038ab632a93b573a174，tree f4aa1a28017e30e8e56708748339c2cad9c84a27。
- 旧生产 S02 使用 ClearVoice 的 MossFormer2_SS_16K、16 kHz 输入；选择同模型 F32 原生转换，未替换/自研算法。[固定上游模型清单](https://github.com/0xShug0/audio.cpp/blob/488cdc6f4b2e16ce01f000c5d93e717e70c0ff76/model_specs/mossformer2.json)及[固定 GGUF 包说明](https://huggingface.co/audio-cpp/audio.cpp-gguf/blob/0dc9c9307387635eb7731ae879671026c6994824/MossFormer2-GGUF/README.md)明确 F32 保留原始张量、Apache-2.0、来源 alibabasglab/MossFormer2_SS_16K。固定分发提交 0dc9c9307387635eb7731ae879671026c6994824；mossformer2-ss-16k-f32.gguf 223,123,620 字节，SHA-256 a8cd233d4763834202506dea277760add06e4d057dd98de637286c0e01d91c54，与分发 LFS 元数据一致。权重不入 Git。
- 资产 ID mossformer2/ss-16k-f32；通用处理器 engines.inference-ordinary-single，能力 audio-separation。16 kHz PCM16 输入 (mono/stereo)，输出 speaker_1、speaker_2：两条 16 kHz 单声道 float32 WAV，实际 C4、时长、声道来自原生结果及既有 C4 公共能力。上游两秒窗口、重叠、归一化不重写，不将两个 lane 当成跨时间的固定说话人身份。
- 原 HTDemucs 资产的原生分离、C4 输入输出转换归约到同一个 AudioSeparation，各模型事实独立；HTDemucs 的模型 ID、配置、能力、资源计划、错误语义不变，没有新增处理器、后端、第二套调度或资源账本。
- audio.cpp SS 实际操作为离线结果；原生 session 句柄及窗口图复用不等于跨调用可接续语义上下文。仅声明真实支持的普通单次，不伪造流增量或会话记忆。普通完成释放模型/上下文。旧 S02 使用会话避免反复启动旧 Python worker，当前模型资产的语义不等同于旧 worker 缓存；本次未改造 S02。
- GPU 复用实际装载确认、通用新任务 80% 准入及既有调度；因同一进程部署两模型，原 M3 单 profile 改为 model→实际配置指纹映射；同一正式类别、record ID 算法及原 key 结构不变。每个已配置 profile 恢复对应记录，实际成功装载后按 key.model 写回 Kernel StorageInsert。未增存储系统，测量值不是运行上限。同一进程的 audio.cpp 资产使用同一实际 native DLL bundle，拒绝相互冲突的 bundle。CPU 保留现有保守 3 GiB 主机工作空间准入预算，并非实测精确模型用量。

## 使用

在现有引擎域 deployment.json 追加模型字段（与已配置 HTDemucs 使用同一 native bundle）：

```json
{
  "mossformer2_ss_16k_f32": {
    "gguf": "G:/models/mossformer2-ss-16k-f32.gguf",
    "libs": "G:/native/audio-cpp-v0.9.9-cuda13.3/libs",
    "device": "cuda"
  }
}
```

Infer 消息，target=engines.inference-ordinary-single、params={"model":"mossformer2/ss-16k-f32"}，data={"capability":"audio-separation","input":{"audio":<真实C4文件对象>}}。沿用现有业务能力及文件契约；生产未修改。

## Windows 真实本地验收

HUR Windows x86_64 NT 10.0.26300.0、Rust 1.97.1；CUDA 实际一张 RTX 2000 Ada Generation，之后真 CPU；正式 Kernel 0.1.2/C ABI DLL（既有 ABI 2.0 Rust 声明）、audio.cpp v0.9.9 CUDA 13.3 bundle。与已有 HTDemucs Q8_0 同进程注册。在仓库根目录，以固定依赖和已安装 Windows 原生工具链执行。输入为既有 JFK 和 Mandarin 语音样本各两秒混合，不独立重复上游模型算法验证。

```powershell
curl.exe -fLsS 'https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/0dc9c9307387635eb7731ae879671026c6994824/MossFormer2-GGUF/mossformer2-ss-16k-f32.gguf' -o target/fixtures/mossformer2-ss-16k-f32.gguf
Get-FileHash target/fixtures/mossformer2-ss-16k-f32.gguf -Algorithm SHA256
ffmpeg -v error -y -ss 2 -t 2 -i target/upstream/whisper/samples/jfk.wav -ss 1 -t 2 -i target/fixtures/issue-11-mandarin-pcm16.wav -filter_complex '[0:a]aresample=16000,aformat=sample_fmts=s16:channel_layouts=mono[a];[1:a]aresample=16000,aformat=sample_fmts=s16:channel_layouts=mono[b];[a][b]amix=inputs=2:duration=shortest[out]' -map '[out]' -c:a pcm_s16le target/fixtures/issue-14-mix-mono.wav
ffmpeg -v error -y -i target/fixtures/issue-14-mix-mono.wav -ac 2 -c:a pcm_s16le target/fixtures/issue-14-mix-stereo.wav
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
python -u kernel-domain/examples/support/issue14_windows.py --runtime <official-release-directory> --output-parent <independent-test-output-parent>
git diff origin/main...HEAD --check
```

| 真实验收项 | 结果 |
| --- | --- |
| CUDA mono / stereo | PASS 1151 / 813 ms；各两条真实 C4 WAV，128,056 B/轨，16 kHz、mono、2000 ms；探针重新读取输出文件和元数据 |
| 同配置更新重建（不同代际）CUDA mono / stereo | PASS 1181 / 816 ms；初次 M3 无预测、真实装载 224,395,264 B，下一次及重建后预测同值 |
| CPU mono / stereo | PASS 21,414 / 20,784 ms；同样两轨及实际元数据。此前 CPU 实际采样工作集约 882 MB（单个采样非峰值） |
| 既有 HTDemucs 共存及回归 | PASS 双声道/单声道各四轨真实 C4；实际排队取消通过，已执行任务不被 cancel-queued 取消；重建后预测 545,259,520 B |
| 多模型 M3 | PASS 同一张卡保存两个不同模型 profile、永久记录及不同 record ID；重建后实际预测分别恢复，查询前后两条数据记录完全相同 |
| 真实支持范围 | PASS 29 路由保持，MossFormer2 和 HTDemucs 共享普通单次音频分离契约；错误采样率拒绝，三个不支持的会话/流组合返回 capability_unsupported。MossFormer2 完成后 cancel-queued 为 false，共用调度路径的实际待队列取消由 HTDemucs 回归验证 |
| fmt、clippy 有/无 audio-cpp、7 普通单元、release build | PASS，0 失败；既有 5 ignored 原生/设备专项未重复运行 |
| 实例退出 | PASS 两独立测试域卸载，列表为空；GPU 回到测试前 107/97 MiB（0%），8000 未改 |

耗时为真实请求完成及探针 C4 读取/日志查询观察值，不是性能门槛。CPU graph workspace 实际 debug 319,684,672 B；GPU 初始加载缓存不是推理期增长的上限。

未执行：Vulkan 独立模型测试、F16 及其他 MossFormer2 变体、Linux、长时上游音质/parity；既有未跑专项仅保留原状态，不重复验证上游。仓库没有远端 Actions 快检，不声称 CI 通过。

## 原始证据

最终隔离实例 G:/Development/Engine14-MossFormer2-4ebed652；前次同模型真机测试另保留 Engine14-MossFormer2-8d62b937。最终验收指纹：

| 文件 | SHA-256 |
| --- | --- |
| mossformer-cuda.stdout | 1acef1d5472e602baffaf95f6a0ee96f5e36d24cc8ed1c1b8642c52dfe9d9d23 |
| mossformer-after-restart.stdout | 5fa75378e41f814a65861f57d541b9f6f7e74c3632930c2fed2dcf094791f244 |
| mossformer-cpu.stdout | 60857532c85dc272efd51f6f6a118c1be6de595e654d40c0532579265bc38b64 |
| htdemucs-regression.stdout | de180be4525b25136316d3718c8ab93e53a7f331a340b032558d97b3d8e9cb67 |
| htdemucs-after-restart.stdout | 53ba373b9e3c566c2249f35ef2efbcd0fbca15ae86fe534634938551cef3cbde |
| profiles-before.stdout | 094fc66adc40bf28f20e59f3d3eabfd598b5dea70d040cd417f02bcc024eaf3f |
| profiles-after.stdout | 0bbba4a10d3b67e7a4a6b53b8630a3a3ce7a26fe0842a78135c142c67096c393 |
| domains-after.stdout | fad9a2f6a84d943c76a85aec869d7af42eec9cf1f6efd40d37a7fc42130cafef |
| bin/atelier-engines-domain.exe | ffaf45873139750e7f9276485a01116cb9cb931241533147159d0b20ed1dad0a |
| bin/windows_acceptance.exe | 6a8e306f686bda6b2446bde21847c18be5f175d9ee946026c16856cb85e3b299 |
| bin/atelier-kernel.exe | e428043b67979f2ecdd6e4568ce25c4841f44b02c401dd57f6587e75eb39b206 |
| bin/atelier_client.dll | 4628e6199f22a3686d69cd869ec665c626a979cbc7efccb2f8c82cd031892e6a |
| target/fixtures/issue-14-mix-mono.wav | dd86978862f191400c07adfba69aadb1521798d8eb2fc8437d9790282ae9645b |
| target/fixtures/issue-14-mix-stereo.wav | e9a6128f216a9ba73d87d87701cdbc94862fb705b49654bb5db492e052072e25 |

未发布、未部署、未修改其他业务域。
