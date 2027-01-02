# #19 Pyannote 重叠语音检测：原生资产验收

## 权威模型及范围

基线 5d5f73fb7dc19274c1d6dec63611ffa586a54e0d。旧生产源码 a2aa42821431626f6e72fa58717290b7c670eab8 media/overlap_detect.py、S02 OverlapDetectEngine：pyannote/segmentation-3.0 配 OverlappedSpeechDetection，min_duration_on/off 都为 0。生产权重 e66f3d3b9eb0873085418a7b813d3b369bf160bb，5905440 B，SHA256 da85c29829d4002daedd676e012936488234d9255e65e86dfab9bec6b1729298。[官方模型卡](https://huggingface.co/pyannote/segmentation-3.0) 明确 MIT、10s/16k mono、七个 powerset 类；[许可证](https://huggingface.co/pyannote/segmentation-3.0/blob/main/LICENSE)。已存在的本地正版权重直接使用，无再分发权重或转换制品。

官方 Pyannote Audio 3.1.1 实际 checkpoint：SincNet stride10，4 层双向 LSTM hidden128、2 层 linear，10s 输入、589 帧 × 7 类，步长 10/589 秒；原始模型 OSD pipeline 对每窗口 powerset argmax 得到两说话人帧，再按 1s hop 的 Hamming 窗重叠加权，0.5 门槛与原始帧中心时间映射，末尾补零且 loose crop。权重模型仍然由原生 IREE 执行；Rust 只完成这一已存在的模型输出转换（不是新算法，不做说话人识别、聚类、分离或管线决策）。16k mono PCM16/float32 WAV，通过正式 C4；不向引擎透传模型参数。

现有 inference-ordinary-single 资产 pyannote/segmentation-3.0-f32，capability=overlap-detection，输入 {"audio": <C4>}，结果 {"overlaps":[[start,end],...],"duration":seconds}。总处理器入口仍 29，其余三种模式不声明：此模型返回完整区间，无原生会话或流式增量结果。未改 Kernel、统一调度或生产管线。普通调用结算后释放模型上下文。

## 原生构建与设备取舍

离线 Torch 2.7.1+cu128 / Pyannote 3.1.1 从固定权重导出静态 ONNX opset17，模型权重和算法不变；使用 ONNX TensorProto typed fields 表示替代 raw_data（逐个数组精确相等），使 pinned IREE 编译器能推导 LSTM 静态形状。IREE v3.11.0/e4a3b0405d7d23554da26403658d0e8c3c5ecf25，使用其官方 import_onnx + --iree-input-type=onnx。误用 torch input type 会拒绝 onnx.Constant，原 raw-data 图在 ONNX lowering 触发 LSTM shape mismatch；直接 FX 导出成功但多层 LSTM decomposition 时间长，找到有效原生路径后停止该重复探查。无 Python、ONNX Runtime 或额外推理后端运行时。

三条真实 589x7 原生模型调用，全部 589 帧 argmax 与原权重一致：
- Vulkan RTX2000 Ada：9.351/9.630/9.225s，最大 log-score 差 0.000933。
- CPU local-task：3.482/2.786/5.811s，最大 log-score 差 0.000308。
- CPU local-sync：0.754/0.772/0.790s，最大 log-score 差 0.000308；同样模型原官方 pipeline CPU 短/长业务样本 0.178/0.186/0.546s（非同口径孤立窗口耗时，不能直接当精确比值）。
因此正式资产采用 local-sync CPU（业主于 2027-01-02 21:06 确认，见 [专项复测报告](issue-19-iree-performance.md)），GPU 不占用，不引入虚假 VRAM 需求。IREE 的 CPU inventory 未提供可用内存事实，复用既有 CPU 0 VRAM admission；不声明虚构的内存预留值。

转换命令（脚本已实际再执行并使用其输出完成 Kernel 验收，6068397B，SHA256 41c825771a1e34d4711519738db07b2975ccdc665161cd2398658e7d52476426）：

    python native/pyannote/export-overlap.py --checkpoint <fixed local pytorch_model.bin> --iree-package <pinned compiler package root> --output <local cpu vmfb>

生成的是本机 CPU 优化制品（--iree-llvmcpu-target-cpu=host）；在其他型号机器可以重新按同一官方权重导出，不声称当前工件跨所有 CPU 通用。

部署：

    {"pyannote_segmentation_3_f32":"<absolute local vmfb>"}

调用约定现有 Infer 消息：

    {"params":{"model":"pyannote/segmentation-3.0-f32"},"data":{"capability":"overlap-detection","input":{"audio":<C4 object>}}}

## 本地验收

Windows x64、Kernel 0.1.2、独立 Engine19-Overlap-cccceb36。真实语音样本：Whisper JFK 单独 3s；JFK 与 Mandarin 真实说话音频以 2s 延迟混合，音频量化 PCM16 10s 和 12.8s 两种文件（合成重叠测试，非伪造模型输出）。官方 Pyannote OverlappedSpeechDetection 基准与 Rust IREE 资产经过真实独立 C4/ABI 调用比较，第一次和滚动重建后均通过，所有区间数量及边界相同，最大浮点误差 1.78e-15 秒：

| 音频 | 官方区间数 | 首轮总耗时 ms | 重建后总耗时 ms |
|---|---:|---:|---:|
| 3.0s 单说话人 | 0 | 1579 | 1348 |
| 10s 真实语音混合 | 3 | 824 | 870 |
| 12.8s 多个重叠窗口+补零尾窗 | 3 | 3267 | 3699 |

例如 10s 完整窗输出 [3.21731749,4.40577250]、[5.35653650,7.66553480]、[8.17487267,9.24448217] 秒；12.8s 跨窗融合输出 [3.21731749,4.37181664]、[5.33955857,7.61460102]、[8.08998302,9.26146010]。独立参考脚本实际重跑三个文件并获得相同结果。错误采样率拒绝；三种未声明模式明确拒绝；真实 sent 回执后取消 invocation_abandoned（outcome=unknown，不声称当前同步 native call 瞬时中断），随后请求成功，重建复验成功。真实日志每次有资源 allocated 和 settled，后续正常重新分配，隔离域 detach 完成清单为空且独立域进程退出。没有新 GPU 持有或预测记录，也没有生产切换。耗时记录为指标，没有把固定时间作为功能验收门槛。

    cargo fmt --all
    cargo fmt --manifest-path kernel-domain/Cargo.toml
    cargo test --locked --offline --features audio-cpp
    cargo test --manifest-path kernel-domain/Cargo.toml --locked --offline --features audio-cpp
    cargo clippy --locked --offline --all-targets --features audio-cpp -- -D warnings
    cargo clippy --locked --offline --all-targets -- -D warnings
    cargo clippy --manifest-path kernel-domain/Cargo.toml --locked --offline --all-targets --features audio-cpp -- -D warnings
    cargo clippy --manifest-path kernel-domain/Cargo.toml --locked --offline --all-targets -- -D warnings
    cargo build --manifest-path kernel-domain/Cargo.toml --locked --offline --release --features audio-cpp --all-targets
    python native/pyannote/reference-overlap.py --checkpoint <fixed local pytorch_model.bin> --output <manifest.json> --wrong-rate <incorrect-rate WAV> --sample <name> <16k mono WAV> [--sample ...]
    python kernel-domain/examples/support/issue19_windows.py --runtime <official 0.1.2 runtime directory> --output-parent <isolated directory> --vmfb <locally converted VMFB> --manifest <manifest.json>

环境 LIBCLANG_PATH、ATELIER_NATIVE_BUILD、ATELIER_CLIENT 同现有 pinned Windows 构建。普通测试 11 passed/0 failed/1 ignored，原有 5 个实物硬件依赖的 ignored integration tests 未重复执行，kernel-domain cargo test 通过（无普通 unit）。四组 clippy、release build 通过。真正资产独立 Kernel 验收已执行，不依赖 mock。

原始 JSON SHA256：
- overlap-cpu.stdout 4b11118f58c3c1cd1f838291141840c64587ab681e29ae355437cac86f6d1abc
- overlap-after-restart.stdout 94ad7fe0aa1d6b3b68385208e7994e94b446491bd7f4653ca35c4713715e6120
Source commit: a4cb218b0da80ac25d4e1b8ab28b3f4b617ac2a1.
