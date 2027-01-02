# #40 原生说话人编码器加载准入（Windows）

关联 #21 / PR39。本次修复原生库本身的装载阶段，保持原业务接口、引擎域资源调度、内核 ABI、模型权重和推理算法不变。原 PR41 草稿第一次尝试把原有绑定/上传从 `run` 移到原生 `prepare`，真实 C ABI 探测证明仍无法解决：当前 Rust `Loaded::prepare` 调 C ABI `audiocpp_session_create`，而 `audiocpp_session_run` 在 run 之前才调用 C++ `prepare`（以实际输入尺寸准备）。因此最终将与请求无关的权重装载移到已有 `Session` 构造函数中，在选择物理设备时完成一次绑定及上传，删除 `run` 的 lazy block；权重、encoder、allocator 继续由原 Session 拥有并释放。共享的 RedimNet 分支也沿用同一个构造生命周期；当前生产未接入 RedimNet，本轮没有其真实权重验收。源码变更 9+/9-。没有提前推理、没有调用假音频、不新增资源缓存，不修改 Rust/Kernel/调度层。请求相关 graph allocation 保持推理阶段；不把显存增长上限锁死为初载值。

## 依赖和构建

- audio.cpp 上游 v0.9.9 `488cdc6f4b2e16ce01f000c5d93e717e70c0ff76`，固定同一源：[speaker encoder session](https://github.com/0xShug0/audio.cpp/blob/488cdc6f4b2e16ce01f000c5d93e717e70c0ff76/src/community_models/speaker_encoders/session.cpp)。核实上游 0.9.10-preview 与主线 `e1f9ed3a9437c6c9ed3fc576aae2b73c4397d0f5` 仍采用 lazy upload。不变更上游许可或注册目录。正式补丁见 [speaker-encoder-prepare.patch](../native/audio-cpp/speaker-encoder-prepare.patch)。
- HUR Windows x64 / MSVC 19.40.33821.0 / CUDA Toolkit 13.2.51 / SM89，完整 `AUDIOCPP_MODEL_SET=full` C ABI 及 GGML 动态 CPU/CUDA 构建。官方 v0.9.9 CUDA13.3 二进制不覆盖、不混用 GGML DLL。先全量 1779 个构建步骤完成，随后仅增量修正版本标识与 speaker 初始化源文件、链接。实际 `AUDIOCPP_VERSION=v0.9.9-atelier-prepare`。使用本机独立 `G:/Development/acpp-load-v099/build-admission-cuda`。
- 在 x64 Developer PowerShell（`-vcvars_ver=14.40`）执行：`native/audio-cpp/build-speaker-prepare-windows.ps1 -Source <clean pinned checkout> -Build <isolated build> -CudaRoot <CUDA v13.2> -CMake <VS CMake> -Ninja <VS Ninja> -CudaArchitectures 89 -Jobs 8`。脚本仅应用精确补丁，保留完整上游模型组合；启用 C ABI；不构建未使用的 native model manager/CLI。使用该构建 `bin` 的 DLL 和匹配 Toolkit `cudart64_13.dll/cublas64_13.dll/cublasLt64_13.dll/cufft64_12.dll`，测试 bundle `G:/Development/acpp-load-v099/bundle-libs`。没有发布或部署制品。
- 关键 SHA-256：`audiocpp.dll` 600aff4bb458af372843016e753d871166fbf41995978d6bc2df858cc8e5e144；`ggml-cuda.dll` 2c4b671125061ef5a4b5ec2d3ac27332ebc87e7dc68d7d080bb2fc90753b2fcb；`ggml.dll` a0317a9219ad7fa602fddf65dcac7a6a91a6949fb38e89dc1c78646002125e8f；`ggml-base.dll` f491cf513163b6a33f5d3a49fdc93b8dabe235366d8e606becfbb85f0abe284f；最终补丁 367a87220b02acb59415897475e923b7855dbc29012b46f2c06361bc8a85e0e8。

## #21 真实加载 / 调度实证

固定原 WeSpeaker F32 GGUF（SHA 33d838bfaf023b980e93ad898b51f98c4dc51e59dc1a40b11c23449310a693b3），既有直接 C ABI probe：`LOAD 4.3208ms` → `wespeaker.buffer_mb 25.291748046875`, `buffer_name CUDA0` → `PREPARE 17.5256ms` → 3/10/12.8 秒输入实际原始 F32 向量。三个向量与未补丁同权重、同真实 CUDA 测试样本逐值完全相等（max abs 0.0）。源代码与实际日志支持权重上传先于 Rust prepare 返回。Graph 运算仍发生在后续 `run`，不生成或缓存模型实例。

使用 PR39 既有 `issue21_windows.py`（提交 9b09a50）直接替换依赖制品路径运行真实官方 Kernel 0.1.2 独立实例 `Engine21-WeSpeaker-b1efa122`，exit 0：

| 项 | 结果 |
|---|---|
| 真实首次准入 `observed_bytes` | 27,262,976 bytes (26 MiB)，非估算；`predicted_bytes=null` |
| 后续调用及重建 | 两轮之后实际观测和预测均为 27,262,976 bytes；正式 `gpu-initial-load-v1` 一条，前后 record 及内容完全相等 |
| 3/10/12.8 秒输入两轮真实端到端 | 510/103/108ms、489/98/113ms |
| 样本原始参考一致性 | 最低 dot 0.9999967637，最大绝对差 0.00048121065，256 维 L2 norm≈1 |
| 4 个有序片段批次 | 193/193ms，重复输入输出完全对应 |
| 已存在调用契约 | 未声明会话/流式拒绝，取消后续调用成功、settled 日志可见；29 个入口，实例清理后域为空 |

上述时间为实测记录，不作功能门禁。该初载值仅对应本次 GPU/配置/制品，原子提交现有正式表，既有实际资源准入/动态增长机制不变。原失败轮次用了真正但异步的准备语义；最终不再要求应用方模拟一次推理。真实输出文件 `wespeaker-cuda.stdout` SHA 4f88bedf354c4431856a662669eb5d5ecad5abef72f3fe67627ee0fdd15290f2；`wespeaker-after-restart.stdout` SHA b768c12f65d0162fbe90cf4038e4dbefe547b470b7710738857b01574f76e4ef；直接 native log SHA 5d36a38ca9abca99d6550d0e2568fac3ae5070f9c7b65eee8d4fcad7cdcf6b60。HUR `G:/Development/acpp-load-{build,constructor,native-final,kernel-acceptance}.log` 保留；原始基线向量已留存于 prepatch-baseline。直接探针第一次使用 G:/Development 下新临时输出目录时存在权限拒绝；仅改用既有已授权独立测试目录完成，不改变 ACL、驱动或生产环境。

## 责任边界

Native weight store 创建失败仍由原生 C ABI 返回真实错误，外层不应将未知错误当成显存不足。PR39 后续审查可沿用现有精准 `session_runtime_detail` 机制将原生明确的 `failed to allocate wespeaker backend weight buffer` 映射为已有 `ResourceUnavailable`，不得增加另一套资源状态或盲目重试。此次不修改 PR39 的业务适配器，不声称已测物理 OOM、另一套平台/所有未部署模型。

## 已接入音频资产实际回归（同一制品）

使用 PR39 工作树真实 Windows release engine/acceptance probe，复用已验收 `issue14_windows.py`、`issue15_windows.py`、`issue20_windows.py`。前两个仅在本地临时验收脚本副本替换 `native_libs` 为本次 `bundle-libs`；第三个直接传入 `--libs`，输入及验收断言均不变。三个独立 Kernel 官方0.1.2 测试全部 exit 0（0/0/0），不以时间判断通过，未切生产。

| 实际资产 | 结果 |
|---|---|
| #13 HTDemucs | 4+4 真实正式 C4 stems，queued cancel 与重建恢复通过；真实初载 545259520 bytes |
| #14 MossFormer2 | CUDA mono/stereo 两轮、CPU mono/stereo、C4 wav/元数据、实际 GPU 缓存恢复通过；真实初载 224395264 bytes，正式记录前后相等 |
| #15 IndexTTS2.5 | 真正普通/独立情绪/流式返回（2片段），取消、后续调用、同配置重建均通过；真实初载与恢复预测 2711617536 bytes，正式记录相等 |
| #20 Nemotron3 | 3/10/12.8s 两轮真实 C4 原始概率向量及区间一致，最大边界差10ms；两块 GPU 均真实初载199229440 bytes，重建复用缓存、取消和复验通过 |

独立实例 `Engine14-MossFormer2-1bc7f061`、`Engine15-IndexTTS25-68005e79`、`Engine20-Nemotron-57a1704a` 清理后 domains[] 全空。测试完成抽样 GPU0/1 显存101/89 MiB，utilization 0/0%。不外推未来其他模型。原始本地日志：

- `G:/Development/acpp-load-regression14.log`: SHA256 20738dcbc6e80d1d04d67646f782683094e80a81e7b2ae862848ba47601ba40d
- `G:/Development/acpp-load-regression15.log`: SHA256 c3a9125ebacefe22da3c2091645a9ab064cb1870b8d8b95f0bf8c6cc3d758795
- `G:/Development/acpp-load-regression20.log`: SHA256 053279c5548ee042e3218bff0a0b6d06d35e1248f6245a5d039dd12619f35bef

PowerShell 官方 AST 解析无错误、精确源 patch diff 一致与 reverse --check、源码和仓库 Git diff --check 均通过。原生完整 CUDA 构建及最终增量链接均成功。Rust 源及公开处理器契约未改，未重复全套无关硬件/上游测试；本次输出为源码补丁、可复现构建脚本、真实验收证据，并非正式发布授权。
