# #30 原生推理后端日志接管：开发与本地验收报告

## 交付与架构复审

- 基线：`baf6ae1f160e8e3a207bad6e7abd42d5d6eeab8c`（施工前实际 GitHub main）。
- 实现：`a066f5cb80a0c7dd57ced137aa21cd584c7a56c9`，tree `0f1da0f6761e6037d20148c27ca4446df81b991e`。最终执行制品采用该提交的功能代码，验收之后仅修整测试驱动末尾空行（不改变执行）。
- llama.cpp b6500 的 `llama_log_set`、whisper.cpp v1.9.6 的 `whisper_log_set`、audio.cpp v0.9.9 的 `audiocpp_log_set` 均为已固定的官方 C ABI，且上游实现将 GGML 日志转交同一回调。初始化时注册一次，不恢复 stderr 默认写入、不按关键词解析严重级别。
- 统一内部 Record 保留后端、原生级别、消息；原生 INFO（包括同线程同后端的 CONT 续段）直接丢弃。DEBUG/WARN/ERROR 分别通过官方日志 ABI 透传，CONT 继承实际前一条级别。NONE 与没有可确定前一条的 CONT 无真实严重级别，明确保留原生标识，以 DEBUG 承载（Kernel 无 NONE/CONT 级别），不冒充 WARN/ERROR。前缀只说明真实后端及原生枚举，原始消息正文不改。
- 仅在现有调度 worker 实际处理该次调用时安装线程本地日志接收范围，使用已有 Reporter 的真实 Kernel scope 上报。会话逐次更换，结束后恢复独立范围，不传播/复制自己的因果 ID，不变更调度或并发模式。回调若来自无法携带调用身份的 native worker 则使用无因果上下文的 client handle；不会猜测归属。开机阶段仅在连接尚未就绪时暂存实际非 INFO 日志，启动 hook 一次交付；不创建第二份日志账本、长期缓存、额外线程或协调协议。关闭时先排空原有 worker，再关闭日志 client。
- 不改 29 个公开处理器、资源调度、M3、权重、会话、C4、Web 与 Kernel。IREE 当前集成仅使用 runtime 的状态返回及 tracing，在已固定 runtime C API 和实际适配源码中未发现可用于转交通用级别日志的回调；没有为其另造 stderr 解析器，也未声明 IREE 的非 INFO 回调覆盖。
- 各库在注册回调之前的 DLL 初始化输出、未经过其正式日志回调的直接控制台写入、Kernel 客户端已经失效时的日志，不属于可由此回调正确识别及归属的记录；没有把它们重标、重复输出或冒充可交付事件。

## 环境与命令

HUR Windows x86_64，Windows NT 10.0.26300.0，双 NVIDIA RTX 2000 Ada Generation；Rust 1.97.1。真实 Kernel 0.1.2 原生运行；ABI 保持现有 2.0 契约，构建沿仓库固定 v0.1.1 生成 Rust 声明，链接并运行正式 0.1.2 DLL。Windows 测试脚本不属于业务域编译产物，不引入 Python 运行时。

在仓库根目录，沿用已固定的 native build、音频库、模型权重和 Windows 原生依赖：

```powershell
$env:LIBCLANG_PATH = 'G:/Development/Kernel-010-Integration-20270101/integration-local/native-tools/clang/native'
$env:ATELIER_CLIENT = '<official v0.1.2 release directory>/atelier_client.dll'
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
python -u kernel-domain/examples/support/issue30_windows.py --runtime <official-release-directory> --deployment <test-model-deployment-json> --output-parent <independent-test-output-parent>
git diff origin/main...HEAD --check
```

测试部署参数：Qwen2.5-0.5B-Instruct Q4_K_M、CUDA 单卡；Whisper Tiny.en Q5_1 CPU（输入固定 JFK 11 秒 PCM16）；HTDemucs Q8_0 CUDA（输入固定 1 秒双声道样本）。真实三任务并发使用双卡可用环境；之后已有会话/排队取消验收夹具使用单卡环境以建立确定的队首等待条件；最后只在测试实例用两个独立坏权重文件触发真实后端错误。执行结束后卸载两个测试域，空实例，GPU 回到执行前 107/97 MiB、0% 使用率。未切换或修改 8000 实例。

## 验收结果（2027-01-02）

| 项目 | 结果 |
| --- | --- |
| 单元检查 | 7 pass / 0 fail；包括两独立线程、不同后端、级别、CONT、原生 INFO 过滤与外部线程独立接收 |
| 编译、fmt、clippy（有/无 audio-cpp） | 全部通过 |
| 正常调用三个真实模型 | 3/3 完成。Qwen 返回 4、Whisper 完整 JFK 转录、HTDemucs 四条 352856B 双声道 1s C4 音轨 |
| 并发调用三个真实模型 | 3/3 完成，原始分配至结算记录证明实际执行区间重叠；六条调用的归属和分组独立，无串组 |
| 原生 INFO 与 stderr 误归档 | 0 原生 INFO、0 SUBPROCESS 记录。完整第一轮 QueryLogs 共 806：784 DOMAIN DEBUG、2 DOMAIN WARN、18 DOMAIN INFO（引擎自身业务日志/进度）、2 SUPERVISOR INFO；无下一页 |
| 真实警告 | Qwen 两次 `n_ctx_per_seq(512) < n_ctx_train(32768)` 原生 WARN 保留原级别及各自调用 scope |
| 真实错误 | 独立坏 GGUF 和坏 Whisper 模型，分别保留 3/2 条原生 ERROR，准确对应各自失败回执和真实 cause；不以错误码合成原生日志 |
| 无上下文 | 独立接受探针通过官方 client handle 实际写入一条显式测试标记，QueryLogs 证实 causal 缺失。外部线程实际回调传递路径由线程隔离单元验证；本次真实三模型调用中没有观测到额外无上下文的原生非 INFO 事件，不将该测试标记冒充后端日志 |
| 已有完整 Qwen/Whisper 模式回归 | 29 注册入口，普通/会话，单次/流式，独立上下文，排队/流取消，C4 与进度终态通过 |

首轮验收的 probe 曾将成功的 ABI `ok:null` 写日志返回错误地断言为 true，已修正为检查接受并以实际 QueryLogs 为准；另一次旧取消夹具在双卡允许并行时不能保证第二个标准任务排队，修正验收环境为单卡，未修改调度器行为。两次失败证据保留，最终从新隔离实例完整重跑通过。

未执行：原有 5 个 ignored native/设备专用矩阵（本任务已用上面真实模型和 Kernel 验收日志接管；不重复验证第三方推理算法，未重新验收 IREE/所有 CUDA/Vulkan 组合）；未验证本次无实际发生的原生未知级别。仓库未配置普通远端快速检查，不能声称 CI 通过。

## 原始证据

最终独立实例：`G:\Development\Engine30-Logs-07b1b1a4`，raw JSON/退出记录及正式制品指纹：

| 文件 | SHA-256 |
| --- | --- |
| normal-concurrent.stdout | cceb9a70135bac5b9da3f074640ff82f38febecd86b12c480a3b4322e5bca272 |
| logs.stdout | d23ae3f998ba9c0650b03ea391c4f97127ca358cc746a712f2252eca6056a6bf |
| global-logs.stdout | 0428ece34e8c9edaf5ae51aa968ac4d43aa6b7721c886e038777c3cfdd5ffd0a |
| regression.stdout | 2a5d86462d9a79addb850bd548853a3bd0331c268314b9bd81402039a91434d6 |
| failure.stdout | 059c907969be2d9e4835a611254e95b52327be937de702c568a00edd5a942ba5 |
| error-qwen.stdout | 1bcdf2c6b807fd8ea17eb51c77ea483d407982cfd00c3c5bc2faa6f5c0e9ea25 |
| error-whisper.stdout | af9cc9354c6d8899f72aa1f1e179c5cb4440bedc50d94dc27807573b14cf0d11 |
| domains-after.stdout | fad9a2f6a84d943c76a85aec869d7af42eec9cf1f6efd40d37a7fc42130cafef |
| bin/atelier-kernel.exe | e428043b67979f2ecdd6e4568ce25c4841f44b02c401dd57f6587e75eb39b206 |
| bin/atelier_client.dll | 4628e6199f22a3686d69cd869ec665c626a979cbc7efccb2f8c82cd031892e6a |
| bin/atelier-engines-domain.exe | bf21590655cbd7c334ed685f5f8c20e265209b36847c2b06f52ede75bbadbd77 |
| bin/windows_acceptance.exe | 823b4cac975eb9aba45865b65c6de46764ae86d7040599a043b2137fa66a33bc |

此报告只验证实际接入的原生后端和当前日志契约。未发布、未部署。
