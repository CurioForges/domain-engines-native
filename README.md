# domain-engines-native
Atelier next-generation native engine domain, independent Windows-first model-asset runtime


## 2027-01-01 16:21 业主最终定案：Rust 主体 + 原生 C ABI

新引擎域使用 Rust 实现。推理库直接接入成熟原生后端提供的 C ABI（仅确有原生接口缺口时使用必要且最薄的 C/C++ ABI 桥接），不以 Python 或其第三方 Python 封装作为运行时，不引入中间进程或通用张量协议。Rust 持有和管理原生资源句柄，按实际后端线程安全契约管理所有权、生命周期和线程间调用，不假定 FFI 天然线程安全。三个模块独立职责，#3 → #4 → #5 逐项实施及验收；Windows x86_64，当前只实施 #3，不接内核、不迁移旧生产域、不重复验收上游算法。

已关闭 Python PR6，PR7 已回滚 Python PR2；新主干 1f6d091，仅 README，无应用源码。重新从零建立，不复用 Python 或旧引擎域实现。原总纲中的业务处理器及资源模式设计仍有效；此前 Python 验收不构成现行 Rust 实现证据。

## 模块一的 Rust 入口

调用方通过 `Registry::with_builtins()` 打开随构建产出的三个原生后端。新增后端实现 `Backend`、`Loaded`、`Execution` 并调用 `Registry::register`。调用顺序为 `description` 和 `devices`，随后 `load`、`facts`、`prepare`、`execute`。`Load` 与 `Prepare` 接受调用方已选设备及原生选项。装载方式、选择阶段、设备选择范围、分片方式及进度/停止作为对内契约的一部分提供。运行时选项和调用值由各后端模块定义，通过 `Any` 透传，例如 `llama::Input`、`whisper::Input` 和 `iree::Call`。

| 后端 | 原生资源及操作 | 精度、进度及停止 |
| --- | --- | --- |
| llama.cpp | GGUF 路径或有序分片路径 → 权重或词表 → context。保留原生 batch、token ID、logits、token/sequence embeddings 和逐步采样。显式 GPU 集合可配置按层或按行分片。 | 权重精度由 GGUF 决定，context 可选 K/V 存储类型。带权重装载报告原生比例并可停止，decode 的原生停止仅适用于 CPU，停止后可能保留已处理的 context memory。 |
| whisper.cpp | 支持文件和原生模型字节装载，随后独立创建 decoder state。接收 16 kHz 单声道 f32 PCM，返回原生语言 ID、10 ms 时间刻度、segment 和 token 数据。原生单 GPU 选择可伴随 CPU 运算或回退。 | 权重存储类型由模型决定。full 调用有原生进度和 segment 回调，可在编码/解码阶段边界停止。模型装载进度、装载停止和多卡分片均不支持。 |
| IREE | VMFB 文件或字节 → VM module → 选定 HAL 设备上的 session。导出原生函数名和调用约定，传入 VM 标量或 HAL buffer view。结果可保留为同设备的原生 buffer view，或显式读取字节。 | 编译产物确定执行精度。此适配提供同步调用，装载和调用无进度或停止接口，动态精度转换和运行时权重分片均不支持。 |

设备列表来自 GGML 或 IREE HAL。GGML 设备选择符只在对应后端的当前注册表有效。IREE 使用驱动及原生设备路径，并可同时报告不可用驱动和可用设备。IREE 的通用设备枚举无容量和可用字节字段。资源和显存未知值用 `None` 表示。

Windows 上，GGML 的 CUDA/Vulkan 等设备由同一 WDDM 事实接口提供专用显存总量及实际可用量：DXGI DedicatedVideoMemory、PCI/LUID 唯一对应、PDH Dedicated Usage。资源调度直接消费这一实时事实；共享内存不计入专用显存。查询句柄由后端本身持有，随其释放，不缓存显存占用。

audio.cpp 通过 Cargo 的 `audio-cpp` 特性启用，并由内部调用方显式注册。固定版本、Windows 实测及支持范围见 [#12 audio.cpp 后端](docs/issue-12-audio-cpp.md)。

权重、执行状态、VM module、session 和 buffer view 由 Rust 所有。依赖资源由句柄持有至最后一次使用，执行入口通过 `&mut self` 串行访问同一 context/state/session。原生资源不跨 Rust 线程移动，`StopToken` 可从其他线程发出停止请求。GGML 两套 DLL import 名独立。进程持有已初始化的 GGML 动态库，装载与会写全局状态的初始化和普通调用互斥。回调同步交付原生事件，回调必须返回后调用才能继续。

## 模块二的 Rust 入口

`assets::Scheduler` 接收模型资产和部署可用的设备方案，使用原生后端的实时资源事实取得执行租用。开发接口、支持边界和 Windows 实测见 [#4 模型资产与资源调度](docs/issue-4-model-assets.md)。

## 模块三的 Kernel 入口

`kernel-domain` 通过官方生成的 Rust C ABI 绑定运行 `engines` 域。Windows 构建、部署配置、公开入口验收命令和已知阻塞见 [#5 实施与本地验收报告](docs/issue-5-kernel-processors.md)。

多语言语音转录的 `whisper/large-v3-q5_0` 部署配置、权重及复验步骤见 [#11 Whisper Large-v3 验收报告](docs/issue-11-whisper-large-v3.md)。

## Windows x86_64 构建

在 x64 Visual Studio Developer PowerShell 7 中运行。需要 Rust MSVC 工具链、CMake、Ninja 和 LLVM 的 `libclang.dll`。如 LLVM 未在搜索路径上，把 `LIBCLANG_PATH` 设为其目录。Cargo 生成与固定头文件匹配的 C ABI 绑定。项目直接使用 llama.cpp/whisper.cpp DLL 和 IREE 的静态运行库。

| 源码 | 版本 | 固定提交 |
| --- | --- | --- |
| llama.cpp | `b6500` | `a7a98e0fffed794396b3fbad4dcdbbc184963645` |
| whisper.cpp | `v1.9.6` | `96ec4d9823e9d0211944172da35f9f29134af990` |
| IREE | `v3.11.0` | `e4a3b0405d7d23554da26403658d0e8c3c5ecf25` |

```powershell
New-Item -ItemType Directory -Force target/upstream, target/fixtures | Out-Null
git clone --depth 1 --branch b6500 https://github.com/ggml-org/llama.cpp.git target/upstream/llama
git clone --depth 1 --branch v1.9.6 https://github.com/ggml-org/whisper.cpp.git target/upstream/whisper
git clone --depth 1 --branch v3.11.0 https://github.com/iree-org/iree.git target/upstream/iree
git -C target/upstream/iree submodule update --init --depth 1 -- third_party/flatcc third_party/printf third_party/benchmark
./native/build-windows.ps1 -CMake (Get-Command cmake).Source -Ninja (Get-Command ninja).Source
cargo build --locked
```

CUDA 和 Vulkan 构建使用同一脚本。下例是 CUDA 13.2 和 Ada 架构。使用本机构建所匹配的 CUDA 运行库 DLL，供系统装载器解析依赖。

```powershell
git -C target/upstream/iree submodule update --init --depth 1 -- third_party/vulkan_headers
./native/build-windows.ps1 -CMake (Get-Command cmake).Source -Ninja (Get-Command ninja).Source -Cuda -CudaArchitectures 89 -Vulkan
$cudaBin = Join-Path $env:CUDA_PATH 'bin/x64'
foreach ($engine in 'llama', 'whisper') {
    foreach ($dll in 'cudart64_13.dll', 'cublas64_13.dll', 'cublasLt64_13.dll') {
        Copy-Item -LiteralPath (Join-Path $cudaBin $dll) -Destination "target/native/accelerated/$engine/bin"
    }
}
$env:ATELIER_NATIVE_BUILD = (Resolve-Path target/native/accelerated).Path
cargo build --locked
```

## Windows 原生契约验收

测试使用测试权重、whisper.cpp 随附的 16 kHz PCM 语音及本仓库的 MLIR fixture。IREE 编译器只在制作 VMFB 时运行。Windows 发行包可解压后直接运行其中的 `iree-compile.exe`。

```powershell
curl.exe -fLsS https://huggingface.co/ggml-org/models-moved/resolve/main/tinyllamas/stories260K.gguf -o target/fixtures/stories260K.gguf
curl.exe -fLsS https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.en-q5_1.bin -o target/fixtures/ggml-tiny.en-q5_1.bin
$compilerAsset = 'iree_base_compiler-3.11.0rc20260316-cp311-cp311-win_amd64.whl'
curl.exe -fLsS "https://github.com/iree-org/iree/releases/download/v3.11.0/$compilerAsset" -o target/fixtures/iree-compiler.zip
Expand-Archive target/fixtures/iree-compiler.zip target/fixtures/iree-compiler -Force
$compiler = (Resolve-Path target/fixtures/iree-compiler/iree/compiler/_mlir_libs/iree-compile.exe).Path
& $compiler tests/fixtures/native_contract.mlir --iree-hal-target-backends=llvm-cpu --iree-llvmcpu-target-cpu=generic -o target/fixtures/native-contract.vmfb
cargo fmt --all -- --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --release --locked --test windows_native -- --ignored --nocapture
```

显式 GGUF 分片及多语言 Whisper 用例额外需要如下 fixture。运行扩展验收前在 CPU 构建下清除 `ATELIER_NATIVE_BUILD`，或指定目标构建的根目录。

```powershell
curl.exe -fLsS https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny-q5_1.bin -o target/fixtures/ggml-tiny-q5_1.bin
cmake -S target/upstream/llama -B target/fixture-tools/llama -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_TRY_COMPILE_CONFIGURATION=Release -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_COMMON=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DBUILD_SHARED_LIBS=OFF
cmake --build target/fixture-tools/llama --target llama-gguf-split --parallel 6
./target/fixture-tools/llama/bin/llama-gguf-split.exe --split --split-max-tensors 16 target/fixtures/stories260K.gguf target/fixtures/stories-split
$env:ATELIER_TEST_EXTENDED = '1'
cargo test --release --locked --test windows_native -- --ignored --nocapture
```

CUDA/Vulkan 用例如下。原生日志可用于核对设备驻留和实际装载。

```powershell
& $compiler tests/fixtures/native_contract.mlir --iree-hal-target-backends=vulkan-spirv -o target/fixtures/native-contract-vulkan.vmfb
$env:ATELIER_NATIVE_BUILD = (Resolve-Path target/native/accelerated).Path
$env:ATELIER_TEST_GPU = '1'
cargo test --release --locked --test windows_native -- --ignored --nocapture
```

## 本地验收记录

Windows 11 26H2 x86_64（26300.10251），Core i5-13600K（20 个逻辑处理器），两张 NVIDIA RTX 2000 Ada Generation（各 16,380 MiB，驱动 621.47）和 Intel UHD Graphics 770。构建使用 Rust/Cargo 1.97.1、MSVC 19.50.35721、Windows SDK 10.0.26100.0、CMake 4.1.1-msvc1、libclang 18.1.1、CUDA 13.2.51。VMFB 由 IREE 3.11.0rc20260316 编译。

- CPU Release 套件通过，1 个集成用例。开启 `ATELIER_TEST_EXTENDED=1`，运行 `cargo test --release --locked --offline --test windows_native -- --ignored --nocapture`。同一进程验证三个固定版本后端。
- CUDA/Vulkan Release 套件通过，1 个集成用例。指定 `ATELIER_NATIVE_BUILD=target/native/accelerated`，同时开启 `ATELIER_TEST_EXTENDED=1` 和 `ATELIER_TEST_GPU=1`，运行同一命令。
- llama.cpp 验证 CPU 设备及原生内存事实、GGUF 装载进度和装载取消、三文件显式分片装载、F32 K/V、tokenize、decode、逐步采样、token piece、逐 token embeddings。跨线程停止得到原生 decode 返回码 2。验证停止后释放并重载，以及原生装载错误。
- Whisper 验证文件和内存模型装载、独立 decoder state、原生进度、增量 segment 和最终输出对应、编码阶段停止、停止后释放重载、模型装载错误和英语模型拒绝翻译。多语言 tiny 模型通过原生语言检测及翻译执行。
- IREE 验证 `local-sync`、`local-task`、VMFB 导出自描述、VM 标量、HAL 上传与下载、设备缓冲区回传、会话句柄移除后的输出读取，以及非法 VMFB、找不到导出函数和不支持停止的错误。
- CUDA 日志确认 llama.cpp 的按层分片在 CUDA0 和 CUDA1 都有权重缓冲区，按行分片使用原生 Split 缓冲区，两种模式都完成了 decode。Whisper 在两张卡上分别装载权重并运行转写。每张卡的可用显存从 16,012,804,096 字节降到 15,729,688,576 字节，释放执行句柄后回升至 16,002,318,336 字节。余下的 10 MiB 差值未归因。
- Vulkan 日志确认 IREE 分别在 Intel UHD 770 和两张 NVIDIA RTX 2000 Ada Generation 上创建 session 并调用 VMFB。以原生 URI 合并同一驱动报告的重复设备。
- 初次 GPU 验收识别到 whisper.cpp v1.7.6 在选择 CUDA1 时仍会将权重放在 CUDA0，随后原生库中止。最终固定到上游 v1.9.6，其权重和执行状态都使用已选设备，两张卡均通过实测。上游源码保持原样。
- `cargo fmt --all -- --check`、`cargo clippy --locked --offline --all-targets -- -D warnings` 和 `cargo test --locked --offline` 均通过。原生集成用例由上述 Release 命令显式启用。

自研实体行按物理行统计，运行库 Rust 2,631 行，构建与清单 163 行，测试与 MLIR fixture 795 行。仓库提交的第三方源码为 0 行。实际使用的外部源码树按 C/C++/CUDA/汇编源及头文件统计如下，数字包含这些目录内未编入产物的文件。

| 上游源码目录 | 文件数 | 物理行 |
| --- | ---: | ---: |
| llama.cpp 的 `src`、`include`、`ggml` | 456 | 227,670 |
| whisper.cpp 的 `src`、`include`、`ggml` | 996 | 472,774 |
| IREE 的 `runtime/src` | 1,438 | 442,142 |
| IREE 固定的 flatcc、printf、Vulkan-Headers 和 benchmark 相关目录 | 261 | 359,983 |

未执行的验收包括 llama.cpp encoder、池化或排名 embeddings、锁页和其他 K/V 精度组合，whisper.cpp 的集成显卡后端，以及 IREE 除 I32 标量和 F32 buffer view 外的类型组合。当前平台为 Windows x86_64。算法正确性、推理性能、模型资产调度和公开处理器契约属于各自的验收范围。
