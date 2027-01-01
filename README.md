# Atelier 原生引擎域

独立仓库的第一阶段。支持 Windows x86_64。本地入口为 `native_engines.Engine.execute`，公开消息字段和内核注册留待后续契约评审。[工单 #1](https://github.com/CurioForges/domain-engines-native/issues/1)

## 本地执行契约

| 固定入口 | 能力选择 | 当前可绑定的原生操作 |
| --- | --- | --- |
| `text` | `generate`（含翻译）、`understand` | llama.cpp 补全，输入 prompt 或 token ID，输出补全对象或增量 |
| `audio` | `generate`、`understand` | whisper.cpp 的 `understand`，输入 C4 文件对象或 16 kHz 单声道 PCM，输出带时间戳的文本段 |
| `image` | `generate`、`understand` | 待绑定图像模型 |
| `video` | `generate`、`understand` | 待绑定视频模型 |
| `multimodal_vector` | `embed` | llama.cpp 文本向量，其他模态待绑定 |
| `multimodal_language` | `interact` | 待绑定联合语义模型 |
| `inference` | `infer` | 由资产选择 llama.cpp、whisper.cpp 或 IREE 原生单元，输入、参数和输出沿用各后端语义 |

`Request` 通过 `model` 指定资产。每个资产绑定固定入口、能力、后端原生单元和加载参数。`Engine.describe(model)` 列出绑定、输入输出、支持的模式、模型参数和进度／停止语义。未绑定的能力、未声明的参数和不支持的结果模式报 `Unsupported`。标准入口使用的名称与字段属于本地开发契约。

- 处理器集合在 `processors.py` 中定义。C4 文件对象保留 `owner`、`virtual_path`、`access_path` 和元数据。whisper.cpp 适配层将 `access_path` 交给 FFmpeg。媒体输出的 C4 发布随具体媒体生成资产和内核接入验证。
- 资产调度在 `assets.py` 中绑定能力、加载并持有资源。普通调用结束即释放。会话用 `open_session` 持有模型资源，同一会话内串行使用原生计算上下文。调用方关闭或失效时调用 `Session.close()`，活动调用收到停止信号，原生调用退出后释放资源。
- `backends/contract.py` 提供内部适配契约。将实现 `describe`、`devices` 和 `load` 的后端注册到 `Engine`，由后端持有 `execute` 和 `close` 的原生句柄。IREE 参数档案在 VM 模块实例化前装载，按指定 HAL 设备执行。llama.cpp 使用上游参数选择 GGUF、KV 精度、GPU offload 和分片，由其释放模型、上下文及其设备权重。whisper.cpp 使用 CPU 绑定。
- 单次调用返回一次结果。流式调用通过同步消费回调交付有序增量，回调退出后继续执行，回调失败即终止本次交付。llama.cpp 在采样点检查停止。whisper.cpp 执行原生解码中止回调并报告原生进度。IREE 的同步调用在返回后响应停止。设备枚举通过 `Engine.devices(model)` 按需触发。当前换卡或改变精度需要以对应资产重新装载。

已核对 Kernel #55 及当前 C ABI。将来由 Kernel 的 `interaction_mode` 和 `result_mode` 注册声明选择模式，由 `session_id` 对应引擎资源持有边界。消息取消映射到调用的取消信号，会话销毁映射到资源租约关闭，流式增量映射到 `atelier_emit`，返回值对应一次终态。C4 的内核侧发布与回执按其自身契约处理。[Kernel #55](https://github.com/CurioForges/Kernel/issues/55) · [C ABI](https://github.com/CurioForges/Kernel/blob/master/docs/current/protocol/CLIENT_ABI.md#requests-and-delivery) · [C4 原生文件访问](https://github.com/CurioForges/Kernel/blob/master/docs/current/capabilities/native-c4.md)

## Windows 本地运行

需要 CPython 3.12 x64。以 C4 媒体文件作为音频输入时，`ffmpeg.exe` 需在 PATH 中。

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe --only-binary :all: -r requirements-windows.txt
```

```python
from pathlib import Path

from native_engines import Asset, Engine, Operation, Processor, Request, ResultMode
from native_engines.backends.llama import LlamaBackend

text = Operation(Processor.TEXT, "generate")
asset = Asset("stories", "llama", Path(".work/models/stories15M-q4_0.gguf"), {text: "completion"})
engine = Engine({"llama": LlamaBackend()}, [asset])
request = Request("stories", "generate", "Once upon a time", {"max_tokens": 8})

with engine.open_session("stories") as session:
    engine.execute(
        Processor.TEXT, request, session=session,
        result_mode=ResultMode.STREAM, emit=lambda chunk: print(chunk["choices"][0]["text"], end=""),
    )
```

## 本地验收

在仓库根目录准备小型上游权重和 Windows SAPI 生成的英文语音。IREE 编译器仅用于生成验收用 VM 模块，运行时只需已安装的 IREE runtime。

```powershell
New-Item -ItemType Directory -Force .work/models | Out-Null
curl.exe -fL https://huggingface.co/ggml-org/tiny-llamas/resolve/main/stories15M-q4_0.gguf -o .work/models/stories15M-q4_0.gguf
curl.exe -fL https://huggingface.co/ggml-org/tiny-llamas/resolve/main/stories260K.gguf -o .work/models/stories260K.gguf
curl.exe -fL https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.en.bin -o .work/models/ggml-tiny.en.bin
$voice = New-Object -ComObject SAPI.SpVoice
$audio = New-Object -ComObject SAPI.SpFileStream
$audio.Open((Join-Path $PWD '.work/models/speech.wav'), 3)
$voice.AudioOutputStream = $audio
$null = $voice.Speak('The native engine is reading an audio file. This short recording checks the interface.')
$audio.Close()
uv pip install --python .venv\Scripts\python.exe --only-binary :all: iree-base-compiler==3.12.0
.venv\Scripts\python.exe -m unittest discover -v -s tests
```

两张计算能力 8.9 的 CUDA 卡可通过同一套测试验证 IREE 的按资产选卡。

```powershell
$env:NATIVE_ENGINE_TEST_CUDA = '1'
.venv\Scripts\python.exe -m unittest discover -v -s tests
```

llama.cpp 的双卡验收使用配有两张 CUDA 卡及匹配运行库的环境。`tests.gpu_placement` 通过资产配置请求双卡分片及 F32 KV，使用后端日志和设备枚举确认设备放置，在关闭租约后执行 CPU 资产。日志保留每卡设备缓冲区和 KV 类型证据。在本机，官方 CUDA 11.8 wheel 的计算上下文初始化触发非法指令，因此用上游原版源码构建 CUDA 13.2 版本。

```powershell
# 在已加载 x64 MSVC 环境的 Developer PowerShell 中执行。
uv venv --python 3.12 .work/cuda-venv
git clone --branch v0.3.37 --depth 1 --recurse-submodules --shallow-submodules https://github.com/abetlen/llama-cpp-python.git .work/llama-cpp-python
uv pip install --python .work\cuda-venv\Scripts\python.exe 'cmake>=4.2' ninja 'scikit-build-core[pyproject]' numpy==2.2.6
$env:CUDA_PATH = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2'
$env:CUDACXX = Join-Path $env:CUDA_PATH 'bin\nvcc.exe'
$env:PATH = "$(Join-Path $PWD '.work/cuda-venv/Scripts');$env:CUDA_PATH\bin;$env:PATH"
$env:CMAKE_GENERATOR = 'Ninja'
$env:CMAKE_ARGS = '-DGGML_CUDA=ON -DGGML_NATIVE=OFF -DGGML_AVX512=OFF -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release -DCMAKE_TRY_COMPILE_CONFIGURATION=Release'
uv pip install --python .work\cuda-venv\Scripts\python.exe --no-build-isolation .work/llama-cpp-python
.work\cuda-venv\Scripts\python.exe -m tests.gpu_placement
```

上游依赖以独立 wheel 或系统工具交付。仓库从 README 基线开始，只跟踪本地适配、调度、测试及说明。[llama-cpp-python](https://github.com/abetlen/llama-cpp-python) · [pywhispercpp](https://github.com/absadiki/pywhispercpp) · [IREE Python bindings](https://iree.dev/reference/bindings/python/)

## 后续三个模块施工

原生底座已验收（PR #2）。依照业主确认的边界逐项推进：

1. [模块一：原生推理后端适配与统一对内契约](https://github.com/CurioForges/domain-engines-native/issues/3)
2. [模块二：模型资产、动态资源调度及生命周期](https://github.com/CurioForges/domain-engines-native/issues/4)
3. [模块三：七个处理器公开契约与原生内核接入](https://github.com/CurioForges/domain-engines-native/issues/5)

后端提供原生调用和资源事实；模型资产与调度消费这些事实、决定资源配置和生命周期；处理器按公开契约使用模型资产。各模块不重复维护其他模块或内核权威状态，按实际验收逐项交付。
