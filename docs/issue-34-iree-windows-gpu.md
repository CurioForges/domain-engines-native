# #34 IREE 原生 Vulkan Windows GPU 资源事实接入

## 职责与实施

- 基线 GitHub main `f9f6f41a07663eb030dc51d46be470a85aa171f3`；已验收源码提交 `b89ada51380af39a8371419feb263acd3f94efda`，tree `36eb63e77ab64bb137d2be53511e23ff84ba7198`。独立修复 #34，为 #18 后续模型资产接入提供实际 GPU 事实。不修改 Kernel、29公开路由、资源调度策略、模型资产或生产实例。
- 保留 IREE 原生 HAL `vulkan://<deviceUUID>` 选择与 `DeviceUse::Execution`。上游固定源码 `runtime/src/iree/hal/drivers/vulkan/vulkan_driver.cc` 以 `VkPhysicalDeviceIDProperties.deviceUUID` 生成路径，使用成熟 `ash` 0.38.0+1.3.281（固定 Cargo.lock，动态使用系统 Vulkan loader）读取实际对应的设备类型和有效单节点 Windows LUID。将 LUID 交给现有 `windows_gpu` 的 D3DKMT 地址解析及现有 DXGI/PDH 专用显存事实提供者；不按硬件名字、enumeration 序号或 Vulkan 单独预算猜测容量，不新建资源缓存。
- 真机首轮发现 NVIDIA 每张真实 GPU 被多个 ICD 重复枚举，UUID/LUID/PCI 和类型完全一致，因此相同事实去重，只有同 UUID 不同权威事实才标记歧义。真正歧义不选卡；保留旧 IREE 直连 HAL 行为，对已证实设备提供真实类型和可用显存。DXGI/PDH 无事实的设备仍无调度事实。Intel 集成显卡被准确识别为 IntegratedGpu，而不是当作 NVIDIA 离散卡。IREE local-task/local-sync CPU 现有契约不变；本工单没有额外 CPU 资源准入需求。
- IREE backend 复用 `Facts::process_bytes`（DXGI QueryVideoMemoryInfo LOCAL current process）进行实际成功装载增量观测；全卡占用仍唯一归 PDH。沿用现有 scheduler 原生 admit/commit/M3 接口，不在 IREE 中维护第二套状态或硬限制运行期显存。#18 将按现有资产契约使用模型真实加载之初的缓存和自然增长；本工单不假称完整模型资产 M3 已执行。

## 本地验收

Windows x86_64 NT 10.0.26300、Rust 1.97.1、既有原生 IREE 3.11/Vulkan 和 GGML CUDA/Vulkan 原生库、audio.cpp v0.9.9 Vulkan。使用原 `tests/fixtures/native_contract.mlir` 的已编译 `target/fixtures/native-contract-vulkan.vmfb`（4个浮点数变换）实现两块 RTX 2000 Ada 的独立实际执行与按设备归属观测；非全模型重测、生产任务未暂停或部署。运行前两卡均有超过 7GiB 可用，不在生产上启动重型模型。结果：

| 事实 | 实际结果 |
|---|---|
| 两张同名离散 GPU | 0000:01:00.0 和 0000:06:00.0 各有唯一 UUID/LUID 与 PCI 对应；每卡 WDDM total 16,899,899,392B (~15.74GiB)，实时 free 正常随系统变化 |
| 其他设备 | Intel UHD Graphics 770 实际 IntegratedGpu，PCI 0000:00:02.0、专用容量134,217,728B；未冒充离散 GPU。CPU HAL 行为保持。 |
| 同一物理卡、跨后端 | IREE、llama.cpp、whisper.cpp、audio.cpp 均按同一 PCI 映射、容量完全一致；可用值各自实际采样，不要求不同时间的占用相同。 |
| 选中 06:00.0 | 4浮点真 Vulkan 输出 `[2,4,6,8]`；process local before 79,691,776B → prepare 82,006,016B（+2,314,240B）→ first run 82,071,552B（实际追加65,536B）→ release 79,691,776B；另一卡四阶段完全不动。 |
| 选中 01:00.0 | 同样的真实结果与实际增量归属，只在01:00.0增长；另一卡基线不动，所有句柄释放后两卡均恢复79,691,776B进程基线。 |
| IREE inventory | 冷启动317.35ms；三次热读取5.74 / 5.85 / 6.76ms（包含实际 HAL 枚举、身份映射、共享实时显存取样，非性能门槛）。 |
| 实际失败定位 | 初次把同 UUID 重复 ICD 误判为歧义，双卡测试真失败；原始 UUID/LUID/PCI 诊断明确相同，修改为一致事实去重、冲突事实不选卡。修复后同真实夹具再次2/2卡验证成功。 |
| 回归 | 9普通单元全部通过（新增两个身份测试，原调度四项保持通过）；fmt、clippy带/不带audio-cpp、两 crate 编译与 release 全部通过；独立真机GPU事实测试1/1、原 windows_native_contract 1/1 (CPU/local-sync/local-task/原生 ABI 接口)。 |

不宣称本工单已验证 #18 的完整业务资产/原生 M3 回填、其他GPU型号或CUDA HAL（既有 IREE accelerated 配置 Vulkan），不重复远端全平台构建。仓库目前无远端 Actions 工作流。未修改生产、内核或其他业务域。

## 命令

```powershell
$env:LIBCLANG_PATH = 'G:/Development/Kernel-010-Integration-20270101/integration-local/native-tools/clang/native'
$env:ATELIER_NATIVE_BUILD = (Resolve-Path target/native/accelerated).Path
$env:ATELIER_CLIENT = '<official v0.1.2 runtime>/atelier_client.dll'
$env:ATELIER_AUDIO_CPP_GPU_LIBS = (Resolve-Path target/audio-cpp-v0.9.9-vulkan/libs).Path
$env:ATELIER_TEST_EXPECT_DISCRETE_GPUS = '2'
cargo test --locked --offline --features audio-cpp --test windows_iree_gpu -- --ignored --nocapture
cargo test --locked --offline --features audio-cpp --test windows_native -- --ignored --nocapture
cargo fmt --all -- --check
cargo fmt --manifest-path kernel-domain/Cargo.toml -- --check
cargo test --locked --offline --features audio-cpp
cargo test --manifest-path kernel-domain/Cargo.toml --locked --offline --features audio-cpp
cargo clippy --locked --offline --all-targets --features audio-cpp -- -D warnings
cargo clippy --manifest-path kernel-domain/Cargo.toml --locked --offline --features audio-cpp --all-targets -- -D warnings
cargo clippy --locked --offline --all-targets -- -D warnings
cargo clippy --manifest-path kernel-domain/Cargo.toml --locked --offline --all-targets -- -D warnings
cargo build --manifest-path kernel-domain/Cargo.toml --locked --offline --release --features audio-cpp --all-targets
git diff origin/main...HEAD --check
```

## 原始证据

本机独立记录于 `target/issue34-resource-facts`，真实结果及首轮失败/原生诊断保留，不重复计数。

| 原始证据 | SHA256 |
|---|---|
| native-resource.log | d589fba5ba84425f44adb58ddfe616d180bb82cb253dbd12bdbb5cc8dd938c97 |
| identity-diag.log | 2ffd1ea6baae6e382ecc16cc10b5a7fbf0a16e0af849c90204b49d382b61581d |
| native-resource-v2.log | 9b56b96d28d4f933369a63593dc1c6f502d9950a22c0eab8f32cc43aa8a2f30a |
| native-resource-final.log | 22265a0eeb87e2dca8ce6c2670d33609b86af621d2db231195b078e57556758e |
| checks.log | 31a87749fbfd8e7faf675057464c879857307b950d1badc39e59001e5e21aeaa |
| native-regression.log | 3a268eb103bc7c670f1b6a35eae09e2c9c3693dbb0bc53601a00a861613dd7ec |
| native-contract-vulkan.vmfb | f6c067b67ab6071c330f5bdf3a823bd0512121a596c927b3f0164c8fe9c34cd9 |
