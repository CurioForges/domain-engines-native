# 七种推理业务公开契约 · 已审定

基线为引擎域 main `58b1ebc78d08a9ebea0ad955948484d819b591b9`、草稿 PR #9 `29e9b904659a7345f86e9de81d7cd9328ebbd6ab` 和 Kernel v0.1.1 `e9847f068da75fed5a5fe009d73202c75ea8a3ad`。按业主最新资源规则和 22:49 会话定案拟定。本文件记录 #5 顶部 04:07 决定，供 #4 对接。 [总纲 #1](https://github.com/CurioForges/domain-engines-native/issues/1) · [调度 #4](https://github.com/CurioForges/domain-engines-native/issues/4) · [公开契约 #5](https://github.com/CurioForges/domain-engines-native/issues/5)

[JSON 审查稿](issue-5-contract-review.json) 含完整的 `params.handlers`、29 个名字、请求与结果 schema、七个流式 chunk schema 在两种会话维度下的注册及逐路示例。示例的模型标识和文件对象用于审查 schema。当前草稿的模型目录为空。

## 29 个注册项

定案域名 `engines`、处理器版本 `1`。表中的名字是注册 `name`，调用目标是 `engines.<name>`。前七行每项固定 `message_type=Infer`，共享所在行的业务语义。取消的 `message_type=CancelQueued`。

| 业务 | ordinary / single | ordinary / stream | session / single | session / stream |
| --- | --- | --- | --- | --- |
| 文本 | `text-ordinary-single` | `text-ordinary-stream` | `text-session-single` | `text-session-stream` |
| 音频 | `audio-ordinary-single` | `audio-ordinary-stream` | `audio-session-single` | `audio-session-stream` |
| 图像 | `image-ordinary-single` | `image-ordinary-stream` | `image-session-single` | `image-session-stream` |
| 视频 | `video-ordinary-single` | `video-ordinary-stream` | `video-session-single` | `video-session-stream` |
| 全模态向量 | `multimodal-vector-ordinary-single` | `multimodal-vector-ordinary-stream` | `multimodal-vector-session-single` | `multimodal-vector-session-stream` |
| 全模态语言 | `multimodal-language-ordinary-single` | `multimodal-language-ordinary-stream` | `multimodal-language-session-single` | `multimodal-language-session-stream` |
| 通用推理 | `{capability,input}`，资产为能力声明业务输入 schema。 | `{capability,result}`，业务结果由该资产能力 schema 解释。 | `{capability,chunk}` → `{capability,result}`，仅有真正业务增量的资产声明 chunk schema。 |
| 排队取消 | `cancel-queued` | — | — | — |

**内核确定的字段。** 每项用官方生成的 Rust 绑定调用 `atelier_handler`，声明 `name`、`purpose`、`version`、`messages`，每条消息有 `params_schema`、`data_schema`、`result_schema` 和对应 `example`。两项模式字段独立。流式另有 `chunk_schema` 及 `example.chunk`。约束为 JSON Schema 2020-12、单 schema 16 KiB、最多 32 层和 512 个展开节点，单代批次最多 128 个 handler 和 1 MiB，handler 名无点号。 [官方 C ABI](https://github.com/CurioForges/Kernel/blob/e9847f068da75fed5a5fe009d73202c75ea8a3ad/docs/versions/v0.1.1/source/protocol/CLIENT_ABI.md) · [注册契约与约束](https://github.com/CurioForges/Kernel/blob/e9847f068da75fed5a5fe009d73202c75ea8a3ad/docs/versions/v0.1.1/source/protocol/SDK_CONTRACT.md#business-handler-contracts)

## 公共输入、会话和交付

- **业主已定**。普通调用提交本次所需完整业务数据，开启会话时选择模型，后续提交新增业务输入并继续同一原生上下文。模型专属推理配置、聊天模板、资源和原生输入输出映射由资产拥有。任务提示词是业务数据。六个标准入口与通用入口的调度类别来自注册路由。 [#1 最新定案](https://github.com/CurioForges/domain-engines-native/issues/1) · [#5 提示词决定](https://github.com/CurioForges/domain-engines-native/issues/5#issuecomment-8282466788)
- **定案字段**。普通和会话 `open` 使用 `params: {model: string}`。会话 `call` 使用 `params: {}`，模型来自持有的会话资源。两者的 `data` 使用下表的同一业务结构。因注册 schema 只看 `params` 及 `data`，会话入口的参数 schema 允许这两种形状，处理器根据内核投递的 `session.opening` 绑定各自条件。包络中的 `session`、`timeout_ms`、`delivery` 仍由官方 ABI 处理。
- **内核行为**。先注册 `domain_event` 并通过 `SubscribeDomainEvents` 订阅，双方代际都须订阅。用 `session:{operation:"open"}` 发起业务调用，成功由内核封装 `{session_id,result}`。用 `{operation:"call",session_id}` 在**同一完整目标**继续，覆盖同一路由和双方原代际。关闭发内核原生 `SessionClose` 与 `operation:"close"`，仍使用这个目标。该关闭不占 29 个注册名。同一会话内独立调用可并发到达，拥有原生上下文的域需要串行接续。内核用 `SessionCreated`、`SessionDestroyed`、`MessageCancelled` 报送权威事实。事件回调可能重叠，按内核订阅 `sequence` 消费有顺序依赖的事件。 [内核会话说明](https://github.com/CurioForges/Kernel/blob/e9847f068da75fed5a5fe009d73202c75ea8a3ad/docs/versions/v0.1.1/source/protocol/SDK_CONTRACT.md#handler-sessions) · [内核目标校验](https://github.com/CurioForges/Kernel/blob/e9847f068da75fed5a5fe009d73202c75ea8a3ad/src/router.rs#L1563-L1582) · [定向域事件](https://github.com/CurioForges/Kernel/blob/e9847f068da75fed5a5fe009d73202c75ea8a3ad/docs/versions/v0.1.1/source/capabilities/domain-events.md#handler-sessions-and-cancellation)
- **内核交付 + 草案语义**。流式调用提供 chunk 回调。生产端用 `atelier_emit` 按官方顺序和 credit 交付，内核验证 chunk，并在全部已交付增量消费后认可终态。业务 chunk 内无重复的消息标识或流序号。草案流式成功终态给摘要，内容由增量交付。失败可发生在部分增量之后，最终由原请求终态裁决。只有资产实际能产出的业务增量才开放流式。通过 `atelier_wait_cancelled` 获取流式取消，普通非流式等待超时不能推断远端停止。会话单次依靠权威定向事件。已进入不支持原生停止的调用须等其安全退出再释放句柄。 [内核流式和取消](https://github.com/CurioForges/Kernel/blob/e9847f068da75fed5a5fe009d73202c75ea8a3ad/docs/versions/v0.1.1/source/protocol/SDK_CONTRACT.md#streaming-results)

### C4 与业务类型

`C4` 传完整正式对象，字段为 `owner`、`virtual_path`、`access_path`、`size`、`file_type`、`created_at`、`updated_at`。实际文件字段声明 `"x-atelier-c4":true`，按原样消费由内核提供的相对 `access_path`。写入相对 TMP，写完关闭，通过 `atelier_put_object` 或正式 `StorageObjectPut` 提交后才在结果或 chunk 返回。媒介元数据是产物实际属性。草案的 `Text` 为内联文本或承载 UTF-8 文本的 C4 对象，`Media` 为按 `kind` 区分的 text/audio/image/video。媒体二进制使用 C4。文本输出和向量暂为内联，图像、音频、视频产物返回 C4 及随附业务元数据。 [官方文件对象](https://github.com/CurioForges/Kernel/blob/e9847f068da75fed5a5fe009d73202c75ea8a3ad/docs/versions/v0.1.1/source/protocol/SDK_CONTRACT.md#c4-file-objects-vfs) · [原生相对路径](https://github.com/CurioForges/Kernel/blob/e9847f068da75fed5a5fe009d73202c75ea8a3ad/docs/versions/v0.1.1/source/capabilities/native-c4.md)

## 七种业务 schema

下表记录获准业务形状。JSON 中的必填项、分支和具体元数据为准。C4 媒体产物结构提供 `file`、`mime_type`，图像和视频还提供宽高，音视频提供毫秒时长，音频提供采样率和声道数。音频 segment 使用从输入起算的半开毫秒区间。

| 业务 | 请求 `data` | 单次成功 `data` | 流式 chunk → 成功摘要 |
| --- | --- | --- | --- |
| 文本 | `intent:generate` + `input:{prompt,context?}`。翻译仍用 `generate`，提供 `input.source_text` 和 `conditions.target_language`。`understand` 提供 `input:{prompt,text}`。 | `{intent,text}` | `{kind:"text_delta",text}` → `{intent,text_chunk_count}` |
| 音频 | `generate` 输入 `{prompt,references?}`。`understand` 输入 `{audio,prompt}`。 | `{intent,artifacts}` 或 `{intent,text,segments?}` | 完整音频 `artifact`、`text_delta` 或 `transcript_segment` → 对应 `artifact_count` 或 `text_chunk_count,segment_count` |
| 图像 | `generate` 输入 `{prompt,references?}`。`understand` 输入 `{image,prompt}`。 | `{intent,artifacts}` 或 `{intent,text}` | 完整图像 `artifact` 或 `text_delta` → 对应 `artifact_count` 或 `text_chunk_count` |
| 视频 | `generate` 输入 `{prompt,references?}`。`understand` 输入 `{video,prompt}`。 | `{intent,artifacts}` 或 `{intent,text}` | 完整视频 `artifact` 或 `text_delta` → 对应 `artifact_count` 或 `text_chunk_count` |
| 全模态向量 | `{items:[Media,…]}`，保持业务输入顺序。 | `{space_id,dimension,vectors:[{input_index,values}]}` | 已完成的 `{kind:"vector",vector:{input_index,values}}` → `{space_id,dimension,vector_count}` |
| 全模态语言 | `{items:[Media 或 tool_result,…],tools?}`。任务提示词是 `text` 项。工具名、说明和参数业务 schema 可选。 | `{items:[text 或 tool_request,…]}`，工具请求含 `call_id,name,arguments`。 | 带业务 `item_index` 的 `text_delta` 或完整 `tool_request` → `{item_count}` |
| 通用推理 | `{capability,input}`，资产为能力声明业务输入 schema。 | `{capability,result}`，业务结果由该资产能力 schema 解释。 | `{capability,chunk}` → `{capability,result}`，仅有真正业务增量的资产声明 chunk schema。 |

草案按业务结果解释 `space_id`、向量维数、时间区间、产物数及工具关联。具备同一空间标识和维数的才是同一个声明空间。生成产物 chunk 是可单独消费的完整正式文件，正式流单次失败此前已交付的对象仍按 C4 生命周期处理。工具由调用方执行，可在后续支持的会话轮次传 `tool_result` 及对应 `call_id`。通用推理为每种获准特殊能力增补明确的请求、结果和流增量结构。通用审查 JSON 只描述包络和合成示例，实际注册时由资产生成对应能力分支。空目录不宣称支持任何特殊能力。

## 执行错误、排队取消和发现

**错误草案。** 域错误通过 `atelier_fail` 提交 `{error,reason?}`，沿内核 `execution_failed` 的原始 data 交付。`error` 的候选值包括 `model_not_found`、`capability_unsupported`、`condition_unsupported`、`input_unreadable`、`session_binding_invalid`、`context_capacity_exceeded`、`session_context_unavailable`、`resource_unavailable`、`asset_execution_failed`、`output_publish_failed`、`queued_cancelled`。暂时的资源不足留在队列，`resource_unavailable` 留给当前资产和部署根本无法满足的硬件方案。内核照常拥有 `contract_invalid`、`response_contract_invalid` 和已定的取消终态。注册器校验成功值和流增量，业务错误约定放在审查稿的 `x-atelier-engines.business_error_schema` 说明中。 [内核错误和权威回执](https://github.com/CurioForges/Kernel/blob/e9847f068da75fed5a5fe009d73202c75ea8a3ad/docs/versions/v0.1.1/source/protocol/SDK_CONTRACT.md#business-handler-contracts)

**排队取消草案。** `engines.cancel-queued` 的普通单次请求为 `params:{message_id:string},data:{}`。ID 取自原消息的正式回执。调用方可先注册官方 `receipt` 监听接收非终态回执。`atelier_begin` 的 operation ID 仅能用于原生客户端取消，不能填入该字段。取消只依据权威消息 ID 和实际等待队列。排队删除和开始分配竞争时只允许一个获胜。删除成功后取消命令返回 `{cancelled:true}`，原推理消息通过原终态返回 `queued_cancelled`。未见、尚未入本域队列、或已离队时返回 `{cancelled:false}`。只撤销该消息，保留尚有效的会话及既有上下文。`Sent` 与本域入队之间的竞态及早期消息相关性按定案仅以实际队列为准。 [ABI 回执回调和取消](https://github.com/CurioForges/Kernel/blob/e9847f068da75fed5a5fe009d73202c75ea8a3ad/client/src/abi/direct.rs#L683-L703) · [回执与消息身份](https://github.com/CurioForges/Kernel/blob/e9847f068da75fed5a5fe009d73202c75ea8a3ad/docs/versions/v0.1.1/source/protocol/MESSAGE_IDENTITY.md)

**自描述草案。** `atelier_describe` 用于 ABI 和内建设施发现。通过 `atelier_registry(...,"QueryHandlers",...)` 查询 `scope:"business",view:"full",domain:"engines"`，消费活动代际的注册声明。提议使用原样保留的 `x-atelier-engines` 消息约定说明，各路由 `model_catalog` 条目形状为 `{model,capabilities:[{name,conditions?}]}`，只列支持该入口具体模式的资产和业务能力。能力与条件从同一资产事实生成。发布的目录随内核活动代际更新。 [业务目录发现](https://github.com/CurioForges/Kernel/blob/e9847f068da75fed5a5fe009d73202c75ea8a3ad/docs/versions/v0.1.1/source/protocol/SDK_CONTRACT.md#handler-discovery) · [注册定义保留](https://github.com/CurioForges/Kernel/blob/e9847f068da75fed5a5fe009d73202c75ea8a3ad/src/handler_contracts.rs#L313-L339)

## Dot 定案

- 用开启时的完整路由固定 single/stream。后续调用空 params，仅发送新增 data。同一原生上下文按到达顺序执行，其他会话和普通任务并行。
- 未修改状态的失败可接续。已改变且不能可靠接续则释放原生资源并报告上下文不可用，由调用方走内核关闭及重开。上下文容量不足明确报告。
- 取消只在消息仍位于实际等待队列时有效。Sent 是内核受理事实。使用原消息 ID，无来源域权限体系或入队前墓碑。
- 标准能力按资产实际支持的输入输出和流增量交付。通用能力由同一资产目录生成业务输入、结果和 chunk schema，随活动代际更新。
- 有效未关闭的标准会话继续占用原标准资源位。模型适配给出可行跨卡和阶段计划。通用按可用资源排序，并列使用稳定设备顺序。
## #4 对接接口

模型资产拥有业务输入输出转换、模型专属配置、兼容性和原生计划。六个标准入口走标准排队与资源管理，第七个入口走通用调度。共同消费 #3 真实设备事实和同一份资源占用，分配串行到确认实际占用或形成有效预留，原生执行可并行。标准优先只作用于等待任务，同优先级 FIFO，队首受阻时后续不得插队。取消入口只移除等待任务。

通用分配逐卡用物理容量、实际占用、尚未包含在实测占用中的有效预留和新增需求判定 80% 上限。同卡已运行的标准任务计入实际占用，标准任务也可以使用已有通用任务卡的真实剩余资源。阶段装载和跨卡计划由模型适配给出。普通任务结束释放计算状态和权重，仅有效未关闭会话继续持有同一资产和原生上下文。每个 #4 方案必须使用已有后端能提供的真实事实。

`llama.cpp` 已验收 GGUF、原生 context、CPU 与实际 CUDA 分片。业主的 Qwen 实验支持保留原生上下文的文本接续。Whisper 的原生 segment 是音频增量依据，GPU 回退的可见性仍有限。IREE VMFB 的业务能力取决于资产绑定，现行 HAL 枚举缺少容量和可用显存字段，同步原生执行也没有流式或原生停止。三套底座的内部能力不能直接等同于公开资产已经支持某模式。 [#3 验收](https://github.com/CurioForges/domain-engines-native/pull/8) · [#3 固定适配契约](https://github.com/CurioForges/domain-engines-native/blob/58b1ebc78d08a9ebea0ad955948484d819b591b9/README.md) · [22:49 原生接续证据](https://github.com/CurioForges/domain-engines-native/issues/5)

## 本轮核对

在 Windows x86_64 使用 Kernel v0.1.1 固定提交的原始注册编译器离线检查草案，29 个注册项、101 组 schema 与示例全部通过。单 schema 最大 1,954 字节，注册数组 94,158 字节。补查四种模式映射和取消的参数形状，并验证拒绝 `placement`、`modelParams`、裸文件路径、不完整 C4、错误相对路径及通用原生透传字段。C4 示例走注册期的逻辑形状校验。

本报告核验注册结构，未连接真实内核。模块二的独立原生验收见 [#4 验收报告](issue-4-model-assets.md)。
