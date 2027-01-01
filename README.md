# domain-engines-native
Atelier next-generation native engine domain, independent Windows-first model-asset runtime


## 2027-01-01 16:21 业主最终定案：Rust 主体 + 原生 C ABI

新引擎域使用 Rust 实现。推理库直接接入成熟原生后端提供的 C ABI（仅确有原生接口缺口时使用必要且最薄的 C/C++ ABI 桥接），不以 Python 或其第三方 Python 封装作为运行时，不引入中间进程或通用张量协议。Rust 持有和管理原生资源句柄，按实际后端线程安全契约管理所有权、生命周期和线程间调用，不假定 FFI 天然线程安全。三个模块独立职责，#3 → #4 → #5 逐项实施及验收；Windows x86_64，当前只实施 #3，不接内核、不迁移旧生产域、不重复验收上游算法。

已关闭 Python PR6，PR7 已回滚 Python PR2；新主干 1f6d091，仅 README，无应用源码。重新从零建立，不复用 Python 或旧引擎域实现。原总纲中的业务处理器及资源模式设计仍有效；此前 Python 验收不构成现行 Rust 实现证据。
