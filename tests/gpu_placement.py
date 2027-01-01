"""Optional two-CUDA-device acceptance through the normal engine entry point."""

from pathlib import Path

import llama_cpp as llama

from native_engines import Asset, Engine, Operation, Processor, Request
from native_engines.backends.contract import DeviceKind, LoadMethod
from native_engines.backends.llama import LlamaBackend


def main():
    model = Path(".work/models/stories15M-q4_0.gguf")
    generate = Operation(Processor.TEXT, "generate")
    engine = Engine({"llama": LlamaBackend()}, [
        Asset("host", "llama", model, {generate: "completion"}, {"n_threads": 2, "n_ctx": 128}),
        Asset("split", "llama", model, {generate: "completion"}, {
            "n_threads": 2,
            "n_ctx": 128,
            "n_gpu_layers": -1,
            "split_mode": llama.LLAMA_SPLIT_MODE_LAYER,
            "tensor_split": [1.0, 1.0],
            "type_k": llama.GGML_TYPE_F32,
            "type_v": llama.GGML_TYPE_F32,
        }),
    ])
    _, description = engine.describe("split")
    assert LoadMethod.MULTI_DEVICE_SPLIT in description.resources.loading
    inventory = engine.devices("split")
    cuda = [device for device in inventory.devices if device.kind == DeviceKind.GPU and device.driver == "CUDA"]
    assert len(cuda) == 2
    assert all(device.total_bytes > 0 and device.free_bytes <= device.total_bytes for device in cuda)
    print("Before loading:", inventory, flush=True)
    with engine.open_session("split") as session:
        print("Two-GPU lease:", engine.devices("split"), flush=True)
        result = engine.execute(
            Processor.TEXT, Request("split", "generate", "Once upon a time", {
                "max_tokens": 4, "temperature": 0.0,
            }),
            session=session,
        )
        assert result["usage"]["completion_tokens"] == 4
    print("After closing:", engine.devices("split"), flush=True)
    result = engine.execute(
        Processor.TEXT, Request("host", "generate", "Once upon a time", {
            "max_tokens": 4, "temperature": 0.0,
        }),
    )
    assert result["usage"]["completion_tokens"] == 4


if __name__ == "__main__":
    main()
