"""llama.cpp model/context ownership, placement and completion delivery."""

from contextlib import closing
from ctypes import CDLL, c_char_p, c_int, c_size_t, c_void_p, byref
from pathlib import Path

import llama_cpp
from llama_cpp import Llama, StoppingCriteriaList

from ..processors import Operation, Processor, ResultMode
from .contract import Asset, Control, Description, Progress, Unit, Unsupported, keyword_parameters


_INFER = Operation(Processor.INFERENCE, "infer")
_COMPLETION = Unit(
    input="llama.cpp prompt string or token ID list",
    output="native completion response or ordered completion chunks",
    operations=frozenset({
        Operation(Processor.TEXT, "generate"),
        Operation(Processor.TEXT, "understand"),
        _INFER,
    }),
    parameters=keyword_parameters(
        Llama.create_completion, "self", "prompt", "stream", "stopping_criteria", "tfs_z"
    ),
    result_modes=frozenset(ResultMode),
    progress="sampling checkpoints and final token count for single results, chunk count during streaming",
    stop="between sampled tokens",
)
_EMBEDDING = Unit(
    input="text string or list of strings",
    output="native embedding response",
    operations=frozenset({Operation(Processor.MULTIMODAL_VECTOR, "embed"), _INFER}),
    parameters=keyword_parameters(Llama.create_embedding, "self", "input"),
)
_GPU_OPTIONS = {"split_mode", "main_gpu", "tensor_split"}


class LlamaBackend:
    def describe(self, asset: Asset) -> Description:
        units = {"completion": _COMPLETION}
        if asset.load_params.get("embedding", False):
            units = {"embedding": _EMBEDDING}
        placement = ["GGUF format precision", "KV cache type_k/type_v", "CPU or mmap"]
        if llama_cpp.llama_supports_gpu_offload():
            placement.extend(("native GPU layer offload", "native multi-device split"))
        return Description(
            units,
            keyword_parameters(Llama, "model_path", "vocab_only"),
            tuple(placement),
        )

    def devices(self) -> list[dict]:
        # The binding ships GGML but does not wrap its device inventory API.
        directory = Path(llama_cpp.__file__).with_name("lib")
        ggml = CDLL(str(directory / "ggml.dll"))
        base = CDLL(str(directory / "ggml-base.dll"))
        ggml.ggml_backend_dev_count.restype = c_size_t
        ggml.ggml_backend_dev_get.argtypes = [c_size_t]
        ggml.ggml_backend_dev_get.restype = c_void_p
        base.ggml_backend_dev_name.argtypes = [c_void_p]
        base.ggml_backend_dev_name.restype = c_char_p
        base.ggml_backend_dev_type.argtypes = [c_void_p]
        base.ggml_backend_dev_type.restype = c_int
        base.ggml_backend_dev_memory.argtypes = [c_void_p, c_void_p, c_void_p]
        base.ggml_backend_dev_memory.restype = None
        devices = []
        for index in range(ggml.ggml_backend_dev_count()):
            device = ggml.ggml_backend_dev_get(index)
            free, total = c_size_t(), c_size_t()
            base.ggml_backend_dev_memory(device, byref(free), byref(total))
            devices.append({
                "name": base.ggml_backend_dev_name(device).decode(),
                "type": base.ggml_backend_dev_type(device),
                "free_bytes": free.value, "total_bytes": total.value,
            })
        return devices

    def load(self, asset: Asset, control: Control):
        options = dict(asset.load_params)
        offload = options.get("n_gpu_layers", 0) != 0
        if offload and not llama_cpp.llama_supports_gpu_offload():
            raise Unsupported("The installed llama.cpp build does not support GPU offload")
        if not offload and _GPU_OPTIONS.intersection(options):
            raise Unsupported("GPU split options require n_gpu_layers")
        return _LlamaLoaded(Llama(str(asset.path), **options))


class _LlamaLoaded:
    def __init__(self, model):
        self.model = model

    def execute(self, unit, inputs, params, control):
        if unit == "embedding":
            return self.model.create_embedding(inputs, **params)
        checkpoints = 0

        def should_stop(*_):
            nonlocal checkpoints
            if not control.stopped() and control.progress is not None and control.emit is None:
                checkpoints += 1
                control.report(Progress("sampling_checkpoints", checkpoints))
            return control.stopped()

        result = self.model.create_completion(
            inputs,
            stream=control.emit is not None,
            stopping_criteria=StoppingCriteriaList([should_stop]),
            **params,
        )
        if control.emit is None:
            control.report(Progress("tokens", result["usage"]["completion_tokens"]))
            return result
        with closing(result) as chunks:
            for completed, chunk in enumerate(chunks, 1):
                control.publish(chunk)
                control.report(Progress("chunks", completed))
        return None

    def close(self):
        model, self.model = self.model, None
        model.close()
