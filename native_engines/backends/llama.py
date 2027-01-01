"""llama.cpp model/context ownership, placement and completion delivery."""

from contextlib import closing
from ctypes import CDLL, c_char_p, c_int, c_size_t, c_void_p, byref
from dataclasses import replace
from pathlib import Path

import llama_cpp
from llama_cpp import Llama, StoppingCriteriaList

from .contract import (
    Cancellation, Capability, Control, Description, Device, DeviceInventory, DeviceKind,
    LoadMethod, ModelSource, NativeParameter, Progress, Resources, ResultMode, Unit, Unsupported,
    check_parameters, keyword_parameters,
)


_COMPLETION = Unit(
    input="llama.cpp prompt string or token ID list",
    output="native completion response or ordered completion chunks",
    capability=Capability.TEXT_COMPLETION,
    parameters=keyword_parameters(
        Llama.create_completion, "self", "prompt", "stream", "stopping_criteria", "tfs_z"
    ),
    result_modes=frozenset(ResultMode),
    progress={ResultMode.SINGLE: ("sampling_checkpoints", "tokens"), ResultMode.STREAM: ("chunks",)},
    cancellation=Cancellation.BETWEEN_TOKENS,
    cancellation_note="Available at sampling checkpoints, after any current native decode.",
)
_EMBEDDING = Unit(
    input="text string or list of strings",
    output="native embedding response",
    capability=Capability.TEXT_EMBEDDING,
    parameters=keyword_parameters(Llama.create_embedding, "self", "input"),
)
_GPU_OPTIONS = {"split_mode", "main_gpu", "tensor_split"}
_PARAMETER_NOTES = {
    "n_gpu_layers": "Native number of offloaded layers. -1 requests all layers.",
    "main_gpu": "Native device index. Ignored by the upstream layer split mode.",
    "tensor_split": "Native per-device split proportions.",
    "type_k": "Native GGML type for K cache. Supported values depend on the selected runtime and model.",
    "type_v": "Native GGML type for V cache. Supported values depend on the selected runtime and model.",
}
_LOAD_PARAMETERS = {
    name: replace(param, note=_PARAMETER_NOTES.get(name, ""))
    for name, param in keyword_parameters(
        Llama, "model_path", "vocab_only", "chat_format", "chat_handler", "numa"
    ).items()
}
_DEVICE_KINDS = {
    0: DeviceKind.CPU, 1: DeviceKind.GPU, 2: DeviceKind.GPU,
    3: DeviceKind.ACCELERATOR, 4: DeviceKind.MULTI_DEVICE,
}


def _unit(source: ModelSource) -> tuple[str, Unit]:
    return ("embedding", _EMBEDDING) if source.parameters.get("embedding", False) else ("completion", _COMPLETION)


def _loading() -> tuple[dict[str, NativeParameter], frozenset[LoadMethod]]:
    parameters = dict(_LOAD_PARAMETERS)
    loading = {LoadMethod.NATIVE_FILE, LoadMethod.KV_CACHE_PRECISION}
    if llama_cpp.llama_supports_mmap():
        loading.add(LoadMethod.MEMORY_MAP)
    else:
        parameters.pop("use_mmap", None)
    if not llama_cpp.llama_supports_mlock():
        parameters.pop("use_mlock", None)
    if llama_cpp.llama_supports_gpu_offload():
        loading.update({LoadMethod.DEVICE_SELECTION, LoadMethod.LAYER_OFFLOAD, LoadMethod.MULTI_DEVICE_SPLIT})
    else:
        for name in _GPU_OPTIONS:
            parameters.pop(name, None)
        parameters["n_gpu_layers"] = NativeParameter("int", "0", "Only 0 is available in this runtime.")
    return parameters, frozenset(loading)


class LlamaBackend:
    def describe(self, source: ModelSource) -> Description:
        name, unit = _unit(source)
        parameters, loading = _loading()
        return Description(
            {name: unit}, parameters,
            Resources("GGUF", loading, "Llama.close releases the model, context and their buffers."),
        )

    def devices(self) -> DeviceInventory:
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
        base.ggml_backend_dev_description.argtypes = [c_void_p]
        base.ggml_backend_dev_description.restype = c_char_p
        base.ggml_backend_dev_backend_reg.argtypes = [c_void_p]
        base.ggml_backend_dev_backend_reg.restype = c_void_p
        base.ggml_backend_reg_name.argtypes = [c_void_p]
        base.ggml_backend_reg_name.restype = c_char_p
        devices = []
        for index in range(ggml.ggml_backend_dev_count()):
            device = ggml.ggml_backend_dev_get(index)
            free, total = c_size_t(), c_size_t()
            base.ggml_backend_dev_memory(device, byref(free), byref(total))
            devices.append(Device(
                identifier=base.ggml_backend_dev_name(device).decode(),
                name=base.ggml_backend_dev_description(device).decode(),
                kind=_DEVICE_KINDS.get(base.ggml_backend_dev_type(device), DeviceKind.UNKNOWN),
                driver=base.ggml_backend_reg_name(base.ggml_backend_dev_backend_reg(device)).decode(),
                native_index=index,
                free_bytes=free.value if total.value else None,
                total_bytes=total.value or None,
            ))
        return DeviceInventory(tuple(devices))

    def load(self, source: ModelSource, control: Control):
        control.check()
        options = source.parameters
        parameters, loading = _loading()
        check_parameters(options, parameters)
        offload = options.get("n_gpu_layers", 0) != 0
        if offload and LoadMethod.LAYER_OFFLOAD not in loading:
            raise Unsupported("The installed llama.cpp build does not support GPU offload")
        if not offload and _GPU_OPTIONS.intersection(options):
            raise Unsupported("GPU split options require n_gpu_layers")
        name, _ = _unit(source)
        units = source.select_units((name,))
        return control.finish_loading(_LlamaLoaded(Llama(str(source.path), **options), units))


class _LlamaLoaded:
    def __init__(self, model, units: tuple[str, ...]):
        self.model = model
        self.units = units

    def execute(self, unit, inputs, params, control):
        if unit not in self.units:
            raise Unsupported(f"llama.cpp resource does not provide {unit}")
        control.check()
        if unit == "embedding":
            result = self.model.create_embedding(inputs, **params)
            control.check()
            return result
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
        control.check()
        return None

    def close(self):
        model, self.model = self.model, None
        model.close()
