"""whisper.cpp context ownership and native segment/progress callbacks."""

from pathlib import Path
from subprocess import PIPE, run

import _pywhispercpp as native
import numpy as np
from pywhispercpp.model import Segment

from .contract import (
    Cancellation, Capability, Control, Description, Device, DeviceInventory, DeviceKind,
    LoadMethod, ModelSource, NativeParameter, Progress, Resources, ResultMode, Unit,
    Unsupported, check_parameters,
)


_OPTIONS = {
    "language": "str", "translate": "bool", "n_threads": "int", "initial_prompt": "str | None",
    "temperature": "float", "no_context": "bool", "offset_ms": "int", "duration_ms": "int",
}
_DEFAULTS = native.whisper_full_default_params(native.whisper_sampling_strategy(0))
_LOAD_PARAMETERS = {
    "flash_attn": NativeParameter("bool", "False"),
    "params_sampling_strategy": NativeParameter("whisper_sampling_strategy", "0", "0 is greedy, 1 is beam search."),
}
_TRANSCRIBE = Unit(
    input="File path, C4 FileObject, or native float32 mono PCM at 16 kHz",
    output="pywhispercpp Segment list, or ordered Segment increments with a final segment count",
    capability=Capability.SPEECH_TRANSCRIPTION,
    parameters={
        name: NativeParameter(
            kind, "True" if name == "no_context" else repr(getattr(_DEFAULTS, name)),
            "Available languages and translation depend on the model." if name in ("language", "translate") else "",
        )
        for name, kind in _OPTIONS.items()
    },
    result_modes=frozenset(ResultMode),
    progress={mode: ("percent",) for mode in ResultMode},
    cancellation=Cancellation.NATIVE_CALLBACK,
    cancellation_note="whisper.cpp aborts decoding. FFmpeg input conversion returns before the abort checkpoint.",
)


class WhisperBackend:
    def describe(self, source: ModelSource) -> Description:
        return Description(
            {"transcribe": _TRANSCRIBE},
            _LOAD_PARAMETERS,
            Resources("whisper.cpp GGML", frozenset({LoadMethod.NATIVE_FILE}), "whisper_free releases the CPU context and weights."),
        )

    def devices(self) -> DeviceInventory:
        return DeviceInventory((Device("CPU", "CPU", DeviceKind.CPU, "whisper.cpp",
                                       native_details=native.whisper_print_system_info()),))

    def load(self, source: ModelSource, control: Control):
        control.check()
        check_parameters(source.parameters, _LOAD_PARAMETERS)
        units = source.select_units(("transcribe",))
        context_params = native.whisper_context_default_params()
        context_params.use_gpu = False
        context_params.flash_attn = source.parameters.get("flash_attn", False)
        strategy = native.whisper_sampling_strategy(
            source.parameters.get("params_sampling_strategy", 0)
        )
        if strategy not in native.whisper_sampling_strategy.__members__.values():
            raise Unsupported(f"Unknown whisper.cpp sampling strategy: {strategy}")
        context = native.whisper_init_from_file_with_params(str(source.path), context_params)
        return control.finish_loading(_WhisperLoaded(context, strategy, units))


class _WhisperLoaded:
    def __init__(self, context, strategy, units):
        self.context = context
        self.strategy = strategy
        self.units = units

    def execute(self, unit, inputs, params, control):
        if unit not in self.units:
            raise Unsupported(f"whisper.cpp resource does not provide {unit}")
        control.check()
        if isinstance(inputs, np.ndarray):
            if inputs.ndim != 1:
                raise ValueError("whisper.cpp requires mono PCM")
            audio = np.ascontiguousarray(inputs, dtype=np.float32)
        else:
            path = Path(inputs if isinstance(inputs, (str, Path)) else inputs["access_path"])
            audio = _decode_audio(path)
        control.check()
        options = native.whisper_full_default_params(self.strategy)
        options.print_progress = control.progress is not None
        options.print_realtime = False
        options.print_timestamps = False
        options.no_context = True
        for name, value in params.items():
            setattr(options, name, value)

        callback_error = None
        emitted = 0

        def report(percent):
            nonlocal callback_error
            if callback_error is None and not control.stopped():
                try:
                    control.report(Progress("percent", percent, 100))
                except BaseException as exc:
                    callback_error = exc

        def segments(context, count, _user_data=None):
            nonlocal callback_error, emitted
            if callback_error is None and not control.stopped():
                try:
                    end = native.whisper_full_n_segments(context)
                    for index in range(end - count, end):
                        control.publish(_segment(context, index))
                        emitted += 1
                except BaseException as exc:
                    callback_error = exc

        native.assign_abort_callback(options, lambda: callback_error is not None or control.stopped())
        if control.progress is not None:
            native.assign_progress_callback(options, report)
        if control.emit is not None:
            native.assign_new_segment_callback(options, segments)
        status = native.whisper_full(self.context, options, audio, audio.size)
        if callback_error is not None:
            raise callback_error
        control.check()
        if status != 0:
            raise RuntimeError(f"whisper_full failed ({status})")
        if control.emit is not None:
            return {"segments": emitted}
        return [_segment(self.context, index) for index in range(native.whisper_full_n_segments(self.context))]

    def close(self):
        context, self.context = self.context, None
        native.whisper_free(context)


def _segment(context, index: int) -> Segment:
    return Segment(
        native.whisper_full_get_segment_t0(context, index),
        native.whisper_full_get_segment_t1(context, index),
        native.whisper_full_get_segment_text(context, index).decode("utf-8", errors="replace"),
    )


def _decode_audio(path: Path) -> np.ndarray:
    decoded = run(
        ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path),
         "-f", "f32le", "-ac", "1", "-ar", "16000", "-"],
        stdout=PIPE, check=True,
    )
    return np.frombuffer(decoded.stdout, dtype=np.float32)
