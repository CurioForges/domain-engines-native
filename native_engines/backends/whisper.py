"""whisper.cpp context ownership and native segment/progress callbacks."""

from pathlib import Path
from subprocess import PIPE, run

import _pywhispercpp as native
import numpy as np
from pywhispercpp.model import Segment

from ..processors import Operation, Processor, ResultMode, media_path
from .contract import Asset, Control, Description, Progress, Unit


_PARAMETERS = {
    "language": "str", "translate": "bool", "n_threads": "int",
    "initial_prompt": "str", "temperature": "float",
    "no_context": "bool", "offset_ms": "int", "duration_ms": "int",
}
_TRANSCRIBE = Unit(
    input="C4 FileObject or native float32 mono PCM at 16 kHz",
    output="pywhispercpp Segment list or ordered Segment increments",
    operations=frozenset({
        Operation(Processor.AUDIO, "understand"),
        Operation(Processor.INFERENCE, "infer"),
    }),
    parameters=_PARAMETERS,
    result_modes=frozenset(ResultMode),
    progress="whisper.cpp percent",
    stop="native decode abort callback after media decoding",
)


class WhisperBackend:
    def describe(self, asset: Asset) -> Description:
        return Description(
            {"transcribe": _TRANSCRIBE},
            {"flash_attn": "bool", "params_sampling_strategy": "whisper_sampling_strategy"},
            ("CPU",),
        )

    def devices(self) -> str:
        return native.whisper_print_system_info()

    def load(self, asset: Asset, control: Control):
        context_params = native.whisper_context_default_params()
        context_params.use_gpu = False
        context_params.flash_attn = asset.load_params.get("flash_attn", False)
        strategy = native.whisper_sampling_strategy(
            asset.load_params.get("params_sampling_strategy", 0)
        )
        context = native.whisper_init_from_file_with_params(str(asset.path), context_params)
        return _WhisperLoaded(context, strategy)


class _WhisperLoaded:
    def __init__(self, context, strategy):
        self.context = context
        self.strategy = strategy

    def execute(self, unit, inputs, params, control):
        if isinstance(inputs, np.ndarray):
            if inputs.ndim != 1:
                raise ValueError("whisper.cpp requires mono PCM")
            audio = np.ascontiguousarray(inputs, dtype=np.float32)
        else:
            audio = _decode_audio(media_path(inputs))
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
