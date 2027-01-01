"""Accept the three actual adapters through the same backend-only caller."""

import os
import unittest
from dataclasses import replace
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch

import _pywhispercpp as whisper_native
import iree.runtime as runtime
import numpy as np
from iree.compiler import compile_str
from pywhispercpp.model import Segment

from native_engines.backends.contract import (
    Backend, Cancellation, Cancelled, Capability, Control, DeviceKind, LoadMethod,
    ModelSource, ResultMode, Unsupported,
)
from native_engines.backends.iree import IreeBackend
from native_engines.backends.llama import LlamaBackend
from native_engines.backends.whisper import WhisperBackend


ROOT = Path(os.environ.get("NATIVE_ENGINE_FIXTURES", ".work/models")).resolve()
LLAMA_OPTIONS = {"n_ctx": 128, "n_threads": 2, "verbose": False}


def invoke(backend: Backend, source: ModelSource, capability: Capability, inputs, params, control):
    description = backend.describe(source)
    name, unit = next((name, unit) for name, unit in description.units.items() if unit.capability == capability)
    mode = ResultMode.SINGLE if control.emit is None else ResultMode.STREAM
    unit.check_call(params, mode)
    loaded = backend.load(replace(source, units=(name,)), control)
    try:
        return loaded.execute(name, inputs, params, control)
    finally:
        loaded.close()


class BackendContractTests(unittest.TestCase):
    def test_llama_reports_cpu_and_model_lifecycle(self):
        backend = LlamaBackend()
        cpu = next(device for device in backend.devices().devices if device.kind == DeviceKind.CPU)
        self.assertLessEqual(cpu.free_bytes, cpu.total_bytes)
        with TemporaryDirectory(dir=ROOT) as directory:
            path = Path(directory) / "fixture.gguf"
            copyfile(ROOT / "stories260K.gguf", path)
            source = ModelSource(path, LLAMA_OPTIONS)
            description = backend.describe(source)
            unit = description.units["completion"]
            self.assertEqual(description.resources.format, "GGUF")
            self.assertIn(LoadMethod.MEMORY_MAP, description.resources.loading)
            self.assertIs(description.resources.load_cancellation, Cancellation.AFTER_CALL)
            self.assertIs(unit.cancellation, Cancellation.BETWEEN_TOKENS)
            self.assertIn("sampling_checkpoints", unit.progress[ResultMode.SINGLE])
            self.assertEqual(unit.parameters["temperature"].annotation, "float")
            self.assertNotIn("stream", unit.parameters)
            progress = []
            result = invoke(
                backend, source, Capability.TEXT_COMPLETION, "Once upon",
                {"max_tokens": 2, "temperature": 0.0}, Control(Event(), Event(), progress=progress.append),
            )
            self.assertEqual(result["usage"]["completion_tokens"], 2)
            self.assertEqual(progress[-1].unit, "tokens")
            path.unlink()

    def test_whisper_reports_cpu_and_propagates_callback_failure(self):
        backend = WhisperBackend()
        source = ModelSource(ROOT / "ggml-tiny.en.bin")
        description = backend.describe(source)
        self.assertEqual({device.kind for device in backend.devices().devices}, {DeviceKind.CPU})
        self.assertEqual(description.resources.loading, {LoadMethod.NATIVE_FILE})
        self.assertNotIn("use_gpu", description.load_parameters)
        unit = description.units["transcribe"]
        self.assertIs(unit.cancellation, Cancellation.NATIVE_CALLBACK)
        self.assertEqual(unit.progress[ResultMode.STREAM], ("percent",))
        self.assertEqual(unit.parameters["language"].default, "'en'")
        chunks = []
        with patch.object(whisper_native, "whisper_free", wraps=whisper_native.whisper_free) as free:
            result = invoke(
                backend, source, Capability.SPEECH_TRANSCRIPTION, ROOT / "speech.wav",
                {"n_threads": 2, "language": "en"}, Control(Event(), Event(), emit=chunks.append),
            )
            free.assert_called_once()
        self.assertGreater(result["segments"], 0)
        self.assertTrue(all(isinstance(segment, Segment) for segment in chunks))

        def reject(_progress):
            raise ConnectionError("Consumer disconnected")

        with patch.object(whisper_native, "whisper_free", wraps=whisper_native.whisper_free) as free:
            with self.assertRaisesRegex(ConnectionError, "Consumer disconnected"):
                invoke(backend, source, Capability.SPEECH_TRANSCRIPTION, ROOT / "speech.wav",
                       {"n_threads": 2}, Control(Event(), Event(), progress=reject))
            free.assert_called_once()

    def test_iree_reports_real_exports_and_observes_cancel_after_native_return(self):
        backend = IreeBackend()
        inventory = backend.devices()
        self.assertIn("local-task", {device.identifier for device in inventory.devices})
        self.assertFalse(inventory.unavailable_drivers.keys() & {device.driver for device in inventory.devices})
        with TemporaryDirectory(dir=ROOT) as directory:
            path = Path(directory) / "echo.vmfb"
            path.write_bytes(compile_str(
                "func.func @echo(%x: tensor<2xf32>) -> tensor<2xf32> { return %x : tensor<2xf32> }",
                target_backends=["llvm-cpu"],
            ))
            source = ModelSource(path, {"device": "local-task"})
            description = backend.describe(source)
            self.assertEqual(tuple(description.units), ("echo",))
            unit = description.units["echo"]
            self.assertIn("@echo", unit.reflection["iree.abi.declaration"])
            self.assertEqual(unit.result_modes, {ResultMode.SINGLE})
            self.assertFalse(unit.progress)
            self.assertIs(unit.cancellation, Cancellation.AFTER_CALL)
            self.assertIs(description.resources.load_cancellation, Cancellation.BETWEEN_STAGES)
            with self.assertRaises(Unsupported):
                unit.check_call({}, ResultMode.STREAM)
            with self.assertRaisesRegex(Unsupported, "missing_export"):
                backend.load(replace(source, units=("missing_export",)), Control(Event(), Event()))
            args = (np.array([1.0, 2.0], dtype=np.float32),)
            result = invoke(backend, source, Capability.NATIVE_FUNCTION, args, {}, Control(Event(), Event()))
            self.assertIsInstance(result, runtime.DeviceArray)

            stop = Event()
            native_invoke = runtime.FunctionInvoker.__call__

            def invoke_then_cancel(invoker, *args, **kwargs):
                output = native_invoke(invoker, *args, **kwargs)
                stop.set()
                return output

            with patch.object(runtime.FunctionInvoker, "__call__", invoke_then_cancel):
                with self.assertRaises(Cancelled):
                    invoke(backend, source, Capability.NATIVE_FUNCTION, args, {}, Control(stop, Event()))
            path.unlink()

    def test_all_adapters_propagate_loading_failures_and_pre_cancel(self):
        for backend in (LlamaBackend(), WhisperBackend(), IreeBackend()):
            with self.subTest(backend=type(backend).__name__):
                missing = ROOT / "absent"
                stop = Event()
                stop.set()
                with self.assertRaises(Cancelled):
                    backend.load(ModelSource(missing), Control(stop, Event()))
                with self.assertRaisesRegex(Unsupported, "unknown"):
                    backend.load(ModelSource(missing, {"unknown": True}), Control(Event(), Event()))
                with self.assertRaises((ValueError, RuntimeError, OSError)):
                    backend.load(ModelSource(missing), Control(Event(), Event()))
